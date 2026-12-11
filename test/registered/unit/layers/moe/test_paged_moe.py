# Copyright 2024-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CPU unit tests for the generic paged expert offload manager.

Atlas 800T A2/A3 (8x910B3) hardware end-to-end numbers are not measured here.
They stay pending until
``pytest -v test/registered/ascend/test_npu_paged_moe.py`` runs on NPU hardware.
"""

from __future__ import annotations

import gc
import math
import threading
import unittest
import weakref
from unittest import mock

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.paged_moe.adapter import (
    AscendPagedMoEAdapter,
    _route_tokens,
    discover_moe_layers,
)
from sglang.srt.layers.moe.paged_moe.cache import HierarchicalLRUCache
from sglang.srt.layers.moe.paged_moe.config import PagedMoEConfig
from sglang.srt.layers.moe.paged_moe.coordinator import (
    DeviceLoadSnapshot,
    HeatLoadBudgetCoordinator,
    MultiDeviceCacheCoordinator,
)
from sglang.srt.layers.moe.paged_moe.device_ops import (
    AllPagesPinnedError,
    CacheBudgetExceededError,
    CPUDeviceBackend,
    CPUEventHandle,
    CPUStreamHandle,
    EventPool,
    EventPoolExhaustedError,
    PagedMoEError,
    RuntimeDiskReadError,
    StreamPool,
    TorchAcceleratorEventHandle,
    async_copy_tensor,
)
from sglang.srt.layers.moe.paged_moe.manager import ExpertOffloadManager, swiglu_moe
from sglang.srt.layers.moe.paged_moe.page_table import ExpertKey, PageState
from sglang.srt.layers.moe.paged_moe.predictor import (
    ExpertPredictor,
    NullPredictor,
    PredictedExpert,
    PredictionContext,
    RouterLookaheadPredictor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from torch import nn

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_LOCAL_ADAPTER = AscendPagedMoEAdapter
_LOCAL_MANAGER = ExpertOffloadManager
_LOCAL_CONFIG = PagedMoEConfig
_LOCAL_DISCOVER = discover_moe_layers

HIDDEN = 8
INTERMEDIATE = 4
EXPERT_NBYTES = (2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE) * 4


def make_expert(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return {
        "w13_weight": torch.randn(2 * INTERMEDIATE, HIDDEN, generator=generator),
        "w2_weight": torch.randn(HIDDEN, INTERMEDIATE, generator=generator),
    }


def make_config(**overrides: object) -> PagedMoEConfig:
    params: dict[str, object] = {
        "device_memory_budget_bytes": EXPERT_NBYTES * 8,
        "protected_ratio": 0.6,
        "prefetch_pollution_cap_ratio": 0.25,
        "max_prefetches_per_layer": 2,
        "max_inflight_h2d_bytes": 8 * 1024 * 1024,
        "min_prefetch_confidence": 0.15,
        "enable_prefetch": True,
        "enable_d2d_staging": False,
        "d2d_staging_slots": 2,
        "pin_host_memory": False,
        "event_pool_initial_size": 4,
        "event_pool_max_size": 8,
        "forbid_runtime_disk_reads": True,
        "heat_ema_decay": 0.9,
        "device": "cpu",
        "h2d_bandwidth_bytes_per_ms": 0.0,
        "d2d_bandwidth_bytes_per_ms": 0.0,
        "auto_complete_events": True,
    }
    params.update(overrides)
    return PagedMoEConfig(**params)


class _ScriptedPredictor(ExpertPredictor):
    """Return a fixed expert list. Confidence is constant."""

    def __init__(self, expert_ids: list[int], layer_id: int = 0) -> None:
        self.expert_ids = list(expert_ids)
        self.layer_id = layer_id

    def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
        del ctx
        return [
            PredictedExpert(ExpertKey(self.layer_id, expert_id), 0.95)
            for expert_id in self.expert_ids
        ]


def _assert_budget(test: unittest.TestCase, manager: ExpertOffloadManager) -> None:
    budget = manager.config.device_memory_budget_bytes
    snap = manager.telemetry.snapshot()
    test.assertLessEqual(snap.peak_device_memory_bytes, budget)
    test.assertLessEqual(snap.current_device_memory_bytes, budget)
    test.assertLessEqual(
        manager.cache.allocated_bytes + manager.cache.reserved_staging_bytes,
        budget,
    )


class TestPagedMoE(unittest.TestCase):
    def test_streaming_register_bounds_peak_host_bytes(self) -> None:
        manager = ExpertOffloadManager(make_config())
        try:
            manager.register_expert(0, 0, lambda: make_expert(0))
            count = 5
            base = torch.randn(count, 2 * INTERMEDIATE, HIDDEN * 2)
            down = torch.randn(count, HIDDEN * 2, INTERMEDIATE)

            def iterator():
                for expert_id in range(count):
                    # A strided view forces a contiguous host copy of one expert.
                    yield (
                        expert_id + 1,
                        {
                            "w13_weight": base[expert_id, :, ::2],
                            "w2_weight": down[expert_id, ::2, :],
                        },
                    )

            added = manager.register_layer(1, iterator())
            registry = manager.host_registry
            self.assertEqual(added, count)
            self.assertEqual(registry.num_experts(0), 1)
            self.assertEqual(registry.num_experts(1), count)
            self.assertLessEqual(
                registry.peak_host_bytes,
                registry.total_registered_bytes + registry.max_expert_nbytes,
            )
            self.assertLess(
                registry.peak_host_bytes, 2 * registry.total_registered_bytes
            )
            self.assertEqual(
                registry.current_host_bytes, registry.total_registered_bytes
            )
            self.assertFalse(base[0, :, ::2].is_contiguous())
            manager.finalize_loading()
            self.assertTrue(registry.loading_finalized)
        finally:
            manager.close()

    def test_h2d_paging_stays_within_device_budget(self) -> None:
        budget = 2 * EXPERT_NBYTES
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=budget,
                enable_prefetch=False,
                enable_d2d_staging=False,
            )
        )
        try:
            for expert_id in range(6):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            for expert_id in range(6):
                request_id = f"h2d-{expert_id}"
                manager.begin_request(request_id)
                loaded = manager.fetch_experts(0, [expert_id], request_id)
                self.assertIn(expert_id, loaded)
                _assert_budget(self, manager)
                manager.end_request(request_id)
                _assert_budget(self, manager)
            snap = manager.telemetry.snapshot()
            self.assertGreater(snap.h2d_bytes, 0)
            self.assertGreater(snap.h2d_transfers, 0)
            self.assertEqual(snap.runtime_disk_reads, 0)
        finally:
            manager.close()

    def test_d2d_staging_stays_within_device_budget(self) -> None:
        budget = 3 * EXPERT_NBYTES
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=budget,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=2,
                d2d_bandwidth_bytes_per_ms=float(EXPERT_NBYTES),
            )
        )
        try:
            for expert_id in range(2):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            manager.begin_request("d2d")
            manager.fetch_experts(0, [0, 1], "d2d")
            staged = manager.stage_experts_d2d(0, [0, 1])
            snap = manager.telemetry.snapshot()
            # One staging slot fits beside two residents. The second is omitted.
            self.assertEqual(list(staged), [0])
            self.assertEqual(snap.d2d_transfers, 1)
            self.assertEqual(snap.d2d_bytes, EXPERT_NBYTES)
            _assert_budget(self, manager)
            self.assertEqual(
                manager.cache.allocated_bytes + manager.cache.reserved_staging_bytes,
                budget,
            )
            manager.end_request("d2d")
        finally:
            manager.close()

    def test_new_pages_enter_probation_and_hits_promote(self) -> None:
        cache = HierarchicalLRUCache(1000, protected_ratio=0.6)
        key = ExpertKey(0, 0)
        entry = cache.reserve_for_demand(key, 100)
        self.assertEqual(entry.state, PageState.PROBATION)
        self.assertIn(key, cache.probation)
        self.assertNotIn(key, cache.protected)
        promoted = cache.promote_on_hit(key)
        self.assertIs(promoted, entry)
        self.assertEqual(entry.state, PageState.PROTECTED)
        self.assertIn(key, cache.protected)
        self.assertNotIn(key, cache.probation)
        self.assertEqual(entry.hit_count, 2)

    def test_protected_overflow_demotes_oldest_unpinned(self) -> None:
        budget = 4 * EXPERT_NBYTES
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=budget,
                protected_ratio=0.6,
                enable_prefetch=False,
            )
        )
        try:
            for expert_id in range(3):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            hidden = torch.ones(1, HIDDEN)
            for expert_id in range(3):
                ids = torch.tensor([[expert_id]])
                weights = torch.tensor([[1.0]])
                for _ in range(2):
                    manager.begin_request("demote")
                    manager.execute_moe_layer(0, hidden, ids, weights, "demote")
                    manager.end_request("demote")
            snap = manager.telemetry.snapshot()
            self.assertGreater(snap.evictions_protected_demotions, 0)
            self.assertIn(ExpertKey(0, 0), manager.cache.probation)
            self.assertIn(ExpertKey(0, 1), manager.cache.protected)
            self.assertIn(ExpertKey(0, 2), manager.cache.protected)
            self.assertLessEqual(
                manager.cache.protected_bytes, manager.cache.protected_budget_bytes
            )
            _assert_budget(self, manager)
        finally:
            manager.close()

    def test_eviction_order_spares_pinned_pages(self) -> None:
        cache = HierarchicalLRUCache(300, protected_ratio=0.5)
        protected = ExpertKey(0, 0)
        older = ExpertKey(0, 1)
        pinned = ExpertKey(0, 2)
        cache.reserve_for_demand(protected, 100)
        cache.promote_on_hit(protected)
        cache.reserve_for_demand(older, 100)
        cache.reserve_for_demand(pinned, 100)
        cache.pin(pinned)
        first = cache.evict_one()
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.key, older)
        self.assertIsNotNone(cache.get_entry(protected))
        self.assertEqual(cache.get_entry(pinned).pin_count, 1)
        second = cache.evict_one()
        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(second.key, protected)
        self.assertIsNone(cache.evict_one())
        self.assertEqual(cache.get_entry(pinned).pin_count, 1)
        self.assertEqual(cache.get_entry(pinned).state, PageState.PROBATION)

    def test_prefetch_pollution_cap_is_enforced(self) -> None:
        cache = HierarchicalLRUCache(1000, prefetch_pollution_cap_ratio=0.25)
        cap = cache.effective_budget * cache.prefetch_pollution_cap_ratio
        first = cache.reserve_for_prefetch(ExpertKey(0, 0), 200)
        self.assertIsNotNone(first)
        self.assertLessEqual(cache.speculative_bytes, cap + 1e-9)
        self.assertEqual(first.state, PageState.PREFETCHING)
        second = cache.reserve_for_prefetch(ExpertKey(0, 1), 100)
        self.assertLessEqual(cache.speculative_bytes, cap + 1e-9)
        if second is not None:
            self.assertLessEqual(second.nbytes, cap)
        oversized = cache.reserve_for_prefetch(ExpertKey(0, 9), 300)
        self.assertIsNone(oversized)
        self.assertLessEqual(cache.speculative_bytes, cap + 1e-9)

    def test_prefetch_rejection_is_nondestructive(self) -> None:
        cache = HierarchicalLRUCache(
            1000, protected_ratio=0.8, prefetch_pollution_cap_ratio=1.0
        )
        cache.reserve_for_demand(ExpertKey(0, 0), 400)
        cache.promote_on_hit(ExpertKey(0, 0))
        cache.reserve_for_demand(ExpertKey(0, 1), 400)
        cache.promote_on_hit(ExpertKey(0, 1))
        cache.reserve_for_demand(ExpertKey(0, 2), 100)
        cache.pin(ExpertKey(0, 0))
        before = [
            (id(entry), entry.key, entry.state, entry.pin_count, entry.nbytes)
            for entry in cache.all_entries()
        ]
        allocated = cache.allocated_bytes
        self.assertIsNone(cache.reserve_for_prefetch(ExpertKey(0, 9), 250))
        after = [
            (id(entry), entry.key, entry.state, entry.pin_count, entry.nbytes)
            for entry in cache.all_entries()
        ]
        self.assertEqual(before, after)
        self.assertEqual(cache.allocated_bytes, allocated)
        self.assertEqual(cache.speculative_bytes, 0)

        pinned_spec = HierarchicalLRUCache(1000, prefetch_pollution_cap_ratio=0.3)
        admitted = pinned_spec.reserve_for_prefetch(ExpertKey(1, 0), 200)
        self.assertIsNotNone(admitted)
        pinned_spec.pin(ExpertKey(1, 0))
        pinned_before = [
            (id(entry), entry.key, entry.state, entry.pin_count, entry.speculative)
            for entry in pinned_spec.all_entries()
        ]
        # The pinned speculative page already fills the pollution cap.
        self.assertIsNone(pinned_spec.reserve_for_prefetch(ExpertKey(1, 1), 200))
        pinned_after = [
            (id(entry), entry.key, entry.state, entry.pin_count, entry.speculative)
            for entry in pinned_spec.all_entries()
        ]
        self.assertEqual(pinned_before, pinned_after)

    def test_adversarial_predictor_does_not_evict_protected_or_pinned(self) -> None:
        budget = 3 * EXPERT_NBYTES
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=budget,
                protected_ratio=0.7,
                prefetch_pollution_cap_ratio=0.5,
                max_prefetches_per_layer=2,
                enable_prefetch=True,
            ),
            predictor=_ScriptedPredictor([3, 4], layer_id=0),
        )
        try:
            for expert_id in range(5):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            hidden = torch.ones(1, HIDDEN)
            for expert_id in (0, 1):
                ids = torch.tensor([[expert_id]])
                weights = torch.ones(1, 1)
                for _ in range(2):
                    manager.begin_request("warm")
                    manager.execute_moe_layer(0, hidden, ids, weights, "warm", top_k=1)
                    manager.end_request("warm")
            manager.begin_request("probation")
            manager.fetch_experts(0, [2], "probation")
            manager.release_experts(0, [2], "probation")
            manager.end_request("probation")
            self.assertIn(ExpertKey(0, 2), manager.cache.probation)
            manager.begin_request("pin")
            manager.fetch_experts(0, [0, 1], "pin")
            issued = manager.prefetch_next_layer(
                PredictionContext(
                    current_layer_id=0,
                    next_layer_id=0,
                    hidden_states=hidden,
                    top_k=2,
                )
            )
            self.assertTrue(issued)
            for expert_id in (0, 1):
                entry = manager.cache.get_entry(ExpertKey(0, expert_id))
                self.assertIsNotNone(entry)
                assert entry is not None
                self.assertEqual(entry.state, PageState.PROTECTED)
                self.assertGreaterEqual(entry.pin_count, 1)
            self.assertIsNone(manager.cache.get_entry(ExpertKey(0, 2)))
            _assert_budget(self, manager)
            manager.end_request("pin")
        finally:
            manager.close()

    def test_prefetch_throttles_on_layer_cap_and_inflight_bytes(self) -> None:
        layer_cap = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES * 8,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                max_inflight_h2d_bytes=10**9,
            ),
            predictor=_ScriptedPredictor([0, 1, 2]),
        )
        try:
            for expert_id in range(3):
                layer_cap.register_expert(0, expert_id, make_expert(expert_id))
            layer_cap.finalize_loading()
            issued = layer_cap.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=3)
            )
            snap = layer_cap.telemetry.snapshot()
            self.assertEqual(len(issued), 1)
            self.assertEqual(snap.prefetches_issued, 1)
            self.assertEqual(snap.prefetches_throttled, 2)
        finally:
            layer_cap.close()

        inflight = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES * 8,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
                max_inflight_h2d_bytes=EXPERT_NBYTES,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0, 1]),
        )
        try:
            for expert_id in range(2):
                inflight.register_expert(0, expert_id, make_expert(10 + expert_id))
            inflight.finalize_loading()
            issued = inflight.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=2)
            )
            snap = inflight.telemetry.snapshot()
            self.assertEqual(len(issued), 1)
            self.assertEqual(snap.prefetches_issued, 1)
            self.assertGreaterEqual(snap.prefetches_throttled, 1)
            self.assertEqual(inflight.inflight_h2d_bytes, EXPERT_NBYTES)
        finally:
            inflight.close()

    def test_stream_pool_close_is_idempotent(self) -> None:
        backend = CPUDeviceBackend()
        pool = StreamPool(backend)
        self.assertEqual(pool.h2d_stream.name, "h2d")
        self.assertEqual(pool.d2d_stream.name, "d2d")
        self.assertEqual(pool.compute_stream.name, "compute")
        identities = {
            id(pool.compute_stream),
            id(pool.h2d_stream),
            id(pool.d2d_stream),
        }
        self.assertEqual(len(identities), 3)
        self.assertEqual(pool.active_stream_count, 3)
        pool.close()
        self.assertEqual(pool.active_stream_count, 0)
        pool.close()
        self.assertEqual(pool.active_stream_count, 0)
        self.assertTrue(pool.closed)

        manager = ExpertOffloadManager(make_config())
        try:
            self.assertEqual(manager.stream_pool.active_stream_count, 3)
        finally:
            manager.close()
            manager.close()
        self.assertEqual(manager.stream_pool.active_stream_count, 0)

    def test_event_pool_does_not_reuse_incomplete_events(self) -> None:
        pending = CPUEventHandle(pending=True)
        self.assertFalse(pending.auto_complete)
        self.assertTrue(pending.query())
        backend = CPUDeviceBackend(auto_complete_events=False)
        stream = backend.create_stream("h2d")
        pending.record(stream)
        self.assertFalse(pending.query())
        pending.mark_completed()
        self.assertTrue(pending.query())

        pool = EventPool(backend, initial_size=1, max_size=3)
        try:
            first = pool.acquire()
            first.record(stream)
            self.assertFalse(first.query())
            pool.release(first)
            self.assertEqual(pool.in_use_count, 1)
            self.assertEqual(pool.free_count, 0)
            second = pool.acquire()
            self.assertIsNot(second, first)
            self.assertFalse(first.query())
            second.record(stream)
            third = pool.acquire()
            third.record(stream)
            self.assertEqual(pool.total_created, pool.max_size)
            with self.assertRaises(EventPoolExhaustedError):
                pool.acquire()
            first.mark_completed()
            recycled = pool.acquire()
            self.assertIs(recycled, first)
            self.assertGreaterEqual(pool.reuse_count, 1)
            self.assertTrue(recycled.query())
        finally:
            pool.close()
        self.assertEqual(pool.in_use_count, 0)
        pool.close()
        self.assertEqual(pool.in_use_count, 0)

    def test_prefetch_throttles_on_event_pool_exhaustion(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES * 4,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
                event_pool_initial_size=1,
                event_pool_max_size=1,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0, 1]),
        )
        try:
            for expert_id in range(2):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            issued = manager.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=2)
            )
            snap = manager.telemetry.snapshot()
            self.assertEqual(issued, [ExpertKey(0, 0)])
            self.assertEqual(snap.prefetches_issued, 1)
            self.assertGreaterEqual(snap.prefetches_throttled, 1)
            self.assertIsNone(manager.cache.get_entry(ExpertKey(0, 1)))
            self.assertIsNotNone(manager.cache.get_entry(ExpertKey(0, 0)))
        finally:
            manager.close()
        self.assertEqual(manager.event_pool.in_use_count, 0)

    def test_accelerator_wait_does_not_complete_event_and_d2d_releases_it(
        self,
    ) -> None:
        class RawEvent:
            def __init__(self) -> None:
                self.done = False
                self.waits = 0
                self.syncs = 0
                self.records = 0

            def query(self) -> bool:
                return self.done

            def record(self, stream: object) -> None:
                del stream
                self.records += 1

            def wait(self, stream: object) -> None:
                del stream
                self.waits += 1

            def synchronize(self) -> None:
                self.syncs += 1
                self.done = True

        class RawStream:
            def synchronize(self) -> None:
                return None

            def wait_stream(self, other: object) -> None:
                del other

        backend = CPUDeviceBackend()
        source = backend.create_stream("src")
        source.raw = RawStream()
        destination = backend.create_stream("dst")
        destination.raw = RawStream()
        direct_raw = RawEvent()
        direct = TorchAcceleratorEventHandle(direct_raw)
        direct.record(source)
        self.assertFalse(direct.query())
        direct.wait_on_stream(destination)
        self.assertFalse(direct.query())
        self.assertEqual(direct_raw.syncs, 0)
        self.assertEqual(direct_raw.waits, 1)

        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
                enable_prefetch=False,
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            manager.begin_request("accel")
            manager.fetch_experts(0, [0], "accel")
            raw = RawEvent()
            event = TorchAcceleratorEventHandle(raw)
            marks = {"count": 0}
            original = event.mark_completed

            def counting_mark() -> None:
                marks["count"] += 1
                original()

            event.mark_completed = counting_mark  # type: ignore[method-assign]
            released: list[object] = []
            inner_pool = manager.event_pool

            class RecordingPool:
                def acquire(self) -> TorchAcceleratorEventHandle:
                    return event

                def release(self, handle: object) -> None:
                    released.append(handle)
                    inner_pool.release(handle)

                def close(self) -> None:
                    inner_pool.close()

            manager.event_pool = RecordingPool()  # type: ignore[assignment]
            manager.stream_pool.d2d_stream.raw = RawStream()
            manager.stream_pool.compute_stream.raw = RawStream()
            staged = manager.stage_experts_d2d(0, [0])
            self.assertIn(0, staged)
            self.assertEqual(released, [event])
            self.assertEqual(marks["count"], 0)
            self.assertFalse(event.query())
            self.assertEqual(raw.syncs, 0)
            self.assertEqual(raw.waits, 1)
            snap = manager.telemetry.snapshot()
            self.assertEqual(snap.d2d_bytes, EXPERT_NBYTES)
            self.assertEqual(snap.d2d_transfers, 1)
            _assert_budget(self, manager)
            manager.end_request("accel")
        finally:
            manager.close()

    def test_overlapping_pins_survive_end_request(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
            )
        )
        try:
            for expert_id in range(3):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            manager.begin_request("req_a")
            manager.begin_request("req_b")
            manager.fetch_experts(0, [0, 1], "req_a")
            manager.fetch_experts(0, [1, 2], "req_b")
            table = manager.layer_tables[0]
            self.assertGreaterEqual(table.resident_count, 3)
            self.assertGreaterEqual(table.pinned_count, 3)
            shared = manager.cache.get_entry(ExpertKey(0, 1))
            assert shared is not None
            self.assertEqual(shared.pin_count, 2)
            manager.end_request("req_a")
            self.assertNotIn("req_a", manager._requests)
            self.assertEqual(manager.cache.get_entry(ExpertKey(0, 0)).pin_count, 0)
            self.assertEqual(shared.pin_count, 1)
            self.assertEqual(manager.cache.get_entry(ExpertKey(0, 2)).pin_count, 1)
            self.assertGreaterEqual(table.pinned_count, 2)
            manager.end_request("req_b")
            self.assertEqual(shared.pin_count, 0)
            self.assertEqual(table.pinned_count, 0)
            manager.end_request("req_b")
        finally:
            manager.close()

    def test_request_scope_unpins_on_exception(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                enable_prefetch=False, device_memory_budget_bytes=2 * EXPERT_NBYTES
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            with self.assertRaises(RuntimeError), manager.request_scope("req_x"):
                manager.fetch_experts(0, [0], "req_x")
                raise RuntimeError("boom")
            self.assertNotIn("req_x", manager._requests)
            self.assertTrue(
                all(entry.pin_count == 0 for entry in manager.cache.all_entries())
            )
            self.assertEqual(manager.cache.get_entry(ExpertKey(0, 0)).pin_count, 0)
        finally:
            manager.close()

    def test_concurrent_requests_do_not_leak_pins(self) -> None:
        experts = 4
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=experts * EXPERT_NBYTES,
                enable_prefetch=False,
            )
        )
        try:
            for expert_id in range(experts):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            manager.begin_request("warm")
            manager.fetch_experts(0, list(range(experts)), "warm")
            manager.end_request("warm")
            errors: list[BaseException] = []

            def worker(index: int) -> None:
                request_id = f"thread-{index}"
                try:
                    with manager.request_scope(request_id):
                        manager.fetch_experts(0, [index % experts], request_id)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])
            self.assertEqual(manager._requests, {})
            self.assertTrue(
                all(entry.pin_count == 0 for entry in manager.cache.all_entries())
            )
        finally:
            manager.close()

    def test_custom_and_null_predictors(self) -> None:
        class FixedPredictor(ExpertPredictor):
            def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
                return [PredictedExpert(ExpertKey(ctx.current_layer_id + 1, 7), 0.8)]

        self.assertEqual(
            NullPredictor().predict(PredictionContext(current_layer_id=4)), []
        )
        predicted = FixedPredictor().predict(
            PredictionContext(current_layer_id=1, top_k=1)
        )
        self.assertEqual(len(predicted), 1)
        self.assertEqual(predicted[0].key, ExpertKey(2, 7))
        self.assertEqual(predicted[0].confidence, 0.8)
        self.assertIsInstance(FixedPredictor(), ExpertPredictor)

    def test_router_lookahead_layouts_and_confidence(self) -> None:
        weight = torch.full((4, HIDDEN), -2.0)
        weight[2, :] = 3.0
        hidden_1d = torch.ones(HIDDEN)
        hidden_2d = torch.zeros(3, HIDDEN)
        hidden_2d[-1] = 1
        hidden_3d = torch.zeros(2, 3, HIDDEN)
        hidden_3d[:, -1, :] = 1
        predictor = RouterLookaheadPredictor(min_confidence=0.15, max_prefetches=2)
        for hidden in (hidden_1d, hidden_2d, hidden_3d):
            predicted = predictor.predict(
                PredictionContext(
                    current_layer_id=0,
                    next_layer_id=1,
                    hidden_states=hidden,
                    router_weights_by_layer={1: weight},
                    top_k=2,
                )
            )
            self.assertGreaterEqual(len(predicted), 1)
            self.assertEqual(predicted[0].key, ExpertKey(1, 2))
            confidences = [item.confidence for item in predicted]
            self.assertEqual(confidences, sorted(confidences, reverse=True))

        transposed = predictor.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=3,
                hidden_states=hidden_1d,
                router_weights_by_layer={3: weight.t().contiguous()},
                top_k=2,
            )
        )
        self.assertEqual(transposed[0].key, ExpertKey(3, 2))
        self.assertEqual(tuple(weight.t().shape), (HIDDEN, 4))

        strict = RouterLookaheadPredictor(min_confidence=0.9, max_prefetches=4)
        filtered = strict.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=hidden_1d,
                router_weights_by_layer={1: weight},
                top_k=4,
            )
        )
        self.assertTrue(filtered)
        self.assertTrue(all(item.confidence >= 0.9 for item in filtered))
        self.assertEqual([item.key.expert_id for item in filtered], [2])

    def test_router_lookahead_history_fallback(self) -> None:
        predictor = RouterLookaheadPredictor(min_confidence=0.15, max_prefetches=2)
        predictor.update(0, [1])
        predictor.update(1, [3, 3, 3])
        from_transition = predictor.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=None,
                top_k=2,
            )
        )
        self.assertTrue(from_transition)
        self.assertEqual(from_transition[0].key, ExpertKey(1, 3))

        fresh = RouterLookaheadPredictor(min_confidence=0.15, max_prefetches=2)
        from_history = fresh.predict(
            PredictionContext(
                current_layer_id=2,
                next_layer_id=3,
                hidden_states=torch.ones(HIDDEN),
                recent_history={3: [4, 4, 5]},
                top_k=2,
            )
        )
        self.assertEqual(from_history[0].key, ExpertKey(3, 4))
        self.assertGreater(from_history[0].confidence, from_history[-1].confidence)

        empty = fresh.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=torch.empty(0, HIDDEN),
                router_weights_by_layer={1: torch.eye(HIDDEN)},
                top_k=1,
            )
        )
        self.assertEqual(empty, [])
        self.assertEqual(
            fresh.predict(PredictionContext(current_layer_id=0, top_k=0)), []
        )

    def test_multilayer_outputs_match_dense_reference(self) -> None:
        torch.manual_seed(1)
        layers = 3
        experts = 4
        weights = {
            (layer, expert_id): make_expert(layer * 10 + expert_id)
            for layer in range(layers)
            for expert_id in range(experts)
        }
        hidden = torch.randn(3, HIDDEN)
        topk_ids = torch.tensor([[0, 2], [1, -1], [2, 0]])
        topk_weights = torch.tensor([[0.6, 0.4], [1.0, 0.0], [0.3, 0.7]])

        def run(predictor: ExpertPredictor) -> torch.Tensor:
            manager = ExpertOffloadManager(
                make_config(
                    device_memory_budget_bytes=EXPERT_NBYTES * 16,
                    enable_prefetch=True,
                    prefetch_pollution_cap_ratio=1.0,
                ),
                predictor=predictor,
            )
            try:
                for (layer, expert_id), tensors in weights.items():
                    manager.register_expert(layer, expert_id, tensors)
                manager.finalize_loading()
                output = hidden
                manager.begin_request("parity")
                for layer in range(layers):
                    output = manager.execute_moe_layer(
                        layer,
                        output,
                        topk_ids,
                        topk_weights,
                        "parity",
                        top_k=2,
                    )
                manager.end_request("parity")
                self.assertEqual(manager.telemetry.snapshot().runtime_disk_reads, 0)
                return output
            finally:
                manager.close()

        reference = hidden
        for layer in range(layers):
            reference = swiglu_moe(
                reference,
                topk_ids,
                topk_weights,
                {
                    expert_id: weights[(layer, expert_id)]
                    for expert_id in range(experts)
                },
            )
        on_demand = run(NullPredictor())
        lookahead = run(RouterLookaheadPredictor(min_confidence=0.0, max_prefetches=2))
        self.assertTrue(torch.equal(on_demand, reference))
        self.assertTrue(torch.equal(lookahead, reference))
        self.assertEqual((on_demand - reference).abs().max().item(), 0.0)
        self.assertEqual((lookahead - on_demand).abs().max().item(), 0.0)

    def test_empty_batch_and_negative_padding_match_reference(self) -> None:
        empty = torch.randn(0, HIDDEN)
        empty_ids = torch.zeros(0, 2, dtype=torch.long)
        empty_weights = torch.zeros(0, 2)
        empty_out = swiglu_moe(empty, empty_ids, empty_weights, {0: make_expert(0)})
        self.assertEqual(tuple(empty_out.shape), (0, HIDDEN))
        self.assertTrue(torch.equal(empty_out, torch.zeros(0, HIDDEN)))

        hidden = torch.randn(2, HIDDEN)
        topk_ids = torch.tensor([[0, -1], [-1, 1]])
        topk_weights = torch.tensor([[0.75, 0.25], [0.1, 0.9]])
        tensors = {0: make_expert(3), 1: make_expert(4)}
        reference = swiglu_moe(hidden, topk_ids, topk_weights, tensors)

        manager = ExpertOffloadManager(
            make_config(
                enable_prefetch=False, device_memory_budget_bytes=4 * EXPERT_NBYTES
            )
        )
        try:
            for expert_id, payload in tensors.items():
                manager.register_expert(0, expert_id, payload)
            manager.finalize_loading()
            manager.begin_request("pad")
            padded = manager.execute_moe_layer(
                0, hidden, topk_ids, topk_weights, "pad", top_k=2
            )
            empty_exec = manager.execute_moe_layer(
                0, empty, empty_ids, empty_weights, "pad", top_k=2
            )
            manager.end_request("pad")
        finally:
            manager.close()
        self.assertTrue(torch.equal(padded, reference))
        self.assertEqual((padded - reference).abs().max().item(), 0.0)
        self.assertTrue(torch.equal(empty_exec, torch.zeros(0, HIDDEN)))

    def test_virtual_clock_overlap_reduces_exposed_wait(self) -> None:
        layers = 4
        bandwidth = float(EXPERT_NBYTES)
        weight = torch.full((1, HIDDEN), -1.0)
        weight[0] = 5.0

        def run(predictor: ExpertPredictor) -> tuple[object, int]:
            manager = ExpertOffloadManager(
                make_config(
                    device_memory_budget_bytes=layers * EXPERT_NBYTES,
                    protected_ratio=0.6,
                    prefetch_pollution_cap_ratio=1.0,
                    max_prefetches_per_layer=2,
                    enable_prefetch=True,
                    enable_d2d_staging=False,
                    h2d_bandwidth_bytes_per_ms=bandwidth,
                    auto_complete_events=True,
                ),
                predictor=predictor,
            )
            try:
                for layer in range(layers):
                    manager.register_expert(layer, 0, make_expert(1000 + layer))
                    manager.register_expert(layer, 1, make_expert(2000 + layer))
                manager.finalize_loading()
                hidden = torch.ones(1, HIDDEN)
                topk_ids = torch.tensor([[0]])
                topk_weights = torch.tensor([[1.0]])
                for step in range(2):
                    request_id = f"step-{step}"
                    manager.begin_request(request_id)
                    for layer in range(layers):
                        next_layer = layer + 1 if layer + 1 < layers else None
                        manager.execute_moe_layer(
                            layer,
                            hidden,
                            topk_ids,
                            topk_weights,
                            request_id,
                            router_weight=weight,
                            next_layer_id=next_layer,
                            next_router_weight=weight
                            if next_layer is not None
                            else None,
                            top_k=1,
                            simulate_overlap_work_ms=2.0,
                        )
                    manager.end_request(request_id)
                sync_count = manager.stream_pool.compute_stream.synchronize_count
                snap = manager.telemetry.snapshot()
                print(manager.telemetry.format_report(type(predictor).__name__))
                _assert_budget(self, manager)
                self.assertEqual(snap.runtime_disk_reads, 0)
                return snap, sync_count
            finally:
                manager.close()

        lookahead, lookahead_sync = run(
            RouterLookaheadPredictor(min_confidence=0.05, max_prefetches=2)
        )
        baseline, _baseline_sync = run(NullPredictor())
        self.assertGreater(baseline.exposed_wait_time_ms, 0.0)
        self.assertLessEqual(
            lookahead.exposed_wait_time_ms, baseline.exposed_wait_time_ms * 0.9
        )
        self.assertGreater(lookahead.cache_hit_rate, baseline.cache_hit_rate)
        self.assertGreater(lookahead.overlapped_transfer_time_ms, 0.0)
        self.assertEqual(lookahead_sync, 0)

    def test_adapter_discover_and_from_model(self) -> None:
        torch.manual_seed(0)

        class Expert(nn.Module):
            def __init__(self, seed: int) -> None:
                super().__init__()
                tensors = make_expert(seed)
                self.w13_weight = tensors["w13_weight"]
                self.w2_weight = tensors["w2_weight"]

        class Modular(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.experts = nn.ModuleList([Expert(10 + i) for i in range(3)])
                self.gate = nn.Linear(HIDDEN, 3, bias=False)
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.weight[0] = 4

        class Fused(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w13_weight = torch.randn(2, 2 * INTERMEDIATE, HIDDEN)
                self.w2_weight = torch.randn(2, HIDDEN, INTERMEDIATE)
                self.experts = nn.ModuleList([Expert(50), Expert(51)])
                self.gate = nn.Linear(HIDDEN, 2, bias=False)
                with torch.no_grad():
                    self.gate.weight.zero_()
                    self.gate.weight[1] = 4

        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fused = Fused()
                self.modular = Modular()

        model = Model()
        found = discover_moe_layers(model)
        self.assertEqual(found, [model.fused, model.modular])
        child_ids = {id(expert) for expert in model.modular.experts} | {
            id(expert) for expert in model.fused.experts
        }
        self.assertTrue(all(id(module) not in child_ids for module in found))

        fused_w13 = model.fused.w13_weight.detach().clone()
        fused_w2 = model.fused.w2_weight.detach().clone()
        modular_experts = [
            {
                "w13_weight": expert.w13_weight.detach().clone(),
                "w2_weight": expert.w2_weight.detach().clone(),
            }
            for expert in model.modular.experts
        ]
        gates = [
            model.fused.gate.weight.detach().clone(),
            model.modular.gate.weight.detach().clone(),
        ]
        adapter = AscendPagedMoEAdapter.from_model(
            model,
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES * 16,
                enable_prefetch=False,
            ),
            predictor=NullPredictor(),
            top_k=1,
        )
        try:
            self.assertEqual(adapter.manager.host_registry.num_experts(0), 2)
            self.assertEqual(adapter.manager.host_registry.num_experts(1), 3)
            hidden = torch.ones(2, HIDDEN)
            output = adapter.forward_model(hidden, None, None, "adapt", 0.0)
            reference = hidden
            stacked = [
                (fused_w13, fused_w2, gates[0], 2),
            ]
            for layer_index, (w13, w2, gate, count) in enumerate(stacked):
                del layer_index
                ids, router_weights = _route_reference(reference, gate, 1)
                reference = swiglu_moe(
                    reference,
                    ids,
                    router_weights,
                    {
                        expert_id: {
                            "w13_weight": w13[expert_id],
                            "w2_weight": w2[expert_id],
                        }
                        for expert_id in range(count)
                    },
                )
            ids, router_weights = _route_reference(reference, gates[1], 1)
            modular_map = {
                expert_id: tensors for expert_id, tensors in enumerate(modular_experts)
            }
            reference = swiglu_moe(reference, ids, router_weights, modular_map)
            self.assertTrue(torch.equal(output, reference))
            self.assertEqual((output - reference).abs().max().item(), 0.0)
            snap = adapter.manager.telemetry.snapshot()
            self.assertEqual(snap.runtime_disk_reads, 0)
            self.assertLessEqual(
                snap.peak_device_memory_bytes,
                adapter.config.device_memory_budget_bytes,
            )
        finally:
            adapter.close()

    def test_package_exports_paged_moe_api(self) -> None:
        from sglang.srt.layers.moe import (
            AscendPagedMoEAdapter,
            ExpertOffloadManager,
            PagedMoEConfig,
            discover_moe_layers,
        )

        self.assertIs(AscendPagedMoEAdapter, _LOCAL_ADAPTER)
        self.assertIs(ExpertOffloadManager, _LOCAL_MANAGER)
        self.assertIs(PagedMoEConfig, _LOCAL_CONFIG)
        self.assertIs(discover_moe_layers, _LOCAL_DISCOVER)

    def test_coordinator_allocates_by_heat_and_load(self) -> None:
        self.assertTrue(
            issubclass(HeatLoadBudgetCoordinator, MultiDeviceCacheCoordinator)
        )
        coordinator = HeatLoadBudgetCoordinator()
        cold = DeviceLoadSnapshot(0, 0.9, 0, 10, 1000, {ExpertKey(0, 0): 0.0})
        hot = DeviceLoadSnapshot(1, 0.1, 0, 10, 1000, {ExpertKey(0, 1): 9.0})
        plans = coordinator.allocate_budgets([cold, hot], 1000, min_budget_per_device=0)
        allocated = {
            plan.device_id: plan.allocated_budget_bytes for plan in plans.values()
        }
        self.assertEqual(sum(allocated.values()), 1000)
        self.assertGreater(allocated[1], allocated[0])
        self.assertEqual(allocated[0], 55)
        self.assertEqual(allocated[1], 945)
        self.assertTrue(plans[1].hot_experts)

        clamped = coordinator.allocate_budgets(
            [cold, hot],
            1000,
            min_budget_per_device=100,
            max_budget_per_device=600,
        )
        clamped_bytes = {
            plan.device_id: plan.allocated_budget_bytes for plan in clamped.values()
        }
        self.assertEqual(sum(clamped_bytes.values()), 1000)
        self.assertTrue(all(100 <= value <= 600 for value in clamped_bytes.values()))
        self.assertEqual(clamped_bytes[1], 600)
        self.assertEqual(clamped_bytes[0], 400)
        self.assertIn("allocated=", clamped[1].rationale)

    def test_coordinator_recommends_d2d_migrations(self) -> None:
        coordinator = HeatLoadBudgetCoordinator()
        cold = DeviceLoadSnapshot(0, 0.05, 0, 10, 1000, {})
        hot = DeviceLoadSnapshot(
            1,
            0.95,
            4,
            900,
            1000,
            {
                ExpertKey(0, 2): 3.0,
                ExpertKey(0, 1): 1.0,
                ExpertKey(1, 0): 0.2,
            },
        )
        moves = coordinator.recommend_d2d_migrations([cold, hot])
        self.assertTrue(moves)
        self.assertLessEqual(len(moves), 4)
        self.assertTrue(
            all(move.src_device == 1 and move.dst_device == 0 for move in moves)
        )
        self.assertEqual(
            [move.key for move in moves],
            [ExpertKey(0, 2), ExpertKey(0, 1), ExpertKey(1, 0)],
        )
        self.assertTrue(all(move.reason for move in moves))
        self.assertEqual(coordinator.recommend_d2d_migrations([cold]), [])

    def test_telemetry_counters_report_and_single_useless_prefetch(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                enable_prefetch=False,
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.register_expert(0, 1, make_expert(1))
            manager.finalize_loading()
            manager.begin_request("tel")
            manager.fetch_experts(0, [0], "tel")
            manager.fetch_experts(0, [0], "tel")
            manager.fetch_experts(0, [1], "tel")
            manager.end_request("tel")
            snap = manager.telemetry.snapshot()
        finally:
            manager.close()
        self.assertEqual(snap.cache_hits, 1)
        self.assertEqual(snap.cache_misses, 2)
        self.assertEqual(snap.cache_hit_rate, 1.0 / 3.0)
        self.assertEqual(snap.h2d_bytes, 2 * EXPERT_NBYTES)
        self.assertEqual(snap.h2d_transfers, 2)
        self.assertEqual(snap.d2d_bytes, 0)
        self.assertEqual(snap.d2d_transfers, 0)
        report = manager.telemetry.format_report()
        self.assertTrue(report.startswith("PagedMoE Telemetry\n"))
        self.assertTrue(report.endswith("\n"))
        for label in (
            "cache_hit_rate:",
            "prefetch_accuracy:",
            "useless_prefetches:",
            "h2d_bytes:",
            "d2d_bytes:",
            "exposed_wait_time_ms:",
            "runtime_disk_reads:",
        ):
            self.assertIn(label, report)
        payload = manager.telemetry.to_dict()
        self.assertEqual(payload["cache_hits"], 1)
        self.assertEqual(payload["cache_misses"], 2)
        self.assertEqual(payload["cache_hit_rate"], snap.cache_hit_rate)
        self.assertEqual(payload["h2d_bytes"], snap.h2d_bytes)
        self.assertEqual(set(payload), set(snap.__dataclass_fields__))

        evicted = _prefetch_then(
            lambda mgr: (
                mgr.begin_request("use"),
                mgr.fetch_experts(0, [0], "use"),
                mgr.fetch_experts(0, [1], "use"),
                mgr.end_request("use"),
            )
        )
        self.assertEqual(evicted.useless_prefetches, 1)
        closed = _prefetch_then(lambda mgr: None)
        self.assertEqual(closed.useless_prefetches, 1)

        consumed = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
            ),
            predictor=_ScriptedPredictor([0]),
        )
        try:
            consumed.register_expert(0, 0, make_expert(7))
            consumed.finalize_loading()
            consumed.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
            )
            consumed.begin_request("hit")
            consumed.fetch_experts(0, [0], "hit")
            consumed.end_request("hit")
            hit_snap = consumed.telemetry.snapshot()
            self.assertEqual(hit_snap.prefetches_hit, 1)
            self.assertEqual(hit_snap.useless_prefetches, 0)
            self.assertEqual(hit_snap.prefetch_accuracy, 1.0)
            self.assertEqual(hit_snap.h2d_bytes, EXPERT_NBYTES)
        finally:
            consumed.close()
        self.assertEqual(consumed.telemetry.snapshot().useless_prefetches, 0)

    def test_router_aligns_weight_dtype_and_device(self) -> None:
        hidden = torch.ones(2, HIDDEN, dtype=torch.float32)
        weight = torch.zeros(4, HIDDEN, dtype=torch.float64)
        weight[1] = 4.0
        calls: list[dict[str, object]] = []
        original = torch.Tensor.to

        def spy(tensor: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            calls.append(dict(kwargs))
            return original(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", spy):
            expert_ids, _scores = _route_tokens(hidden, weight, 1)
        self.assertEqual(int(expert_ids[0]), 1)
        self.assertTrue(
            any(
                item.get("dtype") is torch.float32
                and item.get("device") == hidden.device
                for item in calls
            )
        )
        predictor = RouterLookaheadPredictor(min_confidence=0.05, max_prefetches=1)
        predicted = predictor.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=hidden[:1].to(dtype=torch.float16),
                router_weights_by_layer={1: weight},
                top_k=1,
            )
        )
        self.assertEqual(predicted[0].key, ExpertKey(1, 1))

    def test_router_lookahead_unions_multitoken_experts(self) -> None:
        hidden = torch.zeros(2, 4)
        hidden[0, 0] = 1.0
        hidden[1, 1] = 1.0
        weight = torch.zeros(3, 4)
        weight[1, 0] = 6.0
        weight[2, 1] = 6.0
        predictor = RouterLookaheadPredictor(min_confidence=0.2, max_prefetches=2)
        predicted = predictor.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=hidden,
                router_weights_by_layer={1: weight},
                top_k=1,
            )
        )
        self.assertEqual({item.key.expert_id for item in predicted}, {1, 2})
        batched = predictor.predict(
            PredictionContext(
                current_layer_id=0,
                next_layer_id=1,
                hidden_states=hidden.view(1, 2, 4),
                router_weights_by_layer={1: weight},
                top_k=1,
            )
        )
        self.assertEqual({item.key.expert_id for item in batched}, {1, 2})

    def test_router_lookahead_isolates_request_history(self) -> None:
        predictor = RouterLookaheadPredictor(min_confidence=0.15, max_prefetches=1)
        errors: list[BaseException] = []

        def churn(request_id: str, source: int, dest: int) -> None:
            try:
                for _ in range(30):
                    predictor.update(0, [source], request_id=request_id)
                    predictor.update(1, [dest], request_id=request_id)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=churn, args=("req-a", 1, 3)),
            threading.Thread(target=churn, args=("req-b", 2, 4)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

        def chosen(request_id: str) -> int:
            found = predictor.predict(
                PredictionContext(
                    current_layer_id=0,
                    next_layer_id=1,
                    request_id=request_id,
                    top_k=1,
                )
            )
            self.assertTrue(found)
            return found[0].key.expert_id

        self.assertEqual(chosen("req-a"), 3)
        self.assertEqual(chosen("req-b"), 4)
        transitions_a = predictor._transitions["req-a"]
        transitions_b = predictor._transitions["req-b"]
        self.assertIn(3, transitions_a[(0, 1)])
        self.assertNotIn(4, transitions_a[(0, 1)])
        self.assertIn(4, transitions_b[(0, 2)])
        self.assertNotIn(3, transitions_b[(0, 2)])

    def test_two_arg_predictor_update_still_runs(self) -> None:
        class TwoArgPredictor(ExpertPredictor):
            def __init__(self) -> None:
                self.seen: list[tuple[int, list[int]]] = []

            def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
                del ctx
                return []

            def update(self, layer_id: int, actual_experts: list[int]) -> None:
                self.seen.append(
                    (layer_id, [int(expert_id) for expert_id in actual_experts])
                )

        predictor = TwoArgPredictor()
        manager = ExpertOffloadManager(
            make_config(enable_prefetch=False), predictor=predictor
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            manager.begin_request("compat")
            manager.execute_moe_layer(
                0,
                torch.ones(1, HIDDEN),
                torch.tensor([[0]]),
                torch.tensor([[1.0]]),
                "compat",
            )
            manager.end_request("compat")
        finally:
            manager.close()
        self.assertEqual(predictor.seen, [(0, [0])])

    def test_nested_request_scope_keeps_outer_pins(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                enable_prefetch=False,
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            with manager.request_scope("req"):
                manager.fetch_experts(0, [0], "req")
                entry = manager.cache.get_entry(ExpertKey(0, 0))
                assert entry is not None
                self.assertEqual(manager._requests["req"].scope_depth, 1)
                self.assertGreaterEqual(entry.pin_count, 1)
                with manager.request_scope("req"):
                    self.assertEqual(manager._requests["req"].scope_depth, 2)
                    manager.fetch_experts(0, [0], "req")
                    self.assertGreaterEqual(entry.pin_count, 2)
                self.assertIn("req", manager._requests)
                self.assertEqual(manager._requests["req"].scope_depth, 1)
                self.assertGreaterEqual(entry.pin_count, 2)
            self.assertNotIn("req", manager._requests)
            self.assertEqual(entry.pin_count, 0)
            manager.end_request("req")
            self.assertNotIn("req", manager._requests)
        finally:
            manager.close()

    def test_threaded_scope_fetch_prefetch_preserves_invariants(self) -> None:
        experts = 4
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=experts * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                enable_prefetch=True,
            ),
            predictor=_ScriptedPredictor([3], layer_id=0),
        )
        errors: list[BaseException] = []

        def worker(index: int) -> None:
            request_id = f"thread-{index}"
            try:
                with manager.request_scope(request_id):
                    manager.fetch_experts(0, [index % 3], request_id)
                    manager.prefetch_next_layer(
                        PredictionContext(
                            current_layer_id=0,
                            next_layer_id=0,
                            top_k=1,
                            request_id=request_id,
                        )
                    )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        try:
            for expert_id in range(experts):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            threads = [
                threading.Thread(target=worker, args=(index,)) for index in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=30)
                self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(manager._requests, {})
            self.assertTrue(
                all(entry.pin_count == 0 for entry in manager.cache.all_entries())
            )
            _assert_budget(self, manager)
            self.assertGreaterEqual(manager.cache.allocated_bytes, 0)
            self.assertGreaterEqual(manager.cache.speculative_bytes, 0)
        finally:
            manager.close()

    def test_staging_replacement_never_exceeds_live_budget(self) -> None:
        class LiveBackend(CPUDeviceBackend):
            def __init__(self) -> None:
                super().__init__()
                self.live_allocated_bytes = 0
                self.peak_live_allocated_bytes = 0

            def _note(self) -> None:
                self.peak_live_allocated_bytes = max(
                    self.peak_live_allocated_bytes, self.live_allocated_bytes
                )

            def allocate_device_tensor(self, shape, dtype):
                tensor = super().allocate_device_tensor(shape, dtype)
                nbytes = int(tensor.numel() * tensor.element_size())
                self.live_allocated_bytes += nbytes
                self._note()

                def _release(backend: LiveBackend = self, size: int = nbytes) -> None:
                    backend.live_allocated_bytes -= size
                    backend._note()

                weakref.finalize(tensor, _release)
                return tensor

        new_bytes = (16 * HIDDEN + HIDDEN * HIDDEN) * 4
        budget = EXPERT_NBYTES + new_bytes
        backend = LiveBackend()
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=budget,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
            ),
            backend=backend,
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            manager.begin_request("stage")
            manager.fetch_experts(0, [0], "stage")
            manager.stage_experts_d2d(0, [0])
            replacement = type("Replacement", (), {})()
            replacement.device_tensors = {
                "w13_weight": torch.empty(16, HIDDEN),
                "w2_weight": torch.empty(HIDDEN, HIDDEN),
            }
            slot = manager._staging_slots[0]
            self.assertTrue(manager._fit_staging_slot(slot, replacement))
            self.assertLessEqual(backend.peak_live_allocated_bytes, budget)
            self.assertEqual(slot.nbytes, new_bytes)
            self.assertEqual(
                manager.cache.allocated_bytes + manager.cache.reserved_staging_bytes,
                budget,
            )
            manager.end_request("stage")
        finally:
            manager.close()

    def test_demand_miss_evicts_probation_before_protected(self) -> None:
        """Demand misses drain unpinned probation before protected pages.

        Speculative prefetch never evicts protected or pinned pages. A demand
        miss evicts unpinned probation first, and only then demotes the oldest
        unpinned protected page. Pinned pages raise AllPagesPinnedError.
        """
        order: list[tuple[str, int]] = []
        cache = HierarchicalLRUCache(
            300,
            protected_ratio=0.9,
            on_evict=lambda entry: order.append(("evict", entry.key.expert_id)),
            on_demote=lambda entry: order.append(("demote", entry.key.expert_id)),
        )
        cache.reserve_for_demand(ExpertKey(0, 0), 100)
        cache.promote_on_hit(ExpertKey(0, 0))
        cache.reserve_for_demand(ExpertKey(0, 1), 100)
        cache.promote_on_hit(ExpertKey(0, 1))
        cache.reserve_for_demand(ExpertKey(0, 2), 100)
        self.assertIn(ExpertKey(0, 0), cache.protected)
        self.assertIn(ExpertKey(0, 2), cache.probation)
        order.clear()
        cache.reserve_for_demand(ExpertKey(0, 3), 100)
        self.assertEqual(order, [("evict", 2)])
        self.assertIn(ExpertKey(0, 0), cache.protected)
        self.assertIn(ExpertKey(0, 1), cache.protected)
        order.clear()
        cache.reserve_for_demand(ExpertKey(0, 4), 150)
        self.assertEqual(order, [("evict", 3), ("demote", 0), ("evict", 0)])
        self.assertIsNone(cache.get_entry(ExpertKey(0, 0)))
        self.assertIn(ExpertKey(0, 1), cache.protected)

        pinned = HierarchicalLRUCache(200, protected_ratio=0.5)
        pinned.reserve_for_demand(ExpertKey(1, 0), 100)
        pinned.reserve_for_demand(ExpertKey(1, 1), 100)
        pinned.pin(ExpertKey(1, 0))
        pinned.pin(ExpertKey(1, 1))
        with self.assertRaises(AllPagesPinnedError):
            pinned.reserve_for_demand(ExpertKey(1, 2), 100)
        self.assertEqual(pinned.get_entry(ExpertKey(1, 0)).pin_count, 1)
        self.assertEqual(pinned.get_entry(ExpertKey(1, 1)).pin_count, 1)
        self.assertEqual(pinned.allocated_bytes, 200)

    def test_prefetch_skips_inflight_without_synchronize(self) -> None:
        class AcceleratorEvent:
            def __init__(self) -> None:
                self.syncs = 0
                self.completed = False

            def query(self) -> bool:
                return self.completed

            def synchronize(self) -> None:
                self.syncs += 1
                self.completed = True

            def mark_completed(self) -> None:
                self.synchronize()

        cache = HierarchicalLRUCache(100, prefetch_pollution_cap_ratio=1.0)
        entry = cache.reserve_for_prefetch(ExpertKey(0, 0), 80)
        assert entry is not None
        event = AcceleratorEvent()
        entry.inflight_event = event
        admitted = cache.reserve_for_prefetch(ExpertKey(0, 1), 50)
        self.assertIsNone(admitted)
        self.assertEqual(event.syncs, 0)
        self.assertFalse(event.completed)
        self.assertIsNotNone(cache.get_entry(ExpertKey(0, 0)))
        self.assertEqual(cache.allocated_bytes, 80)

    def test_d2d_waits_for_prefetch_and_migrates_across_managers(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                enable_prefetch=True,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0]),
        )
        try:
            manager.register_expert(0, 0, make_expert(3))
            manager.finalize_loading()
            issued = manager.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
            )
            self.assertEqual(issued, [ExpertKey(0, 0)])
            entry = manager.cache.get_entry(ExpertKey(0, 0))
            assert entry is not None and entry.inflight_event is not None
            self.assertFalse(entry.inflight_event.query())
            waited: list[object] = []
            d2d = manager.stream_pool.d2d_stream
            original_wait = d2d.wait_event

            def spy(event: object) -> float:
                waited.append(event)
                return original_wait(event)

            d2d.wait_event = spy  # type: ignore[method-assign]
            staged = manager.stage_experts_d2d(0, [0])
            self.assertIn(0, staged)
            self.assertIn(entry.inflight_event, waited)
        finally:
            manager.close()

        source = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
            )
        )
        target = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
            )
        )
        tiny = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=max(1, EXPERT_NBYTES // 2),
                enable_prefetch=False,
            )
        )
        try:
            source.register_expert(0, 0, make_expert(4))
            source.finalize_loading()
            source.begin_request("src")
            source.fetch_experts(0, [0], "src")
            self.assertTrue(source.transfer_expert_d2d_to(target, 0, 0))
            copied = target.cache.get_entry(ExpertKey(0, 0))
            assert copied is not None and copied.device_tensors is not None
            original = source.cache.get_entry(ExpertKey(0, 0))
            assert original is not None and original.device_tensors is not None
            self.assertTrue(
                torch.equal(
                    original.device_tensors["w13_weight"],
                    copied.device_tensors["w13_weight"],
                )
            )
            self.assertGreaterEqual(source.telemetry.snapshot().d2d_transfers, 1)
            self.assertGreaterEqual(target.telemetry.snapshot().d2d_transfers, 1)
            before = target.telemetry.snapshot().d2d_transfers
            self.assertTrue(source.transfer_expert_d2d_to(target, 0, 0))
            self.assertEqual(target.telemetry.snapshot().d2d_transfers, before)
            hot = source.device_load_snapshot(
                device_id=1, used_compute_ratio=0.95, queue_depth=4
            )
            cold = target.device_load_snapshot(
                device_id=0, used_compute_ratio=0.05, queue_depth=0
            )
            moves = HeatLoadBudgetCoordinator().recommend_d2d_migrations([cold, hot])
            self.assertTrue(moves)
            self.assertTrue(
                all(move.src_device == 1 and move.dst_device == 0 for move in moves)
            )
            self.assertFalse(source.transfer_expert_d2d_to(tiny, 0, 0))
            self.assertEqual(tiny.cache.allocated_bytes, 0)
            self.assertIsNone(tiny.cache.get_entry(ExpertKey(0, 0)))
            source.end_request("src")
        finally:
            source.close()
            target.close()
            tiny.close()


def _prefetch_then(after_prefetch) -> object:
    manager = ExpertOffloadManager(
        make_config(
            device_memory_budget_bytes=2 * EXPERT_NBYTES,
            prefetch_pollution_cap_ratio=1.0,
            max_prefetches_per_layer=1,
            protected_ratio=0.6,
        ),
        predictor=_ScriptedPredictor([5]),
    )
    try:
        for expert_id in (0, 1, 5):
            manager.register_expert(0, expert_id, make_expert(20 + expert_id))
        manager.finalize_loading()
        manager.prefetch_next_layer(
            PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
        )
        after_prefetch(manager)
    finally:
        manager.close()
    return manager.telemetry.snapshot()


def _route_reference(
    hidden: torch.Tensor, weight: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden.float(), weight.float())
    probabilities = torch.softmax(logits, dim=-1)
    values, indices = torch.topk(probabilities, top_k, dim=-1)
    return indices, values


class TestPagedMoENegative(unittest.TestCase):
    def test_config_rejects_invalid_types(self) -> None:
        with self.assertRaises(TypeError):
            PagedMoEConfig(True)
        with self.assertRaises(TypeError):
            PagedMoEConfig(device_memory_budget_bytes=1024, device=123)
        with self.assertRaises(TypeError):
            PagedMoEConfig(device_memory_budget_bytes=1024, protected_ratio=True)
        with self.assertRaises(TypeError):
            PagedMoEConfig(device_memory_budget_bytes=1024, enable_prefetch=1)

    def test_config_rejects_invalid_ranges(self) -> None:
        with self.assertRaises(ValueError):
            PagedMoEConfig(0)
        with self.assertRaises(ValueError):
            PagedMoEConfig(-8)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, protected_ratio=0.0)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, protected_ratio=1.0)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, event_pool_initial_size=8, event_pool_max_size=4)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, h2d_bandwidth_bytes_per_ms=-0.1)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, d2d_bandwidth_bytes_per_ms=-1)
        with self.assertRaises(ValueError):
            PagedMoEConfig(128, device="not-a-real-device")

    def test_oversized_expert_does_not_increment_cache_misses(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES // 2,
                enable_prefetch=False,
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            manager.begin_request("big")
            with self.assertRaises(CacheBudgetExceededError):
                manager.fetch_experts(0, [0], "big")
            snap = manager.telemetry.snapshot()
            self.assertEqual(snap.cache_misses, 0)
            self.assertEqual(snap.cache_hits, 0)
            self.assertEqual(manager.cache.allocated_bytes, 0)
            manager.end_request("big")
        finally:
            manager.close()

    def test_all_pages_pinned_does_not_increment_cache_misses(self) -> None:
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
                enable_prefetch=False,
                enable_d2d_staging=False,
            )
        )
        try:
            for expert_id in range(3):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            manager.begin_request("full")
            manager.fetch_experts(0, [0, 1], "full")
            before = manager.telemetry.snapshot().cache_misses
            self.assertEqual(before, 2)
            with self.assertRaises(AllPagesPinnedError):
                manager.fetch_experts(0, [2], "full")
            self.assertEqual(manager.telemetry.snapshot().cache_misses, before)
            self.assertEqual(manager.cache.allocated_bytes, 2 * EXPERT_NBYTES)
            manager.end_request("full")
        finally:
            manager.close()

    def test_unknown_request_raises(self) -> None:
        manager = ExpertOffloadManager(make_config(enable_prefetch=False))
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.finalize_loading()
            with self.assertRaises(PagedMoEError):
                manager.fetch_experts(0, [0], "missing")
            with self.assertRaises(PagedMoEError):
                manager.execute_moe_layer(
                    0,
                    torch.ones(1, HIDDEN),
                    torch.tensor([[0]]),
                    torch.tensor([[1.0]]),
                    "missing",
                )
        finally:
            manager.close()

    def test_closed_manager_rejects_operations(self) -> None:
        manager = ExpertOffloadManager(make_config(enable_prefetch=False))
        manager.register_expert(0, 0, make_expert(0))
        manager.finalize_loading()
        manager.close()
        with self.assertRaises(PagedMoEError):
            manager.register_expert(0, 1, make_expert(1))
        with self.assertRaises(PagedMoEError):
            manager.fetch_experts(0, [0], "r")
        with self.assertRaises(PagedMoEError):
            manager.prefetch_next_layer(PredictionContext(current_layer_id=0))
        with self.assertRaises(PagedMoEError):
            manager.stage_experts_d2d(0, [0])
        manager.close()
        self.assertEqual(manager.stream_pool.active_stream_count, 0)
        self.assertEqual(manager.event_pool.in_use_count, 0)

    def test_runtime_disk_read_and_late_registration_raise(self) -> None:
        manager = ExpertOffloadManager(make_config())
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.guard_no_runtime_disk_read()
            self.assertEqual(manager.telemetry.snapshot().runtime_disk_reads, 0)
            manager.finalize_loading()
            with self.assertRaises(RuntimeDiskReadError):
                manager.guard_no_runtime_disk_read()
            with self.assertRaises(RuntimeDiskReadError):
                manager.register_expert(0, 1, make_expert(1))
            with self.assertRaises(RuntimeDiskReadError):
                manager.register_expert(0, 2, lambda: make_expert(2))
            snap = manager.telemetry.snapshot()
            self.assertEqual(snap.runtime_disk_reads, 0)
            self.assertEqual(manager.host_registry.runtime_disk_reads, 0)
            self.assertGreaterEqual(manager.host_registry.disk_read_attempts, 1)
        finally:
            manager.close()

    def test_duplicate_and_negative_ids_raise(self) -> None:
        manager = ExpertOffloadManager(make_config())
        try:
            manager.register_expert(0, 0, make_expert(0))
            with self.assertRaises(ValueError):
                manager.register_expert(0, 0, make_expert(0))
            with self.assertRaises(ValueError):
                manager.register_expert(-1, 0, make_expert(1))
            with self.assertRaises(ValueError):
                manager.register_expert(0, -3, make_expert(1))
            with self.assertRaises(ValueError):
                manager.register_expert(True, 0, make_expert(1))
            with self.assertRaises(TypeError):
                ExpertKey("layer", 0)
            with self.assertRaises(TypeError):
                ExpertKey(0, False)
        finally:
            manager.close()

    def test_non_tensor_and_empty_expert_payload_raise(self) -> None:
        manager = ExpertOffloadManager(make_config())
        try:
            with self.assertRaises(TypeError):
                manager.register_expert(0, 0, {"w13_weight": [1.0, 2.0]})
            with self.assertRaises(ValueError):
                manager.register_expert(0, 1, {})
            self.assertEqual(manager.host_registry.num_experts(0), 0)
        finally:
            manager.close()

    def test_copy_and_swiglu_reject_malformed_inputs(self) -> None:
        backend = CPUDeviceBackend()
        stream = backend.create_stream("h2d")
        source = torch.zeros(2, 2)
        with self.assertRaises(PagedMoEError):
            async_copy_tensor(source, torch.zeros(3, 2), stream)
        with self.assertRaises(PagedMoEError):
            async_copy_tensor(source, torch.zeros(2, 2, dtype=torch.float64), stream)

        hidden = torch.randn(2, 4)
        ids = torch.tensor([[0, 1], [1, 0]])
        weights = torch.tensor([[0.5, 0.5], [0.2, 0.8]])
        with self.assertRaises(PagedMoEError):
            swiglu_moe(hidden.unsqueeze(0), ids, weights, {})
        with self.assertRaises(PagedMoEError):
            swiglu_moe(hidden, ids[:1], weights[:1], {})
        with self.assertRaises(PagedMoEError):
            swiglu_moe(
                hidden,
                ids,
                weights,
                {
                    0: {"w13_weight": torch.randn(4, 4)},
                    1: {"w13_weight": torch.randn(4, 4)},
                },
            )
        with self.assertRaises(PagedMoEError):
            swiglu_moe(
                hidden,
                ids,
                weights,
                {
                    0: {
                        "w13_weight": torch.randn(3, 5),
                        "w2_weight": torch.randn(4, 2),
                    },
                    1: {
                        "w13_weight": torch.randn(3, 5),
                        "w2_weight": torch.randn(4, 2),
                    },
                },
            )

    def test_event_pool_exhausted_when_pending(self) -> None:
        backend = CPUDeviceBackend(auto_complete_events=False)
        pool = EventPool(backend, initial_size=2, max_size=2)
        stream = backend.create_stream("h2d")
        try:
            held = [pool.acquire(), pool.acquire()]
            for event in held:
                event.record(stream)
                self.assertFalse(event.query())
            with self.assertRaises(EventPoolExhaustedError):
                pool.acquire()
            self.assertEqual(pool.total_created, 2)
            self.assertEqual(pool.in_use_count, 2)
        finally:
            pool.close()
        self.assertEqual(pool.in_use_count, 0)

    def test_coordinator_rejects_invalid_inputs(self) -> None:
        coordinator = HeatLoadBudgetCoordinator()
        ok = DeviceLoadSnapshot(0, 0.2, 1, 4, 8, {})
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets([], 100)
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets([ok, ok], 100)
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets([DeviceLoadSnapshot(0, 1.5, 0, 0, 1, {})], 10)
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets([DeviceLoadSnapshot(0, -0.1, 0, 0, 1, {})], 10)
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [ok, DeviceLoadSnapshot(1, 0.0, 0, 0, 1, {})], 100, 60
            )
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [ok], 100, min_budget_per_device=20, max_budget_per_device=10
            )
        with self.assertRaises(TypeError):
            coordinator.allocate_budgets([object()], 10)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets([DeviceLoadSnapshot(0, 0.0, -1, 0, 1, {})], 10)
        self.assertEqual(coordinator.recommend_d2d_migrations([]), [])

    def test_predictor_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            RouterLookaheadPredictor(min_confidence=1.5)
        with self.assertRaises(TypeError):
            RouterLookaheadPredictor(max_prefetches=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RouterLookaheadPredictor(max_prefetches=-1)
        with self.assertRaises(ValueError):
            PredictionContext(current_layer_id=0, top_k=-1)
        predictor = RouterLookaheadPredictor()
        with self.assertRaises(ValueError):
            predictor.predict(
                PredictionContext(
                    current_layer_id=0,
                    next_layer_id=1,
                    hidden_states=torch.ones(4),
                    router_weights_by_layer={1: torch.ones(4)},
                    top_k=1,
                )
            )
        with self.assertRaises(ValueError):
            predictor.predict(
                PredictionContext(
                    current_layer_id=0,
                    next_layer_id=1,
                    hidden_states=torch.ones(4),
                    router_weights_by_layer={1: torch.ones(3, 5)},
                    top_k=1,
                )
            )

    def test_cache_rejects_invalid_sizes(self) -> None:
        with self.assertRaises(ValueError):
            HierarchicalLRUCache(0)
        with self.assertRaises(ValueError):
            HierarchicalLRUCache(-4)
        with self.assertRaises(ValueError):
            HierarchicalLRUCache(100, protected_ratio=0.0)
        with self.assertRaises(ValueError):
            HierarchicalLRUCache(100, protected_ratio=1.0)
        with self.assertRaises(CacheBudgetExceededError):
            HierarchicalLRUCache(100, reserved_staging_bytes=200)
        cache = HierarchicalLRUCache(100)
        with self.assertRaises(ValueError):
            cache.reserve_for_demand(ExpertKey(0, 0), 0)
        with self.assertRaises(ValueError):
            cache.reserve_for_prefetch(ExpertKey(0, 1), -5)
        cache.reserve_for_demand(ExpertKey(0, 2), 80)
        with self.assertRaises(CacheBudgetExceededError):
            cache.set_reserved_staging_bytes(30)
        with self.assertRaises(ValueError):
            cache.set_reserved_staging_bytes(True)  # type: ignore[arg-type]

    def test_predicted_expert_rejects_bad_confidence_and_bytes(self) -> None:
        key = ExpertKey(0, 0)
        for confidence in (math.nan, math.inf, -0.01, 1.01):
            with self.assertRaises(ValueError):
                PredictedExpert(key, confidence)
        with self.assertRaises(ValueError):
            PredictedExpert(key, 0.5, estimated_bytes=-1)
        with self.assertRaises(ValueError):
            PredictedExpert(key, 0.5, estimated_bytes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PredictedExpert(key, 0.5, estimated_bytes=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PredictedExpert(key, 0.5, estimated_bytes="4")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PredictedExpert(key, 0.5, estimated_bytes="nope")  # type: ignore[arg-type]
        valid = PredictedExpert(key, 0.0, estimated_bytes=0)
        self.assertEqual(valid.confidence, 0.0)
        self.assertEqual(valid.estimated_bytes, 0)
        ceiling = PredictedExpert(key, 1, estimated_bytes=4)
        self.assertEqual(ceiling.confidence, 1.0)
        self.assertEqual(ceiling.estimated_bytes, 4)

    def test_underreported_estimate_cannot_shrink_hard_budget(self) -> None:
        class UnderPredictor(ExpertPredictor):
            def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
                del ctx
                return [
                    PredictedExpert(ExpertKey(0, expert_id), 0.95, estimated_bytes=1)
                    for expert_id in (0, 1)
                ]

        blocked = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
                max_inflight_h2d_bytes=EXPERT_NBYTES - 1,
                auto_complete_events=False,
            ),
            predictor=UnderPredictor(),
        )
        try:
            for expert_id in (0, 1):
                blocked.register_expert(0, expert_id, make_expert(expert_id))
            blocked.finalize_loading()
            issued = blocked.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=2)
            )
            self.assertEqual(issued, [])
            self.assertEqual(blocked.inflight_h2d_bytes, 0)
            self.assertEqual(blocked.cache.allocated_bytes, 0)
            self.assertGreaterEqual(
                blocked.telemetry.snapshot().prefetches_throttled, 2
            )
        finally:
            blocked.close()

        capped = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
                max_inflight_h2d_bytes=EXPERT_NBYTES,
                auto_complete_events=False,
            ),
            predictor=UnderPredictor(),
        )
        try:
            for expert_id in (0, 1):
                capped.register_expert(0, expert_id, make_expert(10 + expert_id))
            capped.finalize_loading()
            issued = capped.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=2)
            )
            self.assertEqual(issued, [ExpertKey(0, 0)])
            self.assertEqual(capped.inflight_h2d_bytes, EXPERT_NBYTES)
            resident = capped.cache.get_entry(ExpertKey(0, 0))
            assert resident is not None
            self.assertEqual(resident.nbytes, EXPERT_NBYTES)
            self.assertIsNone(capped.cache.get_entry(ExpertKey(0, 1)))
            self.assertGreaterEqual(capped.telemetry.snapshot().prefetches_throttled, 1)
        finally:
            capped.close()

    def test_invalid_estimated_bytes_throttles_without_raising(self) -> None:
        class BadEstimatePredictor(ExpertPredictor):
            def predict(self, ctx: PredictionContext) -> list[PredictedExpert]:
                del ctx
                values: tuple[object, ...] = (-1, True, 1.5, "4")
                items: list[PredictedExpert] = []
                for expert_id, value in enumerate(values):
                    item = PredictedExpert(ExpertKey(0, expert_id), 0.95, 0)
                    item.estimated_bytes = value  # type: ignore[assignment]
                    items.append(item)
                return items

        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
            ),
            predictor=BadEstimatePredictor(),
        )
        try:
            for expert_id in range(4):
                manager.register_expert(0, expert_id, make_expert(expert_id))
            manager.finalize_loading()
            issued = manager.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=4)
            )
            self.assertEqual(issued, [])
            self.assertEqual(manager.cache.allocated_bytes, 0)
            self.assertEqual(manager.telemetry.snapshot().prefetches_issued, 0)
            self.assertGreaterEqual(
                manager.telemetry.snapshot().prefetches_throttled, 4
            )
        finally:
            manager.close()

    def test_exhausted_event_pool_copies_nothing(self) -> None:
        class CountingBackend(CPUDeviceBackend):
            def __init__(self) -> None:
                super().__init__(auto_complete_events=False)
                self.allocations = 0

            def allocate_device_tensor(self, shape, dtype):  # type: ignore[no-untyped-def]
                self.allocations += 1
                return super().allocate_device_tensor(shape, dtype)

        demand_backend = CountingBackend()
        demand = ExpertOffloadManager(
            make_config(
                enable_prefetch=False,
                event_pool_initial_size=1,
                event_pool_max_size=1,
                auto_complete_events=False,
            ),
            backend=demand_backend,
        )
        try:
            demand.register_expert(0, 0, make_expert(0))
            demand.finalize_loading()
            demand.begin_request("held")
            held = demand.event_pool.acquire()
            held.record(demand.stream_pool.h2d_stream)
            self.assertFalse(held.query())
            with (
                mock.patch(
                    "sglang.srt.layers.moe.paged_moe.manager.async_copy_tensor"
                ) as copied,
                self.assertRaises(EventPoolExhaustedError),
            ):
                demand.fetch_experts(0, [0], "held")
            self.assertEqual(copied.call_count, 0)
            self.assertEqual(demand_backend.allocations, 0)
            self.assertEqual(demand.cache.allocated_bytes, 0)
            self.assertEqual(demand.telemetry.snapshot().cache_misses, 0)
            demand.end_request("held")
        finally:
            demand.close()

        prefetch_backend = CountingBackend()
        prefetch = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=4,
                event_pool_initial_size=1,
                event_pool_max_size=1,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0, 1]),
            backend=prefetch_backend,
        )
        try:
            for expert_id in (0, 1):
                prefetch.register_expert(0, expert_id, make_expert(expert_id))
            prefetch.finalize_loading()
            with mock.patch(
                "sglang.srt.layers.moe.paged_moe.manager.async_copy_tensor",
                wraps=async_copy_tensor,
            ) as copied:
                issued = prefetch.prefetch_next_layer(
                    PredictionContext(current_layer_id=0, next_layer_id=0, top_k=2)
                )
            self.assertEqual(issued, [ExpertKey(0, 0)])
            self.assertEqual(prefetch_backend.allocations, 2)
            self.assertEqual(copied.call_count, 2)
            self.assertIsNotNone(prefetch.cache.get_entry(ExpertKey(0, 0)))
            self.assertIsNone(prefetch.cache.get_entry(ExpertKey(0, 1)))
            self.assertEqual(prefetch.cache.allocated_bytes, EXPERT_NBYTES)
            self.assertGreaterEqual(
                prefetch.telemetry.snapshot().prefetches_throttled, 1
            )
        finally:
            prefetch.close()

    def test_coordinator_rejects_heat_ratio_capacity_and_device_id(self) -> None:
        coordinator = HeatLoadBudgetCoordinator()
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [DeviceLoadSnapshot(0, 0.2, 0, 1, 8, {ExpertKey(0, 0): -0.1})],
                100,
            )
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [DeviceLoadSnapshot(0, math.nan, 0, 0, 8, {})],
                100,
            )
        with self.assertRaises(ValueError):
            coordinator.recommend_d2d_migrations(
                [DeviceLoadSnapshot(0, 0.2, 0, 1, 8, {ExpertKey(0, 1): math.inf})]
            )
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [DeviceLoadSnapshot(-1, 0.2, 0, 0, 8, {})],
                100,
            )
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [DeviceLoadSnapshot(True, 0.2, 0, 0, 8, {})],  # type: ignore[arg-type]
                100,
            )
        with self.assertRaises(ValueError):
            coordinator.allocate_budgets(
                [DeviceLoadSnapshot(0, 0.2, 0, 9, 8, {})],
                100,
            )

    def test_abort_drains_copy_stream_before_destination_drop(self) -> None:
        """Unrecorded event.synchronize() does not drain the copy stream.

        A failure after async_copy_tensor and before event.record() still
        drains that stream before the destination tensor is dropped.
        """

        class RawEvent:
            def __init__(
                self,
                log: list[tuple[object, ...]],
                owner: list[TorchAcceleratorEventHandle | None],
            ) -> None:
                self.log = log
                self.owner = owner
                self.done = False
                self.unrecorded_syncs = 0

            def query(self) -> bool:
                return self.done

            def record(self, stream: object) -> None:
                del stream

            def wait(self, stream: object) -> None:
                del stream

            def synchronize(self) -> None:
                handle = self.owner[0]
                if handle is not None and handle.recorded:
                    self.log.append(("drain", "event"))
                    self.done = True
                    return
                self.unrecorded_syncs += 1

        class RawStream:
            def synchronize(self) -> None:
                return None

            def wait_stream(self, other: object) -> None:
                del other

        class DrainBackend(CPUDeviceBackend):
            def __init__(self) -> None:
                super().__init__(auto_complete_events=False)
                self.log: list[tuple[object, ...]] = []
                self.alloc_ids: list[int] = []

            def create_event(self) -> TorchAcceleratorEventHandle:
                owner: list[TorchAcceleratorEventHandle | None] = [None]
                handle = TorchAcceleratorEventHandle(RawEvent(self.log, owner))
                owner[0] = handle
                return handle

            def create_stream(self, name: str) -> CPUStreamHandle:
                stream = super().create_stream(name)
                stream.raw = RawStream()
                log = self.log
                original = stream.synchronize

                def synchronize() -> None:
                    original()
                    log.append(("drain", "stream", name))

                stream.synchronize = synchronize  # type: ignore[method-assign]
                return stream

            def allocate_device_tensor(self, shape, dtype):  # type: ignore[no-untyped-def]
                tensor = super().allocate_device_tensor(shape, dtype)
                ident = id(tensor)
                self.alloc_ids.append(ident)
                log = self.log

                def _drop(i: int = ident) -> None:
                    log.append(("drop", i))

                weakref.finalize(tensor, _drop)
                return tensor

        def fail_after_copy(src, dst, stream, backend=None):  # type: ignore[no-untyped-def]
            async_copy_tensor(src, dst, stream, backend)
            raise RuntimeError("queued before record")

        def assert_drained(
            backend: DrainBackend,
            before: set[int],
            manager: ExpertOffloadManager,
        ) -> None:
            for slot in manager._staging_slots:
                slot.tensors.clear()
            gc.collect()
            new_ids = {ident for ident in backend.alloc_ids if ident not in before}
            self.assertTrue(new_ids)
            drain_at = [
                index for index, item in enumerate(backend.log) if item[0] == "drain"
            ]
            drops = [
                index
                for index, item in enumerate(backend.log)
                if item[0] == "drop" and item[1] in new_ids
            ]
            self.assertTrue(drain_at)
            self.assertEqual(len(drops), len(new_ids))
            self.assertLess(min(drain_at), min(drops))

        probe_backend = DrainBackend()
        probe = probe_backend.create_event()
        probe.mark_completed()
        self.assertGreaterEqual(probe.raw.unrecorded_syncs, 1)
        self.assertFalse(any(item[0] == "drain" for item in probe_backend.log))

        copy_path = "sglang.srt.layers.moe.paged_moe.manager.async_copy_tensor"
        demand_backend = DrainBackend()
        demand = ExpertOffloadManager(
            make_config(
                enable_prefetch=False,
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
            ),
            backend=demand_backend,
        )
        try:
            demand.register_expert(0, 0, make_expert(0))
            demand.finalize_loading()
            demand.begin_request("demand")
            before = set(demand_backend.alloc_ids)
            with (
                mock.patch(copy_path, side_effect=fail_after_copy),
                self.assertRaises(RuntimeError),
            ):
                demand.fetch_experts(0, [0], "demand")
            assert_drained(demand_backend, before, demand)
            self.assertEqual(demand.cache.allocated_bytes, 0)
            demand.end_request("demand")
        finally:
            demand.close()

        prefetch_backend = DrainBackend()
        prefetch = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0]),
            backend=prefetch_backend,
        )
        try:
            prefetch.register_expert(0, 0, make_expert(1))
            prefetch.finalize_loading()
            before = set(prefetch_backend.alloc_ids)
            with (
                mock.patch(copy_path, side_effect=fail_after_copy),
                self.assertRaises(RuntimeError),
            ):
                prefetch.prefetch_next_layer(
                    PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
                )
            assert_drained(prefetch_backend, before, prefetch)
            self.assertEqual(prefetch.cache.allocated_bytes, 0)
            self.assertEqual(prefetch.telemetry.snapshot().prefetches_issued, 0)
        finally:
            prefetch.close()

        stage_backend = DrainBackend()
        stage = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
            ),
            backend=stage_backend,
        )
        try:
            stage.register_expert(0, 0, make_expert(2))
            stage.finalize_loading()
            stage.begin_request("stage")
            stage.fetch_experts(0, [0], "stage")
            before = set(stage_backend.alloc_ids)
            with (
                mock.patch(copy_path, side_effect=fail_after_copy),
                self.assertRaises(RuntimeError),
            ):
                stage.stage_experts_d2d(0, [0])
            assert_drained(stage_backend, before, stage)
            stage.end_request("stage")
        finally:
            stage.close()

        source = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
            )
        )
        target_backend = DrainBackend()
        target = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=4 * EXPERT_NBYTES,
                enable_prefetch=False,
            ),
            backend=target_backend,
        )
        try:
            source.register_expert(0, 0, make_expert(3))
            source.finalize_loading()
            source.begin_request("src")
            source.fetch_experts(0, [0], "src")
            before = set(target_backend.alloc_ids)
            with (
                mock.patch(copy_path, side_effect=fail_after_copy),
                self.assertRaises(RuntimeError),
            ):
                source.transfer_expert_d2d_to(target, 0, 0)
            assert_drained(target_backend, before, target)
            self.assertIsNone(target.cache.get_entry(ExpertKey(0, 0)))
            source.end_request("src")
        finally:
            source.close()
            target.close()

    def test_reused_d2d_slot_does_not_mutate_before_compute_wait(self) -> None:
        """A reused staging slot waits for compute before it is overwritten."""
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=3 * EXPERT_NBYTES,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
            )
        )
        try:
            manager.register_expert(0, 0, make_expert(0))
            manager.register_expert(0, 1, make_expert(1))
            manager.finalize_loading()
            manager.begin_request("slot")
            manager.fetch_experts(0, [0, 1], "slot")
            first = manager.stage_experts_d2d(0, [0])
            reused = {id(tensor) for tensor in first[0].values()}
            self.assertEqual(len(manager._staging_slots), 1)
            ops: list[tuple[object, ...]] = []
            d2d = manager.stream_pool.d2d_stream
            compute = manager.stream_pool.compute_stream
            original_wait = d2d.wait_stream

            def spy_wait(other: object) -> None:
                ops.append(("wait_stream", other))
                original_wait(other)

            d2d.wait_stream = spy_wait  # type: ignore[method-assign]
            slot = manager._staging_slots[0]

            class SpyDict(dict):
                def clear(self) -> None:
                    ops.append(("mutate", "clear"))
                    super().clear()

            slot.tensors = SpyDict(slot.tensors)

            def spy_copy(src, dst, stream, backend=None):  # type: ignore[no-untyped-def]
                ops.append(("mutate", id(dst)))
                return async_copy_tensor(src, dst, stream, backend)

            syncs = compute.synchronize_count
            with mock.patch(
                "sglang.srt.layers.moe.paged_moe.manager.async_copy_tensor",
                side_effect=spy_copy,
            ):
                second = manager.stage_experts_d2d(0, [1])
            self.assertEqual({id(tensor) for tensor in second[1].values()}, reused)
            self.assertEqual(compute.synchronize_count, syncs)
            wait_at = next(
                index for index, op in enumerate(ops) if op[0] == "wait_stream"
            )
            mutate_at = [index for index, op in enumerate(ops) if op[0] == "mutate"]
            self.assertTrue(mutate_at)
            self.assertLess(wait_at, mutate_at[0])
            self.assertIs(ops[wait_at][1], compute)
            self.assertIn(ops[mutate_at[0]][1], reused)
            manager.end_request("slot")
        finally:
            manager.close()

    def test_eviction_does_not_drop_source_before_d2d_sync(self) -> None:
        """An outstanding D2D read blocks freeing its source page."""
        log: list[tuple[object, ...]] = []
        event_box: list[TorchAcceleratorEventHandle | None] = [None]

        class RawEvent:
            def __init__(self) -> None:
                self.done = False

            def query(self) -> bool:
                return self.done

            def record(self, stream: object) -> None:
                del stream

            def wait(self, stream: object) -> None:
                del stream

            def synchronize(self) -> None:
                log.append(("sync", "event"))
                self.done = True

        class RawStream:
            def synchronize(self) -> None:
                log.append(("sync", "stream"))

            def wait_stream(self, other: object) -> None:
                del other

        class Backend(CPUDeviceBackend):
            def create_event(self) -> TorchAcceleratorEventHandle:
                return TorchAcceleratorEventHandle(RawEvent())

            def create_stream(self, name: str) -> CPUStreamHandle:
                stream = super().create_stream(name)
                stream.raw = RawStream()
                if name == "d2d":
                    original = stream.synchronize

                    def synchronize() -> None:
                        log.append(("sync", "stream"))
                        original()

                    stream.synchronize = synchronize  # type: ignore[method-assign]
                return stream

        backend = Backend()
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
                event_pool_initial_size=4,
                event_pool_max_size=8,
            ),
            backend=backend,
        )
        try:
            manager.register_expert(0, 0, make_expert(1))
            manager.register_expert(0, 1, make_expert(2))
            manager.finalize_loading()
            manager.begin_request("pin")
            fetched = manager.fetch_experts(0, [0], "pin")
            sources = list(fetched[0].values())
            source_ids = {id(tensor) for tensor in sources}
            source_refs = [weakref.ref(tensor) for tensor in sources]
            for tensor in sources:
                ident = id(tensor)

                def _on_source_drop(ident: int = ident) -> None:
                    completed = (
                        bool(event_box[0].query())
                        if event_box[0] is not None
                        else False
                    )
                    log.append(("source_drop", ident, completed))

                weakref.finalize(tensor, _on_source_drop)
            del fetched, sources, tensor
            staged = manager.stage_experts_d2d(0, [0])
            del staged
            entry = manager.cache.get_entry(ExpertKey(0, 0))
            assert entry is not None
            self.assertTrue(entry.d2d_read_events)
            d2d_event = entry.d2d_read_events[0][0]
            event_box[0] = d2d_event
            self.assertFalse(d2d_event.query())
            self.assertTrue(all(ref() is not None for ref in source_refs))
            other = manager.event_pool.acquire()
            self.assertIsNot(other, d2d_event)
            self.assertFalse(d2d_event.query())
            manager.event_pool.release(other)
            manager.end_request("pin")
            self.assertTrue(all(ref() is not None for ref in source_refs))
            manager.begin_request("miss")
            manager.fetch_experts(0, [1], "miss")
            self.assertTrue(d2d_event.query())
            self.assertTrue(all(ref() is None for ref in source_refs))
            drops = [
                index
                for index, item in enumerate(log)
                if item[0] == "source_drop" and item[1] in source_ids
            ]
            syncs = [index for index, item in enumerate(log) if item[0] == "sync"]
            self.assertEqual(len(drops), len(source_ids))
            self.assertTrue(syncs)
            self.assertLess(min(syncs), min(drops))
            self.assertTrue(all(log[index][2] is True for index in drops))
            manager.end_request("miss")
        finally:
            manager.close()

    def test_execute_failure_keeps_pins_it_did_not_take(self) -> None:
        """A failed execute must not unpin an expert this call never fetched."""
        manager = ExpertOffloadManager(
            make_config(enable_prefetch=False, enable_d2d_staging=False)
        )
        try:
            manager.register_expert(0, 0, make_expert(1))
            manager.register_expert(0, 1, make_expert(2))
            manager.finalize_loading()
            manager.begin_request("req")
            manager.fetch_experts(0, [1], "req")
            held = manager.cache.get_entry(ExpertKey(0, 1))
            assert held is not None
            self.assertEqual(held.pin_count, 1)

            def fail_load(*_args: object, **_kwargs: object) -> dict[str, torch.Tensor]:
                raise RuntimeError("load A failed")

            with (
                mock.patch.object(manager, "_demand_load", side_effect=fail_load),
                self.assertRaises(RuntimeError),
            ):
                manager.execute_moe_layer(
                    0,
                    torch.ones(1, HIDDEN),
                    torch.tensor([[0, 1]]),
                    torch.ones(1, 2),
                    "req",
                )
            self.assertEqual(held.pin_count, 1)
            self.assertIn(ExpertKey(0, 1), manager._requests["req"].active_pins)
            missing = manager.cache.get_entry(ExpertKey(0, 0))
            if missing is not None:
                self.assertEqual(missing.pin_count, 0)
            manager.end_request("req")
            self.assertEqual(held.pin_count, 0)
        finally:
            manager.close()

    def test_reused_d2d_event_is_not_released_by_stale_page(self) -> None:
        """Evicting an old source must not sync a reused pool event."""
        syncs: list[int] = []

        class RawEvent:
            def __init__(self) -> None:
                self.done = False
                self.syncs = 0

            def query(self) -> bool:
                return self.done

            def record(self, stream: object) -> None:
                del stream
                self.done = False

            def wait(self, stream: object) -> None:
                del stream

            def synchronize(self) -> None:
                self.syncs += 1
                syncs.append(self.syncs)
                self.done = True

        class RawStream:
            def synchronize(self) -> None:
                return None

            def wait_stream(self, other: object) -> None:
                del other

        class Backend(CPUDeviceBackend):
            def create_event(self) -> TorchAcceleratorEventHandle:
                return TorchAcceleratorEventHandle(RawEvent())

            def create_stream(self, name: str) -> CPUStreamHandle:
                stream = super().create_stream(name)
                stream.raw = RawStream()
                return stream

        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
                enable_prefetch=False,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
                event_pool_initial_size=4,
                event_pool_max_size=8,
            ),
            backend=Backend(),
        )
        try:
            manager.register_expert(0, 0, make_expert(1))
            manager.register_expert(0, 1, make_expert(2))
            manager.finalize_loading()
            manager.begin_request("pin")
            manager.fetch_experts(0, [0], "pin")
            manager.stage_experts_d2d(0, [0])
            entry = manager.cache.get_entry(ExpertKey(0, 0))
            assert entry is not None
            stale, generation = entry.d2d_read_events[0]
            self.assertFalse(stale.query())
            stale.raw.done = True
            self.assertTrue(stale.query())
            reused = None
            held: list[TorchAcceleratorEventHandle] = []
            for _ in range(4):
                nxt = manager.event_pool.acquire()
                if nxt is stale:
                    reused = nxt
                    break
                held.append(nxt)
            for extra in held:
                manager.event_pool.release(extra)
            self.assertIs(reused, stale)
            self.assertNotEqual(getattr(reused, "pool_generation", 0), generation)
            reused.record(manager.stream_pool.d2d_stream)
            self.assertFalse(reused.query())
            syncs.clear()
            manager.end_request("pin")
            manager.begin_request("miss")
            manager.fetch_experts(0, [1], "miss")
            self.assertFalse(reused.query())
            self.assertEqual(syncs, [])
            self.assertIn(reused, manager.event_pool._in_use)
            manager.event_pool.release(reused)
            manager.end_request("miss")
        finally:
            manager.close()

    def test_stage_reaps_completed_h2d_before_reusing_it(self) -> None:
        """A finished prefetch event is reaped before staging acquires one."""
        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=2 * EXPERT_NBYTES,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                enable_prefetch=True,
                enable_d2d_staging=True,
                d2d_staging_slots=1,
                auto_complete_events=False,
            ),
            predictor=_ScriptedPredictor([0]),
        )
        try:
            manager.register_expert(0, 0, make_expert(3))
            manager.finalize_loading()
            issued = manager.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
            )
            self.assertEqual(issued, [ExpertKey(0, 0)])
            entry = manager.cache.get_entry(ExpertKey(0, 0))
            assert entry is not None and entry.inflight_event is not None
            event = entry.inflight_event
            generation = entry.inflight_generation
            event.mark_completed()
            self.assertTrue(event.query())
            waited: list[object] = []
            d2d = manager.stream_pool.d2d_stream
            original_wait = d2d.wait_event

            def spy(seen: object) -> float:
                waited.append(seen)
                return original_wait(seen)

            d2d.wait_event = spy  # type: ignore[method-assign]
            staged = manager.stage_experts_d2d(0, [0])
            self.assertIn(0, staged)
            self.assertEqual(waited, [])
            self.assertIsNone(entry.inflight_event)
            if entry.d2d_read_events:
                tracked, seen_generation = entry.d2d_read_events[0]
                if tracked is event:
                    self.assertNotEqual(seen_generation, generation)
        finally:
            manager.close()

    def test_reused_h2d_event_is_not_released_by_stale_page(self) -> None:
        """Evicting a page must not sync an H2D event the pool already reused."""
        syncs: list[int] = []

        class RawEvent:
            def __init__(self) -> None:
                self.done = False
                self.syncs = 0

            def query(self) -> bool:
                return self.done

            def record(self, stream: object) -> None:
                del stream
                self.done = False

            def wait(self, stream: object) -> None:
                del stream

            def synchronize(self) -> None:
                self.syncs += 1
                syncs.append(self.syncs)
                self.done = True

        class RawStream:
            def synchronize(self) -> None:
                return None

            def wait_stream(self, other: object) -> None:
                del other

        class Backend(CPUDeviceBackend):
            def create_event(self) -> TorchAcceleratorEventHandle:
                return TorchAcceleratorEventHandle(RawEvent())

            def create_stream(self, name: str) -> CPUStreamHandle:
                stream = super().create_stream(name)
                stream.raw = RawStream()
                return stream

        manager = ExpertOffloadManager(
            make_config(
                device_memory_budget_bytes=EXPERT_NBYTES,
                enable_prefetch=True,
                enable_d2d_staging=False,
                prefetch_pollution_cap_ratio=1.0,
                max_prefetches_per_layer=1,
                event_pool_initial_size=4,
                event_pool_max_size=8,
            ),
            backend=Backend(),
            predictor=_ScriptedPredictor([0]),
        )
        try:
            manager.register_expert(0, 0, make_expert(1))
            manager.register_expert(0, 1, make_expert(2))
            manager.finalize_loading()
            issued = manager.prefetch_next_layer(
                PredictionContext(current_layer_id=0, next_layer_id=0, top_k=1)
            )
            self.assertEqual(issued, [ExpertKey(0, 0)])
            entry = manager.cache.get_entry(ExpertKey(0, 0))
            assert entry is not None and entry.inflight_event is not None
            stale = entry.inflight_event
            generation = entry.inflight_generation
            self.assertFalse(stale.query())
            stale.raw.done = True
            self.assertTrue(stale.query())
            reused = None
            held: list[TorchAcceleratorEventHandle] = []
            for _ in range(4):
                nxt = manager.event_pool.acquire()
                if nxt is stale:
                    reused = nxt
                    break
                held.append(nxt)
            for extra in held:
                manager.event_pool.release(extra)
            self.assertIs(reused, stale)
            self.assertNotEqual(getattr(reused, "pool_generation", 0), generation)
            reused.record(manager.stream_pool.h2d_stream)
            self.assertFalse(reused.query())
            syncs.clear()
            manager.begin_request("miss")
            manager.fetch_experts(0, [1], "miss")
            self.assertIsNone(manager.cache.get_entry(ExpertKey(0, 0)))
            self.assertFalse(reused.query())
            self.assertEqual(syncs, [])
            self.assertIn(reused, manager.event_pool._in_use)
            manager.event_pool.release(reused)
            manager.end_request("miss")
        finally:
            manager.close()


if __name__ == "__main__":
    unittest.main()
