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
"""Generic expert offload manager.

Demand misses and prefetches copy host weights to the device on ``h2d_stream``.
The completion event is acquired before the destination allocation and the
copy. The compute stream waits on that event only when it actually needs the
page, so a prefetch issued during the previous layer's compute shows up as
overlapped transfer time instead of exposed wait.

``stage_experts_d2d`` is an intra-device copy into a bounded set of staging
slots reserved in the cache budget. ``transfer_expert_d2d_to`` is a separate
cross-device migration onto another manager. A prefetch that is still in
flight is ordered on the D2D stream before either copy reads it.

``w13_weight`` is ``[2 * intermediate, hidden]`` (gate then up) and
``w2_weight`` is ``[hidden, intermediate]``. The reference forward is
``down(silu(gate) * up)``, accumulated over the routed experts.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from typing import Self

import torch
import torch.nn.functional as F
from sglang.srt.layers.moe.paged_moe.cache import HierarchicalLRUCache
from sglang.srt.layers.moe.paged_moe.config import PagedMoEConfig
from sglang.srt.layers.moe.paged_moe.coordinator import (
    DeviceLoadSnapshot,
    MultiDeviceCacheCoordinator,
)
from sglang.srt.layers.moe.paged_moe.device_ops import (
    AllPagesPinnedError,
    CacheBudgetExceededError,
    CPUDeviceBackend,
    DeviceBackend,
    EventHandle,
    EventPool,
    EventPoolExhaustedError,
    PagedMoEError,
    StreamHandle,
    StreamPool,
    async_copy_tensor,
    get_device_backend,
)
from sglang.srt.layers.moe.paged_moe.page_table import (
    ExpertKey,
    ExpertPayload,
    HostExpertRegistry,
    LayerPageTable,
    PageEntry,
    PageState,
    RequestState,
    tensor_nbytes,
)
from sglang.srt.layers.moe.paged_moe.predictor import (
    ExpertPredictor,
    PredictionContext,
    RouterLookaheadPredictor,
)
from sglang.srt.layers.moe.paged_moe.telemetry import TelemetryCollector

TensorMap = dict[str, torch.Tensor]
SharedExpertFn = Callable[[torch.Tensor], torch.Tensor]


def _with_manager_lock(method):
    """Serialize manager mutations. The lock is re-entrant.

    Cache methods take the cache lock only after this one, so the two locks
    are never acquired in the opposite order.
    """

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


class _StagingSlot:
    def __init__(self, index: int) -> None:
        self.index = index
        self.tensors: TensorMap = {}
        self.nbytes = 0
        self.key: ExpertKey | None = None
        # Compute stream that may still be reading the last published contents.
        self.published_compute: StreamHandle | None = None


class ExpertOffloadManager:
    """Page expert weights under a hard device budget.

    Use :meth:`request_scope` so pins are released if the caller raises.
    Nested scopes on the same ``request_id`` share one pin set. The inner
    exit does not drop the outer pins. :meth:`close` is idempotent and checks
    that no stream or event remains in use.

    Shared mutable state is guarded by a re-entrant lock: requests, in-flight
    copies, staging slots, layer tables, routers, and per-request history.
    """

    def __init__(
        self,
        config: PagedMoEConfig,
        predictor: ExpertPredictor | None = None,
        coordinator: MultiDeviceCacheCoordinator | None = None,
        backend: DeviceBackend | None = None,
    ) -> None:
        self.config = config
        self.backend = backend if backend is not None else _backend_for(config)
        self.stream_pool = StreamPool(self.backend)
        self.event_pool = EventPool(
            self.backend,
            initial_size=config.event_pool_initial_size,
            max_size=config.event_pool_max_size,
        )
        self.telemetry = TelemetryCollector()
        self.host_registry = HostExpertRegistry(
            pin_host_memory=config.pin_host_memory,
            forbid_runtime_disk_reads=config.forbid_runtime_disk_reads,
            telemetry=self.telemetry,
        )
        self.cache = HierarchicalLRUCache(
            device_memory_budget_bytes=config.device_memory_budget_bytes,
            protected_ratio=config.protected_ratio,
            prefetch_pollution_cap_ratio=config.prefetch_pollution_cap_ratio,
            heat_ema_decay=config.heat_ema_decay,
            on_evict=self._on_evict,
            on_demote=self._on_demote,
        )
        self.predictor: ExpertPredictor = (
            predictor
            if predictor is not None
            else RouterLookaheadPredictor(
                min_confidence=config.min_prefetch_confidence,
                max_prefetches=config.max_prefetches_per_layer,
            )
        )
        self.coordinator = coordinator
        self.layer_tables: dict[int, LayerPageTable] = {}
        self._requests: dict[str, RequestState] = {}
        self._inflight: dict[ExpertKey, PageEntry] = {}
        self._inflight_h2d_bytes = 0
        self._history: dict[str, dict[int, list[int]]] = {}
        self._routers: dict[int, torch.Tensor] = {}
        self._staging_slots: list[_StagingSlot] = []
        self._staging_bytes = 0
        self._closed = False
        self._lock = threading.RLock()

    @property
    def inflight_h2d_bytes(self) -> int:
        with self._lock:
            return self._inflight_h2d_bytes

    @_with_manager_lock
    def register_expert(
        self,
        layer_id: int,
        expert_id: int,
        tensors: Mapping[str, torch.Tensor] | Callable[[], Mapping[str, torch.Tensor]],
    ) -> ExpertPayload:
        """Register one expert. See :meth:`HostExpertRegistry.register_expert`."""
        self._check_open()
        return self.host_registry.register_expert(layer_id, expert_id, tensors)

    @_with_manager_lock
    def register_layer(
        self,
        layer_id: int,
        expert_loader_iter: Iterator[
            tuple[
                int,
                Mapping[str, torch.Tensor] | Callable[[], Mapping[str, torch.Tensor]],
            ]
        ],
    ) -> int:
        """Stream a layer into the host store, one expert at a time."""
        self._check_open()
        return self.host_registry.register_layer_from_iterator(
            layer_id, expert_loader_iter
        )

    @_with_manager_lock
    def finalize_loading(self) -> None:
        """Freeze host registration and forbid runtime disk reads."""
        self._check_open()
        self.host_registry.finalize_loading()

    @_with_manager_lock
    def guard_no_runtime_disk_read(self) -> None:
        """Raise if a runtime disk read is not allowed after loading."""
        self.host_registry.record_disk_read_attempt()

    @_with_manager_lock
    def begin_request(self, request_id: str) -> RequestState:
        """Open one scope for ``request_id``. Nested calls increment depth."""
        self._check_open()
        state = self._requests.get(request_id)
        if state is None:
            state = RequestState(request_id=request_id, scope_depth=1)
            self._requests[request_id] = state
            return state
        state.scope_depth += 1
        return state

    @_with_manager_lock
    def end_request(self, request_id: str) -> None:
        """Close one scope. Pins drop only when ``scope_depth`` reaches zero.

        A call after the request is already gone is a no-op.
        """
        state = self._requests.get(request_id)
        if state is None:
            return
        if state.scope_depth > 1:
            state.scope_depth -= 1
            return
        self._requests.pop(request_id, None)
        state.scope_depth = 0
        for key, count in list(state.active_pins.items()):
            for _ in range(count):
                self.cache.unpin(key)
        state.active_pins.clear()

    @contextmanager
    def request_scope(self, request_id: str) -> Iterator[RequestState]:
        """Pin scope that ends one nesting level even when the body raises.

        The lock is not held across the body, so other requests can fetch
        while this scope is open. The inner exit of a nested scope does not
        drop the outer pins.
        """
        state = self.begin_request(request_id)
        try:
            yield state
        finally:
            self.end_request(request_id)

    @_with_manager_lock
    def fetch_experts(
        self,
        layer_id: int,
        expert_ids: Sequence[int],
        request_id: str,
        compute_stream: StreamHandle | None = None,
    ) -> dict[int, TensorMap]:
        """Return device weights for ``expert_ids``, pinning them for the request.

        Resident pages, including speculative probation pages, are hits. A page
        that was prefetched contributes to ``prefetches_hit`` once, on the first
        demand use. Misses allocate under the cache budget, copy on the H2D
        stream, and wait on the compute stream.
        """
        self._check_open()
        self._require_request(request_id)
        compute = compute_stream or self.stream_pool.compute_stream
        self.reap_completed_prefetches()
        result: dict[int, TensorMap] = {}
        for expert_id in _dedupe_expert_ids(expert_ids):
            key = ExpertKey(layer_id, expert_id)
            entry = self.cache.get_entry(key)
            if entry is not None and entry.device_tensors is not None:
                result[expert_id] = self._hit(entry, request_id, compute)
            else:
                result[expert_id] = self._demand_load(
                    layer_id, expert_id, request_id, compute
                )
        return result

    @_with_manager_lock
    def stage_experts_d2d(
        self,
        layer_id: int,
        expert_ids: Sequence[int],
        compute_stream: StreamHandle | None = None,
    ) -> dict[int, TensorMap]:
        """Copy resident experts into intra-device D2D staging slots.

        This is not cross-device migration. Use :meth:`transfer_expert_d2d_to`
        to move a resident expert onto another manager.

        Slots are limited by ``d2d_staging_slots`` and by whatever device bytes
        remain under the hard budget. Experts that do not fit are omitted.
        Every copy in the batch is queued on ``d2d_stream`` before one
        completion event is recorded. Completed prefetches are reaped before
        that event is acquired, so a finished H2D event is not handed out
        while a page still names it. A page that still owns an in-flight
        prefetch waits on ``d2d_stream`` before it is read. The event is
        acquired before any staging allocation or copy. D2D bytes are not
        added to H2D exposed wait.

        A slot published to compute is not overwritten or freed until
        ``d2d_stream`` has waited for that compute stream. The prefetch path
        does not host-synchronize compute.
        """
        self._check_open()
        if not self.config.enable_d2d_staging or self.config.d2d_staging_slots <= 0:
            return {}
        self.reap_completed_prefetches()
        compute = compute_stream or self.stream_pool.compute_stream
        d2d = self.stream_pool.d2d_stream
        event = self.event_pool.acquire()
        held: set[int] = set()
        result: dict[int, TensorMap] = {}
        enqueued = False
        written_slots: list[_StagingSlot] = []
        copied_entries: list[PageEntry] = []
        try:
            for expert_id in _dedupe_expert_ids(expert_ids):
                key = ExpertKey(layer_id, expert_id)
                entry = self.cache.get_entry(key)
                if entry is None or not entry.device_tensors:
                    continue
                owned = self._owned_inflight(entry)
                if owned is not None:
                    d2d.wait_event(owned)
                slot = self._claim_staging_slot(entry, held, d2d)
                if slot is None:
                    continue
                nbytes = 0
                for name, source in entry.device_tensors.items():
                    enqueued = True
                    async_copy_tensor(source, slot.tensors[name], d2d, self.backend)
                    nbytes += tensor_nbytes(source)
                d2d.record_copy("d2d", nbytes)
                self.telemetry.add_d2d(nbytes, 1)
                entry.staging_slot = slot.index
                entry.state = PageState.STAGING_D2D
                slot.key = key
                result[expert_id] = dict(slot.tensors)
                written_slots.append(slot)
                copied_entries.append(entry)
            if enqueued:
                event.record(d2d)
                compute.wait_event(event)
                for slot in written_slots:
                    slot.published_compute = compute
                self._track_d2d_read(copied_entries, event)
        except Exception:
            self._abort_event(event, enqueued, d2d)
            raise
        self.event_pool.release(event)
        self._note_memory()
        return result

    @_with_manager_lock
    def prefetch_next_layer(
        self,
        ctx: PredictionContext,
        compute_stream: StreamHandle | None = None,
    ) -> list[ExpertKey]:
        """Issue non-blocking H2D prefetches for the predictor's next layer.

        Does not synchronize the compute stream. Already resident experts are
        skipped. Predictions past the per-layer cap, the in-flight byte cap, or
        the pollution cap increment ``prefetches_throttled``.
        """
        del compute_stream
        self._check_open()
        if not self.config.enable_prefetch or self.config.max_prefetches_per_layer <= 0:
            return []
        self.reap_completed_prefetches()
        issued: list[ExpertKey] = []
        for prediction in self.predictor.predict(ctx):
            if prediction.confidence < self.config.min_prefetch_confidence:
                self.telemetry.add_prefetch_throttled()
                continue
            key = prediction.key
            if not isinstance(key, ExpertKey):
                try:
                    key = ExpertKey(int(key[0]), int(key[1]))
                except (TypeError, ValueError):
                    self.telemetry.add_prefetch_throttled()
                    continue
            if self.cache.contains(key) or not self.host_registry.contains(
                key.layer_id, key.expert_id
            ):
                continue
            if len(issued) >= self.config.max_prefetches_per_layer:
                self.telemetry.add_prefetch_throttled()
                continue
            # A test may assign a non-int without going through
            # PredictedExpert.__post_init__. Do not coerce with int().
            estimate = getattr(prediction, "estimated_bytes", None)
            if (
                isinstance(estimate, bool)
                or not isinstance(estimate, int)
                or estimate < 0
            ):
                self.telemetry.add_prefetch_throttled()
                continue
            actual_nbytes = self.host_registry.nbytes_of(key.layer_id, key.expert_id)
            if (
                self._inflight_h2d_bytes + actual_nbytes
                > self.config.max_inflight_h2d_bytes
            ):
                self.telemetry.add_prefetch_throttled()
                continue
            try:
                event = self.event_pool.acquire()
            except EventPoolExhaustedError:
                self.telemetry.add_prefetch_throttled()
                continue
            entry = self.cache.reserve_for_prefetch(key, actual_nbytes)
            if entry is None:
                self.event_pool.release(event)
                self.telemetry.add_prefetch_throttled()
                continue
            try:
                self._arm_prefetch(entry, event)
            except EventPoolExhaustedError:
                entry.prefetch_resolved = True
                if self.cache.contains(entry.key):
                    self.cache.discard(entry.key)
                self.telemetry.add_prefetch_throttled()
                continue
            except Exception:
                entry.prefetch_resolved = True
                if self.cache.contains(entry.key):
                    self.cache.discard(entry.key)
                raise
            issued.append(key)
            self.telemetry.add_prefetch_issued()
        return issued

    @_with_manager_lock
    def reap_completed_prefetches(self) -> list[ExpertKey]:
        """Release events whose H2D prefetch has finished. Does not change hit stats."""
        finished: list[ExpertKey] = []
        for key, entry in list(self._inflight.items()):
            event = self._owned_inflight(entry)
            if event is not None and not event.query():
                continue
            if event is not None:
                self.event_pool.release(event)
            self._clear_inflight(entry)
            self._inflight.pop(key, None)
            self._inflight_h2d_bytes = max(0, self._inflight_h2d_bytes - entry.nbytes)
            if entry.state == PageState.PREFETCHING:
                entry.state = PageState.PROBATION
            finished.append(key)
        return finished

    @_with_manager_lock
    def release_experts(
        self,
        layer_id: int,
        expert_ids: Sequence[int],
        request_id: str,
    ) -> None:
        """Drop one pin per expert held by ``request_id``."""
        state = self._requests.get(request_id)
        if state is None:
            return
        for expert_id in _dedupe_expert_ids(expert_ids):
            key = ExpertKey(layer_id, expert_id)
            count = state.active_pins.get(key, 0)
            if count <= 0:
                continue
            count -= 1
            if count == 0:
                del state.active_pins[key]
            else:
                state.active_pins[key] = count
            self.cache.unpin(key)

    @_with_manager_lock
    def execute_moe_layer(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        request_id: str,
        router_weight: torch.Tensor | None = None,
        next_layer_id: int | None = None,
        next_router_weight: torch.Tensor | None = None,
        top_k: int | None = None,
        shared_expert_fn: SharedExpertFn | None = None,
        simulate_overlap_work_ms: float = 0.0,
    ) -> torch.Tensor:
        """Run one paged MoE layer and prefetch the next layer during compute.

        The prefetch is launched before the optional overlap window and the
        expert GEMM, and it does not synchronize the compute stream. Only pins
        taken by this call are released in ``finally``. A pin that already
        belonged to the request, and an expert this call never fetched, stay.
        """
        self._check_open()
        state = self._require_request(request_id)
        expert_ids = _expert_ids_from_topk(topk_ids)
        pins_before = {
            ExpertKey(layer_id, expert_id): state.active_pins.get(
                ExpertKey(layer_id, expert_id), 0
            )
            for expert_id in expert_ids
        }
        try:
            fetched = self.fetch_experts(layer_id, expert_ids, request_id)
            context = self._build_context(
                layer_id,
                hidden_states,
                router_weight,
                next_layer_id,
                next_router_weight,
                top_k,
                topk_ids,
                request_id,
            )
            self.prefetch_next_layer(context)
            if simulate_overlap_work_ms:
                self.stream_pool.compute_stream.advance_work(
                    float(simulate_overlap_work_ms)
                )
            staged: dict[int, TensorMap] = {}
            if self.config.enable_d2d_staging and self.config.d2d_staging_slots > 0:
                staged = self.stage_experts_d2d(layer_id, expert_ids)
            merged = {
                expert_id: staged.get(expert_id, tensors)
                for expert_id, tensors in fetched.items()
            }
            output = swiglu_moe(hidden_states, topk_ids, topk_weights, merged)
            if shared_expert_fn is not None:
                shared = shared_expert_fn(hidden_states)
                if shared is not None:
                    output = (output.float() + shared.float()).to(dtype=output.dtype)
            _call_predictor_update(self.predictor, layer_id, expert_ids, request_id)
            self._history.setdefault(request_id, {})[layer_id] = list(expert_ids)
            return output
        finally:
            acquired = [
                expert_id
                for expert_id in expert_ids
                if state.active_pins.get(ExpertKey(layer_id, expert_id), 0)
                > pins_before[ExpertKey(layer_id, expert_id)]
            ]
            if acquired:
                self.release_experts(layer_id, acquired, request_id)

    @_with_manager_lock
    def device_load_snapshot(
        self,
        device_id: int = 0,
        used_compute_ratio: float = 0.0,
        queue_depth: int = 0,
    ) -> DeviceLoadSnapshot:
        """Snapshot this manager for :class:`MultiDeviceCacheCoordinator`."""
        return DeviceLoadSnapshot(
            device_id=device_id,
            used_compute_ratio=used_compute_ratio,
            queue_depth=queue_depth,
            resident_bytes=self.cache.allocated_bytes + self._staging_bytes,
            total_capacity_bytes=self.config.device_memory_budget_bytes,
            expert_heat=dict(self.cache.heat_by_key),
        )

    @_with_manager_lock
    def close(self) -> None:
        """Reap events, drop caches, and close pools. Safe to call twice."""
        if self._closed:
            return
        self.reap_completed_prefetches()
        for entry in self.cache.all_entries():
            if entry.speculative and not entry.prefetch_resolved:
                entry.prefetch_resolved = True
                self.telemetry.add_useless_prefetch()
            # Drain H2D and D2D before cache.clear() drops device tensors.
            self._release_page_events(entry)
        self._inflight.clear()
        self._inflight_h2d_bytes = 0
        for request_id in list(self._requests):
            state = self._requests.get(request_id)
            if state is not None:
                state.scope_depth = 1
            self.end_request(request_id)
        self.cache.clear()
        self.layer_tables.clear()
        self._staging_slots.clear()
        self._staging_bytes = 0
        self.cache.reserved_staging_bytes = 0
        self.event_pool.close()
        self.stream_pool.close()
        self._closed = True
        self._note_memory()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        self.close()
        return False

    def _hit(
        self,
        entry: PageEntry,
        request_id: str,
        compute_stream: StreamHandle,
    ) -> TensorMap:
        was_prefetch = entry.speculative and not entry.prefetch_resolved
        wait_ms = self._await_inflight(entry, compute_stream)
        self.telemetry.add_cache_hit()
        self.telemetry.add_exposed_wait(wait_ms)
        if was_prefetch:
            entry.prefetch_resolved = True
            self.telemetry.add_prefetch_hit()
            overlapped = entry.transfer_duration_ms - wait_ms
            self.telemetry.add_overlapped(overlapped)
        self.cache.promote_on_hit(entry.key)
        self._pin_for_request(entry, request_id)
        self._layer_table(entry.key.layer_id).insert(entry)
        if entry.device_tensors is None:
            raise PagedMoEError(f"resident page {entry.key} has no device tensors")
        return dict(entry.device_tensors)

    def _demand_load(
        self,
        layer_id: int,
        expert_id: int,
        request_id: str,
        compute_stream: StreamHandle,
    ) -> TensorMap:
        payload = self.host_registry.get(layer_id, expert_id)
        key = ExpertKey(layer_id, expert_id)
        # Take the event before reserve or allocation. An exhausted pool then
        # leaves the cache and the allocator untouched.
        event = self.event_pool.acquire()
        try:
            # A rejected oversized or fully pinned page is not a miss.
            entry = self.cache.reserve_for_demand(key, payload.nbytes)
        except Exception:
            self.event_pool.release(event)
            raise
        self.telemetry.add_cache_miss()
        self._layer_table(layer_id).insert(entry)
        enqueued = False
        try:
            tensors = self._allocate_like(payload)
            enqueued = True
            duration = self._copy_on(
                self.stream_pool.h2d_stream, payload, tensors, "h2d"
            )
            entry.device_tensors = tensors
            entry.transfer_duration_ms = duration
            entry.prefetch_resolved = True
            event.record(self.stream_pool.h2d_stream)
            wait_ms = float(compute_stream.wait_event(event))
            self.event_pool.release(event)
            self.telemetry.add_exposed_wait(wait_ms)
            self.telemetry.add_overlapped(duration - wait_ms)
            self.telemetry.add_h2d(payload.nbytes, 1)
        except Exception:
            self._abort_event(event, enqueued, self.stream_pool.h2d_stream)
            entry.device_tensors = None
            self._clear_inflight(entry)
            try:
                del tensors
            except UnboundLocalError:
                pass
            if self.cache.contains(key):
                entry.prefetch_resolved = True
                self.cache.discard(key)
            raise
        self._pin_for_request(entry, request_id)
        self._note_memory()
        assert entry.device_tensors is not None
        return dict(entry.device_tensors)

    def _arm_prefetch(self, entry: PageEntry, event: EventHandle) -> None:
        """Copy ``entry`` on the H2D stream. ``event`` is already acquired."""
        payload = self.host_registry.get(entry.key.layer_id, entry.key.expert_id)
        enqueued = False
        try:
            tensors = self._allocate_like(payload)
            enqueued = True
            duration = self._copy_on(
                self.stream_pool.h2d_stream, payload, tensors, "h2d"
            )
            event.record(self.stream_pool.h2d_stream)
            entry.device_tensors = tensors
            entry.transfer_duration_ms = duration
            entry.speculative = True
            entry.prefetch_resolved = False
            entry.state = PageState.PREFETCHING
            self._bind_inflight(entry, event)
            self._layer_table(entry.key.layer_id).insert(entry)
            self.telemetry.add_h2d(payload.nbytes, 1)
            if event.query():
                self.event_pool.release(event)
                self._clear_inflight(entry)
                entry.state = PageState.PROBATION
            else:
                self._inflight[entry.key] = entry
                self._inflight_h2d_bytes += entry.nbytes
            self._note_memory()
        except Exception:
            self._abort_event(event, enqueued, self.stream_pool.h2d_stream)
            entry.device_tensors = None
            self._clear_inflight(entry)
            try:
                del tensors
            except UnboundLocalError:
                pass
            if entry.key in self._inflight:
                self._inflight.pop(entry.key, None)
                self._inflight_h2d_bytes = max(
                    0, self._inflight_h2d_bytes - entry.nbytes
                )
            raise

    def _await_inflight(self, entry: PageEntry, compute_stream: StreamHandle) -> float:
        event = self._owned_inflight(entry)
        if event is None:
            return 0.0
        generation = entry.inflight_generation
        wait_ms = float(compute_stream.wait_event(event))
        if int(getattr(event, "pool_generation", 0)) == generation and event.query():
            self.event_pool.release(event)
        self._clear_inflight(entry)
        if entry.key in self._inflight:
            self._inflight.pop(entry.key, None)
            self._inflight_h2d_bytes = max(0, self._inflight_h2d_bytes - entry.nbytes)
        if entry.state == PageState.PREFETCHING:
            entry.state = PageState.PROBATION
        return wait_ms

    def _pin_for_request(self, entry: PageEntry, request_id: str) -> None:
        state = self._require_request(request_id)
        self.cache.pin(entry.key)
        state.active_pins[entry.key] = state.active_pins.get(entry.key, 0) + 1

    def _on_evict(self, entry: PageEntry) -> None:
        self.telemetry.add_eviction_probation()
        if entry.speculative and not entry.prefetch_resolved:
            entry.prefetch_resolved = True
            self.telemetry.add_useless_prefetch()
        # Cache still holds device_tensors. Finish reads before it clears them.
        self._release_page_events(entry)
        table = self.layer_tables.get(entry.key.layer_id)
        if table is not None:
            table.remove(entry.key.expert_id)
        self._note_memory()

    def _on_demote(self, entry: PageEntry) -> None:
        self.telemetry.add_protected_demotion()
        self._layer_table(entry.key.layer_id).insert(entry)

    def _claim_staging_slot(
        self,
        entry: PageEntry,
        held: set[int],
        d2d_stream: StreamHandle,
    ) -> _StagingSlot | None:
        for slot in self._staging_slots:
            if slot.index in held:
                continue
            if self._fit_staging_slot(slot, entry, d2d_stream):
                held.add(slot.index)
                return slot
        if len(self._staging_slots) >= self.config.d2d_staging_slots:
            return None
        slot = _StagingSlot(len(self._staging_slots))
        if not self._fit_staging_slot(slot, entry, d2d_stream):
            return None
        self._staging_slots.append(slot)
        held.add(slot.index)
        return slot

    def _fit_staging_slot(
        self,
        slot: _StagingSlot,
        entry: PageEntry,
        d2d_stream: StreamHandle | None = None,
    ) -> bool:
        stream = d2d_stream if d2d_stream is not None else self.stream_pool.d2d_stream
        # Reuse and free both mutate the slot. Order that after the compute
        # stream which still consumes the previous contents. Do not
        # host-synchronize compute; ``wait_stream`` only queues a device wait.
        self._wait_for_published_slot(slot, stream)
        source = entry.device_tensors
        if not source:
            return False
        matches = (
            bool(slot.tensors)
            and set(slot.tensors) == set(source)
            and all(
                slot.tensors[name].shape == tensor.shape
                and slot.tensors[name].dtype == tensor.dtype
                for name, tensor in source.items()
            )
        )
        if matches:
            return True
        new_bytes = sum(tensor_nbytes(tensor) for tensor in source.values())
        if (
            self.cache.allocated_bytes
            + self.cache.reserved_staging_bytes
            - slot.nbytes
            + new_bytes
            > self.config.device_memory_budget_bytes
        ):
            return False
        # Drop the old buffers before the new allocation so the two shapes
        # never coexist in the live allocator.
        old_nbytes = slot.nbytes
        slot.tensors.clear()
        slot.nbytes = 0
        new_base = self.cache.reserved_staging_bytes - old_nbytes
        self.cache.set_reserved_staging_bytes(new_base)
        self._staging_bytes = new_base
        allocated: TensorMap = {}
        try:
            for name, tensor in source.items():
                allocated[name] = self.backend.allocate_device_tensor(
                    tuple(tensor.shape), tensor.dtype
                )
        except Exception:  # noqa: BLE001
            allocated.clear()
            return False
        slot.tensors = allocated
        slot.nbytes = new_bytes
        self.cache.set_reserved_staging_bytes(new_base + new_bytes)
        self._staging_bytes = new_base + new_bytes
        self._note_memory()
        return True

    def _allocate_like(self, payload: ExpertPayload) -> TensorMap:
        return {
            name: self.backend.allocate_device_tensor(tuple(tensor.shape), tensor.dtype)
            for name, tensor in payload.tensors.items()
        }

    def _copy_on(
        self,
        stream: StreamHandle,
        payload: ExpertPayload,
        destination: TensorMap,
        kind: str,
    ) -> float:
        for name, source in payload.tensors.items():
            async_copy_tensor(source, destination[name], stream, self.backend)
        return float(stream.record_copy(kind, payload.nbytes))

    def _build_context(
        self,
        layer_id: int,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor | None,
        next_layer_id: int | None,
        next_router_weight: torch.Tensor | None,
        top_k: int | None,
        topk_ids: torch.Tensor,
        request_id: str,
    ) -> PredictionContext:
        if router_weight is not None:
            self._routers[layer_id] = router_weight
        if next_router_weight is not None:
            target = next_layer_id if next_layer_id is not None else layer_id + 1
            self._routers[target] = next_router_weight
        if top_k is not None:
            resolved_k = int(top_k)
        elif topk_ids.ndim >= 1 and topk_ids.shape[-1] > 0:
            resolved_k = int(topk_ids.shape[-1])
        else:
            resolved_k = 1
        return PredictionContext(
            current_layer_id=layer_id,
            next_layer_id=next_layer_id,
            hidden_states=hidden_states,
            router_weights_by_layer=dict(self._routers),
            top_k=resolved_k,
            recent_history={
                layer: list(experts)
                for layer, experts in self._history.get(request_id, {}).items()
            },
            request_id=request_id,
        )

    def _layer_table(self, layer_id: int) -> LayerPageTable:
        table = self.layer_tables.get(layer_id)
        if table is None:
            table = LayerPageTable(layer_id)
            self.layer_tables[layer_id] = table
        return table

    def _require_request(self, request_id: str) -> RequestState:
        state = self._requests.get(request_id)
        if state is None:
            raise PagedMoEError(
                f"unknown request {request_id!r}; call begin_request first"
            )
        return state

    def transfer_expert_d2d_to(
        self,
        target_manager: ExpertOffloadManager,
        layer_id: int,
        expert_id: int,
        request_id: str | None = None,
    ) -> bool:
        """Migrate one resident expert onto ``target_manager``.

        ``stage_experts_d2d`` only fills an intra-device staging slot. This
        method copies across managers. A source page that is still prefetching
        is ordered on the source D2D stream before the copy. The target event
        is acquired before the target allocation. Returns ``False`` when the
        source page is absent or the target hard budget cannot hold it.
        Returns ``True`` when the target already has the expert.
        """
        if self is target_manager:
            with self._lock:
                self._check_open()
                entry = self.cache.get_entry(ExpertKey(layer_id, expert_id))
                return entry is not None and bool(entry.device_tensors)
        if id(self) < id(target_manager):
            with self._lock, target_manager._lock:
                return self._transfer_expert_d2d_locked(
                    target_manager, layer_id, expert_id, request_id
                )
        with target_manager._lock, self._lock:
            return self._transfer_expert_d2d_locked(
                target_manager, layer_id, expert_id, request_id
            )

    def _transfer_expert_d2d_locked(
        self,
        target_manager: ExpertOffloadManager,
        layer_id: int,
        expert_id: int,
        request_id: str | None,
    ) -> bool:
        self._check_open()
        target_manager._check_open()
        key = ExpertKey(layer_id, expert_id)
        entry = self.cache.get_entry(key)
        if entry is None or not entry.device_tensors:
            return False
        owned = self._owned_inflight(entry)
        if owned is not None:
            self.stream_pool.d2d_stream.wait_event(owned)
        held = target_manager.cache.get_entry(key)
        if held is not None and held.device_tensors is not None:
            return True
        nbytes = sum(tensor_nbytes(tensor) for tensor in entry.device_tensors.values())
        try:
            reserved = target_manager.cache.reserve_for_demand(key, nbytes)
        except (CacheBudgetExceededError, AllPagesPinnedError, ValueError):
            return False
        enqueued = False
        event: EventHandle | None = None
        try:
            event = target_manager.event_pool.acquire()
            owned = self._owned_inflight(entry)
            if owned is not None:
                target_manager.stream_pool.d2d_stream.wait_event(owned)
            tensors = {
                name: target_manager.backend.allocate_device_tensor(
                    tuple(tensor.shape), tensor.dtype
                )
                for name, tensor in entry.device_tensors.items()
            }
            d2d = target_manager.stream_pool.d2d_stream
            for name, source in entry.device_tensors.items():
                enqueued = True
                async_copy_tensor(source, tensors[name], d2d, target_manager.backend)
            d2d.record_copy("d2d", nbytes)
            event.record(d2d)
            reserved.device_tensors = tensors
            reserved.prefetch_resolved = True
            reserved.speculative = False
            self._bind_inflight(reserved, event)
            event.synchronize()
            target_manager.event_pool.release(event)
            self._clear_inflight(reserved)
            reserved.state = PageState.PROBATION
            event = None
        except EventPoolExhaustedError:
            if event is not None:
                target_manager.event_pool.release(event)
            if target_manager.cache.contains(key):
                reserved.prefetch_resolved = True
                target_manager.cache.discard(key)
            return False
        except Exception:
            if event is not None:
                target_manager._abort_event(
                    event,
                    enqueued,
                    target_manager.stream_pool.d2d_stream,
                )
            reserved.device_tensors = None
            self._clear_inflight(reserved)
            try:
                del tensors
            except UnboundLocalError:
                pass
            if target_manager.cache.contains(key):
                reserved.prefetch_resolved = True
                target_manager.cache.discard(key)
            raise
        self.telemetry.add_d2d(nbytes, 1)
        target_manager.telemetry.add_d2d(nbytes, 1)
        target_manager._layer_table(layer_id).insert(reserved)
        if request_id is not None and request_id in target_manager._requests:
            target_manager._pin_for_request(reserved, request_id)
        target_manager._note_memory()
        return True

    def _abort_event(
        self,
        event: EventHandle,
        enqueued: bool,
        stream: StreamHandle | None = None,
    ) -> None:
        """Drain queued copies, then return ``event`` to the pool.

        Nothing queued: release without synchronizing an unrecorded accelerator
        event. ``mark_completed`` on that event calls ``raw.synchronize()``,
        which does not wait for H2D or D2D copies queued before ``record``.
        """
        if enqueued:
            self._synchronize_recorded_copy(event, stream)
        self.event_pool.release(event)

    def _synchronize_recorded_copy(
        self,
        event: EventHandle,
        stream: StreamHandle | None,
    ) -> None:
        """Wait for copies owned by ``stream``.

        When ``event`` was never recorded, record it on ``stream`` and then
        synchronize the event. If ``record`` itself fails, synchronize the
        transfer stream.
        """
        if not event.recorded:
            if stream is None:
                return
            try:
                event.record(stream)
            except Exception:  # noqa: BLE001
                stream.synchronize()
                return
        try:
            event.synchronize()
        except Exception:
            if stream is None:
                raise
            stream.synchronize()

    def _wait_for_published_slot(self, slot: _StagingSlot, d2d: StreamHandle) -> None:
        consumer = slot.published_compute
        if consumer is None:
            return
        d2d.wait_stream(consumer)
        slot.published_compute = None

    def _track_d2d_read(self, entries: list[PageEntry], event: EventHandle) -> None:
        """Remember an incomplete batch D2D event on each source page."""
        if event.query():
            return
        generation = int(getattr(event, "pool_generation", 0))
        for entry in entries:
            if any(
                existing is event and seen == generation
                for existing, seen in entry.d2d_read_events
            ):
                continue
            entry.d2d_read_events.append((event, generation))

    def _bind_inflight(self, entry: PageEntry, event: EventHandle) -> None:
        """Remember the checkout that owns this page's H2D event."""
        entry.inflight_event = event
        entry.inflight_generation = int(getattr(event, "pool_generation", 0))

    def _clear_inflight(self, entry: PageEntry) -> None:
        entry.inflight_event = None
        entry.inflight_generation = 0

    def _owned_inflight(self, entry: PageEntry) -> EventHandle | None:
        """Return the H2D event this page still owns.

        A mismatched ``pool_generation`` means the pool already handed the same
        object to a newer operation. Drop the stale token and leave that
        operation alone.
        """
        event = entry.inflight_event
        if event is None:
            return None
        if int(getattr(event, "pool_generation", 0)) != int(entry.inflight_generation):
            self._clear_inflight(entry)
            return None
        return event

    def _release_page_events(self, entry: PageEntry) -> None:
        """Finish H2D and D2D uses of ``entry`` before its tensors are dropped."""
        generation = int(entry.inflight_generation)
        inflight = self._owned_inflight(entry)
        tracked = entry.key in self._inflight
        self._clear_inflight(entry)
        if inflight is not None:
            if not inflight.query():
                self._synchronize_recorded_copy(inflight, self.stream_pool.h2d_stream)
            if (
                int(getattr(inflight, "pool_generation", 0)) == generation
                and inflight.query()
            ):
                self.event_pool.release(inflight)
        if tracked:
            self._inflight.pop(entry.key, None)
            self._inflight_h2d_bytes = max(0, self._inflight_h2d_bytes - entry.nbytes)
        pending = list(entry.d2d_read_events)
        entry.d2d_read_events = []
        for event, generation in pending:
            self._release_d2d_read(event, generation)

    def _release_d2d_read(self, event: EventHandle, generation: int) -> None:
        """Drop one recorded D2D read token.

        A mismatched ``pool_generation`` means the pool already handed the same
        object to a newer operation. Leave that operation alone.
        """
        self._forget_d2d_token(event, generation)
        if int(getattr(event, "pool_generation", 0)) != generation:
            return
        if not event.query():
            self._synchronize_recorded_copy(event, self.stream_pool.d2d_stream)
        # Never recycle an event whose query() is still false, and never
        # release an event whose generation moved during the wait.
        if int(getattr(event, "pool_generation", 0)) == generation and event.query():
            self.event_pool.release(event)

    def _forget_d2d_token(self, event: EventHandle, generation: int) -> None:
        for other in self.cache.all_entries():
            other.d2d_read_events = [
                item
                for item in other.d2d_read_events
                if not (item[0] is event and item[1] == generation)
            ]

    def _note_memory(self) -> None:
        current = self.cache.allocated_bytes + self._staging_bytes
        budget = self.config.device_memory_budget_bytes
        if current > budget:
            raise PagedMoEError(f"device memory {current} exceeded budget {budget}")
        self.telemetry.note_device_memory(current)

    def _check_open(self) -> None:
        if self._closed:
            raise PagedMoEError("ExpertOffloadManager is closed")


def swiglu_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_tensors: Mapping[int, Mapping[str, torch.Tensor]],
) -> torch.Tensor:
    """Reference SwiGLU MoE. Empty batches and ``-1`` padding are ignored.

    ``w13_weight @ x`` splits into gate and up. The output is
    ``w2(silu(gate) * up)``, weighted by the router and summed over experts.
    Weights stored as ``[hidden, out]`` are accepted when the leading
    dimension matches the activation.
    """
    squeeze = hidden_states.ndim == 1
    hidden = hidden_states.unsqueeze(0) if squeeze else hidden_states
    if hidden.ndim != 2:
        raise PagedMoEError(
            f"hidden_states must be [T, H] or [H], got {tuple(hidden_states.shape)}"
        )
    tokens, hidden_size = hidden.shape
    output = torch.zeros(tokens, hidden_size, dtype=torch.float32, device=hidden.device)
    if tokens == 0 or topk_ids.numel() == 0:
        result = output.to(dtype=hidden.dtype)
        return result.squeeze(0) if squeeze else result

    ids = topk_ids.detach()
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    weights = topk_weights.detach().to(device=hidden.device, dtype=torch.float32)
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
    if ids.shape[0] != tokens or weights.shape[0] != tokens:
        raise PagedMoEError(
            f"topk batch {tuple(ids.shape)} does not match hidden {tuple(hidden.shape)}"
        )
    if ids.shape[-1] != weights.shape[-1]:
        raise PagedMoEError(
            f"topk ids {tuple(ids.shape)} do not match weights {tuple(weights.shape)}"
        )

    activation = hidden.float()
    seen = {int(value) for value in ids.reshape(-1).tolist()}
    for expert_id in seen:
        if expert_id < 0:
            continue
        tensors = expert_tensors.get(expert_id)
        if tensors is None:
            raise PagedMoEError(f"missing device weights for expert {expert_id}")
        expert_out = _expert_forward(activation, tensors)
        mask = ids == expert_id
        scale = (weights * mask.to(dtype=weights.dtype)).sum(dim=-1, keepdim=True)
        output = output + expert_out * scale
    result = output.to(dtype=hidden.dtype)
    return result.squeeze(0) if squeeze else result


def _expert_forward(
    hidden: torch.Tensor, tensors: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    if "w13_weight" not in tensors or "w2_weight" not in tensors:
        raise PagedMoEError("expert is missing w13_weight or w2_weight")
    w13 = _prepare_weight(
        tensors["w13_weight"],
        tensors,
        ("w13_weight_scale", "w13_scale"),
        hidden.device,
    )
    w2 = _prepare_weight(
        tensors["w2_weight"],
        tensors,
        ("w2_weight_scale", "w2_scale"),
        hidden.device,
    )
    hidden_size = hidden.shape[-1]
    if w13.shape[-1] == hidden_size:
        gate_up = F.linear(hidden, w13)
    elif w13.shape[0] == hidden_size:
        gate_up = hidden @ w13
    else:
        raise PagedMoEError(
            f"w13_weight shape {tuple(w13.shape)} is incompatible with hidden {hidden_size}"
        )
    if gate_up.shape[-1] % 2 != 0:
        raise PagedMoEError("w13 output must be even (gate concatenated with up)")
    midpoint = gate_up.shape[-1] // 2
    gate = gate_up[..., :midpoint]
    up = gate_up[..., midpoint:]
    activated = F.silu(gate) * up
    if w2.shape[-1] == activated.shape[-1]:
        return F.linear(activated, w2)
    if w2.shape[0] == activated.shape[-1]:
        return activated @ w2
    raise PagedMoEError(
        f"w2_weight shape {tuple(w2.shape)} is incompatible with "
        f"intermediate {activated.shape[-1]}"
    )


def _prepare_weight(
    weight: torch.Tensor,
    tensors: Mapping[str, torch.Tensor],
    scale_names: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    value = weight.detach()
    if value.ndim == 3 and value.shape[0] == 1:
        value = value.squeeze(0)
    value = value.to(device=device, dtype=torch.float32)
    for name in scale_names:
        if name not in tensors:
            continue
        scale = tensors[name].detach().to(device=device, dtype=torch.float32)
        try:
            value = value * scale
        except RuntimeError as exc:
            raise PagedMoEError(
                f"cannot broadcast {name} onto the expert weight"
            ) from exc
    return value


def _call_predictor_update(
    predictor: ExpertPredictor,
    layer_id: int,
    expert_ids: Sequence[int],
    request_id: str,
) -> None:
    """Pass ``request_id`` only when ``update`` accepts it.

    Custom ``ExpertPredictor`` subclasses that still take
    ``(layer_id, actual_experts)`` keep working.
    """
    update = predictor.update
    try:
        parameters = inspect.signature(update).parameters
    except (TypeError, ValueError):
        update(layer_id, expert_ids)
        return
    accepts_request = "request_id" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if accepts_request:
        update(layer_id, expert_ids, request_id=request_id)
        return
    update(layer_id, expert_ids)


def _backend_for(config: PagedMoEConfig) -> DeviceBackend:
    device = config.normalized_device
    if device.type == "cpu":
        return CPUDeviceBackend(
            h2d_bandwidth_bytes_per_ms=config.h2d_bandwidth_bytes_per_ms,
            d2d_bandwidth_bytes_per_ms=config.d2d_bandwidth_bytes_per_ms,
            auto_complete_events=config.auto_complete_events,
        )
    return get_device_backend(device)


def _dedupe_expert_ids(expert_ids: Sequence[int]) -> list[int]:
    if isinstance(expert_ids, torch.Tensor):
        flat = expert_ids.detach().to(device="cpu").reshape(-1).tolist()
    else:
        flat = list(expert_ids)
    unique: list[int] = []
    seen = set()
    for raw in flat:
        expert_id = int(raw)
        if expert_id < 0 or expert_id in seen:
            continue
        seen.add(expert_id)
        unique.append(expert_id)
    return unique


def _expert_ids_from_topk(topk_ids: torch.Tensor) -> list[int]:
    if topk_ids.numel() == 0:
        return []
    return _dedupe_expert_ids(topk_ids.detach().to(device="cpu").reshape(-1).tolist())
