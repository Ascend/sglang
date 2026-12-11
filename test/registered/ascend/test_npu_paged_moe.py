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
"""PagedMoE parity on CPU virtual time and, when present, Ascend NPU.

The CPU test uses a deterministic virtual clock. Its milliseconds are
simulated virtual time, not Atlas hardware latency. The NPU test is a
registered micro-E2E parity and smoke test: one warmup step, then a timed
decode that prints ``torch.npu.max_memory_allocated()``. It does not hard-code
NPU latency or throughput. Full serving-workload ITL and throughput validation
on Atlas 800T A2/A3 (8x910B3) remains a pending hardware run:

    pytest -v test/registered/ascend/test_npu_paged_moe.py
"""

from __future__ import annotations

import time
import unittest

import torch
from sglang.srt.layers.moe.paged_moe.adapter import AscendPagedMoEAdapter
from sglang.srt.layers.moe.paged_moe.config import PagedMoEConfig
from sglang.srt.layers.moe.paged_moe.predictor import (
    NullPredictor,
    RouterLookaheadPredictor,
)
from sglang.test.ci.ci_register import register_npu_ci
from torch import nn

register_npu_ci(est_time=60, suite="extra-a-test-npu")

HIDDEN = 8
INTERMEDIATE = 4
EXPERTS = 4
LAYERS = 4
DECODE_STEPS = 3
EXPERT_NBYTES = (2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE) * 4


def _npu_available() -> bool:
    """Return whether this process can allocate on ``npu:0``."""
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    npu = getattr(torch, "npu", None)
    if npu is None or not hasattr(npu, "is_available"):
        return False
    try:
        return bool(npu.is_available()) and torch.npu.device_count() > 0
    except Exception:  # noqa: BLE001
        return False


class _TinyMoE(nn.Module):
    """One fused SwiGLU MoE layer whose gate prefers expert 0 on positive inputs."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        generator = torch.Generator()
        generator.manual_seed(seed)
        self.w13_weight = torch.randn(
            EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator
        )
        self.w2_weight = torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
        self.gate = nn.Linear(HIDDEN, EXPERTS, bias=False)
        with torch.no_grad():
            self.gate.weight.fill_(-1.0)
            self.gate.weight[0] = 5.0


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyMoE(100 + layer) for layer in range(LAYERS)])


def _positive_hidden(device: torch.device | str) -> torch.Tensor:
    return torch.ones(2, HIDDEN, device=device)


def _keep_positive(_layer_id: int, hidden: torch.Tensor) -> torch.Tensor:
    """Feed every MoE layer the same positive activation."""
    return torch.ones_like(hidden)


def _open_adapter(
    config: PagedMoEConfig,
    predictor: NullPredictor | RouterLookaheadPredictor,
) -> AscendPagedMoEAdapter:
    model = _TinyModel()
    return AscendPagedMoEAdapter(
        model.layers,
        config,
        free_source_weights=True,
        top_k=1,
        predictor=predictor,
    )


def _decode(
    adapter: AscendPagedMoEAdapter,
    hidden: torch.Tensor,
    steps: int,
    overlap_ms: float,
    warmup_steps: int = 0,
) -> tuple[torch.Tensor, float]:
    """Run ``steps`` timed decodes after ``warmup_steps`` untimed forwards.

    The returned seconds cover only the timed forwards. Gate weights may live
    on CPU until routing; the adapter aligns them to ``hidden.device``.
    """
    for step in range(warmup_steps):
        adapter.forward_model(
            hidden,
            router_fn=None,
            non_expert_fn=_keep_positive,
            request_id=f"warmup-{step}",
            simulate_overlap_work_ms=0.0,
        )
    if hidden.device.type == "npu":
        torch.npu.synchronize()
    started = time.perf_counter()
    output = hidden
    for step in range(steps):
        output = adapter.forward_model(
            hidden,
            router_fn=None,
            non_expert_fn=_keep_positive,
            request_id=f"decode-{step}",
            simulate_overlap_work_ms=overlap_ms,
        )
    if hidden.device.type == "npu":
        torch.npu.synchronize()
    return output, time.perf_counter() - started


class TestNpuPagedMoE(unittest.TestCase):
    def test_cpu_simulation_on_demand_vs_lookahead_e2e(self) -> None:
        torch.manual_seed(0)
        budget = LAYERS * EXPERT_NBYTES
        config = PagedMoEConfig(
            device_memory_budget_bytes=budget,
            protected_ratio=0.6,
            prefetch_pollution_cap_ratio=1.0,
            max_prefetches_per_layer=1,
            min_prefetch_confidence=0.05,
            enable_prefetch=True,
            enable_d2d_staging=False,
            pin_host_memory=False,
            device="cpu",
            h2d_bandwidth_bytes_per_ms=float(EXPERT_NBYTES),
            auto_complete_events=True,
        )
        hidden = _positive_hidden("cpu")
        baseline = _open_adapter(config, NullPredictor())
        lookahead = _open_adapter(
            config,
            RouterLookaheadPredictor(min_confidence=0.05, max_prefetches=1),
        )
        try:
            baseline_out, _baseline_wall = _decode(
                baseline, hidden, DECODE_STEPS, overlap_ms=2.0
            )
            lookahead_out, _lookahead_wall = _decode(
                lookahead, hidden, DECODE_STEPS, overlap_ms=2.0
            )
            diff = (baseline_out - lookahead_out).abs().max().item()
            self.assertEqual(diff, 0.0)
            self.assertTrue(torch.equal(baseline_out, lookahead_out))
            for adapter in (baseline, lookahead):
                snap = adapter.manager.telemetry.snapshot()
                self.assertLessEqual(snap.peak_device_memory_bytes, budget)
                self.assertLessEqual(
                    adapter.manager.cache.allocated_bytes
                    + adapter.manager.cache.reserved_staging_bytes,
                    budget,
                )
                self.assertEqual(snap.runtime_disk_reads, 0)
                print(
                    adapter.manager.telemetry.format_report(
                        type(adapter.manager.predictor).__name__
                    )
                )
            base_metrics = baseline.manager.telemetry.snapshot()
            look_metrics = lookahead.manager.telemetry.snapshot()
            self.assertGreater(base_metrics.exposed_wait_time_ms, 0.0)
            self.assertLessEqual(
                look_metrics.exposed_wait_time_ms,
                base_metrics.exposed_wait_time_ms * 0.9,
            )
            self.assertGreater(look_metrics.cache_hit_rate, base_metrics.cache_hit_rate)
            self.assertGreater(look_metrics.overlapped_transfer_time_ms, 0.0)
            self.assertEqual(
                lookahead.manager.stream_pool.compute_stream.synchronize_count, 0
            )
        finally:
            baseline.close()
            lookahead.close()

    @unittest.skipUnless(_npu_available(), "Requires Ascend NPU (torch_npu)")
    def test_ascend_npu_on_demand_vs_lookahead_e2e(self) -> None:
        """Registered Ascend NPU micro-E2E parity and smoke test.

        One untimed warmup step runs before the timed decode. Gate weights are
        aligned onto ``npu:0`` with the hidden states. The test prints measured
        wall-clock stats and ``torch.npu.max_memory_allocated()``. It does not
        hard-code an NPU latency or throughput. Full serving-workload ITL and
        throughput validation on 8x910B3 remains a pending hardware run.
        """
        torch.manual_seed(0)
        device = torch.device("npu:0")
        torch.npu.reset_peak_memory_stats(device)
        budget = LAYERS * EXPERT_NBYTES * 2
        config = PagedMoEConfig(
            device_memory_budget_bytes=budget,
            protected_ratio=0.6,
            prefetch_pollution_cap_ratio=1.0,
            max_prefetches_per_layer=1,
            min_prefetch_confidence=0.05,
            enable_prefetch=True,
            enable_d2d_staging=False,
            pin_host_memory=True,
            device=device,
            auto_complete_events=True,
        )
        hidden = _positive_hidden(device)
        baseline = _open_adapter(config, NullPredictor())
        lookahead = _open_adapter(
            config,
            RouterLookaheadPredictor(min_confidence=0.05, max_prefetches=1),
        )
        try:
            baseline_out, baseline_s = _decode(
                baseline, hidden, DECODE_STEPS, overlap_ms=0.0, warmup_steps=1
            )
            lookahead_out, lookahead_s = _decode(
                lookahead, hidden, DECODE_STEPS, overlap_ms=0.0, warmup_steps=1
            )
            base_cpu = baseline_out.detach().float().cpu()
            look_cpu = lookahead_out.detach().float().cpu()
            self.assertEqual((base_cpu - look_cpu).abs().max().item(), 0.0)
            self.assertTrue(torch.equal(base_cpu, look_cpu))
            peak_bytes = int(torch.npu.max_memory_allocated(device))
            self.assertGreaterEqual(peak_bytes, 0)
            print(f"measured_torch_npu_max_memory_allocated_bytes={peak_bytes}")
            for name, adapter, elapsed in (
                ("NullPredictor", baseline, baseline_s),
                ("RouterLookaheadPredictor", lookahead, lookahead_s),
            ):
                snap = adapter.manager.telemetry.snapshot()
                self.assertLessEqual(snap.peak_device_memory_bytes, budget)
                self.assertLessEqual(
                    adapter.manager.cache.allocated_bytes
                    + adapter.manager.cache.reserved_staging_bytes,
                    budget,
                )
                self.assertEqual(snap.runtime_disk_reads, 0)
                itl_s = elapsed / float(DECODE_STEPS)
                steps_per_s = float(DECODE_STEPS) / elapsed if elapsed > 0.0 else 0.0
                print(adapter.manager.telemetry.format_report(name))
                print(
                    f"{name} measured_wall_s={elapsed:.6f} "
                    f"measured_decode_itl_s={itl_s:.6f} "
                    f"measured_decode_steps_per_s={steps_per_s:.6f}"
                )
            if baseline_s > 0.0:
                print(
                    "measured_lookahead_vs_ondemand_wall_ratio="
                    f"{lookahead_s / baseline_s:.6f}"
                )
            print(
                "full serving workload ITL and throughput on 8x910B3 "
                "remain a pending hardware run"
            )
        finally:
            baseline.close()
            lookahead.close()


if __name__ == "__main__":
    unittest.main()
