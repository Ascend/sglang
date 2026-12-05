"""Kimi-K3 W4A8 32P (4-node PD-mix, A3) exit scenario -- Excel "A3" row 3: pure prefill 64k/1k, prefix cache 0 %.

Server profile = dev measured-best "p64" (k3-best-cases-20261201).
Gate: TTFT avg < 10000 ms. Throughput floors are loose (about 80% of the dev's 3-round mean); the latency SLO is the acceptance criterion.
"""

import logging
import unittest

from sglang.test.ascend.e2e.kimi_k3_exit_perf import (
    COLD_PREFILL_ENVS,
    KimiK3ExitPerfBase,
    cold_prefill_pp4_args,
    context_length,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import assert_metrics
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixP64Cold(KimiK3ExitPerfBase):
    """Excel A3 row 3 - pure prefill 64k/1k, cache 0%, TTFT avg < 10 s, C=1, TP16/PP4."""

    other_args = cold_prefill_pp4_args(context_length(135168, short=False))
    node_envs = COLD_PREFILL_ENVS

    ttft = 10000.0
    request_throughput = 0.12  # dev best: 1 req / 7.13 s = 0.14 req/s

    def test_npu_kimi_k3_w4a8_32p_mix_p64_cold(self):
        """Excel A3 row 3 - pure prefill 64k/1k, cache 0%, TTFT avg < 10 s, C=1, TP16/PP4."""
        metrics = self.run_exit_benchmark(
            input_len=65536,
            output_len=1,
            concurrency=1,
            cache_pct=0,
            dp=1,
            num_groups=1,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
