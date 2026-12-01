"""Kimi-K3 W4A8 32P (4-node PD-mix, A3) exit scenario -- Excel "A3" row 5: pure prefill 64k/1k, 90 % prefix, L3 (Mooncake) pooling.

Server profile = dev measured-best "p64-cache90" (k3-best-cases-20261201) + L3 HiCache (Mooncake store).
Gate: TTFT avg < 6000 ms. Throughput floors are loose (about 80% of the dev's 3-round mean); the latency SLO is the acceptance criterion.
"""

import logging
import unittest

from sglang.test.ascend.e2e.kimi_k3_exit_perf import (
    P64_CACHE90_ENVS,
    KimiK3ExitPerfBase,
    p64_cache90_pp4_args,
    context_length,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import assert_metrics
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixP64Cache90L3(KimiK3ExitPerfBase):
    """Excel A3 row 5 - pure prefill 64k/1k, 90% prefix via L3 (Mooncake), TTFT avg < 6 s, C=11, TP16/PP4."""

    other_args = p64_cache90_pp4_args(context_length(69632, short=False))
    node_envs = P64_CACHE90_ENVS

    l3 = True

    ttft = 6000.0
    request_throughput = 1.6  # dev best: 11 req / 5.87 s = 1.88 req/s

    def test_npu_kimi_k3_w4a8_32p_mix_p64_cache90_l3(self):
        """Excel A3 row 5 - pure prefill 64k/1k, 90% prefix via L3 (Mooncake), TTFT avg < 6 s, C=11, TP16/PP4."""
        metrics = self.run_exit_benchmark(
            input_len=65536,
            output_len=1,
            concurrency=11,
            cache_pct=90,
            dp=1,
            num_groups=1,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
