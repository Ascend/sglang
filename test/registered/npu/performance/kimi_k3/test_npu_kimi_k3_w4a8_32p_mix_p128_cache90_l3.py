"""Kimi-K3 W4A8 32P (4-node PD-mix, A3) exit scenario -- Excel "A3" row 6: pure prefill 128k/1k, 90 % multi-prefix, L3 (Mooncake) pooling.

Server profile = dev measured-best "p128-cache" (k3-best-cases-20261201) + L3 HiCache (Mooncake store).
Gate: TTFT avg < 10000 ms. Throughput floors are loose (about 80% of the dev's 3-round mean); the latency SLO is the acceptance criterion.
"""

import logging
import unittest

from sglang.test.ascend.e2e.kimi_k3_exit_perf import (
    P128_CACHE_ENVS,
    KimiK3ExitPerfBase,
    p128_cache_tp64_dp4_args,
    context_length,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import assert_metrics
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixP128Cache90L3(KimiK3ExitPerfBase):
    """Excel A3 row 6 - pure prefill 128k/1k, 90% multi-prefix (one prefix per attention DP) via L3 (Mooncake), TTFT avg < 10 s, C=4, TP64/attn-DP4."""

    other_args = p128_cache_tp64_dp4_args(context_length(135168, short=False))
    node_envs = P128_CACHE_ENVS

    l3 = True

    ttft = 10000.0
    request_throughput = 0.37  # dev best: 4 req / 9.5 s = 0.42 req/s

    def test_npu_kimi_k3_w4a8_32p_mix_p128_cache90_l3(self):
        """Excel A3 row 6 - pure prefill 128k/1k, 90% multi-prefix (one prefix per attention DP) via L3 (Mooncake), TTFT avg < 10 s, C=4, TP64/attn-DP4."""
        metrics = self.run_exit_benchmark(
            input_len=131072,
            output_len=1,
            concurrency=4,
            cache_pct=90,
            dp=4,
            num_groups=4,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
