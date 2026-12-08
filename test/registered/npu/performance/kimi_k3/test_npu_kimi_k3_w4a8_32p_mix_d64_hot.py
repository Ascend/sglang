"""Kimi-K3 W4A8 32P (4-node PD-mix, A3) exit scenario -- Excel "A3" row 9: pure decode 64k/1k, 100 % prefix.

Server profile = dev measured-best "d64" (k3-best-cases-20261201).
Gate: TPOT avg < 30 ms. Throughput floors are loose (about 80% of the dev's 3-round mean); the latency SLO is the acceptance criterion.
"""

import logging
import unittest

from sglang.test.ascend.e2e.kimi_k3_exit_perf import (
    D64_ENVS,
    KimiK3ExitPerfBase,
    d64_args,
    context_length,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import assert_metrics
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixD64Hot(KimiK3ExitPerfBase):
    """Excel A3 row 9 - pure decode 64k/1k, 100% prefix, TPOT avg < 30 ms, C=16, TP64/attn-DP4, DSPARK."""

    other_args = d64_args(context_length(69632, short=False))
    node_envs = D64_ENVS

    tpot = 30.0
    output_token_throughput = 370.0  # dev best 3-round mean: 467 tok/s

    def test_npu_kimi_k3_w4a8_32p_mix_d64_hot(self):
        """Excel A3 row 9 - pure decode 64k/1k, 100% prefix, TPOT avg < 30 ms, C=16, TP64/attn-DP4, DSPARK."""
        metrics = self.run_exit_benchmark(
            input_len=65536,
            output_len=1024,
            concurrency=16,
            cache_pct=100,
            dp=4,
            num_groups=1,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
