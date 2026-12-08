"""Kimi-K3 W4A8 32P (4-node PD-mix, A3) exit scenario -- Excel "A3" row 11: pure decode 128k/1k, 100 % prefix.

Server profile = dev measured-best "d128" (k3-best-cases-20261201).
Gate: TPOT avg < 30 ms. Throughput floors are loose (about 80% of the dev's 3-round mean); the latency SLO is the acceptance criterion.
"""

import logging
import unittest

from sglang.test.ascend.e2e.kimi_k3_exit_perf import (
    D128_ENVS,
    KimiK3ExitPerfBase,
    d128_args,
    context_length,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import assert_metrics
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixD128Hot(KimiK3ExitPerfBase):
    """Excel A3 row 11 - pure decode 128k/1k, 100% prefix, TPOT avg < 30 ms, C=24, TP64/attn-DP4/DCP4, DSPARK."""

    other_args = d128_args(context_length(135168, short=False))
    node_envs = D128_ENVS

    tpot = 30.0
    output_token_throughput = 570.0  # dev best 3-round mean: 711 tok/s

    def test_npu_kimi_k3_w4a8_32p_mix_d128_hot(self):
        """Excel A3 row 11 - pure decode 128k/1k, 100% prefix, TPOT avg < 30 ms, C=24, TP64/attn-DP4/DCP4, DSPARK."""
        metrics = self.run_exit_benchmark(
            input_len=131072,
            output_len=1024,
            concurrency=24,
            cache_pct=100,
            dp=4,
            num_groups=1,
        )
        assert_metrics(self, metrics)


if __name__ == "__main__":
    unittest.main()
