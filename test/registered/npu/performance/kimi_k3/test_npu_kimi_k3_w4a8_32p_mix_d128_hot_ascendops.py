"""Variant of test_npu_kimi_k3_w4a8_32p_mix_d128_hot: MoE backend ascend_ops (--moe-a2a-backend ascend_ops, prefill=alltoallv / decode=low_latency) instead of deepep.

Stage-2/3 matrix entry: same scenario and protocol as the base case.
Round 4: decode data is natural ShareGPT text (decode_data="nat"), same as round 3,
so the only difference from the round-3 numbers is the MoE backend.
The environment variable must be set before the helper module is imported.
"""

import os

os.environ["KIMI_K3_MOE_BACKEND"] = "ascend_ops"

import unittest  # noqa: E402

import test_npu_kimi_k3_w4a8_32p_mix_d128_hot as base  # noqa: E402
from sglang.test.ci.ci_register import register_npu_ci  # noqa: E402

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixD128HotAscendOps(base.TestNPUKimiK3W4A832PMixD128Hot):
    """See module docstring."""

    decode_data = "nat"

if __name__ == "__main__":
    unittest.main()
