"""Variant of test_npu_kimi_k3_w4a8_32p_mix_d128_hot: L3 HiCache (Mooncake store) enabled: K3 standard-deployment comparison.

Stage-2/3 matrix entry: same scenario and protocol as the base case.
"""

import unittest  # noqa: E402

import test_npu_kimi_k3_w4a8_32p_mix_d128_hot as base  # noqa: E402
from sglang.test.ci.ci_register import register_npu_ci  # noqa: E402

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixD128HotL3(base.TestNPUKimiK3W4A832PMixD128Hot):
    """See module docstring."""

    l3 = True  # L3 Mooncake store on for a scenario that has it off by default

if __name__ == "__main__":
    unittest.main()
