"""Variant of test_npu_kimi_k3_w4a8_32p_mix_p128_cache90_l3: L3 store disabled (= the dev's original measured profile).

Stage-2/3 matrix entry: same scenario and protocol as the base case.
"""

import unittest  # noqa: E402

import test_npu_kimi_k3_w4a8_32p_mix_p128_cache90_l3 as base  # noqa: E402
from sglang.test.ci.ci_register import register_npu_ci  # noqa: E402

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixP128Cache90L3NoL3(base.TestNPUKimiK3W4A832PMixP128Cache90L3):
    """See module docstring."""

    l3 = False  # the dev's original p-cache profile (no L3 store)

if __name__ == "__main__":
    unittest.main()
