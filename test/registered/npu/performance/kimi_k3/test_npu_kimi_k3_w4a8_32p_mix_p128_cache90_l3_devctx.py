"""Variant of test_npu_kimi_k3_w4a8_32p_mix_p128_cache90_l3: dev context-length (135168 / 69632) instead of the exit-sheet values (200K / 1M).

Stage-2/3 matrix entry: same scenario and protocol as the base case.
The environment variable must be set before the helper module is imported.
"""

import os

os.environ["KIMI_K3_CONTEXT_MODE"] = "dev"

import unittest  # noqa: E402

import test_npu_kimi_k3_w4a8_32p_mix_p128_cache90_l3 as base  # noqa: E402
from sglang.test.ci.ci_register import register_npu_ci  # noqa: E402

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixP128Cache90L3DevCtx(base.TestNPUKimiK3W4A832PMixP128Cache90L3):
    """See module docstring."""

if __name__ == "__main__":
    unittest.main()
