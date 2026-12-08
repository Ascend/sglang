"""Variant of test_npu_kimi_k3_w4a8_32p_mix_d128_hot: decode on natural ShareGPT text.

Same scenario, launch arguments and protocol as the base case; the only difference is
that the 100% prefix is one natural-text prompt (token ids from the ShareGPT test file,
identical for every DP) instead of GeneratedSharedPrefixDataset's random token ids.
This matches the dev team's best-case runs and lets TPOT/accept length be compared
against the exit-sheet baseline.
"""

import unittest  # noqa: E402

import test_npu_kimi_k3_w4a8_32p_mix_d128_hot as base  # noqa: E402
from sglang.test.ci.ci_register import register_npu_ci  # noqa: E402

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUKimiK3W4A832PMixD128HotNat(base.TestNPUKimiK3W4A832PMixD128Hot):
    """See module docstring."""

    decode_data = "nat"


if __name__ == "__main__":
    unittest.main()
