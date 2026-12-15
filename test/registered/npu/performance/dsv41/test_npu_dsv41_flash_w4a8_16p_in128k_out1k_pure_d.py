"""DSV4.1-Flash w4a8 A3 (single node, 16P) exit scenario: pure decode 128k/1k, 100% shared prefix.

TEMPORARY: only used to trigger the CI run, do not merge.

Server profile = AkiYangDev/sglang issue #15 (TP16 / attn-DP16 / EP16, DSPARK 15/16).
Gate: Success 1024 / Failed 0, output token throughput / 8 >= 1900 tok/s per card, mean TPOT < 20 ms.
"""

import logging
import unittest

from sglang.test.ascend.e2e.dsv41_exit_perf import Dsv41FlashA3PureDecodeTestCase
from sglang.test.ci.ci_register import register_npu_ci

logger = logging.getLogger(__name__)

register_npu_ci(est_time=3600, suite="", nightly=True, disabled="performance testcase")


class TestNPUDsv41FlashW4a8A3PureDecode(Dsv41FlashA3PureDecodeTestCase):
    """A3 pure decode 128k/1k, 1024 requests x (131072 in / 1024 out), cached prefix 130944."""


if __name__ == "__main__":
    unittest.main()
