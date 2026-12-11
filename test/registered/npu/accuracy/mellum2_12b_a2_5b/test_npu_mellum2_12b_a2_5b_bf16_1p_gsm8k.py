import os
import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyTestCaseBase,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=3600,
    suite="full-test-1-npu-a3",
    nightly=False,
    disabled="Pending measured Ascend A3 / 8x910B3 GSM8K accuracy baseline; set accuracy float before enabling nightly.",
)

# Default is the Thinking checkpoint. Point SGLANG_TEST_MELLUM2_MODEL_PATH at
# JetBrains/Mellum2-12B-A2.5B-Base to run the base model on the same case.
MODEL_PATH = os.environ.get(
    "SGLANG_TEST_MELLUM2_MODEL_PATH",
    "JetBrains/Mellum2-12B-A2.5B-Thinking",
)

# True-machine E2E stays pending until the first Ascend A3 / 8x910B3 GSM8K
# measurement is recorded. Do not invent a baseline; accuracy stays None.
# CI is gated with register_npu_ci(disabled=..., nightly=False), so nightly
# does not run this file before a real threshold exists. Runtime is gated by
# @unittest.skipIf on the class, so setUpClass does not launch an NPU server,
# and by skipTest in test_gsm8k when accuracy is None.
MODEL_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_BUFFSIZE": "1536",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "ASCEND_USE_FIA": "1",
}

MODEL_OTHER_ARGS = [
    "--tp-size",
    1,
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--dtype",
    "bfloat16",
    "--mem-fraction-static",
    0.8,
    "--disable-radix-cache",
    "--chunked-prefill-size",
    4096,
    "--max-prefill-tokens",
    16384,
    "--cuda-graph-bs-decode",
    1,
    2,
    4,
    8,
    16,
    "--max-running-requests",
    16,
    "--watchdog-timeout",
    9000,
]

# None until the first Ascend A3 / 8x910B3 GSM8K score is measured. Assign
# that measured float here, then drop `disabled` and set nightly=True.
MEASURED_ACCURACY = None


@unittest.skipIf(
    MEASURED_ACCURACY is None,
    "Pending measured Ascend A3 / 8x910B3 GSM8K accuracy baseline; "
    "populate `accuracy` with a measured float before running.",
)
class TestNPUMellum2_12B_A2_5B_GSM8K(TestNpuAccuracyTestCaseBase):
    model = MODEL_PATH
    envs = MODEL_ENVS
    other_args = MODEL_OTHER_ARGS
    accuracy = MEASURED_ACCURACY
    datasets = ["gsm8k"]
    few_shot_num = 5
    generation_config = {"max_tokens": 8192, "temperature": 1.0}
    eval_batch_size = 16

    def test_gsm8k(self):
        if self.accuracy is None:
            self.skipTest(
                "Pending measured Ascend A3 / 8x910B3 GSM8K accuracy baseline; "
                "populate `accuracy` with a measured float before running."
            )
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
