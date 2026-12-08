import os
import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ascend.test_ascend_utils import MIMO_V2_5_W8A8_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

# TEMP (validation only): register the manual MiMo MultiLayer case so the
# validation workflow can enumerate it in the full-acc-8-npu-a3 suite.
register_npu_ci(est_time=3600, suite="full-acc-8-npu-a3", nightly=True)


class TestMiMoV25W8A8GraphWithMTP(GSM8KAscendMixin, CustomTestCase):
    """Testcase: Verify the inference accuracy of MiMo-V2.5-W8A8 on GSM8K with cuda graph and MTP (speculative decoding).

    [Test Category] Model
    [Test Target] XiaomiMiMo/MiMo-V2.5-W8A8
    [Test Config] Prefill+Decode, cuda graph enabled, EAGLE speculative decoding, modelslim quantization
    """

    model = MIMO_V2_5_W8A8_WEIGHTS_PATH
    accuracy = 0.9
    # The 294GB W8A8 checkpoint plus the 16-batch decode-graph capture needs
    # well over the default 10-minute server-launch timeout on A3.
    timeout_for_server_launch = 2400
    # Match the developer's MiMo launch script (deepep + multimodal + FIA env).
    env = {
        **GSM8KAscendMixin.env,
        "ASCEND_USE_FIA": "1",
        "HCCL_BUFFSIZE": "1536",
        "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "256",
        "HCCL_OP_EXPANSION_MODE": "AIV",
        "HCCL_SOCKET_IFNAME": "lo",
        "GLOO_SOCKET_IFNAME": "lo",
        "DEEPEP_NORMAL_LONG_SEQ_ROUND": "32",
        "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "3584",
        "ASCEND_MF_STORE_URL": "tcp://127.0.0.1:24669",
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "3600",
        "SGLANG_ENABLE_SPEC_V2": "1",
        "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
        "SGLANG_DEEPEP_BF16_DISPATCH": "0",
        "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
        "DEEPEP_HYBRID_DEPLOYMENT": "1",
    }
    other_args = [
        "--random-seed",
        "171032985",
        "--trust-remote-code",
        "--device",
        "npu",
        "--mem-fraction-static",
        "0.75",
        "--attention-backend",
        "ascend",
        "--tp-size",
        "8",
        "--reasoning-parser",
        "mimo",
        "--disable-radix-cache",
        "--max-running-requests",
        "64",
        "--cuda-graph-bs-decode",
        "1",
        "2",
        "4",
        "8",
        "16",
        "24",
        "32",
        "--speculative-algorithm",
        "EAGLE",
        "--speculative-num-steps",
        "3",
        "--speculative-eagle-topk",
        "1",
        "--speculative-num-draft-tokens",
        "4",
        "--enable-multi-layer-eagle",
        "--quantization",
        "modelslim",
        "--speculative-draft-model-quantization",
        "unquant",
        "--attn-dp-size",
        "2",
        "--enable-dp-lm-head",
        "--enable-multimodal",
        "--mm-enable-dp-encoder",
        "--mm-attention-backend",
        "ascend_attn",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "auto",
        "--skip-server-warmup",
    ]

    def test_gsm8k(self):
        if os.environ.get("SGLANG_NPU_FULL_ACCURACY") == "1":
            # TEMP: the PR pipeline guard defaults to a one-prompt smoke.
            import sglang.test.ascend.npu_eval_accuracy_kit as kit

            kit._is_pr_pipeline = False
        super().test_gsm8k()


if __name__ == "__main__":
    unittest.main()
