import json
import os
import tempfile
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=2400, suite="nightly-acc-test-4-npu-a5", nightly=True)

# Based on the smallest existing DSPARK NPU test:
# test/registered/npu/accuracy/deepseek_v4_flash/test_npu_deepseek_v4_flash_fp8_4p_gpqa_a5.py
# (A5 4P, TP=4 / attn-dp-size=4). Only one short request is sent so the test
# stays focused on loading the three compact-mode parameters.
DSPARK_COMPACT_A5_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TASK_QUEUE_ENABLE": "1",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    # HCCL deepep
    "DEEPEP_HCCL_BUFFSIZE": "2560",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "256",
    # dsv4
    "IS_DEEPSEEK_V4": "1",
    "USE_FUSED_HC_PRE_ASCENDC": "1",
    "SGLANG_DSV4_NPU_FUSED_COMPRESSOR": "1",
    "SGLANG_DSV4_NPU_FUSED_COMPRESSOR_PREFILL": "1",
    # skip gpu branch
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    # performance
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "USE_NPU_MOE_GATING_TOP_K": "1",
    "ASCEND_LAUNCH_BLOCKING": "1",
    # DSpark compact mode for the new parameters
    "SGLANG_RAGGED_VERIFY_MODE": "compact",
}


def _build_other_args(sps_table_path: str, sts_path: str):
    return [
        "--page-size",
        128,
        "--tp-size",
        4,
        "--trust-remote-code",
        "--attention-backend",
        "dsv4",
        "--device",
        "npu",
        "--watchdog-timeout",
        9000,
        "--mem-fraction-static",
        0.73,
        "--max-running-requests",
        32,
        "--chunked-prefill-size",
        131072,
        "--max-prefill-tokens",
        131072,
        "--cuda-graph-bs-decode",
        1,
        2,
        4,
        "--kv-cache-dtype",
        "auto",
        "--enable-dp-lm-head",
        "--disable-radix-cache",
        "--attn-dp-size",
        4,
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-bs-prefill",
        128,
        "--reasoning-parser",
        "deepseek-v4",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
        "--speculative-draft-model-quantization",
        "fp8",
        "--speculative-draft-attention-backend",
        "ascend",
        "--speculative-num-draft-tokens",
        6,
        "--speculative-dspark-block-size",
        5,
        "--speculative-dspark-sps-table-path",
        sps_table_path,
        "--speculative-dspark-confidence-sts-path",
        sts_path,
        "--speculative-dspark-align-verify-tokens-to-graph-tier",
        "--moe-a2a-backend",
        "ascend_ops",
        "--moe-ascend-ops-config",
        '{"prefill":"allgather","decode":"low_latency"}',
        "--quantization",
        "fp8",
    ]


class TestNpuDSparkCompactParamsA5(CustomTestCase):
    """Smoke test for DSpark compact-mode parameters on A5 4P.

    [Test Category] Parameter
    [Test Target] --speculative-dspark-sps-table-path;
    --speculative-dspark-confidence-sts-path;
    --speculative-dspark-align-verify-tokens-to-graph-tier
    """

    def test_dspark_compact_sps_sts_align(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            sps_path = os.path.join(tmp_dir, "sps_table.json")
            sts_path = os.path.join(tmp_dir, "sts_calibration.json")
            with open(sps_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "sample_batch_tokens": [1, 8, 64, 192],
                        "sample_steps_per_sec": [1.0, 0.9, 0.7, 0.4],
                        "max_batch_tokens": 4096,
                    },
                    f,
                )
            with open(sts_path, "w", encoding="utf-8") as f:
                json.dump({"temperatures": [1.0, 0.98, 0.95, 0.9, 0.85]}, f)

            out_log = open(os.path.join(tmp_dir, "stdout.log"), "w+", encoding="utf-8")
            err_log = open(os.path.join(tmp_dir, "stderr.log"), "w+", encoding="utf-8")
            process = None
            try:
                process = popen_launch_server(
                    DEEPSEEK_V4_FLASH_DEFAULT_MODEL_PATH,
                    DEFAULT_URL_FOR_TEST,
                    timeout=3600,
                    other_args=_build_other_args(sps_path, sts_path),
                    env=DSPARK_COMPACT_A5_ENVS,
                    return_stdout_stderr=(out_log, err_log),
                )

                response = requests.post(
                    f"{DEFAULT_URL_FOR_TEST}/generate",
                    json={
                        "text": "The capital of France is",
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 32,
                        },
                    },
                    timeout=600,
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                self.assertTrue(data.get("text"), f"Empty generation output: {data}")

                out_log.flush()
                err_log.flush()
                out_log.seek(0)
                err_log.seek(0)
                log_content = out_log.read() + "\n" + err_log.read()
                self.assertIn(
                    "DSpark ragged-verify scheduler enabled (mode=compact",
                    log_content,
                )
                self.assertIn(f"sps_table={sps_path}", log_content)
                self.assertIn(
                    f"DSpark STS calibration loaded from {sts_path} (gamma=5)",
                    log_content,
                )
                self.assertNotIn(
                    "DSpark SPS table is uninitialized (flat)", log_content
                )
            finally:
                if process is not None:
                    kill_process_tree(process.pid)
                out_log.close()
                err_log.close()


if __name__ == "__main__":
    unittest.main()
