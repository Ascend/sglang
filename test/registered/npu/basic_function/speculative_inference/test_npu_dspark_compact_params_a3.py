import json
import os
import tempfile
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=2400, suite="full-acc-test-16-npu-a3", nightly=True)

# Based on the A3 16-die DSPARK accuracy test:
# test/registered/npu/accuracy/deepseek_v4_flash/test_npu_deepseek_v4_flash_w8a8_8p_gpqa.py
# It keeps the same W8A8 modelslim model/env/args (TP=16 / attn-dp-size=16)
# and only switches SGLANG_RAGGED_VERIFY_MODE from static to compact to load
# the three DSpark compact parameters. One short request keeps the test as a
# launch-and-serve smoke test instead of a full GPQA accuracy run.
DEEPSEEK_V4_FLASH_W8A8_DSPARK_16P_ENVS = {
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "HCCL_SOCKET_IFNAME": "lo",
    "GLOO_SOCKET_IFNAME": "lo",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    # skip gpu branch
    "SGLANG_OPT_FP8_WO_A_GEMM": "0",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "1",
    "SGLANG_DSV4_FP4_EXPERTS": "False",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    # DSPARK compact mode for the new parameters
    "SGLANG_RAGGED_VERIFY_MODE": "compact",
    # mtp
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    # deepep
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "DEEPEP_HCCL_BUFFSIZE": "2500",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "96",
    "DEEPEP_HYBRID_DEPLOYMENT": "1",
    # war barrier
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
}


def _build_other_args(sps_table_path: str, sts_path: str):
    return [
        "--page-size",
        128,
        "--tp-size",
        16,
        "--trust-remote-code",
        "--device",
        "npu",
        "--attention-backend",
        "dsv4",
        "--watchdog-timeout",
        9000,
        "--mem-fraction-static",
        0.62,
        "--prefill-max-requests",
        192,
        "--max-prefill-tokens",
        80000,
        "--chunked-prefill-size",
        131072,
        "--max-running-requests",
        192,
        "--attn-dp-size",
        16,
        "--moe-a2a-backend",
        "ascend_ops",
        "--moe-ascend-ops-config",
        '{"prefill":"allgather","decode":"low_latency"}',
        "--quantization",
        "modelslim",
        "--enable-dp-lm-head",
        "--kv-cache-dtype",
        "bfloat16",
        "--load-balance-method",
        "round_robin",
        "--cuda-graph-backend-prefill",
        "breakable",
        "--cuda-graph-bs-prefill",
        128,
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
        "--speculative-draft-model-quantization",
        "modelslim",
        "--speculative-draft-attention-backend",
        "ascend",
        "--speculative-num-draft-tokens",
        7,
        "--speculative-dspark-block-size",
        6,
        "--speculative-dspark-sps-table-path",
        sps_table_path,
        "--speculative-dspark-confidence-sts-path",
        sts_path,
        "--speculative-dspark-align-verify-tokens-to-graph-tier",
        "--cuda-graph-bs-decode",
        1,
        2,
        4,
        6,
        8,
        10,
        "--disable-radix-cache",
    ]


class TestNpuDSparkCompactParamsA3(CustomTestCase):
    """Smoke test for DSpark compact-mode parameters on A3 16-die W8A8.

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
                # gamma = --speculative-dspark-block-size = 6
                json.dump(
                    {"temperatures": [1.0, 0.98, 0.95, 0.9, 0.85, 0.8]},
                    f,
                )

            out_log = open(os.path.join(tmp_dir, "stdout.log"), "w+", encoding="utf-8")
            err_log = open(os.path.join(tmp_dir, "stderr.log"), "w+", encoding="utf-8")
            process = None
            try:
                process = popen_launch_server(
                    DEEPSEEK_V4_FLASH_0731_W8A8_MODEL_PATH,
                    DEFAULT_URL_FOR_TEST,
                    timeout=3600,
                    other_args=_build_other_args(sps_path, sts_path),
                    env=DEEPSEEK_V4_FLASH_W8A8_DSPARK_16P_ENVS,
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
                    f"DSpark STS calibration loaded from {sts_path} (gamma=6)",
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
