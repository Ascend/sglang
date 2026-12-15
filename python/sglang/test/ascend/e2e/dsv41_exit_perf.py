"""DSV4.1-Flash (w4a8) A3 pure-decode exit scenario.

TEMPORARY: only used to trigger the CI run for the A3 128k/1k pure decode
scenario. Do not merge.

Server side follows AkiYangDev/sglang issue #15 (TP16 / attn-DP16 / EP16, DSPARK
15/16, port is provided by the CI framework). Client side is the native AISBench
flow from the re-test package: prepare.py (fixed 131072 prompt IDs, sha256
pinned) -> warm.py (DP16 prefix priming, cached_tokens == 130944) ->
check_output.py -> ``ais_bench z1024.py --mode perf --num-warmups 0``
(1024 requests x 131072 in / 1024 out).
"""

import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

from sglang.test.ascend.e2e.test_npu_multi_node_utils import check_role
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH,
    GSM8K_DATASET_TEST_FILE,
    GSM8K_DATASET_TRAIN_FILE,
    TestNpuPerfMultiNodePdMixTestCaseBase,
)

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
CLIENT_DIR = HERE / "dsv41_aisbench"
AISBENCH_WRAPPER = HERE / "run_aisbench.sh"

DSV41_MODEL_PATH = os.environ.get(
    "DSV41_MODEL_PATH", DEEPSEEK_V4_1_FLASH_1017_W4A8_MODEL_PATH
)
SERVED_MODEL_NAME = "dsv4"
WORK_DIR = Path(os.environ.get("DSV41_WORK_DIR", "/tmp/dsv41_ais"))
AISBENCH_VENV = WORK_DIR / "test_env_aisbench"

# A3: 8 physical cards / 16 dies
NUM_CARDS = 8
NUM_REQUESTS = 1024
MIN_OUTPUT_TOKEN_THROUGHPUT_PER_CARD = 1900.0
MAX_MEAN_TPOT_MS = 20.0

# --model-path / --host / --port are provided by the CI framework
# (popen_launch_server + launch_pd_mix_node), --cuda-graph-bs-decode is passed
# as separate argv entries exactly like the unquoted shell variable in #15.
SERVER_ARGS = [
    "--served-model-name",
    SERVED_MODEL_NAME,
    "--tp-size",
    "16",
    "--page-size",
    "128",
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "dsv4",
    "--attn-dp-size",
    "16",
    "--enable-dp-lm-head",
    "--watchdog-timeout",
    "9000",
    "--max-running-requests",
    "256",
    "--mem-fraction-static",
    "0.955",
    "--max-prefill-tokens",
    "131072",
    "--max-total-tokens",
    "172032",
    "--context-length",
    "139264",
    "--swa-prefix-tails",
    "4",
    "--chunked-prefill-size",
    "4096",
    "--kv-cache-dtype",
    "auto",
    "--json-model-override-args",
    '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}',
    "--reasoning-parser",
    "deepseek-v4",
    "--language-model-only",
    "--moe-a2a-backend",
    "ascend_ops",
    "--moe-ascend-ops-config",
    '{"prefill":"fused_op","decode":"fused_op","fused_op_max_tokens_per_rank":256}',
    "--speculative-moe-a2a-backend",
    "ascend_ops",
    "--disable-shared-experts-fusion",
    "--enable-metrics",
    "--enable-cache-report",
    "--speculative-algorithm",
    "DSPARK",
    "--speculative-draft-model-path",
    DSV41_MODEL_PATH,
    "--speculative-draft-model-quantization",
    "modelslim",
    "--speculative-draft-attention-backend",
    "ascend",
    "--speculative-num-draft-tokens",
    "16",
    "--speculative-dspark-block-size",
    "15",
    "--prefill-decode-interval",
    "2",
    "--min-free-slots-delay",
    "1",
    "--cuda-graph-bs-decode",
    "1",
    "4",
    "8",
    "10",
    "12",
    "14",
    "16",
    "--tokenizer-worker-num",
    "16",
    "--ep-size",
    "16",
    "--load-balance-method",
    "round_robin",
    "--speculative-moe-ascend-ops-config",
    '{"prefill":"alltoallv","decode":"low_latency"}',
    "--skip-server-warmup",
    "--disable-prefill-cuda-graph",
]

# env.sh + start.sh of the #15 re-test package. LD_LIBRARY_PATH and
# SGLANG_ADMIN_API_KEY are completed in setUpClass.
SERVER_ENVS = {
    "SGLANG_NPU_MEGA_MOE_FAST_PREP": "1",
    "SGLANG_NPU_DSV41_PAGED_INDEXER": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "256",
    "HCCL_CONNECT_TIMEOUT": "300",
    "HCCL_EXEC_TIMEOUT": "1800",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "ACL_DEVICE_SYNC_TIMEOUT": "60",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "TRANSFORMERS_VERBOSITY": "error",
    "HCCL_SOCKET_IFNAME": "lo",
    "HCCL_IF_BASE_PORT": "61000",
    "GLOO_SOCKET_IFNAME": "lo",
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TASK_QUEUE_ENABLE": "1",
    "SGLANG_SWA_EVICTION_INTERVAL": "48",
    "INF_NAN_MODE_FORCE_DISABLE": "1",
    "SGLANG_DEFAULT_THINKING": "1",
    "SGLANG_DSV4_REASONING_EFFORT": "max",
    "HCCL_BUFFSIZE": "128",
    "DEEPEP_HCCL_BUFFSIZE": "896",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_FAST_KERNEL": "0",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_OPT_USE_OVERLAP_STORE_CACHE": "False",
    "FORCE_DRAFT_MODEL_NON_QUANT": "0",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    "SGLANG_DSV4_NATIVE_ATTN": "0",
    "SGLANG_SHALLOW_FUSED_ROPE_FQ4": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1",
    "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
    "SGLANG_OPT_USE_HC_TRITON": "0",
    "SGLANG_OPT_USE_HC_TILELANG": "0",
    "SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS": "0",
    "SGLANG_DSV4_GRAPH_MAX_SEQ": "131072",
    "SGLANG_DSPARK_NVLINK_VOCAB_GATHER": "0",
    "SGLANG_DSPARK_USE_GREEDY_DRAFT": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "HF_HUB_OFFLINE": "1",
    "MODEL_PATH": DSV41_MODEL_PATH,
}

DRIVER_LD_LIBRARY_PATHS = [
    "/usr/local/Ascend/driver/lib64/common",
    "/usr/local/Ascend/driver/lib64/driver",
]

# exported by run_npu_testcase.sh, unset by the #15 env.sh
UNSET_ENVS = ["HCCL_HOST_SOCKET_PORT_RANGE"]

METRIC_KEYS = {
    "success_requests": "Success Requests",
    "failed_requests": "Failed Requests",
    "output_token_throughput": "Output Token Throughput",
    "mean_tpot_ms": "Average TPOT",
}


def _run_logged(cmd, log_path, cwd=None, env=None):
    """Run a client command, stream it into the job log and keep a copy."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Running: %s (cwd=%s)", " ".join(str(c) for c in cmd), cwd)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        proc.wait()
    logger.info("exit=%s log=%s", proc.returncode, log_path)
    return proc.returncode


def _summarize(log_path):
    """Read the last AISBench performance summary, one metric per table row."""
    metrics = {}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        for name, key in METRIC_KEYS.items():
            if name in metrics or key not in line:
                continue
            numbers = re.findall(r"[0-9]+\.?[0-9]*", line)
            if numbers:
                metrics[name] = float(numbers[-1])
    missing = [name for name in METRIC_KEYS if name not in metrics]
    if missing:
        raise RuntimeError(f"{missing} not found in {log_path}")
    metrics["output_token_throughput_per_card"] = (
        metrics["output_token_throughput"] / NUM_CARDS
    )
    return metrics


class Dsv41FlashA3PureDecodeTestCase(TestNpuPerfMultiNodePdMixTestCaseBase):
    """Single node (node_size=1) A3 pure decode, 1024 x (131072 in / 1024 out)."""

    benchmark_tool = "aisbench"
    # check_output.py only validates the fixed greedy reference digest, it is
    # not part of the acceptance gate
    strict_check_output = os.environ.get("DSV41_STRICT_CHECK_OUTPUT", "0") == "1"

    @classmethod
    def setUpClass(cls):
        envs = dict(SERVER_ENVS)
        envs["SGLANG_ADMIN_API_KEY"] = secrets.token_hex(32)
        ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
        driver_paths = [p for p in DRIVER_LD_LIBRARY_PATHS if os.path.isdir(p)]
        if driver_paths:
            ld_library_path = ":".join(driver_paths + [ld_library_path])
        envs["LD_LIBRARY_PATH"] = ld_library_path

        cls.model_config = {
            "model_path": DSV41_MODEL_PATH,
            "other_args": list(SERVER_ARGS),
            "node_envs": envs,
        }
        for key in UNSET_ENVS:
            os.environ.pop(key, None)

        logger.info(
            "DSV4.1 A3 pure decode: model=%s work_dir=%s", DSV41_MODEL_PATH, WORK_DIR
        )
        super().setUpClass()

    def _client_env(self):
        env = os.environ.copy()
        env.update(
            {
                "MODEL_PATH": DSV41_MODEL_PATH,
                "DSV41_WORK_DIR": str(WORK_DIR),
                "DSV41_HOST": str(self.host),
                "DSV41_PORT": str(self.port),
            }
        )
        return env

    def _probe_dataset(self):
        for path in (GSM8K_DATASET_TRAIN_FILE, GSM8K_DATASET_TEST_FILE):
            if os.path.exists(path):
                return path
        fallback = WORK_DIR / "gsm8k_placeholder.jsonl"
        fallback.write_text(
            '{"question": "1+1=?", "answer": "2"}\n'
            '{"question": "2+2=?", "answer": "4"}\n'
        )
        return str(fallback)

    def _ensure_aisbench_venv(self):
        """Reuse the image aisbench wrapper to install the pinned venv."""
        if (AISBENCH_VENV / "bin" / "ais_bench").exists():
            logger.info("aisbench venv already present: %s", AISBENCH_VENV)
            return
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        _run_logged(
            [
                "/bin/bash",
                AISBENCH_WRAPPER,
                "--mode",
                "perf",
                "--ip",
                self.host,
                "--port",
                self.port,
                "--model",
                SERVED_MODEL_NAME,
                "--model-path",
                DSV41_MODEL_PATH,
                "--dataset-type",
                "gsm8k",
                "--dataset-path",
                self._probe_dataset(),
                "--input-len",
                "1024",
                "--output-len",
                "1",
                "--batch-size",
                "1",
                "--num-prompts",
                "1",
                "--output-path",
                "./install_probe",
            ],
            WORK_DIR / "aisbench_install.log",
            cwd=WORK_DIR,
            env=self._client_env(),
        )
        if not (AISBENCH_VENV / "bin" / "ais_bench").exists():
            raise RuntimeError(f"aisbench venv was not created in {AISBENCH_VENV}")

    def _run_client_step(self, script, log_name, fatal=True):
        return_code = _run_logged(
            [sys.executable, CLIENT_DIR / script],
            WORK_DIR / log_name,
            cwd=WORK_DIR,
            env=self._client_env(),
        )
        if return_code != 0:
            message = f"{script} failed with exit code {return_code}"
            if fatal:
                raise RuntimeError(message)
            logger.warning(message)

    @check_role(allowed_roles=["master"])
    def test_dsv41_flash_w4a8_16p_in128k_out1k_pure_d(self):
        self._ensure_aisbench_venv()
        self._run_client_step("prepare.py", "prepare.log")
        self._run_client_step("warm.py", "warm.log")
        self._run_client_step(
            "check_output.py",
            "check_output.log",
            fatal=self.strict_check_output,
        )

        # ais_bench reads z1024.py from the work dir, like the dev flow in /a3
        shutil.copy(CLIENT_DIR / "z1024.py", WORK_DIR / "z1024.py")
        out_dir = WORK_DIR / "aisbench_out"
        log_path = out_dir / "z1024.log"
        return_code = _run_logged(
            [
                AISBENCH_VENV / "bin" / "ais_bench",
                "z1024.py",
                "--mode",
                "perf",
                "--num-warmups",
                "0",
                "--work-dir",
                out_dir / "work",
            ],
            log_path,
            cwd=WORK_DIR,
            env=self._client_env(),
        )
        if return_code != 0:
            raise RuntimeError(f"ais_bench failed with exit code {return_code}")

        metrics = _summarize(log_path)
        logger.info("DSV4.1 A3 128k/1k pure decode metrics: %s", metrics)
        summary = {
            "scenario": "dsv41-flash-w4a8-a3-16p-in128k-out1k-pure-d",
            "image": os.environ.get("DSV41_IMAGE", "cann9.2.0-a3-B069"),
            "metrics": metrics,
        }
        results_dir = os.environ.get("METRICS_DATA_FILE")
        summary_path = Path(results_dir or WORK_DIR) / "dsv41_a3_128k_1k_pure_d.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        assert metrics["success_requests"] == NUM_REQUESTS, metrics
        assert metrics["failed_requests"] == 0, metrics
        assert (
            metrics["output_token_throughput_per_card"]
            >= MIN_OUTPUT_TOKEN_THROUGHPUT_PER_CARD
        ), metrics
        assert metrics["mean_tpot_ms"] < MAX_MEAN_TPOT_MS, metrics
