"""End-to-end NPU test for Qwen3.8-Flash-Next PLE offload parameters (A5, TP8).

Covers:
- --ple-offload-embedding
- --ple-offload-backend file
- --ple-offload-dir

The launch recipe follows the developer-validated A5 configuration
(Qwen3.8-Flash-Next BF16, TP=8, file-backed PLE table).
"""

import glob
import json
import os
import resource
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=7200, suite="nightly-acc-test-4-npu-a5", nightly=True)

MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
MODEL_CACHE_PATH = "/root/.cache/modelscope/hub/models/Qwen/Qwen3.8-Flash-Next"
MODEL_CACHE_ESCAPED_PATH = (
    "/root/.cache/modelscope/hub/models/Qwen/Qwen3___8-Flash-Next"
)
MODEL_CANDIDATES = [
    os.environ.get("QWEN3_8_FLASH_NEXT_MODEL_PATH"),
    MODEL_CACHE_PATH,
    MODEL_CACHE_ESCAPED_PATH,
    "/mnt/paas/weights/Qwen3.8-Flash-Next",
    "/home/weights/Qwen3.8-Flash-Next",
    "/root/.cache/.cache/models/Qwen3.8-Flash-Next",
]
MODEL_DOWNLOAD_CANDIDATES = [
    os.environ.get("QWEN3_8_FLASH_NEXT_DOWNLOAD_DIR"),
    "/root/.cache/.cache/models/Qwen3.8-Flash-Next",
    MODEL_CACHE_PATH,
    "/tmp/models/Qwen3.8-Flash-Next",
    "/dev/shm/models/Qwen3.8-Flash-Next",
]
MODEL_MIN_FREE_BYTES = 360 * 1024**3
PLE_MIN_FREE_BYTES = 120 * 1024**3
PLE_ROUTE_LOG = "NPU PLE lookup route: uva (backend=file)"
TP_SIZE = int(os.environ.get("PLE_E2E_TP_SIZE", "8"))


def _has_config(path):
    return bool(path) and os.path.isfile(os.path.join(path, "config.json"))


def _has_model_weights(path):
    if not _has_config(path):
        return False
    index_file = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_file):
        try:
            with open(index_file, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map") or {}
        except (OSError, ValueError):
            return False
        shards = sorted(set(weight_map.values()))
        return bool(shards) and all(
            os.path.isfile(os.path.join(path, shard)) for shard in shards
        )
    if glob.glob(os.path.join(path, "*.safetensors")):
        return True
    return bool(glob.glob(os.path.join(path, "*.bin")))


def _find_local_model():
    for path in MODEL_CANDIDATES:
        if _has_model_weights(path):
            print(f"Using local model path: {path}")
            return path
        if _has_config(path):
            print(f"Ignoring incomplete model path (missing weights): {path}")

    # ModelScope escapes dots as '___' in cache directory names, and newer SDK
    # versions use a models/<org>--<name>/snapshots/<rev> layout.
    for root in ("/root/.cache/modelscope/hub", "/root/.cache/modelscope"):
        for pattern in (
            "models/Qwen/Qwen3.8-Flash-Next",
            "models/Qwen/Qwen3___8-Flash-Next",
            "models/Qwen--Qwen3.8-Flash-Next/snapshots/*",
            "hub/models/Qwen/Qwen3.8-Flash-Next",
            "hub/models/Qwen/Qwen3___8-Flash-Next",
            "hub/models/Qwen--Qwen3.8-Flash-Next/snapshots/*",
        ):
            for path in sorted(glob.glob(os.path.join(root, pattern))):
                if _has_model_weights(path):
                    print(f"Using local model path: {path}")
                    return path
    return None


def _ensure_model_path():
    local = _find_local_model()
    if local:
        return local

    errors = []
    for target in MODEL_DOWNLOAD_CANDIDATES:
        if not target:
            continue
        try:
            os.makedirs(target, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                dir=target, prefix=".write-probe-", delete=True
            ):
                pass
            free = shutil.disk_usage(target).free
        except OSError as exc:
            errors.append(f"{target}: {exc}")
            continue
        if free < MODEL_MIN_FREE_BYTES:
            errors.append(
                f"{target}: only {free / 1024**3:.1f} GiB free "
                f"(need {MODEL_MIN_FREE_BYTES / 1024**3:.0f} GiB)"
            )
            continue
        print(f"Downloading {MODEL_ID} to {target} (free={free / 1024**3:.1f} GiB)")
        cache_dir = os.environ.get(
            "QWEN3_8_FLASH_NEXT_MODELSCOPE_CACHE", "/tmp/modelscope-cache"
        )
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError as exc:
            errors.append(f"{cache_dir}: {exc}")
            continue
        env = {**os.environ, "MODELSCOPE_CACHE": cache_dir}
        cli = shutil.which("modelscope")
        if cli:
            subprocess.run(
                [cli, "download", "--model", MODEL_ID, "--local_dir", target],
                check=True,
                env=env,
            )
        else:
            os.environ["MODELSCOPE_CACHE"] = cache_dir
            from modelscope import snapshot_download

            snapshot_download(MODEL_ID, local_dir=target)
        if not _has_model_weights(target):
            raise RuntimeError(
                f"Model download did not produce a complete checkpoint under {target}"
            )
        return target

    raise RuntimeError(
        f"{MODEL_ID} is not in the model cache and no writable directory with "
        f"enough free space was found: {'; '.join(errors)}"
    )


def _pick_ple_dir():
    for base in ("/dev/shm", "/tmp", "/root/.cache"):
        if not os.path.isdir(base):
            continue
        try:
            free = shutil.disk_usage(base).free
        except OSError:
            continue
        if free >= PLE_MIN_FREE_BYTES:
            path = tempfile.mkdtemp(prefix="ple-offload-e2e-", dir=base)
            print(f"Using PLE table dir {path} (free={free / 1024**3:.1f} GiB)")
            return path
    path = tempfile.mkdtemp(prefix="ple-offload-e2e-")
    print(f"Fallback PLE table dir {path}")
    return path


def _raise_memlock_limit():
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
        print(f"RLIMIT_MEMLOCK raised from {soft} to {hard}")
    except (OSError, ValueError) as exc:
        print(f"Unable to raise RLIMIT_MEMLOCK: {exc}")


class TestNpuPleOffloadE2EA5(CustomTestCase):
    """Verify PLE offload CLI args through a real Qwen3.8-Flash-Next server."""

    model_path = ""
    ple_dir = ""
    log_dir = ""
    out_log = None
    err_log = None
    process = None
    disable_ple = False

    @classmethod
    def setUpClass(cls):
        cls.disable_ple = os.environ.get("PLE_E2E_DISABLE_PLE") == "1"
        cls.model_path = _ensure_model_path()
        _raise_memlock_limit()
        cls.ple_dir = _pick_ple_dir()
        cls.log_dir = tempfile.mkdtemp(prefix="ple-offload-e2e-logs-")
        cls.out_log = open(
            os.path.join(cls.log_dir, "stdout.log"), "w+", encoding="utf-8"
        )
        cls.err_log = open(
            os.path.join(cls.log_dir, "stderr.log"), "w+", encoding="utf-8"
        )
        if os.environ.get("PLE_E2E_DISABLE_DECODE_GRAPH") == "1":
            graph_args = ["--cuda-graph-backend-decode", "disabled"]
        else:
            graph_args = [
                "--cuda-graph-max-bs-decode",
                "4",
                "--cuda-graph-bs-decode",
                "2",
                "4",
            ]
        other_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--tp-size",
            str(TP_SIZE),
            "--mamba-ssm-dtype",
            "bfloat16",
            "--mem-fraction-static",
            "0.85",
            *graph_args,
            "--decode-log-interval",
            "1",
            "--disable-radix-cache",
            "--random-seed",
            "42",
            "--max-running-requests",
            "4",
            "--max-total-tokens",
            "8192",
            "--max-mamba-cache-size",
            "128",
            "--chunked-prefill-size",
            "8192",
            "--max-prefill-tokens",
            "8192",
        ]
        if not cls.disable_ple:
            other_args += [
                "--ple-offload-embedding",
                "--ple-offload-backend",
                "file",
                "--ple-offload-dir",
                cls.ple_dir,
            ]
        env = {
            **os.environ,
            "HCCL_BUFFSIZE": "200",
            "OMP_NUM_THREADS": "2",
            "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "false",
            "SGLANG_LOG_DECODE_GRAPH_KEY": "1",
        }
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model_path,
            cls.base_url,
            timeout=14400,
            other_args=other_args,
            env=env,
            return_stdout_stderr=(cls.out_log, cls.err_log),
        )

    @classmethod
    def tearDownClass(cls):
        if cls.process is not None:
            kill_process_tree(cls.process.pid)
        for log_file in (cls.out_log, cls.err_log):
            if log_file is not None:
                log_file.close()
        for path in (cls.log_dir, cls.ple_dir):
            if path:
                shutil.rmtree(path, ignore_errors=True)

    @classmethod
    def _read_logs(cls):
        cls.out_log.flush()
        cls.err_log.flush()
        cls.out_log.seek(0)
        cls.err_log.seek(0)
        return cls.out_log.read() + "\n" + cls.err_log.read()

    def test_ple_offload_file_e2e(self):
        if not self.disable_ple:
            info = requests.get(f"{self.base_url}/server_info", timeout=60).json()

            def _get_arg(name):
                if name in info:
                    return info[name]
                for nest_key in ("server_args", "args", "launch_args"):
                    nested = info.get(nest_key)
                    if isinstance(nested, dict) and name in nested:
                        return nested[name]
                return None

            self.assertIs(_get_arg("ple_offload_embedding"), True)
            self.assertEqual(_get_arg("ple_offload_backend"), "file")
            actual_ple_dir = _get_arg("ple_offload_dir")
            self.assertIsNotNone(actual_ple_dir)
            self.assertEqual(
                os.path.realpath(str(actual_ple_dir)), os.path.realpath(self.ple_dir)
            )

            deadline = time.time() + 120
            log_content = self._read_logs()
            while log_content.count(PLE_ROUTE_LOG) < TP_SIZE and time.time() < deadline:
                time.sleep(5)
                log_content = self._read_logs()
            self.assertGreaterEqual(
                log_content.count(PLE_ROUTE_LOG),
                TP_SIZE,
                f"Expected UVA route logs on all {TP_SIZE} TP ranks, got "
                f"{log_content.count(PLE_ROUTE_LOG)}. Log tail:\n{log_content[-2000:]}",
            )

            table_files = sorted(Path(self.ple_dir).glob("ple_table_*.bin"))
            self.assertTrue(
                table_files,
                f"No ple_table_*.bin files generated under {self.ple_dir}",
            )
            self.assertTrue(
                all(p.stat().st_size > 0 for p in table_files),
                f"Empty ple_table_*.bin file found: {table_files}",
            )
            total_bytes = sum(p.stat().st_size for p in table_files)
            print(f"PLE table files: {len(table_files)}, total bytes: {total_bytes}")

        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 32,
                    "ignore_eos": True,
                },
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        text = (result.get("text") or "").strip()
        self.assertTrue(text, f"Empty generation output: {result}")
        completion_tokens = int(result.get("meta_info", {}).get("completion_tokens", 0))
        self.assertGreater(completion_tokens, 0, f"No completion tokens: {result}")
        print(f"Generated text: {text[:200]}")

    def test_gsm8k_accuracy(self):
        if self.disable_ple:
            self.skipTest("PLE disabled diagnostic run")
        from sglang.test.run_eval import run_eval

        args = SimpleNamespace(
            max_tokens=1024,
            base_url=self.base_url,
            model=self.model_path,
            eval_name="gsm8k",
            api="chat",
            num_examples=200,
            num_threads=8,
            num_shots=5,
            temperature=0.0,
            chat_template_kwargs={"enable_thinking": False},
        )
        metrics = run_eval(args)
        print(f"GSM8K metrics: {metrics}")
        self.assertGreaterEqual(
            metrics["score"],
            0.94,
            f"GSM8K score {metrics['score']} is below threshold 0.94",
        )


if __name__ == "__main__":
    unittest.main()
