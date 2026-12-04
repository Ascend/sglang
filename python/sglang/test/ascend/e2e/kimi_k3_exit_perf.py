"""Kimi-K3 exit-scenario performance helpers (A3, 4-node PD-mix, TP64 / TP16+PP4).

Server profiles are the dev team's measured-best launch configurations
(k3-best-cases-20261201), with this round's new requirements layered on top:

* L3 HiCache backed by the Mooncake store for the 90%-prefix cases (the L3 tier is
  enabled but not asserted; host/storage hit rates are only reported);
* MoE all-to-all backend switchable to ``ascend_ops`` via ``KIMI_K3_MOE_BACKEND``
  (default ``deepep``, which is what the dev tuned with);
* ``--context-length`` per the exit-scenario sheet (16k cases -> 200K, 64k/128k -> 1M)
  unless ``KIMI_K3_CONTEXT_MODE=dev`` keeps the dev's measured values.

The benchmark is the dev-style protocol over the official sglang datasets: every
request is pinned to one attention-DP rank (``routed_dp_rank``), prefixes are primed
per DP with one-token requests, rounds repeat until two consecutive rounds are within
10 %, then N formal rounds are measured and the latency SLO has to hold on the median
formal round (2 of 3; one noisy round does not fail the case).
"""

import asyncio
import copy
import json
import logging
import os
import random
import statistics
import sys
import time
import urllib.request

import sglang.benchmark.serving as serving
from sglang.test.ascend.e2e.test_npu_multi_node_utils import (
    CONFIGMAP_NAME,
    NAMESPACE,
    NIC_NAME,
    get_k8s_api,
    get_mooncake_master_server_address,
)
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    KIMI_K3_DSPARK_MODEL_PATH,
    KIMI_K3_W4A8_MODEL_PATH,
    TestNpuPerfMultiNodePdMixTestCaseBase,
    retry,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)

logger = logging.getLogger(__name__)

MOE_BACKEND = os.environ.get("KIMI_K3_MOE_BACKEND", "deepep")
CONTEXT_MODE = os.environ.get("KIMI_K3_CONTEXT_MODE", "excel")
SHAREGPT_TEST_FILE = "/tmp/ShareGPT_V3_unfiltered_cleaned_split.json"
STABLE_REL_CHANGE = 0.10

# Mooncake + TENT + MemFabric client environment (same as the upstream K3 GPQA L3 case).
L3_ENVS = {
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_STORE_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "SGLANG_HICACHE_MOONCAKE_REUSE_TE": "0",
    # All 64 ranks register a store segment before the HiCache sync groups are
    # built over the world HCCL domain; do not race the default connect timeout.
    "HCCL_CONNECT_TIMEOUT": "1800",
    "HCCL_EXEC_TIMEOUT": "1800",
    # K3 is a hybrid (KDA + full attention) model: host-side mamba state pool.
    "SGLANG_HICACHE_HOST_MEM_BACKEND": "acl",
    "SGLANG_NPU_HICACHE_MAMBA_IO": "sync",
}


def context_length(dev_value: int, short: bool) -> int:
    """Exit-scenario max-model-len (16k -> 200K, 64k/128k -> 1M) or the dev value."""
    if CONTEXT_MODE == "dev":
        return dev_value
    return 204800 if short else 1048576


def moe_args():
    if MOE_BACKEND == "ascend_ops":
        return [
            "--moe-a2a-backend",
            "ascend_ops",
            "--moe-ascend-ops-config",
            '{"prefill": "alltoallv", "decode": "low_latency"}',
        ]
    return ["--moe-a2a-backend", "deepep", "--deepep-mode", "auto"]


def strip_deepep_envs(envs):
    if MOE_BACKEND != "ascend_ops":
        return dict(envs)
    return {k: v for k, v in envs.items() if not (k.startswith("DEEPEP_") or k.startswith("SGLANG_DEEPEP_"))}


def l3_args(extra_config_json: str):
    """L2 host pool + L3 Mooncake store (prefetch waits for the full prefix)."""
    return [
        "--enable-hierarchical-cache",
        "--hicache-io-backend",
        "kernel_ascend",
        # The L3 store is the deep tier, so the host pool only covers recent evictions.
        "--hicache-ratio",
        "1.2",
        "--hicache-write-policy",
        "write_through",
        "--hicache-mem-layout",
        "page_first",
        "--hicache-storage-prefetch-policy",
        "wait_complete",
        "--hicache-storage-backend",
        "mooncake",
        "--hicache-storage-backend-extra-config",
        extra_config_json,
    ]


# --------------------------------------------------------------------------- envs
_COMMON = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "1",
    "SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "STREAMS_PER_DEVICE": "32",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "2",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "512",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_BUFFSIZE": "200",
    "DEEPEP_HCCL_BUFFSIZE": "1800",
    "TRITON_CACHE_DIR": "/root/.cache/sglang/triton",
    "TASK_QUEUE_ENABLE": "1",
    "OMP_NUM_THREADS": "1",
    "PYTHONUNBUFFERED": "1",
}

# Cold prefill (p16 / p64 / p128): TP16 PP4, graphs off, FIA off.
COLD_PREFILL_ENVS = {
    **_COMMON,
    "ASCEND_USE_FIA": "0",
    "SGLANG_NPU_USE_FIAS_V2_BSND": "0",
    "PREFILL_LAYOUT": "cpp",
}

# DSPARK decode profiles: FIA v2, ragged static verify.
_DECODE = {
    **_COMMON,
    "ASCEND_USE_FIA": "1",
    "SGLANG_NPU_USE_FIAS_V2_BSND": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_DSPARK_FOLDED_PROPOSAL": "0",
    "SGLANG_DSPARK_STACKED_CTX_KV": "0",
    "SGLANG_DSPARK_EMBED_IN_GRAPH": "0",
}
D16_ENVS = dict(_DECODE)
D128_ENVS = dict(_DECODE)
D64_ENVS = {
    **_DECODE,
    "HCCL_IF_BASE_PORT": "20000",
    "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT": "0",
    "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "0",
}
# p128-cache (TP64 DP4, graphs off, FIA off) and p64-cache90 (TP16 PP4, graphs disabled).
P128_CACHE_ENVS = {**_COMMON, "ASCEND_USE_FIA": "0", "SGLANG_NPU_USE_FIAS_V2_BSND": "0"}
P64_CACHE90_ENVS = {
    **_COMMON,
    "ASCEND_USE_FIA": "1",
    "SGLANG_NPU_USE_FIAS_V2_BSND": "0",
    "HCCL_IF_BASE_PORT": "24700",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_DSPARK_FOLDED_PROPOSAL": "0",
    "SGLANG_DSPARK_STACKED_CTX_KV": "0",
    "SGLANG_DSPARK_EMBED_IN_GRAPH": "0",
    "SGLANG_RAGGED_VERIFY_MODE": "static",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT": "0",
    "SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK": "0",
}

# --------------------------------------------------------------------------- args
_COMMON_ARGS = [
    "--model-loader-extra-config",
    '{"enable_multithread_load": true}',
    "--nnodes",
    4,
    "--tokenizer-path",
    KIMI_K3_W4A8_MODEL_PATH,
    "--trust-remote-code",
    "--device",
    "npu",
    "--attention-backend",
    "ascend",
    "--quantization",
    "modelslim",
    "--dtype",
    "bfloat16",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--reasoning-parser",
    "kimi_k3",
    "--enable-cache-report",
]


def cold_prefill_pp4_args(context_len: int):
    """Cold prefill TP16/PP4 (p16 / p64 / p128): no radix cache, graphs off, chunk 4096."""
    return [
        *_COMMON_ARGS,
        *moe_args(),
        "--tp-size", 16, "--pp-size", 4, "--ep-size", 16,
        "--enable-shared-experts-attn-tp", "--enable-dense-mlp-attn-tp",
        "--context-length", context_len,
        "--chunked-prefill-size", 4096, "--max-prefill-tokens", 4096,
        "--mem-fraction-static", 0.85, "--max-total-tokens", 270336, "--max-mamba-cache-size", 8,
        "--max-running-requests", 8, "--prefill-max-requests", 8,
        "--disable-radix-cache", "--disable-overlap-schedule",
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "disabled",
        "--pp-async-batch-depth", 0,
        "--log-schedule-decisions", "--decode-log-interval", 1,
        "--watchdog-timeout", 9000,
    ]


def p64_cache90_pp4_args(context_len: int):
    """90 % prefix prefill TP16/PP4 (p64-cache90): chunk 13312, radix + extra_buffer mamba."""
    return [
        *_COMMON_ARGS,
        *moe_args(),
        "--tp-size", 16, "--pp-size", 4, "--ep-size", 16,
        "--enable-dense-mlp-attn-tp", "--enable-shared-experts-attn-tp",
        "--context-length", context_len,
        "--chunked-prefill-size", 13312, "--max-prefill-tokens", 13312,
        "--mem-fraction-static", 0.9, "--max-total-tokens", 589824,
        "--max-running-requests", 64, "--max-mamba-cache-size", 512,
        "--mamba-radix-cache-strategy", "extra_buffer",
        "--hybrid-cache-checkpoints-level", 2, "--mamba-max-states-per-path", 8,
        "--pp-max-micro-batch-size", 1,
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "disabled",
        "--decode-log-interval", 1, "--disable-overlap-schedule", "--pp-async-batch-depth", 0,
        "--weight-loader-disable-mmap",
        "--watchdog-timeout", 9000,
    ]


def p128_cache_tp64_dp4_args(context_len: int):
    """90 % multi-prefix prefill TP64/attn-DP4 (p128-cache): chunk 65536, graphs off."""
    return [
        *_COMMON_ARGS,
        *moe_args(),
        "--tp-size", 64, "--pp-size", 1, "--ep-size", 64,
        "--enable-shared-experts-attn-tp", "--enable-dense-mlp-attn-tp",
        "--context-length", context_len,
        "--chunked-prefill-size", 65536, "--max-prefill-tokens", 16384,
        "--mem-fraction-static", 0.85, "--max-total-tokens", 196608,
        "--max-running-requests", 16, "--max-mamba-cache-size", 96, "--prefill-max-requests", 4,
        "--attn-dp-size", 4, "--enable-dp-lm-head",
        "--hybrid-cache-checkpoints-level", 2, "--mamba-max-states-per-path", 4,
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "disabled",
        "--log-schedule-decisions", "--decode-log-interval", 1,
        "--watchdog-timeout", 9000,
    ]


def _dspark_args():
    return [
        "--speculative-algorithm", "DSPARK",
        "--speculative-draft-model-path", KIMI_K3_DSPARK_MODEL_PATH,
        "--speculative-dspark-block-size", 7,
        "--speculative-draft-attention-backend", "ascend",
        "--speculative-eagle-topk", 1,
        "--speculative-draft-model-quantization", "unquant",
    ]


def _graph_bs_args(graph_bs):
    out = []
    for b in graph_bs:
        out += ["--cuda-graph-bs-decode", b]
    return out


def d16_args(context_len: int):
    """Decode 16k TP64/attn-DP4 (d16): chunk 16384, graphs 2..32, mamba 576."""
    return [
        *_COMMON_ARGS, *moe_args(),
        "--tp-size", 64, "--pp-size", 1, "--ep-size", 64,
        "--enable-shared-experts-attn-tp", "--enable-dense-mlp-attn-tp",
        "--context-length", context_len,
        "--chunked-prefill-size", 16384, "--max-prefill-tokens", 4096,
        "--mem-fraction-static", 0.85, "--max-total-tokens", 188416,
        "--max-running-requests", 96, "--max-mamba-cache-size", 576, "--prefill-max-requests", 2,
        "--attn-dp-size", 4, "--enable-dp-lm-head",
        "--hybrid-cache-checkpoints-level", 2, "--mamba-max-states-per-path", 16,
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "full",
        *_graph_bs_args([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32]),
        *_dspark_args(),
        "--log-schedule-decisions", "--decode-log-interval", 1,
        "--watchdog-timeout", 9000,
    ]


def d64_args(context_len: int):
    """Decode 64k TP64/attn-DP4 (d64): chunk 20480, graphs 2..32, mamba 704, extra_buffer."""
    return [
        *_COMMON_ARGS, *moe_args(),
        "--tp-size", 64, "--pp-size", 1, "--ep-size", 64,
        "--enable-dense-mlp-attn-tp", "--context-length", context_len,
        "--chunked-prefill-size", 20480, "--max-prefill-tokens", 5120,
        "--mem-fraction-static", 0.86, "--max-total-tokens", 131072,
        "--max-running-requests", 128, "--max-mamba-cache-size", 704, "--pp-max-micro-batch-size", 32,
        "--cuda-graph-backend-prefill", "disabled",
        "--decode-log-interval", 1, "--attn-dp-size", 4, "--enable-dp-lm-head",
        "--enable-shared-experts-attn-tp", "--prefill-max-requests", 4,
        "--mamba-radix-cache-strategy", "extra_buffer",
        "--hybrid-cache-checkpoints-level", 2, "--mamba-max-states-per-path", 16,
        "--cuda-graph-backend-decode", "full",
        *_graph_bs_args([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]),
        *_dspark_args(),
        "--watchdog-timeout", 1800,
    ]


def d128_args(context_len: int):
    """Decode 128k TP64/attn-DP4/DCP4 (d128): chunk 16384, graphs 2..32, mamba 576."""
    return [
        *_COMMON_ARGS, *moe_args(),
        "--tp-size", 64, "--pp-size", 1, "--ep-size", 64,
        "--enable-shared-experts-attn-tp", "--enable-dense-mlp-attn-tp",
        "--context-length", context_len,
        "--chunked-prefill-size", 16384, "--max-prefill-tokens", 4096,
        "--mem-fraction-static", 0.85, "--max-total-tokens", 122880,
        "--max-running-requests", 96, "--max-mamba-cache-size", 576, "--prefill-max-requests", 2,
        "--attn-dp-size", 4, "--enable-dp-lm-head", "--dcp-size", 4,
        "--hybrid-cache-checkpoints-level", 2, "--mamba-max-states-per-path", 16,
        "--cuda-graph-backend-prefill", "disabled", "--cuda-graph-backend-decode", "full",
        *_graph_bs_args([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32]),
        *_dspark_args(),
        "--log-schedule-decisions", "--decode-log-interval", 1,
        "--watchdog-timeout", 9000,
    ]


# ------------------------------------------------------------------ test base
class KimiK3ExitPerfBase(TestNpuPerfMultiNodePdMixTestCaseBase):
    """Base for the K3 exit scenarios: assembles model_config (adds L3 when ``l3``).

    Subclasses set ``other_args`` / ``node_envs`` (static) and ``l3 = True`` for the
    90 % prefix cases. ``setUpClass`` runs on every node, so the per-node L3 store
    address (``local_hostname``) and ``MC_TENT_CONF`` are built here.
    """

    l3 = False
    other_args = []
    node_envs = {}
    # L3 store setup can block a scheduler for minutes; workers must outlive it.
    keep_alive_time = 7200
    benchmark_tool = "bench-serving"
    # decode 数据口径："gsp" = GeneratedSharedPrefixDataset 随机 token（CI 原口径）；
    # "nat" = 自然 ShareGPT 文本、每个 DP 同一 prompt（与开发 best-cases 一致）。
    decode_data = "gsp"

    @classmethod
    def setUpClass(cls):
        other_args = [*cls.other_args]
        envs = strip_deepep_envs(dict(cls.node_envs))
        if cls.l3:
            l3_config = json.dumps(
                {
                    "master_server_address": get_mooncake_master_server_address(),
                    "metadata_server": "P2PHANDSHAKE",
                    "protocol": "ascend",
                    "global_segment_size": "32gb",
                    "local_hostname": resolve_local_ip(),
                    "extra_backend_tag": f"k3-exit-{cls.__name__.lower()}",
                }
            )
            other_args += l3_args(l3_config)
            envs.update(L3_ENVS)
            envs["MC_TENT_CONF"] = write_memfabric_tent_conf()
            envs["LD_LIBRARY_PATH"] = append_ld_library_path(("memfabric_hybrid", "lib"))
        cls.model_config = {
            "model_path": KIMI_K3_W4A8_MODEL_PATH,
            "other_args": other_args,
            "node_envs": envs,
        }
        logger.info("K3 exit other_args: %s", " ".join(str(a) for a in other_args))
        try:
            super().setUpClass()
        except Exception:
            # The CI job log only tails node-0; when another rank dies first (p16_cold in run
            # 46848335700: "Connection closed by peer") the cause is only in the peer pods' logs.
            cls.dump_peer_logs()
            raise

    # --------------------------------------------------------------- diagnostics
    _PEER_LOG_KEYS = (
        "Scheduler hit an exception", "Traceback", "Error:", "ERROR", "Exception", "exited with code",
        "Load weight end", "Load weight begin", "watchdog timeout", "Connection closed by peer",
        "out of memory", "Killed", "Segmentation", "fired up", "Uvicorn running",
    )

    @classmethod
    def dump_peer_logs(cls, tail_lines=4000, max_lines=120):
        """Print the error-relevant tail of every non-master pod into the CI log (best effort)."""
        try:
            api = get_k8s_api()
            configmap = api.read_namespaced_config_map(CONFIGMAP_NAME, NAMESPACE)
        except Exception as e:
            logger.warning("cannot read configmap %s/%s for peer logs: %s", NAMESPACE, CONFIGMAP_NAME, e)
            return
        for pod_name in sorted(configmap.data or {}):
            if "sglang-node-" not in pod_name or pod_name.endswith("sglang-node-0"):
                continue  # node-0 is already tailed into the job log by the framework
            try:
                text = api.read_namespaced_pod_log(
                    name=pod_name, namespace=NAMESPACE, tail_lines=tail_lines
                )
            except Exception as e:
                logger.warning("cannot read log of pod %s: %s", pod_name, e)
                continue
            lines = text.splitlines()
            keep, held = [], 0
            for line in lines:
                if any(key in line for key in cls._PEER_LOG_KEYS):
                    keep.append(line)
                    held = 3
                elif held and line.strip():
                    keep.append(line)
                    held -= 1
            logger.info("===== peer pod %s: %d log lines, %d relevant =====", pod_name, len(lines), len(keep))
            for line in keep[-max_lines:]:
                logger.info("[%s] %s", pod_name[-12:], line[:400])

    # ------------------------------------------------------------------ http
    def _url(self, path):
        return f"http://{self.host}:{self.port}{path}"

    def _get(self, path, timeout=90):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self._url(path), headers=serving.get_auth_headers())
        with opener.open(request, timeout=timeout) as response:
            body = response.read().decode()
        return json.loads(body) if path.startswith("/server_info") else body

    def _flush(self):
        response = str(self._get("/flush_cache?timeout=30"))
        if not response.startswith("Cache flushed"):
            raise RuntimeError(f"cache reset failed: {response}")

    # ----------------------------------------------------------------- data
    def _tokenizer(self):
        if not hasattr(self, "_tok"):
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(KIMI_K3_W4A8_MODEL_PATH, trust_remote_code=True)
        return self._tok

    def _gsp_rows(self, num_groups, prompts_per_group, prefix_len, tail_len, output_len, seed):
        from sglang.benchmark.datasets.generated_shared_prefix import GeneratedSharedPrefixDataset

        return GeneratedSharedPrefixDataset(
            num_groups=num_groups, prompts_per_group=prompts_per_group,
            system_prompt_len=prefix_len, question_len=tail_len, output_len=output_len,
            range_ratio=1.0, seed=seed, fast_prepare=False, send_routing_key=False,
            num_turns=1, ordered=True, input_ids=True,
        ).load(self._tokenizer())

    def _random_rows(self, input_len, output_len, count, seed):
        from sglang.benchmark.datasets.random import RandomDataset

        random.seed(seed)
        import numpy as np

        np.random.seed(seed)
        return RandomDataset(
            input_len=input_len, output_len=output_len, num_requests=count, range_ratio=1,
            dataset_path=SHAREGPT_TEST_FILE, return_text=False, random_sample=True,
        ).load(self._tokenizer())

    def _natural_ids(self, input_len):
        """One natural-text prompt of exactly ``input_len`` token ids (ShareGPT, cached)."""
        cache = getattr(self, "_nat_cache", None)
        if cache is None:
            cache = self._nat_cache = {}
        if input_len in cache:
            return cache[input_len]
        tok = self._tokenizer()
        ids = []
        try:
            with open(SHAREGPT_TEST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for convo in data:
                for turn in convo.get("conversations", []):
                    ids.extend(tok.encode(turn.get("value") or "", add_special_tokens=False))
                    if len(ids) >= input_len:
                        break
                if len(ids) >= input_len:
                    break
        except Exception as e:
            logger.warning("ShareGPT unavailable (%s); falling back to gsm8k text", e)
            import json as _json
            with open("/root/.cache/modelscope/hub/datasets/grade_school_math/train.jsonl", encoding="utf-8") as f:
                for line in f:
                    item = _json.loads(line)
                    ids.extend(tok.encode(item.get("question", "") + " " + item.get("answer", ""),
                                          add_special_tokens=False))
                    if len(ids) >= input_len:
                        break
        if not ids:
            raise RuntimeError("cannot build a natural-text prompt (no dataset)")
        base_ids = list(ids)
        while len(ids) < input_len:
            ids.extend(base_ids[: input_len - len(ids)])
        cache[input_len] = ids[:input_len]
        return cache[input_len]

    def _natural_rows(self, input_len, output_len, count):
        from sglang.benchmark.datasets.common import DatasetRow
        ids = self._natural_ids(input_len)
        return [DatasetRow(prompt=list(ids), prompt_len=input_len, output_len=output_len) for _ in range(count)]

    # ---------------------------------------------------------------- rounds
    def _native_args(self, name, concurrency):
        """Parse the official CLI defaults without running its network path."""
        captured = []
        original_run, original_argv = serving.run_benchmark, sys.argv
        try:
            serving.run_benchmark = lambda args: captured.append(args)
            sys.argv = [
                "sglang.benchmark.serving", "--backend", "sglang", "--host", self.host,
                "--port", str(self.port), "--model", KIMI_K3_W4A8_MODEL_PATH,
                "--tokenizer", KIMI_K3_W4A8_MODEL_PATH, "--dataset-name", "random",
                "--tokenize-prompt", "--random-range-ratio", "1", "--max-concurrency", str(concurrency),
                "--request-rate", "inf", "--warmup-requests", "0", "--cache-report",
                "--output-details", "--output-file", f"./{name}.jsonl", "--temperature", "0", "--seed", "42",
            ]
            serving.cli_main()
        finally:
            serving.run_benchmark, sys.argv = original_run, original_argv
        if len(captured) != 1:
            raise RuntimeError("native CLI defaults could not be parsed")
        return captured[0]

    def _phase(self, name, rows, concurrency):
        args = self._native_args(name, concurrency)
        args.num_prompts = len(rows)
        args.random_input_len = rows[0].prompt_len
        args.random_output_len = rows[0].output_len
        os.environ["SGLANG_IS_IN_CI"] = "0"
        serving.args = args
        started = time.time()
        result = asyncio.run(
            serving.benchmark(
                backend="sglang", api_url=self._url("/generate"), base_url=self._url(""),
                model_id=KIMI_K3_W4A8_MODEL_PATH, tokenizer=self._tokenizer(), input_requests=rows,
                request_rate=float("inf"), max_concurrency=concurrency, disable_tqdm=False,
                lora_names=None, lora_request_distribution=None, lora_zipf_alpha=None,
                extra_request_body={}, profile=False, warmup_requests=0, flush_cache=False,
            )
        )
        ended = time.time()
        summary = {
            k: result.get(k)
            for k in (
                "completed", "duration", "mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms",
                "mean_e2e_latency_ms", "input_throughput", "output_throughput", "request_throughput",
                "total_input_tokens", "total_cached_tokens", "device_cached_tokens", "host_cached_tokens",
                "storage_cached_tokens", "accept_length",
            )
        }
        summary.update(
            name=name, started_epoch=started, ended_epoch=ended,
            cached_tokens=result.get("cached_tokens"),
            errors=[str(e)[:200] for e in (result.get("errors") or []) if str(e).strip()][:5],
        )
        logger.info("[k3-exit] %s: %s", name, json.dumps({k: v for k, v in summary.items() if k != "cached_tokens"}, default=str))
        # bench_serving appends "" for every successful request; only non-empty strings are errors
        if (
            summary["completed"] != len(rows)
            or summary["errors"]
            or result.get("input_lens") != [r.prompt_len for r in rows]
            or result.get("output_lens") != [r.output_len for r in rows]
        ):
            raise RuntimeError(f"failed requests or wrong shape in {name}: {summary}")
        return summary

    def _accept_length(self):
        """Cumulative per-scheduler DSPARK accept length (the only server-side figure)."""
        try:
            info = self._get("/server_info")
            values = [
                s.get("avg_spec_accept_length")
                for s in info.get("internal_states", [])
                if s.get("avg_spec_accept_length") is not None
            ]
        except Exception as e:  # reporting only
            logger.warning("accept length unavailable: %s", e)
            return None
        return sum(values) / len(values) if values else None

    @staticmethod
    def _check_cache(summary, expected_prefix, granularity, cache_pct, input_len):
        hits = summary.get("cached_tokens") or []
        if not hits:
            raise ValueError("cached-token counts missing; is --enable-cache-report on?")
        if cache_pct == 0:
            ok = all(h == 0 for h in hits)
        else:
            maximum = expected_prefix if cache_pct < 100 else input_len - 1
            if cache_pct < 100:
                maximum = min(input_len - 1, expected_prefix + granularity)
            ok = all(isinstance(h, int) and max(0, expected_prefix - granularity) <= h <= maximum for h in hits)
        if not ok:
            raise ValueError(f"cache target mismatch: expected prefix {expected_prefix}, got {hits[:8]}...")

    @staticmethod
    def _hit_pct(total, cached):
        if not total or cached is None:
            return None
        return round(100.0 * cached / total, 2)

    @retry()
    def run_exit_benchmark(
        self,
        *,
        input_len,
        output_len,
        concurrency,
        cache_pct,
        dp,
        num_groups=1,
        tail_tokens=128,
        warm_max=3,
        formal_rounds=3,
        seed=42,
    ):
        """Dev-style protocol; returns metrics for assert_metrics.

        The latency figures are the median formal round, i.e. the latency SLO passes when at least
        2 of the 3 formal rounds satisfy it; ``worst_ttft`` / ``worst_tpot`` are reported alongside.

        cache_pct=0  : cold prefill. Official RandomDataset over ShareGPT; flush + formal each
                       round (the service runs --disable-radix-cache).
        cache_pct=90 : official GeneratedSharedPrefixDataset, ``num_groups`` prefixes of
                       ``int(input_len*0.9)``; flush + prime per DP before every round.
        cache_pct=100: GSP with one shared prefix of ``input_len - tail_tokens`` per DP; flush +
                       prime once, then rounds with the cache kept.

        ``num_groups`` must be 1 (one prefix shared by every DP) or ``dp`` (one prefix per DP,
        the "multi-prefix" workload); every DP always receives ``concurrency // dp`` requests.
        """
        from sglang.benchmark.datasets.common import DatasetRow

        info = self._get("/server_info")
        if int(info.get("attn_dp_size") or 1) != dp:
            raise RuntimeError(f"service attn_dp_size={info.get('attn_dp_size')} != {dp}")
        granularity = int(info.get("page_size") or 64) * int(info.get("dcp_size") or 1)
        if cache_pct not in (0, 90, 100):
            raise ValueError("cache_pct must be 0, 90 or 100")
        if concurrency <= 0 or concurrency % dp:
            raise ValueError(f"concurrency {concurrency} must be a positive multiple of dp {dp}")
        per_dp = concurrency // dp
        if cache_pct == 0:
            formal = self._random_rows(input_len, output_len, concurrency, seed)
            for i, r in enumerate(formal):
                r.extra_request_body = {**r.extra_request_body, "routed_dp_rank": i % dp}
            prefix, expected_prefix = [], 0
        else:
            if num_groups not in (1, dp):
                raise ValueError("num_groups must be 1 (shared prefix) or dp (one prefix per DP)")
            natural = cache_pct == 100 and getattr(self, "decode_data", "gsp") == "nat"
            if natural:
                # 100% 缓存 + 自然文本：同一个 prompt 发给每个 DP（与开发 best-cases 的 identical 数据一致）
                expected_prefix = input_len
                ids = self._natural_ids(input_len)
                formal = []
                for _ in range(per_dp):
                    for rank in range(dp):
                        formal.append(DatasetRow(prompt=list(ids), prompt_len=input_len, output_len=output_len,
                                                 extra_request_body={"routed_dp_rank": rank}))
                prefix = [DatasetRow(prompt=list(ids), prompt_len=input_len, output_len=1,
                                     extra_request_body={"routed_dp_rank": rank}) for rank in range(dp)]
                rows = None
            else:
                expected_prefix = input_len - tail_tokens if cache_pct == 100 else int(input_len * cache_pct / 100)
                rows = self._gsp_rows(num_groups, per_dp, expected_prefix, input_len - expected_prefix, output_len, seed)
            if not natural:
              # The official generator emits rows group-major: row i belongs to group i // per_dp.
              for g in range(num_groups):
                head = rows[g * per_dp].prompt[:expected_prefix]
                if any(rows[g * per_dp + j].prompt[:expected_prefix] != head for j in range(1, per_dp)):
                    raise RuntimeError("GSP rows of one group do not share the expected prefix")
            if natural:
                pass  # formal/prefix 已按自然文本构造
            elif num_groups == 1:
                # One prefix shared by every DP: the same row goes to every DP, but each copy needs its
                # own extra_request_body. Appending the same object 4x left every request with the last
                # rank's routing (run 46848335700: all 68 d16 requests landed on DP3 -> 3 waves of 24).
                for i in range(per_dp):
                    for rank in range(dp):
                        row = copy.copy(rows[i])
                        row.extra_request_body = {**rows[i].extra_request_body, "routed_dp_rank": rank}
                        formal.append(row)
                prefix_src = rows[0].prompt[:expected_prefix]
                prefix = [
                    DatasetRow(prompt=prefix_src, prompt_len=expected_prefix, output_len=1,
                               extra_request_body={"routed_dp_rank": rank})
                    for rank in range(dp)
                ]
            else:
                # One prefix per DP, group-major (ordered=True keeps the generator's slot order: row
                # index = g * per_dp + j). Group g lives on DP g (the dev's p128-cache workload).
                for g in range(num_groups):
                    for j in range(per_dp):
                        row = rows[g * per_dp + j]
                        row.extra_request_body = {**row.extra_request_body, "routed_dp_rank": g}
                        formal.append(row)
                prefix = [
                    DatasetRow(prompt=rows[g * per_dp].prompt[:expected_prefix], prompt_len=expected_prefix,
                               output_len=1, extra_request_body={"routed_dp_rank": g})
                    for g in range(num_groups)
                ]
            routes = [r.extra_request_body["routed_dp_rank"] for r in formal]
            primed = {p.extra_request_body["routed_dp_rank"]: p.prompt[:expected_prefix] for p in prefix}
            if any(routes.count(rank) != per_dp for rank in range(dp)) or any(
                r.prompt[:expected_prefix] != primed[r.extra_request_body["routed_dp_rank"]] for r in formal
            ):
                raise RuntimeError(f"routing cohort is inconsistent: {[routes.count(r) for r in range(dp)]}")
        logger.info("[k3-exit] cohort: formal=%d prefix=%d expected_prefix=%d granularity=%d",
                    len(formal), len(prefix), expected_prefix, granularity)

        def reset_and_prime(label):
            self._flush()
            if prefix:
                self._phase(f"{label}-prefix", prefix, len(prefix))

        fullhot = cache_pct == 100
        if fullhot:
            reset_and_prime("initial")
        metric = "mean_ttft_ms" if output_len == 1 else "mean_tpot_ms"
        thr = "input_throughput" if output_len == 1 else "output_throughput"
        warm, previous = 0, None
        while True:
            if not fullhot:
                reset_and_prime(f"warm{warm + 1}")
            current = self._phase(f"warm{warm + 1}", formal, concurrency)
            warm += 1
            if previous is not None and all(
                abs(previous[k] - current[k]) / ((abs(previous[k]) + abs(current[k])) / 2 or 1) <= STABLE_REL_CHANGE
                for k in (metric, thr)
            ):
                break
            previous = current
            if warm >= warm_max:
                logger.warning("[k3-exit] warmup not stable after %d rounds; measuring anyway", warm)
                break
        rounds = []
        for i in range(1, formal_rounds + 1):
            if not fullhot:
                reset_and_prime(f"formal{i}")
            r = self._phase(f"formal{i}", formal, concurrency)
            self._check_cache(r, expected_prefix, granularity, cache_pct, input_len)
            rounds.append(r)
        total_in = sum(r["total_input_tokens"] or 0 for r in rounds)

        def med(key):
            return statistics.median(float(r[key]) for r in rounds)

        metrics = {
            # Latency SLOs are judged on the median formal round: with 3 rounds that passes exactly when
            # at least 2 of 3 rounds do (user decision 2026-12-03: one noisy round must not fail the case;
            # run 46848335700 p64_cache90_l3 = 5171 / 6378 / 5066 ms against a 6 s gate). The worst round
            # is still reported below.
            "mean_ttft": med("mean_ttft_ms"),
            "mean_tpot": med("mean_tpot_ms") if output_len > 1 else None,
            "mean_e2e_latency": med("mean_e2e_latency_ms"),
            "worst_ttft": max(r["mean_ttft_ms"] for r in rounds),
            "worst_tpot": max(r["mean_tpot_ms"] for r in rounds) if output_len > 1 else None,
            "total_tps": sum(r["output_throughput"] for r in rounds) / len(rounds),
            "request_throughput": sum(r["request_throughput"] for r in rounds) / len(rounds),
            "input_tps": sum(r["input_throughput"] for r in rounds) / len(rounds),
            "accept_length": self._accept_length(),
            "cache_hit_rate_pct": self._hit_pct(total_in, sum(r["total_cached_tokens"] or 0 for r in rounds)),
            "device_hit_rate_pct": self._hit_pct(total_in, sum(r["device_cached_tokens"] or 0 for r in rounds)),
            "host_hit_rate_pct": self._hit_pct(total_in, sum(r["host_cached_tokens"] or 0 for r in rounds)),
            "storage_hit_rate_pct": self._hit_pct(total_in, sum(r["storage_cached_tokens"] or 0 for r in rounds)),
            "warmup_rounds": warm,
            "rounds": [{k: v for k, v in r.items() if k not in ("cached_tokens", "errors")} for r in rounds],
        }
        logger.info("[k3-exit] summary: %s", json.dumps(metrics, default=str))
        dump = os.path.join(os.getenv("METRICS_DATA_FILE") or "/tmp", "k3_exit_rounds.json")
        try:
            with open(dump, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, default=str)
        except Exception as e:
            logger.warning("cannot write %s: %s", dump, e)
        return metrics
