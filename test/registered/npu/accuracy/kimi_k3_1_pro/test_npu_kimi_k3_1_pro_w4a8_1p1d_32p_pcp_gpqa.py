import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    BENCHMARK_TOOL_DEFAULT,
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    KIMI_K3_1_PRO_W4A8_MODEL_PATH,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=32400,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

# Kimi-K3.1-Pro-w4a8 four-node PD separation ported from the historical
# launch_node.sh/start.sh scripts: prefill and decode each run one instance
# across two nodes with tp=8 x ep=8 x pp=4 (93 layers split 24,23,23,23).
# KV transfer uses Mooncake + TENT + MemFabric instead of the ascend backend.
KIMI_K3_1_PRO_PD_SEP_COMMON_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "HCCL_BUFFSIZE": "200",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "HCCL_HOST_SOCKET_PORT_RANGE": "auto",
    "HCCL_NPU_SOCKET_PORT_RANGE": "auto",
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "TP_SOCKET_IFNAME": NIC_NAME,
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "1",
    "SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE": "1",
    "SGLANG_ENABLE_WAR_BARRIER": "1",
    "SGLANG_FORCE_COARSE_WAR_BARRIER": "1",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "900",
    # P has CP but D has none: KV transfer must involve all CP ranks.
    "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    # Mooncake + TENT + MemFabric.
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
    "SGLANG_PP_LAYER_PARTITION": "24,23,23,23",
}

KIMI_K3_1_PRO_PD_SEP_PREFILL_ENVS = {
    **KIMI_K3_1_PRO_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "2048",
    # Prefill uses normal dispatch; 0 disables the low-latency capacity check.
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "0",
}

KIMI_K3_1_PRO_PD_SEP_DECODE_ENVS = {
    **KIMI_K3_1_PRO_PD_SEP_COMMON_ENVS,
    "DEEPEP_HCCL_BUFFSIZE": "256",
    # Decode runs low-latency dispatch; capacity must cover the 32-request
    # decode batch plus CUDA-graph padding.
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "64",
}

KIMI_K3_1_PRO_PD_SEP_PREFILL_ARGS = [
    "--trust-remote-code",
    "--tokenizer-path",
    KIMI_K3_1_PRO_W4A8_MODEL_PATH,
    "--served-model-name",
    "kimi-k3.1",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--tp-size",
    8,
    "--ep-size",
    8,
    "--pp-size",
    4,
    "--nnodes",
    2,
    "--disaggregation-mode",
    "prefill",
    "--disaggregation-transfer-backend",
    "mooncake",
    # PCP ON (launch_node.sh default): prefill CP8 with interleave strategy.
    "--enable-prefill-cp",
    "--attn-cp-size",
    8,
    "--cp-strategy",
    "interleave",
    "--shared-experts-tp-size",
    8,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--context-length",
    262272,
    "--max-total-tokens",
    262400,
    "--max-running-requests",
    32,
    "--mem-fraction-static",
    0.97,
    "--chunked-prefill-size",
    16384,
    "--max-prefill-tokens",
    16384,
    "--page-size",
    128,
    # The historical --disable-cuda-graph maps to these two flags.
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--disable-shared-experts-fusion",
    "--random-seed",
    42,
    "--reasoning-parser",
    "kimi_k3",
    "--skip-server-warmup",
    "--watchdog-timeout",
    9000,
    "--dist-timeout",
    3600,
    "--model-loader-extra-config",
    '{"enable_multithread_load": true}',
    "--enable-metrics",
]

KIMI_K3_1_PRO_PD_SEP_DECODE_ARGS = [
    "--trust-remote-code",
    "--tokenizer-path",
    KIMI_K3_1_PRO_W4A8_MODEL_PATH,
    "--served-model-name",
    "kimi-k3.1",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--tp-size",
    8,
    "--ep-size",
    8,
    "--pp-size",
    4,
    "--nnodes",
    2,
    "--disaggregation-mode",
    "decode",
    "--disaggregation-transfer-backend",
    "mooncake",
    "--shared-experts-tp-size",
    8,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "auto",
    "--context-length",
    262272,
    "--max-total-tokens",
    # Sized for 32 concurrent requests at the 16384 max_tokens cap plus prompt
    # headroom; the configurator still clamps this to the profiled KV capacity.
    557056,
    "--max-running-requests",
    32,
    # Leave room for decode CUDA graph capture and activations.
    "--mem-fraction-static",
    0.90,
    "--chunked-prefill-size",
    16384,
    "--max-prefill-tokens",
    16384,
    "--page-size",
    128,
    "--cuda-graph-bs-decode",
    1,
    4,
    8,
    16,
    32,
    "--disable-prefill-cuda-graph",
    "--disable-shared-experts-fusion",
    "--random-seed",
    42,
    "--reasoning-parser",
    "kimi_k3",
    "--skip-server-warmup",
    "--watchdog-timeout",
    9000,
    "--dist-timeout",
    3600,
    "--model-loader-extra-config",
    '{"enable_multithread_load": true}',
    "--enable-metrics",
]

KIMI_K3_1_PRO_PD_SEP_MODEL_CONFIG = {
    "model_path": KIMI_K3_1_PRO_W4A8_MODEL_PATH,
    "prefill_args": KIMI_K3_1_PRO_PD_SEP_PREFILL_ARGS,
    "decode_args": KIMI_K3_1_PRO_PD_SEP_DECODE_ARGS,
    "prefill_envs": KIMI_K3_1_PRO_PD_SEP_PREFILL_ENVS,
    "decode_envs": KIMI_K3_1_PRO_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--retry-max-attempts",
        1,
        "--request-timeout-secs",
        7200,
        "--disable-circuit-breaker",
    ],
    "router_envs": {},
}


class TestNPUKimiK3_1ProW4A8_1P1D_32P_PCP_GPQA(
    TestNpuAccuracyMultiNodePdSepTestCaseBase
):
    """Test NPU accuracy for Kimi-K3.1-Pro-w4a8 PD separation 1p1d with PCP
    on gpqa_diamond.

    Eval settings ported from run_acc.sh: 198 GPQA examples, n_repeats=1.
    Sampling and batching follow the Kimi-K3 GPQA accuracy case
    (temperature=1.0, top_p=0.95, batch 32) so the reasoning traces terminate
    instead of looping to the token cap at temperature 0. max_tokens is capped
    at 16384 to bound the decode work per GPQA question.
    """

    model_config = KIMI_K3_1_PRO_PD_SEP_MODEL_CONFIG
    benchmark_tool = BENCHMARK_TOOL_DEFAULT
    # No retry on accuracy miss, matching n_repeats=1 in run_acc.sh.
    max_retries = 1
    accuracy = 0.935
    datasets = ["gpqa_diamond"]
    # Weekday nightly overrides this to gsm8k (baseline is provisional).
    dataset_baselines = {
        "gsm8k": 0.92,
    }
    limit = 198
    eval_batch_size = 32
    generation_config = {
        "max_tokens": 16384,
        "temperature": 1.0,
        "top_p": 0.95,
    }

    @classmethod
    def setUpClass(cls):
        mooncake_envs = {
            "MC_TENT_CONF": write_memfabric_tent_conf(),
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        cls.model_config = {
            **KIMI_K3_1_PRO_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(KIMI_K3_1_PRO_PD_SEP_PREFILL_ARGS),
            "decode_args": list(KIMI_K3_1_PRO_PD_SEP_DECODE_ARGS),
            "prefill_envs": {**KIMI_K3_1_PRO_PD_SEP_PREFILL_ENVS, **mooncake_envs},
            "decode_envs": {**KIMI_K3_1_PRO_PD_SEP_DECODE_ENVS, **mooncake_envs},
        }
        super().setUpClass()

    def test_npu_kimi_k3_1_pro_w4a8_1p1d_32p_pcp_gpqa(self):
        """Run NPU accuracy test for Kimi-K3.1-Pro-w4a8 PD separation 1p1d with PCP on gpqa_diamond"""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
