import importlib.util
import unittest

from sglang.test.ascend.e2e.test_npu_accuracy_utils import (
    TestNpuAccuracyMultiNodePdSepTestCaseBase,
)
from sglang.test.ascend.e2e.test_npu_multi_node_utils import NIC_NAME
from sglang.test.ascend.e2e.test_npu_performance_utils import (
    GLM_5_3_W8A8_MODEL_PATH,
)
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(
    est_time=4800,
    suite="",
    nightly=True,
    disabled="accuracy testcase",
)

NPU_TEST_RESOURCE_INFO = {
    "prefill_decode_deployment": "separation",
    "prefill_size": 2,
    "decode_size": 2,
    "router_size": 1,
}

MOONCAKE_INSTALLED = importlib.util.find_spec("mooncake") is not None
DISAGGREGATION_TRANSFER_BACKEND = "mooncake" if MOONCAKE_INSTALLED else "ascend"

# GLM-5.3 PD-separation 1P1D deployment ported from run_glm_split.sh and scaled
# to 32 cards for the w8a8 checkpoint: prefill tp=8 x pp=4 (32 dies, 2 nodes)
# and decode tp=32 x attn-dp=8 (32 dies, 2 nodes).
GLM_5_3_PD_SEP_COMMON_ENVS = {
    "SGLANG_SET_CPU_AFFINITY": "1",
    "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    "STREAMS_PER_DEVICE": "32",
    "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "600",
    # P has CP but D has none: KV transfer must involve all CP ranks.
    "SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER": "1",
    # Mooncake + TENT + MemFabric.
    "MC_USE_TENT": "1",
    "MF_PROTOCOL": "device_sdma",
    "MF_TRANSFER_TIMEOUT": "10000",
    "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "true",
}

GLM_5_3_PD_SEP_PREFILL_ENVS = {
    **GLM_5_3_PD_SEP_COMMON_ENVS,
    "ENABLE_PROFILING": "0",
    "HCCL_BUFFSIZE": "1000",
    "MALLOC_CHECK_": "3",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
    "DEEP_NORMAL_MODE_USE_INT8_QUANT": "1",
    "DEEPEP_HCCL_BUFFSIZE": "2048",
    "TASK_QUEUE_ENABLE": "2",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    # The PP cut must land on full layers (18, 20, 24 and 16 are full layers):
    # prepare only runs inside the indexer, so a cut on shared layers leaves
    # the CP metadata unprepared and triggers SFA invalid GM.
    "SGLANG_PP_LAYER_PARTITION": "18,20,24,16",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
    "SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX": "1",
}

GLM_5_3_PD_SEP_DECODE_ENVS = {
    **GLM_5_3_PD_SEP_COMMON_ENVS,
    "SGLANG_SPEC_ENABLE_OVERLAP_REFLOW": "1",
    "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
    "HCCL_BUFFSIZE": "1000",
    "DEEPEP_HCCL_BUFFSIZE": "1000",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "128",
    "TASK_QUEUE_ENABLE": "0",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "SGLANG_NPU_USE_MULTI_STREAM": "1",
    "HCCL_SOCKET_IFNAME": NIC_NAME,
    "GLOO_SOCKET_IFNAME": NIC_NAME,
}

# --model-path, --host, --port, --node-rank and
# --disaggregation-bootstrap-port are injected by the test harness.
GLM_5_3_PD_SEP_PREFILL_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--disaggregation-mode",
    "prefill",
    "--nnodes",
    2,
    "--disaggregation-transfer-backend",
    DISAGGREGATION_TRANSFER_BACKEND,
    "--tp-size",
    8,
    "--pp-size",
    4,
    "--disable-radix-cache",
    "--enable-dsa-cache-layer-split",
    "--enable-hierarchical-cache",
    "--disable-radix-cache",
    "--load-balance-method",
    "round_robin",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--served-model-name",
    "glm-5",
    "--mem-fraction-static",
    0.82,
    "--enable-prefill-cp",
    "--cp-strategy",
    "interleave",
    "--attn-cp-size",
    8,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "normal",
    "--chunked-prefill-size",
    8192,
    "--max-prefill-tokens",
    65536,
    "--disable-shared-experts-fusion",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    1,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    2,
]

GLM_5_3_PD_SEP_DECODE_ARGS = [
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--device",
    "npu",
    "--quantization",
    "modelslim",
    "--disaggregation-mode",
    "decode",
    "--nnodes",
    2,
    "--disaggregation-transfer-backend",
    DISAGGREGATION_TRANSFER_BACKEND,
    "--tp-size",
    32,
    "--attn-dp-size",
    8,
    "--moe-a2a-backend",
    "deepep",
    "--deepep-mode",
    "low_latency",
    "--cuda-graph-max-bs-decode",
    12,
    "--disable-shared-experts-fusion",
    "--reasoning-parser",
    "glm45",
    "--tool-call-parser",
    "glm47",
    "--served-model-name",
    "glm-5",
    "--mem-fraction-static",
    0.82,
    "--load-balance-method",
    "round_robin",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    3,
    "--speculative-eagle-topk",
    1,
    "--speculative-num-draft-tokens",
    4,
]

GLM_5_3_PD_SEP_MODEL_CONFIG = {
    "model_path": GLM_5_3_W8A8_MODEL_PATH,
    "prefill_args": GLM_5_3_PD_SEP_PREFILL_ARGS,
    "decode_args": GLM_5_3_PD_SEP_DECODE_ARGS,
    "prefill_envs": GLM_5_3_PD_SEP_PREFILL_ENVS,
    "decode_envs": GLM_5_3_PD_SEP_DECODE_ENVS,
    "router_args": [
        "--request-timeout-secs",
        7200,
        "--disable-circuit-breaker",
    ],
    "router_envs": {},
}


class TestNPUGLM5_3_W8A8_1P1D_32P_GSM8K(TestNpuAccuracyMultiNodePdSepTestCaseBase):
    """Test NPU accuracy for GLM-5.3-w8a8 PD separation 1p1d 32p on gsm8k.

    Eval config ported from run_acc.sh: gsm8k, eval_batch_size=16,
    timeout=14400, stream, temperature=0.0, top_p=0.95, max_tokens=32768.
    """

    model_config = GLM_5_3_PD_SEP_MODEL_CONFIG
    # Run evalscope only once (no retry on accuracy miss)
    max_retries = 1
    accuracy = 0.92
    datasets = ["gsm8k"]
    dataset_args = {
        "gsm8k": {"filters": {"remove_until": "</think>"}},
    }
    eval_batch_size = 16
    timeout = 14400
    stream = True
    generation_config = {
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": 32768,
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
            **GLM_5_3_PD_SEP_MODEL_CONFIG,
            "prefill_args": list(GLM_5_3_PD_SEP_PREFILL_ARGS),
            "decode_args": list(GLM_5_3_PD_SEP_DECODE_ARGS),
            "prefill_envs": {**GLM_5_3_PD_SEP_PREFILL_ENVS, **mooncake_envs},
            "decode_envs": {**GLM_5_3_PD_SEP_DECODE_ENVS, **mooncake_envs},
        }
        super().setUpClass()

    def test_npu_glm_5_3_w8a8_1p1d_32p_gsm8k(self):
        """Run NPU accuracy test for GLM-5.3-w8a8 PD separation 1p1d 32p on gsm8k"""
        self.run_accuracy()


if __name__ == "__main__":
    unittest.main()
