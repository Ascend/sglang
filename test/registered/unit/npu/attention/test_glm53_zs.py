"""Target selection and checkpoint policy for GLM-5.3 Flash on 950DT."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import glm53_zs as policy
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestTarget(unittest.TestCase):
    def setUp(self):
        self.config = Mock(
            hf_config=NS(architectures=["Glm5NextForConditionalGeneration"]),
            hf_text_config=NS(
                hidden_size=4096, num_hidden_layers=45, model_type="glm5_next_text"
            ),
            quantization="modelslim",
            dtype=torch.bfloat16,
            is_draft_model=False,
        )
        self.config._find_quant_modelslim_config.return_value = {
            "linear.weight": "W8A8_MXFP8"
        }
        self.p = NS(
            nnodes=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            cp_kv_layout=None,
            enable_cp_tp_group_sharing=True,
            tp_size=8,
            attn_cp_size=8,
            moe_ep_size=8,
            pp_size=1,
            attn_dp_size=1,
            attn_tp_size=1,
            attn_dcp_size=1,
            tp_rank=0,
            tp_group=Mock(all_gather_object=lambda x: [x] * 8),
        )
        self.disagg = NS(disaggregation_mode="prefill")
        self.platform = NS(is_npu=True)
        self.memory = NS(enable_hierarchical_cache=False)
        self.soc = Mock(return_value="Ascend950DT_9582")
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(policy._has_mxfp8.cache_clear)
        stack.enter_context(envs.SGLANG_NPU_GLM53_ZS.override(True))
        stack.enter_context(envs.SGLANG_CP_INTERLEAVE_BLOCK_SIZE.override(64))
        stack.enter_context(envs.SGLANG_NPU_HYBRID_TAIL_TOKENS.override(13312))
        stack.enter_context(
            patch.multiple(
                policy,
                get_platform=lambda: self.platform,
                get_device=lambda: NS(device="npu", gpu_id=0),
                get_parallel=lambda: self.p,
                get_lora=lambda: NS(enable_lora=False, lora_paths=None),
                get_disagg=lambda: self.disagg,
                get_memory=lambda: self.memory,
                get_exec=lambda: NS(
                    features=NS(enable_return_indexer_topk=False),
                    mamba=NS(hybrid_cache_checkpoints_level=3),
                ),
                _soc=self.soc,
            )
        )

    def test_only_target(self):
        for obj, attr, value in (
            (self.platform, "is_npu", False),
            (self.config, "is_draft_model", True),
            (self.config.hf_config, "architectures", ["DeepseekV3ForCausalLM"]),
            (self.config.hf_text_config, "num_hidden_layers", 44),
            (self.config, "quantization", "fp8"),
            (self.config, "dtype", torch.float16),
            (self.disagg, "disaggregation_mode", "decode"),
            (self.p, "nnodes", 2),
            (self.p, "attn_cp_size", 16),
            (self.p, "cp_strategy", "zigzag"),
            (self.p, "attn_dcp_size", 2),
            (self.memory, "enable_hierarchical_cache", True),
        ):
            with self.subTest(field=attr), patch.object(obj, attr, value):
                self.assertFalse(policy.enable_zs_backend(self.config))
        with envs.SGLANG_NPU_GLM53_ZS.override(False):
            self.assertFalse(policy.enable_zs_backend(self.config))
        with envs.SGLANG_CP_INTERLEAVE_BLOCK_SIZE.override(1):
            self.assertFalse(policy.enable_zs_backend(self.config))
        self.soc.assert_not_called()
        self.soc.return_value = "Ascend910_9391"
        self.assertFalse(policy.enable_zs_backend(self.config))
        self.config._find_quant_modelslim_config.assert_not_called()
        for tag in ("Ascend950DT_9572", "Ascend950DT_9582"):
            self.soc.return_value = tag
            self.assertTrue(policy.enable_zs_backend(self.config))
        self.config._find_quant_modelslim_config.assert_called_once()
        policy._has_mxfp8.cache_clear()
        self.config._find_quant_modelslim_config.return_value = {"x.weight": "W8A8"}
        self.assertFalse(policy.enable_zs_backend(self.config))

    def test_worker_disagreement(self):
        self.p.tp_group.all_gather_object = lambda x: [x] * 7 + [(False, *x[1:])]
        with self.assertRaisesRegex(RuntimeError, "across TP ranks"):
            policy.enable_zs_backend(self.config)

    def test_tail_hint(self):
        req = NS(
            rid="test",
            origin_input_ids=range(131072),
            prefix_len=81920,
            extend_end=122880,
            cached_tokens=0,
            retracted_stain=False,
            skip_radix_cache_insert=False,
            output_ids=[],
            bidir_prefix_len=-1,
            session=None,
            input_embeds=None,
            positional_embed_overrides=None,
            multimodal_inputs=None,
            mamba_branching_seqlen=None,
        )
        batch = NS(
            model_config=self.config,
            tree_cache=NS(
                supports_prefix_sharing=lambda: True,
                supports_mamba=lambda: True,
                is_swa_enabled=False,
            ),
        )
        self.assertEqual(policy.tail_checkpoint(batch, req, 512), 117760)
        self.assertIsNone(policy.tail_checkpoint(batch, req, 128))
        for field, value in (
            ("cached_tokens", 512),
            ("extend_end", 131072),
            ("extend_end", 117760),
            ("mamba_branching_seqlen", 102400),
            ("session", object()),
            ("origin_input_ids", range(16384)),
        ):
            with self.subTest(field=field), patch.object(req, field, value):
                self.assertIsNone(policy.tail_checkpoint(batch, req, 512))


if __name__ == "__main__":
    unittest.main()
