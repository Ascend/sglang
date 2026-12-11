"""Unit tests for the Mellum model implementation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.yarn import YaRNScalingRotaryEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import mellum as mellum_mod
from sglang.srt.models.mellum import (
    MellumAttention,
    MellumDecoderLayer,
    MellumForCausalLM,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SLIDING = {
    "rope_type": "default",
    "rope_theta": 10000.0,
}
_FULL = {
    "rope_type": "yarn",
    "rope_theta": 1000000.0,
    "factor": 2.0,
    "original_max_position_embeddings": 32,
    "beta_fast": 32,
    "beta_slow": 1,
}


def _config(
    num_layers=2,
    layer_types=None,
    mlp_layer_types=None,
    max_position_embeddings=64,
    num_experts=4,
    sliding_window=128,
    **overrides,
):
    if layer_types is None:
        layer_types = [
            "sliding_attention" if i % 2 == 0 else "full_attention"
            for i in range(num_layers)
        ]
    if mlp_layer_types is None:
        mlp_layer_types = ["dense"] * num_layers
    cfg = SimpleNamespace(
        hidden_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=1e-6,
        attention_bias=False,
        layer_types=list(layer_types),
        rope_parameters={
            "sliding_attention": dict(_SLIDING),
            "full_attention": dict(_FULL),
        },
        sliding_window=sliding_window,
        mlp_layer_types=list(mlp_layer_types),
        num_experts=num_experts,
        intermediate_size=64,
        hidden_act="silu",
        vocab_size=64,
        num_experts_per_tok=1,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _rope_params(layer_type):
    return dict(_SLIDING if layer_type == "sliding_attention" else _FULL)


class _ModelslimQuant:
    def get_name(self):
        return "modelslim"

    def get_quant_method(self, layer, prefix):
        return UnquantizedLinearMethod()

    def init_kv_cache(self, attn, prefix, qkv_proj=None):
        self.attn = attn
        self.prefix = prefix
        self.qkv_proj = qkv_proj
        self.calls = getattr(self, "calls", 0) + 1


class _MellumRuntimeTest(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def _attention(
        self,
        layer_id,
        *,
        start_layer=0,
        config=None,
        layer_type="sliding_attention",
        max_position_embeddings=128,
        quant_config=None,
        prefix="self_attn",
    ):
        if config is None and layer_type is not None:
            config = _config(
                num_layers=max(layer_id + 1, start_layer + 1, 1),
                max_position_embeddings=max_position_embeddings,
            )
            # Keep this layer's type stable when the helper pattern would differ.
            types = list(config.layer_types)
            if layer_id < len(types):
                types[layer_id] = layer_type
                config.layer_types = types
        rope = _rope_params(layer_type) if layer_type is not None else dict(_SLIDING)
        if config is not None and layer_type is not None:
            rope = dict(config.rope_parameters[layer_type])
        return MellumAttention(
            hidden_size=32,
            num_heads=4,
            num_kv_heads=2,
            layer_id=layer_id,
            start_layer=start_layer,
            layer_type=layer_type,
            rope_params=rope,
            max_position_embeddings=(
                config.max_position_embeddings
                if config is not None
                else max_position_embeddings
            ),
            head_dim=8,
            rms_norm_eps=1e-6,
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            sliding_window_size=127 if layer_type == "sliding_attention" else -1,
        )

    def _clear_rope_cache(self, *layers):
        seen = set()
        for layer in layers:
            rope = layer.rotary_emb
            if id(rope) in seen:
                continue
            seen.add(id(rope))
            rope.position_cos = None
            rope.position_sin = None

    def _run_prepare_npu(self, layer, positions, hidden, batch, kernel):
        with patch.object(mellum_mod, "split_qkv_rmsnorm_rope", kernel, create=True):
            return layer.forward_prepare_npu(positions, hidden, batch)


def _split_kernel(calls):
    def kernel(
        qkv,
        sin,
        cos,
        q_size,
        kv_size,
        head_dim,
        eps=None,
        q_weight=None,
        k_weight=None,
        q_bias=None,
        k_bias=None,
    ):
        calls.append(
            {
                "qkv": qkv,
                "sin": sin,
                "cos": cos,
                "q_size": q_size,
                "kv_size": kv_size,
                "head_dim": head_dim,
                "eps": eps,
                "q_weight": q_weight,
                "k_weight": k_weight,
                "q_bias": q_bias,
                "k_bias": k_bias,
            }
        )
        tokens = qkv.shape[0]
        return (
            qkv.new_zeros(tokens, q_size),
            qkv.new_zeros(tokens, kv_size),
            qkv.new_zeros(tokens, kv_size),
        )

    return kernel


class TestMellumForCausalLM(CustomTestCase):
    def test_prepare_positions(self):
        model = MellumForCausalLM.__new__(MellumForCausalLM)
        positions = torch.tensor([[0, 1]], dtype=torch.int64).t()

        model.use_fused_qk_norm_rope = False
        self.assertIs(
            model._prepare_positions(positions, torch.device("cpu")), positions
        )

        model.use_fused_qk_norm_rope = True
        fused_positions = model._prepare_positions(positions, torch.device("cpu"))

        self.assertEqual(fused_positions.dtype, torch.int32)
        self.assertTrue(fused_positions.is_contiguous())
        self.assertEqual(fused_positions.shape, (2,))


class TestMellumAttentionNpu(_MellumRuntimeTest):
    def test_forward_prepare_npu_primes_each_rope_and_returns_4_tuple(self):
        config = _config(num_layers=2, max_position_embeddings=160)
        sliding = self._attention(0, config=config, layer_type="sliding_attention")
        full = self._attention(1, config=config, layer_type="full_attention")
        self._clear_rope_cache(sliding, full)
        self.assertIsInstance(sliding.rotary_emb, RotaryEmbedding)
        self.assertNotIsInstance(sliding.rotary_emb, YaRNScalingRotaryEmbedding)
        self.assertIsInstance(full.rotary_emb, YaRNScalingRotaryEmbedding)
        self.assertIsNot(sliding.rotary_emb, full.rotary_emb)
        self.assertEqual(sliding.rope_start_layer, 0)
        self.assertEqual(full.rope_start_layer, 1)

        hidden = torch.randn(3, sliding.hidden_size)
        positions = torch.arange(3)
        batch = SimpleNamespace(name="batch")
        calls = []
        sliding._used_fused_qk_norm_rope_last_call = True
        with (
            patch.object(
                sliding.rotary_emb,
                "get_cos_sin_with_position",
                wraps=sliding.rotary_emb.get_cos_sin_with_position,
            ) as prime_sliding,
            patch.object(
                full.rotary_emb,
                "get_cos_sin_with_position",
                wraps=full.rotary_emb.get_cos_sin_with_position,
            ) as prime_full,
        ):
            result = self._run_prepare_npu(
                sliding, positions, hidden, batch, _split_kernel(calls)
            )

        self.assertEqual(prime_sliding.call_count, 1)
        self.assertEqual(prime_full.call_count, 0)
        self.assertEqual(len(result), 3)
        self.assertIsNone(result[0])
        self.assertIs(result[1], batch)
        self.assertEqual(len(result[2]), 4)
        q, k, v, inner_batch = result[2]
        self.assertIs(inner_batch, batch)
        self.assertEqual(q.shape, (3, sliding.q_size))
        self.assertEqual(k.shape, (3, sliding.kv_size))
        self.assertEqual(v.shape, (3, sliding.kv_size))
        self.assertFalse(sliding._used_fused_qk_norm_rope_last_call)
        self.assertEqual(len(calls), 1)
        recorded = calls[0]
        self.assertIs(recorded["q_weight"], sliding.q_norm.weight)
        self.assertIs(recorded["k_weight"], sliding.k_norm.weight)
        self.assertEqual(recorded["eps"], sliding.q_norm.variance_epsilon)
        self.assertEqual(recorded["q_size"], sliding.q_size)
        self.assertEqual(recorded["kv_size"], sliding.kv_size)
        self.assertEqual(recorded["head_dim"], sliding.head_dim)
        self.assertIsNone(recorded["q_bias"])
        self.assertIsNone(recorded["k_bias"])

    def test_same_layer_type_reuses_primed_cos_sin(self):
        types = [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ]
        config = _config(num_layers=4, layer_types=types, max_position_embeddings=192)
        layers = [
            self._attention(i, config=config, layer_type=types[i]) for i in range(4)
        ]
        self._clear_rope_cache(*layers)
        self.assertIs(layers[0].rotary_emb, layers[2].rotary_emb)
        self.assertIs(layers[1].rotary_emb, layers[3].rotary_emb)
        self.assertEqual(layers[0].rope_start_layer, 0)
        self.assertEqual(layers[2].rope_start_layer, 0)
        self.assertEqual(layers[1].rope_start_layer, 1)
        self.assertEqual(layers[3].rope_start_layer, 1)

        hidden = torch.randn(2, 32)
        positions = torch.arange(2)
        batch = SimpleNamespace()
        calls = []
        kernel = _split_kernel(calls)
        with (
            patch.object(
                layers[0].rotary_emb,
                "get_cos_sin_with_position",
                wraps=layers[0].rotary_emb.get_cos_sin_with_position,
            ) as prime_sliding,
            patch.object(
                layers[1].rotary_emb,
                "get_cos_sin_with_position",
                wraps=layers[1].rotary_emb.get_cos_sin_with_position,
            ) as prime_full,
        ):
            for layer in layers:
                self._run_prepare_npu(layer, positions, hidden, batch, kernel)

        self.assertEqual(prime_sliding.call_count, 1)
        self.assertEqual(prime_full.call_count, 1)
        self.assertEqual(len(calls), 4)
        self.assertIsNotNone(layers[0].rotary_emb.position_cos)
        self.assertIsNotNone(layers[1].rotary_emb.position_sin)

    def test_fp32_rope_cache_casts_sin_cos_to_qkv_dtype(self):
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with envs.SGLANG_ROPE_CACHE_FP32.override(True):
                layer = self._attention(
                    0,
                    layer_type="sliding_attention",
                    max_position_embeddings=224,
                )
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(layer.rotary_emb.cos_sin_cache.dtype, torch.float32)
        self._clear_rope_cache(layer)
        hidden = torch.randn(2, layer.hidden_size, dtype=torch.bfloat16)
        calls = []
        self._run_prepare_npu(
            layer, torch.arange(2), hidden, SimpleNamespace(), _split_kernel(calls)
        )
        self.assertEqual(len(calls), 1)
        qkv = calls[0]["qkv"]
        self.assertEqual(qkv.dtype, torch.bfloat16)
        self.assertEqual(calls[0]["sin"].dtype, torch.bfloat16)
        self.assertEqual(calls[0]["cos"].dtype, torch.bfloat16)
        self.assertEqual(calls[0]["sin"].device, qkv.device)
        self.assertEqual(calls[0]["cos"].device, qkv.device)
        # The shared table stays float32; only the kernel arguments are cast.
        self.assertEqual(layer.rotary_emb.position_cos.dtype, torch.float32)
        self.assertEqual(layer.rotary_emb.position_sin.dtype, torch.float32)

    def test_modelslim_init_kv_cache_on_npu(self):
        quant = _ModelslimQuant()
        with patch.object(mellum_mod, "_is_npu", True):
            layer = self._attention(
                0,
                layer_type="full_attention",
                max_position_embeddings=256,
                quant_config=quant,
                prefix="model.layers.0.self_attn",
            )
        self.assertEqual(quant.calls, 1)
        self.assertIs(quant.attn, layer.attn)
        self.assertEqual(quant.prefix, "model.layers.0.self_attn")
        self.assertIs(quant.qkv_proj, layer.qkv_proj)

    def test_forward_prepare_empty_batch_skips_npu_kernel(self):
        layer = self._attention(0, max_position_embeddings=288)
        hidden = torch.empty(0, layer.hidden_size)
        batch = SimpleNamespace()
        positions = torch.empty(0, dtype=torch.int64)
        with (
            patch("sglang.srt.models.qwen3_moe._is_npu", True),
            patch.object(layer, "forward_prepare_npu") as npu_prepare,
            patch.object(mellum_mod, "split_qkv_rmsnorm_rope", create=True) as kernel,
        ):
            result = layer.forward_prepare(positions, hidden, batch)
        npu_prepare.assert_not_called()
        kernel.assert_not_called()
        self.assertIs(result[0], hidden)
        self.assertIs(result[1], batch)
        self.assertIsNone(result[2])

    def test_pp_start_layer_primes_first_local_and_none_cos_fallback(self):
        types = [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "full_attention",
        ]
        config = _config(num_layers=6, layer_types=types, max_position_embeddings=320)
        start_layer = 2
        local = {
            layer_id: self._attention(
                layer_id,
                start_layer=start_layer,
                config=config,
                layer_type=types[layer_id],
            )
            for layer_id in (2, 3, 4, 5)
        }
        self.assertEqual(local[2].rope_start_layer, 2)
        self.assertEqual(local[3].rope_start_layer, 2)
        self.assertEqual(local[4].rope_start_layer, 4)
        self.assertEqual(local[5].rope_start_layer, 4)
        before_rank = self._attention(
            0, start_layer=start_layer, config=config, layer_type=types[0]
        )
        self.assertEqual(before_rank.rope_start_layer, 0)

        self._clear_rope_cache(*local.values())
        hidden = torch.randn(2, 32)
        positions = torch.arange(2)
        batch = SimpleNamespace()
        kernel = _split_kernel([])
        with (
            patch.object(
                local[2].rotary_emb,
                "get_cos_sin_with_position",
                wraps=local[2].rotary_emb.get_cos_sin_with_position,
            ) as prime_sliding,
            patch.object(
                local[4].rotary_emb,
                "get_cos_sin_with_position",
                wraps=local[4].rotary_emb.get_cos_sin_with_position,
            ) as prime_full,
        ):
            for layer_id in (2, 3, 4, 5):
                self._run_prepare_npu(local[layer_id], positions, hidden, batch, kernel)
            self.assertEqual(prime_sliding.call_count, 1)
            self.assertEqual(prime_full.call_count, 1)
            local[4].rotary_emb.position_cos = None
            local[4].rotary_emb.position_sin = None
            self._run_prepare_npu(local[5], positions, hidden, batch, kernel)
            self.assertEqual(prime_full.call_count, 2)

        standalone = self._attention(
            9,
            start_layer=0,
            config=None,
            layer_type=None,
            max_position_embeddings=352,
        )
        self.assertEqual(standalone.rope_start_layer, 9)
        standalone.rope_start_layer = 0
        self._clear_rope_cache(standalone)
        with patch.object(
            standalone.rotary_emb,
            "get_cos_sin_with_position",
            wraps=standalone.rotary_emb.get_cos_sin_with_position,
        ) as prime_standalone:
            self._run_prepare_npu(
                standalone, torch.arange(2), hidden, batch, _split_kernel([])
            )
            self.assertEqual(prime_standalone.call_count, 1)
            self._run_prepare_npu(
                standalone, torch.arange(2), hidden, batch, _split_kernel([])
            )
            self.assertEqual(prime_standalone.call_count, 1)

    def test_forward_prepare_npu_flattens_2d_positions(self):
        layer = self._attention(0, max_position_embeddings=384)
        self._clear_rope_cache(layer)
        seen = []

        def record(positions):
            seen.append(positions.detach().clone())
            return RotaryEmbedding.get_cos_sin_with_position(
                layer.rotary_emb, positions
            )

        positions = torch.tensor([[0, 1, 2]])
        self.assertEqual(positions.ndim, 2)
        with patch.object(layer.rotary_emb, "get_cos_sin_with_position", record):
            self._run_prepare_npu(
                layer,
                positions,
                torch.randn(3, layer.hidden_size),
                SimpleNamespace(),
                _split_kernel([]),
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].ndim, 1)
        self.assertTrue(torch.equal(seen[0], torch.tensor([0, 1, 2])))

    def test_modelslim_skipped_when_not_npu(self):
        quant = _ModelslimQuant()
        with patch.object(mellum_mod, "_is_npu", False):
            self._attention(
                0,
                layer_type="sliding_attention",
                max_position_embeddings=416,
                quant_config=quant,
            )
        self.assertFalse(hasattr(quant, "calls"))


class TestMellumDecoderLayerRejection(_MellumRuntimeTest):
    def test_rejects_mismatched_layer_types_length(self):
        config = _config(num_layers=2, layer_types=["sliding_attention"])
        with self.assertRaisesRegex(ValueError, "len\\(layer_types\\)"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_unsupported_layer_type(self):
        config = _config(num_layers=1, layer_types=["linear_attention"])
        with self.assertRaisesRegex(ValueError, "Unsupported layer_types"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_missing_rope_parameters(self):
        config = _config(num_layers=1, layer_types=["full_attention"])
        config.rope_parameters = {"sliding_attention": dict(_SLIDING)}
        with self.assertRaisesRegex(ValueError, "Missing rope_parameters"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_missing_sliding_window(self):
        config = _config(
            num_layers=1, layer_types=["sliding_attention"], sliding_window=None
        )
        with self.assertRaisesRegex(ValueError, "Missing config.sliding_window"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_mismatched_mlp_layer_types_length(self):
        config = _config(num_layers=2, mlp_layer_types=["dense"])
        with self.assertRaisesRegex(ValueError, "len\\(mlp_layer_types\\)"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_unsupported_mlp_layer_type(self):
        config = _config(num_layers=1, mlp_layer_types=["grouped"])
        with self.assertRaisesRegex(ValueError, "Unsupported mlp_layer_types"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_non_positive_num_experts_for_sparse_mlp(self):
        config = _config(num_layers=1, mlp_layer_types=["sparse"], num_experts=0)
        with self.assertRaisesRegex(ValueError, "num_experts <= 0"):
            MellumDecoderLayer(config, layer_id=0)

    def test_rejects_negative_num_experts_for_sparse_mlp(self):
        config = _config(num_layers=1, mlp_layer_types=["sparse"], num_experts=-1)
        with self.assertRaisesRegex(ValueError, "num_experts <= 0"):
            MellumDecoderLayer(config, layer_id=0)


class TestMellumCpuForward(_MellumRuntimeTest):
    def _batch(self, input_ids):
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            input_ids=input_ids,
            residual_stream=None,
            can_run_tbo=False,
            tbo_split_seq_index=None,
        )

    def _zero_params(self, module):
        with torch.no_grad():
            for name, param in module.named_parameters():
                if not param.is_floating_point():
                    continue
                if "norm" in name:
                    param.fill_(1)
                else:
                    param.zero_()

    def test_decoder_layer_and_model_forward_on_cpu(self):
        from sglang.srt.layers.layer_boundary import layer_stack
        from sglang.srt.layers.layer_boundary.residual import batch as residual_batch

        config = _config(
            num_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            mlp_layer_types=["dense", "dense"],
            max_position_embeddings=448,
        )
        # append_stages binds only inside an open layer stack.
        with layer_stack():
            layer = MellumDecoderLayer(config, layer_id=0)
        self._zero_params(layer)
        captured = []

        def capture_attn(positions, hidden_states, forward_batch):
            captured.append((positions.detach().clone(), hidden_states.shape))
            return hidden_states

        layer.self_attn.forward = capture_attn
        tokens = torch.tensor([1, 2], dtype=torch.long)
        hidden = torch.randn(2, config.hidden_size)
        positions = torch.arange(2)
        batch = self._batch(tokens)
        with torch.no_grad():
            residual_batch.start(batch)
            output = layer(positions, hidden, batch)
        self.assertEqual(output.shape, hidden.shape)
        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.equal(captured[0][0], positions))

        pp_group = SimpleNamespace(
            is_first_rank=True,
            is_last_rank=True,
            rank_in_group=0,
            world_size=1,
        )
        with get_parallel().override(pp_group=pp_group):
            model = MellumForCausalLM(config)
        self._zero_params(model)
        attn_calls = []

        def capture_model_attn(positions, hidden_states, forward_batch):
            attn_calls.append(hidden_states.shape)
            return hidden_states

        for decoder in model.model.layers:
            decoder.self_attn.forward = capture_model_attn
        seen = {}

        def capture_logits(
            input_ids,
            hidden_states,
            lm_head,
            forward_batch,
            aux_hidden_states=None,
        ):
            seen["hidden"] = hidden_states.detach().clone()
            return hidden_states

        model.logits_processor.forward = capture_logits
        model_batch = self._batch(tokens)
        with torch.no_grad():
            result = model(
                tokens,
                positions,
                model_batch,
                input_embeds=torch.randn(2, config.hidden_size),
            )
        self.assertEqual(len(attn_calls), config.num_hidden_layers)
        self.assertEqual(seen["hidden"].shape, (2, config.hidden_size))
        self.assertEqual(result.shape, seen["hidden"].shape)
        self.assertTrue(torch.equal(result, seen["hidden"]))


if __name__ == "__main__":
    unittest.main()
