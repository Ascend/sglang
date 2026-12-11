# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0

"""CPU contracts for the Jais 3 Ascend NPU adaptation.

No test in this file talks to an NPU or records an accuracy number.
"""

import inspect

import pytest
import torch

from sglang.srt.configs.k2_horizon import K2HorizonConfig
from sglang.srt.environ import envs
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.models.jais3_npu import (
    classify_jais3_checkpoint,
    classify_jais3_config,
    jais3_attention_variant,
    jais3_npu_serve_command,
    pin_xllm_npu_yarn_to_reference,
    resolve_jais3_npu_attention_backend,
    suggested_jais3_npu_tp,
    xllm_npu_yarn_rope_context,
)
from sglang.srt.models.xllm import (
    XllmAttention,
    _normalize_k2_horizon_config,
    _xllm_stacked_params_mapping,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_npu_ci(est_time=15, suite="extra-a-test-npu")


def _dense_jais_config() -> K2HorizonConfig:
    """Shape taken from the public Jais-3-0.9B serving recipe.

    Published fields: K2HorizonForCausalLM, 28 layers, 32 query heads,
    8 KV heads, head dim 64, 8192 original positions, 131072 context.
    ``hidden_size`` is ``32 * 64``. ``mlp_only_layers`` covers every layer
    because the native dense loader requires that.
    """

    config = K2HorizonConfig.from_dict(
        {
            "architectures": ["K2HorizonForCausalLM"],
            "model_type": "k2_horizon",
            "hidden_size": 2048,
            "num_hidden_layers": 28,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "num_experts": 0,
            "num_experts_per_tok": 0,
            "num_shared_experts": 0,
            "mova_num_experts": 0,
            "mova_num_experts_per_tok": 0,
            "query_key_norm": False,
            "mlp_only_layers": list(range(28)),
            "max_position_embeddings": 131072,
            "rope_parameters": {
                "rope_type": "yarn",
                "factor": 16,
                "original_max_position_embeddings": 8192,
                "rope_theta": 1_000_000.0,
                "truncate": True,
            },
        }
    )
    _normalize_k2_horizon_config(config)
    return config


def test_dense_jais_checkpoint_ids_are_in_scope():
    for repo in (
        "IFM/Jais-3-0.9B",
        "IFM/Jais-3-3.7B",
        "IFM/Jais-3-7B",
        "IFM/Jais-3-32B",
        "/weights/IFM/Jais-3-7B",
    ):
        assert classify_jais3_checkpoint(repo) == "dense_supported"


def test_mova_and_375b_stay_outside_the_npu_claim():
    assert (
        classify_jais3_checkpoint("IFM/Jais-3-MoVA-36B-A4B") == "mova_separate_boundary"
    )
    assert classify_jais3_checkpoint("IFM/Jais-3-375B-A23B") == "excluded_375b"
    assert classify_jais3_checkpoint("org/not-jais") == "unknown"


def test_dense_jais_schema_maps_weights_and_full_head_yarn():
    config = _dense_jais_config()

    assert classify_jais3_config(config) == "dense"
    assert config.num_values == 0
    assert config.num_experts == 0
    assert config._sglang_xllm_checkpoint_format == "k2_horizon_hf"
    assert config.rope_scaling["rope_type"] == "yarn"
    assert config.rope_scaling["factor"] == 16
    assert jais3_attention_variant(config) == "full_head_yarn"

    mapping = _xllm_stacked_params_mapping(config)
    assert (".qkv_proj", ".q_proj", "q") in mapping
    assert (".qkv_proj", ".k_proj", "k") in mapping
    assert (".qkv_proj", ".v_proj", "v") in mapping
    assert (".gate_up_proj", ".gate_proj", 0) in mapping
    assert (".gate_up_proj", ".up_proj", 1) in mapping
    assert all("v_experts" not in packed for packed, _src, _shard in mapping)


def test_mova_and_moe_configs_are_separate_boundaries():
    mova = K2HorizonConfig.from_dict(
        {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "mova_num_experts": 4,
            "num_experts": 8,
        }
    )
    moe = K2HorizonConfig.from_dict(
        {
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_experts": 64,
            "mova_num_experts": 0,
        }
    )
    partial = K2HorizonConfig.from_dict(
        {
            "hidden_size": 32,
            "num_attention_heads": 2,
            "head_dim": 16,
            "rope_head_dim": 8,
            "rope_scaling": {"rope_type": "yarn"},
        }
    )

    assert classify_jais3_config(mova) == "mova_separate_boundary"
    assert classify_jais3_config(moe) == "moe_outside_dense_scope"
    assert jais3_attention_variant(partial) == "partial_rope"


def test_npu_attention_backend_rejects_the_h100_fa3_recipe():
    assert resolve_jais3_npu_attention_backend(None) == "ascend"
    assert resolve_jais3_npu_attention_backend("ascend") == "ascend"
    with pytest.raises(ValueError, match="fa3"):
        resolve_jais3_npu_attention_backend("fa3")
    with pytest.raises(ValueError, match="only accepts"):
        resolve_jais3_npu_attention_backend("triton")


def test_serve_command_covers_dense_checkpoints_and_refuses_the_rest():
    assert suggested_jais3_npu_tp("IFM/Jais-3-0.9B") == 1
    assert suggested_jais3_npu_tp("IFM/Jais-3-32B") == 2
    command = jais3_npu_serve_command("IFM/Jais-3-7B")
    assert "--model-path IFM/Jais-3-7B" in command
    assert "--attention-backend ascend" in command
    assert "--dtype bfloat16" in command
    assert "fa3" not in command
    with pytest.raises(ValueError, match="excluded_375b"):
        jais3_npu_serve_command("IFM/Jais-3-375B-A23B")
    with pytest.raises(ValueError, match="mova_separate_boundary"):
        jais3_npu_serve_command("IFM/Jais-3-MoVA-36B-A4B")


def test_npu_yarn_context_keeps_rope_cache_fp32_and_restores_the_flag():
    before = envs.SGLANG_ROPE_CACHE_FP32.get()
    yarn = {"rope_type": "yarn", "factor": 2.0}
    with xllm_npu_yarn_rope_context(yarn, on_npu=False):
        assert envs.SGLANG_ROPE_CACHE_FP32.get() is before
    with xllm_npu_yarn_rope_context({"rope_type": "default"}, on_npu=True):
        assert envs.SGLANG_ROPE_CACHE_FP32.get() is before
    with xllm_npu_yarn_rope_context(yarn, on_npu=True):
        assert envs.SGLANG_ROPE_CACHE_FP32.get() is True
    assert envs.SGLANG_ROPE_CACHE_FP32.get() is before


def test_yarn_rope_cache_dtype_follows_the_npu_fp32_override():
    scaling = {
        "rope_type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 8,
        "beta_fast": 4,
        "beta_slow": 1,
        "truncate": True,
    }
    with xllm_npu_yarn_rope_context(scaling, on_npu=True):
        npu_emb = get_rope(
            head_size=8,
            rotary_dim=8,
            max_position=16,
            base=10000,
            rope_scaling=scaling,
            dtype=torch.bfloat16,
        )
    assert npu_emb.cos_sin_cache.dtype == torch.float32

    cpu_scaling = dict(scaling, factor=4.0)
    with envs.SGLANG_ROPE_CACHE_FP32.override(False):
        cpu_emb = get_rope(
            head_size=8,
            rotary_dim=8,
            max_position=32,
            base=10000,
            rope_scaling=cpu_scaling,
            dtype=torch.bfloat16,
        )
    assert cpu_emb.cos_sin_cache.dtype == torch.bfloat16


def test_pin_routes_npu_yarn_forward_to_the_torch_reference():
    scaling = {
        "rope_type": "yarn",
        "factor": 3.0,
        "original_max_position_embeddings": 8,
        "beta_fast": 4,
        "beta_slow": 1,
        "truncate": True,
    }
    with xllm_npu_yarn_rope_context(scaling, on_npu=True):
        emb = get_rope(
            head_size=8,
            rotary_dim=8,
            max_position=24,
            base=10000,
            rope_scaling=scaling,
            dtype=torch.bfloat16,
        )
    assert emb.cos_sin_cache.dtype == torch.float32
    assert pin_xllm_npu_yarn_to_reference(emb, on_npu=False) is False
    assert pin_xllm_npu_yarn_to_reference(emb, on_npu=True) is True
    assert emb.forward_npu.__func__ is emb.forward_native.__func__

    query = torch.randn(4, 8, dtype=torch.bfloat16)
    key = torch.randn(4, 8, dtype=torch.bfloat16)
    positions = torch.arange(4)
    query_out, key_out = emb.forward_npu(positions, query, key)
    assert query_out.dtype == torch.bfloat16
    assert key_out.dtype == torch.bfloat16
    assert query_out.shape == query.shape
    assert key_out.shape == key.shape
    assert torch.isfinite(query_out.float()).all()
    assert torch.isfinite(key_out.float()).all()
    # fp32 YaRN math must move the activation; a no-op pin would not.
    assert not torch.equal(query_out, query)

    plain = get_rope(head_size=8, rotary_dim=8, max_position=8, base=10000)
    assert pin_xllm_npu_yarn_to_reference(plain, on_npu=True) is False


def test_xllm_attention_wires_the_npu_yarn_context():
    source = inspect.getsource(XllmAttention.__init__)
    assert "xllm_npu_yarn_rope_context" in source
    assert "pin_xllm_npu_yarn_to_reference" in source
    assert "is_npu()" in source
