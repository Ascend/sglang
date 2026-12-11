# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0

"""Ascend NPU contract for the dense Jais 3 checkpoints.

Jais 3 dense models are K2 Horizon checkpoints and already load through
``sglang.srt.models.xllm``. This module does not add a second model class.
It records which public checkpoints this NPU change covers, and it keeps the
YaRN cos/sin cache in fp32 when that shared attention path runs on NPU.

No accuracy or speed number in this module was measured on an NPU.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Mapping, Optional, Sequence

import torch

from sglang.srt.environ import envs

_DENSE_SUPPORTED = (
    "IFM/Jais-3-0.9B",
    "IFM/Jais-3-3.7B",
    "IFM/Jais-3-7B",
    "IFM/Jais-3-32B",
)
_MOVA_BOUNDARY = "IFM/Jais-3-MoVA-36B-A4B"
_EXCLUDED_375B = "IFM/Jais-3-375B-A23B"
_KNOWN = _DENSE_SUPPORTED + (_MOVA_BOUNDARY, _EXCLUDED_375B)

# H100 cookbook uses FlashAttention-3. That backend is not the Ascend path.
_GPU_ONLY_ATTENTION_BACKENDS = frozenset(
    {"fa3", "fa4", "flashinfer", "trtllm_mha", "trtllm_mha_fp8"}
)

# BF16 weight footprint is about 2 bytes per parameter. 32B weights are about
# 64 GiB before KV cache, so one 64 GiB die is not a safe single-card target.
# This is a size estimate, not a measured NPU topology.
_SUGGESTED_TP = {
    "IFM/Jais-3-0.9B": 1,
    "IFM/Jais-3-3.7B": 1,
    "IFM/Jais-3-7B": 1,
    "IFM/Jais-3-32B": 2,
}


def _repo_id(model_path: str) -> str:
    text = model_path.strip().rstrip("/")
    if text in _KNOWN:
        return text
    for repo in _KNOWN:
        if text.endswith("/" + repo):
            return repo
    tail = text.split("/")[-1]
    for repo in _KNOWN:
        if tail == repo.split("/", 1)[-1]:
            return repo
    return ""


def classify_jais3_checkpoint(model_path: str) -> str:
    """Return the NPU scope for a public Jais 3 repository id or local dirname."""

    repo = _repo_id(model_path)
    if repo in _DENSE_SUPPORTED:
        return "dense_supported"
    if repo == _MOVA_BOUNDARY:
        return "mova_separate_boundary"
    if repo == _EXCLUDED_375B:
        return "excluded_375b"
    return "unknown"


def classify_jais3_config(config: Any) -> str:
    """Classify a loaded config without guessing a repository id.

    Dense Jais 3 checkpoints set MoE and MoVA widths to zero. MoVA-36B-A4B
    and 375B-A23B are outside the NPU claim of this change even when the
    shared xLLM loader can still construct them on GPU.
    """

    mova = getattr(config, "mova_num_experts", 0) or getattr(config, "num_values", 0)
    if isinstance(mova, int) and not isinstance(mova, bool) and mova > 0:
        return "mova_separate_boundary"
    experts = getattr(config, "num_experts", 0) or 0
    if isinstance(experts, int) and not isinstance(experts, bool) and experts > 0:
        return "moe_outside_dense_scope"
    return "dense"


def jais3_attention_variant(config: Any) -> str:
    """Name the attention variant the native xLLM path will execute."""

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    rope_head_dim = getattr(config, "rope_head_dim", head_dim)
    if rope_head_dim < head_dim:
        return "partial_rope"
    rope = getattr(config, "rope_scaling", None) or {}
    rope_type = rope.get("rope_type", rope.get("type", "unknown"))
    if rope_type == "yarn":
        return "full_head_yarn"
    return "full_head_" + str(rope_type)


def resolve_jais3_npu_attention_backend(requested: Optional[str]) -> str:
    """Accept only the Ascend attention backend for this NPU adaptation."""

    if requested in (None, "", "ascend"):
        return "ascend"
    if requested in _GPU_ONLY_ATTENTION_BACKENDS:
        raise ValueError(
            "Jais 3 on Ascend NPU does not use attention backend "
            f"{requested!r}. Pass --attention-backend ascend. "
            "The published H100 recipe's fa3 flag is GPU-only."
        )
    raise ValueError(
        "Jais 3 NPU adaptation only accepts attention backend 'ascend', "
        f"got {requested!r}."
    )


def suggested_jais3_npu_tp(model_path: str) -> int:
    """Tensor-parallel width from weight size, not from an NPU benchmark."""

    repo = _repo_id(model_path)
    if repo not in _SUGGESTED_TP:
        raise ValueError(
            "No NPU tensor-parallel suggestion for "
            f"{model_path!r}. Dense supported ids are {list(_DENSE_SUPPORTED)}."
        )
    return _SUGGESTED_TP[repo]


def jais3_npu_serve_command(model_path: str, *, tp: Optional[int] = None) -> str:
    """Build a serve command. It does not imply the command was run."""

    scope = classify_jais3_checkpoint(model_path)
    if scope != "dense_supported":
        raise ValueError(
            f"{model_path!r} is {scope}. This NPU command covers only "
            f"{list(_DENSE_SUPPORTED)}."
        )
    width = suggested_jais3_npu_tp(model_path) if tp is None else tp
    if width < 1:
        raise ValueError(f"tp must be positive, got {width}")
    resolve_jais3_npu_attention_backend("ascend")
    return "\n".join(
        [
            "sglang serve \\",
            f"  --model-path {model_path} \\",
            f"  --tp {width} \\",
            "  --dtype bfloat16 \\",
            "  --attention-backend ascend \\",
            "  --reasoning-parser k2_horizon \\",
            "  --host 0.0.0.0 \\",
            "  --port 30000",
        ]
    )


def _apply_rotary_in_fp32(x, cos, sin, is_neox_style):
    """Apply RoPE in fp32, then return the activation dtype.

    ``apply_rotary_emb`` casts cos/sin to ``x.dtype`` before the multiply.
    Feeding it fp32 activations keeps the YaRN cache precision, and the
    final cast restores the bf16 contract expected by attention and KV cache.
    """

    from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb

    out = apply_rotary_emb(x.float(), cos.float(), sin.float(), is_neox_style)
    return out.to(dtype=x.dtype)


def pin_xllm_npu_yarn_to_reference(rotary_emb: Any, *, on_npu: bool) -> bool:
    """Serve dense Jais 3 YaRN on NPU with the fp32 torch reference.

    ``RotaryEmbedding.forward_npu`` sends the common 2D bf16 path through
    ``npu_mrope``. This pin keeps the YaRN cache in fp32, computes the
    rotary multiply in fp32, and casts q/k back to their input dtype before
    attention. The fp32 env override has to be active while ``get_rope``
    builds the module.
    """

    if not on_npu:
        return False
    if type(rotary_emb).__name__ != "YaRNScalingRotaryEmbedding":
        return False
    cache = rotary_emb.cos_sin_cache
    if cache.dtype != torch.float32:
        rotary_emb.cos_sin_cache = cache.float()
    rotary_emb._apply_rotary_emb_wrapped = _apply_rotary_in_fp32
    rotary_emb.forward_npu = rotary_emb.forward_native
    return True


def xllm_npu_yarn_rope_context(
    rope_scaling: Optional[Mapping[str, Any]],
    *,
    on_npu: bool,
):
    """Keep YaRN cos/sin in fp32 on NPU.

    ``RotaryEmbedding`` stores the cache in the activation dtype on NPU unless
    ``SGLANG_ROPE_CACHE_FP32`` is set. Dense Jais 3 uses YaRN. A bf16 cache
    drops the frequencies the GPU path keeps in fp32, so the NPU xLLM
    attention path opts into the fp32 cache for YaRN only.
    """

    if not on_npu or not isinstance(rope_scaling, Mapping):
        return nullcontext()
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    if rope_type != "yarn":
        return nullcontext()
    return envs.SGLANG_ROPE_CACHE_FP32.override(True)


def supported_jais3_npu_checkpoints() -> Sequence[str]:
    return _DENSE_SUPPORTED
