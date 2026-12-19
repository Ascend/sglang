"""Opt-in GLM-5.3 Flash prefill policy. Never change the shared CP strategy."""

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_parallel,
    get_platform,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def _has_mxfp8(config) -> bool:
    # Scheduler and worker own separate configs. Do not reread per request.
    description = config._find_quant_modelslim_config() or {}
    return any(
        k.endswith(".weight") and v == "W8A8_MXFP8" for k, v in description.items()
    )


@lru_cache(maxsize=8)
def _soc(device_id: int) -> str:
    # Only queried after worker device binding, never while importing SGLang.
    return torch.npu.get_device_name(device_id)


def _target_config(config) -> bool:
    if (
        not get_platform().is_npu
        or get_device().device != "npu"
        or not envs.SGLANG_NPU_GLM53_ZS.get()
        or envs.SGLANG_CP_INTERLEAVE_BLOCK_SIZE.get() != 64
        or config is None
        or config.is_draft_model
        or config.hf_config.architectures != ["Glm5NextForConditionalGeneration"]
        or config.quantization != "modelslim"
        or config.dtype != torch.bfloat16
        or get_disagg().disaggregation_mode != "prefill"
    ):
        return False
    text = config.hf_text_config
    p = get_parallel()
    return (
        getattr(text, "model_type", None) == "glm5_next_text"
        and text.hidden_size == 4096
        and text.num_hidden_layers == 45
        and "mrope_section" not in (getattr(text, "rope_scaling", None) or {})
        and p.nnodes == 1
        and p.enable_prefill_cp
        and p.cp_strategy == "interleave"
        and p.cp_kv_layout is None
        and p.enable_cp_tp_group_sharing
        and p.tp_size == p.attn_cp_size == p.moe_ep_size == 8
        and p.pp_size == p.attn_dp_size == p.attn_tp_size == p.attn_dcp_size == 1
        and not get_lora().enable_lora
        and not get_lora().lora_paths
        and not get_exec().features.enable_return_indexer_topk
        and not get_memory().enable_hierarchical_cache
    )


def is_zs_target(config) -> bool:
    return (
        _target_config(config)
        and _soc(get_device().gpu_id) in ("Ascend950DT_9572", "Ascend950DT_9582")
        and _has_mxfp8(config)
    )


def enable_zs_backend(config) -> bool:
    """Called once by the target DSA backend in the opted-in TP8 worker group."""
    if not _target_config(config):
        logger.info("GLM-5.3 ZS disabled for this model or parallel configuration")
        return False
    p = get_parallel()
    # The master opt-in is set by the common single-node launcher. Validate
    # worker-local properties before any rank can take the extra collectives.
    settings = (
        is_zs_target(config),
        _soc(get_device().gpu_id),
        envs.SGLANG_NPU_KPOOL_CP_SCRATCH.get(),
        envs.SGLANG_NPU_KPOOL_FAST_PLAN.get(),
        envs.SGLANG_NPU_HYBRID_TAIL_TOKENS.get(),
        envs.SGLANG_ASCEND_FLASH_KDA.get(),
        envs.SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS.get(),
    )
    if any(peer != settings for peer in p.tp_group.all_gather_object(settings)):
        raise RuntimeError("Inconsistent GLM-5.3 ZS configuration across TP ranks")
    logger.info("GLM-5.3 ZS target enabled=%s soc=%s scratch=%s", *settings[:3])
    return settings[0]


def report_kda_layout(model) -> None:
    """Inspect loaded weights once per worker, without copying tensor data."""
    layers = [
        m for m in model.modules() if type(m).__name__ == "Glm5NextLinearAttention"
    ]
    fused = [m for m in layers if m.do_fuse_qkvbfg]
    bf16 = sum(
        m.fused_qkvbfg_a_proj.weight.dtype == torch.bfloat16
        and m.fused_fg_b_proj.weight.dtype == torch.bfloat16
        for m in fused
    )
    logger.info(
        "ZS KDA layout layers=%d fused=%d bf16=%d widths=%s",
        len(layers),
        len(fused),
        bf16,
        sorted({sum(m.split_sizes) for m in fused}),
    )


def tail_checkpoint(batch, req, grid: int) -> int | None:
    """Hint an intermediate checkpoint. The scheduler still checks its grid."""
    if (
        envs.SGLANG_NPU_HYBRID_TAIL_TOKENS.get() != 13312
        or len(req.origin_input_ids) != 131072
        or grid != 512
        or req.prefix_len % grid
        or req.extend_end >= len(req.origin_input_ids)
        or req.cached_tokens
        or req.retracted_stain
        or req.skip_radix_cache_insert
        or req.output_ids
        or req.bidir_prefix_len >= 0
        or req.session is not None
        or req.input_embeds is not None
        or req.positional_embed_overrides is not None
        or req.multimodal_inputs is not None
        or req.mamba_branching_seqlen is not None
        or not is_zs_target(batch.model_config)
        or get_exec().mamba.hybrid_cache_checkpoints_level != 3
        or not batch.tree_cache.supports_prefix_sharing()
        or not batch.tree_cache.supports_mamba()
        or batch.tree_cache.is_swa_enabled
    ):
        return None
    boundary = 131072 - 13312
    if not req.prefix_len < boundary < req.extend_end:
        return None
    if get_parallel().tp_rank == 0:
        logger.info(
            "Hybrid tail hint rid=%s checkpoint=%d extend_end=%d",
            req.rid,
            boundary,
            req.extend_end,
        )
    return boundary
