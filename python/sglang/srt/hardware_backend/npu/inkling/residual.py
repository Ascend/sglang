"""Single-rank Inkling residual fusion.

The CUDA kernel writes ``residual' = out + residual`` in bf16 (or the working
dtype), then re-reads that rounded residual for
``norm = residual' * rsqrt(mean(square) + eps) * gamma``.
Multi-rank multicast all-reduce is not reproduced here.
"""

from __future__ import annotations

import torch
from sglang.srt.hardware_backend.npu.inkling.sconv import (
    causal_conv1d,
    update_sconv_cache,
)


def fused_add_rmsnorm(
    contribution: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(residual', norm)`` using the fused tail's two-pass rounding."""
    updated = (contribution.float() + residual.float()).to(dtype=residual.dtype)
    residual.copy_(updated)
    reread = residual.float()
    variance = reread.pow(2).mean(dim=-1, keepdim=True)
    norm = (reread * torch.rsqrt(variance + eps) * gamma.float()).to(
        dtype=residual.dtype
    )
    return residual, norm


def npu_ar_scattered_sconv(
    in_buffer: torch.Tensor,
    sconv_cache: torch.Tensor,
    safe_idx: torch.Tensor,
    cache_mask: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu: torch.Tensor,
    si: torch.Tensor,
    weight: torch.Tensor,
    *,
    activation: str | None,
    use_residual: bool,
    world_size: int,
    out_local: torch.Tensor | None,
    norm_gamma: torch.Tensor | None,
    norm_residual: torch.Tensor | None,
    norm_out: torch.Tensor | None,
    norm_eps: float,
    full_update: bool,
    cache_col0: int,
) -> torch.Tensor:
    """Local ShortConv plus optional fused add+RMSNorm.

    ``world_size`` must be 1. A sharded weight (column count other than the
    hidden width, or ``cache_col0 != 0``) is refused so a partial reduce is
    not reported as a full result.
    """
    if world_size != 1:
        raise NotImplementedError(
            "Inkling NPU residual fusion fallback supports world_size=1 only; "
            "multi-rank multicast all-reduce is unchanged on CUDA."
        )
    if cache_col0 != 0 or (not full_update and weight.shape[0] != in_buffer.shape[1]):
        raise NotImplementedError(
            "Inkling NPU residual fusion fallback requires a full-width weight "
            "on one rank."
        )
    if weight.shape[0] != in_buffer.shape[1]:
        raise NotImplementedError(
            "Inkling NPU residual fusion fallback requires weight rows to match "
            "the hidden width."
        )
    conv = causal_conv1d(
        in_buffer,
        weight,
        sconv_cache,
        cache_mask,
        safe_idx,
        cu,
        si,
        activation=activation,
        use_residual=use_residual,
        is_decode=False,
    )
    update_sconv_cache(
        in_buffer,
        sconv_cache,
        cache_indices,
        has_initial_state,
        cu.to(dtype=torch.int32),
    )
    if out_local is not None and out_local.numel() == conv.numel():
        out_local.view_as(conv).copy_(conv)
    if norm_gamma is not None:
        if norm_residual is None or norm_out is None:
            raise ValueError("fused residual norm requires residual and norm_out")
        _residual, norm = fused_add_rmsnorm(conv, norm_residual, norm_gamma, norm_eps)
        norm_out.copy_(norm)
    return conv
