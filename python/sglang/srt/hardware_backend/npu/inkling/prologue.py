"""Decomposed Inkling attention prologue for NPU.

Non-MXFP8 only. Q and K are per-head RMSNorm (head dim 128). K and V use the
ShortConv contracts. Intermediate conv-window saves and ``log_scaling_tau``
are refused instead of being guessed. MXFP8 stays on the CUDA kernel.
"""

from __future__ import annotations

import torch
from sglang.srt.hardware_backend.npu.inkling.sconv import (
    causal_conv1d,
    fused_causal_conv1d_update_decode,
    update_sconv_cache,
)

_HEAD = 128


def _refuse_unsupported(
    *,
    mxfp8_quant: bool,
    log_scaling_tau: torch.Tensor | None,
    label: str,
) -> None:
    if mxfp8_quant:
        raise NotImplementedError(
            f"Inkling NPU {label} does not implement MXFP8; keep the CUDA prologue."
        )
    if log_scaling_tau is not None:
        raise NotImplementedError(
            f"Inkling NPU {label} does not apply log_scaling_tau."
        )


def _split(
    qkvr: torch.Tensor, q_off: int, k_off: int, v_off: int, dq: int, dkv: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if dq % _HEAD != 0 or dkv % _HEAD != 0:
        raise ValueError(
            f"NPU prologue requires head dim {_HEAD}, got dq={dq} dkv={dkv}"
        )
    return (
        qkvr[:, q_off : q_off + dq],
        qkvr[:, k_off : k_off + dkv],
        qkvr[:, v_off : v_off + dkv],
    )


def head_rmsnorm(values: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-head RMSNorm. ``gamma`` has one value per channel."""
    tokens, channels = values.shape
    if channels % _HEAD != 0:
        raise ValueError(f"channels {channels} are not a multiple of {_HEAD}")
    if gamma.numel() != channels:
        raise ValueError(f"gamma numel {gamma.numel()} != channels {channels}")
    heads = values.float().view(tokens, channels // _HEAD, _HEAD)
    scale = torch.rsqrt(heads.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = heads * scale * gamma.float().view(1, channels // _HEAD, _HEAD)
    return normed.view(tokens, channels).to(dtype=values.dtype)


def _store(
    k_norm: torch.Tensor,
    v_conv: torch.Tensor,
    loc: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    dkv: int,
    do_store: bool,
) -> None:
    if not do_store:
        return
    k_flat = k_buf.view(-1, dkv)
    v_flat = v_buf.view(-1, dkv)
    k_flat[loc] = k_norm
    v_flat[loc] = v_conv


def prologue_decode(
    qkvr: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    cache_mask: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    eps: float,
    loc: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    q_off: int,
    k_off: int,
    v_off: int,
    dq: int,
    dkv: int,
    activation: str | None = None,
    use_residual: bool = True,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
    do_store: bool = True,
    mxfp8_quant: bool = False,
    log_scaling_tau: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Decode prologue. Returns ``(q_norm, k_norm, v_conv, None)``."""
    _refuse_unsupported(
        mxfp8_quant=mxfp8_quant,
        log_scaling_tau=log_scaling_tau,
        label="decode prologue",
    )
    q, k, v = _split(qkvr, q_off, k_off, v_off, dq, dkv)
    k_conv = fused_causal_conv1d_update_decode(
        k,
        k_weight,
        k_cache,
        cache_indices,
        cache_mask,
        activation=activation,
        use_residual=use_residual,
        track_mask=track_mask,
        track_indices=track_indices,
    )
    v_conv = fused_causal_conv1d_update_decode(
        v,
        v_weight,
        v_cache,
        cache_indices,
        cache_mask,
        activation=activation,
        use_residual=use_residual,
        track_mask=track_mask,
        track_indices=track_indices,
    )
    q_norm = head_rmsnorm(q, q_gamma, eps)
    k_norm = head_rmsnorm(k_conv, k_gamma, eps)
    _store(k_norm, v_conv, loc, k_buf, v_buf, dkv, do_store)
    return q_norm, k_norm, v_conv, None


def prologue_extend(
    qkvr: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    cache_mask: torch.Tensor,
    has_initial_state: torch.Tensor,
    cu: torch.Tensor,
    si: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    eps: float,
    loc: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    q_off: int,
    k_off: int,
    v_off: int,
    dq: int,
    dkv: int,
    activation: str | None = None,
    use_residual: bool = True,
    do_store: bool = True,
    mxfp8_quant: bool = False,
    do_cache_update: bool = True,
    log_scaling_tau: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Extend prologue over packed sequences in ``cu`` / ``si``."""
    _refuse_unsupported(
        mxfp8_quant=mxfp8_quant,
        log_scaling_tau=log_scaling_tau,
        label="extend prologue",
    )
    q, k, v = _split(qkvr, q_off, k_off, v_off, dq, dkv)
    k_conv = causal_conv1d(
        k,
        k_weight,
        k_cache,
        cache_mask,
        cache_indices,
        cu,
        si,
        activation=activation,
        use_residual=use_residual,
        is_decode=False,
    )
    v_conv = causal_conv1d(
        v,
        v_weight,
        v_cache,
        cache_mask,
        cache_indices,
        cu,
        si,
        activation=activation,
        use_residual=use_residual,
        is_decode=False,
    )
    if do_cache_update:
        qsl = cu.to(dtype=torch.int32)
        update_sconv_cache(k, k_cache, cache_indices, has_initial_state, qsl)
        update_sconv_cache(v, v_cache, cache_indices, has_initial_state, qsl)
    q_norm = head_rmsnorm(q, q_gamma, eps)
    k_norm = head_rmsnorm(k_conv, k_gamma, eps)
    _store(k_norm, v_conv, loc, k_buf, v_buf, dkv, do_store)
    return q_norm, k_norm, v_conv, None


def prologue_verify(
    qkvr: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    cache_mask: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
    k_inter: torch.Tensor,
    v_inter: torch.Tensor,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    eps: float,
    loc: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    q_off: int,
    k_off: int,
    v_off: int,
    dq: int,
    dkv: int,
    draft_token_num: int,
    activation: str | None = None,
    use_residual: bool = True,
    do_store: bool = True,
    mxfp8_quant: bool = False,
    log_scaling_tau: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
    """Target-verify prologue. Cache is read-only. Windows are not saved."""
    _refuse_unsupported(
        mxfp8_quant=mxfp8_quant,
        log_scaling_tau=log_scaling_tau,
        label="verify prologue",
    )
    if k_inter.numel() != 0 or v_inter.numel() != 0:
        raise NotImplementedError(
            "Inkling NPU verify prologue does not write intermediate conv windows; "
            "pass empty k_inter and v_inter."
        )
    if draft_token_num < 1:
        raise ValueError("draft_token_num must be positive")
    tokens = qkvr.shape[0]
    if tokens % draft_token_num != 0:
        raise ValueError(
            f"T={tokens} is not divisible by draft_token_num={draft_token_num}"
        )
    nseq = tokens // draft_token_num
    if cache_indices.shape[0] != nseq:
        raise ValueError(
            f"cache_indices length {cache_indices.shape[0]} != sequences {nseq}"
        )
    cu = torch.arange(
        0, tokens + 1, draft_token_num, device=qkvr.device, dtype=torch.int64
    )
    si = torch.arange(nseq, device=qkvr.device, dtype=torch.int32).repeat_interleave(
        draft_token_num
    )
    return prologue_extend(
        qkvr,
        k_cache,
        v_cache,
        cache_indices,
        cache_mask,
        torch.ones(nseq, dtype=torch.bool, device=qkvr.device),
        cu,
        si,
        k_weight,
        v_weight,
        q_gamma,
        k_gamma,
        eps,
        loc,
        k_buf,
        v_buf,
        q_off,
        k_off,
        v_off,
        dq,
        dkv,
        activation=activation,
        use_residual=use_residual,
        do_store=do_store,
        mxfp8_quant=False,
        do_cache_update=False,
        log_scaling_tau=None,
    )
