"""Non-CUDA reference paths for Hy4-Flash.

CUDA Triton kernels remain the vendor path. The functions here implement the
published window, expand, and logit contracts in PyTorch, plus the eager iHC
post already used by ``HYV4HCLayer.post``. They also record an arithmetic
memory plan for 8x Ascend 910B3.

Nothing in this module is a measured NPU latency, throughput, or accuracy.
The IndexPool group keys produced by ``mean_group_keys_reference`` are the
mean of raw token keys. They are not the gated FP8 pool written by the CUDA
kernels. Identity page tables return logical token ids; physical KV slots
require a real page table.
"""

from __future__ import annotations

import torch

RATIO = 4
_IHC_FUSE_MAX_TOKENS = 64


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def vendor_cuda(tensor: torch.Tensor) -> bool:
    """True only for CUDA tensors. NPU and CPU stay on the reference path."""
    return bool(tensor.is_cuda)


def hy4_flash_vs_hy4() -> dict[str, str]:
    """Public architecture delta. Hy4-Flash keeps Hy4's iHC, gated MLA and sinks."""
    return {
        "kept_from_hy4": "iHC residual streams, gated MLA, learnable attention sinks",
        "sliding_window": "sliding-window layers use 64 heads and a causal window of 512",
        "index_pool": (
            "DSA layers use a coarse IndexPool: one pooled key per "
            f"{RATIO} tokens, then the query's own group"
        ),
        "engram": "Engram n-gram tables add into the residual of selected layers",
        "moe": "routed experts run on a latent; a shared expert sees the full hidden",
        "not_deepseek_kpool": (
            "Hy4-Flash compress_ratio is not DeepSeek index_kpool. "
            "AscendDSAAttnBackend applies only when the checkpoint sets index_kpool > 1"
        ),
    }


def ascend_attention_backend_for_hy4_flash(index_kpool: int) -> str:
    """Which Ascend attention backend the current registry rule selects.

    ``get_dsa_index_kpool`` reads ``index_kpool`` and defaults to 1. Mapping
    ``compressed_indexer_compress_ratio`` onto that field would send Hy4-Flash
    through the DeepSeek KPool backend. This helper refuses that alias.
    """
    if index_kpool > 1:
        return "ascend-dsa"
    return "ascend"


def ascend_910b3_fp8_plan(
    checkpoint_gib: float = 220.0,
    devices: int = 8,
    device_gib: float = 64.0,
) -> dict[str, float | int | bool | None]:
    """Arithmetic headroom for a tensor-parallel checkpoint. Not a benchmark."""
    if devices < 1 or device_gib <= 0 or checkpoint_gib < 0:
        raise ValueError("devices, device_gib and checkpoint_gib must be positive")
    per_device = checkpoint_gib / devices
    headroom = device_gib - per_device
    return {
        "devices": devices,
        "device_gib": device_gib,
        "checkpoint_gib": checkpoint_gib,
        "weight_gib_per_device_tp": per_device,
        "headroom_gib_per_device": headroom,
        "fits_weights": headroom > 0,
        "measured_throughput": None,
        "measured_accuracy": None,
    }


def topk_torch(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k values and indices. ``k`` larger than the row returns every column."""
    columns = logits.shape[1]
    if k <= 0:
        empty_v = logits.new_zeros((logits.shape[0], 0))
        empty_i = torch.zeros(
            (logits.shape[0], 0), dtype=torch.int64, device=logits.device
        )
        return empty_v, empty_i
    if columns <= k:
        idx = torch.arange(columns, device=logits.device)
        return logits, idx.expand(logits.shape[0], -1).contiguous()
    values, indices = torch.topk(logits, k, dim=-1)
    return values, indices


def identity_pages(batch: int, n_tokens: int, device: torch.device) -> torch.Tensor:
    """Page table where physical slot equals the logical token id."""
    n_pages = max(cdiv(max(n_tokens, 1), 64), 1)
    pages = torch.arange(n_pages, device=device, dtype=torch.int32)
    return pages.expand(batch, n_pages).contiguous()


def _slots(
    token: torch.Tensor,
    batch_index: torch.Tensor,
    pages: torch.Tensor | None,
    ragged_offsets: torch.Tensor | None,
) -> torch.Tensor:
    if ragged_offsets is not None:
        return ragged_offsets.to(torch.int64) + token
    assert pages is not None
    page_col = torch.clamp(token // 64, max=pages.shape[1] - 1)
    page = pages[batch_index, page_col].to(torch.int64)
    return page * 64 + token % 64


def window_indices_torch(
    positions: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    ragged_offsets: torch.Tensor | None,
    window: int,
    topk: int,
) -> torch.Tensor:
    """Causal window packed at the front of each row, then -1.

    Matches ``hy4_flash_indexpool.window_indices``: the first valid token is
    ``max(pos - window + 1, 0)`` and a token is kept while ``tok <= pos``.
    """
    if window > topk:
        raise AssertionError(f"window {window} exceeds topk {topk}")
    rows = int(positions.shape[0])
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    pos = positions.to(torch.int64)
    cols = torch.arange(topk, device=positions.device)
    first = torch.clamp(pos - window + 1, min=0)
    tok = first.unsqueeze(1) + cols.unsqueeze(0)
    valid = (pos.unsqueeze(1) >= 0) & (tok <= pos.unsqueeze(1))
    batch = row_to_batch.to(torch.int64).unsqueeze(1).expand_as(tok)
    if ragged_offsets is None:
        slot = _slots(tok, batch, pages, None)
    else:
        slot = ragged_offsets.to(torch.int64).unsqueeze(1) + tok
    filled = torch.where(valid, slot, torch.full_like(slot, -1))
    out.copy_(filled.to(torch.int32))
    return out


def expand_extend_positions(
    seq_lens: torch.Tensor, extend_lens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token positions ``[start, end)`` and the owning request."""
    positions: list[int] = []
    owners: list[int] = []
    ends = seq_lens.to(torch.int64).tolist()
    widths = extend_lens.to(torch.int64).tolist()
    for batch, (end, width) in enumerate(zip(ends, widths)):
        start = int(end) - int(width)
        for token in range(start, int(end)):
            positions.append(token)
            owners.append(batch)
    device = seq_lens.device
    if not positions:
        return (
            torch.zeros(0, dtype=torch.int64, device=device),
            torch.zeros(0, dtype=torch.int64, device=device),
        )
    return (
        torch.tensor(positions, dtype=torch.int64, device=device),
        torch.tensor(owners, dtype=torch.int64, device=device),
    )


def sliding_window_indices(
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor | None,
    *,
    decode: bool,
    window: int,
    topk: int,
) -> torch.Tensor:
    """Window indices under an identity page table (logical token ids)."""
    seq_lens = seq_lens.to(torch.int64)
    if decode:
        positions = seq_lens - 1
        row_to_batch = torch.arange(positions.shape[0], device=positions.device)
        n_tokens = int(seq_lens.max().item()) if seq_lens.numel() else 1
        batch = int(seq_lens.shape[0])
    else:
        if extend_seq_lens is None:
            raise ValueError("extend mode needs extend_seq_lens")
        positions, row_to_batch = expand_extend_positions(seq_lens, extend_seq_lens)
        n_tokens = int(seq_lens.max().item()) if seq_lens.numel() else 1
        batch = int(seq_lens.shape[0])
    pages = identity_pages(max(batch, 1), n_tokens, seq_lens.device)
    return window_indices_torch(positions, pages, row_to_batch, None, window, topk)


def indexpool_logits_torch(
    query: torch.Tensor,
    weights: torch.Tensor,
    keys: torch.Tensor,
    scales: torch.Tensor,
    positions: torch.Tensor,
    ratio: int = RATIO,
) -> torch.Tensor:
    """Group logits. Columns at or past the query's own group are -inf.

    ``query`` is ``[R, H, D]``, ``weights`` is ``[R, H]``, ``keys`` is
    ``[G, D]`` and ``scales`` is ``[G]``. The score of a visible group is
    ``sum_h relu(q · k) * weight * scale``.
    """
    rows = query.shape[0]
    groups = keys.shape[0]
    if rows == 0 or groups == 0:
        return query.new_zeros((rows, groups), dtype=torch.float32)
    dots = torch.einsum("rhd,gd->rhg", query.float(), keys.float())
    scored = torch.clamp(dots, min=0) * weights.float().unsqueeze(-1)
    logits = scored.sum(dim=1) * scales.float().unsqueeze(0)
    pos = positions.to(torch.int64)
    upper = torch.where(pos >= 0, pos // ratio, torch.zeros_like(pos))
    group_ids = torch.arange(groups, device=query.device)
    return logits.masked_fill(
        group_ids.unsqueeze(0) >= upper.unsqueeze(1), float("-inf")
    )


def indexpool_expand_torch(
    picked: torch.Tensor,
    values: torch.Tensor,
    positions: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    ragged_offsets: torch.Tensor | None,
    topk: int,
    ratio: int = RATIO,
) -> torch.Tensor:
    """Pack tokens of the valid picked groups, then the query's own group."""
    rows = int(positions.shape[0])
    out = torch.full((rows, topk), -1, dtype=torch.int32, device=positions.device)
    if rows == 0:
        return out
    k = int(picked.shape[1])
    if (k + 1) * ratio > topk:
        raise AssertionError(f"{k} picked groups and the tail exceed topk {topk}")
    pos = positions.to(torch.int64)
    upper = torch.where(pos >= 0, pos // ratio, torch.zeros_like(pos))
    group = picked.to(torch.int64)
    valid = (values > float("-inf")) & (group >= 0) & (group < upper.unsqueeze(1))
    order = valid.to(torch.int64).cumsum(dim=1) - 1
    n_hist = valid.sum(dim=1)
    if valid.any():
        row_ids = (
            torch.arange(rows, device=positions.device).unsqueeze(1).expand(rows, k)
        )
        row_ids = row_ids[valid]
        dst = order[valid]
        chosen = group[valid]
        batch = row_to_batch.to(torch.int64)[row_ids]
        for offset in range(ratio):
            tok = chosen * ratio + offset
            col = dst * ratio + offset
            if ragged_offsets is None:
                slot = _slots(tok, batch, pages, None)
            else:
                slot = ragged_offsets.to(torch.int64)[row_ids] + tok
            out[row_ids, col] = slot.to(torch.int32)
    offsets = torch.arange(ratio, device=positions.device)
    tok = upper.unsqueeze(1) * ratio + offsets.unsqueeze(0)
    col = n_hist.unsqueeze(1) * ratio + offsets.unsqueeze(0)
    live = (pos.unsqueeze(1) >= 0) & (tok <= pos.unsqueeze(1)) & (col < topk)
    if live.any():
        row_ids = (
            torch.arange(rows, device=positions.device).unsqueeze(1).expand(rows, ratio)
        )
        batch = row_to_batch.to(torch.int64)[row_ids]
        if ragged_offsets is None:
            slot = _slots(tok, batch, pages, None)
        else:
            slot = ragged_offsets.to(torch.int64).unsqueeze(1) + tok
        out[row_ids[live], col[live]] = slot[live].to(torch.int32)
    return out


def mean_group_keys_reference(
    token_keys: torch.Tensor, ratio: int = RATIO
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of each complete group. Not the gated FP8 IndexPool."""
    tokens, dim = token_keys.shape
    groups = tokens // ratio
    if groups == 0:
        return (
            token_keys.new_zeros((0, dim)),
            token_keys.new_zeros((0,), dtype=torch.float32),
        )
    pooled = token_keys[: groups * ratio].reshape(groups, ratio, dim).mean(dim=1)
    scales = torch.ones(groups, dtype=torch.float32, device=token_keys.device)
    return pooled, scales


def select_index_groups(
    query: torch.Tensor,
    weights: torch.Tensor,
    group_keys: torch.Tensor,
    group_scales: torch.Tensor,
    positions: torch.Tensor,
    pages: torch.Tensor,
    row_to_batch: torch.Tensor,
    *,
    ratio: int = RATIO,
    group_budget: int,
    index_topk: int,
    ragged_offsets: torch.Tensor | None = None,
) -> torch.Tensor:
    """Torch top-k over reference logits, expanded with the IndexPool contract."""
    logits = indexpool_logits_torch(
        query, weights, group_keys, group_scales, positions, ratio
    )
    count = min(group_budget, int(logits.shape[1]))
    values, picked = topk_torch(logits, count)
    return indexpool_expand_torch(
        picked,
        values,
        positions,
        pages,
        row_to_batch,
        ragged_offsets,
        index_topk,
        ratio,
    )


def ihc_post_torch(
    output: torch.Tensor, residual: torch.Tensor, post: torch.Tensor
) -> torch.Tensor:
    """Eager iHC post: ``post * output + residual`` in fp32, cast back.

    Same formula as ``HYV4HCLayer.post`` when the fused CUDA kernel is off.
    ``output`` is ``[T, hidden]``, ``residual`` is ``[T, hc, hidden]``,
    ``post`` is ``[T, hc]``.
    """
    mixed = post.float().unsqueeze(-1) * output.float().unsqueeze(1)
    return (mixed + residual.float()).to(dtype=output.dtype)


def ihc_defers_out_norm_on_cuda(num_tokens: int) -> bool:
    """CUDA fused post-pre folds the output norm only below 64 tokens."""
    return num_tokens < _IHC_FUSE_MAX_TOKENS
