"""Standalone Triton fused EPLB (static & dynamic) remap + padded-row weight zeroing + online count for NPU."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_eplb_static_map_zero_w_kernel(
        in_ids_ptr,
        in_w_ptr,
        map_ptr,
        num_valid_ptr,
        count_buf_ptr,
        out_ids_ptr,
        out_w_ptr,
        rows,
        num_phy_experts,
        topk: tl.constexpr,
        in_ids_stride,
        in_w_stride,
        HAS_VALID_PTR: tl.constexpr,
        HAS_COUNT_BUF: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        k = tl.arange(0, BLOCK_K)
        rmask = r < rows
        kmask = k < topk
        mask2d = rmask[:, None] & kmask[None, :]
        raw_id = tl.load(
            in_ids_ptr + r[:, None] * in_ids_stride + k[None, :],
            mask=mask2d,
            other=0,
        )
        raw_w = tl.load(
            in_w_ptr + r[:, None] * in_w_stride + k[None, :],
            mask=mask2d,
            other=0.0,
        )
        mapped_id = tl.load(map_ptr + raw_id, mask=mask2d, other=0).to(tl.int32)
        if HAS_VALID_PTR:
            n_valid = tl.load(num_valid_ptr)
            live = r < n_valid
            out_w = tl.where(live[:, None], raw_w.to(tl.float32), 0.0)
        else:
            live = rmask
            out_w = raw_w.to(tl.float32)
        tl.store(
            out_ids_ptr + r[:, None] * topk + k[None, :],
            mapped_id,
            mask=mask2d,
        )
        tl.store(
            out_w_ptr + r[:, None] * topk + k[None, :],
            out_w,
            mask=mask2d,
        )
        if HAS_COUNT_BUF:
            cnt_mask = (
                mask2d
                & live[:, None]
                & (mapped_id >= 0)
                & (mapped_id < num_phy_experts)
            )
            tl.atomic_add(count_buf_ptr + mapped_id, 1, mask=cnt_mask)

    @triton.jit
    def _fused_eplb_dynamic_map_zero_w_kernel(
        in_ids_ptr,
        in_w_ptr,
        all_phy_ptr,
        rep_cnt_ptr,
        num_valid_ptr,
        count_buf_ptr,
        out_ids_ptr,
        out_w_ptr,
        rows,
        all_phy_stride,
        rank_offset,
        num_phy_experts,
        topk: tl.constexpr,
        in_ids_stride,
        in_w_stride,
        HAS_VALID_PTR: tl.constexpr,
        HAS_COUNT_BUF: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        k = tl.arange(0, BLOCK_K)
        rmask = r < rows
        kmask = k < topk
        mask2d = rmask[:, None] & kmask[None, :]
        raw_id = tl.load(
            in_ids_ptr + r[:, None] * in_ids_stride + k[None, :],
            mask=mask2d,
            other=0,
        ).to(tl.int32)
        raw_w = tl.load(
            in_w_ptr + r[:, None] * in_w_stride + k[None, :],
            mask=mask2d,
            other=0.0,
        )
        n_rep = tl.load(rep_cnt_ptr + raw_id, mask=mask2d, other=1).to(tl.int32)
        n_rep = tl.maximum(n_rep, 1)
        # Deterministic per-row+rank round-robin spreads tokens uniformly across all replicas.
        slot = (r[:, None] + rank_offset) % n_rep
        mapped_id = tl.load(
            all_phy_ptr + raw_id * all_phy_stride + slot,
            mask=mask2d,
            other=0,
        ).to(tl.int32)
        if HAS_VALID_PTR:
            n_valid = tl.load(num_valid_ptr)
            live = r < n_valid
            out_w = tl.where(live[:, None], raw_w.to(tl.float32), 0.0)
        else:
            live = rmask
            out_w = raw_w.to(tl.float32)
        tl.store(
            out_ids_ptr + r[:, None] * topk + k[None, :],
            mapped_id,
            mask=mask2d,
        )
        tl.store(
            out_w_ptr + r[:, None] * topk + k[None, :],
            out_w,
            mask=mask2d,
        )
        if HAS_COUNT_BUF:
            cnt_mask = (
                mask2d
                & live[:, None]
                & (mapped_id >= 0)
                & (mapped_id < num_phy_experts)
            )
            tl.atomic_add(count_buf_ptr + mapped_id, 1, mask=cnt_mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _valid_count_buf(count_buf: Optional[torch.Tensor]) -> bool:
    return (
        count_buf is not None
        and count_buf.is_npu
        and count_buf.ndim == 1
        and count_buf.is_contiguous()
        and count_buf.dtype == torch.int32
    )


def try_fused_static_eplb_map_and_zero_weights(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    dispatch_map: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    count_buf: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fuse 1:1 EPLB logical->physical lookup + padded-row weight zeroing + optional count in 1 launch."""
    if (
        not _HAS_TRITON
        or not topk_ids.is_npu
        or not topk_weights.is_npu
        or not dispatch_map.is_npu
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.stride(1) != 1
        or topk_weights.stride(1) != 1
        or dispatch_map.ndim != 1
        or not dispatch_map.is_contiguous()
    ):
        return None
    if count_buf is not None and not _valid_count_buf(count_buf):
        return None
    rows, topk = topk_ids.shape
    if rows <= 0 or topk <= 0 or topk > 16:
        return None
    if num_token_non_padded is not None and (
        not num_token_non_padded.is_npu or num_token_non_padded.numel() != 1
    ):
        return None
    has_cnt = count_buf is not None
    out_ids = torch.empty((rows, topk), dtype=torch.int32, device=topk_ids.device)
    out_w = torch.empty((rows, topk), dtype=torch.float32, device=topk_weights.device)
    block_r = 8 if has_cnt else 32
    block_k = triton.next_power_of_2(topk)
    grid = (triton.cdiv(rows, block_r),)
    _fused_eplb_static_map_zero_w_kernel[grid](
        topk_ids,
        topk_weights,
        dispatch_map,
        num_token_non_padded if num_token_non_padded is not None else out_ids,
        count_buf if has_cnt else out_ids,
        out_ids,
        out_w,
        rows,
        count_buf.numel() if has_cnt else 0,
        topk=topk,
        in_ids_stride=topk_ids.stride(0),
        in_w_stride=topk_weights.stride(0),
        HAS_VALID_PTR=num_token_non_padded is not None,
        HAS_COUNT_BUF=has_cnt,
        BLOCK_R=block_r,
        BLOCK_K=block_k,
    )
    return out_ids, out_w


def try_fused_dynamic_eplb_map_and_zero_weights(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    all_physical_map: torch.Tensor,
    num_valid_replicas: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    rank_offset: int = 0,
    count_buf: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Fuse dynamic EPLB round-robin replica selection + padded-row weight zeroing + optional count in 1 launch."""
    if (
        not _HAS_TRITON
        or not topk_ids.is_npu
        or not topk_weights.is_npu
        or not all_physical_map.is_npu
        or not num_valid_replicas.is_npu
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.stride(1) != 1
        or topk_weights.stride(1) != 1
        or all_physical_map.ndim != 2
        or all_physical_map.stride(1) != 1
        or num_valid_replicas.ndim != 1
        or not num_valid_replicas.is_contiguous()
    ):
        return None
    if count_buf is not None and not _valid_count_buf(count_buf):
        return None
    rows, topk = topk_ids.shape
    if rows <= 0 or topk <= 0 or topk > 16:
        return None
    if num_token_non_padded is not None and (
        not num_token_non_padded.is_npu or num_token_non_padded.numel() != 1
    ):
        return None
    has_cnt = count_buf is not None
    out_ids = torch.empty((rows, topk), dtype=torch.int32, device=topk_ids.device)
    out_w = torch.empty((rows, topk), dtype=torch.float32, device=topk_weights.device)
    block_r = 8 if has_cnt else 32
    block_k = triton.next_power_of_2(topk)
    grid = (triton.cdiv(rows, block_r),)
    _fused_eplb_dynamic_map_zero_w_kernel[grid](
        topk_ids,
        topk_weights,
        all_physical_map,
        num_valid_replicas,
        num_token_non_padded if num_token_non_padded is not None else out_ids,
        count_buf if has_cnt else out_ids,
        out_ids,
        out_w,
        rows,
        all_physical_map.stride(0),
        int(rank_offset),
        count_buf.numel() if has_cnt else 0,
        topk=topk,
        in_ids_stride=topk_ids.stride(0),
        in_w_stride=topk_weights.stride(0),
        HAS_VALID_PTR=num_token_non_padded is not None,
        HAS_COUNT_BUF=has_cnt,
        BLOCK_R=block_r,
        BLOCK_K=block_k,
    )
    return out_ids, out_w
