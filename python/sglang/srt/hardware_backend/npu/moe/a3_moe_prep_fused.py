"""Triton remap, padded weight zeroing and physical counts for dynamic EPLB."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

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
        random_ptr,
        RANK_INVARIANT: tl.constexpr,
        num_phy_experts,
        num_logical_experts,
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
        # Preserve PyTorch negative indexing for the -1 sentinel in padded rows.
        raw_id = tl.where(raw_id < 0, raw_id + num_logical_experts, raw_id)
        n_rep = tl.load(rep_cnt_ptr + raw_id, mask=mask2d, other=1).to(tl.int32)
        n_rep = tl.maximum(n_rep, 1)
        if RANK_INVARIANT:
            slot = r[:, None] % n_rep
        else:
            samples = tl.load(
                random_ptr + r[:, None] * topk + k[None, :], mask=mask2d, other=0
            )
            slot = samples % n_rep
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

    @triton.jit
    def _packed_dynamic_gate_kernel(
        ids,
        weights,
        headers,
        packed,
        valid_ptr,
        counts,
        out_ids,
        out_weights,
        samples,
        n,
        PHYSICAL: tl.constexpr,
        BLOCK: tl.constexpr,
        PADDED: tl.constexpr,
        RECORD: tl.constexpr,
    ):
        # Two vector gathers in UB instead of per-element reads from GM.
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i = tl.arange(0, 512)
        header = tl.load(headers + i, mask=i < 384, other=1)
        physical = tl.load(packed + i, mask=i < PHYSICAL, other=0)
        raw = tl.load(ids + off, mask=off < n, other=0)
        vals = tl.load(weights + off, mask=off < n, other=0.0)
        draw = tl.load(samples + off, mask=off < n, other=0)
        live = off < n
        if PADDED:
            live = live & (off < tl.load(valid_ptr) * 6)
        raw = tl.where(raw < 0, raw + 384, raw)
        entry = tl.gather(header, raw, axis=0)
        slot = draw % (entry & 65535)
        mapped = tl.gather(physical, (entry >> 16) + slot, axis=0)
        tl.store(out_ids + off, mapped, mask=off < n)
        tl.store(out_weights + off, tl.where(live, vals, 0.0), mask=off < n)
        if RECORD:
            # Reduce duplicate expert IDs locally, then add one contiguous vector.
            match = (mapped[:, None] == i[None, :]) & live[:, None]
            total = tl.sum(match.to(tl.int32), axis=0)
            tl.atomic_add(counts + i, total, mask=i < PHYSICAL)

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


def try_fused_dynamic_eplb_map_and_zero_weights(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    all_physical_map: torch.Tensor,
    num_valid_replicas: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
    *,
    rank_invariant: bool,
    count_buf: Optional[torch.Tensor] = None,
    packed_maps: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    samples: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Match the reference dynamic dispatch, including its RNG consumption."""
    if (
        not _HAS_TRITON
        or not topk_ids.is_npu
        or all_physical_map is None
        or num_valid_replicas is None
        or topk_weights.device != topk_ids.device
        or all_physical_map.device != topk_ids.device
        or num_valid_replicas.device != topk_ids.device
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or all_physical_map.dtype not in (torch.int32, torch.int64)
        or num_valid_replicas.dtype not in (torch.int32, torch.int64)
        or topk_ids.shape != topk_weights.shape
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.stride(1) != 1
        or topk_weights.stride(1) != 1
        or all_physical_map.ndim != 2
        or all_physical_map.stride(1) != 1
        or all_physical_map.numel() == 0
        or all_physical_map.shape[0] != num_valid_replicas.numel()
        or num_valid_replicas.ndim != 1
        or not num_valid_replicas.is_contiguous()
    ):
        return None
    if count_buf is not None and (
        not _valid_count_buf(count_buf) or count_buf.device != topk_ids.device
    ):
        return None
    rows, topk = topk_ids.shape
    if rows <= 0 or topk <= 0 or topk > 16:
        return None
    if num_token_non_padded is not None and (
        num_token_non_padded.device != topk_ids.device
        or num_token_non_padded.numel() != 1
        or num_token_non_padded.dtype not in (torch.int32, torch.int64)
    ):
        return None
    # Use the same shape, generator and range as expert_location_dispatch.
    if samples is not None:
        if (
            rank_invariant
            or samples.dtype != torch.int32
            or samples.device != topk_ids.device
            or samples.shape != (rows * topk,)
            or not samples.is_contiguous()
        ):
            return None
    elif not rank_invariant:
        samples = torch.randint(
            0, 65536, (rows * topk,), dtype=torch.int32, device=topk_ids.device
        )
    has_cnt = count_buf is not None
    out_ids = torch.empty((rows, topk), dtype=torch.int32, device=topk_ids.device)
    out_w = torch.empty((rows, topk), dtype=torch.float32, device=topk_weights.device)
    if (
        packed_maps is not None
        and not rank_invariant
        and topk == 6
        and all_physical_map.shape[0] == 384
        and 384 <= all_physical_map.shape[1] <= 512
        and rows <= 256
        and all(
            t.dtype == torch.int32 and t.device == topk_ids.device and t.is_contiguous()
            for t in packed_maps
        )
        and packed_maps[0].shape == (384,)
        and packed_maps[1].shape == (all_physical_map.shape[1],)
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
        and (not has_cnt or count_buf.numel() == all_physical_map.shape[1])
    ):
        _packed_dynamic_gate_kernel[(triton.cdiv(rows * topk, 32),)](
            topk_ids,
            topk_weights,
            *packed_maps,
            num_token_non_padded if num_token_non_padded is not None else out_ids,
            count_buf if has_cnt else out_ids,
            out_ids,
            out_w,
            samples,
            rows * topk,
            PHYSICAL=all_physical_map.shape[1],
            BLOCK=32,
            PADDED=num_token_non_padded is not None,
            RECORD=has_cnt,
        )
        return out_ids, out_w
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
        samples if samples is not None else out_ids,
        rank_invariant,
        count_buf.numel() if has_cnt else 0,
        num_valid_replicas.numel(),
        topk=topk,
        in_ids_stride=topk_ids.stride(0),
        in_w_stride=topk_weights.stride(0),
        HAS_VALID_PTR=num_token_non_padded is not None,
        HAS_COUNT_BUF=has_cnt,
        BLOCK_R=block_r,
        BLOCK_K=block_k,
    )
    return out_ids, out_w
