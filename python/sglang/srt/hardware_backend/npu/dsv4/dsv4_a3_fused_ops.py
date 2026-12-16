# SPDX-License-Identifier: Apache-2.0
"""Standalone Ascend 910 A3 (arch22) fused Triton kernels for DeepSeek-V4.1."""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _npu_mhc_post_combine_norm_kernel(
        x_ptr,
        res_ptr,
        post_ptr,
        comb_ptr,
        pre_ptr,
        norm_w_ptr,
        out_res_ptr,
        out_ynorm_ptr,
        T,
        eps: tl.constexpr,
        H: tl.constexpr,
    ):
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        c0 = tl.arange(0, 4096)
        c1 = 4096 + tl.arange(0, 1024)
        w0 = tl.load(norm_w_ptr + c0).to(tl.float32)
        w1 = tl.load(norm_w_ptr + c1).to(tl.float32)
        t = pid
        while t < T:
            p0 = tl.load(post_ptr + t * 4 + 0).to(tl.float32)
            p1 = tl.load(post_ptr + t * 4 + 1).to(tl.float32)
            p2 = tl.load(post_ptr + t * 4 + 2).to(tl.float32)
            p3 = tl.load(post_ptr + t * 4 + 3).to(tl.float32)
            cb = comb_ptr + t * 16
            c00 = tl.load(cb + 0).to(tl.float32)
            c01 = tl.load(cb + 1).to(tl.float32)
            c02 = tl.load(cb + 2).to(tl.float32)
            c03 = tl.load(cb + 3).to(tl.float32)
            c10 = tl.load(cb + 4).to(tl.float32)
            c11 = tl.load(cb + 5).to(tl.float32)
            c12 = tl.load(cb + 6).to(tl.float32)
            c13 = tl.load(cb + 7).to(tl.float32)
            c20 = tl.load(cb + 8).to(tl.float32)
            c21 = tl.load(cb + 9).to(tl.float32)
            c22 = tl.load(cb + 10).to(tl.float32)
            c23 = tl.load(cb + 11).to(tl.float32)
            c30 = tl.load(cb + 12).to(tl.float32)
            c31 = tl.load(cb + 13).to(tl.float32)
            c32 = tl.load(cb + 14).to(tl.float32)
            c33 = tl.load(cb + 15).to(tl.float32)
            a0 = tl.load(pre_ptr + t * 4 + 0).to(tl.float32)
            a1 = tl.load(pre_ptr + t * 4 + 1).to(tl.float32)
            a2 = tl.load(pre_ptr + t * 4 + 2).to(tl.float32)
            a3 = tl.load(pre_ptr + t * 4 + 3).to(tl.float32)

            t64 = t.to(tl.int64)
            rb = res_ptr + t64 * (4 * H)
            ob = out_res_ptr + t64 * (4 * H)
            xb = x_ptr + t64 * H
            oyb = out_ynorm_ptr + t64 * H

            x0 = tl.load(xb + c0).to(tl.float32)
            r00 = tl.load(rb + c0).to(tl.float32)
            r10 = tl.load(rb + H + c0).to(tl.float32)
            r20 = tl.load(rb + 2 * H + c0).to(tl.float32)
            r30 = tl.load(rb + 3 * H + c0).to(tl.float32)
            nr0_0 = (p0 * x0 + c00 * r00 + c10 * r10 + c20 * r20 + c30 * r30).to(tl.bfloat16)
            nr1_0 = (p1 * x0 + c01 * r00 + c11 * r10 + c21 * r20 + c31 * r30).to(tl.bfloat16)
            nr2_0 = (p2 * x0 + c02 * r00 + c12 * r10 + c22 * r20 + c32 * r30).to(tl.bfloat16)
            nr3_0 = (p3 * x0 + c03 * r00 + c13 * r10 + c23 * r20 + c33 * r30).to(tl.bfloat16)
            tl.store(ob + c0, nr0_0)
            tl.store(ob + H + c0, nr1_0)
            tl.store(ob + 2 * H + c0, nr2_0)
            tl.store(ob + 3 * H + c0, nr3_0)
            y0 = (
                a0 * nr0_0.to(tl.float32)
                + a1 * nr1_0.to(tl.float32)
                + a2 * nr2_0.to(tl.float32)
                + a3 * nr3_0.to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            sq_y = tl.sum(y0 * y0, axis=0)

            x1 = tl.load(xb + c1).to(tl.float32)
            r01 = tl.load(rb + c1).to(tl.float32)
            r11 = tl.load(rb + H + c1).to(tl.float32)
            r21 = tl.load(rb + 2 * H + c1).to(tl.float32)
            r31 = tl.load(rb + 3 * H + c1).to(tl.float32)
            nr0_1 = (p0 * x1 + c00 * r01 + c10 * r11 + c20 * r21 + c30 * r31).to(tl.bfloat16)
            nr1_1 = (p1 * x1 + c01 * r01 + c11 * r11 + c21 * r21 + c31 * r31).to(tl.bfloat16)
            nr2_1 = (p2 * x1 + c02 * r01 + c12 * r11 + c22 * r21 + c32 * r31).to(tl.bfloat16)
            nr3_1 = (p3 * x1 + c03 * r01 + c13 * r11 + c23 * r21 + c33 * r31).to(tl.bfloat16)
            tl.store(ob + c1, nr0_1)
            tl.store(ob + H + c1, nr1_1)
            tl.store(ob + 2 * H + c1, nr2_1)
            tl.store(ob + 3 * H + c1, nr3_1)
            y1 = (
                a0 * nr0_1.to(tl.float32)
                + a1 * nr1_1.to(tl.float32)
                + a2 * nr2_1.to(tl.float32)
                + a3 * nr3_1.to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            sq_y += tl.sum(y1 * y1, axis=0)

            inv_y = tl.rsqrt(sq_y * (1.0 / H) + eps)
            tl.store(oyb + c0, (y0 * inv_y * w0).to(tl.bfloat16))
            tl.store(oyb + c1, (y1 * inv_y * w1).to(tl.bfloat16))
            t += grid

    @triton.jit
    def _even_filter_prep_kernel(
        sel_ptr,
        used_ptr,
        dst_ptr,
        tok_ptr,
        blk_idx_ptr,
        R,
        TOPK2: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        grid = tl.num_programs(0)
        offs = tl.arange(0, TOPK2)
        for row in range(pid, R, grid):
            used = tl.load(used_ptr + row)
            raw = tl.load(sel_ptr + row * TOPK2 + offs)
            keep = (raw >= 0) & (raw < used) & ((raw & 1) == 0)
            dst = tl.cumsum(keep.to(tl.int32), axis=0) - 1
            keep_f = keep & (dst < TOPK)
            tok = tl.where(keep_f, raw >> 1, 0)
            tl.store(
                dst_ptr + row * TOPK2 + offs,
                tl.where(keep_f, dst, TOPK).to(tl.int64),
            )
            tl.store(tok_ptr + row * TOPK2 + offs, tok)
            tl.store(blk_idx_ptr + row * TOPK2 + offs, (tok >> 3).to(tl.int64))

    @triton.jit
    def _scatter_dsv41_bf16_rows_dup_kernel(
        buf_ptr,
        dup_ptr,
        loc_ptr,
        src_ptr,
        num_rows,
        src_row_stride,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        offs = tl.arange(0, BLOCK_D)
        dmask = offs < D
        zero_vec = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)
        for row in range(pid, num_rows, num_progs):
            slot = tl.load(loc_ptr + row).to(tl.int64)
            if slot > 0:
                vals = tl.load(
                    src_ptr + row * src_row_stride + offs,
                    mask=dmask,
                    other=0.0,
                )
                tl.store(buf_ptr + slot * D + offs, vals, mask=dmask)
                tl.store(dup_ptr + (slot * 2) * D + offs, vals, mask=dmask)
                tl.store(dup_ptr + (slot * 2 + 1) * D + offs, vals, mask=dmask)
            else:
                tl.store(buf_ptr + offs, zero_vec, mask=dmask)
                tl.store(dup_ptr + offs, zero_vec, mask=dmask)
                tl.store(dup_ptr + D + offs, zero_vec, mask=dmask)

    HAS_TRITON_A3_FUSED_OPS = True
except Exception:
    HAS_TRITON_A3_FUSED_OPS = False


def npu_mhc_post_combine_norm(
    y: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused bit-exact MhcPost + combine + RmsNorm for A3 DSV4.1 (mult=4, H=5120)."""
    t_rows = y.shape[0]
    updated = torch.empty_like(residual)
    normalized = torch.empty((t_rows, y.shape[1]), dtype=y.dtype, device=y.device)
    _npu_mhc_post_combine_norm_kernel[(min(t_rows, 40),)](
        y,
        residual,
        post_mix,
        comb,
        pre,
        norm_weight,
        updated,
        normalized,
        t_rows,
        eps=eps,
        H=5120,
    )
    return updated, normalized


def npu_paged_indexer_even_filter_prep(
    selected: torch.Tensor,
    used_key_rows: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Filter duplicated even key slots and compute scatter/gather indices."""
    rows, topk2 = selected.shape
    dst = torch.empty((rows, topk2), dtype=torch.int64, device=selected.device)
    tok = torch.empty((rows, topk2), dtype=torch.int32, device=selected.device)
    blk_idx = torch.empty((rows, topk2), dtype=torch.int64, device=selected.device)
    _even_filter_prep_kernel[(min(rows, 40),)](
        selected,
        used_key_rows,
        dst,
        tok,
        blk_idx,
        rows,
        TOPK2=topk2,
        TOPK=topk,
    )
    return dst, tok, blk_idx


def scatter_dsv41_bf16_rows_dup(
    rows: torch.Tensor,
    dup_buf: torch.Tensor,
    slots_raw: torch.Tensor,
    values_2d: torch.Tensor,
    dim: int,
) -> None:
    """Scatter BF16 index-K rows into both base and duplicated paged-indexer pools."""
    num_rows = slots_raw.shape[0]
    block_d = triton.next_power_of_2(dim)
    _scatter_dsv41_bf16_rows_dup_kernel[(min(num_rows, 40),)](
        rows,
        dup_buf.view(-1, 1, dim),
        slots_raw,
        values_2d,
        num_rows,
        values_2d.stride(0),
        D=dim,
        BLOCK_D=block_d,
    )


_NPU_QNORM_ZEROS_CACHE: dict[tuple, torch.Tensor] = {}
_NPU_QNORM_MAX_ROWS = 1024


def try_npu_q_norm_dynamic_quant(
    q_lora: torch.Tensor,
    q_norm: torch.nn.Module,
    wq_b: torch.nn.Module,
):
    """Fuse q_norm + INT8 dynamic quant for NPU W8A8 dynamic wq_b using a shared zero buffer."""
    if (
        q_lora.dtype != torch.bfloat16
        or not (0 < q_lora.shape[0] <= _NPU_QNORM_MAX_ROWS)
        or type(getattr(getattr(wq_b, "scheme", None), "kernel", None)).__name__
        != "NPUW8A8Int8DynamicLinearMethod"
    ):
        return None
    import torch_npu

    key = (q_lora.device, q_lora.dtype, q_lora.shape[1])
    zbuf = _NPU_QNORM_ZEROS_CACHE.get(key)
    if zbuf is None:
        zbuf = torch.zeros(
            (_NPU_QNORM_MAX_ROWS, q_lora.shape[1]),
            dtype=q_lora.dtype,
            device=q_lora.device,
        )
        _NPU_QNORM_ZEROS_CACHE[key] = zbuf
    q_int8, _, _, q_scale, _ = torch_npu.npu_add_rms_norm_dynamic_quant(
        q_lora,
        zbuf[: q_lora.shape[0]],
        q_norm.weight,
        epsilon=q_norm.variance_epsilon,
    )
    return (q_int8, q_scale)
