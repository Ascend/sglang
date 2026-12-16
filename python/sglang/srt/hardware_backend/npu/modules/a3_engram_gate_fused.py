"""A3 Triton Engram gate with a separate FP32 QuaRot projection."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fused_engram_gate_kernel(
        x_ptr,
        h_ptr,
        kv_ptr,
        qw_ptr,
        kw_ptr,
        img_ids_ptr,
        out_ptr,
        t_rows,
        eps,
        clamp_val,
        inv_sqrt_d,
        image_token_id,
        HAS_IMG: tl.constexpr,
        HC_MULT: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid // HC_MULT
        c = pid % HC_MULT
        if t >= t_rows:
            return

        is_img = False
        if HAS_IMG:
            tok = tl.load(img_ids_ptr + t)
            is_img = tok == image_token_id

        x_base = x_ptr + (t * HC_MULT + c) * D
        h_base = h_ptr + (t * HC_MULT + c) * D
        k_base = kv_ptr + t * (HC_MULT + 1) * D + c * D
        v_base = kv_ptr + t * (HC_MULT + 1) * D + HC_MULT * D
        w_base = c * D
        o_base = out_ptr + (t * HC_MULT + c) * D

        if is_img:
            for off in range(0, D, BLOCK_D):
                d = off + tl.arange(0, BLOCK_D)
                m = d < D
                xv = tl.load(x_base + d, mask=m, other=0.0)
                tl.store(o_base + d, xv, mask=m)
            return

        sum_h2 = 0.0
        sum_k2 = 0.0
        sum_dot = 0.0
        for off in range(0, D, BLOCK_D):
            d = off + tl.arange(0, BLOCK_D)
            m = d < D
            hv = tl.load(h_base + d, mask=m, other=0.0).to(tl.float32)
            kv = tl.load(k_base + d, mask=m, other=0.0).to(tl.float32)
            qw = tl.load(qw_ptr + w_base + d, mask=m, other=0.0).to(tl.float32)
            kw = tl.load(kw_ptr + w_base + d, mask=m, other=0.0).to(tl.float32)
            sum_h2 += tl.sum(hv * hv, axis=0)
            sum_k2 += tl.sum(kv * kv, axis=0)
            sum_dot += tl.sum(hv * (qw * kw) * kv, axis=0)

        rstd_h = tl.rsqrt(sum_h2 * (1.0 / D) + eps)
        rstd_k = tl.rsqrt(sum_k2 * (1.0 / D) + eps)
        dot = sum_dot * (rstd_h * rstd_k) * inv_sqrt_d
        mag = tl.sqrt(tl.maximum(tl.abs(dot), clamp_val))
        # Match the eager A3 path for negative zero as well.
        negative = dot.to(tl.int32, bitcast=True) < 0
        signed_root = tl.where(negative, -mag, mag)
        gate = 1.0 / (1.0 + tl.exp(-signed_root))

        for off in range(0, D, BLOCK_D):
            d = off + tl.arange(0, BLOCK_D)
            m = d < D
            xv = tl.load(x_base + d, mask=m, other=0.0).to(tl.float32)
            vv = tl.load(v_base + d, mask=m, other=0.0).to(tl.float32)
            ov = (xv + gate * vv).to(tl.bfloat16)
            tl.store(o_base + d, ov, mask=m)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def try_fused_a3_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
    gate_basis: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Keep the optional QuaRot projection in FP32, then fuse the gate."""
    if (
        not _HAS_TRITON
        or not x.is_npu
        or x.ndim != 3
        or x.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or q_weight.dtype not in (torch.float32, torch.bfloat16)
        or k_weight.dtype not in (torch.float32, torch.bfloat16)
        or kv.device != x.device
        or q_weight.device != x.device
        or k_weight.device != x.device
        or not x.is_contiguous()
        or not kv.is_contiguous()
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
    ):
        return None
    t_rows, hc_mult, dim = x.shape
    if t_rows <= 0 or hc_mult <= 0 or dim <= 0 or (dim % 1024 != 0):
        return None
    if (
        kv.shape != (t_rows, (hc_mult + 1) * dim)
        or q_weight.shape != (hc_mult, dim)
        or k_weight.shape != (hc_mult, dim)
    ):
        return None
    if gate_basis is not None and (
        gate_basis.device != x.device
        or gate_basis.dtype != torch.float32
        or gate_basis.shape != (dim, dim)
    ):
        return None
    if (
        input_ids is not None
        and image_token_id is not None
        and (input_ids.device != x.device or input_ids.shape != (t_rows,))
    ):
        return None

    h = x if gate_basis is None else (x.float() @ gate_basis.T).contiguous()
    out = torch.empty_like(x)
    has_img = input_ids is not None and image_token_id is not None
    img_ptr = input_ids.contiguous() if has_img else x
    _fused_engram_gate_kernel[(t_rows * hc_mult,)](
        x,
        h,
        kv,
        q_weight,
        k_weight,
        img_ptr,
        out,
        t_rows,
        float(eps),
        float(clamp_value),
        float(dim**-0.5),
        int(image_token_id) if has_img else -1,
        HAS_IMG=has_img,
        HC_MULT=hc_mult,
        D=dim,
        BLOCK_D=1024,
    )
    return out
