"""PyTorch MoE pieces for Inkling: SiLU-and-mul and grouped GEMM.

Both match the Triton kernels' fp32 math and a single rounding cast on store.
``grouped_gemm`` assumes rows are already packed by ``expert_token_offs``.
"""

from __future__ import annotations

import torch


def silu_and_mul(
    gateup_output: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    use_interleaved: bool = True,
) -> torch.Tensor:
    """``silu(gate) * up``, optionally scaled by per-row weights."""
    if gateup_output.ndim != 2:
        raise ValueError(
            f"gateup_output must be rank 2, got {tuple(gateup_output.shape)}"
        )
    if gateup_output.stride(1) != 1:
        raise ValueError("gateup_output must be channel-contiguous")
    rows, hidden = gateup_output.shape
    if hidden % 2 != 0:
        raise ValueError(f"hidden size must be even, got {hidden}")
    half = hidden // 2
    dtype = out_dtype or gateup_output.dtype
    if topk_weights is not None and tuple(topk_weights.shape) != (rows,):
        raise ValueError(f"topk_weights shape {tuple(topk_weights.shape)} != {(rows,)}")
    if rows == 0:
        return torch.empty((0, half), device=gateup_output.device, dtype=dtype)

    values = gateup_output.float()
    if use_interleaved:
        pairs = values.view(rows, half, 2)
        gate = pairs[..., 0]
        up = pairs[..., 1]
    else:
        gate = values[:, :half]
        up = values[:, half:]
    down = gate * torch.sigmoid(gate) * up
    if topk_weights is not None:
        down = down * topk_weights.float().unsqueeze(-1)
    return down.to(dtype=dtype)


def grouped_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    num_experts: int,
    num_tokens_per_expert: torch.Tensor,
    expert_token_offs: torch.Tensor,
) -> torch.Tensor:
    """``C[rows_e] = A[rows_e] @ B[e].transpose(-1, -2)`` in fp32."""
    if a.ndim != 2 or b.ndim != 3:
        raise ValueError("grouped_gemm expects A[M,K] and B[E,N,K]")
    rows, k_a = a.shape
    experts, n_out, k_b = b.shape
    if k_a != k_b:
        raise ValueError(f"K mismatch: A {k_a} vs B {k_b}")
    if num_experts != experts:
        raise ValueError(f"num_experts {num_experts} != B.shape[0] {experts}")
    if expert_token_offs.shape[0] != experts + 1:
        raise ValueError("expert_token_offs must have length E+1")
    if tuple(num_tokens_per_expert.shape) != (experts,):
        raise ValueError("num_tokens_per_expert must have shape [E]")
    offs = expert_token_offs.to(dtype=torch.int64)
    counts = num_tokens_per_expert.to(dtype=torch.int64)
    for expert in range(experts):
        start = int(offs[expert])
        end = int(offs[expert + 1])
        if int(counts[expert]) != end - start:
            raise ValueError(
                f"expert {expert} count {int(counts[expert])} != span {end - start}"
            )
        if end < start or start < 0 or end > rows:
            raise ValueError(
                f"expert {expert} span [{start}, {end}) is outside [0, {rows})"
            )
    out = torch.empty((rows, n_out), device=a.device, dtype=a.dtype)
    if rows == 0:
        return out
    for expert in range(experts):
        start = int(offs[expert])
        end = int(offs[expert + 1])
        if end == start:
            continue
        acc = a[start:end].float() @ b[expert].float().transpose(0, 1)
        out[start:end] = acc.to(dtype=a.dtype)
    return out
