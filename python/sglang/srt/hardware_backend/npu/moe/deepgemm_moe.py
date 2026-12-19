# SPDX-License-Identifier: Apache-2.0
"""EP8 MXFP4 routed experts. Inputs and expert ids are produced by the regular gate."""

import deep_gemm
import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.quantization.fp4_moe_methods import (
    MXFP4_BLOCK_SIZE,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

# Only this EP layout has been validated with the Flash shared expert.
_FLASH_EP_SIZE = 8
_FLASH_HIDDEN_SIZE = 5120
_FLASH_ROUTED_EXPERTS = 384
_FLASH_TOP_K = 6

# DeepGEMM's low-latency metadata reserves one slot per token per expert.
_MAX_LOW_LATENCY_ROWS = 4096
_ROUTE_BLOCK_SIZE = 128
_SCALES_PER_WORD = torch.int16.itemsize
_VALUES_PER_SCALE_WORD = MXFP4_BLOCK_SIZE * _SCALES_PER_WORD


@triton.jit
def _write_routes(ids, weights, out_ids, out_weights, count, BLOCK: tl.constexpr):
    slot = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = slot < count
    expert = tl.load(ids + slot, mask=active, other=-1)
    weight = tl.load(weights + slot, mask=active, other=0.0)
    # DeepGEMM treats -1 as an ignored route, including on graph padding.
    selected = tl.where(weight == 0.0, -1, expert)
    tl.store(out_ids + slot, selected.to(tl.int64), mask=active)
    tl.store(out_weights + slot, weight, mask=active)


def _pack_routes(ids, weights, dst_ids, dst_weights):
    count = ids.numel()
    block = _ROUTE_BLOCK_SIZE
    _write_routes[(triton.cdiv(count, block),)](
        ids, weights, dst_ids, dst_weights, count, BLOCK=block
    )


def pack_routed_weights(layer: torch.nn.Module, *, up_first: bool) -> None:
    """Pack checkpoint bytes directly, without retaining a second weight layout."""
    # Validate before replacing any checkpoint tensors. Packed weights cannot
    # fall back to a different dispatcher on the next forward.
    if not (
        is_npu_arch35()
        and layer.moe_ep_size == _FLASH_EP_SIZE
        and layer.hidden_size == _FLASH_HIDDEN_SIZE
        and layer.num_experts == _FLASH_ROUTED_EXPERTS
        and layer.top_k == _FLASH_TOP_K
    ):
        raise ValueError("DeepGEMM requires Ascend 950, V4.1 Flash MXFP4 and EP8")
    dispatcher = getattr(layer, "dispatcher", None)
    modes = getattr(dispatcher, "moe_ascend_ops_config", None)
    if modes is None or modes.decode != "fused_op" or modes.prefill != "fused_op":
        raise ValueError("Packed experts require fused_op in both phases")
    if layer.moe_runner_config.activation != "silu":
        raise ValueError("DeepGEMM requires SwiGLU activation")
    if up_first:
        raise ValueError("DeepGEMM requires gate-first FP4 checkpoint weights")
    if getattr(layer, "_deepgemm_packed", False):
        raise RuntimeError("DeepGEMM weights can only be packed once")
    gate_up = (layer.w13_weight, layer.w13_weight_scale_inv)
    down = (layer.w2_weight, layer.w2_weight_scale_inv)
    experts = layer.num_experts // layer.moe_ep_size
    hidden = layer.hidden_size
    intermediate = layer.intermediate_size_per_partition

    def as_vendor_pair(pair, rows, cols):
        weight, scale = pair
        # Two FP4 values per byte, one E8M0 scale per 32 values.
        if (
            weight.shape != (experts, rows, cols // 2)
            or scale.shape != (experts, rows, cols // MXFP4_BLOCK_SIZE)
            or weight.dtype != torch.uint8
            or scale.dtype != torch.uint8
            or weight.device != scale.device
        ):
            raise ValueError("Invalid packed FP4 weights or block-32 E8M0 scales")
        return (
            weight.detach().contiguous().view(torch.int8),
            scale.detach().contiguous().view(torch.int16),
        )

    l1, l2 = deep_gemm.transform_weights_for_mega_moe(
        as_vendor_pair(gate_up, 2 * intermediate, hidden),
        as_vendor_pair(down, hidden, intermediate),
    )
    for original, packed in ((gate_up, l1), (down, l2)):
        for param, tensor in zip(original, packed, strict=True):
            param.data = tensor
    layer._deepgemm_packed = True
    layer._derived_weight_cache_error = (
        "Online weight updates are unsupported for packed Ascend DeepGEMM weights. "
        "Restart the worker to load a different checkpoint."
    )


def pack_shared_weights(module: torch.nn.Module) -> None:
    """Pack after the FP8 projections have been converted to their NPU layout."""

    def pair(proj):
        w = proj.weight.detach()
        sf = proj.weight_scale_inv.detach()
        k, n = w.shape
        words = k // _VALUES_PER_SCALE_WORD
        if (
            w.dtype != torch.float8_e4m3fn
            or k % _VALUES_PER_SCALE_WORD
            or sf.shape != (words, n, _SCALES_PER_WORD)
            or sf.element_size() != 1
            or proj.bias is not None
        ):
            raise ValueError(f"Unsupported shared weights {w.shape} {sf.shape}")
        packed_scale = sf.transpose(0, 1).contiguous().view(torch.int16)
        return w.T.contiguous(), packed_scale.reshape(n, words)

    if module.num_fused_shared_experts or module.shared_experts is None:
        raise ValueError("Unexpected shared expert type")
    shared = module.shared_experts
    up, down = deep_gemm.transform_weights_for_mega_moe(
        pair(shared.gate_up_proj), pair(shared.down_proj)
    )
    scale = (
        1.0
        if module.routed_scaling_factor_fused_in_topk
        else float(module.routed_scaling_factor)
    )
    module.experts._deepgemm_shared = (up, down, scale)


def run_deepgemm_moe(x: torch.Tensor, config, state, buffer) -> torch.Tensor:
    """Use the same low-latency combine protocol for prefill and decode."""
    layer = config.layer
    rows = x.shape[0]
    if x.dtype != torch.bfloat16:
        raise ValueError("DeepGEMM requires BF16 activations")
    if rows > state.buffer_capacity or rows > _MAX_LOW_LATENCY_ROWS:
        raise ValueError(
            f"DeepGEMM low-latency row limit exceeded: {rows=}, {state.buffer_capacity=}"
        )
    out = x.new_empty((max(rows, 1), config.hidden_size))
    if rows:
        quant, scales = torch.ops.npu.npu_dynamic_mx_quant(
            x.contiguous(),
            axis=1,
            round_mode="rint",
            dst_type=torch.float8_e4m3fn,
            block_size=MXFP4_BLOCK_SIZE,
        )
        buffer.x[:rows].copy_(quant)
        dst = buffer.x_sf[:rows]
        dst.copy_(scales.contiguous().view(dst.dtype).view_as(dst))
        # A zero-weight graph pad does not own a route. DeepGEMM accepts
        # -1 on these rows, including ranks participating with no local rows.
        ids, weights = state.topk_ids, state.topk_weights
        if (
            ids.is_contiguous()
            and weights.is_contiguous()
            and ids.dtype == torch.int32
            and weights.dtype == torch.float32
            and ids.shape == weights.shape == (rows, buffer.num_topk)
        ):
            _pack_routes(ids, weights, buffer.topk_idx, buffer.topk_weights)
        else:
            buffer.topk_idx[:rows].copy_(ids.masked_fill(weights == 0, -1))
            buffer.topk_weights[:rows].copy_(weights)
    else:
        buffer.x[:1].zero_()
        buffer.x_sf[:1].zero_()
        buffer.topk_idx[:1].fill_(-1)
        buffer.topk_weights[:1].zero_()
    shared_up, shared_down, post_scale = layer._deepgemm_shared
    deep_gemm.fp8_fp4_mega_moe(
        out,
        (layer.w13_weight, layer.w13_weight_scale_inv),
        (layer.w2_weight, layer.w2_weight_scale_inv),
        buffer,
        activation_clamp=config.swiglu_limit,
        low_latency=True,
        shared_l1_weights=shared_up,
        shared_l2_weights=shared_down,
        shared_routed_post_scale=post_scale,
    )
    return out[:rows]
