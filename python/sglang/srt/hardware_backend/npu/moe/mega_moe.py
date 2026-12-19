"""Runtime adapter for the registered Ascend MegaMoE operators."""

from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import get_buffer, get_forward, get_resources

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState


# Bound only for the FFN that owns this deferred mHC work.
a3_mhc_pre = ContextVar("a3_mhc_pre", default=None)
_a3_verify_masks = ContextVar("a3_verify_masks", default=None)
_BUFFER_NAME = "ascend_ops_mega_moe"
_MXFP8_DISPATCH_QUANT_MODE = 4
_MASK_CACHE_ATTR = "_npu_mega_moe_active_masks"
_ROW_INDICES: dict[tuple[torch.device, int], torch.Tensor] = {}
_DUMMY_IDS: dict[tuple[torch.device, int], torch.Tensor] = {}
_STATIC_ACTIVE_MASKS: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def launch_gate_mhc_pre(owner) -> None:
    """Start the side stream after the gate GEMM, before Top-K and remapping."""
    pending = a3_mhc_pre.get()
    if (
        owner is not None
        and pending is not None
        and getattr(pending[0], "_a3_mhc_owner", None) is owner
    ):
        # launch_pre caches its result. MegaMoE's existing launch remains
        # the fallback for other routers and the post hook still joins it.
        pending[1]()


class _BufferRegistration(NamedTuple):
    handle: Any
    geometry: dict
    capacity: int


def _mega_moe_ops():
    """Resolve (mega_moe, get_symm_buffer_for_mega_moe).

    sgl-kernel-npu exposes these as registered public operators, but wheels
    built before that registration still ship the CANN provider bindings the
    public operator forwards to.
    """
    try:
        from sgl_kernel_npu.operators.moe import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
    except ImportError:
        from cann_ops_transformer.ops import (
            get_symm_buffer_for_mega_moe,
            mega_moe,
        )
    return mega_moe, get_symm_buffer_for_mega_moe


def _get_symm_buffer(layer, x, config, state, quant_mode, quant_dtype, is_arch35):
    """Return the process group's symmetric EP buffer, creating it once.

    The provider registers peermem once per process group, so a group owns
    exactly one buffer: the dispatcher unifies the prefill/decode capacity and
    the expert and quantization geometry is fixed at model load. The group is
    therefore the buffer identity. The resolved buffer is memoized on the
    layer's dispatcher so the forward path does not rebuild it per layer.
    """
    dispatcher = getattr(layer, "dispatcher", None)
    buffer = getattr(dispatcher, "_mega_moe_symm_buffer", None)
    if buffer is not None:
        return buffer

    buffers = get_buffer(_BUFFER_NAME, dict)
    shape = dict(
        num_experts=config.num_experts,
        num_topk=state.topk_ids.shape[1],
        hidden=config.hidden_size,
        intermediate_hidden=config.intermediate_size_per_partition,
    )
    capacity = state.buffer_capacity
    use_deepgemm = getattr(layer, "_deepgemm_packed", False)
    # A process group can only register one provider's symmetric buffer.
    geometry = dict(
        shape, dispatch_quant_mode=quant_mode, dispatch_quant_out_dtype=quant_dtype
    )
    if use_deepgemm:
        geometry["provider"] = "deep_gemm"
    registered = buffers.get(state.group)
    if registered is None:
        # The CANN provider looks up an initialized HCCL communicator.
        backend = state.group._get_backend(x.device)
        rank = torch.distributed.get_rank(state.group)
        if not backend.get_hccl_comm_name(rank, init_comm=True):
            raise RuntimeError("Failed to initialize the MegaMoE EP communicator")
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()
        if use_deepgemm:
            import deep_gemm

            buffer = deep_gemm.SymmBuffer(
                state.group,
                num_max_tokens_per_rank=capacity,
                num_shared_experts=1,
                **shape,
            )
        else:
            _, create_buffer = _mega_moe_ops()
            buffer = create_buffer(
                state.group,
                num_max_tokens_per_rank=capacity,
                max_recv_token_num=0,
                **geometry,
            )
        buffers[state.group] = _BufferRegistration(buffer, geometry, capacity)
    else:
        buffer = registered.handle
        capacity_fits = (
            capacity <= registered.capacity
            if is_arch35
            else capacity == registered.capacity
        )
        # Arch35 accepts live row counts. Arch22 pads inputs to the registered capacity.
        if registered.geometry != geometry or not capacity_fits:
            raise ValueError(
                "Incompatible MegaMoE buffer on the same EP group: "
                f"registered {registered.geometry} (capacity {registered.capacity}), "
                f"requested {geometry} (capacity {capacity}). "
                "For a speculative draft, select compatible phases with "
                "--speculative-moe-ascend-ops-config."
            )
    if dispatcher is not None:
        dispatcher._mega_moe_symm_buffer = buffer
    return buffer


def destroy_mega_moe_buffers() -> None:
    buffers = get_resources().buffers.get(_BUFFER_NAME)
    if buffers:
        torch.npu.synchronize()
        for key in list(buffers):
            buffers[key].handle.destroy()
            del buffers[key]


class _Arch22ExpertWeights(NamedTuple):
    # The independent expert descriptors borrow this tensor's allocation.
    stacked: torch.Tensor
    experts: list[torch.Tensor]


def _arch22_expert_views(
    stacked: torch.Tensor, *, packed_int4: bool
) -> list[torch.Tensor]:
    """Give each expert an NZ descriptor over a packed, contiguous allocation."""
    import torch_npu

    num_experts, k, n = stacked.shape
    storage_bytes = torch_npu.get_storage_size(stacked) * stacked.element_size()
    if (
        not stacked.numel()
        or stacked.storage_offset()
        or storage_bytes < stacked.nbytes
        or storage_bytes > stacked.untyped_storage().nbytes()
        or storage_bytes % num_experts
    ):
        raise ValueError("Invalid batched NZ storage for arch22 MegaMoE experts")
    expert_bytes = storage_bytes // num_experts
    base_ptr = stacked.data_ptr()
    device = stacked.device
    metadata = {
        "dtype": stacked.dtype,
        "size": (k, n),
        "stride": (n, 1),
        "storage_offset": 0,
        "npu_format": torch.ops.npu.get_npu_format(stacked),
    }

    # The logical stride excludes NZ padding. Offset each view by its full
    # physical size, using a borrowed storage so CANN sees a standalone matrix.
    experts = []
    for offset in range(0, storage_bytes, expert_bytes):
        storage = torch_npu._C._construct_storage_from_data_pointer(
            base_ptr + offset, device, expert_bytes
        )
        expert = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
            metadata, storage
        )
        if offset == 0 and (
            torch_npu.get_storage_size(expert) * expert.element_size() != expert_bytes
        ):
            raise ValueError(
                "Batched and per-expert arch22 MegaMoE NZ capacities differ"
            )
        experts.append(expert.view(torch.int32) if packed_int4 else expert)
    return experts


def prepare_mega_moe_arch22_weights(
    layer: torch.nn.Module,
    prefix: str,
    *,
    transposed: bool = True,
    packed_int4: bool = False,
) -> bool:
    """Prepare shared NZ weights and return whether the caller can skip GMM packing."""
    config = getattr(getattr(layer, "dispatcher", None), "moe_ascend_ops_config", None)
    if config is None or not config.uses_fused_op:
        return False

    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, is_npu_arch35

    if is_npu_arch35():
        return False

    import torch_npu

    weight = getattr(layer, f"{prefix}_weight")
    source = weight.data if transposed else weight.data.transpose(1, 2)
    source = source.contiguous()
    if source.storage_offset() or source.untyped_storage().nbytes() > source.nbytes:
        # Give a contiguous slice its own storage before casting the expert batch.
        source = source.clone()
    stacked = torch_npu.npu_format_cast(source, int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ))
    name = f"_mega_moe_{prefix}_weights"
    prepared = getattr(layer, name, None)
    if prepared is None:
        prepared = _Arch22ExpertWeights(
            stacked, _arch22_expert_views(stacked, packed_int4=packed_int4)
        )
        setattr(layer, name, prepared)
    else:
        # Repacking can allocate a temporary; captured graphs still read the
        # existing expert views, so copy into their backing storage in place.
        if (
            prepared.stacked.shape != stacked.shape
            or prepared.stacked.dtype != stacked.dtype
            or prepared.stacked.device != stacked.device
        ):
            raise ValueError(f"Incompatible arch22 MegaMoE reload for {prefix}")
        prepared.stacked.copy_(stacked)

    # Keep the weights visible to the existing EPLB parameter collector.
    # The BF16 GMM path transposes the parameter back to [experts, K, N].
    stacked = prepared.stacked
    if packed_int4:
        stacked = stacked.view(torch.int32)
    weight.data = stacked if transposed else stacked.transpose(1, 2)
    if packed_int4:
        _refresh_arch22_int4_operands(layer, prefix)
    return True


def _refresh_arch22_int4_operands(layer, prefix):
    """Keep W4A8 scale/bias rows address-stable across graph refits and EPLB rebalances."""
    scale_dtype = torch.uint64
    if getattr(layer, "_dsv41_a3", False):
        # EPLB rewrites the rows in place. Pointer equality cannot detect this.
        cache_attr = f"_mega_moe_{prefix}_prepacked_sb"
        if hasattr(layer, cache_attr):
            delattr(layer, cache_attr)
        mega_moe, _ = _mega_moe_ops()
        if _is_arch22_ascendc_active(mega_moe):
            scale_dtype = torch.int64
    _, scales, biases = _make_arch22_expert_args(layer, prefix, True, True, scale_dtype)
    field = f"_prebuilt_mega_moe_{prefix}_operands"
    previous = getattr(layer, field, None)
    if (
        getattr(layer, "_dsv41_a3", False)
        and envs.SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY.get()
    ):
        # The public row lists are graph inputs. Keep the two backing matrices
        # alive and refresh each in one copy, preserving every captured address.
        packed = getattr(layer, cache_attr, None)
        storage_field = f"{field}_storage"
        storage = getattr(layer, storage_field, None)
        if packed is not None and packed[2] is scales and packed[4] is biases:
            sources = (packed[1], packed[3])
            if previous is None:
                storage = tuple(src.clone() for src in sources)
                setattr(layer, storage_field, storage)
                setattr(layer, field, tuple(list(buf.unbind(0)) for buf in storage))
                return
            if storage is not None:
                if any(
                    old.dtype != new.dtype or old.shape != new.shape
                    for old, new in zip(storage, sources, strict=True)
                ):
                    raise ValueError(
                        f"A3 {prefix} graph refit changed MegaMoE operand shape or dtype"
                    )
                for old, new in zip(storage, sources, strict=True):
                    old.copy_(new)
                return
    if previous is None:
        setattr(
            layer,
            field,
            (
                list(torch.stack(scales).unbind(0)),
                list(torch.stack(biases).unbind(0)),
            ),
        )
        return
    for old_rows, new_rows in zip(previous, (scales, biases), strict=True):
        for dest, source in zip(old_rows, new_rows, strict=True):
            if dest.dtype != source.dtype or dest.shape != source.shape:
                raise ValueError(
                    f"A3 {prefix} graph refit changed MegaMoE operand shape or dtype"
                )
            dest.copy_(source)


def _arch22_expert_args(layer, prefix, int4, quantized, scale_dtype=torch.uint64):
    if int4 and quantized:
        prepared = getattr(layer, f"_prebuilt_mega_moe_{prefix}_operands", None)
        if prepared is not None:
            return (
                getattr(layer, f"_mega_moe_{prefix}_weights").experts,
                *prepared,
            )
    return _make_arch22_expert_args(
        layer, prefix, int4, quantized, scale_dtype=scale_dtype
    )


def _make_arch22_expert_args(layer, prefix, int4, quantized, scale_dtype=torch.uint64):
    weights = getattr(layer, f"_mega_moe_{prefix}_weights").experts
    scale = getattr(layer, f"{prefix}_weight_scale", None)
    bias = getattr(layer, f"{prefix}_scale_bias", None)
    if bias is None:
        bias = getattr(layer, f"{prefix}_weight_bias", None)
    cache_attr = f"_mega_moe_{prefix}_prepacked_sb"
    cache_key = (
        scale.data_ptr() if scale is not None else 0,
        bias.data_ptr() if bias is not None else 0,
        int4,
        quantized,
        scale_dtype,
    )
    cached = getattr(layer, cache_attr, None)
    if cached is not None and cached[0] == cache_key:
        return weights, cached[2], cached[4]
    scales = None
    scale_buf = None
    if quantized:
        if scale is None:
            raise ValueError(f"Missing {prefix} scales for quantized MegaMoE")
        channels = weights[0].shape[-1] * (8 if int4 else 1)
        scale_t = scale.flatten(1).contiguous()
        if scale_t.shape[1] != channels:
            raise ValueError(f"arch22 MegaMoE requires per-channel scales for {prefix}")
        if scale_t.dtype not in (torch.int64, torch.uint64):
            # CANN consumes one 64-bit word per scale, with FP32 bits in the low word.
            scale_t = scale_t.float().contiguous().view(torch.int32).to(torch.int64)
            scale_t = scale_t & 0xFFFFFFFF
        if int4:
            scale_t = scale_t.view(torch.int64) | (1 << 46)
        scale_buf = scale_t.view(scale_dtype).contiguous()
        scales = list(scale_buf.unbind(0))
    if int4 and bias is None:
        raise ValueError(f"arch22 MegaMoE W4A8 requires {prefix} compensation bias")
    if bias is not None and not int4:
        raise ValueError("arch22 MegaMoE supports bias only for W4A8 compensation")
    biases = None
    bias_buf = None
    if bias is not None:
        bias_buf = bias.float().flatten(1).contiguous()
        biases = list(bias_buf.unbind(0))
    setattr(layer, cache_attr, (cache_key, scale_buf, scales, bias_buf, biases))
    return weights, scales, biases


def _arch35_expert_args(layer, prefix):
    weight = getattr(layer, f"{prefix}_weight")
    scale = getattr(layer, f"{prefix}_weight_scale", None)
    if scale is None:
        scale = getattr(layer, f"{prefix}_weight_scale_inv", None)
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if (
        e8m0 is None
        or scale is None
        or scale.dtype not in (torch.uint8, e8m0)
        or scale.ndim != 4
        or scale.shape[-1] != 2
    ):
        raise ValueError(f"arch35 MegaMoE requires paired E8M0 scales for {prefix}")
    # The grouped matmul path stores transposed views of the original NZ
    # weights and [E, N, K/64, 2] scales. Restore the original view for CANN.
    return [weight.transpose(-1, -2)], [scale.transpose(1, 2).view(e8m0)], None


def _activation_args(config):
    clamp = config.gemm1_clamp_limit
    alpha = config.gemm1_alpha
    if config.activation == "situ":
        params = {"beta": 4.0 if alpha is None else alpha}
        if clamp is not None:
            params["linear_beta"] = clamp
        return {"activation": "situglu", "activation_params": params}
    if config.activation == "npu_swiglu_oai":
        return {
            "activation": "swigluoai",
            "activation_clamp": clamp,
            "activation_params": {
                "alpha": 1.702 if alpha is None else alpha,
                "beta": 1.0,
            },
        }
    if config.activation != "silu":
        raise ValueError(f"Unsupported MegaMoE activation {config.activation!r}")
    if clamp is not None:
        return {"activation": "swiglustep", "activation_clamp": clamp}
    limit = config.swiglu_limit
    if limit is not None and limit > 0:
        return {"activation": "swiglu", "activation_clamp": limit}
    return {"activation": "swiglu"}


def _prepare_inputs(x, ids, weights, capacity, is_arch35):
    rows, topk = ids.shape
    ids = ids.to(torch.int32).contiguous()
    weights = weights.float().contiguous()
    active = (ids >= 0).all(dim=-1) & (weights != 0).any(dim=-1)
    # Graph padding can use -1 or repeated expert IDs. The provider requires
    # valid, distinct IDs even for rows with zero routing weights.
    dummy_ids = torch.arange(topk, device=ids.device, dtype=torch.int32)
    ids = torch.where(active[:, None], ids, dummy_ids)
    weights = torch.where(active[:, None], weights, 0)
    if is_arch35:
        x = torch.where(active[:, None], x, 0)
    padded_rows = max(rows, 1) if is_arch35 else capacity
    pad = padded_rows - rows
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        ids = torch.cat((ids, dummy_ids.expand(pad, topk)), dim=0)
        weights = F.pad(weights, (0, 0, 0, pad))
        active = torch.cat((active, active.new_zeros((pad,))))
    # arch35 accepts the local row count and disallows x_active_mask. Keep one
    # zero-weight dummy on an empty rank so URMA can still run the collective.
    return x.contiguous(), ids, weights, None if is_arch35 else active.to(torch.int8)


def _resolve_num_token_non_padded() -> Optional[torch.Tensor]:
    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    return get_bound() if get_bound is not None else None


def _is_arch22_ascendc_active(mega_moe_fn) -> bool:
    if not getattr(mega_moe_fn, "__module__", "").startswith("sgl_kernel_npu"):
        return False
    choice = os.environ.get("SGL_MEGA_MOE_ARCH22_IMPL", "ascendc").strip().lower()
    if choice not in ("ascendc", "auto", "1"):
        return False
    return hasattr(torch.ops.npu, "sgl_mega_moe")


def refresh_mega_moe_operands_after_eplb(model, layer_ids) -> None:
    """Refresh graph-bound W4A8 MegaMoE scale/bias buffers in place after EPLB rebalance."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return
    for layer_id in layer_ids:
        if not (0 <= layer_id < len(layers)):
            continue
        experts = getattr(getattr(layers[layer_id], "mlp", None), "experts", None)
        if not getattr(experts, "_dsv41_a3", False):
            continue
        for prefix in ("w13", "w2"):
            if (
                getattr(experts, f"_prebuilt_mega_moe_{prefix}_operands", None)
                is not None
            ):
                _refresh_arch22_int4_operands(experts, prefix)


def prepare_a3_mega_moe_shared_operands(
    shared_experts,
    routed_scaling_factor: float,
    fused_in_topk: bool,
):
    """Pre-pack W8A8 INT8 FRACTAL_NZ shared-expert weights/scales for A3 SglMegaMoe.

    Zero-copy for weights (reuses NPUW8A8Int8DynamicLinearMethod FRACTAL_NZ tensors).
    Returns (sw1_list, sw2_list, ss1_list, ss2_list, routed_scale) or None if ineligible.
    """
    try:
        mega_moe_fn, _ = _mega_moe_ops()
    except Exception:
        return None
    if not _is_arch22_ascendc_active(mega_moe_fn):
        return None
    gu = getattr(shared_experts, "gate_up_proj", None)
    dn = getattr(shared_experts, "down_proj", None)
    if gu is None or dn is None:
        return None
    w1 = getattr(gu, "weight", None)
    w2 = getattr(dn, "weight", None)
    s1 = getattr(gu, "weight_scale", None)
    s2 = getattr(dn, "weight_scale", None)
    if (
        w1 is None
        or w2 is None
        or s1 is None
        or s2 is None
        or getattr(gu, "bias", None) is not None
        or getattr(dn, "bias", None) is not None
        or w1.dtype != torch.int8
        or w2.dtype != torch.int8
    ):
        return None
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

    nz_fmt = int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ)
    if (
        torch.ops.npu.get_npu_format(w1) != nz_fmt
        or torch.ops.npu.get_npu_format(w2) != nz_fmt
    ):
        return None

    def _pack_int8_scale_i64(st: torch.Tensor) -> torch.Tensor:
        t = st.flatten().float().contiguous().view(torch.int32).to(torch.int64)
        return (t & 0xFFFFFFFF).view(torch.int64).contiguous()

    ss1 = _pack_int8_scale_i64(s1)
    ss2 = _pack_int8_scale_i64(s2)
    routed_scale = 1.0 if fused_in_topk else float(routed_scaling_factor)
    return ([w1], [w2], [ss1], [ss2], routed_scale)


def should_fuse_npu_mega_moe_shared_experts(moe, sbo_enabled: bool) -> bool:
    """Select shared operands for this step only. SBO runs its own shared path."""
    experts = moe.experts
    experts._a3_mega_moe_shared_operands = None
    if (
        sbo_enabled
        or not getattr(experts, "_dsv41_a3", False)
        or not envs.SGLANG_NPU_MEGA_MOE_FUSE_SHARED_EXPERT.get()
        or getattr(experts, "is_draft", False)
        or moe.shared_experts is None
        or not moe._shared_expert_tp1
        or moe.num_fused_shared_experts != 0
    ):
        return False
    modes = getattr(getattr(experts, "dispatcher", None), "moe_ascend_ops_config", None)
    if modes is None:
        return False
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW4A8Int8MoEMethod,
    )
    from sglang.srt.layers.dp_attention import get_is_extend_in_batch
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    is_prefill = get_is_extend_in_batch() or is_in_prefill_graph_scope()
    if (modes.prefill if is_prefill else modes.decode) != "fused_op" or not isinstance(
        getattr(experts, "w2_kernel", None), NPUW4A8Int8MoEMethod
    ):
        return False
    if not hasattr(moe, "_a3_shared_cache"):
        moe._a3_shared_cache = prepare_a3_mega_moe_shared_operands(
            moe.shared_experts,
            moe.routed_scaling_factor,
            moe.routed_scaling_factor_fused_in_topk,
        )
    experts._a3_mega_moe_shared_operands = moe._a3_shared_cache
    return moe._a3_shared_cache is not None


def _can_fast_prepare(
    x: torch.Tensor,
    state: _MegaMoEState,
    config: MoeRunnerConfig,
    is_arch35: bool,
    quantized: bool,
    int4: bool,
    mega_moe_fn,
    num_token_non_padded: Optional[torch.Tensor],
) -> bool:
    if (
        not envs.SGLANG_NPU_MEGA_MOE_FAST_PREP.get()
        or is_arch35
        or not quantized
        or not state.valid_topk_ids
        or state.ep_size < 2
    ):
        return False
    ids, weights = state.topk_ids, state.topk_weights
    if x.dim() != 2 or ids.dim() != 2 or weights.dim() != 2:
        return False
    rows = x.shape[0]
    if not (0 < rows <= state.buffer_capacity):
        return False
    if ids.shape[0] != rows or weights.shape[0] != rows:
        return False
    if ids.shape[1] != weights.shape[1] or not (0 < ids.shape[1] <= config.num_experts):
        return False
    if num_token_non_padded is not None and (
        num_token_non_padded.device != x.device or num_token_non_padded.numel() != 1
    ):
        return False
    return True


def _supports_compact_index_rows(
    state: _MegaMoEState, num_experts: int, topk: int, int4: bool
) -> bool:
    # Mirrors SupportsA3CompactIndexShape(batched=False) in mega_moe_tiling_a2a3.h.
    # Without CompactIndex, A3 legacy peermem offsets derive from local M, so M
    # must stay padded to capacity to keep every EP rank's window layout identical.
    return (
        not int4
        and state.ep_size <= 16
        and 0 < num_experts <= 1024
        and 0 < topk <= 8
        and state.buffer_capacity * topk <= 4096
    )


def _row_indices(rows: int, device: torch.device) -> torch.Tensor:
    key = (device, rows)
    index = _ROW_INDICES.get(key)
    if index is None:
        index = torch.arange(rows, dtype=torch.int32, device=device)
        _ROW_INDICES[key] = index
    return index


def _dummy_ids(topk: int, device: torch.device) -> torch.Tensor:
    key = (device, topk)
    ids = _DUMMY_IDS.get(key)
    if ids is None:
        ids = torch.arange(topk, dtype=torch.int32, device=device)
        _DUMMY_IDS[key] = ids
    return ids


@contextmanager
def a3_verify_mask_scope(bound):
    """Share row masks inside one target pass, as in mega_gate_forward_scope.

    Graph warmup and capture can reuse a ForwardBatch. The comparison must
    be recorded again during capture to read the live count on each replay.
    """
    token = _a3_verify_masks.set((bound, {}))
    try:
        yield
    finally:
        _a3_verify_masks.reset(token)


def _get_active_mask(
    rows: int, num_token_non_padded: torch.Tensor, *, dsv41_a3: bool = False
) -> torch.Tensor:
    # Computed once per ForwardBatch: during full-graph capture the comparison
    # reads the static count buffer, so replay refreshes the shared mask while
    # every MegaMoE layer reuses the same tensor with zero per-layer mask ops.
    scope = _a3_verify_masks.get() if dsv41_a3 else None
    if scope is not None and scope[0] is num_token_non_padded:
        masks = scope[1]
        if rows not in masks:
            indices = _row_indices(rows, num_token_non_padded.device)
            masks[rows] = (indices < num_token_non_padded).to(torch.int8)
        return masks[rows]
    forward_batch = get_forward().forward_batch
    key = (rows, num_token_non_padded.data_ptr())
    if dsv41_a3:
        # A warmup tensor cannot replace the comparison in the captured graph.
        key += (torch.npu.is_current_stream_capturing(),)
    if forward_batch is not None:
        cache = getattr(forward_batch, _MASK_CACHE_ATTR, None)
        if cache is not None and key in cache:
            return cache[key]
    mask = (_row_indices(rows, num_token_non_padded.device) < num_token_non_padded).to(
        torch.int8
    )
    if forward_batch is not None:
        cache = getattr(forward_batch, _MASK_CACHE_ATTR, None)
        if cache is None:
            cache = {}
            setattr(forward_batch, _MASK_CACHE_ATTR, cache)
        cache[key] = mask
    return mask


try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _pad_moe_routing_kernel(
        in_ids_ptr,
        in_w_ptr,
        out_ids_ptr,
        out_w_ptr,
        rows,
        cap,
        topk: _tl.constexpr,
        in_ids_stride,
        in_w_stride,
        BLOCK_ROWS: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        r = pid * BLOCK_ROWS + _tl.arange(0, BLOCK_ROWS)
        k = _tl.arange(0, BLOCK_K)
        rmask = r < cap
        kmask = k < topk
        mask2d = rmask[:, None] & kmask[None, :]
        live = r < rows
        live2d = live[:, None] & kmask[None, :]
        in_id = _tl.load(
            in_ids_ptr + r[:, None] * in_ids_stride + k[None, :],
            mask=live2d,
            other=0,
        )
        in_w = _tl.load(
            in_w_ptr + r[:, None] * in_w_stride + k[None, :],
            mask=live2d,
            other=0.0,
        )
        out_id = _tl.where(live[:, None], in_id.to(_tl.int32), k[None, :].to(_tl.int32))
        out_w = _tl.where(live[:, None], in_w.to(_tl.float32), 0.0)
        _tl.store(out_ids_ptr + r[:, None] * topk + k[None, :], out_id, mask=mask2d)
        _tl.store(out_w_ptr + r[:, None] * topk + k[None, :], out_w, mask=mask2d)

    @_triton.jit
    def _pad_moe_inputs_kernel(
        in_x_ptr,
        out_x_ptr,
        in_ids_ptr,
        in_w_ptr,
        out_ids_ptr,
        out_w_ptr,
        rows,
        cap,
        H: _tl.constexpr,
        topk: _tl.constexpr,
        in_x_stride,
        in_ids_stride,
        in_w_stride,
        w_scale: _tl.constexpr,
        BLOCK_H: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        num_progs = _tl.num_programs(0)
        k = _tl.arange(0, BLOCK_K)
        kmask = k < topk
        h_offs = _tl.arange(0, BLOCK_H)
        zero_h = _tl.zeros((BLOCK_H,), dtype=_tl.bfloat16)
        zero_k = _tl.zeros((BLOCK_K,), dtype=_tl.float32)
        for r in range(pid, cap, num_progs):
            if r < rows:
                in_id = _tl.load(
                    in_ids_ptr + r * in_ids_stride + k, mask=kmask, other=0
                )
                in_w = _tl.load(in_w_ptr + r * in_w_stride + k, mask=kmask, other=0.0)
                _tl.store(out_ids_ptr + r * topk + k, in_id.to(_tl.int32), mask=kmask)
                weight = in_w.to(_tl.float32)
                if w_scale != 1.0:
                    weight = weight * w_scale
                _tl.store(out_w_ptr + r * topk + k, weight, mask=kmask)
                for c in range(0, H, BLOCK_H):
                    cols = c + h_offs
                    cmask = cols < H
                    xv = _tl.load(
                        in_x_ptr + r * in_x_stride + cols,
                        mask=cmask,
                        other=0.0,
                    )
                    _tl.store(out_x_ptr + r * H + cols, xv, mask=cmask)
            else:
                _tl.store(out_ids_ptr + r * topk + k, k.to(_tl.int32), mask=kmask)
                _tl.store(out_w_ptr + r * topk + k, zero_k, mask=kmask)
                for c in range(0, H, BLOCK_H):
                    cols = c + h_offs
                    cmask = cols < H
                    _tl.store(out_x_ptr + r * H + cols, zero_h, mask=cmask)

    _HAS_TRITON_PAD_ROUTING = True
except Exception:
    _HAS_TRITON_PAD_ROUTING = False


def _pad_moe_inputs_triton(
    x: torch.Tensor,
    in_ids: torch.Tensor,
    in_weights: torch.Tensor,
    cap: int,
    w_scale: float = 1.0,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    if (
        not _HAS_TRITON_PAD_ROUTING
        or not x.is_npu
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or x.stride(1) != 1
        or not in_ids.is_npu
        or not in_weights.is_npu
        or in_ids.stride(1) != 1
        or in_weights.stride(1) != 1
    ):
        return None
    rows, hidden = x.shape
    topk = in_ids.shape[1]
    if topk <= 0 or topk > 16 or rows <= 0 or rows >= cap or hidden <= 0:
        return None
    out_x = torch.empty((cap, hidden), dtype=x.dtype, device=x.device)
    out_ids = torch.empty((cap, topk), dtype=torch.int32, device=in_ids.device)
    out_w = torch.empty((cap, topk), dtype=torch.float32, device=in_weights.device)
    block_h = min(2048, _triton.next_power_of_2(hidden))
    block_k = _triton.next_power_of_2(topk)
    grid = (min(cap, 40),)
    _pad_moe_inputs_kernel[grid](
        x,
        out_x,
        in_ids,
        in_weights,
        out_ids,
        out_w,
        rows,
        cap,
        H=hidden,
        topk=topk,
        in_x_stride=x.stride(0),
        in_ids_stride=in_ids.stride(0),
        in_w_stride=in_weights.stride(0),
        w_scale=w_scale,
        BLOCK_H=block_h,
        BLOCK_K=block_k,
    )
    return out_x, out_ids, out_w


def _pad_moe_routing_triton(
    in_ids: torch.Tensor, in_weights: torch.Tensor, cap: int
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    if (
        not _HAS_TRITON_PAD_ROUTING
        or not in_ids.is_npu
        or not in_weights.is_npu
        or in_ids.stride(1) != 1
        or in_weights.stride(1) != 1
    ):
        return None
    rows, topk = in_ids.shape
    if topk <= 0 or topk > 16 or rows <= 0 or rows >= cap:
        return None
    out_ids = torch.empty((cap, topk), dtype=torch.int32, device=in_ids.device)
    out_w = torch.empty((cap, topk), dtype=torch.float32, device=in_weights.device)
    block_rows = 32
    block_k = _triton.next_power_of_2(topk)
    grid = (_triton.cdiv(cap, block_rows),)
    _pad_moe_routing_kernel[grid](
        in_ids,
        in_weights,
        out_ids,
        out_w,
        rows,
        cap,
        topk=topk,
        in_ids_stride=in_ids.stride(0),
        in_w_stride=in_weights.stride(0),
        BLOCK_ROWS=block_rows,
        BLOCK_K=block_k,
    )
    return out_ids, out_w


def _prepare_inputs_fast(
    x: torch.Tensor,
    state: _MegaMoEState,
    num_experts: int,
    int4: bool,
    num_token_non_padded: Optional[torch.Tensor],
    weights_scale: float = 1.0,
    dsv41_a3: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    rows = x.shape[0]
    topk = state.topk_ids.shape[1]

    if not _supports_compact_index_rows(state, num_experts, topk, int4) and (
        rows < state.buffer_capacity
    ):
        if rows == 0:
            cap = state.buffer_capacity
            x = torch.zeros((cap, x.shape[1]), dtype=x.dtype, device=x.device)
            ids = _dummy_ids(topk, x.device).expand(cap, topk).contiguous()
            weights = torch.zeros((cap, topk), dtype=torch.float32, device=x.device)
            fused_all = (x, ids, weights)
        else:
            fused_all = _pad_moe_inputs_triton(
                x,
                state.topk_ids,
                state.topk_weights,
                state.buffer_capacity,
                w_scale=weights_scale,
            )
        if fused_all is not None:
            x, ids, weights = fused_all
        else:
            pad = state.buffer_capacity - rows
            x = F.pad(x, (0, 0, 0, pad))
            fused = _pad_moe_routing_triton(
                state.topk_ids, state.topk_weights, state.buffer_capacity
            )
            if fused is not None:
                ids, weights = fused
            else:
                ids = state.topk_ids.to(torch.int32).contiguous()
                weights = state.topk_weights.float().contiguous()
                ids = torch.cat(
                    (ids, _dummy_ids(topk, ids.device).expand(pad, topk)), dim=0
                )
                weights = F.pad(weights, (0, 0, 0, pad))
            if weights_scale != 1.0:
                weights = weights * weights_scale
        mask_rows = state.buffer_capacity
    else:
        ids = state.topk_ids.to(torch.int32).contiguous()
        weights = state.topk_weights.float()
        if weights_scale != 1.0:
            weights = weights * weights_scale
        weights = weights.contiguous()
        mask_rows = rows

    if num_token_non_padded is not None:
        mask = _get_active_mask(mask_rows, num_token_non_padded, dsv41_a3=dsv41_a3)
    else:
        skey = (x.device, rows, mask_rows)
        mask = _STATIC_ACTIVE_MASKS.get(skey)
        if mask is None:
            mask = torch.zeros((mask_rows,), dtype=torch.int8, device=x.device)
            if rows > 0:
                mask[:rows] = 1
            _STATIC_ACTIVE_MASKS[skey] = mask
    return x.contiguous(), ids, weights, mask


def run_mega_moe(
    x: torch.Tensor, config: MoeRunnerConfig, state: _MegaMoEState
) -> torch.Tensor:
    if state.chunk_count > 1:
        from dataclasses import replace

        cap = state.buffer_capacity
        total_rows = x.shape[0]
        parts = []
        for c in range(state.chunk_count):
            start = c * cap
            if start < total_rows:
                end = min(total_rows, start + cap)
                x_c = x[start:end]
                ids_c = state.topk_ids[start:end]
                w_c = state.topk_weights[start:end]
            else:
                x_c = x.new_empty((0, x.shape[1]))
                ids_c = state.topk_ids.new_empty((0, state.topk_ids.shape[1]))
                w_c = state.topk_weights.new_empty((0, state.topk_weights.shape[1]))
            sub_state = replace(state, topk_ids=ids_c, topk_weights=w_c, chunk_count=1)
            out_c = run_mega_moe(x_c, config, sub_state)
            if start < total_rows:
                parts.append(out_c)
        return torch.cat(parts, dim=0) if parts else x.new_empty((0, x.shape[1]))

    if getattr(config.layer, "_deepgemm_packed", False):
        from sglang.srt.hardware_backend.npu.moe.deepgemm_moe import run_deepgemm_moe

        buffer = _get_symm_buffer(
            config.layer,
            x,
            config,
            state,
            _MXFP8_DISPATCH_QUANT_MODE,
            torch.float8_e4m3fn,
            is_arch35=True,
        )
        return run_deepgemm_moe(x, config, state, buffer)

    mega_moe, _ = _mega_moe_ops()

    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float4_e2m1fn_x2_dtype,
    )
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
        NPUUnquantMoEMethod,
        NPUW4A8Int8MoEMethod,
        NPUW4A8MXFP4MoEMethod,
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    layer = config.layer
    kernel = layer.w2_kernel
    is_arch35 = is_npu_arch35()
    rows = x.shape[0]
    weight_types = {}
    quantized = False
    int4 = False
    if is_arch35 and isinstance(kernel, (NPUMXFP8MoEMethod, NPUW4A8MXFP4MoEMethod)):
        quant_mode, quant_dtype = _MXFP8_DISPATCH_QUANT_MODE, torch.float8_e4m3fn
        w13, s13, b13 = _arch35_expert_args(layer, "w13")
        w2, s2, b2 = _arch35_expert_args(layer, "w2")
        if isinstance(kernel, NPUW4A8MXFP4MoEMethod):
            fp4 = _get_float4_e2m1fn_x2_dtype()
            if type(fp4) is not int:
                raise RuntimeError("MegaMoE W4A8 requires the torch_npu FP4 enum")
            weight_types = {"weight1_type": fp4, "weight2_type": fp4}
    elif not is_arch35 and isinstance(
        kernel, (NPUUnquantMoEMethod, NPUW4A8Int8MoEMethod, NPUW8A8Int8MoEMethod)
    ):
        quantized = not isinstance(kernel, NPUUnquantMoEMethod)
        int4 = isinstance(kernel, NPUW4A8Int8MoEMethod)
        quant_mode, quant_dtype = (2, torch.int8) if quantized else (0, None)
        scale_dtype = (
            torch.int64 if _is_arch22_ascendc_active(mega_moe) else torch.uint64
        )
        w13, s13, b13 = _arch22_expert_args(
            layer, "w13", int4, quantized, scale_dtype=scale_dtype
        )
        w2, s2, b2 = _arch22_expert_args(
            layer, "w2", int4, quantized, scale_dtype=scale_dtype
        )
    else:
        raise NotImplementedError(
            f"ascend_ops fused_op does not support {type(kernel).__name__} "
            f"on {'arch35' if is_arch35 else 'arch22'}"
        )

    shared_kwargs = {}
    routed_scale = 1.0
    dsv41_a3 = getattr(layer, "_dsv41_a3", False)
    if dsv41_a3 and int4 and _is_arch22_ascendc_active(mega_moe):
        shared_ops = getattr(layer, "_a3_mega_moe_shared_operands", None)
        if shared_ops is not None:
            sw1, sw2, ss1, ss2, routed_scale = shared_ops
            shared_kwargs = {
                "shared_l1_weights": sw1,
                "shared_l2_weights": sw2,
                "shared_l1_weights_sf": ss1,
                "shared_l2_weights_sf": ss2,
                "shared_expert_quant_out_dtype": torch.int8,
            }
    num_token_non_padded = _resolve_num_token_non_padded()
    if _can_fast_prepare(
        x,
        state,
        config,
        is_arch35,
        quantized,
        int4,
        mega_moe,
        num_token_non_padded,
    ):
        x, ids, weights, mask = _prepare_inputs_fast(
            x,
            state,
            config.num_experts,
            int4,
            num_token_non_padded,
            weights_scale=routed_scale,
            dsv41_a3=dsv41_a3,
        )
    else:
        x, ids, weights, mask = _prepare_inputs(
            x,
            state.topk_ids,
            state.topk_weights,
            state.buffer_capacity,
            is_arch35,
        )
        if routed_scale != 1.0:
            weights = weights * routed_scale
    if dsv41_a3:
        pending = a3_mhc_pre.get()
        if pending is not None and pending[0] is layer:
            pending[1]()
    output, _ = mega_moe(
        x=x,
        topk_ids=ids,
        topk_weights=weights,
        l1_weights=w13,
        l2_weights=w2,
        sym_buffer=_get_symm_buffer(
            layer, x, config, state, quant_mode, quant_dtype, is_arch35
        ),
        l1_weights_sf=s13,
        l2_weights_sf=s2,
        l1_bias=b13,
        l2_bias=b2,
        x_active_mask=mask,
        **_activation_args(config),
        **weight_types,
        **shared_kwargs,
    )
    return output[:rows]
