# SPDX-License-Identifier: Apache-2.0
"""CPU-importable Dots3-Note residency and attention policy.

These helpers do not import CUDA or torch_npu. They describe scheduler
choices. They are not measurements of latency, throughput, or accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FP8_CHECKPOINT = "dots-studio/dots3-note-prev-fp8"
BF16_CHECKPOINT = "dots-studio/dots3-note-prev"
# Existing scheduler split: prefill/extend versus decode.
SCHEDULER_PHASES: tuple[str, str] = ("prefill/extend", "decode")
_DEVICE_MESSAGE = "Dots3 model supports CUDA and Ascend NPU."
_CP_MESSAGE = (
    "Dots3 SWA attention does not support context-parallel prefill yet. "
    "Please disable --enable-prefill-cp."
)


@dataclass(frozen=True)
class ResidencyPlan:
    """Policy for whether a checkpoint can stay resident on one node.

    ``weight_gib`` is only the value the caller passed. This object never
    fills in a weight that was not measured.
    """

    resident: bool
    schedule: str
    checkpoint: str
    phases: tuple[str, ...]
    draft_weight_policy: str
    dtype: str
    weight_gib: float | None
    reason: str | None
    device_count: int
    device_gib: float
    mem_fraction: float


def require_dots3_device(is_cuda_device: bool, is_npu_device: bool) -> None:
    """Allow CUDA and Ascend NPU. Reject every other device."""
    if is_cuda_device or is_npu_device:
        return
    raise RuntimeError(_DEVICE_MESSAGE)


def residency_plan(
    dtype,
    weight_gib,
    device_count,
    device_gib,
    *,
    mem_fraction: float = 0.87,
    draft_weight_policy: str = "share_target",
) -> ResidencyPlan:
    """Decide residency from caller-supplied sizes.

    A draft policy other than ``share_target`` is rejected. A second full
    copy of the model is not the serving plan. The MTP layer reuses the
    target LM head.
    """
    if draft_weight_policy != "share_target":
        raise ValueError(
            f"draft_weight_policy {draft_weight_policy!r} is rejected; "
            "the plan is share_target. A second full copy is not the plan."
        )
    if weight_gib is not None and weight_gib < 0:
        raise ValueError("weight_gib must be non-negative")

    dtype_norm = str(dtype).lower()
    common = {
        "phases": SCHEDULER_PHASES,
        "draft_weight_policy": draft_weight_policy,
        "dtype": dtype_norm,
        "weight_gib": weight_gib,
        "device_count": device_count,
        "device_gib": device_gib,
        "mem_fraction": mem_fraction,
    }
    if dtype_norm == "bf16":
        if weight_gib is None:
            raise ValueError("bf16 weight_gib is required")
        capacity = device_count * device_gib
        if weight_gib > capacity:
            return ResidencyPlan(
                resident=False,
                schedule="fp8_time_sliced",
                checkpoint=FP8_CHECKPOINT,
                reason="bf16_exceeds_node",
                **common,
            )
        return ResidencyPlan(
            resident=True,
            schedule="bf16_within_node",
            checkpoint=BF16_CHECKPOINT,
            reason="bf16_within_node",
            **common,
        )
    if dtype_norm == "fp8":
        if weight_gib is None:
            return ResidencyPlan(
                resident=False,
                schedule="fp8_time_sliced_unmeasured",
                checkpoint=FP8_CHECKPOINT,
                reason="fp8_weight_unmeasured",
                **common,
            )
        budget = device_count * device_gib * mem_fraction
        fits = weight_gib <= budget
        return ResidencyPlan(
            resident=fits,
            schedule="fp8_time_sliced",
            checkpoint=FP8_CHECKPOINT,
            reason="fp8_within_budget" if fits else "fp8_exceeds_budget",
            **common,
        )
    raise ValueError(f"unsupported dtype {dtype!r}")


def _is_fa3_like(name: str) -> bool:
    # "fa3" is the historical label. Class names contain "flashattention".
    # Ascend uses that same prefill/decode split.
    return "flashattention" in name or name == "fa3" or "ascend" in name


def stored_attention_backend(backend_name: str, *, use_nsa: bool) -> str:
    """Label stored on the attention module for later forward branches.

    Ascend is stored as ``fa3`` so the existing MLA / MHA math runs and
    delegates to the wrapped attention backend.
    """
    name = str(backend_name).lower()
    if _is_fa3_like(name):
        return "fa3"
    if "flashmla" in name:
        return "flashmla"
    if "triton" in name:
        return "triton"
    if "sparse" in name or use_nsa:
        return "nsa"
    raise NotImplementedError(
        f"Unsupported Dots3 attention backend: {backend_name}"
    )


def select_attn_path(
    backend_name,
    *,
    use_swa: bool,
    is_decode_or_idle: bool,
    is_target_verify: bool,
    is_draft_extend_v2: bool,
    is_extend_without_speculative: bool,
    is_context_parallel_extend: bool,
    use_nsa: bool,
) -> str:
    """Return ``MLA``, ``SWA_MHA``, or ``MHA_CHUNKED_KV``.

    FlashAttention and Ascend share the prefill chunked / SWA-MHA versus
    decode absorbed-MLA split. Other known backends stay on MLA.
    """
    if use_swa and is_context_parallel_extend:
        raise NotImplementedError(_CP_MESSAGE)

    name = str(backend_name).lower()
    if _is_fa3_like(name):
        if use_swa:
            if is_decode_or_idle or is_target_verify or is_draft_extend_v2:
                return "MLA"
            return "SWA_MHA"
        if is_extend_without_speculative:
            return "MHA_CHUNKED_KV"
        return "MLA"
    if "flashmla" in name or "triton" in name or "sparse" in name or use_nsa:
        return "MLA"
    raise NotImplementedError(
        f"Unsupported Dots3 attention backend: {backend_name}"
    )


def sliding_window_write_index(positions, window) -> torch.Tensor:
    """Map each token position to its slot inside a sliding window.

    Slot ``p % window`` for ``p >= 0``. This is the CPU-testable cache-update
    rule. It is not a measured device kernel.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError("window must be a positive int")
    if not torch.is_tensor(positions):
        positions = torch.as_tensor(positions)
    if positions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("positions must be an integer tensor")
    if (positions < 0).any().item():
        raise ValueError("positions must be non-negative")
    return (positions % window).to(dtype=torch.long).contiguous()
