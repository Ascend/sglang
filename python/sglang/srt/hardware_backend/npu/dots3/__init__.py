# SPDX-License-Identifier: Apache-2.0
"""Dots3 Ascend helpers. Re-exports pure functions only; no torch_npu."""

from sglang.srt.hardware_backend.npu.dots3.plan import (
    require_dots3_device,
    residency_plan,
    select_attn_path,
    sliding_window_write_index,
    stored_attention_backend,
)

__all__ = [
    "require_dots3_device",
    "residency_plan",
    "select_attn_path",
    "sliding_window_write_index",
    "stored_attention_backend",
]
