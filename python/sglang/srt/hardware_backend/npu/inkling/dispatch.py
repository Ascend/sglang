"""Select the Inkling NPU fallback without importing CUDA JIT."""

from __future__ import annotations

import os
from typing import Any


def use_inkling_npu_path(tensor: Any) -> bool:
    """True for an NPU tensor, or when the CPU fallback is forced for tests.

    ``SGLANG_INKLING_NPU_FALLBACK=1`` exercises the same functions on CPU.
    It does not claim that an Ascend device ran.
    """
    device = getattr(tensor, "device", None)
    if getattr(device, "type", None) == "npu":
        return True
    return os.environ.get("SGLANG_INKLING_NPU_FALLBACK") == "1"
