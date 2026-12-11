"""Ascend NPU fallbacks for Inkling ShortConv, prologue, residual fusion, and MoE.

These paths run the kernel contracts in PyTorch so a machine without CUDA JIT
can execute them. CUDA entry points stay in place and are used unless the
tensor device is ``npu`` or ``SGLANG_INKLING_NPU_FALLBACK=1``.
"""

from sglang.srt.hardware_backend.npu.inkling.dispatch import use_inkling_npu_path

__all__ = ["use_inkling_npu_path"]
