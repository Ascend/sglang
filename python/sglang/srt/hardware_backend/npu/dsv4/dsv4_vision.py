"""Pure-PyTorch vision preprocessing for DeepSeek-V4 on Ascend.

No ``torch_npu`` import: this module must load on CPU. Resize matches the
separable antialiased bicubic used by ``F.interpolate(..., mode="bicubic",
align_corners=False, antialias=True)`` and Pillow ``Image.BICUBIC``.
"""

from __future__ import annotations

import numbers

import torch
import torch.nn.functional as F


def _keys_cubic_kernel(x: torch.Tensor, a: float = -0.75) -> torch.Tensor:
    """Keys cubic convolution.

    ``a=-0.75`` is the unfiltered kernel (``F.interpolate`` without
    antialias). Antialiased resampling, including Pillow ``Image.BICUBIC``
    and ``F.interpolate(..., antialias=True)``, uses ``a=-0.5``.
    """
    ax = x.abs()
    weights = torch.zeros_like(ax)
    near = ax <= 1
    far = (ax > 1) & (ax < 2)
    weights = torch.where(
        near, ((a + 2) * ax.pow(3) - (a + 3) * ax.pow(2) + 1), weights
    )
    weights = torch.where(
        far,
        (a * ax.pow(3) - 5 * a * ax.pow(2) + 8 * a * ax - 4 * a),
        weights,
    )
    return weights


def _cubic_weights_1d(
    in_size: int, out_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Separable antialiased bicubic taps for one axis.

    Returns ``(indices, weights)`` with ``indices`` shaped ``(out_size, k)``
    and each weight row summing to 1. Indices are clamped only after the
    kernel distance is evaluated. Taps outside ``[0, in_size)`` stay at
    weight 0 and are dropped by the following normalize, which is what
    ``F.interpolate`` does (it clips the window, it does not fold those taps
    onto the edge pixel).

    The tables are built on CPU. ``ksize`` is a Python int from that host
    tensor, then both tables are copied to ``device`` once. Calling
    ``.item()`` on the NPU copy would synchronize the device for a few
    dozen taps.
    """
    if in_size <= 0 or out_size <= 0:
        raise ValueError(
            f"in_size and out_size must be positive, got in_size={in_size}, out_size={out_size}"
        )
    scale = in_size / out_size
    if scale > 1.0:
        support = 2.0 * scale
        inv_scale = 1.0 / scale
    else:
        support = 2.0
        inv_scale = 1.0
    # Pillow / PyTorch antialias center: (out_idx + 0.5) * scale - 0.5.
    host = torch.device("cpu")
    center = (
        torch.arange(out_size, device=host, dtype=torch.float32) + 0.5
    ) * scale - 0.5
    xmin = torch.floor(center - support + 0.5)
    xmax = torch.floor(center + support + 0.5)
    ksize = int((xmax - xmin).max().item()) + 1
    sample_pos = (
        xmin[:, None] + torch.arange(ksize, device=host, dtype=torch.float32)[None, :]
    )
    # a=-0.5 matches antialias=True. The default a=-0.75 does not.
    weights = _keys_cubic_kernel((center[:, None] - sample_pos) * inv_scale, a=-0.5)
    outside = (
        (sample_pos > xmax[:, None]) | (sample_pos < 0) | (sample_pos > (in_size - 1))
    )
    weights = weights.masked_fill(outside, 0)
    indices = sample_pos.clamp(0, in_size - 1).long()
    denom = weights.sum(dim=-1, keepdim=True)
    # Keep nonzero rows exact. A zero denominator is left unnormalized.
    safe = torch.where(denom != 0, denom, torch.ones_like(denom))
    weights = torch.where(denom != 0, weights / safe, weights)
    if isinstance(device, str):
        device = torch.device(device)
    device_type = (
        device.type
        if isinstance(device, torch.device)
        else getattr(device, "type", "cpu")
    )
    if device_type != "cpu":
        indices = indices.to(device)
        weights = weights.to(device)
    return indices, weights


def _resize_axis_bicubic_aa(x: torch.Tensor, out_size: int, dim: int) -> torch.Tensor:
    """1D antialiased bicubic along ``dim`` of a float32 ``(1, 3, H, W)`` tensor."""
    if x.shape[dim] == out_size:
        return x
    in_size = x.shape[dim]
    indices, weights = _cubic_weights_1d(in_size, out_size, x.device)
    moved = x.movedim(dim, -1)
    gathered = moved[..., indices]
    resized = (gathered * weights).sum(dim=-1)
    return resized.movedim(-1, dim).round().clamp_(0, 255)


def _is_plan_int(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, numbers.Integral)


def _plan_int(
    plan: dict, name: str, *, positive: bool = False, nonnegative: bool = False
) -> int:
    try:
        value = plan[name]
    except KeyError as exc:
        raise ValueError(f"plan is missing {name!r}") from exc
    if not _is_plan_int(value):
        raise ValueError(f"plan[{name!r}] must be an integer, got {value!r}")
    value = int(value)
    if positive and value <= 0:
        raise ValueError(f"plan[{name!r}] must be positive, got {value}")
    if nonnegative and value < 0:
        raise ValueError(f"plan[{name!r}] must be non-negative, got {value}")
    return value


def materialize_image_npu(pixels: torch.Tensor, plan: dict) -> torch.Tensor:
    """Resize, pad, normalize, and patchify without ``F.interpolate``.

    Width is resized before height. Each pass rounds and clamps to uint8,
    matching the separable PIL / ``materialize_image_gpu`` path. Padding is
    127. Output is ``(n_vit_h * n_vit_w, 3, patch, patch)`` in bfloat16.
    """
    if (
        pixels.ndim != 3
        or pixels.shape[0] != 3
        or pixels.shape[1] <= 0
        or pixels.shape[2] <= 0
    ):
        raise ValueError(
            "pixels must have shape (3, H, W) with H > 0 and W > 0, "
            f"got {tuple(pixels.shape)}"
        )
    height = _plan_int(plan, "height", positive=True)
    width = _plan_int(plan, "width", positive=True)
    resize_h = _plan_int(plan, "resize_h", positive=True)
    resize_w = _plan_int(plan, "resize_w", positive=True)
    patch_size = _plan_int(plan, "patch_size", positive=True)
    top = _plan_int(plan, "top", nonnegative=True)
    left = _plan_int(plan, "left", nonnegative=True)
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"plan height ({height}) and width ({width}) must be divisible "
            f"by patch_size ({patch_size})"
        )
    if top + resize_h > height or left + resize_w > width:
        raise ValueError(
            f"resize window ({resize_h}, {resize_w}) at offset ({top}, {left}) "
            f"does not fit canvas ({height}, {width})"
        )

    x = pixels.unsqueeze(0).float()
    x = _resize_axis_bicubic_aa(x, resize_w, -1)
    x = _resize_axis_bicubic_aa(x, resize_h, -2)
    x = F.pad(
        x,
        (left, width - resize_w - left, top, height - resize_h - top),
        value=127,
    )
    x = ((x / 255.0 - 0.5) / 0.5).to(torch.bfloat16)
    n_vit_h, n_vit_w = height // patch_size, width // patch_size
    return (
        x.reshape(3, n_vit_h, patch_size, n_vit_w, patch_size)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_vit_h * n_vit_w, 3, patch_size, patch_size)
    )


def pack_dsv4_vision_inputs(
    patches_list: list[torch.Tensor],
    grids: list[tuple[int, int]],
    rope_dim: int,
    rope_theta: float,
    get_cos_sin_fn,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int], int]:
    """Pack per-image patches and 2D RoPE into one vision forward.

    ``cu_seqlens`` is CPU int32 ``[0, len0, len0+len1, ...]``.
    ``actual_seq_lengths_cpu`` is ``cu_seqlens[1:]`` (cumulative ends, the
    layout Ascend FIA reads). ``max_seqlen`` is the longest image, not the
    packed total.
    """
    if not patches_list:
        raise ValueError("patches_list must be non-empty")
    if len(patches_list) != len(grids):
        raise ValueError(
            f"patches_list length ({len(patches_list)}) != grids length ({len(grids)})"
        )
    device = patches_list[0].device
    lengths: list[int] = []
    for index, (patches, (n_h, n_w)) in enumerate(zip(patches_list, grids)):
        if not (_is_plan_int(n_h) and int(n_h) > 0) or not (
            _is_plan_int(n_w) and int(n_w) > 0
        ):
            raise ValueError(
                f"grids[{index}] must be positive integers, got {(n_h, n_w)!r}"
            )
        if patches.device != device:
            raise ValueError(
                f"patches_list[{index}] is on {patches.device}, expected {device}"
            )
        n_h, n_w = int(n_h), int(n_w)
        expected = n_h * n_w
        if patches.shape[0] != expected:
            raise ValueError(
                f"patches_list[{index}] has {patches.shape[0]} tokens, "
                f"expected {n_h}*{n_w}={expected}"
            )
        lengths.append(expected)
    packed_patches = torch.cat(list(patches_list), dim=0)
    cos_parts = []
    sin_parts = []
    for n_h, n_w in grids:
        cos_i, sin_i = get_cos_sin_fn(n_h, n_w, rope_dim, rope_theta)
        cos_parts.append(cos_i.to(device))
        sin_parts.append(sin_i.to(device))
    cos = torch.cat(cos_parts, dim=0)
    sin = torch.cat(sin_parts, dim=0)

    cu_seqlens = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    actual_seq_lengths_cpu = cu_seqlens[1:].tolist()
    max_seqlen = max(lengths)
    return (
        packed_patches,
        cos,
        sin,
        cu_seqlens,
        actual_seq_lengths_cpu,
        max_seqlen,
    )
