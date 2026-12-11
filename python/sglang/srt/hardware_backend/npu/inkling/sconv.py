"""PyTorch ShortConv for Inkling. Numerics follow the CUDA kernel comments.

causal_conv1d matches ``kernels/jit/csrc/inkling/causal_conv1d.cuh``.
update / decode / gather / draft-extend match the sibling headers. fp32
accumulation, then a cast back to the input dtype. Cache copies stay
bit-exact selects.
"""

from __future__ import annotations

import torch


def _as_float(value: torch.Tensor) -> torch.Tensor:
    return value.float()


def _pad_slot(index: int) -> bool:
    return index < 0


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_mask: torch.Tensor,
    safe_idx: torch.Tensor,
    cu: torch.Tensor,
    si: torch.Tensor,
    activation: str | None = None,
    use_residual: bool = True,
    is_decode: bool = False,
) -> torch.Tensor:
    """Depthwise causal conv1d over a packed ``[T, D]`` stream.

    For token ``t`` in sequence ``s`` and tap ``iw`` in ``0..W-1``,
    ``shifted = t - (W - 1) + iw``. In-sequence history reads ``x``. A prefix
    before the sequence reads ``cache[slot, prefix]``, multiplied by
    ``cache_mask[s]`` unless ``is_decode``. The current tap is always ``x[t]``.
    Optional SiLU, then optional residual add of ``x[t]``.
    """
    if activation == "swish":
        activation = "silu"
    tokens = x.shape[0]
    if tokens == 0:
        return torch.empty_like(x)

    width = weight.shape[1]
    use_silu = activation in ("silu", "swish")
    x_f = _as_float(x)
    weight_f = _as_float(weight)
    cache_f = _as_float(sconv_cache)
    seq = si.to(dtype=torch.int64)
    bos = cu.to(dtype=torch.int64)[seq]
    slot = safe_idx.to(dtype=torch.int64)[seq]
    mask = cache_mask.reshape(-1).to(dtype=torch.float32)[seq]
    positions = torch.arange(tokens, device=x.device)
    acc = torch.zeros_like(x_f)

    for iw in range(width):
        if iw == width - 1:
            tap = x_f
        else:
            shifted = positions - (width - 1) + iw
            in_seq = shifted >= bos
            tap = torch.zeros_like(x_f)
            valid = in_seq & (shifted >= 0) & (shifted < tokens)
            if bool(valid.any()):
                tap[valid] = x_f[shifted[valid]]
            prefix_pos = shifted - bos + (width - 1)
            use_cache = (~in_seq) & (prefix_pos >= 0) & (prefix_pos < (width - 1))
            if bool(use_cache.any()):
                chosen = slot[use_cache]
                live = chosen >= 0
                # Negative PAD slots must be clamped so indexing does not wrap.
                gathered = cache_f[chosen.clamp(min=0), prefix_pos[use_cache]]
                gathered = torch.where(
                    live.unsqueeze(-1), gathered, torch.zeros_like(gathered)
                )
                if not is_decode:
                    gathered = gathered * mask[use_cache].unsqueeze(-1)
                tap[use_cache] = tap[use_cache] + gathered
        acc = acc + tap * weight_f[:, iw]

    if use_silu:
        acc = acc * torch.sigmoid(acc)
    if use_residual:
        acc = acc + x_f
    return acc.to(dtype=x.dtype)


def update_sconv_cache(
    x: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Shift each sequence cache to the last ``W-1`` virtual rows.

    Virtual stream is gated old state followed by ``x[start:end]``. PAD
    (``cache_indices == -1``) and empty ranges are left untouched.
    """
    width_m1 = sconv_cache.shape[1]
    batch = cache_indices.shape[0]
    for seq in range(batch):
        slot = int(cache_indices[seq])
        start = int(query_start_loc[seq])
        end = int(query_start_loc[seq + 1])
        qlen = end - start
        if _pad_slot(slot) or qlen <= 0:
            continue
        old = sconv_cache[slot].clone()
        has_state = bool(has_initial_state[seq])
        new = old.clone()
        for col in range(width_m1):
            if qlen >= (width_m1 - col):
                new[col] = x[end - width_m1 + col]
            else:
                src = col + qlen
                new[col] = old[src] if has_state else torch.zeros_like(old[src])
        sconv_cache[slot] = new


def fused_gather_scatter_to_sconv_cache(
    hidden_states: torch.Tensor,
    sconv_cache: torch.Tensor,
    track_conv_indices: torch.Tensor,
    mask: torch.Tensor,
    dst_indices: torch.Tensor,
) -> None:
    """Copy ``hidden_states[track[b, w]]`` into ``sconv_cache[dst[b], w]``."""
    width_m1 = sconv_cache.shape[1]
    for seq in range(dst_indices.shape[0]):
        if not bool(mask.reshape(-1)[seq]):
            continue
        slot = int(dst_indices[seq])
        if _pad_slot(slot):
            continue
        for col in range(width_m1):
            row = int(track_conv_indices[seq, col])
            sconv_cache[slot, col] = hidden_states[row]


def fused_causal_conv1d_update_decode(
    x: torch.Tensor,
    weight: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    cache_mask: torch.Tensor,
    activation: str | None = None,
    use_residual: bool = True,
    track_mask: torch.Tensor | None = None,
    track_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode conv plus in-place cache shift. One token per sequence.

    History taps are multiplied by ``cache_mask[t]``. The new window is
    ``cache[iw + 1] * mask`` and the current token in the last column.
    """
    if activation == "swish":
        activation = "silu"
    tokens, _channels = x.shape
    width = weight.shape[1]
    use_silu = activation in ("silu", "swish")
    y = torch.empty_like(x)
    mask = cache_mask.reshape(-1).to(dtype=torch.float32)
    x_f = _as_float(x)
    weight_f = _as_float(weight)
    do_track = track_mask is not None
    for token in range(tokens):
        slot = int(cache_indices.reshape(-1)[token])
        scale = mask[token]
        if _pad_slot(slot):
            history = x_f.new_zeros((width - 1, x.shape[1]))
        else:
            history = _as_float(sconv_cache[slot]) * scale
        acc = x_f[token] * weight_f[:, width - 1]
        for iw in range(width - 1):
            acc = acc + history[iw] * weight_f[:, iw]
        if use_silu:
            acc = acc * torch.sigmoid(acc)
        if use_residual:
            acc = acc + x_f[token]
        y[token] = acc.to(dtype=x.dtype)
        if _pad_slot(slot):
            continue
        old = sconv_cache[slot].clone()
        new = old.clone()
        for iw in range(width - 1):
            if iw < width - 2:
                new[iw] = old[iw + 1] * scale
            else:
                new[iw] = x[token]
        sconv_cache[slot] = new
        if do_track and bool(track_mask.reshape(-1)[token]):
            track_slot = int(track_indices[token])
            if not _pad_slot(track_slot):
                sconv_cache[track_slot] = new
    return y


def fused_draft_extend_sconv_cache(
    hidden_states: torch.Tensor,
    sconv_cache: torch.Tensor,
    cache_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    draft_token_num: int,
    do_tracking: bool = False,
    crossed: torch.Tensor | None = None,
    track_step: torch.Tensor | None = None,
    mamba_track_indices: torch.Tensor | None = None,
) -> None:
    """Write the ``W-1`` window of ``[cache ++ draft]`` at ``num_accepted``."""
    width_m1 = sconv_cache.shape[1]
    draft_tokens = int(draft_token_num)
    batch = cache_indices.shape[0]
    for seq in range(batch):
        slot = int(cache_indices[seq])
        if _pad_slot(slot):
            continue
        accepted = int(num_accepted_tokens[seq])
        old = sconv_cache[slot].clone()
        new = old.clone()
        base = seq * draft_tokens
        for col in range(width_m1):
            src = accepted + col
            if src < width_m1:
                new[col] = old[src]
            else:
                row = base + (src - width_m1)
                new[col] = hidden_states[row]
        sconv_cache[slot] = new
        if (
            do_tracking
            and crossed is not None
            and bool(crossed.reshape(-1)[seq])
            and track_step is not None
            and mamba_track_indices is not None
        ):
            track_slot = int(mamba_track_indices[seq])
            if _pad_slot(track_slot):
                continue
            step = int(track_step[seq])
            tracked = old.clone()
            for col in range(width_m1):
                src = step + col
                if src < width_m1:
                    tracked[col] = old[src]
                else:
                    row = base + (src - width_m1)
                    tracked[col] = hidden_states[row]
            sconv_cache[track_slot] = tracked
