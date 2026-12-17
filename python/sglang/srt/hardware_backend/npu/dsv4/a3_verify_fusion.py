# SPDX-License-Identifier: Apache-2.0
"""Request-major A3 target-verify specialization of kernels/ops/embeddings/engram_hash.py."""

import torch
import triton
import triton.language as tl


@triton.jit
def _a3_verify_hash(
    ids,
    positions,
    slots,
    hist,
    mapping,
    mult,
    primes,
    offsets,
    out,
    pad,
    image,
    shift,
    vocab,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    MM: tl.constexpr,
):
    row = tl.program_id(0)
    off = tl.arange(0, TILE)
    t = row * WIDTH + off
    slot = tl.load(slots + row).to(tl.int32)
    pos = tl.load(positions + t, mask=off < WIDTH, other=0).to(tl.int32)
    blocked = tl.full((TILE,), 0, tl.int32)
    x0 = tl.full((TILE,), 0, tl.int64)
    x1 = tl.full((TILE,), 0, tl.int64)
    heads = tl.arange(0, 8)
    for j in tl.static_range(4):
        current = tl.load(ids + t - j, mask=(off < WIDTH) & (off >= j), other=0)
        prior = tl.load(hist + slot * 3 + 3 + off - j, mask=off < j, other=0)
        # Scheduler placeholders may not fit in int32 before conversion.
        if MM:
            current = tl.where(current >= shift, image, current)
        tok = tl.where(off < j, prior, current.to(tl.int32))
        blocked = tl.where(pos < j, 1, blocked)
        if MM:
            tok = tl.where(tok >= shift, image, tok)
            blocked = tl.where(tok == image, 1, blocked)
        # Match tensor indexing for negative entries. Keep all gathers in bounds.
        tok = tl.where(tok < 0, tok + vocab, tok)
        comp = tl.load(mapping + tok, mask=(tok >= 0) & (tok < vocab), other=0).to(
            tl.int32
        )
        key = tl.where(blocked != 0, pad, comp).to(tl.int64)
        x0 = x0 ^ (key * tl.load(mult + j))
        x1 = x1 ^ (key * tl.load(mult + 4 + j))
        if j > 0:
            index = (j - 1) * 8 + heads
            p0 = tl.load(primes + index)
            p1 = tl.load(primes + 24 + index)
            a = x0[:, None] % p0[None, :] + tl.load(offsets + index)[None, :]
            b = x1[:, None] % p1[None, :] + tl.load(offsets + 24 + index)[None, :]
            start = t[:, None] * 48 + index[None, :]
            tl.store(out + start, a, mask=off[:, None] < WIDTH)
            tl.store(out + start + 24, b, mask=off[:, None] < WIDTH)


def hash_verify(h, ids, pos, slots, block, mm_pad_shift):
    # Only the checkpoint's fixed 4-gram, 2 layer, 8 head layout. No history
    # is written here. Commit still happens exactly once, after acceptance.
    if (
        not 4 <= block <= 8
        or not 0 < slots.numel() <= 128
        or ids.device.type != "npu"
        or ids.shape != (slots.numel() * block,)
        or pos.shape != ids.shape
        or slots.ndim != 1
        or h.history.ndim != 2
        or h.history.shape[1] != 3
        or h.history.dtype != torch.int32
        or h.multipliers.shape != (2, 4)
        or h.primes.shape != (2, 3, 8)
        or h.offsets.shape != (2, 24)
        or h.token_map.ndim != 1
        or h.token_map.numel() >= mm_pad_shift
        or any(t.dtype not in (torch.int32, torch.int64) for t in (slots, ids, pos))
        or any(
            t.dtype != torch.int64
            for t in (h.multipliers, h.primes, h.offsets, h.token_map)
        )
        or any(
            t.device != ids.device or not t.is_contiguous()
            for t in (
                ids,
                pos,
                slots,
                h.history,
                h.token_map,
                h.multipliers,
                h.primes,
                h.offsets,
            )
        )
    ):
        return None
    result = h.new_hash_ids(ids)
    image = h.image_token_id
    _a3_verify_hash[(slots.numel(),)](
        ids,
        pos,
        slots,
        h.history,
        h.token_map,
        h.multipliers,
        h.primes,
        h.offsets,
        result,
        int(h.pad_id),
        -1 if image is None else image,
        mm_pad_shift,
        h.token_map.numel(),
        WIDTH=block,
        TILE=triton.next_power_of_2(block),
        MM=image is not None,
    )
    return result


def greedy_verify(candidates, logits, prefix_lens):
    """Reuse the static greedy accept kernel without folding the whole DP graph."""
    from sglang.kernels.ops.sampling import argmax as sampling_argmax
    from sglang.kernels.ops.speculative.dspark.static_accept_tail import (
        _static_accept_tail_triton,
    )
    from sglang.srt.speculative.dspark_components.dspark_verify import AcceptOuts

    batch, width = candidates.shape
    if (
        candidates.device.type != "npu"
        or candidates.dtype != torch.int64
        or not candidates.is_contiguous()
        or not 3 <= width <= 9
        or batch == 0
        or logits is None
        or logits.ndim != 2
        or logits.shape[0] != batch * width
        or prefix_lens.shape != (batch,)
        or prefix_lens.dtype not in (torch.int32, torch.int64)
        or not prefix_lens.is_contiguous()
        or not logits.device == prefix_lens.device == candidates.device
    ):
        return None
    predict = sampling_argmax(logits).contiguous().view(-1)
    out = AcceptOuts(
        correct_len=prefix_lens.new_empty(batch, dtype=torch.int32),
        bonus=prefix_lens.new_empty(batch, dtype=torch.int64),
        cap_trim_lens=prefix_lens.new_empty(batch, dtype=torch.int32),
        commit_lens=prefix_lens.new_empty(batch, dtype=torch.int32),
        new_seq_lens=torch.empty_like(prefix_lens),
        out_tokens=torch.empty_like(candidates),
    )
    _static_accept_tail_triton(
        candidates=candidates,
        target_predict=predict,
        seq_lens=prefix_lens,
        # The gated draft KV store is off. Both pointer slots are unused.
        verify_lens=prefix_lens,
        gate=prefix_lens,
        correct_len_out=out.correct_len,
        bonus_out=out.bonus,
        cap_trim_lens_out=out.cap_trim_lens,
        commit_lens_out=out.commit_lens,
        new_seq_lens_out=out.new_seq_lens,
        out_tokens_out=out.out_tokens,
        simulated_correct_len=None,
        bonus_parts=None,
        gated_commit_lens_out=None,
    )
    return out
