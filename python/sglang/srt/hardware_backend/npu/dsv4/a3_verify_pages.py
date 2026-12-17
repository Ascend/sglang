# SPDX-License-Identifier: Apache-2.0
"""Compact logical and physical page IDs for the A3 DSpark verify indexer."""

import torch
import triton
import triton.language as tl

from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
    A3CandidatePagePlan,
)

try:
    from triton.language.extra.cann import extension as tx
except ImportError:
    tx = None


@triton.jit
def _compact_pages(
    ids_ptr,
    pagetable_ptr,
    bounds_ptr,
    lengths_ptr,
    logical_ptr,
    physical_ptr,
    used_ptr,
    launch_ptr,
    request_ptr,
    end_ptr,
    rows,
    requests,
    pages,
    page_stride,
    num_key_pages,
    WIDTH: tl.constexpr,
    REQS: tl.constexpr,
):
    # Use vector gathers on a contiguous local copy of the page table.
    q = tl.arange(0, REQS)
    offsets = tl.load(bounds_ptr + q + 1, mask=q < requests, other=2147483647)
    rid = tl.arange(0, WIDTH)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        owner = tl.sum((row >= offsets).to(tl.int32), axis=0)
        safe = tl.minimum(requests - 1, owner)
        n = tl.load(lengths_ptr + safe)
        start_next = tl.load(bounds_ptr + safe + 1)
        visible = tl.maximum(0, tl.where(owner < requests, n - start_next + row + 1, 0))
        base = row * WIDTH
        ids = tl.load(ids_ptr + base + rid)
        valid = (ids >= 0) & (ids < pages * 8)
        block = tl.where(valid, ids, 0)
        table = tl.load(
            pagetable_ptr + safe * page_stride + rid, mask=rid < pages, other=-1
        )
        real = tl.gather(table, block >> 3, axis=0)
        valid = valid & (block * 8 < visible) & (real >= 0) & (real < num_key_pages)
        full = valid & (block * 8 + 8 <= visible)
        # Sort the original ordinals to keep LI order within each group.
        # One partial page may follow all complete pages. Padding stays zero.
        group = tl.where(full, 0, tl.where(valid, WIDTH, 2 * WIDTH))
        order = tx.sort((rid + group).to(tl.float32), dim=0).to(tl.int32)
        idx = order & (WIDTH - 1)
        count = tl.sum(full.to(tl.int32), axis=0)
        partial = tl.max(tl.where(valid & (~full), visible - block * 8, 0), axis=0)
        keep = rid < count + (partial > 0).to(tl.int32)
        virtual = real * 8 + (block & 7)
        tl.store(
            logical_ptr + base + rid, tl.where(keep, tl.gather(block, idx, axis=0), 0)
        )
        tl.store(
            physical_ptr + base + rid,
            tl.where(keep, tl.gather(virtual, idx, axis=0), 0),
        )
        used = count * 16 + partial * 2
        tl.store(used_ptr + row, used)
        tl.store(launch_ptr + row, tl.maximum(1, used))
        tl.store(request_ptr + row, safe.to(tl.int64))
        tl.store(end_ptr + row, visible)


def try_compact_pages(blocks, bounds, lengths, table, key_pages):
    """Return None when the runtime geometry is unsupported."""
    if (
        not hasattr(tx, "sort")
        or bounds is None
        or blocks.ndim != 3
        or blocks.shape[1:] != (1, 2048)
        or blocks.shape[0] == 0
        or lengths.ndim != 1
        or not 0 < lengths.numel() <= 64
        or bounds.shape != (lengths.numel() + 1,)
        or table.ndim != 2
        or table.shape[0] != lengths.numel()
        or not 0 < table.shape[1] <= 2048
        or not 0 < key_pages <= 4096
        or table.stride(1) != 1
        or not all(
            v.dtype == torch.int32 and v.device == blocks.device
            for v in (blocks, bounds, lengths, table)
        )
        or not all(v.is_contiguous() for v in (blocks, bounds, lengths))
        or blocks.device.type != "npu"
    ):
        return None
    rows = blocks.shape[0]
    off = torch.arange(rows + 1, dtype=torch.int32, device=blocks.device)
    used = torch.empty_like(off[:-1])
    launch = torch.empty_like(used)
    owner = torch.empty_like(used, dtype=torch.int64)
    visible = torch.empty_like(used)
    logical = blocks.new_empty((rows, 2048))
    physical = blocks.new_empty((rows, 2048))
    _compact_pages[(min(rows, 40),)](
        blocks,
        table,
        bounds,
        lengths,
        logical,
        physical,
        used,
        launch,
        owner,
        visible,
        rows,
        lengths.numel(),
        table.shape[1],
        table.stride(0),
        key_pages,
        WIDTH=2048,
        REQS=64,
    )
    return A3CandidatePagePlan(
        key_pages, logical, physical, off, used, launch, owner, visible
    )


@triton.jit
def _draft_window_kernel(
    lens,
    context,
    out,
    out_lengths,
    rows,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    cols = tl.arange(0, TILE)
    for i in range(tl.program_id(0), rows, tl.num_programs(0)):
        r = i // BLOCK
        n = tl.load(lens + r)
        keep = tl.load(context + r)
        # The visible window and the new block form one contiguous interval.
        # With a stale PD lower bound the window is empty, starting at n.
        value = tl.where(cols < keep + BLOCK, n - keep + cols, -1)
        tl.store(out + i * WIDTH + cols, value, mask=cols < WIDTH)
        tl.store(out_lengths + i, tl.where(n > 0, keep + BLOCK, 0))


def draft_window(lens, context, block, width):
    rows = lens.numel() * block
    out = lens.new_empty((rows, width))
    lengths = lens.new_empty((rows,))
    _draft_window_kernel[(min(40, rows),)](
        lens.contiguous(),
        context.contiguous(),
        out,
        lengths,
        rows,
        BLOCK=block,
        WIDTH=width,
        TILE=triton.next_power_of_2(width),
    )
    return out, lengths


@triton.jit
def _unpack_selected(
    selected,
    used_rows,
    logical,
    result,
    rows,
):
    src = tl.arange(0, 1024)
    dst = tl.arange(0, 512)
    tbl = tl.arange(0, 2048)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        used = tl.load(used_rows + row)
        source = tl.load(selected + row * 1024 + src)
        table = tl.load(logical + row * 2048 + tbl)
        keep = (source >= 0) & (source < used) & ((source & 1) == 0)
        # Sort unique source ordinals, never the scores. Invalid entries trail.
        keys = tl.where(keep, src, src + 1024)
        order = tx.sort(keys.to(tl.float32), dim=0, descending=False).to(tl.int32)
        idx = tl.gather(order, dst, axis=0)
        live = idx < 1024
        idx = idx & 1023
        pair = tl.gather(source, idx, axis=0)
        tok = tl.where(live, pair >> 1, 0)
        b = tl.gather(table, tok >> 3, axis=0)
        tl.store(result + row * 512 + dst, tl.where(live, b * 8 + (tok & 7), -1))


def try_unpack_selected(selected, used, logical):
    """Reproduce the A3 even-copy filter including score order and -1 padding."""
    rows = selected.size(0)
    if (
        not hasattr(tx, "sort")
        or rows == 0
        or selected.shape != (rows, 1024)
        or used.shape != (rows,)
        or logical.shape != (rows, 2048)
        or selected.device.type != "npu"
        or not all(
            x.is_contiguous() and x.dtype == torch.int32 and x.device == selected.device
            for x in (selected, used, logical)
        )
    ):
        return None
    result = selected.new_empty((rows, 512))
    _unpack_selected[(min(40, rows),)](selected, used, logical, result, rows)
    return result
