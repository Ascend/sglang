"""Candidate-only paging on A3 using device-side compaction by scatter."""

import torch


def prepare_pages(blocks, bounds, lengths, table):
    rows, _, width = blocks.shape
    q_bounds = torch.arange(rows + 1, dtype=torch.int32, device=blocks.device)
    q_rows = q_bounds[:-1]
    matches = (q_rows[:, None] >= bounds[None, 1:]).sum(dim=1)
    request = matches.clamp(max=lengths.numel() - 1)
    end = lengths[request] - bounds[request + 1] + q_rows + 1
    end = end.masked_fill(matches >= lengths.numel(), 0).clamp(min=0)

    ids = blocks.squeeze(1)
    in_range = (ids >= 0) & (ids < table.shape[1] * 8) & (ids * 8 < end[:, None])
    safe = ids.masked_fill(~in_range, 0)
    physical = table.index_select(0, request).gather(1, (safe // 8).long()) * 8 + safe % 8
    # Exclude unallocated cache pages from the visible candidate count.
    in_range = in_range & (physical >= 0)
    full = in_range & ((ids + 1) * 8 <= end[:, None])
    prefix = torch.cumsum(full, dim=1, dtype=torch.int32)
    full_pages = prefix[:, -1]
    dst = torch.where(full, prefix - 1, full_pages[:, None]).masked_fill(~in_range, width).long()
    # Source TopK returns each logical block at most once. Move its last
    # partial block behind the complete pages so seqused_k can mask the tail.
    logical_out = torch.zeros((rows, width + 1), dtype=torch.int32, device=blocks.device)
    physical_out = torch.zeros_like(logical_out)
    logical_out.scatter_(1, dst, safe.masked_fill(~in_range, 0))
    physical_out.scatter_(1, dst, physical.masked_fill(~in_range, 0))
    partial = (end[:, None] - ids * 8).masked_fill(~(in_range & ~full), 0)
    used = full_pages * 16 + partial.amax(dim=1) * 2
    return (
        logical_out[:, :width].contiguous(),
        physical_out[:, :width].contiguous(),
        used,
        used.clamp(min=1),
        q_bounds,
    )
