# SPDX-License-Identifier: Apache-2.0
"""A3 adaptation of the A5 Engram prefetch in randgun/sglang#194."""

import torch


def start_prefetch(model, ids, batch):
    """Schedule only full-replica mapped tables. There are no collectives here."""
    stream = getattr(model, "_a3_engram_stream", None)
    if (
        stream is None
        or ids.device.type != "npu"
        or ids.numel() == 0
        or not batch.forward_mode.is_target_verify()
        or batch.ragged_verify_layout is not None
        or batch.engram_staged_rows is not None
        or not getattr(model.engram_hasher, "_a3_verify_hash", False)
        or model.pp_group.world_size != 1
    ):
        return None
    targets = []
    for i in model.engram_layout.layer_ids:
        if not model.start_layer <= i < model.end_layer:
            return None
        module = model.layers[i].engram
        backend = getattr(getattr(module, "embed", None), "_offload_backend", None)
        if getattr(backend, "_mapped_bases", None) is None:
            return None
        targets.append((i, module))
    if not targets:
        return None

    # Verify reads but never commits the history. Capture local tensors and
    # events per forward, so one graph cannot reuse another's pending lookup.
    stream.wait_stream(torch.npu.current_stream())
    pending = {}
    with torch.npu.stream(stream):
        indices = model.engram_hasher(ids, batch)
        for i, module in targets:
            rows = module.embed_rows(indices[:, module.layer_hash_index], batch, False)
            pending[i] = (stream.record_event(), rows)
    return indices, pending


def take_rows(pending, i):
    event, rows = pending.pop(i)
    current = torch.npu.current_stream()
    current.wait_event(event)
    rows.record_stream(current)
    return rows
