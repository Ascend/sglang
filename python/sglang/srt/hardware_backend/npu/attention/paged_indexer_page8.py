"""A3 page-8 scorer for validated paged candidate tables."""
from sglang.srt.hardware_backend.npu.attention.page8_binding import page8_index

def score_eight(q, key, weights, prepared, topk):
    logical, physical, used_twice, _, bounds = prepared
    used = used_twice // 2
    key_pages = key.view(-1, 8, 1, 128)
    launch_rows = used.clamp(min=1)
    indices = page8_index(q, key_pages, weights, bounds, launch_rows, physical, topk)
    indices = indices.squeeze(1)
    valid = (indices >= 0) & (indices < used[:, None])
    safe = indices.masked_fill(~valid, 0)
    translated = logical.gather(1, (safe // 8).long()) * 8 + safe % 8
    return translated.masked_fill(~valid, -1).int()
