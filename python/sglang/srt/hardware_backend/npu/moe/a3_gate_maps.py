# SPDX-License-Identifier: Apache-2.0
"""Dynamic A3 DSv4.1 router epilogue. Keep the model's top-k and RNG intact."""

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


def draw_replicas(stream, logits, topk, info):
    """Overlap one existing dynamic draw with deterministic sqrtsoftplus Top-K."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import _a3_verify_masks

    if (
        not getattr(topk, "_dsv41_a3", False)
        or _a3_verify_masks.get() is None
        or info is None
        or info.ep_dispatch_algorithm != "dynamic"
        or info.rank_invariant
        or topk.num_shared_topk_slots
        or topk.top_k != 6
        or logits.device.type != "npu"
        or logits.ndim != 2
        or logits.size(1) != 384
        or not 0 < logits.size(0) <= 256
    ):
        return None
    # Do not batch draws across layers. Preserve the generator, increment,
    # shape and dispatch order, including the padded rows of a captured graph.
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        sample = torch.randint(
            0, 65536, (logits.size(0) * 6,), dtype=torch.int32, device=logits.device
        )
    return sample, stream


def map_draw(ids, info, samples):
    """Unfused path for an unavailable Triton kernel or recording buffer."""
    flat = ids.flatten()
    counts = info.partial_logical_to_all_physical_map_num_valid[flat]
    mapped = info.partial_logical_to_all_physical_map[flat, samples % counts]
    return mapped.to(ids.dtype).view_as(ids)


def pack_replica_maps(cpu_map: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Only the non-padding prefix of each row participates in the original
    # dispatch. The order within each row matters to samples % n_replicas.
    dense = cpu_map.numpy()
    live = dense != -1
    counts = live.sum(axis=2, dtype=np.int32)
    layers, _, capacity = dense.shape
    if not counts.all() or (counts.sum(1) > capacity).any():
        raise ValueError("Invalid A3 dynamic expert table")
    offsets = np.cumsum(counts, axis=1, dtype=np.int32) - counts
    headers = (offsets << 16) | counts
    # Keep the full, original physical IDs, including all replicas.
    packed = np.zeros((layers, capacity), dtype=np.int32)
    for layer in range(layers):
        values = dense[layer][live[layer]]
        packed[layer, : values.size] = values
    return torch.from_numpy(headers), torch.from_numpy(packed)


def refresh_replica_maps(location, headers, packed) -> None:
    # Replays retain the same two pointers after a partial or full re-placement.
    new_headers, new_packed = pack_replica_maps(
        location.logical_to_all_physical_map_cpu
    )
    headers.copy_(new_headers)
    packed.copy_(new_packed)


def layer_maps(dispatch, layer_id):
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    dense = dispatch.partial_logical_to_all_physical_map
    if (
        layer_id is None
        or dispatch.rank_invariant
        or dense is None
        or dense.device.type != "npu"
        or dense.shape != (384, dispatch.num_physical_experts)
        or not 384 <= dispatch.num_physical_experts <= 512
    ):
        return None
    location = get_global_expert_location_metadata()
    if (
        location is None
        or not 0 <= layer_id < location.num_layers
        or dense.data_ptr() != location.logical_to_all_physical_map[layer_id].data_ptr()
    ):
        return None
    maps = location._mega_gate_maps.get("a3_packed_dynamic")
    if maps is None:
        # Initialise during eager warmup only. Never capture a stale host copy.
        if torch.npu.is_current_stream_capturing():
            return None
        cpu_maps = pack_replica_maps(location.logical_to_all_physical_map_cpu)
        maps = tuple(m.to(dense.device) for m in cpu_maps)
        location._mega_gate_maps["a3_packed_dynamic"] = maps
        logger.info(
            "A3 dynamic gate table ready for %d physical experts.", dense.size(1)
        )
    return maps[0][layer_id], maps[1][layer_id]
