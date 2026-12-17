# SPDX-License-Identifier: Apache-2.0
"""Online expert placement for A3 DSv4.1.

Use the per-step peak objective of DeepInfer's eplb/policy.py and
layers/tilelang_ops/eplb_schedule.py. The optional distributed plan splits
the layers along the same axis as DeepInfer's schedule_experts_distributed.
"""

import logging
import time

import numpy as np
import torch

logger = logging.getLogger(__name__)


def enabled(model_config, moe, parallel) -> bool:
    from sglang.srt.hardware_backend.npu.utils import is_dsv41_a3

    return (
        is_dsv41_a3(getattr(model_config, "hf_text_config", None))
        and moe.moe_a2a_backend == "ascend_ops"
        and moe.ep_dispatch_algorithm == "dynamic"
        and moe.eplb_algorithm in ("auto", "deepseek")
        and getattr(moe, "elastic_ep_backend", None) is None
        and parallel.nnodes == 1
        and parallel.ep_size == parallel.tp_size
        and parallel.ep_size > 1
        and torch.distributed.get_world_size() == parallel.ep_size
    )


def loaded_history(logical_count, capacity, *, may_defer):
    """Select live, single-dispatch steps from the globally reduced record.

    Long chunks can carry many times the decode capacity, and a few requests
    can concentrate almost all routes on one expert. Both would get a full
    vote after per-step normalization. Use the full record as fallback for
    light traffic. The decision must be identical on every EP rank.
    """
    history = logical_count.cpu().numpy()
    totals = history.sum(-1, dtype=np.int64).max(-1)
    use = (4 * totals >= capacity) & (totals <= capacity)
    selected = int(use.sum())
    if selected >= 16:
        action = "select"
        result = torch.from_numpy(history[use])
    elif may_defer:
        action, result = "defer", None
    else:
        action, result = "fallback", logical_count
    logger.info(
        "A3 EPLB load window %s: %d of %d active steps, capacity=%d",
        action,
        selected,
        np.count_nonzero(totals),
        capacity,
    )
    return result


def _replicate(samples, slots):
    """Estimate the decrease in the maximum expert load at each live step."""
    steps, layers, experts = samples.shape
    ids = np.arange(experts)
    rank = np.arange(layers)
    current = np.ones((layers, experts), np.int32)
    jobs = np.empty((layers, slots), np.int64)
    jobs[:, :experts] = ids
    # Tie-break only in the placement objective, never in the model logits.
    raw = samples + np.float32(1e-4) * ids.astype(np.float32)
    index = (np.arange(steps)[:, None], rank[None, :])
    for col in range(experts, slots):
        loads = raw / current.astype(np.float32)
        largest = loads.argmax(-1)
        hot = (*index, largest)
        best = loads[hot]
        # Only a step's current heaviest expert can reduce the peak that step.
        loads[hot] = samples[hot] / (current[rank, largest] + 1)
        gains = np.zeros_like(current, dtype=np.float32)
        np.add.at(gains, (rank[None, :], largest), best - loads.max(-1))
        chosen = gains.argmax(1)
        jobs[:, col] = chosen
        current[rank, chosen] += 1
    return jobs, current


def _pack(samples, jobs, copies, ranks, old):
    """Assign each replica to the rank minimizing the sum of per-step peaks."""
    layers, slots = jobs.shape
    capacity = slots // ranks
    rows = np.arange(layers)
    history = np.ascontiguousarray(samples.transpose(1, 2, 0))
    heat = history.sum(-1) / copies
    vectors = history / copies.astype(np.float32)[..., None]
    order = np.argsort(-heat[rows[:, None], jobs], axis=-1, kind="stable")
    items = np.take_along_axis(jobs, order, axis=1)
    total = np.zeros((layers, ranks, samples.shape[0]), dtype=np.float32)
    high = np.zeros((layers, samples.shape[0]), dtype=np.float32)
    used = np.zeros((layers, ranks), dtype=np.int32)
    dest = np.empty_like(jobs)
    trial = np.empty_like(total)
    owned = np.zeros((layers, ranks, copies.shape[1]), dtype=np.int32)
    rank = np.arange(ranks)
    grid = (rows[:, None, None], rank[None, :, None])
    np.add.at(owned, (*grid, old.reshape(layers, ranks, -1)), 1)
    # Give a resident copy a small preference when rank peaks are close.
    # This allowance is one average expert's share of a rank's total work.
    bound = samples.sum((0, 2)) / (ranks * copies.shape[1])
    for expert in items.T:
        unit = vectors[rows, expert]
        np.add(total, unit[:, None], out=trial)
        np.maximum(trial, high[:, None], out=trial)
        cost = trial.sum(-1)
        cost[used == capacity] = np.inf
        available = owned[rows[:, None], rank[None, :], expert[:, None]] > 0
        choice = (cost - available * bound[:, None]).argmin(axis=1)
        owned[rows, choice, expert] -= 1
        at = (rows, choice)
        dest[rows, choice * capacity + used[at]] = expert
        total[at] += unit
        used[at] += 1
        np.maximum(high, total[at], out=high)
    return dest


def _retain_local(old, planned, ranks):
    """Preserve assignment and multiplicity, minimizing writes inside each rank."""
    width = old.shape[1] // ranks
    result = old.copy()
    for local, want in zip(result.reshape(-1, width), planned.reshape(-1, width)):
        remaining = list(want)
        change = []
        for i, e in enumerate(local):
            if e in remaining:
                remaining.remove(e)
            else:
                change.append(i)
        local[change] = remaining
    return result


def _coarsen(samples, limit=96):
    """Bound CPU planning time while covering the entire recorder interval."""
    steps = samples.shape[0]
    if steps <= limit:
        return samples
    # Equal-duration bins. RMS preserves intermittent heavy experts better
    # than averaging the whole window into one count per expert.
    starts = np.arange(limit) * steps // limit
    sizes = np.diff(np.append(starts, steps)).astype(np.float32)
    squares = np.add.reduceat(np.square(samples), starts, axis=0)
    return np.sqrt(squares / sizes[:, None, None])


def _place(old, history, ranks, *, owned_layers=slice(None)):
    # Identify active steps before sharding. A step that is quiet on just
    # one rank's layers must still land in the same temporal bin everywhere.
    active_steps = history.any(axis=(1, 2))
    active = history[:, owned_layers, :][active_steps]
    old = old[owned_layers]
    if active.size == 0:
        return old.copy()
    # Give each active step equal weight so a single prefill cannot dominate.
    # Scale shares above the placement tie-break before computing their peaks.
    samples = active.astype(np.float32)
    summed = samples.sum(-1, keepdims=True)
    samples *= np.float32(16384) / np.maximum(summed, 1)
    quiet = ~summed.any(axis=(0, 2))
    samples = _coarsen(samples)
    jobs, copies = _replicate(samples, old.shape[1])
    layout = _pack(samples, jobs, copies, ranks, old)
    layout[quiet] = old[quiet]
    return _retain_local(old, layout, ranks)


def _inverse(layout, experts):
    # Preserve every replica for the dynamic dispatcher, including remote ones.
    layers, slots = layout.shape
    rows = np.arange(layers)
    count = np.zeros((layers, experts), dtype=np.int64)
    ordinal = np.empty_like(layout)
    for slot, expert in enumerate(layout.T):
        ordinal[:, slot] = count[rows, expert]
        count[rows, expert] += 1
    if not count.all():
        raise ValueError("A3 EPLB layout lost a logical expert")
    inverse = np.full((layers, experts, count.max()), -1, dtype=np.int64)
    inverse[rows[:, None], layout, ordinal] = np.arange(slots)
    return inverse


def bootstrap_layout(current, logical_count):
    from sglang.srt.environ import envs
    from sglang.srt.eplb.expert_location import ExpertLocationMetadata, get_eplb_group

    # Reuse the TP group prewarmed for NPU EPLB. A separate WORLD
    # communicator would first be built in a live inference step.
    group = get_eplb_group()
    previous = current.physical_to_logical_map
    proposal = torch.zeros_like(previous)
    start = time.perf_counter()
    rank = torch.distributed.get_rank()
    sharded = envs.SGLANG_OPT_DSV41_A3_EPLB_SHARD.get()
    old = current.physical_to_logical_map_cpu.numpy()
    if rank == 0 or sharded:
        owned = slice(rank, None, current.ep_size) if sharded else slice(None)
        try:
            result = _place(
                old, logical_count.cpu().numpy(), current.ep_size, owned_layers=owned
            )
            if result.size:
                _inverse(result, current.num_logical_experts)
        except Exception:
            # Keep peers participating in the collective if planning fails.
            logger.exception("A3 EPLB planner failed, retaining the live layout")
            result = old[owned]
        if sharded:
            # Stage one contiguous H2D copy even for noncontiguous layer IDs.
            local = np.zeros_like(old)
            local[owned] = result
            result = local
        proposal.copy_(torch.from_numpy(result))
    # Exactly one rank contributes to each row, including uneven partitions.
    torch.distributed.all_reduce(proposal, group=group)
    result = proposal.cpu().numpy()
    inverse = _inverse(result, current.num_logical_experts)
    if rank == 0:
        logger.info(
            "A3 online EPLB planned %d/%d changed slots in %.3fs (sharded=%s)",
            np.count_nonzero(result != old),
            result.size,
            time.perf_counter() - start,
            sharded,
        )
    return ExpertLocationMetadata._init_raw(
        ep_size=current.ep_size,
        physical_to_logical_map=proposal,
        logical_to_all_physical_map=torch.from_numpy(inverse).to(previous.device),
    )
