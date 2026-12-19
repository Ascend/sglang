"""GLM-5.3 Ascend prefill optimizations for the replicated KPool cache."""

from __future__ import annotations

import torch

from sglang.srt.layers.attention.dsa.kpool_plan import (
    KPoolExtendPlan,
    PoolWriteRows,
    TailWriteRows,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, get_parallel


def eligible_cp64_batch(fb) -> bool:
    """Check the native block-interleave layout without changing CP metadata."""
    cp = fb.attn_cp_metadata
    if (
        fb.forward_mode != ForwardMode.EXTEND
        or fb.can_run_tbo
        or fb.contains_mm_inputs()
        or fb.mrope_positions is not None
        or fb.attn_dcp_metadata is not None
        or get_forward().sp_active
        or cp is None
        or getattr(cp, "block_size", 1) != 64
        or cp.gather_index is not None
        or cp.local_index is not None
        or cp.graph_num_tokens is not None
    ):
        return False
    # Use the same global lengths on all eight ranks, never local query counts.
    n = cp.total_seq_lens
    lengths = fb.extend_seq_lens_cpu
    prefixes = fb.extend_prefix_lens_cpu
    return (
        0 < n <= 40960
        and lengths is not None
        and prefixes is not None
        and len(prefixes) == len(lengths) == fb.batch_size
        and all(q > 0 and q % 512 == 0 for q in lengths)
        and all(p >= 0 and p % 512 == 0 for p in prefixes)
        and sum(lengths) == n
        and cp.per_rank_actual_token == [n // 8] * 8
        and cp.per_rank_logical_token in (None, [n // 8] * 8)
        and fb.positions.shape == (n,)
    )


def try_aligned_extend_plan(
    forward_batch,
    seq_lens_cpu: torch.Tensor | None,
    page_table: torch.Tensor,
    kpool: int,
    index_page_size: int,
) -> KPoolExtendPlan | None:
    """Fill the two host buffers by request, falling back on partial pools."""
    if kpool != 4 or index_page_size != 128:
        return None
    bs = forward_batch.batch_size
    q_lens = forward_batch.extend_seq_lens_cpu
    if not bs or q_lens is None or len(q_lens) != bs:
        return None
    if isinstance(q_lens, torch.Tensor):
        if q_lens.device.type != "cpu":
            return None
        q_lens = q_lens.tolist()
    if seq_lens_cpu is None:
        seq_lens_cpu = forward_batch.seq_lens_cpu
    elif seq_lens_cpu.device.type != "cpu":
        return None
    if seq_lens_cpu is not None and seq_lens_cpu.device.type == "cpu":
        ends = seq_lens_cpu.tolist()
    else:
        prefixes = forward_batch.extend_prefix_lens_cpu
        if prefixes is None or len(prefixes) != bs:
            return None
        ends = [p + q for p, q in zip(prefixes, q_lens)]
    if len(ends) != bs or any(
        q <= 0 or end < q or q % kpool or end % kpool for q, end in zip(q_lens, ends)
    ):
        return None

    req_cpu = getattr(forward_batch, "req_pool_indices_cpu", None)
    use_host_ids = req_cpu is not None and req_cpu.device.type == "cpu"
    req_ids = req_cpu.tolist() if use_host_ids else range(bs)
    n = sum(q_lens) // kpool
    pin = page_table.device.type != "cpu"
    i64 = torch.empty((4, n), dtype=torch.int64, device="cpu", pin_memory=pin)
    i32 = torch.empty((2, n), dtype=torch.int32, device="cpu", pin_memory=pin)
    torch.arange(0, n * kpool, kpool, device="cpu", out=i64[2])
    i32[0].zero_()
    offset = 0
    for i, (q, end) in enumerate(zip(q_lens, ends)):
        start = end - q
        rows = slice(offset, offset + q // kpool)
        i64[0, rows].fill_(req_ids[i])
        torch.arange(start // kpool, end // kpool, device="cpu", out=i64[1, rows])
        i64[3, rows].fill_(i)
        torch.arange(start, end, kpool, device="cpu", out=i32[1, rows])
        offset += q // kpool

    i64_dev = i64.to(page_table.device, non_blocking=True)
    i32_dev = i32.to(page_table.device, non_blocking=True)
    req, pool_id, chunk_src, batch = (i64_dev[i] for i in range(4))
    n_from_tail, logical_base = i32_dev[0], i32_dev[1]
    # Keep the page mapping of _kpool_plan_to_npu. The source table counts
    # physical KV pages, while the target locations count compressed rows.
    page_row = torch.div(pool_id, index_page_size, rounding_mode="floor") * kpool
    packed = page_table[batch, page_row].to(torch.int64) // kpool
    loc = packed * index_page_size + torch.remainder(pool_id, index_page_size)
    if not use_host_ids:
        req = forward_batch.req_pool_indices[req].long()
    return KPoolExtendPlan(
        writes=PoolWriteRows(req, pool_id, n_from_tail, chunk_src, logical_base, loc),
        tails=TailWriteRows(req[:0], logical_base[:0], chunk_src[:0], n_from_tail[:0]),
    )


def try_cp_scratch(
    mode: str,
    pool,
    layer_id: int,
    key: torch.Tensor,
    score: torch.Tensor,
    tail_k,
    tail_score,
    ape: torch.Tensor,
    plan: KPoolExtendPlan,
    writer,
    *,
    balanced_cp8: bool,
) -> bool:
    """Use one native writer per rank on a private contiguous 1280-row buffer.

    The caller must establish eligibility using the whole CP batch before
    calling this function. A rank's local query count cannot gate a collective.
    """
    if mode not in ("1", "check") or not balanced_cp8:
        return False
    p = get_parallel()
    w = plan.writes
    loc = w.write_loc
    # Ordered key/score and the plan describe the full replicated batch.
    # With no trailing writes, 4*n new tokens for n pools implies no tail reads.
    if (
        p.attn_cp_size != 8
        or p.attn_tp_size != 1
        or p.attn_dcp_size != 1
        or p.enable_dsa_cache_layer_split
        or pool.enable_sparsity_driven_kv_offload
        or getattr(pool, "layer_shard_enabled", False)
        or pool.index_kpool != 4
        or pool.index_page_size != 128
        or not plan.tails.is_empty
        or loc.shape != (10240,)
        or loc.dtype != torch.int64
        or key.shape != (40960, 128)
        or score.shape != key.shape
        or ape.shape != (4, 128)
        or pool.index_k_store_dtype not in (torch.float8_e4m3fn, torch.bfloat16)
    ):
        return False

    cache = pool.get_index_k_buffer(layer_id)
    scales = pool.get_index_k_scale_buffer(layer_id) if pool.indexer_quant else None
    quant = cache.dtype == torch.float8_e4m3fn
    if (
        cache.dtype != pool.index_k_store_dtype
        or cache.shape[1:] != (128, 1, 128)
        or not cache.is_contiguous()
        or (scales is not None) != quant
        or (
            quant
            and (
                scales.dtype != torch.float32
                or scales.shape != cache.shape[:2] + (1,)
                or not scales.is_contiguous()
            )
        )
    ):
        raise RuntimeError("Unexpected KPool scratch layout")

    rank = p.attn_cp_rank
    check = mode == "check"
    if check:
        group = p.attn_cp_group.cpu_group
        if group is None or torch.distributed.get_world_size(group) != 8:
            raise RuntimeError("KPool scratch check requires an eight-rank CPU group")
        ids = loc.cpu()
        valid = (
            torch.distributed.get_rank(group) == rank
            and int(ids.min()) >= 128
            and int(ids.max()) < cache.numel() // 128
            and len(set(ids.tolist())) == 10240
            and not w.n_from_tail.cpu().any()
            and w.chunk_src.cpu().tolist() == list(range(0, 40960, 4))
        )
        if _any_rank(group, not valid):
            raise RuntimeError(
                "KPool scratch requires full pools and unique valid slots"
            )

    start = rank * 1280
    rows = slice(start, start + 1280)
    tokens = slice(start * 4, (start + 1280) * 4)
    local = torch.arange(1280, dtype=torch.int64, device=loc.device)
    tmp = cache.new_empty((10, 128, 1, 128))
    tmp_s = scales.new_empty((10, 128, 1)) if quant else None
    writer(
        index_k_cache=tmp,
        chunk_k=key[tokens],
        chunk_score=score[tokens],
        tail_k=tail_k,
        tail_score=tail_score,
        req_pool_idx=w.req[rows],
        n_from_tail=w.n_from_tail[rows],
        chunk_src_start=local * 4,
        tail_logical_base=w.tail_logical_base[rows],
        ape=ape,
        loc=local,
        scale_cache=tmp_s,
    )

    values = _gather(tmp)
    factors = _gather(tmp_s) if quant else None
    pool.set_index_k_buffer(layer_id, loc, values)
    if quant:
        pool.set_index_k_scale_buffer(layer_id, loc, factors)

    if check:
        width = 128 * cache.element_size()

        def original():
            writer(
                index_k_cache=cache,
                chunk_k=key,
                chunk_score=score,
                tail_k=tail_k,
                tail_score=tail_score,
                req_pool_idx=w.req,
                n_from_tail=w.n_from_tail,
                chunk_src_start=w.chunk_src,
                tail_logical_base=w.tail_logical_base,
                ape=ape,
                loc=loc,
                scale_cache=scales,
            )
            return _snapshot(cache, scales, width, ids)

        shard = _snapshot(tmp, tmp_s, width)
        wire = _snapshot(values, factors, width)
        actual = _snapshot(cache, scales, width, ids)
        ref = original()
        repeat = original()  # Leave the full writer's result for attention.
        failed = not (
            torch.equal(shard, ref[rows])
            and torch.equal(wire, ref)
            and torch.equal(actual, wire)
            and torch.equal(ref, repeat)
        )
        if _any_rank(group, failed):
            # Independently gather local bytes to distinguish a transport error
            # from different reference outputs on different ranks.
            pair = torch.cat((shard, ref[rows]), dim=1)
            peers = [torch.empty_like(pair) for _ in range(8)]
            torch.distributed.all_gather(peers, pair, group=group)
            sent, owners = torch.cat(peers, dim=0).chunk(2, dim=1)
            print(
                f"CP scratch diff rank={rank} layer={layer_id} dtype={cache.dtype}"
                f" key/scale@row:byte local={_delta(shard, ref[rows], width, start)}"
                f" gather={_delta(wire, sent, width)} setter={_delta(actual, wire, width)}"
                f" repeat={_delta(ref, repeat, width)} peer_ref={_delta(owners, ref, width)}"
                f" final={_delta(actual, ref, width)}",
                flush=True,
            )
            raise RuntimeError("KPool scratch byte mismatch")

    seen = getattr(pool, "_kpool_scratch_seen", set())
    if (mode, layer_id) not in seen:
        print(
            f"CP KPool scratch mode={mode} rows=10240 local=1280 rank={rank}"
            f" dtype={cache.dtype} layer={layer_id} checked={check}",
            flush=True,
        )
        seen.add((mode, layer_id))
        pool._kpool_scratch_seen = seen
    return True


def _gather(x):
    # Preserve every scale and key byte. Rank order is already sequence order.
    from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather

    data = x.view(torch.int32).view(1280, -1)
    return attn_cp_interleave_gather(data).view(x.dtype)


def _any_rank(group, failed):
    flag = torch.tensor([int(failed)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, group=group)
    return bool(flag.item())


def _snapshot(k, s, width, ids=None):
    # Select on CPU so the device setter is independent of the oracle.
    def read(t, size):
        raw = t.view(torch.uint8).view(-1, size).cpu()
        return raw.index_select(0, ids) if ids is not None else raw

    key = read(k, width)
    return torch.cat((key, read(s, 4)), dim=1) if s is not None else key


def _delta(a, b, width, offset=0):
    err = a != b
    if not err.any():
        return "0"
    k = int(err[:, :width].sum())
    s = int(err[:, width:].sum())
    row, col = err.nonzero()[0].tolist()
    return f"{k}/{s}@{offset + row}:{col}"
