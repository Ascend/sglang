"""CPU checks of the Ascend GLM-5.3 KPool plan and byte transport."""

import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.attention import glm53_kpool as kpool
from sglang.srt.layers.attention.dsa.kpool_plan import _kpool_cpu_plan
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _batch(queries, prefixes):
    return SimpleNamespace(
        batch_size=len(queries),
        extend_seq_lens_cpu=queries,
        extend_prefix_lens_cpu=prefixes,
        seq_lens_cpu=None,
        req_pool_indices=torch.tensor([19, 7, 3, 5][: len(queries)], dtype=torch.int32),
        req_pool_indices_cpu=None,
    )


class TestGlm53KPool(unittest.TestCase):
    def test_native_cp64_batch(self):
        fb = _batch([13312, 13312, 13312, 1024], [117760] * 4)
        fb.forward_mode = kpool.ForwardMode.EXTEND
        fb.can_run_tbo = False
        fb.contains_mm_inputs = lambda: False
        fb.mrope_positions = fb.attn_dcp_metadata = None
        fb.positions = torch.arange(40960)
        cp = fb.attn_cp_metadata = SimpleNamespace(
            block_size=64,
            total_seq_lens=40960,
            graph_num_tokens=None,
            gather_index=None,
            local_index=None,
            per_rank_actual_token=[5120] * 8,
            per_rank_logical_token=None,
        )
        with patch.object(
            kpool, "get_forward", return_value=SimpleNamespace(sp_active=False)
        ):
            self.assertTrue(kpool.eligible_cp64_batch(fb))
            # Release interleave metadata predates block interleave.
            del cp.block_size
            self.assertFalse(kpool.eligible_cp64_batch(fb))
            cp.block_size = 64
            for obj, field, value in (
                (cp, "block_size", 1),
                (cp, "per_rank_actual_token", [5120] * 7 + [5119]),
                (cp, "per_rank_logical_token", [5120] * 7 + [5119]),
                (cp, "total_seq_lens", 40959),
                (cp, "graph_num_tokens", 40960),
                (fb, "forward_mode", kpool.ForwardMode.DECODE),
                (fb, "extend_seq_lens_cpu", [13313, 13311, 13312, 1024]),
                (fb, "extend_prefix_lens_cpu", [117761] * 4),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    self.assertFalse(kpool.eligible_cp64_batch(fb))

    def test_plan_matches_original_rows(self):
        batch = _batch([13312, 13312, 14336], [117760, 512, 1028])
        table = torch.arange(3 * 1024, dtype=torch.int32).view(3, -1) + 4
        ends = torch.tensor([131072, 13824, 15364])
        for host_ids in (False, True):
            with self.subTest(host_ids=host_ids):
                if host_ids:
                    batch.req_pool_indices_cpu = batch.req_pool_indices.long()
                lengths = ends if host_ids else None
                ref = _kpool_cpu_plan(
                    batch, 4, 128, build_ragged_metadata=False, npu_seq_lens_cpu=lengths
                )
                plan = kpool.try_aligned_extend_plan(batch, lengths, table, 4, 128)
                self.assertTrue(plan.tails.is_empty)
                w = plan.writes
                expected = torch.tensor(ref.pool_req)
                if not host_ids:
                    expected = batch.req_pool_indices[expected].long()
                torch.testing.assert_close(w.req, expected)
                for actual, rows, dtype in (
                    (w.pool_id, ref.pool_pool_id, torch.int64),
                    (w.chunk_src, ref.pool_chunk_src, torch.int64),
                    (w.n_from_tail, ref.pool_n_from_tail, torch.int32),
                    (w.tail_logical_base, ref.pool_tail_logical_base, torch.int32),
                ):
                    torch.testing.assert_close(actual, torch.tensor(rows, dtype=dtype))
                slots = [
                    int(table[b, (i // 128) * 4]) // 4 * 128 + i % 128
                    for b, i in zip(ref.pool_batch_idx, ref.pool_pool_id)
                ]
                torch.testing.assert_close(w.write_loc, torch.tensor(slots))

    def test_fallback(self):
        for q, prefix in ((0, 0), (16, 1), (7, 1), (15, 0), (16, -4)):
            batch = _batch([q], [prefix])
            self.assertIsNone(kpool.try_aligned_extend_plan(batch, None, None, 4, 128))
        disabled = (("0", True), (None, True), ("check", False), ("1", False))
        for mode, balanced in disabled:
            with patch.object(kpool, "get_parallel") as parallel:
                self.assertFalse(
                    kpool.try_cp_scratch(mode, *([None] * 9), balanced_cp8=balanced)
                )
                parallel.assert_not_called()

    def _exercise(self, rank, quant, mode, fault=None):
        # Use the real row counts, distinct pages and a reserved page zero.
        table = torch.arange(320, dtype=torch.int32).view(1, -1).flip(1) + 4
        plan = kpool.try_aligned_extend_plan(_batch([40960], [0]), None, table, 4, 128)
        ids = plan.writes.write_loc
        dtype = torch.float8_e4m3fn if quant else torch.bfloat16
        width = 128 if quant else 256
        cache = torch.zeros(81, 128, 1, 128, dtype=dtype)
        scales = torch.zeros(81, 128, 1, dtype=torch.float32) if quant else None
        generator = torch.Generator().manual_seed(17)
        raw = torch.randint(
            256, (10240, width + 4), generator=generator, dtype=torch.uint8
        )
        key = torch.arange(40960, dtype=torch.int32)[:, None].expand(-1, 128)
        score = key + 1
        start = rank * 1280
        rows = slice(start, start + 1280)
        group = object()
        parallel = SimpleNamespace(
            attn_cp_size=8,
            attn_tp_size=1,
            attn_dcp_size=1,
            enable_dsa_cache_layer_split=False,
            attn_cp_rank=rank,
            attn_cp_group=SimpleNamespace(cpu_group=group),
        )

        def put(target, loc, src, size):
            target.view(torch.uint8).view(-1, size)[loc] = src.view(torch.uint8)

        def setter(layer, loc, data):
            put(cache, loc, data, width)
            if fault == "setter":
                cache.view(torch.uint8).view(-1, width)[ids[3], 0] ^= 1

        pool = SimpleNamespace(
            index_kpool=4,
            index_page_size=128,
            enable_sparsity_driven_kv_offload=False,
            index_k_store_dtype=dtype,
            indexer_quant=quant,
            get_index_k_buffer=lambda layer: cache,
            get_index_k_scale_buffer=lambda layer: scales,
            set_index_k_buffer=setter,
            set_index_k_scale_buffer=lambda layer, loc, x: put(scales, loc, x, 4),
        )

        calls = []

        def writer(**kw):
            local = len(kw["loc"]) == 1280
            calls.append(local)
            values = raw[rows] if local else raw
            tokens = slice(start * 4, (start + 1280) * 4) if local else slice(None)
            self.assertTrue(torch.equal(kw["chunk_k"], key[tokens]))
            self.assertTrue(torch.equal(kw["chunk_score"], score[tokens]))
            expected = torch.arange(1280) if local else ids
            self.assertTrue(torch.equal(kw["loc"], expected))
            src = torch.arange(len(values)) * 4
            self.assertTrue(torch.equal(kw["chunk_src_start"], src))
            put(kw["index_k_cache"], kw["loc"], values[:, :width], width)
            if quant:
                put(kw["scale_cache"], kw["loc"], values[:, width:], 4)
            if fault == "repeat" and len(calls) == 3:
                cache.view(torch.uint8).view(-1, width)[ids[3], 7] ^= 1

        def gather(data):
            self.assertEqual(data.dtype, torch.int32)
            scale = data.shape[1] == 1
            expected = raw[:, width:] if scale else raw[:, :width]
            self.assertTrue(torch.equal(data.view(torch.uint8), expected[rows]))
            result = expected.contiguous()
            if fault == "scale" and scale:
                result[5, 3] ^= 1
            return result.view(torch.int32)

        def peers(out, pair, group):
            full = raw if quant else raw[:, :width]
            for buf, shard in zip(out, full.chunk(8)):
                buf.copy_(torch.cat((shard, shard), 1))

        cp = SimpleNamespace(attn_cp_interleave_gather=Mock(side_effect=gather))
        with (
            patch.dict(sys.modules, {"sglang.srt.layers.cp.interleave": cp}),
            patch.object(kpool, "get_parallel", return_value=parallel),
            patch.object(torch.distributed, "get_world_size", return_value=8),
            patch.object(torch.distributed, "get_rank", return_value=rank),
            patch.object(torch.distributed, "all_reduce") as reduce,
            patch.object(torch.distributed, "all_gather", side_effect=peers),
            patch("builtins.print") as report,
        ):

            def invoke(p):
                return kpool.try_cp_scratch(
                    mode,
                    pool,
                    0,
                    key,
                    score,
                    None,
                    None,
                    torch.empty(4, 128),
                    p,
                    writer,
                    balanced_cp8=True,
                )

            # A partial plan must not enter the new collectives.
            tails = replace(plan.tails, req=ids[:1])
            self.assertFalse(invoke(replace(plan, tails=tails)))
            cp.attn_cp_interleave_gather.assert_not_called()
            reduce.assert_not_called()
            if fault:
                with self.assertRaisesRegex(
                    RuntimeError, "KPool scratch byte mismatch"
                ):
                    invoke(plan)
                label = {
                    "scale": "gather=0/1",
                    "setter": "setter=1/0",
                    "repeat": "repeat=1/0",
                }
                self.assertIn(label[fault], report.call_args.args[0])
                return
            self.assertTrue(invoke(plan))
            self.assertEqual(cp.attn_cp_interleave_gather.call_count, 2 if quant else 1)
            self.assertEqual(reduce.call_count, 2 if mode == "check" else 0)
            self.assertEqual(calls, [True, False, False] if mode == "check" else [True])
            actual = cache.view(torch.uint8).view(-1, width)
            self.assertTrue(torch.equal(actual[ids], raw[:, :width]))
            self.assertFalse(actual[:128].any())
            if quant:
                got = scales.view(torch.uint8).view(-1, 4)[ids]
                self.assertTrue(torch.equal(got, raw[:, width:]))

    def test_all_ranks(self):
        for rank in range(8):
            for quant in (False, True):
                with self.subTest(rank=rank, quant=quant):
                    self._exercise(rank, quant, "check")
        self._exercise(7, True, "1")

    def test_check_rejects_single_byte_changes(self):
        for fault in ("scale", "setter", "repeat"):
            with self.subTest(fault=fault):
                self._exercise(5, True, "check", fault)


if __name__ == "__main__":
    unittest.main()
