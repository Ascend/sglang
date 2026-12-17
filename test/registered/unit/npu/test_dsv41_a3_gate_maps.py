"""A3 dynamic routing must be unchanged, including after an EPLB update."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.eplb import expert_location as location
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.moe.a3_gate_maps import (
    draw_replicas,
    layer_maps,
    map_draw,
    pack_replica_maps,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=40, suite="extra-a-test-npu")


def _location(slots, seed, device):
    gen = torch.Generator().manual_seed(seed)
    table = torch.full((2, 384, slots), -1, dtype=torch.int64)
    ids = torch.arange(slots).repeat(2, 1)
    for layer in range(2):
        ids[layer] = torch.randperm(slots, generator=gen)
        table[layer, :, 0] = ids[layer, :384]
        for i in range(384, slots):
            exp = (i + seed) % 9
            table[layer, exp, (i - 384) // 9 + 1] = ids[layer, i]
    physical = torch.empty_like(ids)
    l, k, r = torch.where(table >= 0)
    physical[l, table[l, k, r]] = k
    return location.ExpertLocationMetadata(
        physical_to_logical_map=physical.to(device),
        physical_to_logical_map_cpu=physical,
        logical_to_all_physical_map=table.to(device),
        logical_to_all_physical_map_cpu=table,
        logical_to_all_physical_map_num_valid=(table >= 0).sum(-1).to(device),
        logical_to_rank_dispatch_physical_map=None,
        ep_size=16,
    )


class TestPackedGate(unittest.TestCase):
    def test_precomputed_fallback(self):
        from sglang.srt.eplb.expert_location_dispatch import (
            topk_ids_logical_to_physical,
        )

        table = _location(448, 2, "cpu")
        ids = torch.arange(12, dtype=torch.int32).view(2, 6)
        info = SimpleNamespace(
            ep_dispatch_algorithm="dynamic",
            rank_invariant=False,
            partial_logical_to_all_physical_map=table.logical_to_all_physical_map[1],
            partial_logical_to_all_physical_map_num_valid=table.logical_to_all_physical_map_num_valid[
                1
            ],
        )
        with torch.random.fork_rng(devices=[]):
            rng = torch.get_rng_state()
            ref = topk_ids_logical_to_physical(ids, info)
            tail = torch.rand(16)
            torch.set_rng_state(rng)
            draws = torch.randint(0, 65536, (12,), dtype=torch.int32)
            self.assertTrue(torch.equal(map_draw(ids, info, draws), ref))
            self.assertTrue(torch.equal(torch.rand(16), tail))

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_local_gate_draw_replay(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.moe import topk
        from sglang.srt.hardware_backend.npu.moe.mega_moe import a3_verify_mask_scope

        loc = _location(448, 4, "npu")
        info = SimpleNamespace(
            ep_dispatch_algorithm="dynamic",
            rank_invariant=False,
            partial_logical_to_all_physical_map=loc.logical_to_all_physical_map[1],
            partial_logical_to_all_physical_map_num_valid=loc.logical_to_all_physical_map_num_valid[
                1
            ],
            num_physical_experts=448,
        )
        stream = torch.npu.Stream()
        rows = 120
        # Exercise the hot experts with multiple replicas.
        logits = torch.randn(rows, 384, dtype=torch.bfloat16, device="npu")
        logits[:, :8] += 5
        bound = torch.tensor([rows], dtype=torch.int32, device="npu")
        cfg = SimpleNamespace(
            _dsv41_a3=True,
            top_k=6,
            scoring_func="sqrtsoftplus",
            renormalize=True,
            use_grouped_topk=False,
            apply_routed_scaling_factor_on_output=False,
            num_shared_topk_slots=0,
            allow_routed_experts_capture=False,
            correction_bias=torch.randn(384, device="npu"),
        )
        counts = torch.zeros(448, dtype=torch.int32, device="npu")
        rec = SimpleNamespace(
            recording=True, get_current_pass_count_buffer=lambda: counts
        )

        def step(overlap):
            cfg._a3_draw_stream = stream if overlap else None
            counts.zero_()
            with a3_verify_mask_scope(bound):
                out = topk.fused_topk_npu(logits, logits, cfg, bound, info, 1)
            return (
                out.topk_ids,
                out.topk_weights,
                counts.clone(),
                torch.rand(32, device="npu"),
            )

        self.assertIsNone(draw_replicas(stream, logits, cfg, info))
        with a3_verify_mask_scope(bound):
            info.rank_invariant = True
            self.assertIsNone(draw_replicas(stream, logits, cfg, info))
            info.rank_invariant = False
        with (
            patch.object(
                location, "get_global_expert_location_metadata", return_value=loc
            ),
            patch.object(
                topk, "get_global_expert_distribution_recorder", return_value=rec
            ),
            patch.object(
                envs.SGLANG_OPT_DSV41_A3_PACKED_GATE, "get", return_value=True
            ),
        ):
            step(False)
            step(True)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                replay = step(True)
            for i, n in enumerate((120, 0, 87, 119)):
                loc.update(_location(448, i + 9, "npu"), [1])
                bound.fill_(n)
                torch.npu.manual_seed(813 + i)
                ref = step(False)
                torch.npu.manual_seed(813 + i)
                eager = step(True)
                torch.npu.manual_seed(813 + i)
                graph.replay()
                for x, y, z in zip(ref, eager, replay):
                    self.assertTrue(torch.equal(x.cpu(), y.cpu()))
                    self.assertTrue(torch.equal(x.cpu(), z.cpu()))

    def test_partial_update(self):
        old, new = (_location(448, i, "cpu") for i in (4, 7))
        maps = pack_replica_maps(old.logical_to_all_physical_map_cpu)
        old._mega_gate_maps["a3_packed_dynamic"] = maps
        initial = [x.clone() for x in maps]
        replacement = pack_replica_maps(new.logical_to_all_physical_map_cpu)
        old.update(new, [1])
        for a, b, c in zip(maps, initial, replacement):
            self.assertTrue(torch.equal(a[0], b[0]))
            self.assertTrue(torch.equal(a[1], c[1]))

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_router(self):
        from sglang.srt.hardware_backend.npu.moe.a3_moe_prep_fused import (
            try_fused_dynamic_eplb_map_and_zero_weights as dispatch,
        )

        for rows, width in ((1, 384), (119, 448), (126, 512)):
            loc = _location(width, 8, "npu")
            dense = loc.logical_to_all_physical_map[1]
            replicas = loc.logical_to_all_physical_map_num_valid[1]
            info = SimpleNamespace(
                partial_logical_to_all_physical_map=dense,
                num_physical_experts=width,
                rank_invariant=False,
            )
            with patch.object(
                location, "get_global_expert_location_metadata", return_value=loc
            ):
                maps = layer_maps(info, 1)
                self.assertIsNotNone(maps)
                info.rank_invariant = True
                self.assertIsNone(layer_maps(info, 1))
            ids = torch.randint(0, 384, (rows, 6), dtype=torch.int32)
            ids[:, :2] = torch.arange(2)
            ids[-1, -1] = -1
            ids = ids.npu()
            weights = torch.rand(rows, 6, device="npu")
            for active in (rows, 0, max(rows - 3, 0), None):
                valid = None if active is None else torch.tensor([active], device="npu")
                results = []
                rng = torch.npu.get_rng_state()
                for table in (None, maps):
                    torch.npu.set_rng_state(rng)
                    counts = torch.ones(width, device="npu", dtype=torch.int32)
                    out = dispatch(
                        ids,
                        weights,
                        dense,
                        replicas,
                        valid,
                        rank_invariant=False,
                        count_buf=counts,
                        packed_maps=table,
                    )
                    results.append((*out, counts, torch.npu.get_rng_state()))
                for x, y in zip(*results):
                    self.assertTrue(torch.equal(x.cpu(), y.cpu()))

            valid = torch.zeros(1, device="npu", dtype=torch.int32)
            counts = torch.zeros(width, device="npu", dtype=torch.int32)
            samples = []
            draw = torch.randint

            def observe(*args, **kwargs):
                samples.append(draw(*args, **kwargs))
                return samples[-1]

            g = torch.npu.NPUGraph()
            with patch.object(torch, "randint", observe), torch.npu.graph(g):
                result_ids, result_w = dispatch(
                    ids,
                    weights,
                    dense,
                    replicas,
                    valid,
                    rank_invariant=False,
                    count_buf=counts,
                    packed_maps=maps,
                )
            for i in range(8):
                loc.update(_location(width, 30 + i, "npu"), [1])
                n = (0, rows, rows // 2, rows - 1)[i % 4]
                valid.fill_(n)
                counts.zero_()
                g.replay()
                idx = ids.cpu().long()
                slot = samples[0].cpu().reshape_as(idx) % replicas.cpu()[idx]
                expected = dense.cpu()[idx, slot].int()
                self.assertTrue(torch.equal(expected, result_ids.cpu()))
                exp_w = weights.cpu()
                exp_w[n:] = 0
                self.assertTrue(torch.equal(exp_w, result_w.cpu()))
                freq = expected[:n].flatten().long().bincount(minlength=width)
                self.assertTrue(torch.equal(freq.int(), counts.cpu()))


if __name__ == "__main__":
    unittest.main()
