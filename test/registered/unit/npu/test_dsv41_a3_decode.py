"""A3 DeepSeek-V4.1 decode isolation, graph replay and dynamic routing."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb.expert_location_dispatch import topk_ids_logical_to_physical
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.moe import mega_moe, topk
from sglang.srt.hardware_backend.npu.moe.a3_moe_prep_fused import (
    try_fused_dynamic_eplb_map_and_zero_weights,
)
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="extra-a-test-npu")


class TestA3Scope(unittest.TestCase):
    def test_only_a3_v41(self):
        for arch22, a3, model_type, expected in (
            (True, True, "deepseek_v41", True),
            (True, False, "deepseek_v41", False),  # A2
            (False, False, "deepseek_v41", False),  # A5
            (True, True, "deepseek_v4", False),
            (True, True, "deepseek_v3", False),
            (True, True, "qwen3_moe", False),
            (True, True, None, False),
        ):
            with (
                self.subTest(arch22=arch22, a3=a3, model_type=model_type),
                patch.object(utils, "is_npu_arch22", return_value=arch22),
                patch.object(utils, "is_ascend_910c", return_value=a3),
            ):
                cfg = SimpleNamespace(model_type=model_type)
                self.assertEqual(utils.is_dsv41_a3(cfg), expected)

    def test_capture_ignores_a3_host_bound_only(self):
        backend = object.__new__(DeepseekV4AscendAttnBackend)
        fb = SimpleNamespace(max_seq_len_host=1234)
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            self.assertEqual(backend._graph_seq_len_hint(fb), 1234)
            self.assertTrue(backend.supports_padded_glue)
            self.assertIsNone(backend.post_glue_graph_replay)
            backend._a3_dspark_glue = True
            self.assertIsNone(backend._graph_seq_len_hint(fb))
            self.assertFalse(backend.supports_padded_glue)
            self.assertTrue(callable(backend.post_glue_graph_replay))
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=False):
            self.assertEqual(backend._graph_seq_len_hint(fb), 1234)

    def test_post_replay_uses_reinstalled_metadata(self):
        seen = []
        backend = SimpleNamespace(
            forward_metadata=None,
            attn_backend_list=None,
            requires_eager_metadata=False,
        )
        backend.init_forward_metadata_out_graph = lambda key: setattr(
            backend, "forward_metadata", key
        )
        backend.post_glue_graph_replay = lambda: seen.append(backend.forward_metadata)
        graph = MetadataGlueGraph("npu:0", strict=True)
        npu = SimpleNamespace(
            Stream=object,
            graph=lambda g, stream: nullcontext(),
            NPUGraph=lambda: SimpleNamespace(replay=lambda: seen.append("replay")),
        )
        with patch.object(torch, "npu", npu):
            for key in (1, 2):
                for _ in range(graph.NUM_WARMUP + 1):
                    graph.run(backend, key, key)
            graph.replay(1)
            graph.run(backend, 2, 2)
        self.assertEqual(seen, ["replay", 1, "replay", 2, "replay", 1, "replay", 2])

    def test_other_model_uses_existing_recorder_and_mapper(self):
        ids = torch.tensor([[0, 1]], dtype=torch.int32)
        weights = torch.tensor([[0.2, 0.8]])
        recorder = Mock(recording=True)
        mapped = ids.flip(-1)
        info = SimpleNamespace(ep_dispatch_algorithm="dynamic")
        with (
            patch.object(topk, "routing_simulation_enabled", return_value=False),
            patch.object(topk, "capture_routed_experts_if_allowed"),
            patch.object(
                topk, "get_global_expert_distribution_recorder", return_value=recorder
            ),
            patch.object(
                topk, "topk_ids_logical_to_physical", return_value=mapped
            ) as mapper,
        ):
            output = topk._finalize_topk_npu(
                topk_ids=ids,
                topk_weights=weights,
                router_logits=weights,
                topk_config=SimpleNamespace(num_shared_topk_slots=0),
                num_token_non_padded=None,
                expert_location_dispatch_info=info,
                layer_id=0,
            )
        self.assertIs(output.topk_ids, mapped)
        mapper.assert_called_once_with(ids, info)
        recorder.get_current_pass_count_buffer.assert_not_called()
        recorder.on_select_experts.assert_called_once_with(topk_ids=mapped)

    def test_warmup_mask_not_reused_during_capture(self):
        batch = SimpleNamespace()
        count = torch.tensor([2], dtype=torch.int32)
        with (
            patch.object(
                mega_moe,
                "get_forward",
                return_value=SimpleNamespace(forward_batch=batch),
            ),
            patch.object(
                torch.npu,
                "is_current_stream_capturing",
                side_effect=[False, True, True],
            ),
        ):
            warm = mega_moe._get_active_mask(4, count, dsv41_a3=True)
            count.fill_(3)
            captured = mega_moe._get_active_mask(4, count, dsv41_a3=True)
            self.assertIs(captured, mega_moe._get_active_mask(4, count, dsv41_a3=True))
            self.assertEqual(warm.tolist(), [1, 1, 0, 0])
            self.assertEqual(captured.tolist(), [1, 1, 1, 0])

    def test_sbo_cannot_reuse_fused_shared_operands(self):
        experts = SimpleNamespace(_dsv41_a3=True, _a3_mega_moe_shared_operands=object())
        moe = SimpleNamespace(experts=experts)
        self.assertFalse(mega_moe.should_fuse_npu_mega_moe_shared_experts(moe, True))
        self.assertIsNone(experts._a3_mega_moe_shared_operands)

    def test_rebalance_refreshes_only_marked_experts(self):
        marked = SimpleNamespace(
            _dsv41_a3=True, _prebuilt_mega_moe_w2_operands=object()
        )
        other = SimpleNamespace(_prebuilt_mega_moe_w2_operands=object())
        layers = [
            SimpleNamespace(mlp=SimpleNamespace(experts=x)) for x in (other, marked)
        ]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        with patch.object(mega_moe, "_refresh_arch22_int4_operands") as refresh:
            mega_moe.refresh_mega_moe_operands_after_eplb(model, [0, 1])
            refresh.assert_called_once_with(marked, "w2")


@unittest.skipUnless(utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3")
class TestA3Kernels(unittest.TestCase):
    def test_dynamic_routing_matches_reference_and_rng(self):
        ids = torch.tensor(
            [[0, 1], [1, 2], [2, 0], [0, 2], [1, 0], [-1, 1]],
            dtype=torch.int32,
            device="npu",
        )
        weights = torch.full(ids.shape, 0.5, device="npu")
        mapping = torch.tensor(
            [[3, 4, -1], [1, -1, -1], [0, 2, 5]], dtype=torch.int32, device="npu"
        )
        replicas = torch.tensor([2, 1, 3], dtype=torch.int32, device="npu")
        valid = torch.tensor([5], dtype=torch.int32, device="npu")
        for invariant in (False, True):
            info = SimpleNamespace(
                ep_dispatch_algorithm="dynamic",
                rank_invariant=invariant,
                partial_logical_to_all_physical_map=mapping,
                partial_logical_to_all_physical_map_num_valid=replicas,
            )
            for count in (None, torch.zeros(6, device="npu", dtype=torch.int32)):
                with self.subTest(
                    rank_invariant=invariant, recording=count is not None
                ):
                    before = torch.npu.get_rng_state()
                    ref = topk_ids_logical_to_physical(ids, info)
                    after = torch.npu.get_rng_state()
                    torch.npu.set_rng_state(before)
                    result = try_fused_dynamic_eplb_map_and_zero_weights(
                        ids,
                        weights,
                        mapping,
                        replicas,
                        valid,
                        rank_invariant=invariant,
                        count_buf=count,
                    )
                    self.assertIsNotNone(result)
                    actual, w = result
                    self.assertTrue(torch.equal(after, torch.npu.get_rng_state()))
                    self.assertTrue(torch.equal(actual.cpu(), ref.cpu()))
                    expected_weights = weights.cpu()
                    expected_weights[-1] = 0
                    self.assertTrue(torch.equal(w.cpu(), expected_weights))
                    if count is not None:
                        expected = torch.bincount(ref[:-1].cpu().flatten(), minlength=6)
                        self.assertTrue(torch.equal(count.cpu(), expected.int()))

    def test_engram_gate_and_image_bypass(self):
        from sglang.srt.hardware_backend.npu.modules.a3_engram_gate_fused import (
            try_fused_a3_engram_gate,
        )
        from sglang.srt.layers.engram import engram_gate

        gen = torch.Generator().manual_seed(37)
        x = torch.randn(3, 4, 5120, generator=gen, dtype=torch.bfloat16).npu()
        kv = torch.randn(3, 5 * 5120, generator=gen, dtype=torch.bfloat16).npu()
        weight = torch.ones(4, 5120, device="npu")
        ids = torch.tensor([0, 1, 0], device="npu")
        args = (x, kv, weight, weight, 1e-6, 1e-6, ids, 1)
        actual = try_fused_a3_engram_gate(*args)
        self.assertIsNotNone(actual)
        self.assertTrue(torch.equal(actual[1].cpu(), x[1].cpu()))
        torch.testing.assert_close(
            actual.cpu(), engram_gate(*args).cpu(), rtol=0.016, atol=0.0005
        )


if __name__ == "__main__":
    unittest.main()
