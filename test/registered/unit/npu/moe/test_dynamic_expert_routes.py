"""Exercise dynamic expert mapping and recording on an NPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.hardware_backend.npu.moe import topk
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="extra-a-test-npu")


class TestDynamicExpertRoutes(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(topk, "routing_simulation_enabled", return_value=False)
        )
        self.recorder = Mock()
        self.enterContext(
            patch.object(
                topk,
                "get_global_expert_distribution_recorder",
                return_value=self.recorder,
            )
        )
        self.experts = 384
        self.table = torch.full(
            (self.experts, self.experts), -1, dtype=torch.int64, device="npu"
        )
        self.info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="dynamic",
            partial_logical_to_rank_dispatch_physical_map=None,
            partial_logical_to_all_physical_map=self.table,
            partial_logical_to_all_physical_map_num_valid=torch.ones(
                self.experts, dtype=torch.int64, device="npu"
            ),
            num_physical_experts=self.experts,
        )
        self.counts = torch.zeros(self.experts, device="npu", dtype=torch.int32)
        self.recorder.get_current_pass_count_buffer.return_value = self.counts

    def finalize(self, ids, valid=None, shared=0):
        config = SimpleNamespace(
            num_shared_topk_slots=shared, allow_routed_experts_capture=False
        )
        return topk._finalize_topk_npu(
            topk_ids=ids,
            topk_weights=torch.ones_like(ids, dtype=torch.float32),
            router_logits=None,
            topk_config=config,
            num_token_non_padded=valid,
            expert_location_dispatch_info=self.info,
            layer_id=0,
        )

    def test_live_placement_and_padding(self):
        ids = torch.arange(320 * 7, dtype=torch.int32).reshape(320, 7) % self.experts
        ids[:, -1] = self.experts
        device_ids = ids.to("npu")
        for shift, valid in [(1, 317), (37, 0), (1, 320)]:
            placement = (torch.arange(self.experts) + shift) % self.experts
            self.table[:, 0] = placement.to("npu")
            self.counts.fill_(3)
            actual = self.finalize(
                device_ids,
                torch.tensor([valid], device="npu", dtype=torch.int32),
                shared=1,
            )
            expected = placement[ids[:, :6]].int()
            result = actual.topk_ids.cpu()
            torch.testing.assert_close(result[:, :6], expected)
            torch.testing.assert_close(result[:, -1], ids[:, -1])
            weights = torch.ones_like(ids, dtype=torch.float32)
            weights[valid:] = 0
            torch.testing.assert_close(actual.topk_weights.cpu(), weights)
            loads = torch.bincount(expected[:valid].flatten(), minlength=self.experts)
            torch.testing.assert_close(self.counts.cpu(), loads.int() + 3)
        self.recorder.on_select_experts.assert_not_called()

    def test_missing_or_mismatched_counts_keep_recorder_hook(self):
        self.table[:, 0] = torch.arange(self.experts, device="npu")
        ids = torch.tensor([[2, 3], [5, 7]], dtype=torch.int32, device="npu")
        valid = torch.tensor([1], dtype=torch.int32, device="npu")
        hook = self.recorder.on_select_experts
        for counts in (None, self.counts[:-1]):
            with self.subTest(missing=counts is None):
                hook.reset_mock()
                self.recorder.get_current_pass_count_buffer.return_value = counts
                actual = self.finalize(ids, valid)
                torch.testing.assert_close(actual.topk_ids.cpu(), ids.cpu())
                self.assertEqual(actual.topk_weights.cpu().tolist(), [[1, 1], [0, 0]])
                hook.assert_called_once()
                recorded = hook.call_args.kwargs["topk_ids"]
                self.assertEqual(recorded.cpu().tolist(), [[2, 3], [-1, -1]])

    def test_multiple_copies_use_replica_selection(self):
        self.info.num_physical_experts += 1
        self.recorder.get_current_pass_count_buffer.return_value = torch.zeros(
            self.experts + 1, dtype=torch.int32, device="npu"
        )
        ids = torch.tensor([[2, 3]], dtype=torch.int32, device="npu")
        chosen = torch.tensor([[384, 3]], dtype=torch.int32, device="npu")
        with patch.object(
            topk, "topk_ids_logical_to_physical", return_value=chosen
        ) as remap:
            result = self.finalize(ids)
        remap.assert_called_once_with(ids, self.info)
        self.assertIs(result.topk_ids, chosen)
        self.recorder.on_select_experts.assert_called_once_with(topk_ids=chosen)

    def test_empty_batch_skips_kernel(self):
        ids = torch.empty((0, 6), dtype=torch.int32, device="npu")
        with patch.object(topk, "eplb_map_and_record") as fused:
            result = self.finalize(ids)
        fused.assert_not_called()
        self.assertEqual(result.topk_ids.shape, ids.shape)
        self.recorder.on_select_experts.assert_called_once()


if __name__ == "__main__":
    unittest.main()
