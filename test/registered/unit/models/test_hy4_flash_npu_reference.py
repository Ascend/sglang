"""CPU contracts for the Hy4-Flash non-CUDA reference. No NPU and no server."""

import unittest

import torch

from sglang.srt.models.hy4_flash_npu import (
    ascend_910b3_fp8_plan,
    ascend_attention_backend_for_hy4_flash,
    hy4_flash_vs_hy4,
    identity_pages,
    ihc_post_torch,
    indexpool_expand_torch,
    indexpool_logits_torch,
    mean_group_keys_reference,
    select_index_groups,
    sliding_window_indices,
    topk_torch,
    window_indices_torch,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class Hy4FlashNpuReferenceTest(unittest.TestCase):
    def test_architecture_and_backend_choice(self):
        delta = hy4_flash_vs_hy4()
        self.assertIn("sliding", delta["sliding_window"])
        self.assertIn("Engram", delta["engram"])
        self.assertIn("not DeepSeek", delta["not_deepseek_kpool"])
        self.assertEqual(ascend_attention_backend_for_hy4_flash(1), "ascend")
        self.assertEqual(ascend_attention_backend_for_hy4_flash(4), "ascend-dsa")

    def test_fp8_plan_is_arithmetic_only(self):
        plan = ascend_910b3_fp8_plan()
        self.assertEqual(plan["devices"], 8)
        self.assertAlmostEqual(plan["weight_gib_per_device_tp"], 27.5)
        self.assertAlmostEqual(plan["headroom_gib_per_device"], 36.5)
        self.assertTrue(plan["fits_weights"])
        self.assertIsNone(plan["measured_throughput"])
        self.assertIsNone(plan["measured_accuracy"])
        tight = ascend_910b3_fp8_plan(checkpoint_gib=512.0)
        self.assertFalse(tight["fits_weights"])

    def test_topk_torch_keeps_finite_columns(self):
        logits = torch.tensor([[0.2, float("-inf"), 0.9, 0.1]])
        values, indices = topk_torch(logits, 2)
        self.assertEqual(indices[0].tolist(), [2, 0])
        self.assertAlmostEqual(values[0, 0].item(), 0.9)

    def test_window_matches_the_published_contract(self):
        positions = torch.tensor([5, 0, -1])
        pages = identity_pages(1, 6, positions.device)
        rows = torch.zeros(3, dtype=torch.int64)
        out = window_indices_torch(positions, pages, rows, None, window=4, topk=4)
        self.assertEqual(out[0].tolist(), [2, 3, 4, 5])
        self.assertEqual(out[1].tolist(), [0, -1, -1, -1])
        self.assertEqual(out[2].tolist(), [-1, -1, -1, -1])

    def test_sliding_window_decode_and_extend(self):
        decode = sliding_window_indices(
            torch.tensor([6]), None, decode=True, window=4, topk=4
        )
        self.assertEqual(decode[0].tolist(), [2, 3, 4, 5])
        extend = sliding_window_indices(
            torch.tensor([6]),
            torch.tensor([2]),
            decode=False,
            window=3,
            topk=3,
        )
        self.assertEqual(extend[0].tolist(), [2, 3, 4])
        self.assertEqual(extend[1].tolist(), [3, 4, 5])

    def test_expand_packs_history_then_own_group(self):
        positions = torch.tensor([7])
        pages = identity_pages(1, 8, positions.device)
        picked = torch.tensor([[0, 1]])
        values = torch.tensor([[1.0, float("-inf")]])
        out = indexpool_expand_torch(
            picked,
            values,
            positions,
            pages,
            torch.zeros(1, dtype=torch.int64),
            None,
            topk=12,
        )
        self.assertEqual(
            out[0].tolist(),
            [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1],
        )

    def test_logits_hide_the_query_group(self):
        query = torch.tensor([[[1.0, 0.0]]])
        weights = torch.tensor([[1.0]])
        keys = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        scales = torch.tensor([1.0, 1.0])
        logits = indexpool_logits_torch(query, weights, keys, scales, torch.tensor([4]))
        self.assertAlmostEqual(logits[0, 0].item(), 1.0)
        self.assertEqual(logits[0, 1].item(), float("-inf"))

    def test_reference_select_is_causal(self):
        token_keys = torch.zeros(8, 4)
        token_keys[:4, 0] = 1
        token_keys[4:, 1] = 1
        group_keys, scales = mean_group_keys_reference(token_keys)
        query = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        weights = torch.ones(1, 1)
        pages = identity_pages(1, 8, token_keys.device)
        out = select_index_groups(
            query,
            weights,
            group_keys,
            scales,
            torch.tensor([7]),
            pages,
            torch.zeros(1, dtype=torch.int64),
            group_budget=1,
            index_topk=8,
        )
        self.assertEqual(out[0].tolist(), [0, 1, 2, 3, 4, 5, 6, 7])

    def test_ihc_post_matches_the_eager_formula(self):
        output = torch.tensor([[1.0, 2.0]])
        residual = torch.tensor([[[3.0, 4.0], [5.0, 6.0]]])
        post = torch.tensor([[0.5, 2.0]])
        got = ihc_post_torch(output, residual, post)
        self.assertTrue(torch.allclose(got, torch.tensor([[[3.5, 5.0], [7.0, 10.0]]])))


if __name__ == "__main__":
    unittest.main()
