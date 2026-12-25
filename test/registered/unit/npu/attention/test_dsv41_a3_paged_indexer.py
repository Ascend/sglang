"""CPU tests for arch22 paged candidate scoring without an NPU runtime."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
    build_a3_candidate_page_plan,
    gather_a3_page_starts,
    is_short_a3_extend,
    score_a3_candidate_pages,
    score_a3_hot_extend,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestCandidatePages(unittest.TestCase):
    def test_page_starts(self):
        table = torch.arange(4 * 33, dtype=torch.int32).view(4, 33)
        # Reordered requests, padding and repeated rows occur in graph replay.
        requests = torch.tensor([3, 0, 1, 1], dtype=torch.int32)
        for length in (0, 1, 16, 17, 33, 48):
            with self.subTest(length=length):
                starts = gather_a3_page_starts(table, requests, length, 16)
                self.assertTrue(torch.equal(starts, table[requests, :length:16]))

    def test_ragged_causal_tail(self):
        # Two queries see 73 and 74 tokens. Block 9 straddles both boundaries.
        # The third query uses a different page table. The last row is padding.
        blocks = torch.tensor(
            [[9, 12, 0, 8], [9, -1, 0, 8], [0, 8, -1, -1], [0, -1, -1, -1]],
            dtype=torch.int32,
        ).unsqueeze(1)
        plan = build_a3_candidate_page_plan(
            blocks,
            torch.tensor([0, 2, 3], dtype=torch.int32),
            torch.tensor([74, 128], dtype=torch.int32),
            torch.tensor([[2, 0], [1, -1]], dtype=torch.int32),
            num_key_pages=3,
        )
        self.assertEqual(plan.query_offsets.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(plan.used_key_rows.tolist(), [34, 36, 16, 0])
        self.assertEqual(plan.launch_key_rows.tolist(), [34, 36, 16, 1])
        self.assertEqual(plan.logical_blocks[0, :3].tolist(), [0, 8, 9])
        self.assertEqual(plan.physical_pages[0, :3].tolist(), [16, 0, 1])
        self.assertEqual(plan.physical_pages[2, 0].item(), 8)

    def test_strided_page_table(self):
        # A sliced table can have a larger storage stride than its logical width.
        table = torch.tensor([[1, 0, -1], [3, 2, -1]], dtype=torch.int32)[:, :2]
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[0, 8]], [[8, 0]]], dtype=torch.int32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([128, 128], dtype=torch.int32),
            table,
            num_key_pages=4,
        )
        self.assertEqual(plan.physical_pages.tolist(), [[8, 0], [16, 24]])

    def test_unpaired_keys_at_topk_cutoff(self):
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[7, 0]]], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
            num_key_pages=1,
        )
        keys = (
            torch.arange(64, dtype=torch.bfloat16)
            .view(1, 64, 1, 1)
            .expand(-1, -1, -1, 128)
            .contiguous()
        )

        def indexer(q, k, weights, topk, **kwargs):
            # The last block maps to virtual page 7. Both copies must contain
            # the same token, including at the boundary between blocks.
            self.assertEqual(
                k[7, :, 0, 0].tolist(), [i for i in range(56, 64) for _ in range(2)]
            )
            # Keep one of the twins and preserve singletons at both ends of
            # the second block. Neither out-of-range slot may win by score.
            slots = torch.tensor([[[0, 31, 32, 1, -1, 16]]], dtype=torch.int32)
            scores = torch.tensor([[[6.0, 5.0, 99.0, 6.0, 99.0, 5.0]]])
            return slots, scores

        result = score_a3_candidate_pages(
            indexer, torch.zeros(1, 32, 128), keys, torch.ones(1, 32), plan, topk=3
        )
        self.assertEqual(result[0, 0].item(), 56)
        self.assertEqual(set(result[0, 1:].tolist()), {0, 7})

    def test_unordered_slots_and_ties(self):
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[2, 0]], [[-1, -1]]], dtype=torch.int32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([24, 0], dtype=torch.int32),
            torch.tensor([[0], [0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def indexer(q, k, weights, topk, **kwargs):
            self.assertEqual(k.shape, (8, 16, 1, 128))
            self.assertEqual(topk, 6)
            # Neither twins nor equal scores have to be adjacent. Invalid
            # slots and the dummy key for an empty row must not survive.
            slots = torch.tensor(
                [[[16, 4, 0, 1, 5, -1]], [[0, -1, -1, -1, -1, -1]]],
                dtype=torch.int32,
            )
            scores = torch.tensor([[[1.0, 4.0, 4.0, 4.0, 4.0, 9.0]], [[2.0] * 6]])
            return slots, scores

        result = score_a3_candidate_pages(
            indexer,
            torch.zeros(2, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(2, 32),
            plan,
            topk=3,
        )
        self.assertEqual(set(result[0, :2].tolist()), {16, 18})
        self.assertEqual(result[0, 2].item(), 0)
        self.assertEqual(result[1].tolist(), [-1, -1, -1])

    def test_return_scores_compacts_aligned_with_tokens(self):
        plan = build_a3_candidate_page_plan(
            torch.tensor([[[2, 0]], [[0, -1]]], dtype=torch.int32),
            torch.tensor([0, 1, 2], dtype=torch.int32),
            torch.tensor([24, 8], dtype=torch.int32),
            torch.tensor([[0], [0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def indexer(q, k, weights, topk, **kwargs):
            self.assertEqual(topk, 6)
            # Row 0: 3 distinct keys with twins (tokens 0->16, 2->18, 8->0) plus
            # an out-of-range invalid slot carrying NaN (must be discarded).
            # Row 1: only 1 valid key (twins 0, 1) and invalid slots.
            slots = torch.tensor(
                [
                    [[32, 4, 1, 16, 0, 5]],
                    [[0, 1, -1, -1, -1, -1]],
                ],
                dtype=torch.int32,
            )
            scores = torch.tensor(
                [
                    [[float("nan"), 8.0, 10.0, 6.0, 10.0, 8.0]],
                    [[5.0, 5.0, 99.0, 99.0, 99.0, 99.0]],
                ],
                dtype=torch.bfloat16,
            )
            return slots, scores

        tokens, scores = score_a3_candidate_pages(
            indexer,
            torch.zeros(2, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(2, 32),
            plan,
            topk=3,
            return_scores=True,
        )
        # Logical block 2 occupies compacted slots 0..15 (tokens 16..23) and
        # block 0 occupies slots 16..31 (tokens 0..7).
        self.assertEqual(scores.dtype, torch.bfloat16)
        self.assertEqual(tokens[0].tolist(), [16, 18, 0])
        self.assertEqual(scores[0].float().tolist(), [10.0, 8.0, 6.0])
        self.assertEqual(tokens[1].tolist(), [0, -1, -1])
        self.assertEqual(scores[1, 0].float().item(), 5.0)
        self.assertEqual(scores[1, 1:].float().tolist(), [-torch.inf, -torch.inf])


class TestShortHotExtend(unittest.TestCase):
    def test_selector_matches_only_measured_tail_range(self):
        self.assertTrue(is_short_a3_extend([65536], [1], 1))
        self.assertTrue(is_short_a3_extend([32768, 65536, 131072], [64, 32, 1], 97))
        self.assertFalse(is_short_a3_extend([32767], [1], 1))
        self.assertFalse(is_short_a3_extend([65536], [129], 129))
        self.assertFalse(is_short_a3_extend([65536], [0], 0))
        self.assertFalse(
            is_short_a3_extend([65536, 65536, 65536, 65536], [1, 1, 1, 1], 4)
        )
        self.assertFalse(is_short_a3_extend([65536], [4], 5))

    def test_hot_extend_skips_sparse_fallback_for_unambiguous_rows(self):
        candidate_blocks = torch.tensor(
            [[[0, 1]], [[0, 1]], [[0, 1]], [[0, 1]]], dtype=torch.int32
        )
        plan = build_a3_candidate_page_plan(
            candidate_blocks,
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def paged_indexer(q, k, weights, topk, **kwargs):
            # topk = 2 * (3 + 1) = 8: 4 distinct twin-paired keys with strictly
            # descending finite scores.
            row_slots = [0, 1, 2, 3, 4, 5, 6, 7]
            row_scores = [10.0, 10.0, 8.0, 8.0, 6.0, 6.0, 4.0, 4.0]
            slots = torch.tensor([[row_slots]] * 4, dtype=torch.int32)
            scores = torch.tensor([[row_scores]] * 4)
            return slots, scores

        sparse_calls = []

        def sparse_indexer(*args, **kwargs):
            sparse_calls.append((args, kwargs))
            raise AssertionError("sparse_indexer should not be called for clean rows")

        result = score_a3_hot_extend(
            paged_indexer,
            sparse_indexer,
            torch.zeros(4, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(4, 32),
            candidate_blocks,
            plan,
            topk=3,
            sparse_kwargs={"block_table": torch.tensor([[0]], dtype=torch.int32)},
        )
        self.assertEqual(sparse_calls, [])
        self.assertEqual(result.tolist(), [[0, 1, 2]] * 4)

    def test_hot_extend_rescores_only_ambiguous_boundary_tie_rows(self):
        candidate_blocks = torch.tensor(
            [[[0, 1]], [[0, 1]], [[0, 1]], [[0, 1]]], dtype=torch.int32
        )
        plan = build_a3_candidate_page_plan(
            candidate_blocks,
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def paged_indexer(q, k, weights, topk, **kwargs):
            clean_scores = [10.0, 10.0, 8.0, 8.0, 6.0, 6.0, 4.0, 4.0]
            # Row 2 ties across the topk / topk+1 inclusion boundary (6.0 == 6.0).
            tied_scores = [10.0, 10.0, 8.0, 8.0, 6.0, 6.0, 6.0, 6.0]
            row_slots = [0, 1, 2, 3, 4, 5, 6, 7]
            slots = torch.tensor([[row_slots]] * 4, dtype=torch.int32)
            scores = torch.tensor(
                [[clean_scores], [clean_scores], [tied_scores], [clean_scores]]
            )
            return slots, scores

        rescored_rows = []

        def sparse_indexer(q, k, weights, topk, blocks, **kwargs):
            rescored_rows.append(q.shape[0])
            self.assertEqual(q.shape[0], 1)
            self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1])
            self.assertEqual(kwargs["seqused_k"].tolist(), [63])
            return torch.tensor([[7, 6, 5]], dtype=torch.int32), None

        result = score_a3_hot_extend(
            paged_indexer,
            sparse_indexer,
            torch.zeros(4, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(4, 32),
            candidate_blocks,
            plan,
            topk=3,
            sparse_kwargs={"block_table": torch.tensor([[0]], dtype=torch.int32)},
        )
        self.assertEqual(rescored_rows, [1])
        self.assertEqual(result.tolist(), [[0, 1, 2], [0, 1, 2], [7, 6, 5], [0, 1, 2]])

    def test_hot_extend_rescores_row_with_nonfinite_valid_score(self):
        candidate_blocks = torch.tensor(
            [[[0, 1]], [[0, 1]], [[0, 1]], [[0, 1]]], dtype=torch.int32
        )
        plan = build_a3_candidate_page_plan(
            candidate_blocks,
            torch.tensor([0, 4], dtype=torch.int32),
            torch.tensor([64], dtype=torch.int32),
            torch.tensor([[0]], dtype=torch.int32),
            num_key_pages=1,
        )

        def paged_indexer(q, k, weights, topk, **kwargs):
            clean = [10.0, 10.0, 8.0, 8.0, 6.0, 6.0, 4.0, 4.0]
            nan_row = [float("nan"), float("nan"), 8.0, 8.0, 6.0, 6.0, 4.0, 4.0]
            slots = torch.tensor([[[0, 1, 2, 3, 4, 5, 6, 7]]] * 4, dtype=torch.int32)
            scores = torch.tensor([[clean], [nan_row], [clean], [clean]])
            return slots, scores

        rescored_rows = []

        def sparse_indexer(q, k, weights, topk, blocks, **kwargs):
            rescored_rows.append(q.shape[0])
            self.assertEqual(q.shape[0], 1)
            return torch.tensor([[3, 2, 1]], dtype=torch.int32), None

        result = score_a3_hot_extend(
            paged_indexer,
            sparse_indexer,
            torch.zeros(4, 32, 128),
            torch.zeros(1, 64, 1, 128),
            torch.ones(4, 32),
            candidate_blocks,
            plan,
            topk=3,
            sparse_kwargs={"block_table": torch.tensor([[0]], dtype=torch.int32)},
        )
        self.assertEqual(rescored_rows, [1])
        self.assertEqual(result.tolist(), [[0, 1, 2], [3, 2, 1], [0, 1, 2], [0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
