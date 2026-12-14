"""CPU tests for arch22 paged candidate scoring without an NPU runtime."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
    A3_EXTEND_CANDIDATE_PAGE_MAX_ROWS,
    build_a3_candidate_page_plan,
    extend_uses_candidate_pages,
    gather_a3_page_starts,
    score_a3_candidate_pages,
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

    def test_extend_row_limit(self):
        # A 2,560-token per-rank chunk is --chunked-prefill-size 40960 over 16
        # attention-DP ranks: the suffix prefill after an L3 hit. Larger
        # batches keep the native sparse indexer.
        self.assertEqual(A3_EXTEND_CANDIDATE_PAGE_MAX_ROWS, 2560)
        prefix = [131072 - 2560]
        cases = ((1, True), (512, True), (2560, True), (2561, False), (0, False))
        for rows, expected in cases:
            with self.subTest(rows=rows):
                self.assertEqual(extend_uses_candidate_pages(prefix, rows), expected)
        # Every request needs a long cached prefix. One short prefix makes the
        # batch a prefill.
        self.assertFalse(extend_uses_candidate_pages([32767], 128))
        self.assertTrue(extend_uses_candidate_pages([32768], 128))
        self.assertFalse(extend_uses_candidate_pages([131072, 1024], 128))
        self.assertFalse(extend_uses_candidate_pages(None, 128))
        self.assertFalse(extend_uses_candidate_pages([], 128))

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


if __name__ == "__main__":
    unittest.main()
