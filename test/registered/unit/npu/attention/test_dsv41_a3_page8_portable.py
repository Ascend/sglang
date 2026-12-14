"""CPU-only contracts for the DSV4.1 A3 page8 and fused-prepare port."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, stage="base-a", runner_config="cpu")

ROOT = Path(__file__).resolve().parents[5]
ATTENTION = ROOT / "python/sglang/srt/hardware_backend/npu/attention"
MOE = ROOT / "python/sglang/srt/hardware_backend/npu/moe"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


page8_plan = _load("test_page8_plan", ATTENTION / "paged_indexer_page8_plan.py")
page8_score = _load("test_page8_score", ATTENTION / "paged_indexer_page8.py")


class Page8PlanTest(unittest.TestCase):
    def test_full_blocks_compete_for_the_launch_length(self):
        # Two requests, one query row each. The candidate list is deliberately
        # wider than the visible range: row 0 sees 32 keys (all 4 full blocks),
        # row 1 sees 8 keys (only block 8, a partial block).
        blocks = torch.tensor(
            [
                [[0, 1, 2, 3]],
                [[8, 9, 10, 11]],
            ],
            dtype=torch.int32,
        )
        bounds = torch.tensor([0, 1, 2], dtype=torch.int32)
        # seqused_k is the query's visible prefix, not the candidate capacity.
        lengths = torch.tensor([32, 8], dtype=torch.int32)
        table = torch.arange(16, dtype=torch.int32).reshape(2, 8)
        logical, physical, used, launch, q_bounds = page8_plan.prepare_pages(
            blocks, bounds, lengths, table
        )
        self.assertEqual(q_bounds.tolist(), [0, 1, 2])
        self.assertEqual(logical[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(physical[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(logical[1].tolist(), [0, 0, 0, 0])
        self.assertEqual(physical[1].tolist(), [0, 0, 0, 0])
        self.assertEqual(used.tolist(), [64, 0])
        self.assertEqual(launch.tolist(), [64, 1])

    def test_masked_rows_get_a_safe_launch_length(self):
        blocks = torch.tensor([[[-1, -1, -1, -1]]], dtype=torch.int32)
        bounds = torch.tensor([0, 1], dtype=torch.int32)
        lengths = torch.tensor([0], dtype=torch.int32)
        table = torch.zeros((1, 1), dtype=torch.int32)
        logical, physical, used, launch, _ = page8_plan.prepare_pages(
            blocks, bounds, lengths, table
        )
        self.assertEqual(used.tolist(), [0])
        self.assertEqual(launch.tolist(), [1])
        self.assertTrue(torch.equal(logical, torch.zeros_like(logical)))
        self.assertTrue(torch.equal(physical, torch.zeros_like(physical)))


class Page8ScoreTest(unittest.TestCase):
    def test_page8_indices_are_translated_back_to_logical_tokens(self):
        prepared = (
            torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
            torch.tensor([[10, 11, 12, 13]], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
        )
        q = torch.empty((1, 64, 128))
        key = torch.empty((1, 64, 1, 128))

        def fake_index(*_args):
            return torch.tensor([[[0, 9, 10, 1]]], dtype=torch.int32)

        # slot 9 is past used=8 and must be masked out. Slot 1 is the second
        # logical block of the same virtual page, so it maps to logical 8.
        with patch.object(page8_score, "page8_index", side_effect=fake_index):
            result = page8_score.score_eight(q, key, None, prepared, topk=4)
        self.assertEqual(result.tolist(), [[0, -1, -1, 1]])


if __name__ == "__main__":
    unittest.main()
