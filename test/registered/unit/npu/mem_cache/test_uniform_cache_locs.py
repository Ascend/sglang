"""Test the NPU uniform speculative window without requiring a device."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative import cache_locs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestUniformCacheLocs(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.multiple(
                cache_locs,
                _is_npu=True,
                _is_cuda=False,
                _is_hip=False,
                _is_musa=False,
                _is_xpu=False,
            )
        )
        # Slot IDs must differ from their flat indices in the table.
        self.table = torch.arange(4 * 192, dtype=torch.int32).view(4, 192).flip(1)
        self.rows = torch.tensor([3, 1, 3], dtype=torch.int32)
        self.starts = torch.tensor([125, 7, 64], dtype=torch.int32)

    def gather(self, width, **kwargs):
        return cache_locs.assign_extend_cache_locs_uniform_func(
            self.rows, self.table, self.starts, len(self.rows), width, "cpu", **kwargs
        )

    def test_wide_windows(self):
        # Reordered and repeated request rows, with a window crossing a page.
        for width in (17, 20, 33):
            with self.subTest(width=width):
                positions = self.starts[:, None] + torch.arange(width)
                expected = self.table[self.rows[:, None], positions].flatten()
                torch.testing.assert_close(self.gather(width), expected)

    def test_optional_outputs(self):
        positions = torch.empty((3, 20), dtype=torch.int64)
        bonus = torch.tensor([101, 102, 103])
        anchors = torch.full_like(positions, -1)
        slots = self.gather(
            20, positions_out=positions, anchor_src=bonus, anchor_out=anchors
        )
        torch.testing.assert_close(positions, self.starts[:, None] + torch.arange(20))
        torch.testing.assert_close(anchors[:, 0], bonus)
        self.assertTrue((anchors[:, 1:] == -1).all())
        torch.testing.assert_close(
            slots, self.table[self.rows[:, None], positions].flatten()
        )

    def test_native_boundary(self):
        positions = torch.empty((3, 16), dtype=torch.int64)
        with patch.object(cache_locs, "assign_extend_cache_locs_func") as native:
            self.assertIs(self.gather(16, positions_out=positions), native.return_value)
            native.assert_called_once()
        torch.testing.assert_close(positions, self.starts[:, None] + torch.arange(16))

    def test_empty_batch(self):
        self.rows = self.rows[:0]
        self.starts = self.starts[:0]
        torch.testing.assert_close(self.gather(20), self.table.new_empty(0))


if __name__ == "__main__":
    unittest.main()
