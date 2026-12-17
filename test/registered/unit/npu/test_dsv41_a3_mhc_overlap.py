"""Check the lifetime of A3 per-forward and per-FFN work."""

import unittest
from types import SimpleNamespace
from unittest import skipUnless
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.hardware_backend.npu.moe.mega_moe import a3_mhc_pre, launch_gate_mhc_pre
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestVerifyMask(unittest.TestCase):
    def test_verify_mask_scope(self):
        count = torch.tensor([2], dtype=torch.int32)
        row_mask = mega_moe._get_active_mask
        scope = mega_moe.a3_verify_mask_scope
        fwd = SimpleNamespace(forward_batch=None)
        with patch.object(mega_moe, "get_forward", return_value=fwd):
            with scope(count):
                mask = row_mask(4, count, dsv41_a3=True)
                self.assertEqual(mask.tolist(), [1, 1, 0, 0])
                self.assertIs(mask, row_mask(4, count, dsv41_a3=True))
                self.assertIsNot(mask, row_mask(4, count))
                self.assertEqual(row_mask(1, count, dsv41_a3=True).tolist(), [1])
                with self.assertRaisesRegex(ValueError, "nested"):
                    with scope(count):
                        self.assertIsNot(mask, row_mask(4, count, dsv41_a3=True))
                        raise ValueError("nested")
                self.assertIs(mask, row_mask(4, count, dsv41_a3=True))
            self.assertIsNone(mega_moe._a3_verify_masks.get())
            count.fill_(3)
            with scope(count):
                fresh = row_mask(4, count, dsv41_a3=True)
                self.assertEqual(fresh.tolist(), [1, 1, 1, 0])
                self.assertIsNot(mask, fresh)

    @skipUnless(hasattr(torch, "npu") and torch.npu.is_available(), "NPU required")
    def test_verify_mask_graph(self):
        count = torch.tensor([11], device="npu", dtype=torch.int32)

        def step():
            with mega_moe.a3_verify_mask_scope(count):
                a = mega_moe._get_active_mask(115, count, dsv41_a3=True)
                b = mega_moe._get_active_mask(115, count, dsv41_a3=True)
                self.assertIs(a, b)
                return a

        step()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            captured = step()
        for n in (0, 115, 37, 1, 80, 114):
            count.fill_(n)
            g.replay()
            self.assertEqual(captured.cpu().tolist(), [1] * n + [0] * (115 - n))


class TestMhcOverlap(unittest.TestCase):
    def test_attn_scope(self):
        from sglang.srt.models.deepseek_v4_platform_stage import _defer_a3_attn_pre

        mode = Mock()
        batch = SimpleNamespace(forward_mode=mode)
        mode.is_target_verify.return_value = True
        stream = object()
        attn = SimpleNamespace()
        layer = SimpleNamespace(self_attn=attn)
        self.assertFalse(_defer_a3_attn_pre(None, batch, stream))
        self.assertFalse(_defer_a3_attn_pre(layer, batch, stream))
        attn._a3_mhc_q_overlap = True
        attn.wq_b = SimpleNamespace()
        self.assertFalse(_defer_a3_attn_pre(layer, batch, stream))
        kernel = type("NPUW8A8Int8DynamicLinearMethod", (), {})()
        attn.wq_b.scheme = SimpleNamespace(kernel=kernel)
        self.assertFalse(_defer_a3_attn_pre(layer, batch, None))
        self.assertTrue(_defer_a3_attn_pre(layer, batch, stream))
        mode.is_target_verify.return_value = False
        self.assertFalse(_defer_a3_attn_pre(layer, batch, stream))

    def test_owner_lifetime(self):
        key = object()
        other = object()
        callback = Mock()
        layer = SimpleNamespace(_a3_mhc_owner=key)
        launch_gate_mhc_pre(key)
        first = a3_mhc_pre.set((layer, callback))
        try:
            launch_gate_mhc_pre(None)
            launch_gate_mhc_pre(other)
            callback.assert_not_called()
            second = a3_mhc_pre.set((SimpleNamespace(), callback))
            try:
                launch_gate_mhc_pre(key)
                launch_gate_mhc_pre(None)
                callback.assert_not_called()
            finally:
                a3_mhc_pre.reset(second)
            launch_gate_mhc_pre(key)
        finally:
            a3_mhc_pre.reset(first)
        launch_gate_mhc_pre(key)
        callback.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
