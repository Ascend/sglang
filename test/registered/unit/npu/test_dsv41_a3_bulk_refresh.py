"""A3 W4A8 cache refresh must preserve graph addresses after online EPLB."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.moe import mega_moe as mm
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestBulkRefresh(unittest.TestCase):
    def test_refit_updates_live_rows(self):
        for enabled, a3 in ((False, True), (True, True), (True, False)):
            with self.subTest(enabled=enabled, a3=a3):
                self._refresh(enabled, a3)

    def _refresh(self, enabled, a3):
        layer = SimpleNamespace(_dsv41_a3=a3)
        layer._mega_moe_w13_weights = SimpleNamespace(experts=[torch.empty(4, 2)] * 3)
        layer.w13_weight_scale = torch.arange(48, dtype=torch.float32).view(3, 16)
        layer.w13_scale_bias = torch.arange(48, dtype=torch.bfloat16).view(3, 16)

        def rows():
            return layer._prebuilt_mega_moe_w13_operands

        def pointers():
            return [t.data_ptr() for group in rows() for t in group]

        with (
            patch.object(
                mm.envs.SGLANG_OPT_DSV41_A3_EPLB_BULK_COPY, "get", return_value=enabled
            ),
            patch.object(mm, "_mega_moe_ops", return_value=(None, None)),
            patch.object(mm, "_is_arch22_ascendc_active", return_value=True),
        ):
            mm._refresh_arch22_int4_operands(layer, "w13")
            self.assertEqual(
                hasattr(layer, "_prebuilt_mega_moe_w13_operands_storage"),
                a3 and enabled,
            )
            first = pointers()
            if not a3:
                return
            for delta in (1.0, -4.0, 0.5):
                label = layer.w13_weight_scale.add_(delta)
                bias = layer.w13_scale_bias.add_(delta)
                mm._refresh_arch22_int4_operands(layer, "w13")
                self.assertEqual(pointers(), first)
                expected = (label.view(torch.int32).long() & 0xFFFFFFFF) | (1 << 46)
                self.assertTrue(torch.equal(torch.stack(rows()[0]), expected))
                self.assertTrue(torch.equal(torch.stack(rows()[1]), bias.float()))
            layer.w13_scale_bias = torch.zeros(3, 17)
            with self.assertRaisesRegex(ValueError, "graph refit changed"):
                mm._refresh_arch22_int4_operands(layer, "w13")


if __name__ == "__main__":
    unittest.main()
