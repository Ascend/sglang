"""Validate the Ascend 950 DeepSeek-V4.1 Flash BF16 Verify projection."""

import unittest
from unittest.mock import patch

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul


class TestV41Bf16WoA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.npu.is_available():
            raise unittest.SkipTest("Requires an Ascend NPU")
        torch.npu.set_device(0)
        if not is_npu_arch35():
            raise unittest.SkipTest("Requires Ascend 950 (arch35)")
        generator = torch.Generator().manual_seed(23)
        # Small integers keep the FP32 accumulations exact regardless of tiling.
        cls.context = torch.randint(
            -8, 9, (257, 8, 4096), generator=generator, dtype=torch.int8
        ).to(device="npu", dtype=torch.bfloat16)
        cls.weight = torch.randint(
            -8, 9, (8, 1024, 4096), generator=generator, dtype=torch.int8
        ).to(device="npu", dtype=torch.bfloat16)

    def project(self, context, verify=True, enable=True):
        return _apply_wo_a_bf16_matmul(
            context,
            self.weight,
            is_decode=False,
            is_target_verify=verify,
            fast_path=True,
            npu_transpose_bmm=enable,
        )

    def test_verify_matches_einsum(self):
        for rows in (32, 64, 120, 132, 136, 192, 224, 240, 256):
            with self.subTest(rows=rows):
                context = self.context[:rows]
                expected = self.project(context, enable=False)
                with patch.object(
                    torch_npu,
                    "npu_transpose_batchmatmul",
                    wraps=torch_npu.npu_transpose_batchmatmul,
                ) as fused:
                    actual = self.project(context)
                fused.assert_called_once()
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_ineligible_shapes_use_einsum(self):
        strided = torch.empty((64, 8, 8192), dtype=torch.bfloat16, device="npu")[
            ..., ::2
        ]
        strided.copy_(self.context[:64])
        for context, verify in (
            (self.context[:31], True),
            (self.context, True),
            (self.context[:64], False),
            (strided, True),
        ):
            expected = self.project(context, verify, enable=False)
            with patch.object(torch_npu, "npu_transpose_batchmatmul") as fused:
                actual = self.project(context, verify)
            fused.assert_not_called()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_graph_replay_with_updated_context(self):
        context = self.context[:256].clone()
        self.project(context)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = self.project(context)
        for scale in (1.0, 0.5, -2.0):
            context.copy_(self.context[:256] * scale)
            graph.replay()
            expected = self.project(context, enable=False)
            torch.testing.assert_close(captured, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
