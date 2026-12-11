"""CPU tests for the Dots3-Note Ascend residency and attention policy."""

import sys
import types
import unittest

try:
    import datasets  # noqa: F401
except ModuleNotFoundError:
    # test_utils imports the benchmark loader, which imports datasets at
    # module level. This CPU venv does not ship that package.
    _datasets = types.ModuleType("datasets")
    _datasets.load_dataset = None
    sys.modules["datasets"] = _datasets

import torch
from sglang.srt.hardware_backend.npu.dots3.plan import (
    require_dots3_device,
    residency_plan,
    select_attn_path,
    sliding_window_write_index,
    stored_attention_backend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_FP8_CHECKPOINT = "dots-studio/dots3-note-prev-fp8"


class TestDots3NpuSchedule(CustomTestCase):
    def _select(self, backend, **overrides):
        flags = {
            "use_swa": False,
            "is_decode_or_idle": False,
            "is_target_verify": False,
            "is_draft_extend_v2": False,
            "is_extend_without_speculative": False,
            "is_context_parallel_extend": False,
            "use_nsa": False,
        }
        flags.update(overrides)
        return select_attn_path(backend, **flags)

    def test_bf16_577_gib_is_not_resident_on_8x64(self):
        plan = residency_plan("bf16", 577, 8, 64)
        self.assertFalse(plan.resident)
        self.assertEqual(plan.reason, "bf16_exceeds_node")
        self.assertEqual(plan.schedule, "fp8_time_sliced")
        self.assertEqual(plan.checkpoint, _FP8_CHECKPOINT)
        self.assertEqual(plan.phases, ("prefill/extend", "decode"))
        self.assertEqual(plan.draft_weight_policy, "share_target")
        self.assertEqual(plan.weight_gib, 577)

    def test_fp8_without_measured_weight_is_not_resident(self):
        plan = residency_plan("fp8", None, 8, 64)
        self.assertFalse(plan.resident)
        self.assertIsNone(plan.weight_gib)
        self.assertEqual(plan.schedule, "fp8_time_sliced_unmeasured")
        self.assertEqual(plan.checkpoint, _FP8_CHECKPOINT)
        self.assertEqual(plan.reason, "fp8_weight_unmeasured")
        # The checkpoint name contains digits. A missing measurement must
        # still not invent a GiB figure.
        self.assertNotRegex(plan.reason, r"\d+\s*GiB")
        self.assertNotRegex(plan.schedule, r"\d+\s*GiB")

    def test_fp8_measured_weight_under_budget_is_resident(self):
        budget = 8 * 64 * 0.87
        self.assertLess(100, budget)
        plan = residency_plan("fp8", 100, 8, 64)
        self.assertTrue(plan.resident)
        self.assertEqual(plan.schedule, "fp8_time_sliced")
        self.assertEqual(plan.checkpoint, _FP8_CHECKPOINT)
        self.assertEqual(plan.weight_gib, 100)
        self.assertEqual(plan.phases, ("prefill/extend", "decode"))

    def test_fp8_measured_weight_over_budget_is_not_resident(self):
        plan = residency_plan("fp8", 500, 8, 64, mem_fraction=0.87)
        self.assertFalse(plan.resident)
        self.assertEqual(plan.reason, "fp8_exceeds_budget")
        self.assertEqual(plan.checkpoint, _FP8_CHECKPOINT)

    def test_fp8_weight_equal_to_budget_is_resident(self):
        plan = residency_plan("fp8", 64, 2, 64, mem_fraction=0.5)
        self.assertTrue(plan.resident)

    def test_separate_draft_copy_is_rejected(self):
        with self.assertRaises(ValueError):
            residency_plan(
                "fp8", 100, 8, 64, draft_weight_policy="separate_copy"
            )
        with self.assertRaises(ValueError):
            residency_plan(
                "bf16", 577, 8, 64, draft_weight_policy="separate_copy"
            )

    def test_negative_weight_and_missing_bf16_weight_are_rejected(self):
        with self.assertRaises(ValueError):
            residency_plan("fp8", -1, 8, 64)
        with self.assertRaises(ValueError):
            residency_plan("bf16", None, 8, 64)
        with self.assertRaises(ValueError):
            residency_plan("int4", 10, 8, 64)

    def test_sliding_window_rejects_bad_window_and_negative_positions(self):
        positions = torch.tensor([0, 1], dtype=torch.long)
        with self.assertRaises(ValueError):
            sliding_window_write_index(positions, 0)
        with self.assertRaises(ValueError):
            sliding_window_write_index(positions, -4)
        with self.assertRaises(ValueError):
            sliding_window_write_index(positions, True)
        with self.assertRaises(ValueError):
            sliding_window_write_index(torch.tensor([0, -1]), 4)

    def test_sliding_window_index_matches_modulo(self):
        window = 8
        positions = torch.tensor([0, 1, window, window + 1], dtype=torch.int32)
        got = sliding_window_write_index(positions, window)
        expect = torch.tensor([0, 1, 0, 1], dtype=torch.long)
        self.assertEqual(got.dtype, torch.long)
        self.assertEqual(tuple(got.shape), tuple(positions.shape))
        self.assertTrue(torch.equal(got, expect))

    def test_fa3_and_triton_attention_paths(self):
        self.assertEqual(
            self._select("fa3", use_swa=True, is_decode_or_idle=True),
            "MLA",
        )
        self.assertEqual(
            self._select(
                "fa3",
                use_swa=True,
                is_extend_without_speculative=True,
            ),
            "SWA_MHA",
        )
        self.assertEqual(
            self._select("fa3", is_extend_without_speculative=True),
            "MHA_CHUNKED_KV",
        )
        self.assertEqual(self._select("triton", use_swa=True), "MLA")
        self.assertEqual(
            self._select(
                "FlashAttentionBackend",
                is_extend_without_speculative=True,
            ),
            "MHA_CHUNKED_KV",
        )

    def test_ascend_attention_paths_match_fa3(self):
        self.assertEqual(
            self._select("ascend", use_swa=True, is_decode_or_idle=True),
            "MLA",
        )
        self.assertEqual(
            self._select(
                "ascend",
                use_swa=True,
                is_extend_without_speculative=True,
            ),
            "SWA_MHA",
        )
        self.assertEqual(
            self._select("ascend", is_extend_without_speculative=True),
            "MHA_CHUNKED_KV",
        )
        self.assertEqual(self._select("ascend", is_decode_or_idle=True), "MLA")
        self.assertEqual(
            self._select("AscendAttnBackend", is_decode_or_idle=True),
            "MLA",
        )
        self.assertEqual(
            stored_attention_backend("AscendAttnBackend", use_nsa=False),
            "fa3",
        )
        self.assertEqual(
            stored_attention_backend("FlashAttentionBackend", use_nsa=False),
            "fa3",
        )
        self.assertEqual(stored_attention_backend("triton", use_nsa=False), "triton")

    def test_unknown_backend_and_swa_context_parallel_are_rejected(self):
        with self.assertRaises(NotImplementedError) as unknown:
            self._select("flashinfer")
        self.assertIn("flashinfer", str(unknown.exception))
        with self.assertRaises(NotImplementedError) as cp_extend:
            self._select(
                "fa3",
                use_swa=True,
                is_context_parallel_extend=True,
                is_extend_without_speculative=True,
            )
        self.assertIn("--enable-prefill-cp", str(cp_extend.exception))
        with self.assertRaises(NotImplementedError):
            self._select(
                "ascend",
                use_swa=True,
                is_context_parallel_extend=True,
            )

    def test_device_gate_allows_cuda_and_npu_only(self):
        self.assertIsNone(require_dots3_device(True, False))
        self.assertIsNone(require_dots3_device(False, True))
        self.assertIsNone(require_dots3_device(True, True))
        with self.assertRaises(RuntimeError) as rejected:
            require_dots3_device(False, False)
        message = str(rejected.exception)
        self.assertIn("CUDA and Ascend NPU", message)
        self.assertNotIn("only supports CUDA", message)


if __name__ == "__main__":
    unittest.main()
