"""CPU contract tests for the Ascend MegaMoE fast preparation path."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

_HIDDEN = 8


class _OpRecorder(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func)
        return func(*args, **(kwargs or {}))


class TestMegaMoEFastPrepare(CustomTestCase):
    def setUp(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe as mega_mod

        self.mega_mod = mega_mod
        mega_mod._ROW_INDICES.clear()
        mega_mod._DUMMY_IDS.clear()

    def _run_layers(
        self,
        *,
        rows=6,
        capacity=96,
        chunk_size=0,
        topk=2,
        num_experts=8,
        ep_size=4,
        num_non_padded=4,
        valid_topk_ids=True,
        layers=1,
        env=None,
        impl_env=None,
    ):
        hidden = _HIDDEN
        local_experts = num_experts // ep_size
        inter = 4
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUW8A8Int8MoEMethod,
        )

        layer = SimpleNamespace(
            w2_kernel=object.__new__(NPUW8A8Int8MoEMethod),
            _mega_moe_w13_weights=[
                torch.zeros(hidden, 2 * inter, dtype=torch.int8)
                for _ in range(local_experts)
            ],
            w13_weight_scale=torch.ones(local_experts, 2 * inter, dtype=torch.uint64),
            _mega_moe_w2_weights=[
                torch.zeros(inter, hidden, dtype=torch.int8)
                for _ in range(local_experts)
            ],
            w2_weight_scale=torch.ones(local_experts, hidden, dtype=torch.uint64),
        )
        layer._mega_moe_w13_weights = SimpleNamespace(
            experts=layer._mega_moe_w13_weights
        )
        layer._mega_moe_w2_weights = SimpleNamespace(experts=layer._mega_moe_w2_weights)
        config = SimpleNamespace(
            layer=layer,
            num_experts=num_experts,
            activation="silu",
            gemm1_clamp_limit=None,
            gemm1_alpha=None,
            swiglu_limit=10.0,
        )
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(rows, hidden, generator=gen).bfloat16()
        ids = torch.stack(
            [
                torch.randperm(num_experts, generator=gen)[:topk].to(torch.int32)
                for _ in range(rows)
            ]
        )
        weights = torch.softmax(torch.randn(rows, topk, generator=gen), dim=-1)
        if num_non_padded is not None and num_non_padded < rows:
            weights[num_non_padded:] = 0
        count = (
            None
            if num_non_padded is None
            else torch.tensor(num_non_padded, dtype=torch.int32)
        )
        forward_batch = SimpleNamespace(num_token_non_padded=count)
        fake_op = MagicMock(
            side_effect=lambda **kw: (
                torch.zeros_like(kw["x"]),
                torch.zeros(local_experts, dtype=torch.int32),
            )
        )
        fake_op.__module__ = "sgl_kernel_npu.operators.moe.mega_moe"

        state = _MegaMoEState(
            group="ep",
            topk_ids=ids,
            topk_weights=weights,
            buffer_capacity=capacity,
            valid_topk_ids=valid_topk_ids,
            ep_size=ep_size,
            chunk_count=(rows + chunk_size - 1) // chunk_size if chunk_size else 1,
            chunk_size=chunk_size,
        )
        recorder = _OpRecorder()
        merged_env = {"SGLANG_NPU_MEGA_MOE_FAST_PREP": "1", **(env or {})}
        if impl_env is not None:
            merged_env["SGL_MEGA_MOE_ARCH22_IMPL"] = impl_env
        with (
            patch.dict(os.environ, merged_env, clear=False),
            patch.object(self.mega_mod, "_mega_moe_ops", return_value=(fake_op, None)),
            patch.object(self.mega_mod, "_get_symm_buffer", return_value=object()),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            patch.object(self.mega_mod, "has_forward_context", return_value=True),
            patch.object(
                self.mega_mod,
                "get_forward_context",
                return_value=SimpleNamespace(moe_num_token_non_padded=lambda: count),
            ),
            patch.object(
                self.mega_mod,
                "get_forward",
                return_value=SimpleNamespace(forward_batch=forward_batch),
            ),
            patch.object(
                self.mega_mod.torch.ops,
                "npu",
                SimpleNamespace(sgl_mega_moe=1),
                create=True,
            ),
            recorder,
        ):
            if impl_env is None:
                os.environ.pop("SGL_MEGA_MOE_ARCH22_IMPL", None)
            outputs = [
                self.mega_mod.run_mega_moe(x, config, state) for _ in range(layers)
            ]
        return fake_op, recorder, outputs

    @staticmethod
    def _op_names(recorder):
        return [str(op) for op in recorder.ops]

    def test_compact_index_drops_capacity_pad_and_shares_mask(self):
        fake_op, recorder, outputs = self._run_layers(layers=3, num_non_padded=4)
        self.assertEqual(len(outputs), 3)
        self.assertEqual(fake_op.call_count, 3)
        masks = []
        for call in fake_op.call_args_list:
            kw = call.kwargs
            self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
            self.assertEqual(tuple(kw["topk_ids"].shape), (6, 2))
            self.assertEqual(tuple(kw["topk_weights"].shape), (6, 2))
            self.assertEqual(kw["x_active_mask"].dtype, torch.int8)
            self.assertEqual(kw["x_active_mask"].tolist(), [1, 1, 1, 1, 0, 0])
            masks.append(kw["x_active_mask"])
        self.assertIs(masks[0], masks[1])
        self.assertIs(masks[1], masks[2])

        names = self._op_names(recorder)
        for forbidden in (
            "aten.pad",
            "aten.cat",
            "aten.where",
            "aten.all",
            "aten.any",
            "aten.masked_fill",
        ):
            self.assertFalse(
                any(forbidden in n for n in names),
                f"unexpected {forbidden} in fast prepare: {names}",
            )
        self.assertLessEqual(
            sum("aten.arange" in n for n in names),
            1,
            f"row indices must be cached across layers: {names}",
        )
        lt_count = sum("aten.lt" in n for n in names)
        self.assertEqual(lt_count, 1, f"mask must be built once, got: {names}")

    def test_chunk_masks_use_local_prefix_and_prefill_stride(self):
        # Both ranks have five physical rows. Only one has a live second
        # chunk. The shared decode buffer can be wider than a prefill chunk.
        for capacity, fast, sizes in (
            (4, True, [4, 1]),
            (8, True, [4, 1]),
            (1024, True, [1024, 1024]),
            (8, False, [8, 8]),
        ):
            for live in (4, 5):
                with self.subTest(capacity=capacity, fast=fast, live=live):
                    op, _, outputs = self._run_layers(
                        rows=5,
                        capacity=capacity,
                        chunk_size=4,
                        topk=8,
                        num_experts=16,
                        num_non_padded=live if live < 5 else None,
                        layers=2,
                        env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": str(int(fast))},
                    )
                    self.assertEqual(op.call_count, 4)
                    for output in outputs:
                        self.assertEqual(output.shape[0], 5)
                    for i, call in enumerate(op.call_args_list):
                        size = sizes[i % 2]
                        self.assertEqual(call.kwargs["x"].shape[0], size)
                        count = 4 if i % 2 == 0 else live - 4
                        self.assertEqual(
                            call.kwargs["x_active_mask"].tolist(),
                            [1] * count + [0] * (size - count),
                        )

    def test_arch35_empty_chunk_still_has_a_zero_weight_participant(self):
        x, ids, weights, mask = self.mega_mod._prepare_inputs(
            torch.empty(0, _HIDDEN),
            torch.empty(0, 2, dtype=torch.int32),
            torch.empty(0, 2),
            capacity=4,
            is_arch35=True,
        )
        self.assertIsNone(mask)
        self.assertEqual(x.shape, (1, _HIDDEN))
        self.assertEqual(ids.tolist(), [[0, 1]])
        self.assertEqual(weights.tolist(), [[0.0, 0.0]])

    def test_same_size_chunks_cache_different_masks_across_layers(self):
        op, _, _ = self._run_layers(
            rows=8, capacity=4, chunk_size=4, num_non_padded=6, layers=2
        )
        masks = [call.kwargs["x_active_mask"] for call in op.call_args_list]
        self.assertEqual(masks[0].tolist(), [1, 1, 1, 1])
        self.assertEqual(masks[1].tolist(), [1, 1, 0, 0])
        self.assertIs(masks[0], masks[2])
        self.assertIs(masks[1], masks[3])

    def test_no_padding_when_count_is_none(self):
        fake_op, recorder, _ = self._run_layers(num_non_padded=None)
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (6, _HIDDEN))
        self.assertEqual(kw["x_active_mask"].tolist(), [1] * 6)
        names = self._op_names(recorder)
        for forbidden in ("aten.pad", "aten.cat", "aten.where", "aten.lt"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_legacy_capacity_keeps_padding(self):
        fake_op, recorder, _ = self._run_layers(
            rows=6, capacity=1024, topk=8, num_experts=288, ep_size=16, num_non_padded=4
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (1024, _HIDDEN))
        self.assertEqual(tuple(kw["topk_ids"].shape), (1024, 8))
        self.assertEqual(kw["topk_ids"][6].tolist(), list(range(8)))
        self.assertEqual(kw["topk_ids"][0].tolist()[0] >= 0, True)
        self.assertEqual(kw["x_active_mask"].shape, (1024,))
        self.assertEqual(kw["x_active_mask"][:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(int(kw["x_active_mask"][4:].sum()), 0)
        names = self._op_names(recorder)
        for forbidden in ("aten.where", "aten.all", "aten.any"):
            self.assertFalse(any(forbidden in n for n in names), names)

    def test_fallback_when_env_disabled(self):
        fake_op, recorder, _ = self._run_layers(
            env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": "0"}
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        names = self._op_names(recorder)
        self.assertTrue(any("aten.where" in n for n in names), names)

    def test_fallback_when_topk_ids_not_validated(self):
        fake_op, recorder, _ = self._run_layers(
            valid_topk_ids=False, env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": "1"}
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertTrue(any("aten.where" in n for n in self._op_names(recorder)))

    def test_fallback_when_provider_selected(self):
        fake_op, recorder, _ = self._run_layers(
            env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": "1"},
            impl_env="cann_ops_transformer",
        )
        kw = fake_op.call_args.kwargs
        self.assertEqual(tuple(kw["x"].shape), (96, _HIDDEN))
        self.assertTrue(any("aten.where" in n for n in self._op_names(recorder)))

    def test_is_arch22_ascendc_active(self):
        fn = SimpleNamespace(__module__="sgl_kernel_npu.operators.moe.mega_moe")
        with (
            patch.dict(os.environ, {"SGL_MEGA_MOE_ARCH22_IMPL": "ascendc"}),
            patch.object(
                self.mega_mod.torch.ops, "npu", SimpleNamespace(), create=True
            ),
        ):
            self.assertFalse(self.mega_mod._is_arch22_ascendc_active(fn))
        with (
            patch.dict(os.environ, {"SGL_MEGA_MOE_ARCH22_IMPL": "ascendc"}),
            patch.object(
                self.mega_mod.torch.ops,
                "npu",
                SimpleNamespace(sgl_mega_moe=1),
                create=True,
            ),
        ):
            self.assertTrue(self.mega_mod._is_arch22_ascendc_active(fn))
            self.assertFalse(
                self.mega_mod._is_arch22_ascendc_active(
                    SimpleNamespace(__module__="cann_ops_transformer.ops")
                )
            )


    def test_arch22_scale_dtype_matches_backend(self):
        fake_ascendc, _, _ = self._run_layers(
            env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": "1"},
            impl_env="ascendc",
        )
        kw_ascendc = fake_ascendc.call_args.kwargs
        self.assertEqual(kw_ascendc["l1_weights_sf"][0].dtype, torch.int64)
        self.assertEqual(kw_ascendc["l2_weights_sf"][0].dtype, torch.int64)

        fake_provider, _, _ = self._run_layers(
            env={"SGLANG_NPU_MEGA_MOE_FAST_PREP": "1"},
            impl_env="cann_ops_transformer",
        )
        kw_provider = fake_provider.call_args.kwargs
        self.assertEqual(kw_provider["l1_weights_sf"][0].dtype, torch.uint64)
        self.assertEqual(kw_provider["l2_weights_sf"][0].dtype, torch.uint64)


class TestArch22OperandCache(unittest.TestCase):
    def test_prebuilt_operands_keep_addresses_on_refresh(self):
        from sglang.srt.hardware_backend.npu.moe import mega_moe

        scales = torch.arange(2 * 3, dtype=torch.int64).view(torch.uint64).reshape(2, 3)
        biases = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
        layer = SimpleNamespace(
            _mega_moe_w13_weights=[torch.empty(1)],
            w13_weight_scale=torch.empty(0),
            w13_scale_bias=torch.empty(0),
        )

        def fake_make(_layer, _prefix, _int4, _quantized, _scale_dtype):
            return layer._mega_moe_w13_weights, list(scales.unbind(0)), list(
                biases.unbind(0)
            )

        with patch.object(mega_moe, "_make_arch22_expert_args", side_effect=fake_make):
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            first = layer._prebuilt_mega_moe_w13_operands
            first_ids = [row.data_ptr() for pair in first for row in pair]
            mega_moe._refresh_arch22_int4_operands(layer, "w13")
            second = layer._prebuilt_mega_moe_w13_operands
            second_ids = [row.data_ptr() for pair in second for row in pair]
        self.assertEqual(first_ids, second_ids)

if __name__ == "__main__":
    unittest.main()
