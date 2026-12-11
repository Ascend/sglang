"""CPU and mock coverage for DeepSeek-V4-Flash-Vision on Ascend.

No ``torch_npu`` hardware and no fabricated NPU accuracy or throughput numbers.
Patches stay inside each test and are removed on cleanup.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from sglang.srt.configs.model_config import ModelConfig, has_deepseek_v4_vision
from sglang.srt.hardware_backend.npu.dsv4.dsv4_vision import (
    _cubic_weights_1d,
    materialize_image_npu,
    pack_dsv4_vision_inputs,
)
from sglang.srt.hf_transformers.common import _DeepseekV4ConfigAlias
from sglang.srt.layers.attention.vision import prepare_vision_attention_metadata
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    _engram_image_token_id,
    _has_dsv4_vision,
    _v41_vision_a2a_supported,
)
from sglang.srt.models.deepseek_v41_vit import ViT, get_vision_cos_sin
from sglang.srt.multimodal.deepseek_v41_image_processing import (
    image_token_types,
    materialize_image_gpu,
    patchify_image,
)
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    BaseMultiModalProcessorOutput,
)
from sglang.srt.multimodal.processors.deepseek_v41 import DeepseekV41ImageProcessor
from sglang.srt.runtime_context import get_context, get_mm, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from torch import nn

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_IMAGE_TOKEN_ID = 129264


class _VisionArgs:
    vision_dim = 32
    vision_n_heads = 4
    vision_n_layers = 2
    vision_inter_dim = 64
    vision_rope_theta = 10000.0
    vision_patch_size = 4
    vision_downsample_ratio = 2


class _Stop(Exception):
    def __init__(self, kind, payload):
        super().__init__(kind)
        self.kind = kind
        self.payload = payload


def _plan(**overrides):
    base = {
        "height": 8,
        "width": 8,
        "resize_h": 8,
        "resize_w": 8,
        "patch_size": 4,
        "top": 0,
        "left": 0,
    }
    base.update(overrides)
    return base


def _pixels(height, width, *, channels=3, ndim_ok=True):
    if not ndim_ok:
        return torch.zeros(channels, height)
    return torch.randint(0, 256, (channels, height, width), dtype=torch.float32)


def _init_vit(vit: ViT) -> ViT:
    for param in vit.parameters():
        if param.is_floating_point():
            nn.init.normal_(param, mean=0.0, std=0.02)
    for module in vit.modules():
        if type(module).__name__ == "RMSNorm":
            module.weight.data.fill_(1)
    return vit


def _publish_cpu_runtime(test):
    override = get_context().override_server_args(tp_size=1, device="cpu")
    override.install()
    test.addCleanup(override.restore)


@contextmanager
def _parallel_groups():
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    with get_parallel().override(
        attn_tp_rank=0,
        attn_tp_size=1,
        tp_size=1,
        tp_rank=0,
        tp_group=group,
        attn_tp_group=group,
    ):
        yield


def _mini_checkpoint(vision_n_layers):
    directory = tempfile.mkdtemp(prefix="dsv4_vision_cfg_")
    payload = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 128,
        "max_position_embeddings": 256,
        "head_dim": 32,
        "qk_rope_head_dim": 16,
        "sliding_window": 64,
        "index_head_dim": 16,
        "compress_ratios": [4, 128],
        "rope_scaling": None,
        "vision_n_layers": vision_n_layers,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "moe_intermediate_size": 32,
        "num_experts_per_tok": 2,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000,
        "bos_token_id": 0,
        "eos_token_id": 1,
    }
    with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return directory


class TestTopologyAndConfig(unittest.TestCase):
    def test_config_alias_defaults_and_omitted_image_token(self):
        bare = _DeepseekV4ConfigAlias()
        self.assertEqual(bare.vision_n_layers, 0)
        self.assertEqual(bare.image_token_id, _IMAGE_TOKEN_ID)
        omitted = _DeepseekV4ConfigAlias(vision_n_layers=32)
        self.assertEqual(omitted.vision_n_layers, 32)
        self.assertFalse(hasattr(omitted, "_image_token_from_checkpoint"))
        self.assertEqual(omitted.image_token_id, _IMAGE_TOKEN_ID)

    def test_has_deepseek_v4_vision_positive(self):
        cases = (
            SimpleNamespace(model_type="deepseek_v4", vision_n_layers=32),
            SimpleNamespace(model_type="deepseek_v41", vision_n_layers=1),
        )
        for config in cases:
            with self.subTest(model_type=config.model_type):
                self.assertTrue(has_deepseek_v4_vision(config))

    def test_has_deepseek_v4_vision_negative(self):
        cases = {
            "zero": SimpleNamespace(model_type="deepseek_v4", vision_n_layers=0),
            "none": SimpleNamespace(model_type="deepseek_v4", vision_n_layers=None),
            "negative": SimpleNamespace(model_type="deepseek_v4", vision_n_layers=-1),
            "v3": SimpleNamespace(model_type="deepseek_v3", vision_n_layers=32),
            "missing": SimpleNamespace(),
        }
        for name, config in cases.items():
            with self.subTest(name=name):
                self.assertFalse(has_deepseek_v4_vision(config))

    def test_runtime_helpers_positive(self):
        config = SimpleNamespace(model_type="deepseek_v4", vision_n_layers=32)
        self.assertTrue(_has_dsv4_vision(config))
        self.assertEqual(_engram_image_token_id(config), _IMAGE_TOKEN_ID)
        explicit = SimpleNamespace(
            model_type="deepseek_v41", vision_n_layers=8, image_token_id=7
        )
        self.assertTrue(_has_dsv4_vision(explicit))
        self.assertEqual(_engram_image_token_id(explicit), 7)

    def test_engram_image_token_none_falls_back(self):
        config = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            image_token_id=None,
        )
        self.assertEqual(_engram_image_token_id(config), _IMAGE_TOKEN_ID)
        # 0 is a real id. Only a missing or null field uses the default.
        zero = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            image_token_id=0,
        )
        self.assertEqual(_engram_image_token_id(zero), 0)

    def test_runtime_helpers_language_model_only(self):
        config = SimpleNamespace(
            model_type="deepseek_v4",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertFalse(_has_dsv4_vision(config))
        self.assertIsNone(_engram_image_token_id(config))

    def test_model_config_multimodal_with_vision_layers(self):
        directory = _mini_checkpoint(32)
        self.addCleanup(shutil.rmtree, directory, True)
        config = ModelConfig(
            directory,
            trust_remote_code=True,
            dtype="bfloat16",
            enable_multimodal=True,
        )
        self.assertTrue(config.is_multimodal)
        self.assertTrue(config.is_image_understandable_model)

    def test_model_config_text_only_without_vision_layers(self):
        directory = _mini_checkpoint(0)
        self.addCleanup(shutil.rmtree, directory, True)
        config = ModelConfig(
            directory,
            trust_remote_code=True,
            dtype="bfloat16",
            enable_multimodal=True,
        )
        self.assertFalse(config.is_multimodal)
        self.assertFalse(config.is_image_understandable_model)

    def test_model_config_language_model_only_disables_multimodal(self):
        directory = _mini_checkpoint(32)
        self.addCleanup(shutil.rmtree, directory, True)
        config = ModelConfig(
            directory,
            trust_remote_code=True,
            dtype="bfloat16",
            enable_multimodal=True,
            language_model_only=True,
        )
        self.assertTrue(config.is_lm_only)
        self.assertFalse(config.is_multimodal)
        self.assertFalse(config.is_image_understandable_model)


class TestImagePreprocess(unittest.TestCase):
    def test_materialize_npu_matches_gpu_reference(self):
        cases = (
            ((560, 560), (392, 392), False),
            ((1920, 1080), (1344, 756), False),
            ((333, 517), (233, 361), False),
            ((64, 64), (96, 96), False),
            ((140, 140), (140, 140), True),
        )
        torch.manual_seed(0)
        for (in_h, in_w), (out_h, out_w), identity in cases:
            with self.subTest(src=(in_h, in_w), dst=(out_h, out_w)):
                pixels = torch.randint(0, 256, (3, in_h, in_w), dtype=torch.float32)
                plan = {
                    "height": out_h,
                    "width": out_w,
                    "resize_h": out_h,
                    "resize_w": out_w,
                    "patch_size": 1,
                    "top": 0,
                    "left": 0,
                }
                got = materialize_image_npu(pixels, plan)
                ref = materialize_image_gpu(pixels, plan)
                n_h, n_w = out_h, out_w
                self.assertEqual(got.shape, (n_h * n_w, 3, 1, 1))
                self.assertEqual(got.dtype, torch.bfloat16)
                max_abs = (got.float() - ref.float()).abs().max().item()
                if identity:
                    self.assertEqual(max_abs, 0)
                else:
                    self.assertLessEqual(max_abs, 0.015)

    def test_materialize_npu_padded_patchify_matches_gpu(self):
        torch.manual_seed(1)
        cases = (
            {
                "src": (128, 160),
                "height": 140,
                "width": 140,
                "resize_h": 96,
                "resize_w": 112,
                "patch_size": 14,
                "top": 14,
                "left": 14,
            },
            {
                "src": (20, 30),
                "height": 28,
                "width": 42,
                "resize_h": 14,
                "resize_w": 28,
                "patch_size": 14,
                "top": 14,
                "left": 14,
            },
            {
                "src": (18, 22),
                "height": 16,
                "width": 20,
                "resize_h": 8,
                "resize_w": 12,
                "patch_size": 4,
                "top": 4,
                "left": 4,
            },
        )
        pad = ((torch.tensor(127.0) / 255.0 - 0.5) / 0.5).to(torch.bfloat16)
        for case in cases:
            src_h, src_w = case["src"]
            with self.subTest(src=case["src"], patch=case["patch_size"]):
                pixels = torch.randint(0, 256, (3, src_h, src_w), dtype=torch.float32)
                plan = {key: value for key, value in case.items() if key != "src"}
                got = materialize_image_npu(pixels, plan)
                ref = materialize_image_gpu(pixels, plan)
                patch = plan["patch_size"]
                n_h = plan["height"] // patch
                n_w = plan["width"] // patch
                self.assertEqual(got.shape, (n_h * n_w, 3, patch, patch))
                self.assertEqual(got.dtype, torch.bfloat16)
                self.assertEqual(ref.shape, got.shape)
                self.assertTrue(torch.all((got.float() - ref.float()).abs() <= 0.015))
                canvas = (
                    got.reshape(n_h, n_w, 3, patch, patch)
                    .permute(2, 0, 3, 1, 4)
                    .reshape(3, plan["height"], plan["width"])
                )
                rows = torch.arange(plan["height"])[:, None]
                cols = torch.arange(plan["width"])[None, :]
                padded = (
                    (rows < plan["top"])
                    | (rows >= plan["top"] + plan["resize_h"])
                    | (cols < plan["left"])
                    | (cols >= plan["left"] + plan["resize_w"])
                )
                self.assertGreater(int(padded.sum()), 0)
                self.assertTrue(
                    torch.equal(canvas[:, padded], pad.expand(3, int(padded.sum())))
                )
                self.assertFalse(
                    torch.equal(canvas[:, ~padded], pad.expand(3, int((~padded).sum())))
                )

    def test_cubic_weights_do_not_item_non_cpu_tensors(self):
        original_item = torch.Tensor.item
        offenders = []

        def _item(tensor):
            if tensor.device.type != "cpu":
                offenders.append(tensor.device.type)
                raise AssertionError(f".item() on {tensor.device}")
            return original_item(tensor)

        class _ProxyDevice:
            type = "npu"
            index = 0

        moved = []
        original_to = torch.Tensor.to

        def _to(tensor, *args, **kwargs):
            dest = args[0] if args else kwargs.get("device")
            dest_type = dest if isinstance(dest, str) else getattr(dest, "type", None)
            if dest_type == "npu":
                moved.append(tuple(tensor.shape))
                return tensor
            return original_to(tensor, *args, **kwargs)

        pixels = torch.randint(0, 256, (3, 16, 18), dtype=torch.float32)
        plan = _plan(
            height=8,
            width=12,
            resize_h=6,
            resize_w=8,
            patch_size=2,
            top=1,
            left=2,
        )
        with (
            patch.object(torch.Tensor, "item", _item),
            patch.object(torch.Tensor, "to", _to),
        ):
            indices, weights = _cubic_weights_1d(64, 32, torch.device("meta"))
            proxy_indices, proxy_weights = _cubic_weights_1d(16, 8, _ProxyDevice())
            got = materialize_image_npu(pixels, plan)
        ref = materialize_image_gpu(pixels, plan)
        self.assertEqual(offenders, [])
        self.assertEqual(indices.device.type, "meta")
        self.assertEqual(weights.device.type, "meta")
        self.assertEqual(indices.shape[0], 32)
        self.assertEqual(indices.shape, weights.shape)
        self.assertEqual(proxy_indices.device.type, "cpu")
        self.assertEqual(proxy_weights.device.type, "cpu")
        self.assertEqual(
            moved, [tuple(proxy_indices.shape), tuple(proxy_weights.shape)]
        )
        self.assertEqual(got.shape, (4 * 6, 3, 2, 2))
        self.assertTrue(torch.all((got.float() - ref.float()).abs() <= 0.015))

    def test_materialize_gpu_delegates_when_device_is_npu(self):
        sentinel = torch.zeros(1)
        proxy = SimpleNamespace(device=SimpleNamespace(type="npu"))
        with patch(
            "sglang.srt.multimodal.deepseek_v41_image_processing.materialize_image_npu",
            return_value=sentinel,
        ) as delegated:
            out = materialize_image_gpu(proxy, {"resize_h": 2})
        self.assertIs(out, sentinel)
        delegated.assert_called_once_with(proxy, {"resize_h": 2})

    def test_materialize_gpu_keeps_interpolate_on_cpu(self):
        pixels = torch.randint(0, 256, (3, 8, 6), dtype=torch.float32)
        plan = _plan(height=8, width=8, resize_h=4, resize_w=6, patch_size=4)
        with (
            patch(
                "sglang.srt.multimodal.deepseek_v41_image_processing.F.interpolate",
                wraps=torch.nn.functional.interpolate,
            ) as interpolate,
            patch(
                "sglang.srt.multimodal.deepseek_v41_image_processing.materialize_image_npu"
            ) as delegated,
        ):
            out = materialize_image_gpu(pixels, plan)
        self.assertGreater(interpolate.call_count, 0)
        delegated.assert_not_called()
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(tuple(out.shape), (2 * 2, 3, 4, 4))

    def test_materialize_npu_rejects_bad_pixels(self):
        plan = _plan()
        cases = {
            "ndim": torch.zeros(3, 8),
            "channels": torch.zeros(1, 8, 8),
            "zero_h": torch.zeros(3, 0, 8),
            "zero_w": torch.zeros(3, 8, 0),
            "ndim4": torch.zeros(1, 3, 8, 8),
        }
        for name, pixels in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                materialize_image_npu(pixels, plan)

    def test_materialize_npu_rejects_bad_plan(self):
        pixels = torch.zeros(3, 8, 8)
        valid = _plan()
        cases = {
            "missing_height": {k: v for k, v in valid.items() if k != "height"},
            "bool_height": _plan(height=True),
            "float_width": _plan(width=8.0),
            "zero_height": _plan(height=0),
            "negative_width": _plan(width=-8),
            "zero_resize_h": _plan(resize_h=0),
            "float_resize_w": _plan(resize_w=4.5),
            "zero_patch": _plan(patch_size=0),
            "bool_patch": _plan(patch_size=True),
            "negative_top": _plan(top=-1),
            "negative_left": _plan(left=-1),
            "not_divisible": _plan(height=6, width=8, resize_h=6, patch_size=4),
            "top_oob": _plan(top=2, resize_h=8),
            "left_oob": _plan(left=2, resize_w=8),
        }
        for name, plan in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                materialize_image_npu(pixels, plan)

    def test_cubic_weights_reject_non_positive_sizes(self):
        for in_size, out_size in ((0, 4), (4, 0), (-2, 4), (4, -1)):
            with (
                self.subTest(in_size=in_size, out_size=out_size),
                self.assertRaises(ValueError),
            ):
                _cubic_weights_1d(in_size, out_size, torch.device("cpu"))


class _Tokenizer:
    def convert_ids_to_tokens(self, token_id):
        return f"<tok-{token_id}>"


class _SpellProcessor:
    """Tokenizer stub. The placeholder spelling is not the numeric token id."""

    def __init__(self, spelling, token_id):
        self.spelling = spelling
        self.token_id = token_id

    def convert_ids_to_tokens(self, token_id):
        return self.spelling

    def encode(self, text):
        pieces = text.split(self.spelling)
        ids = []
        for index, piece in enumerate(pieces):
            ids.extend(10 + (ord(char) % 50) for char in piece)
            if index + 1 != len(pieces):
                ids.append(self.token_id)
        return ids


def _vision_hf_config(**overrides):
    config = SimpleNamespace(
        vision_patch_size=4,
        vision_downsample_ratio=2,
        vision_min_pixels=1,
        vision_max_wh_ratio=None,
        vision_max_n_token=128,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def _png_bytes(width, height, color):
    image = Image.new("RGB", (width, height), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _decode_image(item):
    if isinstance(item, (bytes, bytearray)):
        with Image.open(io.BytesIO(item)) as image:
            return image.convert("RGB").copy()
    return item


class TestImageProcessorRouting(unittest.TestCase):
    def _build(self, hf_config, tokenizer=None):
        with (
            patch(
                "sglang.srt.multimodal.processors.deepseek_v41.get_mm",
                return_value=SimpleNamespace(image_processor_backend="pil"),
            ),
            patch.object(
                BaseMultimodalProcessor, "__init__", lambda *args, **kwargs: None
            ),
        ):
            return DeepseekV41ImageProcessor(
                hf_config, SimpleNamespace(), tokenizer or _Tokenizer()
            )

    def test_defaults_image_token_when_config_omits_it(self):
        processor = self._build(SimpleNamespace())
        self.assertEqual(processor.image_token_id, _IMAGE_TOKEN_ID)

    def test_none_image_token_id_falls_back(self):
        processor = self._build(SimpleNamespace(image_token_id=None))
        self.assertEqual(processor.image_token_id, _IMAGE_TOKEN_ID)
        explicit = self._build(SimpleNamespace(image_token_id=0))
        self.assertEqual(explicit.image_token_id, 0)

    def _processor_for_async(self, hf_config, spelling, token_id):
        tokenizer = _SpellProcessor(spelling, token_id)
        processor = self._build(hf_config, tokenizer)
        processor.hf_config = hf_config
        processor._processor = tokenizer
        processor.cpu_patchify = patchify_image
        processor.preprocess_backend = "cpu"
        processor._feature_transport = SimpleNamespace(keep_mm_features_on_device=False)
        processor._prepare_mm_items_for_transport = lambda items: items

        async def _load(prompt, image_data=None, **kwargs):
            # Stand-in for the media pool. Bytes stay in memory; no recipe import.
            images = [_decode_image(item) for item in (image_data or [])]
            return BaseMultiModalProcessorOutput(
                input_text=prompt if isinstance(prompt, str) else "",
                images=images,
                input_ids=prompt
                if isinstance(prompt, list)
                else kwargs.get("input_ids"),
            )

        processor.load_mm_data = _load
        processor.fast_load_mm_data = _load
        return processor, tokenizer

    def test_process_mm_data_expands_placeholder_spelling(self):
        spelling = "<image>"
        processor, tokenizer = self._processor_for_async(
            _vision_hf_config(), spelling, _IMAGE_TOKEN_ID
        )
        text = f"pre{spelling}post"
        png = _png_bytes(8, 8, (12, 34, 56))
        output = asyncio.run(processor.process_mm_data_async([png], text, None))
        encoded = tokenizer.encode(text)
        self.assertEqual(encoded.count(_IMAGE_TOKEN_ID), 1)
        self.assertNotIn(str(_IMAGE_TOKEN_ID), text)
        count = len(image_token_types(1, 1))
        expected = []
        for token in encoded:
            if token == _IMAGE_TOKEN_ID:
                expected.extend([_IMAGE_TOKEN_ID] * count)
            else:
                expected.append(token)
        self.assertEqual(output.input_ids, expected)
        self.assertEqual(output.im_token_id, _IMAGE_TOKEN_ID)
        self.assertEqual(len(output.mm_items), 1)
        item = output.mm_items[0]
        self.assertEqual(item.model_specific_data["n_vit_h"], 2)
        self.assertEqual(item.model_specific_data["n_vit_w"], 2)
        self.assertEqual(tuple(item.feature.shape), (4, 3, 4, 4))
        start = encoded.index(_IMAGE_TOKEN_ID)
        self.assertEqual(item.offsets, [(start, start + count - 1)])

    def test_process_mm_data_expands_token_ids_when_image_token_is_none(self):
        processor, _tokenizer = self._processor_for_async(
            _vision_hf_config(image_token_id=None),
            "<image>",
            _IMAGE_TOKEN_ID,
        )
        self.assertEqual(processor.image_token_id, _IMAGE_TOKEN_ID)
        ids = [4, _IMAGE_TOKEN_ID, 9]
        png = _png_bytes(8, 8, (1, 2, 3))
        output = asyncio.run(processor.process_mm_data_async([png], ids, None))
        count = len(image_token_types(1, 1))
        self.assertEqual(output.input_ids, [4, *([_IMAGE_TOKEN_ID] * count), 9])
        self.assertEqual(output.im_token_id, _IMAGE_TOKEN_ID)
        self.assertEqual(output.mm_items[0].offsets, [(1, count)])

    def test_process_mm_data_rejects_placeholder_count_mismatch(self):
        spelling = "<image>"
        processor, _tokenizer = self._processor_for_async(
            _vision_hf_config(), spelling, _IMAGE_TOKEN_ID
        )
        png = _png_bytes(8, 8, (0, 0, 0))
        cases = {
            "text": (f"a{spelling}b{spelling}c", [png]),
            "tokens": ([_IMAGE_TOKEN_ID, 3, _IMAGE_TOKEN_ID], [png]),
            "extra_image": (f"only{spelling}once", [png, png]),
        }
        for name, (prompt, images) in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as caught:
                    asyncio.run(processor.process_mm_data_async(images, prompt, None))
                self.assertIn("must match", str(caught.exception))

    def _run_route(self, *, npu, device):
        processor = DeepseekV41ImageProcessor.__new__(DeepseekV41ImageProcessor)
        processor.image_token_id = _IMAGE_TOKEN_ID
        processor.preprocess_backend = "cpu"
        # The flag is a read-only property of the feature-transport helper.
        processor._feature_transport = SimpleNamespace(keep_mm_features_on_device=True)
        processor.server_args = SimpleNamespace(device=device, base_gpu_id=0)
        processor.hf_config = SimpleNamespace()
        processor.cpu_patchify = lambda image, config: (
            torch.zeros(1, 3, 4, 4),
            1,
            1,
            1,
            1,
        )
        processor.validate_mm_data = lambda *args, **kwargs: None

        async def _load(*args, **kwargs):
            return SimpleNamespace(images=["image"])

        processor.fast_load_mm_data = _load
        processor._prepare_mm_items_for_transport = lambda items: items
        moved = []
        original = torch.Tensor.to
        real_device = torch.device

        def _device(*args, **kwargs):
            device_type = (
                args[0] if args else kwargs.get("type") or kwargs.get("device")
            )
            if device_type == "npu":
                index = args[1] if len(args) > 1 else kwargs.get("index")
                return SimpleNamespace(type="npu", index=index)
            return real_device(*args, **kwargs)

        def _spy(tensor, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            target_type = getattr(target, "type", None)
            if target_type in {"npu", "cuda"}:
                moved.append(target)
                return tensor
            return original(tensor, *args, **kwargs)

        with (
            patch(
                "sglang.srt.multimodal.processors.deepseek_v41.is_npu",
                return_value=npu,
            ),
            patch(
                "sglang.srt.multimodal.processors.deepseek_v41.torch.device",
                _device,
            ),
            patch.object(torch.Tensor, "to", _spy),
        ):
            asyncio.run(
                processor.process_mm_data_async(
                    ["image"],
                    [_IMAGE_TOKEN_ID],
                    None,
                )
            )
        self.assertEqual(len(moved), 1)
        return moved[0]

    def test_routes_kept_features_to_npu(self):
        for name, npu, device in (
            ("is_npu", True, "cuda"),
            ("server_device", False, "npu"),
        ):
            with self.subTest(name=name):
                target = self._run_route(npu=npu, device=device)
                self.assertEqual(target.type, "npu")
                self.assertEqual(target.index, 0)

    def test_routes_kept_features_to_cuda_when_not_npu(self):
        target = self._run_route(npu=False, device="cuda")
        self.assertEqual(target.type, "cuda")


class TestPackAndVisionEncode(unittest.TestCase):
    def test_pack_cpu_cu_seqlens_and_actual_lengths(self):
        patches = [
            torch.randn(4, 3, 2, 2),
            torch.randn(6, 3, 2, 2),
            torch.randn(8, 3, 2, 2),
        ]
        grids = [
            (np.int64(2), np.int64(2)),
            (3, 2),
            (2, 4),
        ]
        packed, cos, sin, cu_seqlens, actual, max_seqlen = pack_dsv4_vision_inputs(
            patches,
            grids,
            4,
            10000.0,
            get_vision_cos_sin,
        )
        self.assertEqual(packed.shape[0], 18)
        self.assertEqual(cos.shape[0], 18)
        self.assertEqual(sin.shape[0], 18)
        self.assertEqual(cu_seqlens.dtype, torch.int32)
        self.assertEqual(cu_seqlens.device.type, "cpu")
        self.assertEqual(cu_seqlens.tolist(), [0, 4, 10, 18])
        self.assertEqual(actual, cu_seqlens[1:].tolist())
        self.assertEqual(actual, [4, 10, 18])
        self.assertEqual(max_seqlen, 8)

    def test_pack_rejects_invalid_batches(self):
        good = torch.zeros(4, 3, 1, 1)
        other = torch.zeros(4, 3, 1, 1, device="meta")
        cases = {
            "empty": ([], []),
            "len_mismatch": ([good], []),
            "negative_grid": ([good], [(-2, -2)]),
            "zero_width": ([torch.zeros(0, 3, 1, 1)], [(0, 4)]),
            "bool_grid": ([good], [(True, 4)]),
            "float_grid": ([good], [(2.0, 2.0)]),
            "token_count": ([torch.zeros(3, 3, 1, 1)], [(2, 2)]),
            "mixed_device": ([good, other], [(2, 2), (2, 2)]),
        }
        for name, (patches, grids) in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                pack_dsv4_vision_inputs(patches, grids, 4, 10000.0, get_vision_cos_sin)

    def test_sdpa_packed_matches_per_image_without_leakage(self):
        _publish_cpu_runtime(self)
        torch.manual_seed(0)
        with _parallel_groups(), get_mm().override(mm_attention_backend="sdpa"):
            vit = _init_vit(ViT(_VisionArgs())).eval()
            self.assertEqual(vit.blocks[0].attn.qkv_backend_name, "sdpa")
            self.assertTrue(vit.blocks[0].attn.qkv_backend.flatten_batch)
            grids = [(2, 2), (3, 2), (2, 4)]
            p1 = torch.randn(4, 3, 4, 4)
            p2 = torch.randn(6, 3, 4, 4)
            p3 = torch.randn(8, 3, 4, 4)
            with torch.no_grad():
                packed = vit.forward_packed([p1.clone(), p2.clone(), p3.clone()], grids)
                singles = [
                    vit(p1.clone(), 2, 2),
                    vit(p2.clone(), 3, 2),
                    vit(p3.clone(), 2, 4),
                ]
                leaked = vit.forward_packed(
                    [p1.clone(), p2.clone() + 3, p3.clone()], grids
                )
        for got, ref in zip(packed, singles):
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(leaked[0], packed[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(leaked[2], packed[2], atol=1e-4, rtol=1e-4)
        self.assertGreater((leaked[1] - packed[1]).abs().max().item(), 1e-3)

    def test_ascend_packed_attention_does_not_d2h_cu_seqlens(self):
        from sglang.srt.layers.attention import vision

        _publish_cpu_runtime(self)
        calls = []
        cpu_syncs = []
        original_to = torch.Tensor.to
        original_cpu = torch.Tensor.cpu

        def _inside_ascend_forward() -> bool:
            for frame in inspect.stack():
                if frame.function != "forward":
                    continue
                owner = frame.frame.f_locals.get("self")
                if type(owner).__name__ == "VisionAscendAttention":
                    return True
            return False

        def _to(tensor, *args, **kwargs):
            dest = args[0] if args else kwargs.get("device")
            dest_type = dest if isinstance(dest, str) else getattr(dest, "type", None)
            if (
                dest_type == "cpu"
                and tensor.dtype == torch.int32
                and tensor.ndim == 1
                and _inside_ascend_forward()
            ):
                cpu_syncs.append(tuple(tensor.shape))
            return original_to(tensor, *args, **kwargs)

        def _cpu(tensor, *args, **kwargs):
            if (
                tensor.dtype == torch.int32
                and tensor.ndim == 1
                and _inside_ascend_forward()
            ):
                cpu_syncs.append(("cpu()", tuple(tensor.shape)))
            return original_cpu(tensor, *args, **kwargs)

        fake_npu = ModuleType("torch_npu")

        def _fused(**kwargs):
            calls.append(kwargs)
            return (torch.zeros_like(kwargs["query"]),)

        fake_npu.npu_fused_infer_attention_score = _fused
        torch.manual_seed(1)
        with (
            _parallel_groups(),
            patch.object(vision, "_is_npu", True),
            patch.object(vision, "torch_npu", fake_npu, create=True),
        ):
            args = _VisionArgs()
            args.vision_n_layers = 4
            vit = _init_vit(ViT(args)).eval()
            self.assertEqual(
                type(vit.blocks[0].attn.qkv_backend).__name__,
                "VisionAscendAttention",
            )
            with (
                patch.object(torch.Tensor, "to", _to),
                patch.object(torch.Tensor, "cpu", _cpu),
                torch.no_grad(),
            ):
                single = vit(torch.randn(4, 3, 4, 4), 2, 2)
                packed = vit.forward_packed(
                    [
                        torch.randn(4, 3, 4, 4),
                        torch.randn(6, 3, 4, 4),
                        torch.randn(8, 3, 4, 4),
                    ],
                    [(2, 2), (3, 2), (2, 4)],
                )
        self.assertEqual(tuple(single.shape), (4, 32))
        self.assertEqual(
            [tuple(item.shape) for item in packed], [(4, 32), (6, 32), (8, 32)]
        )
        self.assertEqual(len(calls), 8)
        self.assertEqual({item["input_layout"] for item in calls}, {"TND"})
        self.assertEqual(
            [item["actual_seq_lengths"] for item in calls[:4]],
            [[4], [4], [4], [4]],
        )
        self.assertEqual(
            [item["actual_seq_lengths"] for item in calls[4:]],
            [[4, 10, 18]] * 4,
        )
        self.assertEqual(cpu_syncs, [])

    def test_sdpa_seq_len_one_packed_without_leakage(self):
        _publish_cpu_runtime(self)
        torch.manual_seed(2)
        vision_dim = _VisionArgs.vision_dim
        with _parallel_groups(), get_mm().override(mm_attention_backend="sdpa"):
            vit = _init_vit(ViT(_VisionArgs())).eval()
            self.assertEqual(vit.blocks[0].attn.qkv_backend_name, "sdpa")
            self.assertTrue(vit.blocks[0].attn.qkv_backend.flatten_batch)
            grids = [(1, 1), (2, 2), (1, 1)]
            images = [
                torch.randn(1, 3, 4, 4),
                torch.randn(4, 3, 4, 4),
                torch.randn(1, 3, 4, 4),
            ]
            with torch.no_grad():
                single = vit(images[0].clone(), 1, 1)
                packed = vit.forward_packed([item.clone() for item in images], grids)
                singles = [
                    vit(images[0].clone(), 1, 1),
                    vit(images[1].clone(), 2, 2),
                    vit(images[2].clone(), 1, 1),
                ]
                leaked = vit.forward_packed(
                    [images[0].clone(), images[1].clone() + 3, images[2].clone()],
                    grids,
                )
        self.assertEqual(tuple(single.shape), (1, vision_dim))
        self.assertEqual(
            [tuple(item.shape) for item in packed],
            [(1, vision_dim), (4, vision_dim), (1, vision_dim)],
        )
        for got, ref in zip(packed, singles):
            torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(leaked[0], packed[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(leaked[2], packed[2], atol=1e-4, rtol=1e-4)
        self.assertGreater((leaked[1] - packed[1]).abs().max().item(), 1e-3)

    def test_ascend_seq_len_one_and_packed_actual_lengths(self):
        from sglang.srt.layers.attention import vision

        _publish_cpu_runtime(self)
        calls = []
        fake_npu = ModuleType("torch_npu")

        def _fused(**kwargs):
            calls.append(kwargs["actual_seq_lengths"])
            return (torch.zeros_like(kwargs["query"]),)

        fake_npu.npu_fused_infer_attention_score = _fused
        with (
            _parallel_groups(),
            patch.object(vision, "_is_npu", True),
            patch.object(vision, "torch_npu", fake_npu, create=True),
        ):
            args = _VisionArgs()
            args.vision_n_layers = 2
            vit = _init_vit(ViT(args)).eval()
            self.assertEqual(
                type(vit.blocks[0].attn.qkv_backend).__name__,
                "VisionAscendAttention",
            )
            with torch.no_grad():
                single = vit(torch.randn(1, 3, 4, 4), 1, 1)
                packed = vit.forward_packed(
                    [torch.randn(1, 3, 4, 4), torch.randn(3, 3, 4, 4)],
                    [(1, 1), (3, 1)],
                )
        self.assertEqual(tuple(single.shape), (1, 32))
        self.assertEqual([tuple(item.shape) for item in packed], [(1, 32), (3, 32)])
        self.assertEqual(calls[:2], [[1], [1]])
        self.assertEqual(calls[2:], [[1, 4], [1, 4]])

    def test_cuda_style_backend_reads_forward_metadata(self):
        _publish_cpu_runtime(self)
        seen = []

        class _MetadataBackend(nn.Module):
            def forward(
                self,
                q,
                k,
                v,
                bsz,
                seq_len,
                cu_seqlens=None,
                forward_metadata=None,
                **kwargs,
            ):
                if forward_metadata is None:
                    raise AssertionError("CUDA-style backend requires forward_metadata")
                if cu_seqlens is None:
                    raise AssertionError("cu_seqlens is still required")
                if bsz != 1:
                    raise AssertionError("flatten_batch requires bsz == 1")
                seen.append(
                    (
                        seq_len,
                        cu_seqlens.detach().cpu().tolist(),
                        forward_metadata.cu_seqlens.detach().cpu().tolist(),
                        forward_metadata.max_seqlen,
                    )
                )
                return q

        with _parallel_groups(), get_mm().override(mm_attention_backend="sdpa"):
            vit = _init_vit(ViT(_VisionArgs())).eval()
            attn = vit.blocks[0].attn
            self.assertTrue(attn.qkv_backend.flatten_batch)
            backend = _MetadataBackend()
            for block in vit.blocks:
                block.attn.qkv_backend = backend
            rope_dim = vit.rope_dim
            theta = vit.rope_theta
            cos, sin = get_vision_cos_sin(1, 1, rope_dim, theta)
            one = torch.randn(1, _VisionArgs.vision_dim)
            metadata = prepare_vision_attention_metadata(
                torch.tensor([0, 1], dtype=torch.int32),
                one.device,
                max_seqlen=1,
                actual_seq_lengths_cpu=[1],
            )
            with torch.no_grad():
                direct = attn(one, cos.to(one.device), sin.to(one.device), metadata)
                single = vit(torch.randn(1, 3, 4, 4), 1, 1)
                packed = vit.forward_packed(
                    [
                        torch.randn(1, 3, 4, 4),
                        torch.randn(4, 3, 4, 4),
                        torch.randn(1, 3, 4, 4),
                    ],
                    [(1, 1), (2, 2), (1, 1)],
                )
        self.assertEqual(tuple(direct.shape), (1, _VisionArgs.vision_dim))
        self.assertEqual(tuple(single.shape), (1, _VisionArgs.vision_dim))
        self.assertEqual(
            [tuple(item.shape) for item in packed],
            [(1, 32), (4, 32), (1, 32)],
        )
        direct_call = seen[0]
        self.assertEqual(direct_call, (1, [0, 1], [0, 1], 1))
        # Two blocks for the single-image tower forward, then two for the pack.
        self.assertEqual(seen[1:3], [(1, [0, 1], [0, 1], 1)] * 2)
        self.assertEqual(seen[3:], [(6, [0, 1, 5, 6], [0, 1, 5, 6], 4)] * 2)


class _Item:
    def __init__(self, height, width, feature):
        self.n_vit_h = height
        self.n_vit_w = width
        self.feature = feature
        self.model_specific_data = {}
        self.reconstructed = "unset"

    def reconstruct(self, index):
        self.reconstructed = index


class _Tower:
    def __init__(self, *, packed=True):
        self.single = []
        self.packed_calls = []
        self._packed = packed

    def __call__(self, patches, height, width):
        self.single.append((height, width, tuple(patches.shape)))
        return torch.zeros(height * width, 4)

    def forward_packed(self, patches_list, grids):
        if not self._packed:
            raise AssertionError("forward_packed should not be used")
        self.packed_calls.append(list(grids))
        return [torch.zeros(height * width, 4) for height, width in grids]


class _NoPackedTower:
    def __init__(self):
        self.single = []

    def __call__(self, patches, height, width):
        self.single.append((height, width))
        return torch.zeros(height * width, 4)


def _causal_lm():
    model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
    hidden = 8
    model.image_start = torch.zeros(hidden)
    model.image_newline = torch.ones(hidden)
    model.image_end = torch.full((hidden,), 2.0)
    model.config = SimpleNamespace(vision_downsample_ratio=2, hidden_size=hidden)

    def _align(feat, height, width):
        ratio = 2
        n_h = (height + ratio - 1) // ratio
        n_w = (width + ratio - 1) // ratio
        rows = torch.arange(n_h * n_w, dtype=torch.float32)[:, None]
        return rows.expand(n_h * n_w, hidden).contiguous()

    model.aligner = _align
    return model


class TestGetImageFeature(unittest.TestCase):
    def test_empty_items(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        self.assertEqual(model.get_image_feature([]), [])

    def test_single_image_calls_vision_not_packed(self):
        model = _causal_lm()
        tower = _Tower()
        model.vision = tower
        item = _Item(2, 2, torch.zeros(4, 3, 4, 4))
        spans = model.get_image_feature([item])
        self.assertEqual(tower.single, [(2, 2, (4, 3, 4, 4))])
        self.assertEqual(tower.packed_calls, [])
        self.assertIsNone(item.reconstructed)
        self.assertEqual(len(spans), 1)
        types = image_token_types(1, 1)
        self.assertEqual(spans[0].shape, (len(types), 8))
        for mask, token in (
            (types == 0, model.image_start),
            (types == 2, model.image_newline),
            (types == 3, model.image_end),
        ):
            rows = spans[0][mask]
            self.assertTrue(torch.equal(rows, token.expand_as(rows)))
        self.assertEqual(int((types == 1).sum()), 1)

    def test_multi_image_calls_forward_packed_once(self):
        model = _causal_lm()
        tower = _Tower()
        model.vision = tower
        items = [
            _Item(2, 2, torch.zeros(4, 3, 4, 4)),
            _Item(2, 4, torch.zeros(8, 3, 4, 4)),
        ]
        spans = model.get_image_feature(items)
        self.assertEqual(tower.single, [])
        self.assertEqual(tower.packed_calls, [[(2, 2), (2, 4)]])
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0].shape[0], len(image_token_types(1, 1)))
        self.assertEqual(spans[1].shape[0], len(image_token_types(1, 2)))

    def test_falls_back_when_forward_packed_is_missing(self):
        model = _causal_lm()
        tower = _NoPackedTower()
        model.vision = tower
        items = [
            _Item(2, 2, torch.zeros(4, 3, 4, 4)),
            _Item(3, 2, torch.zeros(6, 3, 4, 4)),
        ]
        spans = model.get_image_feature(items)
        self.assertEqual(tower.single, [(2, 2), (3, 2)])
        self.assertEqual(len(spans), 2)


def _forward_mode():
    return SimpleNamespace(
        is_decode=lambda: False,
        is_target_verify=lambda: False,
        is_decode_or_idle=lambda: False,
    )


class TestBatchingGraphAndRouting(unittest.TestCase):
    def test_a2a_supported_backends(self):
        allowed = {
            ("npu", MoeA2ABackend.NONE),
            ("npu", MoeA2ABackend.DEEPEP),
            ("npu", MoeA2ABackend.ASCEND_OPS),
            ("npu", MoeA2ABackend.ASCEND_FUSEEP),
            ("cuda", MoeA2ABackend.NONE),
            ("cuda", MoeA2ABackend.MEGAMOE),
        }
        for device, backend in allowed:
            with self.subTest(device=device, backend=backend):
                self.assertTrue(self._a2a(device, backend))

    def test_a2a_rejects_unsupported_backends(self):
        rejected = {
            ("npu", MoeA2ABackend.MEGAMOE),
            ("npu", MoeA2ABackend.MOONCAKE),
            ("cuda", MoeA2ABackend.DEEPEP),
            ("cuda", MoeA2ABackend.ASCEND_OPS),
        }
        for device, backend in rejected:
            with self.subTest(device=device, backend=backend):
                self.assertFalse(self._a2a(device, backend))

    def _a2a(self, device, backend):
        import sglang.srt.models.deepseek_v4 as dsv4

        with (
            patch.object(dsv4, "_is_npu", device == "npu"),
            patch.object(dsv4, "_is_cuda", device == "cuda"),
            patch.object(dsv4, "get_moe_a2a_backend", return_value=backend),
        ):
            return _v41_vision_a2a_supported()

    def test_tbo_disabled_when_late_layer_vl_routing(self):
        model = SimpleNamespace(late_layer_vl_routing=True)
        self.assertFalse(DeepseekV4Model._can_run_tbo(model, None))

    def test_prepare_language_inputs_maps_pad_ids(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        model.vision = object()
        model.config = SimpleNamespace()
        batch = SimpleNamespace(forward_mode=_forward_mode(), mm_inputs=None)
        token_ids = torch.tensor([3, MM_PAD_SHIFT_VALUE, MM_PAD_SHIFT_VALUE + 9])
        rewritten, embeds = model.prepare_language_model_inputs(token_ids, batch, None)
        self.assertIsNone(embeds)
        self.assertEqual(rewritten.tolist(), [3, _IMAGE_TOKEN_ID, _IMAGE_TOKEN_ID])

    def test_prepare_language_inputs_none_image_token_falls_back(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        model.vision = object()
        model.config = SimpleNamespace(image_token_id=None)
        batch = SimpleNamespace(forward_mode=_forward_mode(), mm_inputs=None)
        token_ids = torch.tensor([3, MM_PAD_SHIFT_VALUE, 4])
        rewritten, embeds = model.prepare_language_model_inputs(token_ids, batch, None)
        self.assertIsNone(embeds)
        self.assertEqual(rewritten.tolist(), [3, _IMAGE_TOKEN_ID, 4])
        model.config = SimpleNamespace(image_token_id=0)
        kept, _embeds = model.prepare_language_model_inputs(token_ids, batch, None)
        self.assertEqual(kept.tolist(), [3, 0, 4])

    def test_prepare_language_inputs_rejects_embeds_and_images(self):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        model.vision = object()
        model.config = SimpleNamespace()
        batch = SimpleNamespace(forward_mode=_forward_mode(), mm_inputs=[object()])
        with self.assertRaises(ValueError):
            model.prepare_language_model_inputs(
                torch.tensor([1]),
                batch,
                torch.zeros(1, 4),
            )

    def test_postprocess_cp_selects_current_stream(self):
        import sglang.srt.models.deepseek_v4 as dsv4

        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        model.capture_aux_hidden_states = False
        model._postprocess_output = lambda *args, **kwargs: "done"
        batch = SimpleNamespace(
            attn_cp_metadata="keep",
            input_ids=torch.tensor([1]),
        )
        hidden = torch.zeros(2, 4)
        seen = {}

        def _gather(states, forward_batch, stream):
            seen["stream"] = stream
            return states

        npu_stream = object()
        cuda_stream = object()
        with (
            patch.object(dsv4, "cp_gather_after_forward", _gather),
            patch.object(dsv4, "_is_npu", True),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=lambda: npu_stream),
                create=True,
            ),
        ):
            self.assertEqual(model.postprocess_cp_output(hidden, batch), "done")
        self.assertIs(seen["stream"], npu_stream)
        self.assertEqual(batch.attn_cp_metadata, "keep")
        with (
            patch.object(dsv4, "cp_gather_after_forward", _gather),
            patch.object(dsv4, "_is_npu", False),
            patch.object(torch.cuda, "current_stream", lambda: cuda_stream),
        ):
            model.postprocess_cp_output(hidden, batch)
        self.assertIs(seen["stream"], cuda_stream)

    def _run_prefill_capture(self, runner, prepared, static_ids):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        self.assertIs(type(runner), PrefillCudaGraphRunner)

        @contextmanager
        def _ctx(*args, **kwargs):
            yield

        def _model_forward(input_ids, positions, batch, **kwargs):
            return runner.layer_model.forward(input_ids=prepared)

        runner._is_full_backend = False
        runner._use_draft_input_embeds = False
        runner._prefill_forward_context = _ctx
        runner._restore_qwen_bcg_hc_output = lambda hidden: hidden
        runner.backend = SimpleNamespace(replay=lambda *args, **kwargs: torch.zeros(1))
        runner.layer_model = SimpleNamespace(forward=lambda *args, **kwargs: None)
        runner.model_runner = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False),
            model=SimpleNamespace(forward=_model_forward),
        )
        static_batch = SimpleNamespace(
            input_ids=static_ids,
            positions=torch.zeros(static_ids.shape[0]),
            mm_input_embeds=None,
        )
        forward_batch = SimpleNamespace(
            mm_input_embeds=None,
            input_ids=static_ids,
            positions=torch.zeros(prepared.shape[0]),
        )
        return runner._execute_body_capture(
            forward_batch,
            static_batch,
            static_ids.shape[0],
            prepared.shape[0],
            None,
        )

    def test_prefill_graph_copies_ids_for_dsv4_vision(self):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.is_dsv41_model = False
        runner.has_dsv4_vision = True
        prepared = torch.arange(4)
        static_ids = torch.full((8,), -1)
        self._run_prefill_capture(runner, prepared, static_ids)
        self.assertTrue(torch.equal(static_ids[:4], prepared))
        self.assertTrue(torch.equal(static_ids[4:], torch.full((4,), -1)))

    def test_prefill_graph_missing_vision_flag_does_not_copy(self):
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            PrefillCudaGraphRunner,
        )

        runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
        runner.is_dsv41_model = False
        self.assertFalse(hasattr(runner, "has_dsv4_vision"))
        prepared = torch.arange(4)
        static_ids = torch.full((8,), -1)
        self._run_prefill_capture(runner, prepared, static_ids)
        self.assertTrue(torch.equal(static_ids, torch.full((8,), -1)))

    def _moe(self, *, vl_bias):
        moe = DeepseekV2MoE.__new__(DeepseekV2MoE)

        class _Gate:
            def __init__(self):
                self.e_score_correction_bias_vl = vl_bias

            def __call__(self, hidden, *args, **kwargs):
                return torch.zeros(hidden.shape[0], 4)

        moe.gate = _Gate()
        moe.is_hash = False
        moe._enable_a2a_moe = True
        moe._fuse_shared_experts_inside_sbo = False
        moe.is_nextn = False
        moe.num_fused_shared_experts = 1
        return moe

    def _dispatch(self, moe, *, use_vision_topk_patch, input_ids, deepep_flag=None):
        import sglang.srt.models.deepseek_v2 as dsv2

        def _vision(module, logits, ids):
            raise _Stop("vision", ids)

        def _topk(*args, **kwargs):
            raise _Stop("topk", args)

        moe.topk = _topk
        hidden = torch.zeros(2, 4)
        gluon = patch(
            "sglang.srt.layers.moe.gluon_backend.should_use_gluon_moe",
            return_value=False,
        )
        mega = patch(
            "sglang.srt.layers.moe.mega_moe.should_use_mega_moe",
            return_value=False,
        )
        routed = patch.object(dsv2, "vision_topk", _vision)
        with gluon, mega, routed:
            try:
                if deepep_flag is None:
                    moe.forward(hidden, None, input_ids_global=input_ids)
                else:
                    moe.forward_deepep(
                        hidden,
                        None,
                        input_ids_global=input_ids,
                        use_vision_topk=deepep_flag,
                    )
            except _Stop as stopped:
                return stopped
        raise AssertionError("routing call was not reached")

    def test_forward_uses_vision_topk_when_vl_bias_is_set(self):
        ids = torch.tensor([_IMAGE_TOKEN_ID, 3])
        stopped = self._dispatch(
            self._moe(vl_bias=torch.zeros(1)),
            use_vision_topk_patch=True,
            input_ids=ids,
        )
        self.assertEqual(stopped.kind, "vision")
        self.assertTrue(torch.equal(stopped.payload, ids))

    def test_forward_uses_plain_topk_without_vl_bias(self):
        stopped = self._dispatch(
            self._moe(vl_bias=None),
            use_vision_topk_patch=False,
            input_ids=torch.tensor([1, 2]),
        )
        self.assertEqual(stopped.kind, "topk")

    def test_forward_deepep_honors_vision_topk_flag(self):
        ids = torch.tensor([9, 8])
        vision = self._dispatch(
            self._moe(vl_bias=torch.zeros(1)),
            use_vision_topk_patch=True,
            input_ids=ids,
            deepep_flag=True,
        )
        plain = self._dispatch(
            self._moe(vl_bias=torch.zeros(1)),
            use_vision_topk_patch=False,
            input_ids=ids,
            deepep_flag=False,
        )
        self.assertEqual(vision.kind, "vision")
        self.assertTrue(torch.equal(vision.payload, ids))
        self.assertEqual(plain.kind, "topk")

    def _vision_moe(self, image_token_id=_IMAGE_TOKEN_ID, omit_id=False):
        config = (
            SimpleNamespace()
            if omit_id
            else SimpleNamespace(image_token_id=image_token_id)
        )
        topk = SimpleNamespace(
            empty_topk_output=lambda device: "empty",
            routing_inputs=lambda: (None, None),
            topk_config=TopKConfig(
                top_k=1,
                renormalize=False,
                routed_scaling_factor=1.0,
                allow_routed_experts_capture=False,
            ),
            layer_id=0,
        )
        return SimpleNamespace(
            topk=topk,
            config=config,
            gate=SimpleNamespace(
                e_score_correction_bias=torch.tensor([10.0, 0.0, 0.0, 0.0]),
                e_score_correction_bias_vl=torch.tensor([0.0, 10.0, 0.0, 0.0]),
            ),
            layer_id=0,
        )

    def test_vision_topk_empty_rows(self):
        moe = self._vision_moe()
        self.assertEqual(
            vision_topk(moe, torch.zeros(0, 4), torch.tensor([_IMAGE_TOKEN_ID])),
            "empty",
        )

    def test_vision_topk_mixed_tokens_use_matching_bias(self):
        moe = self._vision_moe(omit_id=True)
        logits = torch.zeros(3, 4)
        input_ids = torch.tensor([_IMAGE_TOKEN_ID, 11, _IMAGE_TOKEN_ID])
        output = vision_topk(moe, logits, input_ids)
        self.assertEqual(output.topk_ids.view(-1).tolist(), [1, 0, 1])

    def test_vision_topk_slices_longer_input_ids(self):
        moe = self._vision_moe()
        logits = torch.zeros(2, 4)
        input_ids = torch.tensor([1, _IMAGE_TOKEN_ID, 1, 1])
        output = vision_topk(moe, logits, input_ids)
        self.assertEqual(output.topk_ids.view(-1).tolist(), [0, 1])

    def test_vision_topk_rejects_shorter_input_ids(self):
        moe = self._vision_moe()
        with self.assertRaises(ValueError):
            vision_topk(moe, torch.zeros(3, 4), torch.tensor([_IMAGE_TOKEN_ID, 1]))

    def test_vision_topk_none_image_token_falls_back(self):
        moe = self._vision_moe(image_token_id=None)
        output = vision_topk(
            moe,
            torch.zeros(2, 4),
            torch.tensor([_IMAGE_TOKEN_ID, 3]),
        )
        self.assertEqual(output.topk_ids.view(-1).tolist(), [1, 0])
        explicit = self._vision_moe(image_token_id=0)
        kept = vision_topk(
            explicit, torch.zeros(2, 4), torch.tensor([0, _IMAGE_TOKEN_ID])
        )
        self.assertEqual(kept.topk_ids.view(-1).tolist(), [1, 0])


class TestWeightLoading(unittest.TestCase):
    def _model(self, vision):
        model = DeepseekV4ForCausalLM.__new__(DeepseekV4ForCausalLM)
        nn.Module.__init__(model)
        model.wo_a_fp8 = False
        model.use_npu_arch35_mxfp8_wo_a = False
        model.quant_config = None
        model.num_fused_shared_experts = 0
        model.vision = vision
        model.config = SimpleNamespace(
            n_routed_experts=2,
            model_type="deepseek_v4",
            num_hidden_layers=1,
        )
        model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        model.model = SimpleNamespace(layers=[])
        model.post_load_weights = lambda **kwargs: None
        model._prewarm_mhc_kernels = lambda: None
        return model

    def _skipped(self, model, weights):
        messages = []

        def _capture(logger, message):
            messages.append(message)

        with patch(
            "sglang.srt.models.deepseek_v4.log_info_on_rank0",
            _capture,
        ):
            model.load_weights(weights)
        self.assertEqual(list(model.parameters()), [])
        self.assertEqual(len(messages), 1)
        return messages[0]

    def test_skips_vision_tensors_when_tower_is_absent(self):
        model = self._model(vision=None)
        message = self._skipped(
            model,
            [
                ("vision.blocks.0.attn.wo.weight", torch.zeros(2, 2)),
                ("aligner.w1.weight", torch.zeros(2, 2)),
                ("image_start", torch.zeros(2)),
                (
                    "model.layers.0.mlp.gate.e_score_correction_bias_vl",
                    torch.zeros(4),
                ),
            ],
        )
        self.assertIn("vision=3", message)
        self.assertIn("gate.bias_vl=1", message)

    def test_skips_unused_image_pad_when_tower_is_present(self):
        model = self._model(vision=object())
        message = self._skipped(
            model,
            [
                ("image_pad", torch.zeros(2)),
                ("vision.blocks.0.weight", torch.zeros(2, 2)),
            ],
        )
        self.assertIn("image_pad=1", message)
        self.assertNotIn("vision=", message)

    def test_loads_vision_tower_and_skips_image_pad(self):
        vision = nn.Module()
        vision.patch_embed = nn.Module()
        vision.patch_embed.proj = nn.Linear(6, 4, bias=False)
        model = self._model(vision=vision)
        model.aligner = nn.Module()
        model.aligner.w1 = nn.Linear(4, 5, bias=False)
        hidden = 3
        model.image_start = nn.Parameter(torch.zeros(hidden))
        model.image_end = nn.Parameter(torch.zeros(hidden))
        model.image_newline = nn.Parameter(torch.zeros(hidden))
        expected = {
            "vision.patch_embed.proj.weight": torch.arange(
                24, dtype=torch.float32
            ).reshape(4, 6),
            "aligner.w1.weight": torch.arange(20, dtype=torch.float32).reshape(5, 4),
            "image_start": torch.tensor([0.25, 0.5, 0.75]),
            "image_end": torch.tensor([1.25, 1.5, 1.75]),
            "image_newline": torch.tensor([-1.0, 0.0, 2.0]),
        }
        image_pad = torch.tensor([9.0, 8.0, 7.0])
        messages = []
        with patch(
            "sglang.srt.models.deepseek_v4.log_info_on_rank0",
            lambda logger, message: messages.append(message),
        ):
            model.load_weights([*expected.items(), ("image_pad", image_pad)])
        params = dict(model.named_parameters())
        for name, value in expected.items():
            self.assertIn(name, params)
            self.assertTrue(torch.equal(params[name], value), name)
        self.assertNotIn("image_pad", params)
        self.assertEqual(
            messages, ["Skipped checkpoint tensors not wired yet: image_pad=1"]
        )
        self.assertFalse(torch.equal(params["image_start"], image_pad))


if __name__ == "__main__":
    unittest.main()
