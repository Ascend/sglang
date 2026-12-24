"""
Unit tests for the Ascend attention backends.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Loaded before the torch_npu mock below: importing transformers runs
# accelerate's find_spec("torch_npu"), which fails on a mock without __spec__.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")

# Mock NPU-only modules before importing the source module.
for _ in (
    "torch_npu",
    "torch_npu.contrib",
    "sgl_kernel_npu",
    "sgl_kernel_npu.attention",
    "sgl_kernel_npu.attention.sinks_attention",
    "sgl_kernel_npu.operators",
    "sgl_kernel_npu.operators.attention",
    "sgl_kernel_npu.operators.matmul",
    "sgl_kernel_npu.operators.norm",
    "sglang.srt.speculative",
    "sglang.srt.speculative.decoupled_spec_io",
    "sglang.srt.speculative.spec_info",
    "sglang.srt.speculative.eagle_info",
):
    sys.modules.setdefault(_, MagicMock())

from sglang.srt import runtime_context as rc
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention import ascend_backend, ascend_dsa_backend
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMaskBuilder,
    ForwardMetadata,
    _expand_dsa_sparse_indices,
    _reshape_kv_for_fia_nz,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import zigzag
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.layers.cp.utils import prepare_cp_forward
from sglang.srt.layers.moe.utils import AscendOpsConfig, DeepEPMode, MoeA2ABackend
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor import forward_context as fc
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.state_capturer import indexer_topk, routed_experts
from sglang.test.test_utils import CustomTestCase

with (
    patch("sglang.srt.utils.is_npu", return_value=False),
    patch("sglang.srt.utils.device.is_npu", return_value=False),
):
    from sglang.srt.hardware_backend.npu.modules import (
        deepseek_v2_attention_mla_npu as mla_npu,
    )
    from sglang.srt.layers.attention.dsa import dsa_npu_indexer


class TestExpandDsaSparseIndices(unittest.TestCase):
    def test_2d_input_adds_unsqueeze(self):
        """A [T, K] tensor becomes [T, 1, K]."""
        topk = torch.tensor([[1, 2, 3], [4, 5, 6]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 1, 3))
        self.assertTrue(torch.equal(result.squeeze(1), topk))

    def test_3d_input_passthrough(self):
        topk = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (2, 2, 2))
        self.assertTrue(torch.equal(result, topk))

    def test_2d_shape_correctness(self):
        topk = torch.zeros(5, 8)
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.dim(), 3)
        self.assertEqual(result.shape[0], 5)
        self.assertEqual(result.shape[1], 1)
        self.assertEqual(result.shape[2], 8)

    def test_2d_single_row(self):
        topk = torch.tensor([[1, 2, 3, 4]])
        result = _expand_dsa_sparse_indices(topk)
        self.assertEqual(result.shape, (1, 1, 4))


class TestReshapeKvForFiaNz(unittest.TestCase):
    def test_output_shape(self):
        """Output shape is (-1, 1, num_heads*head_dim//16, page_size, 16)."""
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (1, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_element_preservation(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 2 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.numel(), tensor.numel())
        self.assertTrue(torch.equal(result.flatten(), tensor))

    def test_different_parameters(self):
        num_heads = 4
        head_dim = 128
        page_size = 32
        total = 3 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.randn(total)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(
            result.shape, (3, 1, num_heads * head_dim // 16, page_size, 16)
        )

    def test_view_relationship(self):
        num_heads = 2
        head_dim = 64
        page_size = 16
        total = 1 * 1 * (num_heads * head_dim // 16) * page_size * 16
        tensor = torch.arange(total, dtype=torch.float32)
        result = _reshape_kv_for_fia_nz(tensor, num_heads, head_dim, page_size)
        self.assertEqual(result.data_ptr(), tensor.data_ptr())


class TestGenerateMaskFlag(unittest.TestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_bool(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertEqual(mask.dtype, torch.bool)

    def test_upper_triangular_pattern(self):
        """generate_mask_flag returns ~tril, i.e. True above the diagonal."""
        mask = AscendAttnMaskBuilder.generate_mask_flag(4)
        self.assertTrue(mask[0, 1].item())
        self.assertTrue(mask[0, 3].item())
        self.assertTrue(mask[2, 3].item())
        self.assertFalse(mask[0, 0].item())
        self.assertFalse(mask[1, 0].item())
        self.assertFalse(mask[3, 3].item())

    def test_diagonal_is_false(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(5)
        for i in range(5):
            self.assertFalse(mask[i, i].item())

    def test_1x1(self):
        mask = AscendAttnMaskBuilder.generate_mask_flag(1)
        self.assertEqual(mask.shape, (1, 1))
        self.assertFalse(mask[0, 0].item())

    def test_symmetric_upper(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_mask_flag(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertTrue(mask[i, j].item())
                self.assertFalse(mask[j, i].item())


class TestGenerateAttnMask(unittest.TestCase):
    def test_shape(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(8, "norm", torch.float16)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)

    def test_default_dtype_float16(self):
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm")
        self.assertEqual(mask.dtype, torch.float16)

    def test_mix_mode_float16(self):
        """mix + float16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)
        self.assertEqual(mask[1, 0].item(), 0.0)

    def test_mix_mode_bfloat16(self):
        """mix + bfloat16 -> upper triangle is -inf, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[1, 1].item(), 0.0)

    def test_norm_mode_float16(self):
        """norm + float16 -> upper triangle is -inf (overflow), lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float16)
        self.assertEqual(mask.dtype, torch.float16)
        self.assertTrue(torch.isinf(mask[0, 1]))
        self.assertTrue(mask[0, 1] < 0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_bfloat16(self):
        """norm + bfloat16 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.bfloat16)
        self.assertEqual(mask.dtype, torch.bfloat16)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_norm_mode_float32(self):
        """norm + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "norm", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_mix_mode_float32(self):
        """mix + float32 -> upper triangle is 1, lower is 0."""
        mask = AscendAttnMaskBuilder.generate_attn_mask(4, "mix", torch.float32)
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(mask[0, 1].item(), 1.0)
        self.assertEqual(mask[0, 0].item(), 0.0)

    def test_lower_triangle_all_zero(self):
        """The lower triangle (including diagonal) is always zero."""
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0.0)

    def test_upper_triangle_all_masked(self):
        n = 6
        mask = AscendAttnMaskBuilder.generate_attn_mask(n, "norm", torch.float32)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1.0)

    def test_diagonal_is_zero(self):
        """Diagonal is always zero regardless of mode/dtype."""
        for mode in ("mix", "norm"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                mask = AscendAttnMaskBuilder.generate_attn_mask(4, mode, dtype)
                for i in range(4):
                    self.assertEqual(mask[i, i].item(), 0.0)


class TestGetAttentionMaskId(unittest.TestCase):
    def test_flat_tensor(self):
        """Produces a flat tensor of arange ranges concatenated."""
        seq_lens = torch.tensor([10, 20])
        extend_lens = torch.tensor([3, 5])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([7, 8, 9, 15, 16, 17, 18, 19])
        self.assertEqual(result.dim(), 1)
        self.assertTrue(torch.equal(result, expected))

    def test_single_sequence(self):
        seq_lens = torch.tensor([5])
        extend_lens = torch.tensor([2])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([3, 4])
        self.assertTrue(torch.equal(result, expected))

    def test_multiple_sequences(self):
        seq_lens = torch.tensor([3, 6, 10])
        extend_lens = torch.tensor([1, 2, 4])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected = torch.tensor([2, 4, 5, 6, 7, 8, 9])
        self.assertTrue(torch.equal(result, expected))

    def test_total_length(self):
        """Result length equals sum of extend_lens per row."""
        seq_lens = torch.tensor([10, 20])
        extend_lens = torch.tensor([3, 5])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        expected_len = 3 + 5
        self.assertEqual(result.numel(), expected_len)

    def test_values_correct(self):
        seq_lens = torch.tensor([4, 8])
        extend_lens = torch.tensor([2, 3])
        result = AscendAttnMaskBuilder.get_attention_mask_id(seq_lens, extend_lens)
        self.assertEqual(result[0].item(), 2)
        self.assertEqual(result[1].item(), 3)
        self.assertEqual(result[2].item(), 5)
        self.assertEqual(result[4].item(), 7)


class TestUpdateAttnCache(unittest.TestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_seqlen_greater_than_cached(self):
        """When seqlen > cached, the mask is regenerated and cache updated."""
        old_mask = torch.zeros(4, 4)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.shape, (8, 8))
        self.assertEqual(result_mask.dtype, torch.float16)

    def test_seqlen_less_equal_cached(self):
        """When seqlen <= cached, the existing mask is kept."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)

    def test_dtype_change(self):
        """When dtype differs, the mask is converted but not regenerated."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=4,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertEqual(result_mask.dtype, torch.float32)
        self.assertIsNot(result_mask, old_mask)

    def test_no_change(self):
        """When seqlen <= cached and dtype matches, nothing changes."""
        old_mask = torch.ones(8, 8, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float16,
            mode="norm",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)

    def test_seqlen_greater_and_dtype_change(self):
        """Both regeneration and dtype conversion happen."""
        old_mask = torch.zeros(4, 4, dtype=torch.float16)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=16,
            mask_cache=old_mask,
            seq_len_cached=4,
            dtype=torch.float32,
            mode="norm",
        )
        self.assertEqual(result_len, 16)
        self.assertEqual(result_mask.shape, (16, 16))
        self.assertEqual(result_mask.dtype, torch.float32)

    def test_seqlen_equal_cached_no_regen(self):
        """seqlen == cached should not trigger regeneration."""
        old_mask = torch.ones(8, 8, dtype=torch.float32)
        result_mask, result_len = self.builder.update_attn_cache(
            seqlen=8,
            mask_cache=old_mask,
            seq_len_cached=8,
            dtype=torch.float32,
            mode="mix",
        )
        self.assertEqual(result_len, 8)
        self.assertIs(result_mask, old_mask)


class TestGetSplitfuseAttnMask(unittest.TestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        mask = self.builder.get_splitfuse_attn_mask(8)
        self.assertEqual(mask.shape, (8, 8))

    def test_dtype_int8(self):
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask.dtype, torch.int8)

    def test_upper_triangular(self):
        """Upper triangle (excluding diagonal) is 1, rest is 0."""
        mask = self.builder.get_splitfuse_attn_mask(4)
        self.assertEqual(mask[0, 1].item(), 1)
        self.assertEqual(mask[0, 3].item(), 1)
        self.assertEqual(mask[0, 0].item(), 0)
        self.assertEqual(mask[1, 0].item(), 0)
        self.assertEqual(mask[1, 1].item(), 0)

    def test_lower_triangle_zero(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1):
                self.assertEqual(mask[i, j].item(), 0)

    def test_upper_triangle_one(self):
        n = 5
        mask = self.builder.get_splitfuse_attn_mask(n)
        for i in range(n):
            for j in range(i + 1, n):
                self.assertEqual(mask[i, j].item(), 1)


class TestGetSwaMask(unittest.TestCase):
    def setUp(self):
        self.builder = object.__new__(AscendAttnMaskBuilder)
        self.builder.device = "cpu"

    def test_output_shape(self):
        """Output shape is (batch, 1, s2)."""
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_1d_input_unsqueezed(self):
        """1-D input of shape (B,) is handled; output still (B, 1, s2)."""
        seq_lens = torch.tensor([3, 6, 9])
        mask = self.builder.get_swa_mask(seq_lens, s2=12, left_context=512)
        self.assertEqual(mask.shape, (3, 1, 12))

    def test_2d_input(self):
        """2-D input of shape (B, 1) is also accepted."""
        seq_lens = torch.tensor([[5], [10]])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.shape, (2, 1, 15))

    def test_mask_values_large_left_context(self):
        """With left_context >= max seq_len, only indices >= seq_lens are True."""
        seq_lens = torch.tensor([3, 5])
        mask = self.builder.get_swa_mask(seq_lens, s2=8, left_context=512)
        row0 = mask[0, 0]
        self.assertFalse(row0[0].item())
        self.assertFalse(row0[2].item())
        self.assertTrue(row0[3].item())
        self.assertTrue(row0[7].item())
        row1 = mask[1, 0]
        self.assertFalse(row1[4].item())
        self.assertTrue(row1[5].item())
        self.assertTrue(row1[7].item())

    def test_mask_values_small_left_context(self):
        """With a small left_context, earlier positions are also masked."""
        seq_lens = torch.tensor([10, 20])
        mask = self.builder.get_swa_mask(seq_lens, s2=30, left_context=5)
        row0 = mask[0, 0]
        self.assertTrue(row0[0].item())
        self.assertTrue(row0[4].item())
        self.assertFalse(row0[5].item())
        self.assertFalse(row0[9].item())
        self.assertTrue(row0[10].item())
        self.assertTrue(row0[29].item())
        row1 = mask[1, 0]
        self.assertTrue(row1[0].item())
        self.assertTrue(row1[14].item())
        self.assertFalse(row1[15].item())
        self.assertFalse(row1[19].item())
        self.assertTrue(row1[20].item())

    def test_clamp_to_zero(self):
        """When seq_len < left_context, start is clamped to 0."""
        seq_lens = torch.tensor([2])
        mask = self.builder.get_swa_mask(seq_lens, s2=5, left_context=10)
        row = mask[0, 0]
        self.assertFalse(row[0].item())
        self.assertFalse(row[1].item())
        self.assertTrue(row[2].item())
        self.assertTrue(row[4].item())

    def test_default_left_context(self):
        """Default left_context is 512."""
        seq_lens = torch.tensor([10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15)
        self.assertEqual(mask.shape, (1, 1, 15))
        row = mask[0, 0]
        self.assertFalse(row[9].item())
        self.assertTrue(row[10].item())

    def test_dtype_bool(self):
        seq_lens = torch.tensor([5, 10])
        mask = self.builder.get_swa_mask(seq_lens, s2=15, left_context=512)
        self.assertEqual(mask.dtype, torch.bool)


class TestGenerateAlibiBias(unittest.TestCase):
    def setUp(self):
        self.backend = object.__new__(AscendAttnBackend)

    def test_shape(self):
        """Output shape is (num_heads, 1, seq_len)."""
        slopes = torch.tensor([0.1, 0.2, 0.3, 0.4])
        result = self.backend._generate_alibi_bias(
            seq_len=8,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (4, 1, 8))

    def test_values(self):
        """Each element is slopes[h] * position."""
        slopes = torch.tensor([1.0, 2.0, 3.0, 4.0])
        seq_len = 5
        result = self.backend._generate_alibi_bias(
            seq_len=seq_len,
            slopes=slopes,
            num_heads=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(4):
            for p in range(seq_len):
                expected = slopes[h].item() * p
                self.assertAlmostEqual(result[h, 0, p].item(), expected, places=5)

    def test_dtype(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
        )
        self.assertEqual(result.dtype, torch.bfloat16)

    def test_single_head(self):
        slopes = torch.tensor([1.5])
        result = self.backend._generate_alibi_bias(
            seq_len=3,
            slopes=slopes,
            num_heads=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(result.shape, (1, 1, 3))
        self.assertAlmostEqual(result[0, 0, 0].item(), 0.0)
        self.assertAlmostEqual(result[0, 0, 1].item(), 1.5)
        self.assertAlmostEqual(result[0, 0, 2].item(), 3.0)

    def test_zero_position_is_zero(self):
        """Position 0 always yields 0 regardless of slopes."""
        slopes = torch.tensor([1.0, 2.0, 3.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=3,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        for h in range(3):
            self.assertAlmostEqual(result[h, 0, 0].item(), 0.0)

    def test_default_dtype_bfloat16(self):
        slopes = torch.tensor([0.5, 1.0])
        result = self.backend._generate_alibi_bias(
            seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
        )
        self.assertEqual(result.dtype, torch.bfloat16)


class TestMlaPrefixCacheDcp(unittest.TestCase):
    def test_fp8_prefix_dequantized_before_projection_or_dcp_gather(self):
        from sglang.srt.hardware_backend.npu.attention.mla_cache import (
            build_mla_prefix_token_indices,
        )

        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        page = 4
        for local_lens in ([5, 3], [4, 4]):
            counts = [(length + page - 1) // page for length in local_lens]
            blocks = sum(counts)
            ids = torch.arange(blocks - 1, -1, -1)
            latent = (
                (torch.arange(blocks * page * 32).remainder(97) - 48)
                .reshape(blocks, page, 1, 32)
                .to(torch.float8_e4m3fn)
            )
            rope = (
                torch.arange(blocks * page * 32).reshape(blocks, page, 1, 32).bfloat16()
            )
            expected_k, expected_pe, offset = [], [], 0
            for length, count in zip(local_lens, counts):
                request_ids = ids[offset : offset + count]
                expected_k.append(latent.float()[request_ids].flatten(0, 1)[:length])
                expected_pe.append(rope[request_ids].flatten(0, 1)[:length])
                offset += count
            expected_k = torch.cat(expected_k)
            expected_pe = torch.cat(expected_pe)
            expected_dequantized = (expected_k * 0.25).bfloat16()

            for is_nz in (False, True):

                def encode(data):
                    if not is_nz:
                        return data
                    tile = 32 if data.dtype == torch.float8_e4m3fn else 16
                    backing = data.view(torch.uint8) if tile == 32 else data
                    return (
                        backing.reshape(blocks, page, 32 // tile, tile)
                        .permute(0, 2, 1, 3)
                        .contiguous()
                        .reshape_as(backing)
                        .view(data.dtype)
                    )

                for size in (1, 2):
                    with self.subTest(lengths=local_lens, nz=is_nz, dcp_size=size):
                        backend = AscendAttnBackend.__new__(AscendAttnBackend)
                        backend.dcp_size, backend.page_size = size, page
                        backend.kv_lora_rank = backend.qk_rope_head_dim = 32
                        global_lens = (
                            local_lens
                            if size == 1
                            else ([9, 5] if local_lens == [5, 3] else [8, 8])
                        )
                        backend.forward_metadata = ForwardMetadata(
                            prefix_lens=torch.tensor(global_lens),
                            flatten_prefix_block_tables=ids,
                            prefix_token_indices=(
                                build_mla_prefix_token_indices(
                                    local_lens, page, device=torch.device("cpu")
                                )
                                if any(length % page for length in local_lens)
                                else None
                            ),
                        )
                        k_buffer, pe_buffer = encode(latent), encode(rope)
                        backend.token_to_kv_pool = SimpleNamespace(
                            get_key_buffer=lambda _: k_buffer,
                            get_value_buffer=lambda _: pe_buffer,
                        )
                        dequantize = MagicMock(
                            side_effect=lambda value: (
                                (value.float() * 0.25).bfloat16(),
                                None,
                            )
                        )
                        full_prefix = torch.randn(sum(global_lens), 1, 64).bfloat16()
                        with (
                            patch(f"{module}.is_fia_nz", return_value=is_nz),
                            patch(
                                f"{module}.all_gather_kv_cache_for_dcp",
                                return_value=full_prefix,
                            ) as gather,
                        ):
                            result_k, result_pe = backend._load_mla_prefix_cache(
                                SimpleNamespace(
                                    layer_id=0,
                                    scheme=SimpleNamespace(dequantize_cache=dequantize),
                                )
                            )
                        dequantize.assert_called_once()
                        encoded = dequantize.call_args.args[0]
                        self.assertEqual(encoded.dtype, torch.float8_e4m3fn)
                        torch.testing.assert_close(
                            encoded.float(), expected_k, atol=0, rtol=0
                        )
                        if size == 1:
                            gather.assert_not_called()
                            torch.testing.assert_close(
                                result_k, expected_dequantized, atol=0, rtol=0
                            )
                            torch.testing.assert_close(
                                result_pe, expected_pe, atol=0, rtol=0
                            )
                        else:
                            gather.assert_called_once()
                            torch.testing.assert_close(
                                gather.call_args.args[0],
                                expected_dequantized,
                                atol=0,
                                rtol=0,
                            )
                            torch.testing.assert_close(
                                gather.call_args.args[1], expected_pe, atol=0, rtol=0
                            )
                            self.assertIs(
                                gather.call_args.args[2],
                                backend.forward_metadata.prefix_lens,
                            )
                            self.assertEqual(
                                gather.call_args.kwargs.get("interleave_size", 1), 1
                            )
                            torch.testing.assert_close(
                                torch.cat((result_k, result_pe), -1),
                                full_prefix,
                                atol=0,
                                rtol=0,
                            )

    def _check_prefix_cache(self, lengths, page_size, size, rank, is_nz, mode):
        module = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        queries = torch.tensor([3, 1, 1], dtype=torch.int32)
        prefix_lens = torch.tensor(lengths, dtype=torch.int32)
        seq_lens = prefix_lens + queries
        stride = page_size * size
        cycles = (int(seq_lens.max()) + stride - 1) // stride
        mapping = torch.arange(3 * cycles * stride).reshape(3, -1)
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.use_quant_flash_attn = False
        backend.device = torch.device("cpu")
        backend.use_mla = True
        backend.use_dsa = False
        backend.dcp_size, backend.dcp_rank = size, rank
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.dense_mla_dcp_target = size > 1
        backend.dsa_dcp_target = False
        backend.is_hybrid_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.page_size = page_size
        backend.kv_lora_rank, backend.qk_rope_head_dim = 32, 16
        backend.req_to_token = mapping
        backend.req_to_token_pool = SimpleNamespace(req_to_token=mapping)
        batch = SimpleNamespace(
            forward_mode=mode,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            extend_seq_lens=queries,
            extend_seq_lens_cpu=queries.tolist(),
            extend_prefix_lens=prefix_lens,
            extend_prefix_lens_cpu=lengths,
            req_pool_indices=torch.tensor([2, 0, 1]),
            spec_info=None,
            out_cache_loc=None,
        )
        parallel = SimpleNamespace(attn_dcp_size=size, attn_dcp_rank=rank)
        with (
            patch(f"{module}.get_parallel", return_value=parallel),
            patch(
                f"{module}.build_mla_prefix_token_indices",
                wraps=sys.modules[module].build_mla_prefix_token_indices,
            ) as build_indices,
        ):
            backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        self.assertEqual(metadata.prefix_lens.tolist(), lengths)

        full, local = [], []
        for request, length in enumerate(lengths):
            values = torch.arange(length * 48, dtype=torch.float32).reshape(
                length, 1, 48
            )
            values = values + request * 10000
            full.append(values)
            positions = torch.arange(length)
            local.append(values[positions % size == rank])
        expected_local = torch.cat(local)
        expected_full = torch.cat(full)
        needs_compaction = any(len(values) % page_size for values in local)
        if needs_compaction:
            self.assertEqual(
                metadata.prefix_token_indices.numel(), expected_local.shape[0]
            )
        else:
            self.assertIsNone(metadata.prefix_token_indices)
        self.assertEqual(build_indices.call_count, int(needs_compaction))

        blocks = metadata.flatten_prefix_block_tables.tolist()
        pages = torch.full((max(blocks, default=0) + 1, page_size, 1, 48), -999.0)
        offset = 0
        for values in local:
            count = (len(values) + page_size - 1) // page_size
            if count:
                request_pages = pages.new_full((count * page_size, 1, 48), -999)
                request_pages[: len(values)] = values
                pages[blocks[offset : offset + count]] = request_pages.reshape(
                    count, page_size, 1, 48
                )
            offset += count

        def encode(cache):
            if not is_nz:
                return cache
            return (
                cache.reshape(cache.shape[0], page_size, -1, 16)
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape_as(cache)
            )

        latent, rope = encode(pages[..., :32]), encode(pages[..., 32:])
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: latent,
            get_value_buffer=lambda _: rope,
        )

        def gather(kv, pe, global_lens, *, interleave_size=1):
            torch.testing.assert_close(kv, expected_local[..., :32], atol=0, rtol=0)
            torch.testing.assert_close(pe, expected_local[..., 32:], atol=0, rtol=0)
            self.assertEqual(global_lens.tolist(), lengths)
            self.assertEqual(interleave_size, 1)
            return expected_full

        with (
            patch(f"{module}.is_fia_nz", return_value=is_nz),
            patch(
                f"{module}.all_gather_kv_cache_for_dcp", side_effect=gather
            ) as collective,
        ):
            actual_kv, actual_pe = backend._load_mla_prefix_cache(
                SimpleNamespace(layer_id=0)
            )
        torch.testing.assert_close(actual_kv, expected_full[..., :32], atol=0, rtol=0)
        torch.testing.assert_close(actual_pe, expected_full[..., 32:], atol=0, rtol=0)
        self.assertEqual(collective.call_count, int(size > 1))

    def test_rank_local_compaction_and_global_prefix_contract(self):
        for lengths, page in (
            ([5, 3, 0], 4),
            ([0, 9, 2], 4),
            ([128, 255, 129], 128),
            ([4, 8, 0], 4),
            ([128, 256, 0], 128),
        ):
            for size in (1, 2, 4):
                for rank in range(size):
                    for is_nz in (False, True):
                        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                            with self.subTest(
                                lengths=lengths,
                                size=size,
                                rank=rank,
                                nz=is_nz,
                                mode=mode,
                            ):
                                self._check_prefix_cache(
                                    lengths, page, size, rank, is_nz, mode
                                )


class TestMlaPrefixFia(unittest.TestCase):
    @staticmethod
    def _fia_reference(**kwargs):
        q, k, v = (kwargs[name] for name in ("query", "key", "value"))
        for name in ("query", "key", "value", "query_rope", "key_rope"):
            assert kwargs[name].is_contiguous(), name
        assert kwargs["input_layout"] == "TND"
        assert kwargs["return_softmax_lse"]
        assert kwargs["num_query_heads"] == q.shape[1]
        assert kwargs["num_key_value_heads"] == k.shape[1]
        q = torch.cat((q, kwargs["query_rope"]), dim=-1).float()
        k = torch.cat((k, kwargs["key_rope"]), dim=-1).float()
        output = v.new_empty(q.shape[0], q.shape[1], v.shape[-1])
        lse = q.new_empty(q.shape[0], q.shape[1], 1)
        q_start = kv_start = 0
        for q_end, kv_end in zip(kwargs["actual_seq_qlen"], kwargs["actual_seq_kvlen"]):
            if kv_start == kv_end:
                output[q_start:q_end] = float("nan")
                lse[q_start:q_end] = float("inf")
            else:
                scores = (
                    torch.einsum("thd,shd->hts", q[q_start:q_end], k[kv_start:kv_end])
                    * kwargs["softmax_scale"]
                )
                if kwargs["sparse_mode"] == 3:
                    assert kwargs["next_tokens"] == 0
                    assert kwargs["atten_mask"].dtype == torch.bool
                    mask = torch.ones_like(scores, dtype=torch.bool).triu(1)
                    scores.masked_fill_(mask, -float("inf"))
                else:
                    assert kwargs["sparse_mode"] == 0
                    assert kwargs.get("atten_mask") is None
                output[q_start:q_end] = torch.einsum(
                    "hts,shd->thd", scores.softmax(-1), v[kv_start:kv_end].float()
                ).to(v.dtype)
                lse[q_start:q_end] = scores.logsumexp(-1).T.unsqueeze(-1)
            q_start, kv_start = q_end, kv_end
        assert q_start == q.shape[0]
        assert kv_start == k.shape[0]
        return output, lse

    @staticmethod
    def _update_reference(lse, outputs, update_type):
        assert update_type == 0
        assert all(x.ndim == 1 and x.dtype == torch.float32 for x in lse)
        assert all(x.ndim == 2 and x.dtype == torch.float32 for x in outputs)
        assert all(x.is_contiguous() for x in (*lse, *outputs))
        weights = torch.stack(lse).softmax(0).unsqueeze(-1)
        return (torch.stack(outputs) * weights).sum(0), None

    def _check_prefix(
        self,
        query_lens,
        prefix_lens,
        dtype,
        padding,
        heads,
        magnitude=1,
        use_fia=False,
        page_size=1,
    ):
        torch.manual_seed(47)
        tokens, prefix_tokens = sum(query_lens), sum(prefix_lens)
        q = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        k = torch.randn(tokens + padding, heads, 208, dtype=dtype)[..., :192]
        v = torch.randn(tokens + padding, heads, 144, dtype=dtype)[..., :128]
        q.mul_(magnitude)
        k.mul_(magnitude)
        cached = torch.randn(prefix_tokens + 3, 1, 1, 32, dtype=dtype)
        cached_rope = torch.randn(prefix_tokens + 3, 1, 1, 64, dtype=dtype)
        indices = torch.randperm(prefix_tokens + 3)[:prefix_tokens]
        row_index = None
        weight = torch.randn(32, heads * 256, dtype=dtype) / 32**0.5

        if page_size > 1:
            # Simulate the real page-granular gather: every request's prefix
            # is rounded up to whole pages, so garbage tails trail each
            # request's rows in the gathered output.
            rounded_lens = [
                -(-prefix_len // page_size) * page_size for prefix_len in prefix_lens
            ]
            num_pages = (
                sum(rounded_len // page_size for rounded_len in rounded_lens) + 1
            )  # one spare page never referenced by the block table
            cached = torch.randn(num_pages, page_size, 1, 32, dtype=dtype)
            cached_rope = torch.randn(num_pages, page_size, 1, 64, dtype=dtype)
            page_parts, row_parts = [], []
            next_page = row_start = 0
            for prefix_len, rounded_len in zip(prefix_lens, rounded_lens):
                page_parts.extend(
                    range(next_page, next_page + rounded_len // page_size)
                )
                row_parts.extend(range(row_start, row_start + prefix_len))
                next_page += rounded_len // page_size
                row_start += rounded_len
            indices = torch.tensor(page_parts, dtype=torch.int32)
            if any(prefix_len % page_size for prefix_len in prefix_lens):
                row_index = torch.tensor(row_parts, dtype=torch.int64)

        def project(x):
            return x @ weight, None

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.dcp_size = 1
        backend.use_mla = True
        backend.use_fia = use_fia
        backend.is_dllm_model = False
        backend.qk_nope_head_dim = 128
        backend.qk_rope_head_dim = 64
        backend.fia_mask = torch.ones(2048, 2048, dtype=torch.bool).triu(1)
        backend.forward_metadata = ForwardMetadata(
            extend_seq_lens_cpu_int=torch.tensor(query_lens, dtype=torch.int32),
            prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32),
            flatten_prefix_block_tables=indices,
            prefix_token_indices=row_index,
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: cached,
            get_value_buffer=lambda _: cached_rope,
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=heads,
            tp_k_head_num=heads,
            qk_head_dim=192,
            v_head_dim=128,
            kv_b_proj=project,
            scaling=192**-0.5,
        )
        batch = SimpleNamespace(
            global_num_token_non_padded_cpu=tokens,
            extend_prefix_lens_cpu=prefix_lens,
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
            ),
        )
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        with (
            patch(f"{module_name}.is_mla_preprocess_enabled", return_value=False),
            patch(
                f"{module_name}.torch_npu.npu_fused_infer_attention_score_v2",
                side_effect=self._fia_reference,
            ) as fia,
            patch(
                f"{module_name}.torch_npu.npu_attention_update",
                side_effect=self._update_reference,
            ) as update,
            patch(f"{module_name}.torch_npu.atb", None),
        ):
            actual = backend.forward_extend(q, k, v, layer, batch, save_kv_cache=False)
        self.assertEqual(fia.call_count, 2)
        self.assertEqual(update.call_count, 1)

        if page_size > 1:
            # Exact prefix rows scattered across the page-rounded layout.
            key_rows = cached.view(-1, 32)[row_parts].unsqueeze(1)
            rope_rows = cached_rope.view(-1, 1, 64)[row_parts].unsqueeze(1)
        else:
            key_rows, rope_rows = cached[indices], cached_rope[indices]
        prefix_k, prefix_v = (
            project(key_rows)[0].view(prefix_tokens, heads, 256).split(128, dim=-1)
        )
        prefix_k = torch.cat(
            (prefix_k, rope_rows.flatten(0, 1).expand(-1, heads, -1)),
            dim=-1,
        )
        expected = torch.zeros(tokens + padding, heads, 128, dtype=dtype)
        q_start = prefix_start = 0
        for q_len, prefix_len in zip(query_lens, prefix_lens):
            q_end, prefix_end = q_start + q_len, prefix_start + prefix_len
            full_k = torch.cat((prefix_k[prefix_start:prefix_end], k[q_start:q_end]))
            full_v = torch.cat((prefix_v[prefix_start:prefix_end], v[q_start:q_end]))
            allowed = torch.arange(prefix_len + q_len)[None, :] <= (
                prefix_len + torch.arange(q_len)[:, None]
            )
            expected[q_start:q_end] = (
                torch.nn.functional.scaled_dot_product_attention(
                    q[q_start:q_end].float().transpose(0, 1),
                    full_k.float().transpose(0, 1),
                    full_v.float().transpose(0, 1),
                    attn_mask=allowed,
                    scale=layer.scaling,
                )
                .transpose(0, 1)
                .to(dtype)
            )
            q_start, prefix_start = q_end, prefix_end
        self.assertEqual(actual.dtype, dtype)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        self.assertEqual(torch.count_nonzero(actual[tokens:]).item(), 0)

    def test_prefix_matches_dense_attention(self):
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes, padding, heads in (
                ([3, 1, 2], [0, 5, 2], 3, 4),
                ([2, 4, 1], [5, 0, 0], 0, 2),
                ([1, 1], [2, 3], 2, 4),
                ([4], [7], 0, 2),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, padding, heads)

    def test_large_logits_merge_stably(self):
        self._check_prefix([3, 2], [4, 7], torch.bfloat16, 1, 4, magnitude=8)

    def test_prefix_ignores_fia_flag(self):
        for dtype in (torch.float16, torch.bfloat16):
            for use_fia in (False, True):
                with self.subTest(dtype=dtype, use_fia=use_fia):
                    self._check_prefix(
                        [3, 1, 2], [0, 5, 2], dtype, 3, 4, use_fia=use_fia
                    )

    def test_unaligned_prefix_trimmed_to_exact_rows(self):
        """Page-rounded prefix gathers are trimmed to exact rows (TND tiling
        requires prefix_lens.cumsum == gathered row count). Unaligned prefixes
        arise from mixed batches (--enable-mixed-chunk), where decode rows run
        as 1-token extends with prefix = seq_len - 1; without the trim the
        kernel rejects the batch (error 561002)."""
        for dtype in (torch.float16, torch.bfloat16):
            for queries, prefixes in (
                ([3, 1, 2], [5, 2, 7]),
                ([1, 4], [0, 9]),
                ([2], [17]),
                ([4, 1, 2], [16, 3, 8]),
            ):
                with self.subTest(dtype=dtype, queries=queries, prefixes=prefixes):
                    self._check_prefix(queries, prefixes, dtype, 0, 4, page_size=16)

    def test_aligned_prefix_skips_trim(self):
        """Page-aligned prefixes leave prefix_token_indices as None and
        keep the un-trimmed gather path."""
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._check_prefix([3, 1], [16, 32], dtype, 0, 4, page_size=16)


class TestDcpExtendMetadata(unittest.TestCase):
    def test_replicated_draft_without_target_fields_skips_gather(self):
        backend = SimpleNamespace(is_draft_worker=True)
        for active in (backend, SimpleNamespace(full_attn_backend=backend)):
            with (
                self.subTest(wrapped=active is not backend),
                fc.forward_context(fc.ForwardContext(attn_backend=active)),
                patch.object(
                    mla_npu, "prepare_decode_context_parallel_metadata"
                ) as plan,
            ):
                # NextN has no target-only use_dsa field.
                self.assertIsNone(
                    mla_npu.prepare_dcp_extend_metadata_npu(
                        SimpleNamespace(), torch.bfloat16, 1, [0]
                    )
                )
            plan.assert_not_called()

    def test_extend_metadata_reconstructs_token_owned_kv(self):
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size, backend.dcp_size, backend.dcp_rank = 128, 2, 0
        backend.use_mla = backend.use_dsa = backend.dsa_dcp_target = True
        backend.use_quant_flash_attn = backend.dense_mla_dcp_target = False
        backend.use_flash_mla = backend.use_paged_mtp = False
        backend.is_hybrid_swa = backend.use_sliding_window_kv_pool = False
        backend.req_to_token = torch.arange(768).reshape(1, -1)
        backend.req_to_token_pool = SimpleNamespace(req_to_token=backend.req_to_token)
        metadata = NPUDecodeContextParallelMetadata()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([603]),
            seq_lens_cpu=torch.tensor([603]),
            extend_seq_lens=torch.tensor([91]),
            extend_seq_lens_cpu=[91],
            extend_prefix_lens=torch.tensor([512]),
            extend_prefix_lens_cpu=[512],
            req_pool_indices=torch.tensor([0]),
            spec_info=None,
            out_cache_loc=None,
            origin_out_cache_loc=None,
            attn_dcp_metadata=metadata,
        )
        with (
            rc.get_parallel().override(
                dcp_enabled=True,
                dcp_size=2,
                dcp_rank=0,
                attn_dcp_size=2,
                attn_dcp_rank=0,
            ),
            patch(
                "sglang.srt.hardware_backend.npu.dcp_extend_gather.dsa_use_prefill_cp",
                return_value=False,
            ),
        ):
            backend.init_forward_metadata(batch)
        # The generic planner suite covers other sizes, tails and empty ranks.
        # Here check that the NPU backend selects token ownership at page=128.
        prefix, own = torch.arange(512), torch.arange(512, 603)
        sends = [prefix[rank::2] for rank in range(2)]
        actual = torch.full((603,), -1)
        for piece in metadata.extend_gather_plan.pieces:
            scratch = torch.cat(
                [send[piece.send_start : piece.send_end] for send in sends]
                + [own[piece.extend_start : piece.extend_end]]
            )
            actual[piece.out_start : piece.out_end] = scratch[piece.index]
        self.assertTrue(torch.equal(actual, torch.arange(603)))


class TestAscendGLMZigzagPrefillCP(CustomTestCase):
    def setUp(self):
        self.strategy = zigzag.ZigzagCPStrategy(cp_size=16)
        self.strategy._prefill_backend_supported = True
        self.enterContext(patch.object(cp_base, "_STRATEGY", self.strategy))
        self.enterContext(
            get_parallel().override(
                tp_size=16,
                moe_ep_size=16,
                attn_tp_size=1,
                attn_cp_size=16,
                attn_cp_rank=0,
                dcp_enabled=False,
            )
        )
        self.enterContext(
            rc.get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE)
        )
        self.enterContext(
            patch.object(
                zigzag, "get_device", return_value=SimpleNamespace(device="cpu")
            )
        )
        self.backend = AscendAttnBackend.__new__(AscendAttnBackend)
        self.backend.use_dsa = True
        self.backend.attn_cp_size = 16
        self.backend.dcp_size = 1
        self.backend.is_draft_worker = False
        self.backend.kv_cache_dtype = torch.int8
        self.backend.qk_rope_head_dim = 64
        self.pool = SimpleNamespace(index_k_store_dtype=torch.int8)
        self.backend.token_to_kv_pool = self.pool
        self.config = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"])
        self.backend.glm_zigzag_cp = self.backend._init_glm_zigzag_cp(self.config)

    def _batch(self, lengths, prefixes):
        totals = [p + n for p, n in zip(prefixes, lengths, strict=True)]
        meta = self.strategy.build_metadata(sum(lengths), totals, lengths)
        pad_logical_token_to_physical(meta)
        self.backend.forward_metadata = ForwardMetadata(
            block_tables=torch.arange(len(lengths), dtype=torch.int32).view(-1, 1),
            seq_lens_cpu_int=torch.tensor(totals, dtype=torch.int32),
        )
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=lengths,
            attn_cp_metadata=meta,
            positions=torch.cat(
                [torch.arange(p, end) for p, end in zip(prefixes, totals)]
            ),
            out_cache_loc=torch.arange(sum(lengths)) + 100,
            num_token_non_padded=torch.tensor(sum(lengths), dtype=torch.int32),
        )

    def test_nextn_prefill_uses_segments_and_one_fused_moe_chunk(self):
        from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
            AscendOpsDispatcher,
        )

        self.backend.is_draft_worker = True
        self.assertIsNone(self.backend._init_glm_zigzag_cp(self.config))
        self.config.architectures = ["GlmMoeDsaForCausalLMNextN"]
        with get_parallel().override(dcp_enabled=True):
            self.assertIsNone(self.backend._init_glm_zigzag_cp(self.config))
        self.backend.glm_zigzag_cp = self.backend._init_glm_zigzag_cp(self.config)
        self.assertIs(self.backend.glm_zigzag_cp, self.strategy)
        batch = self._batch([16512], [128])
        config = AscendOpsConfig(prefill="fused_op", fused_op_max_tokens_per_rank=1040)
        with (
            rc.get_flags().moe.override(
                a2a_backend=MoeA2ABackend.ASCEND_OPS,
                speculative_context=True,
                speculative_ascend_ops_config=config,
                moe_ascend_ops_config=AscendOpsConfig(prefill="allgather"),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.moe.zigzag.is_npu_arch35",
                return_value=False,
            ),
        ):
            self.backend.prepare_dsa_cp_metadata(batch)
        fm = self.backend.forward_metadata
        self.assertEqual(fm.block_tables.flatten().tolist(), [0, 0])
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [516, 1032])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [644, 16640])
        meta = batch.attn_cp_metadata
        rows = meta.npu_moe_rows
        self.assertEqual(meta.per_rank_actual_token[0], 1056)
        self.assertEqual((rows.routed, rows.maximum), (1032, 1032))
        self.assertIsNone(meta.moe_local_token_count)
        dispatcher = AscendOpsDispatcher.__new__(AscendOpsDispatcher)
        dispatcher.ep_group = object()
        dispatcher.ep_size = 16
        dispatcher._fused_prefill_capacity = config.fused_op_max_tokens_per_rank
        dispatcher._fused_buffer_capacity = dispatcher._fused_prefill_capacity
        with (
            rc.get_forward().scoped(forward_batch=batch, npu_moe_valid_topk_ids=False),
            rc.get_flags().dp.override(enabled=False),
        ):
            dispatched = dispatcher._dispatch_fused_op(
                torch.empty(rows.routed, 1),
                torch.empty(rows.routed, 8),
                torch.empty(rows.routed, 8, dtype=torch.int32),
                is_prefill=True,
            )
        self.assertEqual(dispatched.forward_state.chunk_count, 1)

        for mode in (
            ForwardMode.DRAFT_EXTEND_V2,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DECODE,
        ):
            batch = self._batch([32, 1], [0, 0])
            batch.forward_mode = mode
            self.backend.prepare_dsa_cp_metadata(batch)
            self.assertIsNone(self.backend.forward_metadata.cp_query_num_tokens)
            self.assertFalse(hasattr(batch.attn_cp_metadata, "npu_moe_rows"))

    def test_mega_moe_capacity_boundary_on_one_rank(self):
        from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
            AscendOpsDispatcher,
        )

        dispatcher = AscendOpsDispatcher.__new__(AscendOpsDispatcher)
        dispatcher.ep_group = object()
        dispatcher.ep_size = 16
        dispatcher._fused_prefill_capacity = dispatcher._fused_buffer_capacity = 1040
        with (
            rc.get_flags().moe.override(
                a2a_backend=MoeA2ABackend.ASCEND_OPS,
                moe_ascend_ops_config=AscendOpsConfig(prefill="fused_op"),
            ),
            rc.get_flags().dp.override(enabled=False),
            patch("sglang.srt.hardware_backend.npu.moe.zigzag.is_npu_arch35") as arch35,
        ):
            for variable in (True, False):
                arch35.return_value = variable
                # Stay within the 16512-token budget. The long request gives
                # each rank 1030 rows. Only rank 0 gets the singletons.
                for singletons, chunks in ((10, 1), (11, 2)):
                    lengths = [16480] + [1] * singletons
                    maximum = 1030 + singletons
                    for rank in range(16):
                        with get_parallel().override(attn_cp_rank=rank):
                            batch = self._batch(lengths, [0] * len(lengths))
                            self.backend.prepare_dsa_cp_metadata(batch)
                            rows = batch.attn_cp_metadata.npu_moe_rows
                            self.assertEqual(rows.local, maximum if rank == 0 else 1030)
                            self.assertEqual(
                                rows.routed, rows.local if variable else maximum
                            )
                            with rc.get_forward().scoped(
                                forward_batch=batch, npu_moe_valid_topk_ids=False
                            ):
                                dispatched = dispatcher._dispatch_fused_op(
                                    torch.empty(rows.routed, 1),
                                    torch.empty(rows.routed, 8),
                                    torch.empty(rows.routed, 8, dtype=torch.int32),
                                    is_prefill=True,
                                )
                            self.assertEqual(
                                dispatched.forward_state.chunk_count, chunks
                            )

    def test_untrimmed_local_moe_masks_only_the_physical_tail(self):
        # A global bound of 33 would leave the entire 32-row CP shard active.
        for prefill, mode, zbal in (
            ("allgather", None, 0),
            ("alltoallv", None, 0),
            (None, DeepEPMode.LOW_LATENCY, 0),
            (None, DeepEPMode.NORMAL, 1),
        ):
            backend = MoeA2ABackend.ASCEND_OPS if prefill else MoeA2ABackend.DEEPEP
            for rank, live in ((0, 3), (1, 2)):
                with (
                    self.subTest(prefill=prefill, mode=mode, zbal=zbal, rank=rank),
                    get_parallel().override(attn_cp_rank=rank),
                    rc.get_forward().scoped(is_extend_in_batch=True),
                    rc.get_flags().moe.override(
                        a2a_backend=backend,
                        deepep_mode=mode,
                        moe_ascend_ops_config=AscendOpsConfig(prefill=prefill)
                        if prefill
                        else None,
                    ),
                    envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.override(zbal),
                ):
                    batch = self._batch([32, 1], [0, 0])
                    self.backend.prepare_dsa_cp_metadata(batch)
                    self.assertIsNone(batch.attn_cp_metadata.npu_moe_rows)
                    bound = forward_batch_info.ForwardBatch.moe_num_token_non_padded(
                        batch
                    )
                    self.assertEqual(bound.item(), live)
                    self.assertEqual(bound.dtype, torch.int32)
                    physical = batch.attn_cp_metadata.per_rank_actual_token
                    self.assertEqual(physical[rank], 32)

    def test_short_request_opt_in(self):
        self.assertIs(self.backend.glm_zigzag_cp, self.strategy)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND, extend_seq_lens_cpu=[32, 1]
        )
        self.assertTrue(self.strategy.can_apply(33, batch))
        batch.forward_mode = ForwardMode.MIXED
        self.assertFalse(self.strategy.can_apply(33, batch))
        batch.forward_mode = ForwardMode.EXTEND
        batch.extend_seq_lens_cpu = [31, 31]
        self.assertFalse(self.strategy.can_apply(62, batch))

        other = zigzag.ZigzagCPStrategy(cp_size=16)
        with patch.object(cp_base, "_STRATEGY", other):
            self.pool.index_k_store_dtype = torch.float16
            self.assertIsNone(self.backend._init_glm_zigzag_cp(self.config))
            batch.extend_seq_lens_cpu = [32, 1]
            self.assertFalse(other.can_apply(33, batch))

    def test_segment_order_and_prefix(self):
        for rank, rows, q, kv in (
            (0, [0, 1, 0], [256, 257, 513], [4352, 129, 12288]),
            (1, [0, 0], [256, 512], [4608, 12032]),
        ):
            with self.subTest(rank=rank), get_parallel().override(attn_cp_rank=rank):
                batch = self._batch([8192, 1], [4096, 128])
                positions = batch.positions
                self.backend.prepare_dsa_cp_metadata(batch)
                fm = self.backend.forward_metadata
                self.assertEqual(fm.block_tables.flatten().tolist(), rows)
                self.assertEqual(fm.actual_seq_lengths_q.tolist(), q)
                self.assertEqual(fm.actual_seq_lengths_kv.tolist(), kv)
                self.assertEqual(fm.cp_query_num_tokens, q[-1])
                physical = batch.attn_cp_metadata.per_rank_actual_token[rank]
                self.assertEqual(physical, 544)
                self.assertIs(batch.positions, positions)
                table = fm.block_tables
                self.backend.prepare_dsa_cp_metadata(batch)
                self.assertIs(fm.block_tables, table)

    def test_mixed_keeps_per_token_reads_after_segmented_extend(self):
        batch = self._batch([64], [7])
        with rc.get_flags().moe.override(a2a_backend=MoeA2ABackend.ASCEND_FUSEEP):
            self.backend.prepare_dsa_cp_metadata(batch)
        self.assertIsNotNone(batch.attn_cp_metadata.npu_moe_rows)
        self.assertEqual(self.backend.forward_metadata.block_tables.shape[0], 2)
        # A new plan can keep the same split. Neither routing nor KV packing
        # should reuse an EXTEND-only layout for MIXED.
        batch.forward_mode = ForwardMode.MIXED
        self.assertIsNone(zigzag.get_zigzag_extend_metadata(batch))
        self.assertIsNone(routed_experts._zigzag_strategy(batch))
        self.assertIs(
            self.strategy.moe_num_token_non_padded(batch), batch.num_token_non_padded
        )
        for page in (0, 5):
            self.backend.forward_metadata = fm = ForwardMetadata(
                block_tables=torch.tensor([[page]], dtype=torch.int32)
            )
            self.backend.prepare_dsa_cp_metadata(batch)
            self.assertIsNone(fm.cp_query_num_tokens)
            self.assertEqual(fm.block_tables.flatten().tolist(), [page] * 32)
            self.assertEqual(fm.actual_seq_lengths_q.tolist(), list(range(1, 33)))
            self.assertEqual(fm.actual_seq_lengths_kv[:4].tolist(), [8, 9, 70, 71])

    def test_replanning_reindexes_the_new_request_table(self):
        with get_parallel().override(attn_cp_rank=1):
            batch = self._batch([1, 32, 1, 64], [0, 5, 0, 7])
            for offset in (0, 100):
                self.backend.forward_metadata = fm = ForwardMetadata(
                    block_tables=torch.arange(4, dtype=torch.int32)[:, None] + offset
                )
                self.backend.prepare_dsa_cp_metadata(batch)
                self.assertEqual(
                    fm.block_tables.flatten().tolist(),
                    [offset + i for i in (1, 3, 1, 3)],
                )
                self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 3, 4, 6])
                self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [7, 11, 36, 69])

    def test_interleave_replanning_uses_global_positions(self):
        strategy = InterleaveCPStrategy(cp_size=2)
        with (
            get_parallel().override(attn_cp_size=2, attn_cp_rank=1),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                extend_seq_lens_cpu=[3, 1],
                attn_cp_metadata=strategy.build_metadata(4, [7, 3], [3, 1]),
                positions=torch.tensor([4, 5, 6, 2]),
            )
            for page in (10, 20):
                self.backend.forward_metadata = fm = ForwardMetadata(
                    block_tables=torch.tensor([[page], [page + 1]], dtype=torch.int32)
                )
                self.backend.prepare_dsa_cp_metadata(batch)
                self.assertEqual(batch.positions.tolist(), [5, 2])
                self.assertEqual(fm.block_tables.flatten().tolist(), [page, page + 1])
                self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [6, 3])

    def test_prefix_without_total_length_cpu_mirror(self):
        batch = self._batch([32, 1], [12, 4])
        batch.attn_cp_metadata = None
        batch.input_ids = torch.arange(33)
        batch.seq_lens_cpu = None
        batch.extend_prefix_lens_cpu = [12, 4]
        with get_parallel().override(enable_cp_tp_group_sharing=False):
            prepare_cp_forward(batch)
        self.backend.prepare_dsa_cp_metadata(batch)
        fm = self.backend.forward_metadata
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2, 3])
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [13, 5, 44])

    def test_causal_boundary_for_each_local_query(self):
        for lengths in (
            [8192],
            [8192, 8192],
            [8198, 8198],
            [16000, 1],
            [8193] + [1] * 63,
            [256] * 64,
        ):
            for rank in (0, 1, 7, 15):
                with self.subTest(rank=rank, lengths=lengths), get_parallel().override(
                    attn_cp_rank=rank
                ):
                    batch = self._batch(lengths, list(range(len(lengths))))
                    self.backend.prepare_dsa_cp_metadata(batch)
                    fm = self.backend.forward_metadata
                    indices = self.strategy.local_q_indices(sum(lengths), batch)
                    expected = batch.positions[indices] + 1
                    self.assertLessEqual(fm.block_tables.size(0), 2 * len(lengths))
                    begin = 0
                    for end, kv in zip(
                        fm.actual_seq_lengths_q.tolist(),
                        fm.actual_seq_lengths_kv.tolist(),
                        strict=True,
                    ):
                        self.assertGreater(end, begin)
                        visible = torch.arange(kv - (end - begin) + 1, kv + 1)
                        torch.testing.assert_close(visible, expected[begin:end])
                        begin = end
                    self.assertEqual(begin, indices.numel())

    def test_indexer_and_sfa_keep_physical_rows_and_share_segments(self):
        for main in (torch.int8, torch.bfloat16):
            for index in (torch.int8, torch.bfloat16):
                with self.subTest(main=main, index=index):
                    self._check_indexer_and_sfa(main, index)

    def _check_indexer_and_sfa(self, main, index):
        self.backend.kv_cache_dtype = main
        self.pool.index_k_store_dtype = index
        self.backend.glm_zigzag_cp = self.backend._init_glm_zigzag_cp(self.config)
        self.assertIs(self.backend.glm_zigzag_cp, self.strategy)
        quant_index = index == torch.int8
        packed_kv = main == torch.int8
        batch = self._batch([65, 1], [10, 3])
        rows = batch.attn_cp_metadata.per_rank_actual_token[0]
        # Rank 0 owns A[0:3], B[0:1], A[63:65]. Poison the operator tails.
        live = 6
        indices = torch.full((rows, 1, 4), 7, dtype=torch.int32)
        li = MagicMock(return_value=(indices, None))
        qli = MagicMock(return_value=indices)
        q = torch.ones(rows, 2, 512, dtype=torch.bfloat16)
        rope = torch.ones(rows, 2, 64, dtype=q.dtype)
        weights = torch.ones(rows, 2, dtype=q.dtype)

        class Indexer(dsa_npu_indexer.DSANPUIndexerMixin, SimpleNamespace):
            pass

        indexer = Indexer(
            dsa_enable_prefill_cp=True,
            rotary_emb=None,
            n_heads=2,
            head_dim=128,
            hidden_size=8,
            index_topk=4,
            num_init_tokens=0,
            num_local_tokens=0,
            weights_proj=MagicMock(weight=weights, return_value=(weights,)),
            wq_b=lambda x: (x.new_zeros((rows, 256)),),
            wk=lambda x: (x.new_zeros((rows, 128)),),
            k_norm=lambda k: k,
        )
        self.pool.index_k_scale_buffer = object() if quant_index else None
        self.pool.indexer_hadamard_128 = None
        self.pool.index_k_scale_dtype = torch.float16
        self.pool.set_index_k_scale_buffer = MagicMock()
        self.pool.set_index_k_buffer = MagicMock()
        self.pool.get_index_k_buffer = MagicMock()
        self.pool.get_index_k_scale_buffer = MagicMock()
        self.pool.dsa_kv_cache_store_fp8 = packed_kv
        key = torch.empty(1, 1, 1, 656 if packed_kv else 512, dtype=main)
        key_rope = None if packed_kv else torch.empty(1, 1, 1, 64, dtype=main)
        self.pool.get_kv_buffer = lambda layer: (key, key_rope)

        def quantize(x, hadamard, dtype, scale_dtype):
            return x.to(dtype), torch.ones(x.shape[:-1], dtype=scale_dtype)

        with (
            patch.object(
                dsa_npu_indexer, "get_attn_backend", return_value=self.backend
            ),
            patch.object(
                dsa_npu_indexer, "get_token_to_kv_pool", return_value=self.pool
            ),
            patch.object(dsa_npu_indexer, "_quantize_npu_indexer_activation", quantize),
            patch.object(
                dsa_npu_indexer,
                "cp_gather_full_sequence_states",
                return_value=q.new_zeros((66, 128)),
            ),
            patch.object(
                dsa_npu_indexer.envs.SGLANG_NPU_USE_MULTI_STREAM,
                "get",
                return_value=False,
            ),
            patch.object(torch, "npu", create=True),
            patch.object(
                dsa_npu_indexer,
                "torch_npu",
                SimpleNamespace(npu_lightning_indexer=li),
                create=True,
            ),
            patch.object(
                torch.ops, "npu", SimpleNamespace(npu_quant_lightning_indexer=qli)
            ),
        ):
            topk = indexer.forward_npu(
                x=q.new_zeros((rows, 8)),
                q_lora=q.new_zeros((rows, 16)),
                positions=self.strategy.shard_position_ids(batch.positions, batch),
                forward_batch=batch,
                layer_id=0,
            )
        selected, unused = (qli, li) if quant_index else (li, qli)
        selected.assert_called_once()
        unused.assert_not_called()
        read = selected.call_args.kwargs
        self.assertEqual(read["query"].dtype, index)
        self.assertEqual(read["sparse_mode"], 3)
        self.assertEqual(read["layout_query"], "TND")
        self.assertEqual(read["layout_key"], "PA_BSND")
        if quant_index:
            self.assertEqual(read["query_dequant_scale"].shape[0], rows)
        for name in ("query", "weights"):
            self.assertEqual(read[name].shape[0], rows)
        self.assertEqual(read["block_table"].flatten().tolist(), [0, 1, 0])
        self.assertEqual(read["actual_seq_lengths_query"].tolist(), [3, 4, 6])
        self.assertEqual(read["actual_seq_lengths_key"].tolist(), [13, 4, 75])
        self.assertEqual(topk.shape, (rows, 4))
        self.assertTrue((topk[:live] == 7).all())
        self.assertTrue((topk[live:] == -1).all())

        for new_stage in (False, True):
            if new_stage:
                # The first layer on this stage reuses the incoming TopK.
                batch = self._batch([65, 1], [10, 3])
            result = q.clone()
            result[live:] = torch.nan
            op = (
                "npu_kv_quant_sparse_flash_attention"
                if packed_kv
                else "npu_sparse_flash_attention"
            )
            with (
                patch.object(ascend_backend, "is_npu_arch35", return_value=False),
                patch.object(
                    ascend_backend, "get_dsa_token_shard_plan", return_value=None
                ),
                patch.object(
                    ascend_backend, "is_dsa_enable_prefill_cp", return_value=True
                ),
                patch.object(
                    ascend_backend.torch_npu,
                    op,
                    return_value=result if packed_kv else (result, None, None),
                ) as sfa,
            ):
                output = self.backend.forward_sparse(
                    q,
                    None,
                    None,
                    SimpleNamespace(layer_id=0, scaling=0.5),
                    batch,
                    save_kv_cache=False,
                    q_rope=rope,
                    topk_indices=topk,
                )
            sfa.assert_called_once()
            inputs = sfa.call_args.kwargs
            self.assertEqual(inputs["sparse_mode"], 3)
            self.assertEqual(inputs["layout_query"], "TND")
            self.assertEqual(inputs["layout_kv"], "PA_BSND")
            self.assertEqual(inputs["query"].shape[0], rows)
            torch.testing.assert_close(inputs["sparse_indices"].squeeze(1), topk)
            for name in ("block_table", "actual_seq_lengths_query"):
                torch.testing.assert_close(inputs[name], read[name])
                if not new_stage:
                    self.assertIs(inputs[name], read[name])
            torch.testing.assert_close(
                inputs["actual_seq_lengths_kv"], read["actual_seq_lengths_key"]
            )
            self.assertEqual(output.shape, q.shape)
            torch.testing.assert_close(output[:live], q[:live])
            self.assertTrue((output[live:] == 0).all())

    def test_capture_restores_cp_rows_without_replacing_shared_topk(self):
        batch = self._batch([32, 1], [12, 4])
        self.backend.prepare_dsa_cp_metadata(batch)
        expected = torch.arange(33, dtype=torch.int32).view(-1, 1)
        physical = torch.full((16, 32, 1), -1, dtype=torch.int32)
        physical[0, :3] = expected[[0, 32, 31]]
        for rank in range(1, 16):
            physical[rank, :2] = expected[[rank, 31 - rank]]

        def gather(output, shard):
            torch.testing.assert_close(shard, physical[0, :3])
            output.copy_(physical[:, :3].flatten(0, 1))

        group = SimpleNamespace(all_gather_into_tensor=MagicMock(side_effect=gather))
        cap = MagicMock()
        experts = routed_experts.RoutedExpertsCapturer.__new__(
            routed_experts.RoutedExpertsCapturer
        )
        experts.device_topk_size = 2
        experts.num_fused_shared_experts = 1
        experts.device_cache = MagicMock()
        with (
            get_parallel().override(attn_cp_group=group),
            rc.get_forward().scoped(forward_batch=batch),
            patch.object(routed_experts, "_is_npu", True),
            patch.object(indexer_topk, "get_global_indexer_capturer") as get_cap,
        ):
            local = physical[0]
            get_cap.return_value = None
            indexer_topk.maybe_capture_indexer_topk(0, local, forward_batch=batch)
            group.all_gather_into_tensor.assert_not_called()
            get_cap.return_value = cap
            shared = indexer_topk.maybe_capture_indexer_topk(
                0, local, forward_batch=batch
            )
            self.assertIs(shared, local)
            torch.testing.assert_close(
                cap.capture.call_args.kwargs["topk_indices"], expected
            )
            # A non-A2A layer has already gathered the wider physical shards.
            with patch.object(
                routed_experts,
                "is_moe_input_scattered_across_dp_ranks",
                return_value=False,
            ):
                experts.capture(0, physical.flatten(0, 1))
            self.assertEqual(group.all_gather_into_tensor.call_count, 1)
            with rc.get_flags().moe.override(a2a_backend=MoeA2ABackend.ASCEND_FUSEEP):
                experts.capture(1, local[:3])
                cache = experts.device_cache
                experts.device_cache = None
                experts.capture(2, local[:3])
            self.assertEqual(group.all_gather_into_tensor.call_count, 3)
            self.assertEqual(cache.capture.call_count, 2)
            for call in cache.capture.call_args_list:
                ids = call.args[1]
                torch.testing.assert_close(ids[:, :1], expected)
                self.assertTrue((ids[:, 1] == -1).all())

    def test_int8_gather_uses_logical_rows_and_restores_cache_order(self):
        # The single-token second request is between rank 0's two A blocks.
        # Other ranks send two live rows and one row of collective padding.
        for rank in (0, 1):
            with self.subTest(rank=rank), get_parallel().override(attn_cp_rank=rank):
                self._check_int8_gather(rank)

    def test_interleave_int8_packs_once_and_skips_collective_padding(self):
        strategy = InterleaveCPStrategy(cp_size=16)
        n = 4097
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=strategy.build_metadata(n, [n]),
            out_cache_loc=torch.arange(n),
        )
        layer = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            is_nextn=False,
            attn_mqa=SimpleNamespace(layer_id=0),
            rebuild_cp_kv_cache=MagicMock(),
        )
        # Carry each token's unique index through the opaque INT8 record.
        records = torch.zeros(16 * 257, 164, dtype=torch.int32)
        records[:, 0] = torch.arange(16 * 257)
        gathered = records.view(257, 16, 164).transpose(0, 1).contiguous()
        pool = SimpleNamespace(
            dtype=torch.int8,
            dsa_kv_cache_store_c8=True,
            kv_cache_dim=656,
            quant_block_size=128,
            k_buffer=[torch.empty(n, 656, dtype=torch.int8)],
            _kv_local_offset=lambda layer_id: 0,
            _pack_dsa_quant_kv_cache=MagicMock(
                return_value=gathered[1, :256].view(torch.int8)
            ),
            _scatter_cache=MagicMock(),
        )
        local = torch.zeros(272, 1, 1, dtype=torch.bfloat16)
        with (
            get_parallel().override(attn_cp_rank=1),
            patch.object(mla_npu, "get_token_to_kv_pool", return_value=pool),
            patch.object(
                mla_npu,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="prefill"),
            ),
            patch(
                "sglang.srt.layers.cp.interleave.attn_cp_interleave_gather",
                return_value=gathered.flatten(0, 1),
            ) as gather,
        ):
            self.assertTrue(
                mla_npu._save_glm_cp_int8(layer, batch, local, local, local)
            )
        pool._pack_dsa_quant_kv_cache.assert_called_once()
        self.assertEqual(pool._pack_dsa_quant_kv_cache.call_args.args[0].size(0), 256)
        self.assertEqual(gather.call_args.args[0].shape, (257, 164))
        layer.rebuild_cp_kv_cache.assert_not_called()
        _, loc, written = pool._scatter_cache.call_args.args
        torch.testing.assert_close(loc.flatten(), batch.out_cache_loc)
        torch.testing.assert_close(written.squeeze(1).view(torch.int32), records[:n])

    def _check_int8_gather(self, rank):
        batch = self._batch([32, 1], [12, 4])
        self.backend.prepare_dsa_cp_metadata(batch)
        records = torch.arange(33 * 656).view(33, 656).to(torch.int8)
        full = torch.arange(33, dtype=torch.bfloat16).view(-1, 1, 1)
        local = self.strategy.shard_hidden_states(full, batch)
        live = 3 if rank == 0 else 2
        layer = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            is_nextn=False,
            attn_mqa=SimpleNamespace(layer_id=0),
            rebuild_cp_kv_cache=MagicMock(),
        )
        pool = SimpleNamespace(
            dtype=torch.int8,
            dsa_kv_cache_store_c8=True,
            kv_cache_dim=656,
            quant_block_size=128,
            k_buffer=[torch.empty(133, 656, dtype=torch.int8)],
            _kv_local_offset=lambda layer_id: 0,
            _pack_dsa_quant_kv_cache=MagicMock(
                side_effect=lambda k, pe: records[k.flatten().long()]
            ),
            _scatter_cache=MagicMock(),
        )

        def all_gather(output, shard):
            self.assertEqual(shard.dtype, torch.int32)
            gathered = output.view(torch.int8).view(16, 3, 656)
            gathered.fill_(-1)
            gathered[0].copy_(records[[0, 32, 31]])
            for peer in range(1, 16):
                gathered[peer, :2].copy_(records[[peer, 31 - peer]])
            sent = shard.view(torch.int8)
            torch.testing.assert_close(sent[:live], gathered[rank, :live])
            gathered[rank].copy_(sent)

        group = SimpleNamespace(world_size=16, all_gather_into_tensor=all_gather)
        with (
            get_parallel().override(attn_cp_group=group),
            patch.object(mla_npu, "get_token_to_kv_pool", return_value=pool),
        ):
            layer.is_nextn = True
            self.assertFalse(
                mla_npu._save_glm_cp_int8(layer, batch, local, local, local)
            )
            layer.is_nextn = False
            batch.forward_mode = ForwardMode.MIXED
            self.assertFalse(
                mla_npu._save_glm_cp_int8(layer, batch, local, local, local)
            )
            batch.forward_mode = ForwardMode.EXTEND
            for _ in range(2):
                self.assertTrue(
                    mla_npu._save_glm_cp_int8(layer, batch, local, local, local)
                )
        self.assertEqual(pool._scatter_cache.call_count, 2)
        _, loc, written = pool._scatter_cache.call_args.args
        torch.testing.assert_close(loc.flatten(), batch.out_cache_loc)
        torch.testing.assert_close(written.squeeze(1), records)
        layer.rebuild_cp_kv_cache.assert_not_called()
        packed = pool._pack_dsa_quant_kv_cache.call_args_list
        self.assertEqual([call.args[0].shape[0] for call in packed], [live, live])


class TestAscendKPoolPrefillCP(CustomTestCase):
    def setUp(self):
        self.strategy = InterleaveCPStrategy(cp_size=2)
        self.enterContext(get_parallel().override(attn_cp_size=2, attn_cp_rank=1))
        self.enterContext(patch.object(cp_base, "_STRATEGY", self.strategy))

        # The requests extend prefixes of 6 and 14 tokens. Rank 1 gets
        # global rows 1, 3, 5, and 7 of this uneven batch.
        extend_lens = [3, 6]
        cp_metadata = self.strategy.build_metadata(9, None, extend_lens)
        pad_logical_token_to_physical(cp_metadata)
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            extend_seq_lens_cpu=extend_lens,
            extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
            positions=torch.tensor([6, 7, 8, 14, 15, 16, 17, 18, 19]),
            attn_cp_metadata=cp_metadata,
        )

    def test_indexer_reads_each_query_at_its_original_causal_boundary(self):
        """Interleaved queries cross a request boundary and an 8-token pool."""
        backend_cls = ascend_dsa_backend.AscendDSAAttnBackend
        backend = backend_cls.__new__(backend_cls)
        backend.use_dsa = True
        backend.dsa_index_kpool = 8
        page_table = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32)
        backend.forward_metadata = ascend_dsa_backend.AscendDSAForwardMetadata(
            pool_page_table=page_table,
            block_tables=page_table.clone(),
        )
        global_positions = self.batch.positions.clone()

        backend.prepare_dsa_cp_metadata(self.batch)

        metadata = backend.forward_metadata
        torch.testing.assert_close(self.batch.positions, global_positions)
        read = metadata.cp_read_metadata
        self.assertEqual(read.pool_query_ends.tolist(), [1, 2, 3, 4])
        self.assertEqual(read.pool_key_lens.tolist(), [1, 1, 2, 2])
        self.assertEqual(read.pool_tail_lens.tolist(), [0, 7, 1, 3])
        self.assertEqual(
            read.pool_page_table.tolist(), [[11, 12], [21, 22], [21, 22], [21, 22]]
        )
        self.assertEqual(metadata.pool_page_table.tolist(), [[11, 12], [21, 22]])
        self.assertEqual(metadata.actual_seq_lengths_kv.tolist(), [8, 15, 17, 19, 1, 1])

    def test_compression_writer_receives_paired_rows_in_sequence_order(self):
        """KPool groups span ranks and should contain only real key/score pairs."""
        key = torch.arange(1.0, 10.0).unsqueeze(1)
        score = key * -10
        packed = torch.cat((key, score), dim=1)

        def all_gather(output, rank_one):
            # Rank-major collective receives the even rows from rank 0.
            output[:6].copy_(torch.nn.functional.pad(packed[::2], (0, 0, 0, 1)))
            output[6:].copy_(rank_one)

        group = SimpleNamespace(world_size=2, all_gather_into_tensor=all_gather)
        with (
            get_parallel().override(attn_cp_group=group),
            patch.object(ascend_dsa_backend, "_compress_write_extend_npu") as write,
        ):
            ascend_dsa_backend._compress_write_npu(
                key=self.strategy.shard_hidden_states(key, self.batch),
                gate_score=self.strategy.shard_hidden_states(score, self.batch),
                positions=self.strategy.shard_position_ids(
                    self.batch.positions, self.batch
                ),
                forward_batch=self.batch,
                layer_id=0,
                metadata=ascend_dsa_backend.AscendDSAIndexerMetadata(
                    ascend_dsa_backend.AscendDSAForwardMetadata()
                ),
                compress_ape=torch.zeros(8, 1),
                index_kpool=8,
            )

        self.assertIsNotNone(write.call_args)
        torch.testing.assert_close(write.call_args.kwargs["key"], key)
        torch.testing.assert_close(write.call_args.kwargs["gate_score"], score)


if __name__ == "__main__":
    unittest.main()
