"""Check query normalization before RoPE in the NPU multi-stream path."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestMultiStreamQueryNorm(unittest.TestCase):
    def test_query_head_norm(self):
        # Double the low-rank input to distinguish it from the per-head norm.
        def project(tensor):
            return tensor.clone(), None

        def rotate(q, *args, **kwargs):
            # A non-identity transform also detects normalization after RoPE.
            q.add_(2)

        rows, heads, dim = 20, 2, 512
        x = torch.full((rows, heads * dim), 3, dtype=torch.bfloat16, device="npu")
        layer = SimpleNamespace(
            layer_id=0,
            alt_streams=[torch.npu.Stream(), torch.npu.Stream()],
            fuse_wqa_wkv=False,
            wq_a=project,
            wq_b=project,
            wkv=project,
            q_norm=lambda t: t * 2,
            kv_norm=lambda t: t,
            n_local_heads=heads,
            head_dim=dim,
            qk_nope_head_dim=448,
            q_rms_norm_ones=x.new_ones((dim,)),
            eps=1e-6,
            _get_npu_rope_position_cache=lambda *args, **kwargs: (None, None),
            indexer=None,
            compressor=None,
        )
        backend = SimpleNamespace(store_cache=lambda **kwargs: None)
        with patch.object(
            deepseek_v4.Dsv4NpuRoPE, "apply_rotary_mul_inplace", new=rotate
        ):
            for enabled, use_buffer in product((False, True), repeat=2):
                with self.subTest(q_head_norm=enabled, use_buffer=use_buffer):
                    layer.q_head_norm = enabled
                    before_rope = 1.0 if enabled else 6.0
                    reference = x.new_full((rows, heads, dim), before_rope + 2)
                    output = torch.empty_like(reference) if use_buffer else None
                    query = deepseek_v4.MQALayer._forward_prepare_multi_stream_npu(
                        layer, x, None, None, backend, q_out=output
                    )
                    torch.testing.assert_close(query, reference)
                    if use_buffer:
                        torch.testing.assert_close(output, reference)


if __name__ == "__main__":
    unittest.main()
