"""A3 DSpark MC2 capacity, dispatch and replay-buffer regression tests."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt import runtime_context as ctx
from sglang.srt.layers.moe.token_dispatcher import ascend_ops
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=12, suite="extra-a-test-npu")


class TestDraftMC2(unittest.TestCase):
    def setUp(self):
        self.d = object.__new__(ascend_ops.AscendOpsDispatcher)
        self.d.moe_ascend_ops_config = NS(decode="low_latency")
        self.d._pad_buffers = {}
        self.d.ep_size = 16
        self.d._dispatch_mc2 = Mock(return_value=0)
        self.env = patch.object(
            ascend_ops.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
            "get",
            return_value=252,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def configure(self, width=6, dp=16, requests=672, sizes=(1, 24, 42)):
        with (
            patch.object(
                ascend_ops, "get_parallel", return_value=NS(tp_size=16, num_dp_ranks=dp)
            ),
            patch.object(
                ascend_ops,
                "get_schedule",
                return_value=NS(max_running_requests=requests),
            ),
            patch.object(
                ctx, "get_spec", return_value=NS(speculative_num_draft_tokens=width)
            ),
            patch.object(
                ctx, "get_exec", return_value=NS(graph=NS(cuda_graph_bs_decode=sizes))
            ),
        ):
            return self.d.configure_a3_dspark_mc2()

    def test_unset_capacity_preserves_the_dispatcher(self):
        with patch.object(
            ascend_ops.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
            "get",
            return_value=None,
        ):
            self.assertIsNone(self.configure())
            self.assertIsNone(self.d._a3_draft_rows)

    def test_capacity_guards(self):
        for kw in (
            dict(width=1),
            dict(width=5),
            dict(dp=8),
            dict(sizes=None),
            dict(sizes=[1, 43]),
            dict(requests=640),
            dict(requests=None),
        ):
            with self.subTest(kw=kw):
                self.assertIsNone(self.configure(**kw))
        self.d.moe_ascend_ops_config.decode = "fused_op"
        self.assertIsNone(self.configure())
        self.assertIsNone(self.d._a3_draft_rows)

    def test_uniform_ep_capacity(self):
        self.d._dispatch_low_latency(torch.empty(210, 8), None, None)
        self.assertEqual(self.d._dispatch_mc2.call_args.kwargs["padded_bs"], 252)
        self.assertEqual(self.configure(), 210)
        for num in (210, 5, 160, 205, 210):
            self.d._dispatch_low_latency(torch.empty(num, 8), None, None)
            self.assertEqual(self.d._dispatch_mc2.call_args.kwargs["padded_bs"], 210)
        with self.assertRaises(ValueError):
            self.d._dispatch_low_latency(torch.empty(211, 8), None, None)

    def test_padded_small_replay_after_larger_capture(self):
        self.assertEqual(self.configure(), 210)

        def pad(n):
            return self.d._pad_batch(
                torch.ones(n, 8),
                torch.ones(n, 3, dtype=torch.int32),
                torch.ones(n, 3),
                n,
                210,
            )

        small = pad(5)
        large = pad(205)
        for values, live in ((small, 5), (large, 205)):
            for t in values:
                self.assertTrue(t[:live].all().item())
                self.assertFalse(t[live:].any().item())
        self.assertEqual(small[0].data_ptr(), pad(5)[0].data_ptr())
        self.assertNotEqual(small[0].data_ptr(), large[0].data_ptr())

    def test_routing_inputs_unchanged(self):
        self.assertEqual(self.configure(), 210)
        for rows in (5, 85, 205):
            with self.subTest(rows=rows):
                x = torch.arange(rows * 8).view(rows, 8).bfloat16()
                ids = torch.arange(rows * 3, dtype=torch.int32).view(rows, 3) % 128
                w = torch.arange(rows * 3).view(rows, 3).float() / 7.0
                px, pid, pw, mask = self.d._pad_batch(x, ids, w, rows, 210)
                self.assertTrue(torch.equal(x, px[mask]))
                self.assertTrue(torch.equal(ids, pid[mask]))
                self.assertTrue(torch.equal(w, pw[mask]))
                self.assertFalse(bool(pw[~mask].any()))

    def test_other_dispatchers_keep_reference_buffers(self):
        self.assertIsNone(self.d._a3_draft_rows)
        for rows in (210, 10):
            self.d._pad_batch(
                torch.ones(rows, 8),
                torch.ones(rows, 3, dtype=torch.int32),
                torch.ones(rows, 3),
                rows,
                252,
            )
        self.assertEqual(list(self.d._pad_buffers), [(252, 8, 3)])


if __name__ == "__main__":
    unittest.main()
