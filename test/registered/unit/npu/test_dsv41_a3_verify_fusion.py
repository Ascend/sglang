"""Compare the two optional DSpark fusions with the ordinary A3 paths."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.layers.engram import EngramHasher, compute_hash_multipliers
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=65, suite="extra-a-test-npu")


def executor(width, sync=False, model="deepseek_v41"):
    cfg = NS(hf_text_config=NS(model_type=model))
    return TargetVerifyExecutor(
        target_worker=NS(model_runner=NS(model_config=cfg)),
        gamma=width - 1,
        verify_num_draft_tokens=width,
        model_runner=None,
        tp_sync=NS(enabled=lambda site: sync, sync=lambda *args: None),
    )


class TestA3VerifyFusion(unittest.TestCase):
    def test_scope(self):
        with (
            patch.object(
                envs.SGLANG_OPT_DSV41_A3_VERIFY_FUSION, "get", return_value=True
            ),
            patch.object(
                envs.SGLANG_DSPARK_FUSED_ACCEPT_TAIL, "get", return_value=True
            ),
        ):
            self.assertFalse(executor(6, sync=True)._a3_greedy_tail)
            self.assertFalse(executor(6, model="deepseek_v4")._a3_greedy_tail)
            with patch.object(utils, "is_ascend_910c", return_value=False):
                self.assertFalse(executor(6)._a3_greedy_tail)

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_greedy(self):
        from sglang.srt.hardware_backend.npu.dsv4 import a3_verify_fusion as fusion

        for bs, width in ((17, 7), (21, 6), (9, 5), (1, 4), (5, 8)):
            with (
                patch.object(
                    envs.SGLANG_OPT_DSV41_A3_VERIFY_FUSION, "get", return_value=True
                ),
                patch.object(
                    envs.SGLANG_DSPARK_FUSED_ACCEPT_TAIL, "get", return_value=True
                ),
            ):
                runner = executor(width)
            self.assertTrue(runner._a3_greedy_tail)
            ids = torch.randint(1, 254, (bs, width))
            winners = ids.roll(-1, 1)
            for row in range(bs):
                winners[row, row % width] = 255
            scores = torch.zeros(bs * width, 256).scatter_(1, winners.reshape(-1, 1), 1)
            candidates = ids.npu()
            for dtype in (torch.int32, torch.int64):
                args = dict(
                    folded_accept=False,
                    bs=bs,
                    verify_ids_2d=candidates,
                    target_logits=scores.npu(),
                    draft_block=NS(greedy_mask=None),
                    sampling_info=None,
                    draft_input=None,
                    layout=None,
                    prefix_lens=torch.randint(10, 70000, (bs,), dtype=dtype).npu(),
                    draft_tokens=candidates[:, 1:].contiguous(),
                )
                with patch.object(runner, "_a3_greedy_tail", False):
                    ref = runner.accept_and_finalize(**args)
                with patch.object(
                    fusion, "greedy_verify", wraps=fusion.greedy_verify
                ) as fn:
                    got = runner.accept_and_finalize(**args)
                    fn.assert_called_once()
                for key in got.__struct_fields__:
                    x, y = getattr(ref, key), getattr(got, key)
                    self.assertEqual(x.dtype, y.dtype, key)
                    self.assertTrue(torch.equal(x.cpu(), y.cpu()), key)

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_verify_hash_replay(self):
        from sglang.srt.hardware_backend.npu.dsv4.a3_verify_fusion import hash_verify

        h = EngramHasher.__new__(EngramHasher)
        torch.nn.Module.__init__(h)
        h.max_ngram_size = 4
        h._a3_verify_hash = True
        h.pad_id = 19
        h.token_map = torch.randint(0, 124000, (129280,)).npu()
        h.multipliers = compute_hash_multipliers((2, 18), 4, 124000).npu()
        h.primes = torch.arange(51100001, 51100097, 2).reshape(2, 3, 8).npu()
        h.offsets = torch.arange(24).repeat(2, 1).npu() * 51101000
        for b, w, image in ((21, 6, 129070), (17, 7, None), (1, 4, 111)):
            h.image_token_id = image
            h.init_history(b + 2, "npu")
            ids = torch.randint(0, 129280, (b * w,)).npu()
            pos = torch.arange(b * w).npu()
            slots = torch.randperm(b + 1)[:b].npu()
            batch = NS(
                positions=pos,
                req_pool_indices=slots,
                forward_mode=ForwardMode.TARGET_VERIFY,
                ragged_verify_layout=None,
                spec_info=NS(draft_token_num=w),
            )
            self.assertIsNotNone(hash_verify(h, ids, pos, slots, w, 1000000))
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                out = h(ids, batch)
            for _ in range(5):
                h.history.random_(0, 129280)
                ids.random_(0, 129280)
                if image is not None:
                    ids[2] = image
                    ids[-1] = 1 << 43
                    h.history[1, 1] = 1000000
                before = h.history.clone()
                with patch.object(h, "_a3_verify_hash", False):
                    expected = h(ids, batch)
                graph.replay()
                torch.npu.synchronize()
                self.assertTrue(torch.equal(expected.cpu(), out.cpu()))
                self.assertTrue(torch.equal(before, h.history))


if __name__ == "__main__":
    unittest.main()
