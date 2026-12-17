"""A3 verify metadata must match the existing path for every integer field."""

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.srt.hardware_backend.npu import utils
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")


@unittest.skipUnless(utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3")
class TestA3VerifyPages(unittest.TestCase):
    def test_draft(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
            DeepseekV4AscendAttnBackend as B,
        )

        lens = torch.tensor([0, 1, 64, 127, 128, 129, 16386, 65541], device="npu")
        valid = torch.tensor([0, 2, 18, 30, 0, 104, 16400, 64000], device="npu")
        indices = torch.arange(len(lens), device="npu")
        for lower in (None, valid):
            backend = NS(
                _dsv4_sliding_window_size=128, token_to_kv_pool=NS(swa_valid_from=lower)
            )
            for block in (1, 5, 6, 7, 16, 23):
                kw = dict(seq_lens=lens, block_size=block, req_pool_indices=indices)
                backend._a3_fast_verify = False
                ref = B._build_dspark_sparse_metadata(backend, **kw)
                backend._a3_fast_verify = True
                actual = B._build_dspark_sparse_metadata(backend, **kw)
                for x, y in zip(ref, actual):
                    self.assertTrue(torch.equal(x.cpu(), y.cpu()))

    def test_plan(self):
        from sglang.srt.hardware_backend.npu.attention.dsv41_a3_paged_indexer import (
            build_a3_candidate_page_plan as build,
        )
        from sglang.srt.hardware_backend.npu.dsv4.a3_verify_pages import (
            try_compact_pages as compact,
        )

        blocks = torch.arange(2048, dtype=torch.int32).repeat(7, 1, 1)
        blocks[:, :, ::9] = -1
        blocks[0, :, 1] = 80000
        blocks = blocks.npu()
        starts = torch.tensor([0, 1, 3, 3, 6], dtype=torch.int32, device="npu")
        lens = torch.tensor([0, 37, 5, 65536], dtype=torch.int32, device="npu")
        table = torch.arange(1100, dtype=torch.int32).repeat(4, 1)
        table[:, 0] = -1
        table[:, 1] = 4095
        table[:, 2] = 4096
        args = (blocks, starts, lens, table.npu()[:, :1092])
        self.assertIsNone(compact(*args, 4097))
        a = build(*args, 4096)
        b = compact(*args, 4096)
        self.assertIsNotNone(b)
        for x, y in zip(a[1:], b[1:]):
            self.assertTrue(torch.equal(x.cpu(), y.cpu()))

    def test_filter(self):
        from sglang.srt.hardware_backend.npu.dsv4.a3_verify_pages import (
            try_unpack_selected,
        )

        ids = torch.arange(1024, dtype=torch.int32).repeat(5, 1)
        ids[1, ::2] = -1
        ids[2, :] = 32
        ids[3] = ids[3].flip(0)
        used = torch.tensor([1024, 256, 100, 777, 0], dtype=torch.int32)
        logical = torch.arange(2048, dtype=torch.int32).flip(0).repeat(5, 1)
        expected = torch.full((5, 512), -1, dtype=torch.int32)
        for ix, (row, limit) in enumerate(zip(ids, used)):
            token = row[(row >= 0) & (row < limit) & ((row & 1) == 0)][:512] >> 1
            expected[ix, : token.numel()] = logical[ix, token.long() >> 3] * 8 + (
                token & 7
            )
        output = try_unpack_selected(ids.npu(), used.npu(), logical.npu())
        self.assertIsNotNone(output)
        self.assertTrue(torch.equal(output.cpu(), expected))


if __name__ == "__main__":
    unittest.main()
