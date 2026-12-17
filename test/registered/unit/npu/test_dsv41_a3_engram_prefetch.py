"""A3 verify lookups must follow fresh ids in both eager and captured execution."""

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.dsv4.a3_engram_prefetch import (
    start_prefetch,
    take_rows,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=45, suite="extra-a-test-npu")


def make_batch():
    return NS(
        forward_mode=ForwardMode.TARGET_VERIFY,
        ragged_verify_layout=None,
        engram_staged_rows=None,
    )


class TestEngramPrefetch(unittest.TestCase):
    def test_no_stream_or_host(self):
        self.assertIsNone(start_prefetch(NS(), torch.arange(3), make_batch()))
        self.assertIsNone(
            start_prefetch(
                NS(_a3_engram_stream=object()), torch.arange(3), make_batch()
            )
        )

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_preflight(self):
        ids = torch.arange(10).npu()
        batch = make_batch()
        model = NS(
            _a3_engram_stream=torch.npu.Stream(),
            engram_hasher=NS(_a3_verify_hash=True),
            pp_group=NS(world_size=1),
            start_layer=0,
            end_layer=15,
            engram_layout=NS(layer_ids=(1, 14)),
            layers={
                1: NS(engram=NS(embed=NS(_offload_backend=NS(_mapped_bases=ids)))),
                14: NS(engram=NS(embed=NS(_offload_backend=None))),
            },
        )
        # No lookup may be queued if even the final table is not mapped.
        self.assertIsNone(start_prefetch(model, ids, batch))
        model.layers[14] = model.layers[1]
        for attr, value in [
            ("forward_mode", ForwardMode.DECODE),
            ("forward_mode", ForwardMode.EXTEND),
            ("engram_staged_rows", []),
            ("ragged_verify_layout", object()),
        ]:
            b = make_batch()
            setattr(b, attr, value)
            self.assertIsNone(start_prefetch(model, ids, b))
        self.assertIsNone(start_prefetch(model, ids[:0], batch))
        model.pp_group.world_size = 2
        self.assertIsNone(start_prefetch(model, ids, batch))

    @unittest.skipUnless(
        utils.is_npu_arch22() and utils.is_ascend_910c(), "requires A3"
    )
    def test_two_tables_across_replays(self):
        from sglang.kernels.ops.embeddings.engram_mapped_gather import (
            mapped_engram_gather,
        )

        tables = []
        layers = {}
        rows = 4096

        class Hasher:
            _a3_verify_hash = True

            def __call__(self, ids, batch):
                return ids.view(-1, 2, 24)

        for idx, layer_id in enumerate((1, 14)):
            table = torch.randint(0, 256, (rows, 264), dtype=torch.uint8)
            table[:, 256:] = 121
            tables.append(table.npu())
            base = torch.tensor([tables[-1].data_ptr()], dtype=torch.int64).npu()

            def lookup(ids, batch, cp, addresses=base):
                return mapped_engram_gather(addresses, ids, rows, rows, 256, 32, False)

            layers[layer_id] = NS(
                layer_hash_index=idx,
                embed=NS(_offload_backend=NS(_mapped_bases=base)),
                embed_rows=lookup,
                wkv=lambda x: (x, None),
            )
        model = NS(
            _a3_engram_stream=torch.npu.Stream(),
            engram_hasher=Hasher(),
            pp_group=NS(world_size=1),
            start_layer=0,
            end_layer=15,
            engram_layout=NS(layer_ids=(1, 14)),
            layers={i: NS(engram=v) for i, v in layers.items()},
        )
        batch = make_batch()
        for n in (120, 115, 5):
            ids = torch.randint(0, rows, (n * 48,)).npu()

            def run():
                _, pending = start_prefetch(model, ids, batch)
                values = [take_rows(pending, i).reshape(n, -1).clone() for i in layers]
                self.assertFalse(pending)
                return values

            def check(out):
                for mod, v in zip(layers.values(), out):
                    q = ids.view(n, 2, 24)[:, mod.layer_hash_index]
                    ref = mod.embed_rows(q, batch, False).reshape(n, -1)
                    self.assertTrue(torch.equal(v, ref))

            check(run())
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                out = run()
            for _ in range(4):
                ids.random_(0, rows)
                graph.replay()
                torch.npu.synchronize()
                check(out)


if __name__ == "__main__":
    unittest.main()
