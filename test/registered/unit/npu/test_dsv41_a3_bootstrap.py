"""Verify the A3 first online placement without loading model weights."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.hardware_backend.npu.moe import a3_eplb_bootstrap as b
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


class TestA3Placement(unittest.TestCase):
    def test_global_load_window(self):
        history = b.torch.zeros((80, 2, 3), dtype=b.torch.int32)
        history[:11, :, 1] = 19
        history[11:30, :, 1] = 81
        history[30:45, 1, 0] = 20
        original = history.clone()
        self.assertIsNone(b.loaded_history(history, 80, may_defer=True))
        self.assertIs(b.loaded_history(history, 80, may_defer=False), history)
        self.assertTrue(history.equal(original))
        history[45, :, 0] = 80
        selected = b.loaded_history(history, 80, may_defer=True)
        self.assertTrue(selected.equal(history[30:46]))
        self.assertTrue(b.loaded_history(history, 80, may_defer=False).equal(selected))

    def test_deferred_first_window_and_regular_cadence(self):
        mgr = EPLBManager.__new__(EPLBManager)
        mgr._rebalance_num_iterations = 800
        mgr._bootstrap_pending = True
        calls = []

        def run(*, bootstrap=False):
            calls.append(bootstrap)
            mgr._bootstrap_pending = len(calls) < 3
            return ()

        with patch.object(mgr, "rebalance", side_effect=run):
            graph = mgr._entrypoint()
            for _ in range(192):
                next(graph)
            self.assertEqual(calls, [True, True])
            next(graph)
            self.assertEqual(calls, [True, True, True])
            for _ in range(800):
                next(graph)
            self.assertEqual(calls, [True, True, True, False])

    def test_shards_are_identical_to_full_placement(self):
        rng = np.random.default_rng(33)
        for steps, layers, experts, slots, ranks in (
            (16, 3, 15, 20, 4),
            (113, 11, 37, 48, 8),
            (105, 9, 384, 448, 16),
        ):
            history = rng.integers(0, 700, size=(steps, layers, experts))
            history[:2] = 0
            history[4, ::ranks] = 0
            history[:, -1] = 0
            old = np.tile(np.arange(slots) % experts, (layers, 1))
            reference = b._place(old, history, ranks)
            joined = np.zeros_like(reference)
            for rank in range(ranks):
                owned = slice(rank, None, ranks)
                joined[owned] = b._place(old, history, ranks, owned_layers=owned)
            np.testing.assert_array_equal(joined, reference)
            np.testing.assert_array_equal(joined[-1], old[-1])

    def test_bounded_history_preserves_peaks(self):
        samples = np.zeros((800, 2, 3), np.float32)
        samples[:, 0] = 9
        samples[-1, 1, 0] = 80
        samples[0, 1, 2] = 54
        reduced = b._coarsen(samples)
        self.assertEqual(reduced.shape, (96, 2, 3))
        np.testing.assert_array_equal(reduced[:, 0], 9)
        self.assertAlmostEqual(reduced[-1, 1, 0], 80 / 3, places=5)
        self.assertAlmostEqual(reduced[0, 1, 2], 54 / np.sqrt(8), places=5)
        self.assertIs(b._coarsen(reduced), reduced)

    def test_mapping_is_lossless(self):
        rng = np.random.default_rng(123)
        for ranks, experts, slots in ((4, 16, 16), (4, 15, 24), (16, 384, 448)):
            old = np.tile(np.arange(slots) % experts, (4, 1))
            history = rng.integers(0, 123, size=(64, 4, experts))
            history[:10] = 0
            history[:, 1] = 0
            history[:, 0, -1] *= 300
            new = b._place(old, history, ranks)
            inv = b._inverse(new, experts)
            self.assertTrue((new[1] == old[1]).all())
            self.assertTrue((inv[:, :, 0] >= 0).all())
            if slots > experts:
                self.assertGreater((new[0] == experts - 1).sum(), 1)
            for layer in range(4):
                logical, replica = np.nonzero(inv[layer] >= 0)
                physical = inv[layer, logical, replica]
                np.testing.assert_array_equal(new[layer, physical], logical)
                np.testing.assert_array_equal(np.sort(physical), np.arange(slots))
            np.testing.assert_array_equal(b._place(old, history * 0, ranks), old)

    def test_preserve_per_rank_multiset(self):
        old = np.array([[0, 0, 1, 1, 2, 3, 4, 4]])
        want = np.array([[1, 0, 1, 1, 4, 2, 3, 2]])
        result = b._retain_local(old, want, 2)
        np.testing.assert_array_equal(
            np.sort(result.reshape(2, 4), 1), np.sort(want.reshape(2, 4), 1)
        )
        self.assertEqual(np.count_nonzero(result != old), 2)

    def test_time_varying_peaks(self):
        samples = np.array([[[9, 8, 1]], [[1, 1, 7]]], dtype=np.float32)
        # Reducing 9 to 4.5 still leaves 8. Replicating the other step's
        # peak of 7 saves 3.5 and is preferred despite a smaller total.
        jobs, counts = b._replicate(samples, 4)
        self.assertEqual(jobs[0, -1], 2)
        np.testing.assert_array_equal(counts, [[1, 1, 2]])

    def test_scope(self):
        moe = NS(
            moe_a2a_backend="ascend_ops",
            ep_dispatch_algorithm="dynamic",
            eplb_algorithm="auto",
        )
        par = NS(nnodes=1, ep_size=16, tp_size=16)
        model = NS(hf_text_config=NS(model_type="deepseek_v41"))
        with (
            patch.object(b.torch.distributed, "get_world_size", return_value=16),
            patch.object(utils, "is_npu_arch22", return_value=True),
            patch.object(utils, "is_ascend_910c", return_value=True) as a3,
        ):
            self.assertTrue(b.enabled(model, moe, par))
            self.assertFalse(b.enabled(NS(), moe, par))
            a3.return_value = False
            self.assertFalse(b.enabled(model, moe, par))
            a3.return_value = True
            par.nnodes = 2
            self.assertFalse(b.enabled(model, moe, par))
            par.nnodes = 1
            moe.elastic_ep_backend = "elastic"
            self.assertFalse(b.enabled(model, moe, par))
            moe.elastic_ep_backend = None
            moe.ep_dispatch_algorithm = "static"
            self.assertFalse(b.enabled(model, moe, par))

    def test_only_first_cycle_is_shortened(self):
        mgr = EPLBManager.__new__(EPLBManager)
        mgr._rebalance_num_iterations = 800
        for enabled in (False, True):
            mgr._bootstrap_pending = enabled
            first = 65 if enabled else 801
            with patch.object(mgr, "rebalance", return_value=()) as rebalance:
                gen = mgr._entrypoint()
                for _ in range(first - 1):
                    next(gen)
                rebalance.assert_not_called()
                next(gen)
                if enabled:
                    rebalance.assert_called_once_with(bootstrap=True)
                else:
                    rebalance.assert_called_once_with()
                rebalance.reset_mock()
                for _ in range(800):
                    next(gen)
                rebalance.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
