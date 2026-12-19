"""CPU checks for GLM-5.3 FlashKDA slot reuse. No Ascend SDK is needed."""

import runpy
import sys
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.dcp import get_mla_dcp_backend
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load_kernel():
    # Isolate the hardware-only imports without installing a mocked backend
    # in sys.modules. The forward context and hybrid backend lookup are real.
    spec = find_spec("sglang.srt.hardware_backend.npu.attention.ascend_kda_backend")
    stubs = {
        "sgl_kernel_npu.operators.attention.kda": Mock(),
        "sgl_kernel_npu.operators.mamba": Mock(),
        "sglang.kernels.ops.attention.fla.l2norm": Mock(),
        "sglang.srt.layers.attention.linear.kda_backend": Mock(KDAAttnBackend=object),
        "sglang.srt.layers.radix_linear_attention": Mock(),
        "sglang.srt.model_executor.forward_batch_info": Mock(),
    }
    with patch.dict(sys.modules, stubs):
        return runpy.run_path(spec.origin)["_AscendKDAExtendKernel"]


Kernel = _load_kernel()


class TestFlashKDASlots(unittest.TestCase):
    def setUp(self):
        self.dsa = SimpleNamespace(
            is_draft_worker=False, forward_metadata=SimpleNamespace(zs_cp64=True)
        )
        self.ctx = ForwardContext(SimpleNamespace(full_attn_backend=self.dsa))
        self.assertIs(get_mla_dcp_backend(self.ctx.attn_backend), self.dsa)
        self.lengths = [12288, 13312, 13312, 2048]
        self.query = torch.tensor([0, 12288, 25600, 38912, 40960], dtype=torch.int32)
        self.ids = torch.tensor([2, -1, 5, 1], dtype=torch.int32)
        self.metadata = SimpleNamespace(
            query_start_loc=self.query, ascend_flash_kda_plans={}
        )
        self.q = torch.empty((), dtype=torch.bfloat16).expand(1, 40960, 8, 128)
        self.layer = 0
        self.rebuilds = 0
        self.last_source = None
        scatter = Kernel.extend.__globals__["scatter_final_ssm_state"]

        def observe_scatter(pool, final, source):
            if source is not self.last_source:
                self.rebuilds += 1
                self.last_source = source
            scatter(pool, final, source)

        self.enterContext(
            patch.dict(
                Kernel.extend.__globals__, {"scatter_final_ssm_state": observe_scatter}
            )
        )
        self.enterContext(
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: False),
                create=True,
            )
        )
        self.kernel = self._kernel(True)

    def _kernel(self, enabled):
        with (
            envs.SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS.override(enabled),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.attention.kda": Mock()}),
        ):
            kernel = Kernel(use_flash_kda=True)
        kernel._flash_forward = self._flash
        return kernel

    def _flash(self, *args, initial_state, **kwargs):
        self.assertTrue(torch.equal(initial_state, self.before[self.ids.clamp_min(0)]))
        return self.q, initial_state + 7, None

    def _plan(self):
        batch = SimpleNamespace(
            extend_seq_lens_cpu=self.lengths,
            forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
            tbo_parent_token_range=None,
        )
        return self.kernel._select_flash_plan(
            self.q, self.q, self.q, None, batch, self.metadata
        )

    def _step(self):
        self.layer += 1
        values = torch.arange(7, dtype=torch.float32) + 100 * self.layer
        self.before = values[:, None, None, None].expand(7, 8, 128, 128)
        pool = self.before.clone()
        self.kernel.extend(
            self.q,
            self.q,
            self.q,
            self.q,
            self.q,
            A_log=None,
            dt_bias=None,
            ssm_states=pool,
            cache_indices=self.ids,
            query_start_loc=self.query,
            flash_plan=self._plan(),
        )
        values[self.ids[self.ids >= 0]] += 7
        self.assertTrue(torch.equal(pool, self.before))
        return self.rebuilds

    def test_three_layers_per_map_and_new_forward(self):
        with forward_context(self.ctx):
            self.assertEqual([self._step() for _ in range(4)], [1, 1, 1, 2])
            self.metadata.ascend_flash_kda_plans = {}
            self.assertEqual(self._step(), 3)

    def test_changed_indices_and_inference_tensor(self):
        with forward_context(self.ctx):
            self.assertEqual(self._step(), 1)
            self.ids.copy_(torch.tensor([1, 4, -1, 3]))
            self.assertEqual(self._step(), 2)
            with torch.inference_mode():
                self.ids = self.ids.clone()
                self.assertEqual([self._step(), self._step()], [3, 3])

    def test_invalid_lengths_and_capture_do_not_select_flash(self):
        self.lengths = [0, 25600, 13312, 2048]
        self.assertIsNone(self._plan())
        self.metadata.ascend_flash_kda_plans = {}
        self.lengths = [12288, 13312, 13312, 2048]
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            self.assertIsNone(self._plan())
        self.assertIsNotNone(self._plan())

    def test_fallbacks(self):
        with envs.SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS.override(True):
            self.assertFalse(Kernel(use_flash_kda=False).reuse_slots)
        self.assertEqual(self._step(), 1)  # no forward context
        with forward_context(self.ctx):
            self.kernel = self._kernel(False)
            self.assertEqual([self._step(), self._step()], [2, 3])
            self.kernel = self._kernel(True)
            self.dsa.is_draft_worker = True
            self.assertEqual([self._step(), self._step()], [4, 5])
            self.dsa.is_draft_worker = False
            self.dsa.forward_metadata.zs_cp64 = False
            self.assertEqual([self._step(), self._step()], [6, 7])
            self.dsa.forward_metadata.zs_cp64 = True
            self.lengths = None
            self.assertEqual([self._step(), self._step()], [8, 9])


if __name__ == "__main__":
    unittest.main()
