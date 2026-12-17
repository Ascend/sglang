"""CPU regressions for A3 opt-ins at shared controller and graph boundaries."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils
from sglang.srt.managers import data_parallel_controller as dp
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as runner
from sglang.srt.model_executor.runner.early_verify_metadata import EarlyVerifyMetadata
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestA3ControllerSelection(unittest.TestCase):
    def test_inflight_and_feedback_are_scoped(self):
        from sglang.srt.arg_groups import model_override_base
        from sglang.srt.hardware_backend.npu.dsv4.a3_request_budget import (
            FeedbackRequestBudget,
            InflightRequestBudget,
            LocalDispatchTimeStats,
        )

        def controller(method=dp.LoadBalanceMethod.TOTAL_REQUESTS):
            ctrl = dp.DataParallelController.__new__(dp.DataParallelController)
            ctrl.load_balance_method = method
            ctrl._init_request_budget(object(), parallel)
            return ctrl

        def standard(method=dp.LoadBalanceMethod.TOTAL_REQUESTS):
            ctrl = controller(method)
            self.assertIs(type(ctrl.dp_budget), dp.DPBudget)
            self.assertIsNone(ctrl._a3_feedback_budget)
            self.assertIs(ctrl._dispatch_time_stats, dp.DPControllerReqTimeStats)

        parallel = NS(num_dp_ranks=4, nnodes=1, pp_size=1, attn_dp_enabled=True)
        moe = NS(elastic_ep_backend=None)
        hf = NS(model_type="deepseek_v41")
        disagg = NS(disaggregation_mode="null")
        with (
            envs.SGLANG_OPT_DSV41_A3_DP_INFLIGHT.override(True),
            envs.SGLANG_OPT_DSV41_A3_DP_FEEDBACK.override(True),
            patch.object(dp, "is_npu", return_value=False) as npu,
            patch.object(dp, "get_exec", return_value=NS(moe=moe)),
            patch.object(dp, "get_disagg", return_value=disagg),
            patch.object(utils, "is_ascend_910c", return_value=False) as a3,
            patch.object(utils, "is_npu_arch22", return_value=True) as arch22,
            patch.object(
                model_override_base,
                "model_config_of",
                return_value=NS(hf_text_config=hf),
            ) as config,
        ):
            standard()
            a3.assert_not_called()
            npu.return_value = True
            standard()
            config.assert_not_called()
            a3.return_value = True
            arch22.return_value = False
            standard()
            arch22.return_value = True
            for model in ("qwen3_moe", "deepseek_v3", "deepseek_v4", None):
                with self.subTest(model=model), patch.object(hf, "model_type", model):
                    standard()
            with envs.SGLANG_OPT_DSV41_A3_DP_INFLIGHT.override(False):
                standard()
            with patch.object(parallel, "nnodes", 2):
                standard()
            with patch.object(moe, "elastic_ep_backend", "elastic"):
                standard()
            with patch.object(parallel, "attn_dp_enabled", False):
                standard()
            standard(dp.LoadBalanceMethod.TOTAL_TOKENS)
            with envs.SGLANG_OPT_DSV41_A3_DP_FEEDBACK.override(False):
                self.assertIs(type(controller().dp_budget), InflightRequestBudget)
            with patch.object(disagg, "disaggregation_mode", "decode"):
                self.assertIs(type(controller().dp_budget), InflightRequestBudget)
            ctrl = controller()
            self.assertIs(type(ctrl.dp_budget), FeedbackRequestBudget)
            self.assertIs(ctrl.dp_budget, ctrl._a3_feedback_budget)
            self.assertIs(ctrl._dispatch_time_stats, LocalDispatchTimeStats)


class TestEarlyMetadataIsolation(unittest.TestCase):
    def test_cuda_stream_and_event_stay_on_cuda(self):
        with (
            patch.object(torch.cuda, "Stream") as stream,
            patch.object(torch.cuda, "Event") as event,
            patch.object(torch.cuda, "current_stream") as current,
            patch.object(torch, "npu", create=True) as npu,
        ):
            early = EarlyVerifyMetadata(device="cuda:1", log_every=100)
            early._staged = object()
            early.discard()
            stream.assert_called_once_with(device="cuda:1")
            event.assert_called_once_with()
            current.assert_called_once_with()
            current.return_value.wait_event.assert_called_once_with(event.return_value)
            self.assertFalse(npu.mock_calls)

    def test_cuda_and_cpu_keep_their_own_eligibility(self):
        graph = runner.DecodeCudaGraphRunner.__new__(runner.DecodeCudaGraphRunner)
        graph.capture_forward_mode = ForwardMode.TARGET_VERIFY
        graph.model_runner = NS(
            device="cuda",
            is_draft_worker=False,
            spec_algorithm=NS(is_dspark=lambda: True),
        )
        graph.attn_backend = NS(
            _a3_graph_metadata=True, glue_target_verify_metadata=Mock()
        )
        graph.ragged_verify_mode = graph.enable_two_batch_overlap = False
        graph.require_gathered_buffer = False
        parallel = NS(attn_dp_enabled=False)
        with (
            envs.SGLANG_OPT_DSV41_TARGET_METADATA_EARLY.override(True),
            envs.SGLANG_OPT_DSV41_A3_METADATA_GRAPH.override(True),
            patch.object(runner, "get_parallel", return_value=parallel),
        ):
            self.assertTrue(graph._wants_early_verify_metadata())
            with patch.object(graph, "require_gathered_buffer", True):
                self.assertFalse(graph._wants_early_verify_metadata())
            with patch.object(parallel, "attn_dp_enabled", True):
                self.assertFalse(graph._wants_early_verify_metadata())
            graph.model_runner.device = "cpu"
            self.assertFalse(graph._wants_early_verify_metadata())
            graph.attn_backend.glue_target_verify_metadata.assert_not_called()


if __name__ == "__main__":
    unittest.main()
