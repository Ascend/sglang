"""Unit tests for NPU DSV4.1 verify metadata prep, glue graph, and deferred draft KV."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.attention import ascend_dsv4_backend as backend_mod
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
    RaggedVerifyMode,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import metadata_glue_graph as glue_mod
from sglang.srt.model_executor.runner.metadata_glue_graph import MetadataGlueGraph
from sglang.srt.speculative.dspark_components import (
    dspark_deferred_draft_kv as dkv_mod,
)
from sglang.srt.speculative.dspark_components.dspark_deferred_draft_kv import (
    DeferredDraftKVStore,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def _make_stub_backend(*, is_draft: bool = False):
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_is_v41_model = True
    backend._is_dspark_algorithm = True
    backend._is_dspark_draft_worker = is_draft
    backend.needs_cpu_seq_lens = False
    backend.request_window = None
    backend._dsv41_a3_paged_indexer = False
    backend.page_size = 4
    backend.speculative_num_draft_tokens = 8
    backend.speculative_step_id = 0
    backend.is_hybrid_swa = True
    backend.full_to_swa_index_mapping = torch.arange(64, dtype=torch.int32) * 2
    backend.req_to_token = torch.arange(2 * 32, dtype=torch.int32).view(2, 32)
    backend._window_in_graph = True
    backend.request_window_controller = None
    backend._dsv4_has_low_ratio = False
    return backend


class TestNpuDsv41VerifyMetadataGlue(unittest.TestCase):
    def test_glue_metadata_gates_arch35_vs_arch22(self):
        target_backend = _make_stub_backend(is_draft=False)
        draft_backend = _make_stub_backend(is_draft=True)
        parallel = SimpleNamespace(attn_cp_size=1)

        with (
            patch.object(backend_mod, "get_parallel", return_value=parallel),
            patch.object(
                backend_mod,
                "read_ragged_verify_mode",
                return_value=RaggedVerifyMode.STATIC,
            ),
            patch.object(backend_mod, "is_npu_arch35", return_value=True),
        ):
            self.assertEqual(target_backend.glue_target_verify_metadata(), "")
            self.assertEqual(draft_backend.glue_draft_metadata(), "")

        with (
            patch.object(backend_mod, "get_parallel", return_value=parallel),
            patch.object(
                backend_mod,
                "read_ragged_verify_mode",
                return_value=RaggedVerifyMode.STATIC,
            ),
            patch.object(backend_mod, "is_npu_arch35", return_value=False),
        ):
            self.assertIn("arch35", target_backend.glue_target_verify_metadata())
            self.assertIn("arch35", draft_backend.glue_draft_metadata())

    def test_refresh_graph_seq_metadata_mirrorless_no_d2h_on_arch22_and_arch35(self):
        for arch22, arch35 in ((True, False), (False, True)):
            with self.subTest(arch22=arch22, arch35=arch35):
                backend = _make_stub_backend()
                backend._seq_lens_cpu_int_view = MagicMock(
                    side_effect=AssertionError("should not allocate CPU mirror view")
                )
                fm = SimpleNamespace(
                    actual_seq_lengths_kv=torch.zeros(3, dtype=torch.int32),
                    dsv41_live_mask_buf=None,
                    seq_lens_cpu_int=None,
                )
                live_seq_lens = torch.tensor([10, 0, 20], dtype=torch.int32)
                final_seq_lens = torch.tensor([18, 8, 28], dtype=torch.int32)
                ctx = SimpleNamespace(
                    fm=fm,
                    bs=3,
                    device=torch.device("cpu"),
                    graph_mode=ForwardMode.TARGET_VERIFY,
                    ragged_layout=None,
                    mirrorless=True,
                    live_seq_lens=live_seq_lens,
                    live_seq_lens_cpu=live_seq_lens,
                    final_seq_lens_cpu=final_seq_lens,
                    tokens_per_bs=8,
                )
                with (
                    patch.object(backend_mod, "is_npu_arch22", return_value=arch22),
                    patch.object(backend_mod, "is_npu_arch35", return_value=arch35),
                ):
                    backend._refresh_graph_seq_metadata(ctx)

                self.assertEqual(fm.seq_lens_cpu_int.tolist(), [18, 0, 28])
                self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [18, 1, 28])
                backend._seq_lens_cpu_int_view.assert_not_called()

    def test_apply_graph_metadata_host_free_block_table_masking(self):
        parallel = SimpleNamespace(attn_cp_size=1)
        for arch22, paged_indexer in ((True, False), (True, True), (False, False)):
            with self.subTest(arch22=arch22, paged_indexer=paged_indexer):
                backend = _make_stub_backend()
                backend._dsv41_a3_paged_indexer = paged_indexer
                metadata = SimpleNamespace(
                    block_tables=torch.full((2, 8), 99, dtype=torch.int32),
                    block_tables_swa=torch.full((2, 8), 99, dtype=torch.int32),
                )
                backend.graph_metadata = {2: metadata}
                # Stub post-block-table replay hooks to isolate block table refresh.
                backend._build_dsv4_graph_replay_ctx = MagicMock(
                    return_value=SimpleNamespace(
                        fm=metadata,
                        graph_mode=ForwardMode.TARGET_VERIFY,
                        forward_batch=None,
                        has_compress=False,
                    )
                )
                backend._refresh_cycle_state_block_table = MagicMock()
                backend._refresh_graph_seq_metadata = MagicMock()
                backend._refresh_v4_compress_page_tables = MagicMock()
                backend._refresh_graph_verify_rows = MagicMock()
                backend._refresh_graph_explicit_state_block_tables = MagicMock()
                backend._refresh_graph_swa_metadata_direct = MagicMock()
                backend._refresh_graph_dspark_sparse_metadata = MagicMock()
                backend._refresh_graph_kernel_metadata = MagicMock()

                fb = SimpleNamespace(
                    batch_size=2,
                    req_pool_indices=torch.tensor([1, 0], dtype=torch.int32),
                    seq_lens=torch.tensor([4, 2], dtype=torch.int32),
                    seq_lens_cpu=None,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    spec_info=None,
                )
                with (
                    patch.object(backend_mod, "is_npu_arch22", return_value=arch22),
                    patch.object(
                        backend_mod, "is_npu_arch35", return_value=not arch22
                    ),
                    patch.object(backend_mod, "get_parallel", return_value=parallel),
                    patch.object(
                        backend_mod,
                        "read_ragged_verify_mode",
                        return_value=RaggedVerifyMode.STATIC,
                    ),
                ):
                    backend._apply_dsv4_graph_metadata(
                        metadata_key=2, forward_batch=fb, in_capture=False
                    )

                # max_len = 4 + 8 = 12 -> max_seq_pages = 3 (cols 0..2 kept, 3..7 zeroed)
                expected_full = (
                    backend.req_to_token[fb.req_pool_indices, 0:12:4] // 4
                )
                self.assertEqual(
                    metadata.block_tables[:, :3].tolist(), expected_full.tolist()
                )
                self.assertEqual(
                    metadata.block_tables[:, 3:].tolist(), [[0] * 5, [0] * 5]
                )
                self.assertEqual(
                    metadata.block_tables_swa[:, 3:].tolist(), [[0] * 5, [0] * 5]
                )

    def test_deferred_draft_kv_npu_runs_on_current_stream(self):
        fake_kv = [torch.ones((4, 6), dtype=torch.float32)]
        kv_injector = SimpleNamespace(
            draft_model=SimpleNamespace(
                project_commit_kv=MagicMock(return_value=fake_kv)
            ),
            draft_model_runner=SimpleNamespace(token_to_kv_pool=object()),
        )
        store = DeferredDraftKVStore(
            max_bs=2, stride=2, device="cpu", kv_injector=kv_injector
        )
        store._is_npu = True

        metadata = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        aux = [torch.zeros((4, 6), dtype=torch.float32)]
        with (
            patch(
                "sglang.srt.model_executor.runner.get_is_capture_mode",
                return_value=True,
            ),
            patch.object(dkv_mod, "_capturing", return_value=False),
            patch.object(
                dkv_mod, "pack_aux_hidden_states", side_effect=lambda x: x[0]
            ),
            patch("torch.cuda.Stream", side_effect=AssertionError("no CUDA stream")),
            patch("torch.cuda.Event", side_effect=AssertionError("no CUDA event")),
        ):
            store.logits_pre_hook(None, (None, None, None, metadata, aux), {})
            self.assertTrue(store.join_projection())
            self.assertFalse(store.join_projection())
            self.assertIsNotNone(store.kvs)
            self.assertEqual(store.kvs[0].shape, (4, 6))

        store.write = MagicMock()
        fb = SimpleNamespace(
            batch_size=2, forward_mode=ForwardMode.TARGET_VERIFY
        )
        with (
            patch.object(dkv_mod, "_capturing", return_value=True),
            patch("torch.cuda.Stream", side_effect=AssertionError("no CUDA stream")),
            patch("torch.cuda.Event", side_effect=AssertionError("no CUDA event")),
        ):
            store.capture_head_hook(None, fb)
        store.write.assert_called_once_with(2)
        self.assertIn(2, store._forked_bs)
        self.assertFalse(store._fork_unjoined)

    def test_metadata_glue_graph_uses_npu_graph_and_stream(self):
        fake_graph = MagicMock()
        fake_stream = object()
        fake_npu = SimpleNamespace(
            Stream=MagicMock(return_value=fake_stream),
            NPUGraph=MagicMock(return_value=fake_graph),
            graph=MagicMock(side_effect=lambda g, stream=None: contextlib.nullcontext()),
        )
        backend = SimpleNamespace(
            requires_eager_metadata=False,
            attn_backend_list=None,
            forward_metadata="meta0",
            init_forward_metadata_out_graph=MagicMock(),
        )
        glue = MetadataGlueGraph("npu:0", strict=True)
        with patch.object(glue_mod.torch, "npu", fake_npu, create=True):
            for _ in range(MetadataGlueGraph.NUM_WARMUP):
                glue.run(backend, "fb", key=1)
            glue.run(backend, "fb", key=1)
            self.assertTrue(glue.is_captured(1))
            glue.run(backend, "fb", key=1)

        fake_npu.Stream.assert_called_once()
        fake_npu.NPUGraph.assert_called_once()
        fake_npu.graph.assert_called_once_with(fake_graph, stream=fake_stream)
        self.assertEqual(fake_graph.replay.call_count, 2)


if __name__ == "__main__":
    unittest.main()
