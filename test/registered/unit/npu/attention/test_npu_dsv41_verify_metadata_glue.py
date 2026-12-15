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
from sglang.srt.speculative.spec_info import SpecInputType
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
                    spec_info=SimpleNamespace(
                        spec_input_type=SpecInputType.DFLASH_VERIFY
                    ),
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

    def test_refresh_graph_swa_metadata_direct_copies_full_width_in_glue_capture(self):
        backend = _make_stub_backend()
        backend._graph_table_high_water = {}
        backend.token_to_kv_pool = SimpleNamespace(
            swa_req_ring_size=None,
            translate_loc_from_full_to_swa=lambda loc: loc,
        )
        backend.graph_metadata = {
            "swa_page_table": torch.full((2, 8), -1, dtype=torch.int32)
        }
        swa_src = torch.arange(16, dtype=torch.int32).view(2, 8)
        fm = SimpleNamespace(
            request_window_layout=None,
            swa_loc=torch.zeros(4, dtype=torch.int64),
            block_tables_swa=swa_src,
            block_tables=swa_src,
        )
        ctx = SimpleNamespace(
            fm=fm,
            bs=2,
            mirrorless=True,
            is_capturing_glue=True,
            final_seq_lens_cpu=torch.tensor([4, 4], dtype=torch.int64),
            forward_batch=SimpleNamespace(
                out_cache_loc=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
                max_seq_len_host=4,
            ),
        )
        backend._refresh_graph_swa_metadata_direct(ctx)
        self.assertEqual(
            backend.graph_metadata["swa_page_table"].tolist(),
            swa_src.tolist(),
        )

    def test_build_replay_ctx_glue_capture_forces_mirrorless_and_avoids_raw_bs_slice(
        self,
    ):
        backend = _make_stub_backend()
        backend._dsv4_has_c4 = False
        backend._dsv4_has_c128 = False
        backend._dsv4_graph_tokens_per_req = 8
        backend.forward_metadata = SimpleNamespace()
        backend.graph_metadata = {
            "block_tables": torch.zeros((4, 8), dtype=torch.int32)
        }
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            actual_forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=4,
            num_padding=2,
            seq_lens=torch.tensor([10, 20, 30, 0], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([18, 28, 38, 8], dtype=torch.int64),
            max_seq_len_host=30,
        )
        with patch.object(
            DeepseekV4AscendAttnBackend, "_is_npu_stream_capturing", return_value=True
        ):
            ctx = backend._build_dsv4_graph_replay_ctx(fb)

        self.assertTrue(ctx.is_capturing_glue)
        self.assertTrue(ctx.mirrorless)
        # Row 2 (> raw_bs=2) must NOT be zeroed by capture-time raw_bs slicing.
        self.assertEqual(ctx.live_seq_lens.tolist(), [10, 20, 30, 0])
        self.assertEqual(ctx.final_seq_lens_cpu.tolist(), [18, 28, 38, 8])

    def test_refresh_graph_dspark_sparse_metadata_glue_capture_uses_full_bs_and_width(
        self,
    ):
        backend = _make_stub_backend(is_draft=True)
        backend._graph_table_high_water = {}
        backend._dsv4_sliding_window_size = 4
        backend.token_to_kv_pool = SimpleNamespace(swa_req_ring_size=16)
        backend.graph_metadata = {
            "swa_page_table": torch.full((4, 6), -1, dtype=torch.int32)
        }
        backend._draft_logical_pages = MagicMock(
            side_effect=AssertionError("glue capture must not read host logical_pages")
        )
        backend._draft_ring_page_table = MagicMock(
            return_value=torch.zeros((4, 6), dtype=torch.int32)
        )
        captured_args = {}

        def fake_build(*, seq_lens, block_size, req_pool_indices):
            captured_args["bs"] = seq_lens.shape[0]
            captured_args["req_bs"] = req_pool_indices.shape[0]
            return (
                torch.zeros((seq_lens.shape[0] * block_size, 8), dtype=torch.int32),
                torch.ones((seq_lens.shape[0] * block_size,), dtype=torch.int32),
            )

        backend._build_dspark_sparse_metadata = fake_build
        fm = SimpleNamespace(
            ori_sparse_indices=torch.full((8, 1, 8), -1, dtype=torch.int32),
            ori_topk_length=torch.zeros((8, 1), dtype=torch.int32),
        )
        ctx = SimpleNamespace(
            fm=fm,
            bs=4,
            raw_bs=2,
            tokens_per_bs=2,
            graph_mode=ForwardMode.TARGET_VERIFY,
            is_idle_replay=False,
            mirrorless=True,
            is_capturing_glue=True,
            live_seq_lens=torch.tensor([4, 4, 0, 0], dtype=torch.int32),
            live_seq_lens_cpu=torch.tensor([4, 4, 0, 0], dtype=torch.int64),
            forward_batch=SimpleNamespace(
                req_pool_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int64)
            ),
        )
        backend._refresh_graph_dspark_sparse_metadata(ctx)
        self.assertEqual(captured_args, {"bs": 4, "req_bs": 4})
        backend._draft_logical_pages.assert_not_called()
        backend._draft_ring_page_table.assert_called_once()
        _, kwargs = backend._draft_ring_page_table.call_args
        self.assertEqual(kwargs["logical_pages"], 6)
        self.assertEqual(kwargs["req_pool_indices"].shape[0], 4)

    def test_init_forward_metadata_out_graph_capture_sig_reuse(self):
        backend = _make_stub_backend(is_draft=False)
        backend._dsv4_graph_tokens_per_req = 4
        backend._dspark_ragged_verify_layout = MagicMock(return_value=None)
        backend.graph_metadata = {}
        init_calls = []

        def fake_init(*, metadata_key, forward_batch, ragged_layout):
            init_calls.append((metadata_key, forward_batch.forward_mode))
            tokens_per_req = (
                backend._dsv4_graph_tokens_per_req
                if forward_batch.forward_mode.is_target_verify()
                else 1
            )
            backend.graph_metadata[metadata_key] = SimpleNamespace(
                _dsv4_capture_sig=(forward_batch.forward_mode, tokens_per_req)
            )

        backend._init_dsv4_graph_metadata = fake_init
        backend._apply_dsv4_graph_metadata = MagicMock()

        fb_verify = SimpleNamespace(
            batch_size=8, forward_mode=ForwardMode.TARGET_VERIFY
        )
        fb_decode = SimpleNamespace(batch_size=8, forward_mode=ForwardMode.DECODE)

        # Same mode + tokens_per_req across variants reuses existing buffers.
        backend.init_forward_metadata_out_graph(fb_verify, in_capture=True)
        backend.init_forward_metadata_out_graph(fb_verify, in_capture=True)
        self.assertEqual(len(init_calls), 1)

        # Switching mode on the same bs re-initializes instead of reusing stale metadata.
        backend.init_forward_metadata_out_graph(fb_decode, in_capture=True)
        self.assertEqual(len(init_calls), 2)

    def test_cache_locs_uniform_signature_and_arch22_gate(self):
        import inspect

        from sglang.kernels.ops.speculative import cache_locs

        params = list(inspect.signature(cache_locs.assign_extend_cache_locs_uniform.fn).parameters)
        self.assertEqual(params[4], "pool_len")
        self.assertIn("anchor_stride", params)

        cache_locs._is_npu_dspark_fused_inputs_supported.cache_clear()
        with (
            patch.object(cache_locs, "_is_npu", True),
            patch.object(cache_locs, "is_npu_arch22", return_value=False, create=True),
        ):
            self.assertFalse(cache_locs._is_npu_dspark_fused_inputs_supported())
        cache_locs._is_npu_dspark_fused_inputs_supported.cache_clear()

    def test_markov_sample_greedy_fallback_is_arch22_only(self):
        import sys
        from types import ModuleType

        from sglang.kernels.ops.speculative.dspark import markov_sample

        sentinel = torch.tensor([7], dtype=torch.int64)
        fake_sample_mod = ModuleType("sgl_kernel_npu.operators.sample")
        fake_sample_mod.markov_sample_step_triton = MagicMock(return_value=sentinel)
        fake_ops_mod = ModuleType("sgl_kernel_npu.operators")
        fake_ops_mod.sample = fake_sample_mod
        fake_root_mod = ModuleType("sgl_kernel_npu")
        fake_root_mod.operators = fake_ops_mod

        kwargs = dict(
            base_logits=torch.zeros((1, 8), dtype=torch.bfloat16),
            bias=torch.zeros((1, 8), dtype=torch.bfloat16),
            step_dtype=torch.bfloat16,
            has_sampled_rows=False,
        )
        markov_sample._is_npu_arch22.cache_clear()
        with (
            patch.object(markov_sample, "inputs_on_cuda", return_value=True),
            patch.object(markov_sample, "_is_npu", True),
            patch.object(markov_sample, "_is_npu_arch22", return_value=False),
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": fake_root_mod,
                    "sgl_kernel_npu.operators": fake_ops_mod,
                    "sgl_kernel_npu.operators.sample": fake_sample_mod,
                },
            ),
        ):
            out = markov_sample.MarkovSampleStep.execute(**kwargs)
        self.assertIs(out, sentinel)
        fake_sample_mod.markov_sample_step_triton.assert_called_once()


if __name__ == "__main__":
    unittest.main()
