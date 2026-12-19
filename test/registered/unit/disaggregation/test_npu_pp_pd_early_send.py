from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation import prefill
from sglang.srt.disaggregation.common import conn
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_mixin as pp
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Stage(prefill.SchedulerDisaggregationPrefillMixin, pp.SchedulerPPMixin):
    @property
    def pp_group(self):
        p = pp.get_parallel()
        return SimpleNamespace(is_last_rank=p.pp_rank == p.pp_size - 1)


@pytest.fixture
def case():
    scheduler = _Stage()
    scheduler.disagg_prefill_early_sent_rids = set()
    scheduler.disagg_prefill_early_send_stats = {"early": 0, "deferred": 0}
    scheduler.enable_unified_cache_external_linker = False
    scheduler.disable_radix_cache = True
    scheduler.enable_staging = False
    scheduler.kv_checksum_computer = None
    scheduler.spec_algorithm = SpeculativeAlgorithm.EAGLE
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        transfer_backend=prefill.TransferBackend.MOONCAKE
    )
    scheduler.disagg_metadata_buffers = Mock()
    scheduler.send_kv_chunk = Mock()
    scheduler._send_kv_chunk = Mock()
    parallel = SimpleNamespace(
        pp_size=2,
        pp_rank=1,
        pp_async_batch_depth=0,
        attn_tp_size=1,
        attn_cp_rank=0,
        attn_cp_size=4,
        enable_cp_tp_group_sharing=False,
        enable_dsa_cache_layer_split=False,
    )
    mgr = Mock(spec=MooncakeKVManager)
    scheduler.disagg_prefill_bootstrap_queue.kv_manager = mgr
    mgr.is_mla_backend = True
    mgr.is_hybrid_mla_backend = False
    mgr.enable_all_cp_ranks_for_transfer = True
    mgr.is_dummy_cp_rank = False
    mgr.enable_deferred_decode_kv_release = True
    mgr.send_counts.return_value = (0, 0)
    mgr.send_record.return_value = conn.SendRecord()
    mgr._deferred_ack_poisoned_rooms = set()
    mgr.kv_shard_size = 1
    mgr.deferred_bootstrap = None
    mgr.kv_args = SimpleNamespace(state_types=[prefill.StateType.DSA])
    mgr.request_status = {37: prefill.KVPoll.WaitingForInput}
    req = Req("pp-early-kv", "", [1, 2], SamplingParams())
    req.disagg_kv_sender = SimpleNamespace(
        kv_mgr=mgr, get_max_transfer_tokens=lambda: None,
        supports_host_tensor_indices=True, _early_send_wait_event=None
    )
    req.bootstrap_host = "localhost"
    req.bootstrap_room = 37
    req.metadata_buffer_index = 3
    req.extend_end = 2
    batch = SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        forward_mode=SimpleNamespace(is_extend=lambda: True),
    )
    draft = SimpleNamespace(
        topk_p=torch.tensor([[0.7]]),
        topk_index=torch.tensor([[9]]),
        hidden_states=torch.tensor([[1.0, 2.0]]),
        dsa_topk_indices=torch.tensor([[1, 0]]),
    )
    result = GenerationBatchResult(
        logits_output=None,
        next_token_ids=torch.tensor([7]),
        next_draft_input=draft,
    )
    with (
        patch.object(prefill, "_is_npu", True),
        patch.object(prefill, "get_parallel", return_value=parallel),
        patch.object(pp, "_is_npu", True),
        patch.object(pp, "get_parallel", return_value=parallel),
        patch.object(pp, "get_disagg", return_value=SimpleNamespace(
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_allocation_policy="early",
        )),
        envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(True),
    ):
        yield scheduler, parallel, mgr, req, batch, result, Mock()


@pytest.fixture
def async_case(case):
    s, p, mgr, req, batch, result, event = case
    s.forward_stream_ctx = nullcontext()
    s.forward_stream = object()
    s.device_module = Mock()
    s.disagg_metadata_buffers = prefill.MetadataBuffers(
        4, 2, torch.float32, 0, output_dsa_topk_indices_dim=2
    )
    with (
        patch.object(prefill, "async_d2h", side_effect=lambda t: t.clone()),
    ):
        yield case


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_async_tail_publishes_before_worker_and_retires_once(async_case, size):
    s, p, mgr, req, batch, result, event = async_case
    p.pp_size, p.pp_rank = size, size - 1
    ready = s.device_module.Event.return_value
    buffers = s.disagg_metadata_buffers

    def submit(original, *, last_chunk, npu_early, send_aux, **kwargs):
        assert original is req and last_chunk and npu_early
        assert not req.output_ids
        assert send_aux
        assert req.disagg_kv_sender._early_send_wait_event is ready
        ready.record.assert_called_once_with(s.forward_stream)
        req.start_send_idx = 2

    s._send_kv_chunk.side_effect = submit
    with patch.object(torch.Tensor, "item", side_effect=AssertionError):
        assert s._pp_pd_early_send_last_chunks(batch, result, event) is ready
        s._pp_pd_early_send_last_chunks(batch, result, event)
    event.synchronize.assert_not_called()
    ready.synchronize.assert_not_called()
    s._send_kv_chunk.assert_called_once()
    assert req.disagg_kv_sender._early_send_wait_event is None
    assert buffers.output_ids[3, 0].item() == 7
    assert buffers.bootstrap_room[3, 0].item() == 37
    assert buffers.output_topk_p[3, 0].item() == pytest.approx(0.7)
    assert buffers.output_topk_index[3, 0].item() == 9
    assert buffers.output_hidden_states[3].tolist() == [1, 2]
    assert buffers.output_dsa_topk_indices[3].tolist() == [1, 0]
    result.next_token_ids.zero_()
    s._check_pp_kv_send(req, 7)
    assert not hasattr(req, "_pd_tail_send")
    s.send_kv_chunk.assert_not_called()


@pytest.mark.parametrize("reason", ["segment", "pending_event", "no_mtp", "abort"])
def test_async_fallback_does_not_touch_buffers(async_case, reason):
    s, p, mgr, req, batch, result, event = async_case
    sender = req.disagg_kv_sender
    if reason == "segment":
        sender.get_max_transfer_tokens = lambda: 1
    elif reason == "pending_event":
        sender._early_send_wait_event = event
    elif reason == "abort":
        req.to_finish = FINISH_ABORT()
    elif reason == "no_mtp":
        result.next_draft_input = None
    assert s._pp_pd_early_send_last_chunks(batch, result, event) is None
    assert s.disagg_metadata_buffers.output_ids.count_nonzero() == 0
    assert sender._early_send_wait_event is (event if reason == "pending_event" else None)
    s._send_kv_chunk.assert_not_called()


@pytest.mark.parametrize("reason", ["no_ack", "prior_send"])
def test_tail_requires_exclusive_record_and_abort_ack(async_case, reason):
    s, _, mgr, req, batch, result, event = async_case
    if reason == "no_ack":
        mgr.enable_deferred_decode_kv_release = False
        assert not s._pp_pd_early_send_enabled()
        return
    else:
        mgr.send_counts.return_value = (1, 0)
    assert s._pp_pd_early_send_last_chunks(batch, result, event) is None
    mgr.send_record.assert_not_called()
    s._send_kv_chunk.assert_not_called()


def test_abort_keeps_tail_slot_until_worker_done(async_case):
    s, _, mgr, req, batch, result, event = async_case
    sender = req.disagg_kv_sender
    sender.abort = Mock()
    sender.clear = Mock()
    s.req_to_metadata_buffer_idx_allocator = Mock()
    s._pp_pd_early_send_last_chunks(batch, result, event)
    record = req._pd_tail_record
    record.queued = 1
    # Even if abort already removed the room's record, the worker and the
    # request still hold the same object.
    mgr.send_record.return_value = conn.SendRecord()

    def finish(**kwargs):
        sender.abort.assert_called_once()
        sender.clear.assert_not_called()
        s.req_to_metadata_buffer_idx_allocator.free.assert_not_called()
        record.tail_done.set()

    with patch.object(record.tail_done, "wait", side_effect=finish) as wait:
        s.release_prefill_sender(req, abort_sender=True)
    wait.assert_called_once()
    sender.clear.assert_called_once()
    s.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(3)


@pytest.mark.parametrize("poisoned", [True, False])
def test_failed_tail_never_recycles_uncertain_writes(async_case, poisoned):
    s, _, mgr, req, batch, result, event = async_case
    s._pp_pd_early_send_last_chunks(batch, result, event)
    req.start_send_idx = 2
    record = req._pd_tail_record
    record.queued = 1
    s._check_pp_kv_send(req, 7)
    if poisoned:
        mgr._deferred_ack_poisoned_rooms.add(req.bootstrap_room)
        record.tail_done.set()
    s.request_retirer = Mock()
    with (
        envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT.override(0.0),
        pytest.raises(RuntimeError, match="early KV"),
    ):
        s.handle_inflight_transfer_failure(req)
    s.request_retirer.release.assert_not_called()
    assert req.metadata_buffer_index == 3


def test_async_submit_failure_clears_event(async_case):
    s, _, _, req, batch, result, event = async_case
    s._send_kv_chunk.side_effect = RuntimeError("enqueue failed")
    with pytest.raises(RuntimeError, match="enqueue failed"):
        s._pp_pd_early_send_last_chunks(batch, result, event)
    assert req.disagg_kv_sender._early_send_wait_event is None
    assert not hasattr(req, "_pd_tail_send")


def test_async_token_mismatch_is_fatal(async_case):
    s, _, _, req, batch, result, event = async_case
    s._pp_pd_early_send_last_chunks(batch, result, event)
    req.start_send_idx = 2
    with pytest.raises(RuntimeError, match="Early KV metadata"):
        s._check_pp_kv_send(req, 8)
    s.send_kv_chunk.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_async_cp_sender_waits_for_both_copies(async_case, rank):
    s, p, mgr, req, batch, result, event = async_case
    p.pp_size, p.pp_rank, p.attn_cp_rank = 4, 3, rank
    mgr.enable_all_cp_ranks_for_transfer = True
    mgr.attn_cp_rank, mgr.attn_cp_size = rank, 4
    mgr.kv_args.state_sub_pools = [None]
    mgr.send_counts.return_value = (0, 0)
    mgr.add_transfer_request = Mock()
    mgr.prepare_send_state_indices.side_effect = lambda indices: indices
    sender = conn.CommonKVSender.__new__(conn.CommonKVSender)
    sender.kv_mgr = mgr
    sender.bootstrap_room = req.bootstrap_room
    sender.aux_index = req.metadata_buffer_index
    sender._early_send_wait_event = None
    sender.conclude_state = sender._transfer_start_time = None
    sender.supports_host_tensor_indices = True
    sender.curr_idx = sender._transfer_num_kv_indices = 0
    sender.num_kv_indices = 5
    sender._transfer_num_state_indices = 0
    sender.trace_ctx = Mock()
    sender.get_max_transfer_tokens = lambda: None
    req.disagg_kv_sender = sender
    req.origin_input_ids = list(range(9))
    req.extend_end = 9
    req.kv.req_pool_idx = 0
    req.disagg_decode_prefix_len = 0
    s.disagg_prefill_bootstrap_queue.kv_manager = mgr
    s.token_to_kv_pool_allocator = Mock(page_size=2)
    s.token_to_kv_pool_allocator.translate_kv_indices_for_transfer.side_effect = (
        lambda ids: ids
    )
    s.req_to_token_pool = SimpleNamespace(
        req_to_token=torch.tensor([[8, 9, 2, 3, 14, 15, 4, 5, 6]])
    )
    del s._send_kv_chunk
    meta, indices = Mock(), Mock()
    s.device_module.Event.side_effect = [meta, indices]
    copies = []

    def defer(src):
        dst = torch.full_like(src, -1)
        copies.append((src, dst))
        return dst

    with (
        patch.object(conn, "get_parallel", return_value=p),
        patch.object(prefill, "async_d2h", side_effect=defer),
        patch.object(prefill, "is_cp_sharded_padded", return_value=False),
        patch.object(prefill, "kv_storage_of", return_value=Mock()),
        patch.object(prefill, "kv_to_page_indices", side_effect=AssertionError),
        patch.object(prefill, "suffix_page_indices", side_effect=AssertionError),
    ):
        assert s._pp_pd_early_send_last_chunks(batch, result, event) is meta
    mgr.add_transfer_request.assert_called_once()
    args, kwargs = mgr.add_transfer_request.call_args
    assert args[0] == 37 and args[3] is True
    assert kwargs["wait_event"] is meta and kwargs["indices_event"] is indices
    meta.record.assert_called_once_with(s.forward_stream)
    indices.record.assert_called_once_with(s.device_module.current_stream())
    assert len(copies) == 3
    assert args[1].eq(-1).all()
    for src, dst in copies:
        dst.copy_(src)
    assert args[1].tolist() == [[4, 1], [7], [2], [3]][rank]
    assert kwargs["state_indices"][0].tolist() == [4, 1, 7, 2, 3]
    assert kwargs["aux_index"] == 3
    s._check_pp_kv_send(req, 7)
    s.send_kv_chunk.assert_not_called()


@pytest.fixture
def stage_case(async_case):
    s, p, mgr, req, batch, result, event = async_case
    p.pp_size, p.pp_rank = 4, 2
    mgr.is_mla_backend = True
    mgr.kv_args.hidden_kv_layers = 39
    mgr.kv_args.kv_buf_groups = 1
    mgr.kv_args.num_draft_entries = 0
    peer = SimpleNamespace(is_dummy=False, mooncake_session_id="d")
    mgr.transfer_infos = {37: {"d": peer}}
    mgr.decode_kv_args_table = {
        "d": SimpleNamespace(
            dst_attn_tp_size=1,
            dst_dcp_size=1,
            requires_dcp_relayout=False,
            num_draft_entries=1,
            dst_kv_ptrs=list(range(40)),
            dst_kv_layer_ids=list(range(40)),
        )
    }
    result.next_token_ids = result.next_draft_input = None
    mgr.pp_rank, mgr.pp_size = 2, 4
    mgr.has_full_dsa_decode_peer.side_effect = lambda room: (
        MooncakeKVManager.has_full_dsa_decode_peer(mgr, room)
    )
    yield async_case


@pytest.mark.parametrize("size", [2, 3, 4, 8])
def test_non_tail_uses_original_event_without_publishing_metadata(stage_case, size):
    s, p, mgr, req, batch, result, event = stage_case
    p.pp_size = size
    sender = req.disagg_kv_sender
    initial_rooms = s.disagg_metadata_buffers.bootstrap_room.clone()

    def submit(original, *, last_chunk, npu_early, send_aux, **kwargs):
        assert original is req and last_chunk and npu_early
        assert sender._early_send_wait_event is event
        assert not send_aux
        assert not req.output_ids
        req.start_send_idx = 2

    s._send_kv_chunk.side_effect = submit
    for rank in range(size - 1):
        p.pp_rank = rank
        mgr.send_record.return_value = conn.SendRecord()
        req.start_send_idx = 0
        assert s._pp_pd_early_send_last_chunks(batch, result, event) is None
        s._pp_pd_early_send_last_chunks(batch, result, event)
        assert sender._early_send_wait_event is None
        s._check_pp_kv_send(req, 7)
        assert s._forget_early_sent_last_chunk(req)
    assert s._send_kv_chunk.call_count == size - 1
    s.send_kv_chunk.assert_not_called()
    event.synchronize.assert_not_called()
    assert torch.equal(s.disagg_metadata_buffers.bootstrap_room, initial_rooms)


@pytest.mark.parametrize(
    "reason",
    [
        "dcp", "ids", "relayout", "split", "dummy", "unknown", "missing", "two_peers",
        "no_draft", "no_event", "side_stream", "aborted", "pending", "chunked",
    ],
)
def test_non_tail_fallback(stage_case, reason):
    s, p, mgr, req, batch, result, event = stage_case
    peer = mgr.decode_kv_args_table["d"]
    if reason == "dcp":
        peer.dst_dcp_size = 2
    elif reason == "ids":
        peer.dst_kv_layer_ids[-1] = 0
    elif reason == "relayout":
        peer.requires_dcp_relayout = True
    elif reason == "split":
        peer.dst_kv_ptrs = peer.dst_kv_ptrs[:10]
    elif reason == "dummy":
        mgr.transfer_infos[37]["d"].is_dummy = True
    elif reason == "unknown":
        mgr.decode_kv_args_table.clear()
    elif reason == "missing":
        mgr.transfer_infos.clear()
    elif reason == "two_peers":
        mgr.transfer_infos[37]["other"] = object()
    elif reason == "no_draft":
        peer.num_draft_entries = None
    elif reason == "no_event":
        event = None
    elif reason == "side_stream":
        result.side_stream_done = Mock()
    elif reason == "aborted":
        req.to_finish = FINISH_ABORT()
    elif reason == "pending":
        req.pending_bootstrap = True
    elif reason == "chunked":
        batch.chunked_req = req
    s._pp_pd_early_send_last_chunks(batch, result, event)
    s._send_kv_chunk.assert_not_called()
    assert not hasattr(req, "_pd_tail_send")
    assert req.disagg_kv_sender._early_send_wait_event is None
    assert req.start_send_idx == 0


@pytest.mark.parametrize("fault", ["room", "range", "sender"])
def test_non_tail_relay_guard(stage_case, fault):
    s, _, _, req, batch, result, event = stage_case
    s._pp_pd_early_send_last_chunks(batch, result, event)
    req.start_send_idx = 2
    if fault == "room":
        req.bootstrap_room += 1
    elif fault == "range":
        req.start_send_idx -= 1
    elif fault == "sender":
        req.disagg_kv_sender = Mock()
    with pytest.raises(RuntimeError, match="Early KV metadata"):
        s._check_pp_kv_send(req, 7)
    s.send_kv_chunk.assert_not_called()


def test_npu_mooncake_gate(case):
    s, p, mgr, *_ = case
    assert s._pp_pd_early_send_enabled()
    with patch.object(pp.get_disagg(), "disaggregation_transfer_backend", "ascend"):
        assert not s._pp_pd_early_send_enabled()
    with envs.SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND.override(False):
        assert not s._pp_pd_early_send_enabled()
    for obj, name, value in (
        (s, "disable_radix_cache", False),
        (s, "enable_staging", True),
        (s, "spec_algorithm", SpeculativeAlgorithm.NONE),
        (mgr, "kv_shard_size", 2),
        (mgr, "enable_all_cp_ranks_for_transfer", False),
        (mgr.kv_args, "state_types", [prefill.StateType.MAMBA]),
        (p, "enable_cp_tp_group_sharing", True),
        (p, "enable_dsa_cache_layer_split", True),
        (p, "pp_async_batch_depth", 1),
        (p, "pp_size", 1),
    ):
        with patch.object(obj, name, value):
            assert not s._pp_pd_early_send_enabled(), name


def test_tail_requires_matching_draft_registration(stage_case):
    _, _, mgr, *_ = stage_case
    mgr.pp_rank = 3
    assert not mgr.has_full_dsa_decode_peer(37)
    mgr.kv_args.num_draft_entries = 1
    assert mgr.has_full_dsa_decode_peer(37)
