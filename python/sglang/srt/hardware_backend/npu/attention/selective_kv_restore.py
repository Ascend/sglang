"""Request-owned KV loaded in two phases for Ascend DSA prefill."""

from __future__ import annotations

import logging
from typing import Callable

import torch

logger = logging.getLogger(__name__)


def _make_device_event(device: torch.device):
    if device.type != "cpu":
        return torch.get_device_module(device).Event()
    return None


def anchor_groups(layer_count: int, skips_topk: Callable[[int], bool]):
    """Map each fresh-top-k layer to its consumers, including itself.

    Models that compute top-k independently in every layer yield singleton groups.
    """
    anchors = [layer for layer in range(layer_count) if not skips_topk(layer)]
    if not anchors or anchors[0] != 0:
        raise ValueError(
            "Selective KV restore requires the first layer to compute top-k"
        )
    ends = anchors[1:] + [layer_count]
    return {start: range(start, end) for start, end in zip(anchors, ends)}


def _build_host_selection_mask(
    topk: torch.Tensor, start: int, length: int
) -> torch.Tensor:
    """Build a static-shape boolean mask over [0, length) on topk.device.

    Out-of-range indices (padding -1, device-resident L1 prefix < start, and
    newly extended suffix >= start + length) are routed to a trailing sink slot
    at ``length`` so NPU execution avoids dynamic-shape masked_select/nonzero.
    """
    if length <= 0:
        return torch.zeros(0, dtype=torch.bool, device=topk.device)
    if topk.numel() == 0:
        return torch.zeros(length, dtype=torch.bool, device=topk.device)
    raw = topk.reshape(-1).to(torch.int64) - start
    in_range = (raw >= 0) & (raw < length)
    sink = torch.full_like(raw, length)
    safe = torch.where(in_range, raw, sink)
    selected = torch.zeros(length + 1, dtype=torch.bool, device=topk.device)
    selected[safe] = True
    return selected[:length]


class _MLAComponentSource:
    """A per-layer index or main-KV source for the native L2 transfer engine."""

    def __init__(self, pool, component):
        self.pool = pool
        self.component = component

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return self.pool.prepare_transfer_indices(
            host_indices, device_indices, io_backend
        )

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft=False,
    ):
        from sglang.srt.mem_cache.pool_host.mla import (
            transfer_kv_per_layer_kv_split_pf_lf,
        )

        binding = self.pool._npu_layer_bindings[layer_id]
        if self.component == "index":
            if binding["device_index_k"] is None:
                return
            binding = dict(
                binding,
                device_k=binding["device_index_k"],
                host_k=binding["host_index_k"],
                device_index_k=None,
                host_index_k=None,
            )
        else:
            binding = dict(
                binding,
                device_index_k=None,
                host_index_k=None,
                device_index_k_scale=None,
                host_index_k_scale=None,
                device_index_layer_id=None,
                host_index_layer_id=None,
            )
        transfer_kv_per_layer_kv_split_pf_lf(
            host_indices=host_indices,
            device_indices=device_indices,
            **binding,
            impl="auto",
        )


class SelectiveKVRestore:
    def __init__(
        self, controller, groups, prefix_start, host_rows, device_slots, release_host
    ):
        self.controller = controller
        self.groups = groups
        self.prefix_start = prefix_start
        self.host_rows = host_rows
        self.device_slots = device_slots
        self.device_slots_cpu = device_slots.cpu()
        self._release_host = release_host
        self._index_ready = self._submit_component("index")
        self._last_row_copy = None
        self._main_ready = None
        self._loaded_offsets: dict[int, torch.Tensor] = {}
        self.materialized = False

    @classmethod
    def try_start(cls, cache, req, host_rows, hit_length, release_host):
        if (
            req.kv.holds_kv
            or req.skip_radix_cache_insert
            or req.session is not None
            or len(host_rows) != hit_length
            or host_rows.device.type != "cpu"
            or req.prefix_len % cache.page_size
            or hit_length % cache.page_size
        ):
            return None
        allocator = cache.token_to_kv_pool_allocator
        slots = allocator.alloc(hit_length)
        if slots is None:
            return None
        try:
            return cls(
                cache.cache_controller,
                cache.selective_restore_groups,
                req.prefix_len,
                host_rows,
                slots,
                release_host,
            )
        except Exception:
            allocator.free(slots)
            raise

    def _submit_component(self, component):
        from sglang.srt.mem_cache.l2_transfer import L2Transfer

        entry = self.controller.mem_pool_host.anchor_entry
        # The supported SDMA layout uses physical CPU indices for both ends.
        transfer = L2Transfer(
            _MLAComponentSource(entry.host_pool, component),
            entry.device_pool,
            self.host_rows,
            self.device_slots_cpu,
        )
        completion = self.controller.l2_transfer_engine.submit_host_to_device(
            [transfer], transfer_layer_id_max=entry.host_pool.layer_num
        )
        return completion.finish_event

    def wait_for_index(self):
        self._index_ready.wait()

    def _restore_group_from_cpu_mask(self, layer_id: int, mask_cpu: torch.Tensor):
        if self.materialized:
            return
        if layer_id not in self.groups:
            raise RuntimeError(f"Unexpected non-anchor layer {layer_id}")
        loaded = self._loaded_offsets.get(layer_id)
        need_mask = mask_cpu if loaded is None else (mask_cpu & ~loaded)
        offsets = need_mask.nonzero(as_tuple=True)[0]
        if not offsets.numel():
            return
        self._copy_main_rows(self.groups[layer_id], offsets)
        if loaded is None:
            self._loaded_offsets[layer_id] = mask_cpu.clone()
        else:
            loaded |= mask_cpu

    def _copy_main_rows(self, layers: range, offsets: torch.Tensor):
        host_pool = self.controller.mem_pool_host.anchor_entry.host_pool
        if self._last_row_copy is None:
            self._last_row_copy = _make_device_event(self.device_slots.device)
        try:
            host_pool.load_main_rows_for_layers(
                self.host_rows.index_select(0, offsets),
                self.device_slots_cpu.index_select(0, offsets),
                layers,
            )
        finally:
            # A later group or fallback can safely reuse the rows after all
            # successfully enqueued copies, including a partially failed group.
            if self._last_row_copy is not None:
                self._last_row_copy.record()

    def _wait_for_copies(self):
        self._index_ready.synchronize()
        if self._last_row_copy is not None:
            self._last_row_copy.synchronize()

    def enqueue_materialize(self):
        """Enqueue missing main-KV row copies asynchronously before decode."""
        if self.materialized:
            return
        if self._main_ready is not None:
            return
        self._wait_for_copies()
        try:
            for layer_id, layers in self.groups.items():
                loaded = self._loaded_offsets.get(layer_id)
                if loaded is None:
                    offsets = torch.arange(len(self.host_rows), device="cpu")
                else:
                    offsets = (~loaded).nonzero(as_tuple=True)[0]
                if offsets.numel():
                    self._copy_main_rows(layers, offsets)
                    if loaded is None:
                        self._loaded_offsets[layer_id] = torch.ones(
                            len(self.host_rows), dtype=torch.bool, device="cpu"
                        )
                    else:
                        loaded[offsets] = True
        except RuntimeError:
            logger.exception("Sparse KV completion failed; restoring the full main KV")
            self._wait_for_copies()
            if self._main_ready is None:
                self._main_ready = self._submit_component("main")

    def finish_materialize(self):
        """Synchronize pending decode-completion copies and drop the host lock."""
        if self.materialized:
            return
        self.release()
        self.materialized = True

    def materialize(self):
        """Fill the missing main KV rows for each group before ordinary decode."""
        if self.materialized:
            return
        self.enqueue_materialize()
        self.finish_materialize()

    def restore_full_main(self):
        """Restore the complete main KV using the bulk transfer path."""
        if self.materialized:
            return
        self._wait_for_copies()
        if self._main_ready is None:
            self._main_ready = self._submit_component("main")
        self.release()
        self.materialized = True

    def release(self):
        """Drain transfers and drop the host lock before private slots can be freed."""
        if self._release_host is None:
            return
        self._wait_for_copies()
        if self._main_ready is not None:
            self._main_ready.synchronize()
        self._release_host()
        self._release_host = None


def materialize_selective_kv_restores(reqs) -> None:
    """Pipeline missing main-KV transfers across all requests before synchronizing."""
    active = [
        req.selective_kv_restore for req in reqs if req.selective_kv_restore is not None
    ]
    if not active:
        return
    for state in active:
        state.enqueue_materialize()
    for req in reqs:
        if req.selective_kv_restore is not None:
            req.selective_kv_restore.finish_materialize()
            req.selective_kv_restore = None


def restore_selected_main_kv(layer_id, topk, forward_batch):
    states = forward_batch.selective_kv_restores
    if states is None:
        return
    lengths = forward_batch.extend_seq_lens_cpu
    if (
        lengths is None
        or len(states) != len(lengths)
        or topk is None
        or topk.ndim < 2
        or topk.shape[0] != sum(lengths)
    ):
        for state in states:
            if state is not None:
                state.restore_full_main()
        return

    # Build per-request selection masks on device first and coalesce into a
    # single D2H transfer so later requests do not stall behind earlier H2D DMAs.
    pending = []
    masks = []
    start = 0
    for state, length in zip(states, lengths):
        end = start + length
        if state is not None and not state.materialized and len(state.host_rows) > 0:
            masks.append(
                _build_host_selection_mask(
                    topk[start:end], state.prefix_start, len(state.host_rows)
                )
            )
            pending.append(state)
        start = end

    if not pending:
        return

    combined_cpu = masks[0].cpu() if len(masks) == 1 else torch.cat(masks, dim=0).cpu()
    offset = 0
    for state in pending:
        host_len = len(state.host_rows)
        req_mask_cpu = combined_cpu[offset : offset + host_len]
        offset += host_len
        try:
            state._restore_group_from_cpu_mask(layer_id, req_mask_cpu)
        except RuntimeError:
            logger.exception("Sparse KV row copy failed; restoring the full main KV")
            state.restore_full_main()


def configure_selective_restore(cache):
    """Validate the initial, physical-slot MLA scope before enabling the feature."""
    from sglang.srt.configs.model_config import dsa_layer_skips_topk, is_deepseek_dsa
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
    from sglang.srt.mem_cache.pool_host.npu_host_memory import ascendc_io_enabled
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.runtime_context import (
        attention_backends,
        get_device,
        get_disagg,
        get_memory,
        get_parallel,
        get_schedule,
        get_spec,
        process_model_config,
    )

    memory = get_memory()
    parallel = get_parallel()
    config = process_model_config().hf_config
    controller = cache.cache_controller
    if (
        get_device().device != "npu"
        or not is_npu_arch35()
        or not is_deepseek_dsa(config)
        or attention_backends()[0] != "ascend"
        or not get_schedule().disable_overlap_schedule
        or get_disagg().disaggregation_mode != "null"
        or get_spec().speculative_algorithm is not None
        or any(
            size != 1
            for size in (
                parallel.pp_size,
                parallel.attn_dp_size,
                parallel.attn_cp_size,
                parallel.attn_dcp_size,
            )
        )
        or memory.enable_hisparse
        or memory.enable_unified_memory
        or memory.enable_session_radix_cache
        or memory.hicache_storage_backend is not None
        or envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.get()
        or cache.tree_components != (ComponentType.FULL,)
        or cache.host_memory_mode != "cache"
        or cache.linker is not None
        or cache.sidecar_pool_specs
        or controller is None
        or controller.io_backend != "kernel_ascend"
        or controller.is_kv_sharded
        or ascendc_io_enabled()
    ):
        raise ValueError(
            "Selective HiCache restore requires Ascend arch35 DSA with resident "
            "FULL-only L2, kernel_ascend IO, overlap disabled, and no speculative "
            "decoding, PP/CP/DP attention, sessions, sparse offload or external storage"
        )
    anchor = controller.mem_pool_host.anchor_entry
    pool = anchor.host_pool
    if (
        not isinstance(pool, MLATokenToKVPoolHost)
        or pool.layout != "page_first_kv_split"
        or pool._is_dummy
        or not pool.dsa_kv_cache_store_fp8
        or pool.dcp_size != 1
        or pool._layer_shard_enabled
        or pool.start_layer != 0
        or pool._draft_layer_num
        or anchor.packed_draft_device_pools
        or anchor.device_translate is not None
        or uses_shared_host_layout(pool)
        or len(controller.mem_pool_host.entries) != 1
        or pool._target_layer_indices != tuple(range(pool.layer_num))
    ):
        raise ValueError(
            "Selective HiCache restore requires an unsharded packed FP8 MLA pool with physical slots"
        )
    native = pool._native_buffers
    if (
        native is None
        or native.index_k is None
        or native.index_k.shape[2] != pool.page_size
        or native.v is None
        or native.v.numel() != 0
        or not native.k.is_contiguous()
        or not pool.k_buffer.is_contiguous()
    ):
        raise ValueError(
            "Selective HiCache restore requires packed main KV and uncompressed index-K"
        )
    groups = anchor_groups(
        pool.layer_num, lambda layer: dsa_layer_skips_topk(config, layer)
    )
    if not set(groups).issubset(native.index_layer_indices):
        raise ValueError("Every selective restore anchor must have an index-K slot")
    return groups
