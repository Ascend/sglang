# Copyright 2024-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Host expert store, per-layer page tables, and per-request pin sets.

Registration copies or adopts one expert at a time and drops the temporary
source before the next expert is ingested, so a streaming loader does not
retain a second full copy of the layer.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from typing import Self

import torch
from sglang.srt.layers.moe.paged_moe.device_ops import (
    EventHandle,
    RuntimeDiskReadError,
    allocate_host_tensor_like,
    host_pin_memory_available,
)
from sglang.srt.layers.moe.paged_moe.telemetry import TelemetryCollector


class ExpertKey(tuple):
    """Identity of one routed expert, ``(layer_id, expert_id)``."""

    layer_id: int
    expert_id: int

    def __new__(cls, layer_id: int, expert_id: int) -> Self:
        if isinstance(layer_id, bool) or not isinstance(layer_id, int):
            raise TypeError(f"layer_id must be an int, got {type(layer_id).__name__}")
        if isinstance(expert_id, bool) or not isinstance(expert_id, int):
            raise TypeError(f"expert_id must be an int, got {type(expert_id).__name__}")
        return super().__new__(cls, (layer_id, expert_id))

    @property
    def layer_id(self) -> int:  # type: ignore[no-redef]
        return self[0]

    @property
    def expert_id(self) -> int:  # type: ignore[no-redef]
        return self[1]

    def __repr__(self) -> str:
        return f"ExpertKey(layer_id={self.layer_id}, expert_id={self.expert_id})"


class PageState(Enum):
    """Where an expert page sits in the offload pipeline."""

    HOST_ONLY = "host_only"
    PREFETCHING = "prefetching"
    PROBATION = "probation"
    PROTECTED = "protected"
    STAGING_D2D = "staging_d2d"


_RESIDENT_STATES = {
    PageState.PREFETCHING,
    PageState.PROBATION,
    PageState.PROTECTED,
    PageState.STAGING_D2D,
}


def tensor_nbytes(tensor: torch.Tensor) -> int:
    """Logical byte size of ``tensor`` (not the full base storage of a view)."""
    return int(tensor.numel() * tensor.element_size())


class ExpertPayload:
    """Named host tensors that make up one expert, plus their total byte size."""

    def __init__(self, tensors: dict[str, torch.Tensor], nbytes: int) -> None:
        self.tensors = tensors
        self.nbytes = int(nbytes)

    def __repr__(self) -> str:
        names = ",".join(sorted(self.tensors))
        return f"ExpertPayload(nbytes={self.nbytes}, tensors=[{names}])"


class PageEntry:
    """One resident or in-flight device page for an expert.

    ``prefetch_resolved`` and ``transfer_duration_ms`` are bookkeeping for
    prefetch accuracy and exposed-wait accounting. They are not part of the
    admission key.
    """

    def __init__(
        self,
        key: ExpertKey,
        slot_id: int | None,
        state: PageState,
        nbytes: int,
        pin_count: int = 0,
        speculative: bool = False,
        device_tensors: dict[str, torch.Tensor] | None = None,
        staging_slot: int | None = None,
        inflight_event: EventHandle | None = None,
        inflight_generation: int = 0,
        d2d_read_events: list[tuple[EventHandle, int]] | None = None,
        last_access_step: int = 0,
        hit_count: int = 0,
        heat_score: float = 0.0,
        prefetch_resolved: bool = False,
        transfer_duration_ms: float = 0.0,
    ) -> None:
        self.key = key
        self.slot_id = slot_id
        self.state = state
        self.nbytes = int(nbytes)
        self.pin_count = int(pin_count)
        self.speculative = bool(speculative)
        self.device_tensors = device_tensors
        self.staging_slot = staging_slot
        self.inflight_event = inflight_event
        # Checkout generation that owns ``inflight_event``. A later checkout of
        # the same pooled object is a different operation.
        self.inflight_generation = int(inflight_generation)
        # ``(event, pool_generation)`` for batch D2D reads of ``device_tensors``.
        # The generation is the pool checkout that recorded the copy. A later
        # checkout of the same object must not be treated as this read.
        self.d2d_read_events = [] if d2d_read_events is None else list(d2d_read_events)
        self.last_access_step = int(last_access_step)
        self.hit_count = int(hit_count)
        self.heat_score = float(heat_score)
        self.prefetch_resolved = bool(prefetch_resolved)
        self.transfer_duration_ms = float(transfer_duration_ms)

    @property
    def resident(self) -> bool:
        return self.state in _RESIDENT_STATES and self.device_tensors is not None


class HostExpertRegistry:
    """CPU-side store of expert weights, filled one expert at a time.

    After :meth:`finalize_loading`, :meth:`register_expert` is rejected and
    :meth:`record_disk_read_attempt` raises :class:`RuntimeDiskReadError` when
    runtime disk reads are forbidden. A rejected attempt increments
    ``disk_read_attempts`` but does not increment telemetry
    ``runtime_disk_reads``, because the read does not happen.
    """

    def __init__(
        self,
        pin_host_memory: bool = True,
        forbid_runtime_disk_reads: bool = True,
        telemetry: TelemetryCollector | None = None,
    ) -> None:
        self.pin_host_memory = bool(pin_host_memory)
        self.forbid_runtime_disk_reads = bool(forbid_runtime_disk_reads)
        self._telemetry = telemetry
        self._payloads: dict[ExpertKey, ExpertPayload] = {}
        self._by_layer: dict[int, list[int]] = {}
        self.current_host_bytes = 0
        self.peak_host_bytes = 0
        self.total_registered_bytes = 0
        self.disk_read_attempts = 0
        self.runtime_disk_reads = 0
        self._loading_finalized = False

    @property
    def loading_finalized(self) -> bool:
        return self._loading_finalized

    @property
    def layer_ids(self) -> list[int]:
        return sorted(self._by_layer)

    @property
    def max_expert_nbytes(self) -> int:
        if not self._payloads:
            return 0
        return max(payload.nbytes for payload in self._payloads.values())

    def num_experts(self, layer_id: int) -> int:
        return len(self._by_layer.get(layer_id, ()))

    def expert_ids(self, layer_id: int) -> list[int]:
        return list(self._by_layer.get(layer_id, ()))

    def contains(self, layer_id: int, expert_id: int) -> bool:
        return ExpertKey(layer_id, expert_id) in self._payloads

    def get(self, layer_id: int, expert_id: int) -> ExpertPayload:
        key = ExpertKey(layer_id, expert_id)
        try:
            return self._payloads[key]
        except KeyError as exc:
            raise KeyError(f"expert {key} is not registered") from exc

    def nbytes_of(self, layer_id: int, expert_id: int) -> int:
        return self.get(layer_id, expert_id).nbytes

    def record_disk_read_attempt(self) -> None:
        """Account for a disk read, or reject it once loading is frozen.

        Attempts before :meth:`finalize_loading` are ignored by the runtime
        counter (startup loads are not runtime reads). After finalize, a
        forbidden read raises and still counts as an attempt. A read that is
        allowed through increments ``runtime_disk_reads`` and telemetry.
        """
        self.disk_read_attempts += 1
        if not self._loading_finalized:
            return
        if self.forbid_runtime_disk_reads:
            raise RuntimeDiskReadError(
                "runtime disk read attempted after finalize_loading()"
            )
        self.runtime_disk_reads += 1
        if self._telemetry is not None:
            self._telemetry.add_runtime_disk_read()

    def finalize_loading(self) -> None:
        """Freeze the host store. Further registration is rejected."""
        self._loading_finalized = True

    def register_expert(
        self,
        layer_id: int,
        expert_id: int,
        tensors_or_loader: Mapping[str, torch.Tensor]
        | Callable[[], Mapping[str, torch.Tensor]],
    ) -> ExpertPayload:
        """Adopt one expert into the host store.

        A callable is treated as a loader and is invoked at most once, during
        the loading phase. The local reference to the source mapping is dropped
        before this method returns.
        """
        if self._loading_finalized:
            if callable(tensors_or_loader):
                self.record_disk_read_attempt()
            raise RuntimeDiskReadError(
                "expert registration is closed after finalize_loading()"
            )
        if isinstance(layer_id, bool) or not isinstance(layer_id, int) or layer_id < 0:
            raise ValueError(f"layer_id must be >= 0, got {layer_id}")
        if (
            isinstance(expert_id, bool)
            or not isinstance(expert_id, int)
            or expert_id < 0
        ):
            raise ValueError(f"expert_id must be >= 0, got {expert_id}")
        key = ExpertKey(layer_id, expert_id)
        if key in self._payloads:
            raise ValueError(f"expert {key} is already registered")

        if callable(tensors_or_loader):
            loaded = tensors_or_loader()
        else:
            loaded = tensors_or_loader
        try:
            if not isinstance(loaded, Mapping) or not loaded:
                raise ValueError("expert tensors must be a non-empty mapping")
            payload = self._ingest(loaded)
        finally:
            del loaded
        self._payloads[key] = payload
        self._by_layer.setdefault(layer_id, []).append(expert_id)
        return payload

    def register_layer_from_iterator(
        self,
        layer_id: int,
        expert_iter: Iterable[
            tuple[
                int,
                Mapping[str, torch.Tensor] | Callable[[], Mapping[str, torch.Tensor]],
            ]
        ],
    ) -> int:
        """Register experts yielded one at a time. Returns how many were added."""
        added = 0
        for expert_id, tensors_or_loader in expert_iter:
            self.register_expert(layer_id, int(expert_id), tensors_or_loader)
            added += 1
            del tensors_or_loader
        return added

    def _ingest(self, tensors: Mapping[str, torch.Tensor]) -> ExpertPayload:
        stored: dict[str, torch.Tensor] = {}
        retained = 0
        transient = 0
        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"expert tensor {name!r} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}"
                )
            kept, extra = self._retain_tensor(tensor)
            stored[name] = kept
            retained += tensor_nbytes(kept)
            transient += extra
        self.peak_host_bytes = max(
            self.peak_host_bytes, self.current_host_bytes + retained + transient
        )
        self.current_host_bytes += retained
        self.total_registered_bytes += retained
        self.peak_host_bytes = max(self.peak_host_bytes, self.current_host_bytes)
        return ExpertPayload(stored, retained)

    def _retain_tensor(self, tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Return ``(stored, transient_extra)``.

        ``transient_extra`` is the source size when a distinct copy is made
        while the caller still holds the source. Shared contiguous CPU storage
        contributes ``0``, so the high-water mark does not double.
        """
        source = tensor.detach()
        nbytes = tensor_nbytes(source)
        if source.device.type != "cpu":
            destination = torch.empty(
                tuple(source.shape), dtype=source.dtype, device="cpu"
            )
            destination.copy_(source)
            return destination, nbytes
        wants_pin = self.pin_host_memory and host_pin_memory_available()
        if wants_pin and not source.is_pinned():
            destination = allocate_host_tensor_like(
                tuple(source.shape), source.dtype, True
            )
            destination.copy_(source)
            return destination, nbytes
        if not source.is_contiguous():
            return source.contiguous(), nbytes
        return source, 0


class RequestState:
    """Pins held by one in-flight request.

    ``scope_depth`` counts nested :meth:`ExpertOffloadManager.begin_request`
    calls. Pins stay until the matching end brings the depth back to zero.
    """

    def __init__(
        self,
        request_id: str,
        active_pins: dict[ExpertKey, int] | None = None,
        created_at_ns: int | None = None,
        scope_depth: int = 0,
    ) -> None:
        self.request_id = request_id
        self.active_pins: dict[ExpertKey, int] = (
            {} if active_pins is None else active_pins
        )
        self.created_at_ns = (
            time.time_ns() if created_at_ns is None else int(created_at_ns)
        )
        self.scope_depth = int(scope_depth)


class LayerPageTable:
    """Expert id to :class:`PageEntry` for a single layer."""

    def __init__(self, layer_id: int) -> None:
        self.layer_id = int(layer_id)
        self.entries: dict[int, PageEntry] = {}

    def get(self, expert_id: int) -> PageEntry | None:
        return self.entries.get(expert_id)

    def insert(self, entry: PageEntry) -> None:
        if entry.key.layer_id != self.layer_id:
            raise ValueError(
                f"entry layer {entry.key.layer_id} does not match table {self.layer_id}"
            )
        self.entries[entry.key.expert_id] = entry

    def remove(self, expert_id: int) -> PageEntry | None:
        return self.entries.pop(expert_id, None)

    def __contains__(self, expert_id: object) -> bool:
        return expert_id in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def resident_count(self) -> int:
        return sum(
            1 for entry in self.entries.values() if entry.state in _RESIDENT_STATES
        )

    @property
    def pinned_count(self) -> int:
        return sum(1 for entry in self.entries.values() if entry.pin_count > 0)

    @property
    def speculative_count(self) -> int:
        return sum(1 for entry in self.entries.values() if entry.speculative)
