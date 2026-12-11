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
"""Device-agnostic streams, events, and host allocation.

The CPU backend keeps a virtual clock instead of sleeping. Copies update that
clock and complete only when the clock reaches the copy's finish time, so unit
tests can assert both exposed-wait reduction and that the compute stream was
not synchronized. Set ``auto_complete_events=False`` (or construct a
:class:`CPUEventHandle` with ``pending=True``) to keep a recorded event
incomplete until :meth:`CPUEventHandle.mark_completed` or
:meth:`CPUEventHandle.synchronize`.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence

import torch

_STREAM_IDS = itertools.count(1)


class PagedMoEError(RuntimeError):
    """Base error for paged expert offload."""


class CacheBudgetExceededError(PagedMoEError):
    """A single expert, or the resident set, does not fit in the device budget."""


class AllPagesPinnedError(PagedMoEError):
    """Demand admission needs eviction, but every resident page is pinned."""


class EventPoolExhaustedError(PagedMoEError):
    """Every pooled event is still in use and incomplete, and the pool is at its cap."""


class RuntimeDiskReadError(PagedMoEError):
    """A disk read or a late registration was attempted after loading was frozen."""


class VirtualClock:
    """Monotonic logical time in milliseconds, shared by a CPU backend."""

    def __init__(self) -> None:
        self.now_ms: float = 0.0

    def advance_to(self, time_ms: float) -> None:
        if time_ms > self.now_ms:
            self.now_ms = float(time_ms)


class EventHandle(ABC):
    """Completion token recorded on a stream and waited on by another."""

    def reset_for_reuse(self) -> None:
        """Return the event to an idle, reusable state. Idle events query true."""
        return

    @property
    def completed(self) -> bool:
        return self.query()

    @property
    def recorded(self) -> bool:
        """True after a successful :meth:`record` that has not been reset.

        Synchronizing an unrecorded accelerator event does not wait for copies
        queued on a transfer stream.
        """
        return False

    @abstractmethod
    def record(self, stream: StreamHandle) -> None:
        """Mark the event as completing after ``stream``'s queued work."""

    @abstractmethod
    def query(self) -> bool:
        """Return whether the recorded work has completed."""

    @abstractmethod
    def synchronize(self) -> None:
        """Block until the event has completed."""

    @abstractmethod
    def wait_on_stream(self, stream: StreamHandle) -> float:
        """Make ``stream`` wait for this event. Return exposed wait in ms."""

    @abstractmethod
    def mark_completed(self) -> None:
        """Force the event to report completion without advancing virtual time."""


class StreamHandle(ABC):
    """Ordering context for copies and compute."""

    name: str
    stream_id: int
    closed: bool

    @abstractmethod
    def wait_event(self, event: EventHandle) -> float:
        """Wait for ``event``. Return how long the wait exposed, in ms."""

    @abstractmethod
    def wait_stream(self, other: StreamHandle) -> None:
        """Wait until ``other``'s previously queued work is ordered before us."""

    @abstractmethod
    def synchronize(self) -> None:
        """Block until this stream's queued work has finished."""

    @abstractmethod
    def record_copy(self, kind: str, nbytes: int) -> float:
        """Enqueue a copy of ``nbytes``. Return the copy's own duration in ms."""

    def advance_work(self, duration_ms: float) -> None:
        """Occupy the stream for ``duration_ms`` of compute. CPU backend only."""
        del duration_ms

    def close(self) -> None:
        self.closed = True


class CPUEventHandle(EventHandle):
    """CPU event whose completion is a flag on the shared virtual clock.

    An event that has not been recorded queries as complete so a pool may hand
    it out. After :meth:`record`, the event stays complete when
    ``auto_complete`` is set and the virtual clock has already reached the
    stream's ready time. With ``auto_complete=False`` or ``pending=True`` the
    event stays incomplete until :meth:`mark_completed` or :meth:`synchronize`,
    which is what the pool uses to prove it will not recycle a live event.
    """

    def __init__(
        self,
        auto_complete: bool = True,
        pending: bool = False,
        clock: VirtualClock | None = None,
    ) -> None:
        if pending:
            auto_complete = False
        self.auto_complete = auto_complete
        self.clock = clock if clock is not None else VirtualClock()
        self._recorded = False
        self._forced_complete = False
        self.complete_at_ms = 0.0
        self.last_wait_ms = 0.0

    def reset_for_reuse(self) -> None:
        self._recorded = False
        self._forced_complete = False
        self.complete_at_ms = 0.0
        self.last_wait_ms = 0.0

    @property
    def completed(self) -> bool:
        return self.query()

    @property
    def recorded(self) -> bool:
        return self._recorded

    @completed.setter
    def completed(self, value: bool) -> None:
        if value:
            self.mark_completed()
            return
        self._forced_complete = False
        self._recorded = True
        self.auto_complete = False

    def record(self, stream: StreamHandle) -> None:
        self._recorded = True
        self._forced_complete = False
        ready = getattr(stream, "ready_ms", None)
        if ready is None:
            ready = self.clock.now_ms
        self.complete_at_ms = float(ready)
        stream_clock = getattr(stream, "clock", None)
        if stream_clock is not None:
            self.clock = stream_clock

    def query(self) -> bool:
        if self._forced_complete or not self._recorded:
            return True
        if not self.auto_complete:
            return False
        return self.complete_at_ms <= self.clock.now_ms + 1e-12

    def synchronize(self) -> None:
        if self._recorded and self.complete_at_ms > self.clock.now_ms:
            self.clock.advance_to(self.complete_at_ms)
        self._forced_complete = True

    def wait_on_stream(self, stream: StreamHandle) -> float:
        clock = getattr(stream, "clock", None) or self.clock
        now = clock.now_ms
        if self.query():
            self.last_wait_ms = 0.0
            ready = getattr(stream, "ready_ms", None)
            if ready is not None:
                stream.ready_ms = max(float(ready), now)
            return 0.0
        target = self.complete_at_ms
        wait = max(0.0, target - now)
        if target > now:
            clock.advance_to(target)
        if hasattr(stream, "ready_ms"):
            stream.ready_ms = max(float(stream.ready_ms), clock.now_ms)
        self.clock = clock
        self._forced_complete = True
        self.last_wait_ms = wait
        return wait

    def mark_completed(self) -> None:
        self._forced_complete = True


class CPUStreamHandle(StreamHandle):
    """CPU stream that orders work on a :class:`VirtualClock`."""

    def __init__(
        self,
        name: str,
        clock: VirtualClock,
        bandwidth_lookup: CPUDeviceBackend | None = None,
        stream_id: int | None = None,
    ) -> None:
        self.name = name
        self.clock = clock
        self.stream_id = int(stream_id) if stream_id is not None else next(_STREAM_IDS)
        self.closed = False
        self.ready_ms = 0.0
        self.synchronize_count = 0
        self.copies: list[tuple[str, int]] = []
        self._backend = bandwidth_lookup

    def _check_open(self) -> None:
        if self.closed:
            raise PagedMoEError(f"stream {self.name!r} is closed")

    def wait_event(self, event: EventHandle) -> float:
        self._check_open()
        return float(event.wait_on_stream(self))

    def wait_stream(self, other: StreamHandle) -> None:
        self._check_open()
        other_ready = getattr(other, "ready_ms", None)
        if other_ready is not None:
            self.ready_ms = max(self.ready_ms, float(other_ready))
            return
        other.synchronize()

    def synchronize(self) -> None:
        self._check_open()
        self.synchronize_count += 1
        if self.ready_ms > self.clock.now_ms:
            self.clock.advance_to(self.ready_ms)
        self.ready_ms = max(self.ready_ms, self.clock.now_ms)

    def record_copy(self, kind: str, nbytes: int) -> float:
        self._check_open()
        nbytes = int(nbytes)
        if nbytes < 0:
            raise ValueError(f"nbytes must be >= 0, got {nbytes}")
        duration = 0.0
        if self._backend is not None:
            duration = self._backend.transfer_duration_ms(kind, nbytes)
        start = max(self.ready_ms, self.clock.now_ms)
        self.ready_ms = start + duration
        self.copies.append((kind, nbytes))
        return duration

    def advance_work(self, duration_ms: float) -> None:
        self._check_open()
        if duration_ms < 0.0:
            raise ValueError(f"duration_ms must be >= 0, got {duration_ms}")
        start = max(self.ready_ms, self.clock.now_ms)
        self.ready_ms = start + float(duration_ms)
        self.clock.advance_to(self.ready_ms)

    def close(self) -> None:
        self.closed = True


class TorchAcceleratorEventHandle(EventHandle):
    """Event from ``torch.get_device_module(device).Event()``."""

    def __init__(self, event: object) -> None:
        self.raw = event
        self._recorded = False
        self._forced_complete = False
        self.last_wait_ms = 0.0
        self.auto_complete = True

    def reset_for_reuse(self) -> None:
        self._recorded = False
        self._forced_complete = False
        self.last_wait_ms = 0.0

    @property
    def recorded(self) -> bool:
        return self._recorded

    def record(self, stream: StreamHandle) -> None:
        raw_stream = getattr(stream, "raw", None)
        if raw_stream is None:
            raise PagedMoEError("accelerator event requires an accelerator stream")
        self.raw.record(raw_stream)
        self._recorded = True
        self._forced_complete = False

    def query(self) -> bool:
        if self._forced_complete or not self._recorded:
            return True
        return bool(self.raw.query())

    def synchronize(self) -> None:
        self.raw.synchronize()
        self._forced_complete = True

    def wait_on_stream(self, stream: StreamHandle) -> float:
        """Enqueue an asynchronous device wait. Return ``0.0`` host milliseconds.

        ``stream.wait_event`` only orders work on the device. The Python time
        spent enqueueing it is not exposed wait. Non-zero wait milliseconds
        come from the CPU virtual-clock backend, which models simulated
        transfer time, or from a completed hardware timing pair. This handle
        does not invent that pair.
        """
        raw_stream = getattr(stream, "raw", None)
        if raw_stream is None:
            raise PagedMoEError("accelerator event cannot wait on this stream")
        if self.query():
            self.last_wait_ms = 0.0
            return 0.0
        try:
            self.raw.wait(raw_stream)
        except TypeError:
            raw_stream.wait_event(self.raw)
        # Leave completion to raw.query() so the pool cannot recycle an event
        # the accelerator has not finished. Do not report enqueue overhead.
        self.last_wait_ms = 0.0
        return 0.0

    def mark_completed(self) -> None:
        self.synchronize()


class TorchAcceleratorStreamHandle(StreamHandle):
    """Stream from ``torch.get_device_module(device).Stream``."""

    def __init__(self, raw: object, name: str, stream_id: int | None = None) -> None:
        self.raw = raw
        self.name = name
        self.stream_id = int(stream_id) if stream_id is not None else next(_STREAM_IDS)
        self.closed = False
        self.synchronize_count = 0
        self.copies: list[tuple[str, int]] = []

    def _check_open(self) -> None:
        if self.closed:
            raise PagedMoEError(f"stream {self.name!r} is closed")

    def wait_event(self, event: EventHandle) -> float:
        self._check_open()
        return float(event.wait_on_stream(self))

    def wait_stream(self, other: StreamHandle) -> None:
        self._check_open()
        raw_other = getattr(other, "raw", None)
        if raw_other is not None and hasattr(self.raw, "wait_stream"):
            self.raw.wait_stream(raw_other)
            return
        other.synchronize()

    def synchronize(self) -> None:
        self._check_open()
        self.synchronize_count += 1
        self.raw.synchronize()

    def record_copy(self, kind: str, nbytes: int) -> float:
        self._check_open()
        self.copies.append((str(kind), int(nbytes)))
        return 0.0

    def close(self) -> None:
        self.closed = True


def is_npu_device(device: torch.device) -> bool:
    """Return whether ``device`` addresses an Ascend NPU."""
    return device.type == "npu"


_PIN_PROBE_ERRORS = (AttributeError, RuntimeError, OSError, TypeError, ValueError)


def _cuda_pin_available() -> bool:
    try:
        is_available = getattr(torch.cuda, "is_available", None)
        if is_available is None:
            return False
        return bool(is_available())
    except _PIN_PROBE_ERRORS:
        return False


def _npu_pin_available() -> bool:
    npu = getattr(torch, "npu", None)
    npu_ready = False
    if npu is not None:
        try:
            npu_ready = bool(npu.is_available())
        except _PIN_PROBE_ERRORS:
            npu_ready = False
    if npu_ready:
        return True
    try:
        import torch_npu as torch_npu_module
    except ImportError:
        return False
    if torch_npu_module is None:
        return False
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_available())
    except _PIN_PROBE_ERRORS:
        return False


def host_pin_memory_available() -> bool:
    """Return whether pinned host allocations are supported on this process."""
    return _cuda_pin_available() or _npu_pin_available()


def allocate_host_tensor_like(
    shape: Sequence[int],
    dtype: torch.dtype,
    pin_memory: bool,
) -> torch.Tensor:
    """Allocate a CPU tensor, pinning it when the accelerator supports that.

    macOS and other CPU-only builds fall back to an ordinary CPU tensor. This
    function never calls ``os.memfd_create``.
    """
    if pin_memory and host_pin_memory_available():
        try:
            return torch.empty(tuple(shape), dtype=dtype, pin_memory=True)
        except (RuntimeError, OSError, NotImplementedError):
            pass
    return torch.empty(tuple(shape), dtype=dtype, device="cpu")


def async_copy_tensor(
    src: torch.Tensor,
    dst: torch.Tensor,
    stream: StreamHandle,
    backend: DeviceBackend | None = None,
) -> None:
    """Copy ``src`` into ``dst`` on ``stream``.

    CPU streams copy immediately. Completion timing stays on the virtual clock
    via :meth:`StreamHandle.record_copy`. Accelerator streams issue
    ``copy_`` with ``non_blocking=True`` inside the device stream context.
    """
    del backend
    if dst.shape != src.shape:
        raise PagedMoEError(
            f"copy shape mismatch: src {tuple(src.shape)} dst {tuple(dst.shape)}"
        )
    if dst.dtype != src.dtype:
        raise PagedMoEError(f"copy dtype mismatch: src {src.dtype} dst {dst.dtype}")
    raw_stream = getattr(stream, "raw", None)
    if raw_stream is None or isinstance(stream, CPUStreamHandle):
        dst.copy_(src)
        return
    module = torch.get_device_module(dst.device)
    with module.stream(raw_stream):
        dst.copy_(src, non_blocking=True)


class DeviceBackend(ABC):
    """Factory for events, streams, and device tensors."""

    device: torch.device

    @property
    def is_cpu(self) -> bool:
        return self.device.type == "cpu"

    @abstractmethod
    def create_event(self) -> EventHandle:
        """Allocate one event."""

    @abstractmethod
    def create_stream(self, name: str) -> StreamHandle:
        """Allocate a named stream."""

    @abstractmethod
    def current_stream(self) -> StreamHandle:
        """Return the stream used for compute."""

    @abstractmethod
    def allocate_device_tensor(
        self, shape: Sequence[int], dtype: torch.dtype
    ) -> torch.Tensor:
        """Allocate an uninitialized tensor on this backend's device."""

    def transfer_duration_ms(self, kind: str, nbytes: int) -> float:
        del kind, nbytes
        return 0.0

    def synchronize(self) -> None:
        return None


class CPUDeviceBackend(DeviceBackend):
    """CPU stand-in with a deterministic virtual transfer clock.

    ``h2d_bandwidth_bytes_per_ms`` and ``d2d_bandwidth_bytes_per_ms`` of ``0``
    complete copies at the current logical time. A positive bandwidth schedules
    completion in the future without blocking the caller. ``auto_complete_events``
    mirrors :class:`CPUEventHandle`.
    """

    def __init__(
        self,
        h2d_bandwidth_bytes_per_ms: float = 0.0,
        d2d_bandwidth_bytes_per_ms: float = 0.0,
        auto_complete_events: bool = True,
        clock: VirtualClock | None = None,
    ) -> None:
        if h2d_bandwidth_bytes_per_ms < 0.0 or d2d_bandwidth_bytes_per_ms < 0.0:
            raise ValueError("bandwidth must be >= 0")
        self.device = torch.device("cpu")
        self.h2d_bandwidth_bytes_per_ms = float(h2d_bandwidth_bytes_per_ms)
        self.d2d_bandwidth_bytes_per_ms = float(d2d_bandwidth_bytes_per_ms)
        self.auto_complete_events = bool(auto_complete_events)
        self.clock = clock if clock is not None else VirtualClock()

    def bandwidth_for(self, kind: str) -> float:
        if kind == "d2d":
            return self.d2d_bandwidth_bytes_per_ms
        return self.h2d_bandwidth_bytes_per_ms

    def transfer_duration_ms(self, kind: str, nbytes: int) -> float:
        bandwidth = self.bandwidth_for(kind)
        if bandwidth <= 0.0 or nbytes <= 0:
            return 0.0
        return float(nbytes) / bandwidth

    def create_event(self) -> CPUEventHandle:
        return CPUEventHandle(
            auto_complete=self.auto_complete_events,
            clock=self.clock,
        )

    def create_stream(self, name: str) -> CPUStreamHandle:
        return CPUStreamHandle(name=name, clock=self.clock, bandwidth_lookup=self)

    def current_stream(self) -> CPUStreamHandle:
        return self.create_stream("compute")

    def allocate_device_tensor(
        self, shape: Sequence[int], dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.empty(tuple(shape), dtype=dtype, device=self.device)


class TorchAcceleratorBackend(DeviceBackend):
    """CUDA or Ascend NPU backend built on ``torch.get_device_module``."""

    def __init__(self, device: str | torch.device) -> None:
        self.device = torch.device(device)
        if self.device.type == "cpu":
            raise ValueError("TorchAcceleratorBackend requires a non-CPU device")
        try:
            self.module = torch.get_device_module(self.device)
        except Exception as exc:
            raise PagedMoEError(f"no torch device module for {self.device}") from exc
        self.is_npu = is_npu_device(self.device)
        self.is_cuda = self.device.type == "cuda"

    def create_event(self) -> TorchAcceleratorEventHandle:
        try:
            event = self.module.Event()
        except TypeError:
            event = self.module.Event(enable_timing=False)
        return TorchAcceleratorEventHandle(event)

    def _new_raw_stream(self) -> object:
        try:
            return self.module.Stream(device=self.device)
        except TypeError:
            return self.module.Stream()

    def create_stream(self, name: str) -> TorchAcceleratorStreamHandle:
        return TorchAcceleratorStreamHandle(self._new_raw_stream(), name)

    def current_stream(self) -> TorchAcceleratorStreamHandle:
        current = getattr(self.module, "current_stream", None)
        raw = None
        if current is not None:
            try:
                raw = current(self.device)
            except TypeError:
                raw = current()
        if raw is None:
            raw = self._new_raw_stream()
        return TorchAcceleratorStreamHandle(raw, "compute")

    def allocate_device_tensor(
        self, shape: Sequence[int], dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.empty(tuple(shape), dtype=dtype, device=self.device)

    def synchronize(self) -> None:
        synchronize = getattr(self.module, "synchronize", None)
        if synchronize is None:
            return
        try:
            synchronize(self.device)
        except TypeError:
            synchronize()


def get_device_backend(
    device: str | torch.device,
    **kwargs: object,
) -> DeviceBackend:
    """Return a CPU or accelerator backend for ``device``.

    Extra keyword arguments are forwarded to :class:`CPUDeviceBackend` when the
    device is CPU (bandwidth and ``auto_complete_events``).
    """
    resolved = device if isinstance(device, torch.device) else torch.device(device)
    if resolved.type == "cpu":
        return CPUDeviceBackend(**kwargs)  # type: ignore[arg-type]
    return TorchAcceleratorBackend(resolved)


class EventPool:
    """Fixed-growth pool that never recycles an incomplete event.

    Completed in-use events are reclaimed via :meth:`EventHandle.query` before
    the pool decides it is exhausted. An event whose ``query()`` is false is
    left in the in-use set and is not returned.
    """

    def __init__(
        self,
        backend: DeviceBackend,
        initial_size: int = 16,
        max_size: int = 256,
    ) -> None:
        if initial_size < 1:
            raise ValueError(f"initial_size must be >= 1, got {initial_size}")
        if max_size < initial_size:
            raise ValueError(
                f"max_size must be >= initial_size ({initial_size}), got {max_size}"
            )
        self.backend = backend
        self.initial_size = int(initial_size)
        self.max_size = int(max_size)
        self._free: deque[EventHandle] = deque()
        self._in_use: list[EventHandle] = []
        self._total_created = 0
        self.reuse_count = 0
        self._handed_out: set[int] = set()
        self.closed = False
        for _ in range(self.initial_size):
            self._free.append(self._create_event())

    def _create_event(self) -> EventHandle:
        event = self.backend.create_event()
        self._total_created += 1
        return event

    @property
    def total_created(self) -> int:
        return self._total_created

    @property
    def in_use_count(self) -> int:
        return len(self._in_use)

    @property
    def free_count(self) -> int:
        return len(self._free)

    def reclaim_completed(self) -> int:
        """Move completed in-use events back to the free list."""
        if self.closed:
            return 0
        still_in_use: list[EventHandle] = []
        reclaimed = 0
        for event in self._in_use:
            if event.query():
                self._free.append(event)
                reclaimed += 1
            else:
                still_in_use.append(event)
        self._in_use = still_in_use
        return reclaimed

    def _checkout(self, event: EventHandle) -> EventHandle:
        if not event.query():
            raise PagedMoEError("refusing to hand out an event whose query() is false")
        event.reset_for_reuse()
        if not event.query():
            raise PagedMoEError("event remained incomplete after reset")
        # A page may still name this object after the previous copy completed.
        # Bump the generation so that stale page token cannot sync or release
        # the operation that owns the event now.
        event.pool_generation = int(getattr(event, "pool_generation", 0)) + 1
        ident = id(event)
        if ident in self._handed_out:
            self.reuse_count += 1
        else:
            self._handed_out.add(ident)
        self._in_use.append(event)
        return event

    def acquire(self) -> EventHandle:
        """Take a completed event, growing the pool up to ``max_size``."""
        if self.closed:
            raise PagedMoEError("EventPool is closed")
        self.reclaim_completed()
        while self._free:
            event = self._free.popleft()
            if not event.query():
                self._in_use.append(event)
                continue
            return self._checkout(event)
        if self._total_created < self.max_size:
            return self._checkout(self._create_event())
        raise EventPoolExhaustedError(
            "event pool exhausted: "
            f"in_use={self.in_use_count} free={self.free_count} "
            f"created={self._total_created} max={self.max_size}"
        )

    def release(self, event: EventHandle) -> None:
        """Return ``event`` to the free list if it is complete.

        An incomplete event stays in use. The next :meth:`acquire` reclaims it
        only after ``query()`` becomes true.
        """
        if self.closed:
            return
        try:
            self._in_use.remove(event)
        except ValueError:
            return
        if not event.query():
            self._in_use.append(event)
            return
        self._free.append(event)

    def close(self) -> None:
        """Synchronize outstanding events and drop the in-use set.

        A second call is a no-op. After close, ``in_use_count`` is ``0``.
        """
        if self.closed:
            return
        for event in list(self._in_use):
            event.synchronize()
        self.reclaim_completed()
        if self._in_use:
            raise PagedMoEError(
                f"event leak: {self.in_use_count} events still in use after close"
            )
        self.closed = True


class StreamPool:
    """Compute stream plus dedicated H2D and D2D transfer streams.

    :meth:`close` is idempotent and leaves ``active_stream_count`` at ``0``.
    """

    def __init__(self, backend: DeviceBackend) -> None:
        self.backend = backend
        self.compute_stream = backend.current_stream()
        self.h2d_stream = backend.create_stream("h2d")
        self.d2d_stream = backend.create_stream("d2d")
        self._streams: list[StreamHandle] = [
            self.compute_stream,
            self.h2d_stream,
            self.d2d_stream,
        ]
        self._closed = False

    @property
    def active_stream_count(self) -> int:
        return sum(1 for stream in self._streams if not stream.closed)

    @property
    def closed(self) -> bool:
        return self._closed

    def create_transfer_stream(self, name: str) -> StreamHandle:
        """Open an additional transfer stream tracked by this pool."""
        if self._closed:
            raise PagedMoEError("StreamPool is closed")
        stream = self.backend.create_stream(name)
        self._streams.append(stream)
        return stream

    def close(self) -> None:
        """Synchronize and close every stream. Safe to call twice."""
        if self._closed:
            return
        for stream in self._streams:
            if stream.closed:
                continue
            stream.synchronize()
            stream.close()
        self._closed = True
        if self.active_stream_count != 0:
            raise PagedMoEError(
                f"stream leak: {self.active_stream_count} streams still active"
            )
