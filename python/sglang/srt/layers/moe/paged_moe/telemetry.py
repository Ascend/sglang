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
"""Thread-safe counters for paged expert offload.

``exposed_wait_time_ms`` and ``overlapped_transfer_time_ms`` are simulated
virtual time when the CPU virtual-clock backend is in use. On a real
accelerator, ``stream.wait_event`` only enqueues an asynchronous on-device
dependency, so that wait adds ``0`` host milliseconds. Decode ITL, steps/s,
and ``torch.npu.max_memory_allocated`` are measured on hardware by
``test_npu_paged_moe.py``.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, fields
from typing import Any


def _rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


@dataclass
class PagedMoEMetrics:
    """Point-in-time view of offload counters.

    ``cache_hit_rate`` is ``cache_hits / (cache_hits + cache_misses)`` and is
    ``0`` when nothing has been demanded. Prefetch copies are not misses.

    ``prefetch_accuracy`` is
    ``prefetches_hit / (prefetches_hit + useless_prefetches)``. In-flight
    prefetches that have not been consumed or discarded yet are excluded, so
    the ratio only covers resolved predictions. It is ``0`` when no prefetch
    has been resolved.
    """

    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    prefetches_issued: int = 0
    prefetches_hit: int = 0
    useless_prefetches: int = 0
    prefetches_throttled: int = 0
    prefetch_accuracy: float = 0.0
    h2d_bytes: int = 0
    h2d_transfers: int = 0
    d2d_bytes: int = 0
    d2d_transfers: int = 0
    # CPU virtual-clock mode stores simulated milliseconds. Accelerator
    # stream waits are asynchronous and contribute 0 host milliseconds.
    exposed_wait_time_ms: float = 0.0
    overlapped_transfer_time_ms: float = 0.0
    peak_device_memory_bytes: int = 0
    current_device_memory_bytes: int = 0
    runtime_disk_reads: int = 0
    evictions_probation: int = 0
    evictions_protected_demotions: int = 0

    def recompute_rates(self) -> None:
        self.cache_hit_rate = _rate(
            self.cache_hits, self.cache_hits + self.cache_misses
        )
        self.prefetch_accuracy = _rate(
            self.prefetches_hit, self.prefetches_hit + self.useless_prefetches
        )


class TelemetryCollector:
    """Accumulate paged-MoE counters under a re-entrant lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._metrics = PagedMoEMetrics()

    def _touch(self) -> PagedMoEMetrics:
        self._metrics.recompute_rates()
        return self._metrics

    def add_cache_hit(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.cache_hits += n
            self._touch()

    def add_cache_miss(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.cache_misses += n
            self._touch()

    def add_prefetch_issued(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.prefetches_issued += n
            self._touch()

    def add_prefetch_hit(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.prefetches_hit += n
            self._touch()

    def add_useless_prefetch(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.useless_prefetches += n
            self._touch()

    def add_prefetch_throttled(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.prefetches_throttled += n
            self._touch()

    def add_h2d(self, nbytes: int, transfers: int = 1) -> None:
        with self._lock:
            self._metrics.h2d_bytes += int(nbytes)
            self._metrics.h2d_transfers += int(transfers)
            self._touch()

    def add_d2d(self, nbytes: int, transfers: int = 1) -> None:
        with self._lock:
            self._metrics.d2d_bytes += int(nbytes)
            self._metrics.d2d_transfers += int(transfers)
            self._touch()

    def add_exposed_wait(self, milliseconds: float) -> None:
        if milliseconds <= 0.0:
            return
        with self._lock:
            self._metrics.exposed_wait_time_ms += float(milliseconds)
            self._touch()

    def add_overlapped(self, milliseconds: float) -> None:
        if milliseconds <= 0.0:
            return
        with self._lock:
            self._metrics.overlapped_transfer_time_ms += float(milliseconds)
            self._touch()

    def note_device_memory(self, current_bytes: int) -> None:
        """Record the resident device footprint and raise the high-water mark."""
        current = int(current_bytes)
        if current < 0:
            raise ValueError(f"current_bytes must be >= 0, got {current}")
        with self._lock:
            self._metrics.current_device_memory_bytes = current
            self._metrics.peak_device_memory_bytes = max(
                self._metrics.peak_device_memory_bytes, current
            )
            self._touch()

    def add_runtime_disk_read(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.runtime_disk_reads += n
            self._touch()

    def add_eviction_probation(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.evictions_probation += n
            self._touch()

    def add_protected_demotion(self, n: int = 1) -> None:
        with self._lock:
            self._metrics.evictions_protected_demotions += n
            self._touch()

    def snapshot(self) -> PagedMoEMetrics:
        """Return a detached copy of the counters."""
        with self._lock:
            self._touch()
            copied = PagedMoEMetrics(
                **{
                    field.name: getattr(self._metrics, field.name)
                    for field in fields(self._metrics)
                }
            )
            return copied

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            self._touch()
            return asdict(self.snapshot())

    def format_report(self, title: str = "PagedMoE Telemetry") -> str:
        metrics = self.snapshot()
        rows = [
            title,
            f"cache_hits: {metrics.cache_hits}",
            f"cache_misses: {metrics.cache_misses}",
            f"cache_hit_rate: {metrics.cache_hit_rate:.6f}",
            f"prefetches_issued: {metrics.prefetches_issued}",
            f"prefetches_hit: {metrics.prefetches_hit}",
            f"useless_prefetches: {metrics.useless_prefetches}",
            f"prefetches_throttled: {metrics.prefetches_throttled}",
            f"prefetch_accuracy: {metrics.prefetch_accuracy:.6f}",
            f"h2d_bytes: {metrics.h2d_bytes}",
            f"h2d_transfers: {metrics.h2d_transfers}",
            f"d2d_bytes: {metrics.d2d_bytes}",
            f"d2d_transfers: {metrics.d2d_transfers}",
            f"exposed_wait_time_ms: {metrics.exposed_wait_time_ms:.6f}",
            f"overlapped_transfer_time_ms: {metrics.overlapped_transfer_time_ms:.6f}",
            f"peak_device_memory_bytes: {metrics.peak_device_memory_bytes}",
            f"current_device_memory_bytes: {metrics.current_device_memory_bytes}",
            f"runtime_disk_reads: {metrics.runtime_disk_reads}",
            f"evictions_probation: {metrics.evictions_probation}",
            f"evictions_protected_demotions: {metrics.evictions_protected_demotions}",
        ]
        return "\n".join(rows) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._metrics = PagedMoEMetrics()
