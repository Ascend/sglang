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
"""Configuration for the generic paged-expert offload manager."""

from __future__ import annotations

import numbers
from dataclasses import dataclass

import torch


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


@dataclass
class PagedMoEConfig:
    """Hard limits and knobs for :class:`ExpertOffloadManager`.

    ``device_memory_budget_bytes`` is a hard cap. Resident expert pages plus
    any D2D staging buffers must stay within it. ``protected_ratio`` splits the
    budget that remains after staging reservation into a protected segment and
    a probation segment (probation may borrow unused protected capacity, but
    the sum may not exceed the effective budget).

    Bandwidth fields are optional deterministic timing hooks for the CPU
    backend. A value of ``0`` means the simulated copy completes immediately.
    A positive value is bytes per millisecond on the virtual clock, so tests
    can measure exposed wait without sleeping.
    """

    device_memory_budget_bytes: int
    protected_ratio: float = 0.6
    prefetch_pollution_cap_ratio: float = 0.25
    max_prefetches_per_layer: int = 2
    max_inflight_h2d_bytes: int = 256 * 1024 * 1024
    min_prefetch_confidence: float = 0.15
    enable_prefetch: bool = True
    enable_d2d_staging: bool = True
    d2d_staging_slots: int = 2
    pin_host_memory: bool = True
    event_pool_initial_size: int = 16
    event_pool_max_size: int = 256
    forbid_runtime_disk_reads: bool = True
    heat_ema_decay: float = 0.9
    device: str | torch.device = "cpu"
    h2d_bandwidth_bytes_per_ms: float = 0.0
    d2d_bandwidth_bytes_per_ms: float = 0.0
    auto_complete_events: bool = True

    def __post_init__(self) -> None:
        budget = _require_int(
            "device_memory_budget_bytes", self.device_memory_budget_bytes
        )
        if budget <= 0:
            raise ValueError(f"device_memory_budget_bytes must be > 0, got {budget}")
        self.device_memory_budget_bytes = budget

        protected = _require_real("protected_ratio", self.protected_ratio)
        if not 0.0 < protected < 1.0:
            raise ValueError(
                f"protected_ratio must be in (0, 1), got {self.protected_ratio}"
            )
        self.protected_ratio = protected

        pollution = _require_real(
            "prefetch_pollution_cap_ratio", self.prefetch_pollution_cap_ratio
        )
        if not 0.0 <= pollution <= 1.0:
            raise ValueError(
                "prefetch_pollution_cap_ratio must be in [0, 1], "
                f"got {self.prefetch_pollution_cap_ratio}"
            )
        self.prefetch_pollution_cap_ratio = pollution

        max_prefetches = _require_int(
            "max_prefetches_per_layer", self.max_prefetches_per_layer
        )
        if max_prefetches < 0:
            raise ValueError(
                f"max_prefetches_per_layer must be >= 0, got {max_prefetches}"
            )
        self.max_prefetches_per_layer = max_prefetches

        inflight = _require_int("max_inflight_h2d_bytes", self.max_inflight_h2d_bytes)
        if inflight <= 0:
            raise ValueError(f"max_inflight_h2d_bytes must be > 0, got {inflight}")
        self.max_inflight_h2d_bytes = inflight

        confidence = _require_real(
            "min_prefetch_confidence", self.min_prefetch_confidence
        )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                "min_prefetch_confidence must be in [0, 1], "
                f"got {self.min_prefetch_confidence}"
            )
        self.min_prefetch_confidence = confidence

        self.enable_prefetch = _require_bool("enable_prefetch", self.enable_prefetch)
        self.enable_d2d_staging = _require_bool(
            "enable_d2d_staging", self.enable_d2d_staging
        )

        slots = _require_int("d2d_staging_slots", self.d2d_staging_slots)
        if slots < 0:
            raise ValueError(f"d2d_staging_slots must be >= 0, got {slots}")
        self.d2d_staging_slots = slots

        self.pin_host_memory = _require_bool("pin_host_memory", self.pin_host_memory)

        initial = _require_int("event_pool_initial_size", self.event_pool_initial_size)
        if initial < 1:
            raise ValueError(f"event_pool_initial_size must be >= 1, got {initial}")
        self.event_pool_initial_size = initial

        maximum = _require_int("event_pool_max_size", self.event_pool_max_size)
        if maximum < self.event_pool_initial_size:
            raise ValueError(
                "event_pool_max_size must be >= event_pool_initial_size "
                f"({self.event_pool_initial_size}), got {maximum}"
            )
        self.event_pool_max_size = maximum

        self.forbid_runtime_disk_reads = _require_bool(
            "forbid_runtime_disk_reads", self.forbid_runtime_disk_reads
        )

        decay = _require_real("heat_ema_decay", self.heat_ema_decay)
        if not 0.0 <= decay < 1.0:
            raise ValueError(
                f"heat_ema_decay must be in [0, 1), got {self.heat_ema_decay}"
            )
        self.heat_ema_decay = decay

        if not isinstance(self.device, (str, torch.device)):
            raise TypeError(
                "device must be a str or torch.device, "
                f"got {type(self.device).__name__}"
            )
        try:
            torch.device(self.device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"invalid device {self.device!r}") from exc

        h2d_bw = _require_real(
            "h2d_bandwidth_bytes_per_ms", self.h2d_bandwidth_bytes_per_ms
        )
        if h2d_bw < 0.0:
            raise ValueError(f"h2d_bandwidth_bytes_per_ms must be >= 0, got {h2d_bw}")
        self.h2d_bandwidth_bytes_per_ms = h2d_bw

        d2d_bw = _require_real(
            "d2d_bandwidth_bytes_per_ms", self.d2d_bandwidth_bytes_per_ms
        )
        if d2d_bw < 0.0:
            raise ValueError(f"d2d_bandwidth_bytes_per_ms must be >= 0, got {d2d_bw}")
        self.d2d_bandwidth_bytes_per_ms = d2d_bw

        self.auto_complete_events = _require_bool(
            "auto_complete_events", self.auto_complete_events
        )

    @property
    def normalized_device(self) -> torch.device:
        """Return ``device`` as a :class:`torch.device`."""
        if isinstance(self.device, torch.device):
            return self.device
        return torch.device(self.device)
