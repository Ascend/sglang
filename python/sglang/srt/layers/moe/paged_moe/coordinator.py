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
"""Multi-device expert-cache budget coordination.

:class:`HeatLoadBudgetCoordinator` gives every device ``min_budget_per_device``
and splits the remainder in proportion to

    weight = (1 + total_expert_heat) / (1 + used_compute_ratio + 0.1 * queue_depth)

using integer largest-remainder arithmetic. Allocations are clamped to
``max_budget_per_device`` and leftover slack is redistributed to devices that
still have room. The sum of allocations is always ``<= global_budget_bytes``.

Migration recommendations move the hottest experts off the highest-pressure
device onto the lowest-pressure peer. Pressure is

    used_compute_ratio + 0.1 * queue_depth + 0.5 * resident_fill
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from sglang.srt.layers.moe.paged_moe.page_table import ExpertKey


@dataclass
class DeviceLoadSnapshot:
    """Load, residency, and expert heat observed on one device."""

    device_id: int
    used_compute_ratio: float
    queue_depth: int
    resident_bytes: int
    total_capacity_bytes: int
    expert_heat: dict[ExpertKey, float] = field(default_factory=dict)


@dataclass
class DeviceBudgetPlan:
    """Byte budget assigned to one device and the experts that motivated it."""

    device_id: int
    allocated_budget_bytes: int
    hot_experts: list[ExpertKey]
    rationale: str


@dataclass
class MigrationRecommendation:
    """Suggest a D2D copy of one hot expert toward an underloaded device."""

    src_device: int
    dst_device: int
    key: ExpertKey
    reason: str


class MultiDeviceCacheCoordinator(ABC):
    """Extension point for cross-device cache budgets and D2D hints."""

    @abstractmethod
    def allocate_budgets(
        self,
        snapshots: Sequence[DeviceLoadSnapshot],
        global_budget_bytes: int,
        min_budget_per_device: int = 0,
        max_budget_per_device: int | None = None,
    ) -> dict[int, DeviceBudgetPlan]:
        """Split ``global_budget_bytes`` across the snapshotted devices."""

    @abstractmethod
    def recommend_d2d_migrations(
        self, snapshots: Sequence[DeviceLoadSnapshot]
    ) -> list[MigrationRecommendation]:
        """Return D2D moves from overloaded devices toward underloaded peers."""


class HeatLoadBudgetCoordinator(MultiDeviceCacheCoordinator):
    """Heat-weighted budget split with inverse load and queue pressure."""

    def allocate_budgets(
        self,
        snapshots: Sequence[DeviceLoadSnapshot],
        global_budget_bytes: int,
        min_budget_per_device: int = 0,
        max_budget_per_device: int | None = None,
    ) -> dict[int, DeviceBudgetPlan]:
        devices = _validate_snapshots(snapshots)
        global_budget = _require_nonnegative_int(
            "global_budget_bytes", global_budget_bytes
        )
        minimum = _require_nonnegative_int(
            "min_budget_per_device", min_budget_per_device
        )
        maximum = (
            None
            if max_budget_per_device is None
            else _require_nonnegative_int(
                "max_budget_per_device", max_budget_per_device
            )
        )
        count = len(devices)
        if count * minimum > global_budget:
            raise ValueError(
                "infeasible budget: "
                f"{count} devices * min_budget_per_device {minimum} "
                f"> global_budget_bytes {global_budget}"
            )
        if maximum is not None and maximum < minimum:
            raise ValueError(
                f"max_budget_per_device {maximum} < min_budget_per_device {minimum}"
            )
        if maximum is not None and count * maximum < count * minimum:
            raise ValueError("max budget cannot satisfy the per-device minimum")

        weights = [_priority_weight(snapshot) for snapshot in devices]
        remainder = global_budget - count * minimum
        extras = _distribute(remainder, weights)
        allocated = [minimum + extras[index] for index in range(count)]
        if maximum is not None:
            allocated = _clamp_and_redistribute(allocated, weights, maximum)

        if sum(allocated) > global_budget:
            raise RuntimeError("budget allocator exceeded the global budget")

        plans: dict[int, DeviceBudgetPlan] = {}
        for snapshot, weight, bytes_allocated in zip(devices, weights, allocated):
            hot = _hot_experts(snapshot)
            plans[snapshot.device_id] = DeviceBudgetPlan(
                device_id=snapshot.device_id,
                allocated_budget_bytes=bytes_allocated,
                hot_experts=hot,
                rationale=(
                    "weight=(1+heat)/(1+used_compute_ratio+0.1*queue_depth)"
                    f"={float(weight):.6f}; min={minimum}; "
                    f"allocated={bytes_allocated}"
                ),
            )
        return plans

    def recommend_d2d_migrations(
        self, snapshots: Sequence[DeviceLoadSnapshot]
    ) -> list[MigrationRecommendation]:
        devices = _validate_snapshots(snapshots, allow_empty=True)
        if len(devices) < 2:
            return []
        ranked = sorted(
            devices, key=lambda snapshot: (_pressure(snapshot), snapshot.device_id)
        )
        destination = ranked[0]
        source = ranked[-1]
        if source.device_id == destination.device_id:
            return []
        if _pressure(source) <= _pressure(destination) + 1e-12:
            return []
        recommendations: list[MigrationRecommendation] = []
        for key, heat in _heat_items(source)[:4]:
            if heat <= 0.0:
                continue
            recommendations.append(
                MigrationRecommendation(
                    src_device=source.device_id,
                    dst_device=destination.device_id,
                    key=key,
                    reason=(
                        f"hot expert heat={heat:.4f} on overloaded device "
                        f"{source.device_id} (pressure={_pressure(source):.4f}) "
                        f"-> underloaded device {destination.device_id} "
                        f"(pressure={_pressure(destination):.4f})"
                    ),
                )
            )
        return recommendations


def _validate_snapshots(
    snapshots: Sequence[DeviceLoadSnapshot],
    allow_empty: bool = False,
) -> list[DeviceLoadSnapshot]:
    devices = list(snapshots)
    if not devices and not allow_empty:
        raise ValueError("snapshots must be non-empty")
    seen = set()
    for snapshot in devices:
        if not isinstance(snapshot, DeviceLoadSnapshot):
            raise TypeError(
                "snapshots must contain DeviceLoadSnapshot, "
                f"got {type(snapshot).__name__}"
            )
        if isinstance(snapshot.device_id, bool) or not isinstance(
            snapshot.device_id, int
        ):
            raise ValueError(  # noqa: TRY004
                f"device_id must be an int >= 0, got {snapshot.device_id!r}"
            )
        if snapshot.device_id < 0:
            raise ValueError(f"device_id must be an int >= 0, got {snapshot.device_id}")
        if snapshot.device_id in seen:
            raise ValueError(f"duplicate device_id {snapshot.device_id}")
        seen.add(snapshot.device_id)
        ratio = float(snapshot.used_compute_ratio)
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                "used_compute_ratio must be finite and in [0, 1], "
                f"got {snapshot.used_compute_ratio}"
            )
        if (
            isinstance(snapshot.queue_depth, bool)
            or not isinstance(snapshot.queue_depth, int)
            or snapshot.queue_depth < 0
        ):
            raise ValueError(f"queue_depth must be >= 0, got {snapshot.queue_depth}")
        for name in ("resident_bytes", "total_capacity_bytes"):
            value = getattr(snapshot, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if snapshot.resident_bytes > snapshot.total_capacity_bytes:
            raise ValueError(
                "resident_bytes must be <= total_capacity_bytes, "
                f"got {snapshot.resident_bytes} > {snapshot.total_capacity_bytes}"
            )
        for raw_heat in (snapshot.expert_heat or {}).values():
            heat = float(raw_heat)
            if not math.isfinite(heat) or heat < 0.0:
                raise ValueError(
                    f"expert_heat values must be finite and >= 0, got {raw_heat}"
                )
    return devices


def _require_nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return int(value)


def _heat_items(snapshot: DeviceLoadSnapshot) -> list[tuple[ExpertKey, float]]:
    items: list[tuple[ExpertKey, float]] = []
    heat_map: Mapping[object, float] = snapshot.expert_heat or {}
    for raw_key, raw_heat in heat_map.items():
        if isinstance(raw_key, ExpertKey):
            key = raw_key
        else:
            layer_id, expert_id = raw_key  # type: ignore[misc]
            key = ExpertKey(int(layer_id), int(expert_id))
        items.append((key, float(raw_heat)))
    items.sort(key=lambda item: (-item[1], item[0].layer_id, item[0].expert_id))
    return items


def _total_heat(snapshot: DeviceLoadSnapshot) -> float:
    return sum(heat for _, heat in _heat_items(snapshot))


def _priority_weight(snapshot: DeviceLoadSnapshot) -> Fraction:
    """``(1 + total_heat) / (1 + used_compute_ratio + 0.1 * queue_depth)``."""
    numerator = Fraction(1) + Fraction(str(_total_heat(snapshot)))
    denominator = Fraction(1) + Fraction(str(float(snapshot.used_compute_ratio)))
    denominator += Fraction(snapshot.queue_depth, 10)
    if denominator <= 0:
        return Fraction(0)
    return numerator / denominator


def _pressure(snapshot: DeviceLoadSnapshot) -> float:
    fill = 0.0
    if snapshot.total_capacity_bytes > 0:
        fill = snapshot.resident_bytes / snapshot.total_capacity_bytes
    return (
        float(snapshot.used_compute_ratio)
        + 0.1 * float(snapshot.queue_depth)
        + 0.5 * fill
    )


def _hot_experts(snapshot: DeviceLoadSnapshot) -> list[ExpertKey]:
    return [key for key, heat in _heat_items(snapshot) if heat > 0.0]


def _distribute(total: int, weights: Sequence[Fraction]) -> list[int]:
    """Split ``total`` by ``weights`` with the largest-remainder method."""
    count = len(weights)
    if count == 0 or total <= 0:
        return [0] * count
    weight_sum = sum(weights, Fraction(0))
    if weight_sum <= 0:
        base = total // count
        shares = [base] * count
        for index in range(total - base * count):
            shares[index] += 1
        return shares
    raw = [Fraction(total) * weight / weight_sum for weight in weights]
    shares = [int(value) for value in raw]
    leftover = total - sum(shares)
    order = sorted(
        range(count),
        key=lambda index: (raw[index] - shares[index], -index),
        reverse=True,
    )
    for step in range(leftover):
        shares[order[step]] += 1
    return shares


def _clamp_and_redistribute(
    allocated: list[int],
    weights: Sequence[Fraction],
    maximum: int,
) -> list[int]:
    shares = list(allocated)
    slack = 0
    for index, value in enumerate(shares):
        if value > maximum:
            slack += value - maximum
            shares[index] = maximum
    guard = 0
    while slack > 0 and guard < len(shares) + 2:
        guard += 1
        room = [index for index, value in enumerate(shares) if value < maximum]
        if not room:
            break
        granted = _distribute(slack, [weights[index] for index in room])
        progressed = 0
        overflow = 0
        for offset, index in enumerate(room):
            space = maximum - shares[index]
            take = min(space, granted[offset])
            shares[index] += take
            progressed += take
            overflow += granted[offset] - take
        if progressed == 0:
            break
        slack = overflow
    return shares
