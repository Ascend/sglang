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
"""Two-tier segmented LRU for resident expert pages.

The hard cap is ``allocated_bytes + reserved_staging_bytes <= device budget``.
``effective_budget`` is the budget left for expert pages. The protected segment
is ``protected_ratio`` of that effective budget. Probation may borrow unused
protected capacity. Protected pages are demoted, oldest first, when the
protected segment exceeds its target and at least one other protected page
would remain. A lone hot page that is larger than the protected segment stays
protected so a hit is not immediately undone.

Speculative prefetching never evicts a protected page or a pinned page
(``allow_protected=False``). It also skips an in-flight page whose completion
event is still incomplete, and it returns without blocking when those pages
are the only way to make room. Demand misses evict unpinned probation pages
first. Only when probation cannot free enough bytes under the hard budget
does a demand miss demote and evict the oldest unpinned protected page. A
protected segment that could not yield an unpinned page would deadlock demand
paging. Pinned pages are never evicted.

Pollution is capped by
``speculative_bytes <= effective_budget * prefetch_pollution_cap_ratio``.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from functools import wraps

from sglang.srt.layers.moe.paged_moe.device_ops import (
    AllPagesPinnedError,
    CacheBudgetExceededError,
    PagedMoEError,
)
from sglang.srt.layers.moe.paged_moe.page_table import ExpertKey, PageEntry, PageState

OnEvict = Callable[[PageEntry], None]
OnDemote = Callable[[PageEntry], None]


def _with_cache_lock(method):
    """Serialize cache mutations. The lock is re-entrant."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


def _is_inflight_page(entry: PageEntry) -> bool:
    """True when ``entry`` still owns an incomplete copy event.

    A pooled event can be reclaimed and checked out again. Only the generation
    stored with the page is that page's copy.
    """
    event = entry.inflight_event
    if event is None or event.query():
        return False
    return int(getattr(event, "pool_generation", 0)) == int(entry.inflight_generation)


class HierarchicalLRUCache:
    """Segmented LRU of expert pages under a hard byte budget."""

    def __init__(
        self,
        device_memory_budget_bytes: int,
        protected_ratio: float = 0.6,
        prefetch_pollution_cap_ratio: float = 0.25,
        heat_ema_decay: float = 0.9,
        reserved_staging_bytes: int = 0,
        on_evict: OnEvict | None = None,
        on_demote: OnDemote | None = None,
    ) -> None:
        if (
            isinstance(device_memory_budget_bytes, bool)
            or not isinstance(device_memory_budget_bytes, int)
            or device_memory_budget_bytes <= 0
        ):
            raise ValueError(
                "device_memory_budget_bytes must be > 0, "
                f"got {device_memory_budget_bytes}"
            )
        if not 0.0 < float(protected_ratio) < 1.0:
            raise ValueError(
                f"protected_ratio must be in (0, 1), got {protected_ratio}"
            )
        if not 0.0 <= float(prefetch_pollution_cap_ratio) <= 1.0:
            raise ValueError(
                "prefetch_pollution_cap_ratio must be in [0, 1], "
                f"got {prefetch_pollution_cap_ratio}"
            )
        if not 0.0 <= float(heat_ema_decay) < 1.0:
            raise ValueError(f"heat_ema_decay must be in [0, 1), got {heat_ema_decay}")
        if reserved_staging_bytes < 0:
            raise ValueError(
                f"reserved_staging_bytes must be >= 0, got {reserved_staging_bytes}"
            )
        if reserved_staging_bytes > device_memory_budget_bytes:
            raise CacheBudgetExceededError("reserved staging exceeds the device budget")
        self.device_memory_budget_bytes = int(device_memory_budget_bytes)
        self.protected_ratio = float(protected_ratio)
        self.prefetch_pollution_cap_ratio = float(prefetch_pollution_cap_ratio)
        self.heat_ema_decay = float(heat_ema_decay)
        self.reserved_staging_bytes = int(reserved_staging_bytes)
        self.on_evict = on_evict
        self.on_demote = on_demote
        self._lock = threading.RLock()
        # Oldest at index 0, most recently used at the end.
        self.probation: OrderedDict[ExpertKey, PageEntry] = OrderedDict()
        self.protected: OrderedDict[ExpertKey, PageEntry] = OrderedDict()
        self.allocated_bytes = 0
        self.speculative_bytes = 0
        self.heat_by_key: dict[ExpertKey, float] = {}
        self._step = 0
        self._next_slot = 0
        self._free_slots: list[int] = []

    @property
    def effective_budget(self) -> int:
        return self.device_memory_budget_bytes - self.reserved_staging_bytes

    @property
    def protected_budget_bytes(self) -> int:
        return int(self.effective_budget * self.protected_ratio)

    @property
    def probation_budget_bytes(self) -> int:
        return self.effective_budget - self.protected_budget_bytes

    @property
    def probation_bytes(self) -> int:
        return sum(entry.nbytes for entry in self.probation.values())

    @property
    def protected_bytes(self) -> int:
        return sum(entry.nbytes for entry in self.protected.values())

    @_with_cache_lock
    def set_reserved_staging_bytes(self, nbytes: int) -> None:
        """Reserve device bytes for D2D staging. The expert set may not overflow."""
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError(f"reserved staging bytes must be >= 0, got {nbytes}")
        if self.allocated_bytes + nbytes > self.device_memory_budget_bytes:
            raise CacheBudgetExceededError(
                "reserved staging plus resident experts exceeds the device budget: "
                f"allocated={self.allocated_bytes} staging={nbytes} "
                f"budget={self.device_memory_budget_bytes}"
            )
        self.reserved_staging_bytes = nbytes
        self._check_invariant()

    @_with_cache_lock
    def contains(self, key: ExpertKey) -> bool:
        return key in self.probation or key in self.protected

    @_with_cache_lock
    def get_entry(self, key: ExpertKey) -> PageEntry | None:
        entry = self.probation.get(key)
        if entry is not None:
            return entry
        return self.protected.get(key)

    @_with_cache_lock
    def all_keys(self) -> list[ExpertKey]:
        return list(self.probation.keys()) + list(self.protected.keys())

    @_with_cache_lock
    def all_entries(self) -> list[PageEntry]:
        return list(self.probation.values()) + list(self.protected.values())

    @_with_cache_lock
    def pin(self, key: ExpertKey) -> None:
        entry = self._require(key)
        entry.pin_count += 1

    @_with_cache_lock
    def unpin(self, key: ExpertKey) -> None:
        entry = self.get_entry(key)
        if entry is None or entry.pin_count <= 0:
            return
        entry.pin_count -= 1

    @_with_cache_lock
    def reserve_for_demand(self, key: ExpertKey, nbytes: int) -> PageEntry:
        """Make room for a demand miss and insert it at the probation MRU.

        Existing residents are returned unchanged. A page larger than the
        effective budget raises :class:`CacheBudgetExceededError`. Unpinned
        probation pages are evicted first. The oldest unpinned protected page
        is demoted and evicted only when probation cannot free enough bytes.
        Pinned pages are never evicted. If the missing bytes are held only by
        pinned pages, raises :class:`AllPagesPinnedError`.
        """
        existing = self.get_entry(key)
        if existing is not None:
            return existing
        self._require_fit(nbytes)
        self._make_room_demand(nbytes)
        entry = self._insert(key, nbytes, speculative=False, state=PageState.PROBATION)
        self._touch(entry)
        self._check_invariant()
        return entry

    @_with_cache_lock
    def reserve_for_prefetch(self, key: ExpertKey, nbytes: int) -> PageEntry | None:
        """Try to admit a speculative page.

        Returns ``None`` when the pollution cap or the byte budget cannot be
        met without evicting a pinned page, a protected page, or an in-flight
        page. Speculative prefetch uses ``allow_protected=False`` and
        ``skip_inflight=True``, so it never blocks on an incomplete copy.
        Never raises :class:`AllPagesPinnedError`.
        """
        existing = self.get_entry(key)
        if existing is not None:
            return existing
        if nbytes <= 0:
            raise ValueError(f"nbytes must be > 0, got {nbytes}")
        if nbytes > self.effective_budget:
            return None
        if not self._make_room_prefetch(nbytes):
            return None
        entry = self._insert(key, nbytes, speculative=True, state=PageState.PREFETCHING)
        self._check_invariant()
        return entry

    @_with_cache_lock
    def promote_on_hit(self, key: ExpertKey) -> PageEntry:
        """Record a demand hit and move the page into the protected MRU."""
        entry = self._require(key)
        if entry.speculative:
            entry.speculative = False
            self.speculative_bytes -= entry.nbytes
            if entry.state == PageState.PREFETCHING:
                entry.state = PageState.PROBATION
        self._touch(entry)
        if key in self.probation:
            self.probation.pop(key)
            entry.state = PageState.PROTECTED
            self.protected[key] = entry
        else:
            entry.state = PageState.PROTECTED
            self.protected.move_to_end(key)
        self._rebalance_protected()
        self._check_invariant()
        return entry

    @_with_cache_lock
    def evict_one(
        self,
        allow_protected: bool = True,
        speculative_only: bool = False,
        skip_inflight: bool = False,
    ) -> PageEntry | None:
        """Evict the oldest eligible page.

        Order: speculative probation, then other probation, then (when
        ``allow_protected``) the oldest unpinned protected page after demoting
        it. Demand misses pass ``allow_protected=True`` so a full protected
        segment cannot deadlock paging. Speculative prefetch passes
        ``allow_protected=False``. Pinned pages are never evicted. When
        ``skip_inflight`` is set, a page whose copy event is still incomplete
        is left in place so the caller does not synchronize. Returns ``None``
        when nothing eligible remains.
        """
        victim = self._first_unpinned(
            self.probation, speculative_only=True, skip_inflight=skip_inflight
        )
        if victim is None and not speculative_only:
            victim = self._first_unpinned(
                self.probation, speculative_only=False, skip_inflight=skip_inflight
            )
        if victim is not None:
            removed = self._remove(victim.key, victim)
            self._check_invariant()
            return removed
        if speculative_only or not allow_protected:
            return None
        for key, entry in list(self.protected.items()):
            if entry.pin_count > 0:
                continue
            if skip_inflight and _is_inflight_page(entry):
                continue
            self._demote(key, entry)
            removed = self._remove(key, entry)
            self._check_invariant()
            return removed
        return None

    @_with_cache_lock
    def discard(self, key: ExpertKey) -> PageEntry | None:
        """Remove ``key`` if it is resident, invoking the eviction callback."""
        entry = self.get_entry(key)
        if entry is None:
            return None
        removed = self._remove(key, entry)
        self._check_invariant()
        return removed

    @_with_cache_lock
    def clear(self) -> None:
        """Drop every page without eviction callbacks.

        Callers that need useless-prefetch accounting must record it first.
        """
        self.probation.clear()
        self.protected.clear()
        self.allocated_bytes = 0
        self.speculative_bytes = 0
        self._free_slots.clear()
        self._next_slot = 0

    @_with_cache_lock
    def snapshot_stats(self) -> dict[str, int]:
        pinned = sum(1 for entry in self.all_entries() if entry.pin_count > 0)
        return {
            "device_memory_budget_bytes": self.device_memory_budget_bytes,
            "reserved_staging_bytes": self.reserved_staging_bytes,
            "effective_budget": self.effective_budget,
            "allocated_bytes": self.allocated_bytes,
            "probation_bytes": self.probation_bytes,
            "protected_bytes": self.protected_bytes,
            "probation_budget_bytes": self.probation_budget_bytes,
            "protected_budget_bytes": self.protected_budget_bytes,
            "speculative_bytes": self.speculative_bytes,
            "probation_count": len(self.probation),
            "protected_count": len(self.protected),
            "pinned_count": pinned,
            "pollution_cap_bytes": self._pollution_cap_bytes(),
        }

    def _require(self, key: ExpertKey) -> PageEntry:
        entry = self.get_entry(key)
        if entry is None:
            raise KeyError(f"{key} is not resident")
        return entry

    def _require_fit(self, nbytes: int) -> None:
        if nbytes <= 0:
            raise ValueError(f"nbytes must be > 0, got {nbytes}")
        if nbytes > self.effective_budget:
            raise CacheBudgetExceededError(
                f"expert of {nbytes} bytes exceeds effective budget "
                f"{self.effective_budget}"
            )

    def _pollution_cap_bytes(self) -> float:
        return self.effective_budget * self.prefetch_pollution_cap_ratio

    def _within_pollution(self, extra: int) -> bool:
        return (self.speculative_bytes + extra) <= self._pollution_cap_bytes() + 1e-9

    def _evictable_bytes(
        self,
        *,
        allow_protected: bool,
        speculative_only: bool,
        skip_inflight: bool = False,
    ) -> int:
        total = 0
        for entry in self.probation.values():
            if entry.pin_count > 0:
                continue
            if skip_inflight and _is_inflight_page(entry):
                continue
            if speculative_only and not entry.speculative:
                continue
            total += entry.nbytes
        if allow_protected and not speculative_only:
            for entry in self.protected.values():
                if entry.pin_count > 0:
                    continue
                if skip_inflight and _is_inflight_page(entry):
                    continue
                total += entry.nbytes
        return total

    def _make_room_demand(self, nbytes: int) -> None:
        if self.allocated_bytes + nbytes <= self.effective_budget:
            return
        need = self.allocated_bytes + nbytes - self.effective_budget
        if self._evictable_bytes(allow_protected=True, speculative_only=False) < need:
            raise AllPagesPinnedError(
                "cannot free "
                f"{need} bytes: every evictable page is pinned "
                f"(allocated={self.allocated_bytes}, need={nbytes})"
            )
        while self.allocated_bytes + nbytes > self.effective_budget:
            if self.evict_one(allow_protected=True) is None:
                raise AllPagesPinnedError(
                    "cannot admit demand page; resident pages are pinned"
                )

    def _make_room_prefetch(self, nbytes: int) -> bool:
        """Free completed probation bytes for a speculative insert.

        Feasibility is decided before any eviction. Protected pages, pinned
        pages, and in-flight pages are not eligible (``allow_protected=False``,
        ``skip_inflight=True``). If only an incomplete in-flight page could
        make room, this returns ``False`` without calling ``synchronize``.
        A prefetch that cannot fit leaves the cache unchanged.
        """
        if nbytes > self._pollution_cap_bytes() + 1e-9:
            return False
        evictable_spec = self._evictable_bytes(
            allow_protected=False, speculative_only=True, skip_inflight=True
        )
        if (
            self.speculative_bytes - evictable_spec + nbytes
            > self._pollution_cap_bytes() + 1e-9
        ):
            return False
        evictable_prob = self._evictable_bytes(
            allow_protected=False, speculative_only=False, skip_inflight=True
        )
        if self.allocated_bytes - evictable_prob + nbytes > self.effective_budget:
            return False
        while not self._within_pollution(nbytes):
            if (
                self.evict_one(
                    allow_protected=False, speculative_only=True, skip_inflight=True
                )
                is None
            ):
                return False
        while self.allocated_bytes + nbytes > self.effective_budget:
            # Probation only. Protected, pinned, and in-flight pages stay.
            if (
                self.evict_one(
                    allow_protected=False, speculative_only=False, skip_inflight=True
                )
                is None
            ):
                return False
        return self._within_pollution(nbytes)

    def _insert(
        self,
        key: ExpertKey,
        nbytes: int,
        *,
        speculative: bool,
        state: PageState,
    ) -> PageEntry:
        entry = PageEntry(
            key=key,
            slot_id=self._alloc_slot(),
            state=state,
            nbytes=nbytes,
            speculative=speculative,
            heat_score=self.heat_by_key.get(key, 0.0),
        )
        self.probation[key] = entry
        self.allocated_bytes += nbytes
        if speculative:
            self.speculative_bytes += nbytes
        return entry

    def _touch(self, entry: PageEntry) -> None:
        previous = self.heat_by_key.get(entry.key, 0.0)
        updated = self.heat_ema_decay * previous + (1.0 - self.heat_ema_decay)
        self.heat_by_key[entry.key] = updated
        entry.heat_score = updated
        entry.hit_count += 1
        self._step += 1
        entry.last_access_step = self._step
        if entry.key in self.probation:
            self.probation.move_to_end(entry.key)
        elif entry.key in self.protected:
            self.protected.move_to_end(entry.key)

    def _rebalance_protected(self) -> None:
        while (
            self.protected_bytes > self.protected_budget_bytes
            and len(self.protected) > 1
        ):
            demoted = False
            for key, entry in list(self.protected.items()):
                if entry.pin_count > 0:
                    continue
                self._demote(key, entry)
                demoted = True
                break
            if not demoted:
                break

    def _demote(self, key: ExpertKey, entry: PageEntry) -> None:
        self.protected.pop(key)
        entry.state = PageState.PROBATION
        self.probation[key] = entry
        if self.on_demote is not None:
            self.on_demote(entry)

    def _first_unpinned(
        self,
        segment: OrderedDict[ExpertKey, PageEntry],
        *,
        speculative_only: bool,
        skip_inflight: bool = False,
    ) -> PageEntry | None:
        for entry in segment.values():
            if entry.pin_count > 0:
                continue
            if skip_inflight and _is_inflight_page(entry):
                continue
            if speculative_only and not entry.speculative:
                continue
            return entry
        return None

    def _remove(self, key: ExpertKey, entry: PageEntry) -> PageEntry:
        self.probation.pop(key, None)
        self.protected.pop(key, None)
        self.allocated_bytes -= entry.nbytes
        if entry.speculative:
            self.speculative_bytes -= entry.nbytes
        if entry.slot_id is not None:
            self._free_slots.append(entry.slot_id)
            entry.slot_id = None
        entry.state = PageState.HOST_ONLY
        # Finish H2D writes and D2D reads while ``device_tensors`` is still
        # alive. Clearing first lets a demand eviction free a source page
        # that an async copy is still reading, and only then mark the event
        # complete.
        if self.on_evict is not None:
            self.on_evict(entry)
        entry.device_tensors = None
        return entry

    def _alloc_slot(self) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        slot = self._next_slot
        self._next_slot += 1
        return slot

    def _check_invariant(self) -> None:
        if (
            self.allocated_bytes + self.reserved_staging_bytes
            > self.device_memory_budget_bytes
        ):
            raise PagedMoEError(
                "device budget invariant violated: "
                f"allocated={self.allocated_bytes} "
                f"staging={self.reserved_staging_bytes} "
                f"budget={self.device_memory_budget_bytes}"
            )
        if self.allocated_bytes < 0 or self.speculative_bytes < 0:
            raise PagedMoEError(
                f"negative cache accounting allocated={self.allocated_bytes} "
                f"speculative={self.speculative_bytes}"
            )
        resident = self.probation_bytes + self.protected_bytes
        if resident != self.allocated_bytes:
            raise PagedMoEError(
                f"allocated_bytes {self.allocated_bytes} != resident {resident}"
            )
        speculative = sum(
            entry.nbytes for entry in self.probation.values() if entry.speculative
        )
        if speculative != self.speculative_bytes:
            raise PagedMoEError(
                f"speculative_bytes {self.speculative_bytes} != summed {speculative}"
            )
