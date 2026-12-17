# SPDX-License-Identifier: Apache-2.0
"""Handle the gap between dispatch and scheduler receipt on a single A3 host."""

import time
from collections import deque

from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats


class LocalDispatchTimeStats(DPControllerReqTimeStats):
    """Carry the FIFO watermark over local IPC only for the opt-in policy."""

    def __getstate__(self):
        state = super().__getstate__()
        state["dpc_dispatch_time"] = self.dpc_dispatch_time
        return state


class InflightRequestBudget:
    """Least outstanding requests, using scheduler load and in-flight sends.

    The controller and local schedulers share a wall clock. A snapshot may
    predate a send, or be produced while the send is still crossing IPC.
    Protect only new, unobserved sends for one fresh sample. The next sample
    retires that credit even when the request failed or was cancelled.
    """

    def __init__(self, num_dp_ranks: int):
        self.total_requests = [0] * num_dp_ranks
        self._new = [0] * num_dp_ranks
        self._sent_at = [0.0] * num_dp_ranks
        self._seen_at = [0.0] * num_dp_ranks
        self._last_used = [0] * num_dp_ranks
        self._serial = 0

    def update_budget(self, loads):
        for load in loads:
            i = load.dp_rank
            if load.timestamp <= self._seen_at[i] or load.timestamp < self._sent_at[i]:
                continue
            self._seen_at[i] = load.timestamp
            live = load.num_running_reqs + load.num_waiting_reqs
            missing = max(0, self.total_requests[i] - live)
            self.total_requests[i] = live + min(missing, self._new[i])
            self._new[i] = 0

    def dispatch(self, method: object) -> int:
        # Installed only for TOTAL_REQUESTS. Resolve equal loads by age so
        # repeated ties don't concentrate bursts on the lowest-numbered rank.
        i = min(
            range(len(self.total_requests)),
            key=lambda r: (self.total_requests[r], self._last_used[r]),
        )
        self._serial += 1
        self._last_used[i] = self._serial
        self._sent_at[i] = time.time()
        self.total_requests[i] += 1
        self._new[i] += 1
        return i


def admission_feedback(scheduler, last_dispatch):
    """The owner lists do not overlap, even during overlapped decode.

    After a prefill launch, admitted requests have already left waiting_queue
    but are not in running_batch until the merge. A retired request can still
    have a row in running_batch. Only count live owners.
    """
    outstanding = (
        len(scheduler.waiting_queue)
        + len(scheduler.prefill_launched_reqs)
        + len(scheduler.running_reqs)
        + len(scheduler.chunked_reqs)
        + len(scheduler.grammar_manager.grammar_queue)
    )
    return last_dispatch, outstanding


class FeedbackRequestBudget(InflightRequestBudget):
    """Account for messages still crossing IPC using the DP dispatch timestamp.

    Each local scheduler has one FIFO from this controller. Acknowledging
    the newest dispatch seen includes every earlier send to that rank, even
    when arrivals and finishes cancel each other in an aggregate snapshot.
    """

    def __init__(self, num_dp_ranks):
        super().__init__(num_dp_ranks)
        self.dispatch_stamp = 0.0
        self._sent = [deque(maxlen=8192) for _ in range(num_dp_ranks)]

    def dispatch(self, method):
        rank = super().dispatch(method)
        if self.dispatch_stamp:
            self._sent[rank].append(self.dispatch_stamp)
        self.dispatch_stamp = 0.0
        return rank

    def update_budget(self, loads):
        for load in loads:
            feedback = getattr(load, "dispatch_feedback", None)
            if feedback is None:
                super().update_budget((load,))
                continue
            i = load.dp_rank
            if load.timestamp <= self._seen_at[i]:
                continue
            self._seen_at[i] = load.timestamp
            seen, outstanding = feedback
            pending = self._sent[i]
            while pending and pending[0] <= seen:
                pending.popleft()
            self.total_requests[i] = outstanding + len(pending)
            self._new[i] = len(pending)
