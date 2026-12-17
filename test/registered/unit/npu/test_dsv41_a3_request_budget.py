"""Dynamic request accounting under delayed SHM snapshots."""

import pickle
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hardware_backend.npu.dsv4.a3_request_budget import (
    FeedbackRequestBudget,
    InflightRequestBudget,
    LocalDispatchTimeStats,
    admission_feedback,
)
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def sample(rank, t, running=0, waiting=0):
    return SimpleNamespace(
        dp_rank=rank,
        timestamp=t,
        num_running_reqs=running,
        num_waiting_reqs=waiting,
    )


class TestA3RequestBudget(unittest.TestCase):
    def test_dispatch_watermark_survives_local_ipc(self):
        from sglang.srt.managers.io_struct import unwrap_from_pickle, wrap_as_pickle
        from sglang.srt.observability.req_time_stats import DPControllerReqTimeStats

        for cls, expected in (
            (DPControllerReqTimeStats, 0.0),
            (LocalDispatchTimeStats, 23.5),
        ):
            stats = cls.new_from_obj(None)
            stats.set_dp_dispatch_time(23.5)
            wrapped = wrap_as_pickle(stats)
            restored = unwrap_from_pickle(pickle.loads(pickle.dumps(wrapped)))
            self.assertEqual(restored.dpc_dispatch_time, expected)

    def test_live_owners_and_public_metrics(self):
        from sglang.srt.managers.load_snapshot import (
            LoadSnapshot,
            snapshot_decoder,
            snapshot_encoder,
        )

        scheduler = SimpleNamespace(
            waiting_queue=[1],
            prefill_launched_reqs=[2, 3],
            running_reqs=[4, 5, 6],
            chunked_reqs=[7],
            grammar_manager=SimpleNamespace(grammar_queue=[8]),
        )
        load = LoadSnapshot(dp_rank=1, num_running_reqs=3, num_waiting_reqs=1)
        public = load.to_dict()
        self.assertNotIn("dispatch_feedback", public)
        self.assertNotIn(b"dispatch_feedback", snapshot_encoder.encode(load))
        load.dispatch_feedback = admission_feedback(scheduler, 5.0)
        restored = snapshot_decoder.decode(snapshot_encoder.encode(load))
        self.assertEqual(restored.dispatch_feedback, (5.0, 8))
        self.assertEqual(restored.to_dict(), public)

    def test_arrival_during_retirement(self):
        budget = FeedbackRequestBudget(2)

        def feedback(i, timestamp, acknowledged, outstanding):
            msg = sample(i, timestamp)
            msg.dispatch_feedback = (acknowledged, outstanding)
            return msg

        budget.update_budget([feedback(0, 1, 0, 3), feedback(1, 1, 0, 4)])
        budget.dispatch_stamp = 10
        self.assertEqual(budget.dispatch(None), 0)
        # Two earlier requests have finished. The most recent dispatch
        # is still crossing IPC when the new snapshot is published.
        budget.update_budget([feedback(0, 2, 9, 1)])
        self.assertEqual(budget.total_requests, [2, 4])
        budget.dispatch_stamp = 11
        self.assertEqual(budget.dispatch(None), 0)
        budget.update_budget([feedback(0, 3, 10, 2), feedback(0, 2, 9, 1)])
        self.assertEqual(budget.total_requests, [3, 4])
        budget.update_budget([feedback(0, 4, 11, 1), feedback(1, 4, 0, 0)])
        self.assertEqual(budget.total_requests, [1, 0])
        self.assertEqual(budget.dispatch(None), 1)

    @patch("time.time", return_value=5.0)
    def test_burst_with_late_receipt(self, clock):
        b = InflightRequestBudget(16)
        dispatched = [0] * 16
        for n in range(320):
            clock.return_value = n + 1.0
            i = b.dispatch("total_requests")
            dispatched[i] += 1
            # The last dispatch has not reached the SHM publisher yet.
            loads = [
                sample(k, n + 1.1, waiting=count - (k == i))
                for k, count in enumerate(dispatched)
            ]
            b.update_budget(loads)
            b.update_budget(loads)
            self.assertEqual(b.total_requests, dispatched)
            self.assertLessEqual(max(dispatched) - min(dispatched), 1)

    @patch("time.time", return_value=10.0)
    def test_snapshot_age_and_expiry(self, clock):
        b = InflightRequestBudget(1)
        b.dispatch("total_requests")
        for t in (9.0, 10.2, 10.2, 10.1):
            b.update_budget([sample(0, t)])
            self.assertEqual(b.total_requests, [1])
        b.update_budget([sample(0, 11.0)])
        self.assertEqual(b.total_requests, [0])

    @patch("time.time", return_value=1.0)
    def test_live_queue_wins_and_drains(self, clock):
        b = InflightRequestBudget(3)
        b.update_budget([sample(0, 1, 2, 8), sample(1, 1, 2), sample(2, 1, 5)])
        self.assertEqual([b.dispatch(None) for _ in range(3)], [1, 1, 1])
        b.update_budget([sample(1, 2, 3, 2)])
        self.assertEqual(b.total_requests, [10, 5, 5])
        b.update_budget([sample(0, 2, 1), sample(1, 3, 7)])
        self.assertEqual(b.dispatch(None), 0)
        self.assertEqual(b.total_requests, [2, 7, 5])


if __name__ == "__main__":
    unittest.main()
