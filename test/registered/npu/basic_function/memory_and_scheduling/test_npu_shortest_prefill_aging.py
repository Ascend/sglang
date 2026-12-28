import ast
import math
import os
import re
import shutil
import tempfile
import threading
import time
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=1200, suite="full-test-1-npu-a3", nightly=True)

MODEL = QWEN3_0_6B_WEIGHTS_PATH
# One chunk per pass keeps the pacer's pick count in step with processed prefill tokens.
CHUNK = 128
PACER_LEN = 16384
CONTEXT_LENGTH = max(32768, PACER_LEN + 2048)
PACER_RID, PACER_TOKEN = "spf-pacer", 101
LONG_LEN, LONG_RID, LONG_TOKEN = 1024, "spf-long", 202
SHORT_LEN, SHORT_RID, SHORT_TOKEN = 8, "spf-short", 303
SERVER_WAIT_TIMEOUT_S = 300
REQUEST_TIMEOUT_S = 600
_PICK_RE = re.compile(r"picked-rids=(\[[^]]*])")


def _generate(base_url: str, rid: str, prompt_len: int, prompt_token: int):
    response = requests.post(
        f"{base_url}/generate",
        json={
            "input_ids": [prompt_token] * prompt_len,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            "rid": rid,
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    response.raise_for_status()


class _ScheduleLogTail:
    """Incrementally read --log-schedule-decisions logs and parse picked-rids
    per pass."""

    def __init__(self, path: str):
        self._path = path
        self._pos = 0
        self._pending = b""
        self.picks = []

    def poll(self):
        try:
            with open(self._path, "rb") as f:
                f.seek(self._pos)
                data = f.read()
                self._pos = f.tell()
        except FileNotFoundError:
            return self.picks
        if not data:
            return self.picks
        self._pending += data
        *lines, self._pending = self._pending.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "ignore")
            if "Schedule prefill" not in line:
                continue
            match = _PICK_RE.search(line)
            if match:
                self.picks.append(ast.literal_eval(match.group(1)))
        return self.picks

    def wait_for(self, predicate, description: str, fail_fast):
        deadline = time.monotonic() + SERVER_WAIT_TIMEOUT_S
        while time.monotonic() < deadline:
            fail_fast()
            self.poll()
            if predicate(self.picks):
                return
            time.sleep(0.01)
        raise AssertionError(
            f"timed out waiting for {description}; last picks={self.picks[-5:]}"
        )


def _first_pick(picks, rid: str):
    """Return (pass index, position within that pass) of the rid's first pick."""
    for index, picked in enumerate(picks):
        if rid in picked:
            return index, picked.index(rid)
    return None


def _picked_count(picks, rid: str) -> int:
    return sum(1 for picked in picks if rid in picked)


class _AgingTestMixin:
    """Shared server launch and scheduling-order assertions for both aging factors."""

    aging_factor = 1.0

    @classmethod
    def setUpClass(cls):
        # Processed tokens needed to flip the order: waited * factor > long - short.
        aging_tokens = (
            math.ceil((LONG_LEN - SHORT_LEN) / cls.aging_factor)
            if cls.aging_factor > 0
            else 0
        )
        # 1.5x margin + 4 chunks: a chunk can be shorter than CHUNK under KV pressure.
        cls.chunks_before_short = math.ceil(aging_tokens / CHUNK * 1.5) + 4
        pacer_chunks = PACER_LEN // CHUNK
        if cls.chunks_before_short + 4 >= pacer_chunks:
            raise RuntimeError(
                f"pacer too short for aging factor {cls.aging_factor}: "
                f"needs > {cls.chunks_before_short + 4} chunks, has {pacer_chunks}"
            )

        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.log_dir = tempfile.mkdtemp(prefix="spf_aging_npu_")
        cls.stdout_path = os.path.join(cls.log_dir, "stdout.log")
        cls.stderr_path = os.path.join(cls.log_dir, "stderr.log")
        cls.stdout = open(cls.stdout_path, "w", encoding="utf-8")
        cls.stderr = open(cls.stderr_path, "w", encoding="utf-8")

        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--device",
                "npu",
                "--attention-backend",
                "ascend",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--trust-remote-code",
                "--tp-size",
                "1",
                "--mem-fraction-static",
                "0.7",
                "--context-length",
                str(CONTEXT_LENGTH),
                "--chunked-prefill-size",
                str(CHUNK),
                "--max-prefill-tokens",
                str(CHUNK),
                "--schedule-policy",
                "shortest-prefill-first",
                "--shortest-prefill-aging-factor",
                str(cls.aging_factor),
                "--log-schedule-decisions",
            ],
            return_stdout_stderr=(cls.stdout, cls.stderr),
            device="npu",
        )

    @classmethod
    def tearDownClass(cls):
        try:
            kill_process_tree(cls.process.pid)
        finally:
            for handle in (cls.stdout, cls.stderr):
                handle.close()
            shutil.rmtree(cls.log_dir, ignore_errors=True)

    def test_request_order(self):
        tail = _ScheduleLogTail(self.stderr_path)
        tail.poll()
        if not tail.picks:
            tail = _ScheduleLogTail(self.stdout_path)
            tail.poll()

        errors = []

        def send(rid, prompt_len, prompt_token):
            try:
                _generate(self.base_url, rid, prompt_len, prompt_token)
            except Exception as exc:  # noqa: BLE001 - surfaced via fail_fast
                errors.append(exc)

        def fail_fast():
            if errors:
                raise AssertionError(f"request failed: {errors[0]!r}") from errors[0]

        pacer = threading.Thread(
            target=send, args=(PACER_RID, PACER_LEN, PACER_TOKEN), daemon=True
        )
        pacer.start()
        tail.wait_for(
            lambda picks: _first_pick(picks, PACER_RID) is not None,
            "the pacer to be admitted",
            fail_fast,
        )
        pacer_picks_at_start = _picked_count(tail.picks, PACER_RID)

        long_thread = threading.Thread(
            target=send, args=(LONG_RID, LONG_LEN, LONG_TOKEN), daemon=True
        )
        long_thread.start()
        target_picks = pacer_picks_at_start + self.chunks_before_short
        tail.wait_for(
            lambda picks: _picked_count(picks, PACER_RID) >= target_picks,
            f"{self.chunks_before_short} pacer chunks after the long request arrived",
            fail_fast,
        )
        self.assertIsNone(
            _first_pick(tail.picks, LONG_RID),
            "the long request was already admitted before the short request "
            "was submitted; the pacer must occupy the whole prefill budget",
        )

        short_thread = threading.Thread(
            target=send, args=(SHORT_RID, SHORT_LEN, SHORT_TOKEN), daemon=True
        )
        short_thread.start()
        for thread in (pacer, long_thread, short_thread):
            thread.join(timeout=REQUEST_TIMEOUT_S)
        self.assertFalse(
            any(t.is_alive() for t in (pacer, long_thread, short_thread)),
            "a request did not finish in time",
        )
        fail_fast()

        tail.poll()
        picks = tail.picks
        long_index = _first_pick(picks, LONG_RID)
        short_index = _first_pick(picks, SHORT_RID)
        self.assertIsNotNone(long_index, f"the long request was never picked: {picks}")
        self.assertIsNotNone(
            short_index, f"the short request was never picked: {picks}"
        )

        if self.aging_factor > 0:
            self.assertLess(
                long_index,
                short_index,
                "aged long request must be admitted before the short one; "
                f"picks={picks}",
            )
            self.assertNotIn(
                PACER_RID,
                picks[short_index[0]],
                "the short request was picked in the same pass as the pacer; "
                "the aged long request must be admitted first; "
                f"picks={picks}",
            )
        else:
            # Short and long can share one pass once the pacer is done; the
            # position within that pass decides the order.
            self.assertLess(
                short_index,
                long_index,
                "without aging the short request must be admitted first; "
                f"picks={picks}",
            )


class TestShortestPrefillAgingEnabled(_AgingTestMixin, CustomTestCase):
    """Testcase: Verify --shortest-prefill-aging-factor lets an aged long request
    be admitted before a later short request.

    [Test Category] Parameter
    [Test Target] --shortest-prefill-aging-factor
    """

    aging_factor = 1.0


class TestShortestPrefillAgingDisabledControl(_AgingTestMixin, CustomTestCase):
    """Testcase: Verify --shortest-prefill-aging-factor 0 keeps plain
    shortest-prefill-first ordering (the short request is picked first).

    [Test Category] Parameter
    [Test Target] --shortest-prefill-aging-factor
    """

    aging_factor = 0.0


if __name__ == "__main__":
    unittest.main()
