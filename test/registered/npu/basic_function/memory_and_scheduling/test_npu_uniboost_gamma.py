import json
import os
import random
import re
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=1800, suite="full-test-1-npu-a3", nightly=True)

MODEL = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
# A single running slot forces every concurrent request to wait in the queue
# (the only place where the schedule policy applies); chunked prefill
# (2048 tokens per pass) makes the long cold prompt occupy several prefill
# passes so its delay is measurable.
BASE_ARGS = [
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--chunked-prefill-size",
    "2048",
    "--max-running-requests",
    "1",
    "--mem-fraction-static",
    "0.8",
]
# Two distinct gamma values with --schedule-policy uniboost fixed. The default
# gamma is 10.0, so passing 10 cannot tell a working --uniboost-gamma apart
# from an ignored one; 0.1 boosts short (cache-hot) work strongly while 1000
# decays the boost to ~0 so admission falls back to arrival order.
GAMMA_LOW = "0.1"
GAMMA_HIGH = "1000"
UNIBOOST_LOW_GAMMA_ARGS = BASE_ARGS + [
    "--schedule-policy",
    "uniboost",
    "--uniboost-gamma",
    GAMMA_LOW,
]
UNIBOOST_HIGH_GAMMA_ARGS = BASE_ARGS + [
    "--schedule-policy",
    "uniboost",
    "--uniboost-gamma",
    GAMMA_HIGH,
]
# Starting gamma for the gamma-Ada test, whose refit must move gamma off 10.0.
UNIBOOST_ARGS = BASE_ARGS + [
    "--schedule-policy",
    "uniboost",
    "--uniboost-gamma",
    "10",
]
GAMMA_ADA_ARGS = UNIBOOST_ARGS + ["--enable-uniboost-gamma-ada"]

# Shared passage reused by every "hot" request: its uncached prefill work is
# tiny next to the 9000-word cold prompt, and near zero once the first hot
# request has filled the radix cache.
SHARED_PASSAGE = (
    "The industrial revolution reshaped Europe in the nineteenth century. "
    "Steam power replaced water wheels, railways connected port cities with "
    "inland factories, and telegraph lines carried market prices faster than "
    "any courier. Workers migrated from villages into growing urban centers, "
    "where new social classes emerged alongside mechanized production. "
) * 8

_COLD_WORDS = [
    "harbor",
    "meadow",
    "quartz",
    "lantern",
    "orbit",
    "canvas",
    "thicket",
    "beacon",
    "granite",
    "willow",
    "compass",
    "cobalt",
    "tundra",
    "sparrow",
    "marble",
    "cinder",
]
_REFIT_RE = re.compile(r"UniBoost gamma-Ada refit #(\d+): gamma=([0-9.eE+-]+)")


def build_cold_prompt(num_words: int = 9000, seed: int = 20260101) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(_COLD_WORDS) for _ in range(num_words))


def stream_generate_ttft(base_url: str, payload: dict) -> dict:
    """Stream /generate and return TTFT, first-token wall time, and finish reason."""
    start = time.perf_counter()
    ttft = None
    first_token_at = None
    finish_reason = None
    with requests.post(
        base_url + "/generate", json=payload, stream=True, timeout=600
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            body = line[len(b"data:") :].strip()
            if body == b"[DONE]":
                break
            chunk = json.loads(body)
            if "error" in chunk:
                raise AssertionError(f"server error chunk: {chunk['error']}")
            if chunk.get("text") and ttft is None:
                ttft = time.perf_counter() - start
                first_token_at = time.time()
            meta = chunk.get("meta_info") or {}
            if meta.get("finish_reason"):
                reason = meta["finish_reason"]
                finish_reason = (
                    reason.get("type") if isinstance(reason, dict) else reason
                )
    return {
        "ttft": ttft,
        "first_token_at": first_token_at,
        "finish_reason": finish_reason,
    }


def run_mixed_burst(base_url: str, num_hot: int = 8, rounds: int = 3):
    """Per round: a blocker occupies the only slot, then a long cold prompt and
    short shared-prefix requests queue behind it. Returns one dict per round
    holding the cold request's and the hot requests' stream results; with a
    single running slot the request admitted first emits the earliest first
    token."""

    def _payload(text: str, max_new_tokens: int = 8) -> dict:
        return {
            "text": text,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0,
                "ignore_eos": True,
            },
            "stream": True,
        }

    rounds_out = []
    for round_idx in range(rounds):
        with ThreadPoolExecutor(max_workers=num_hot + 2) as pool:
            # The blocker only has to hold the single running slot while the
            # cold prompt and the hot burst queue up behind it: its 128 decode
            # tokens give a multi-second window for the staging below.
            blocker = pool.submit(
                stream_generate_ttft,
                base_url,
                _payload(build_cold_prompt(seed=1000 + round_idx), max_new_tokens=128),
            )
            time.sleep(0.3)
            cold = pool.submit(
                stream_generate_ttft,
                base_url,
                _payload(build_cold_prompt(seed=20260101 + round_idx)),
            )
            # Let the cold prompt enter the waiting queue before the hot burst
            # so arrival order is deterministic.
            time.sleep(0.2)
            hot_futures = [
                pool.submit(
                    stream_generate_ttft,
                    base_url,
                    _payload(
                        SHARED_PASSAGE
                        + f"\n\nQuestion {round_idx}-{i}: What invention carried "
                        "market prices faster than any courier? Answer in one word."
                    ),
                )
                for i in range(num_hot)
            ]
            blocker_result = blocker.result()
            cold_result = cold.result()
            hot_results = [f.result() for f in hot_futures]

        for r in [blocker_result, cold_result, *hot_results]:
            assert r["ttft"] is not None, "no token was streamed back"
            assert r["finish_reason"] in ("stop", "length"), (
                f"unexpected finish_reason: {r['finish_reason']}"
            )
        rounds_out.append({"cold": cold_result, "hots": hot_results})
    return rounds_out


class _LoggedServerMixin:
    """Launch a server with stdout/stderr captured to temp files."""

    @classmethod
    def _launch(cls, server_args):
        cls.base_url = DEFAULT_URL_FOR_TEST
        out_fd, cls._out_path = tempfile.mkstemp(prefix="uniboost_out_", suffix=".log")
        os.close(out_fd)
        err_fd, cls._err_path = tempfile.mkstemp(prefix="uniboost_err_", suffix=".log")
        os.close(err_fd)
        cls._out_file = open(cls._out_path, "w", encoding="utf-8")
        cls._err_file = open(cls._err_path, "w", encoding="utf-8")
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=server_args,
            return_stdout_stderr=(cls._out_file, cls._err_file),
        )

    @classmethod
    def _stop(cls, *, graceful: bool = False):
        if getattr(cls, "process", None):
            if graceful:
                # Stop between two servers in the same class: SIGTERM first
                # so device memory and the port are released cleanly.
                terminate_and_kill_process_tree(cls.process)
            else:
                kill_process_tree(cls.process.pid)
            cls.process = None
        for fh in (getattr(cls, "_out_file", None), getattr(cls, "_err_file", None)):
            if fh:
                try:
                    fh.close()
                except OSError:
                    pass
        for path in (getattr(cls, "_out_path", None), getattr(cls, "_err_path", None)):
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _read_logs(self) -> str:
        content = ""
        for path in (self._out_path, self._err_path):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content += f.read()
            except OSError:
                pass
        return content


class TestUniboostGamma(_LoggedServerMixin, CustomTestCase):
    """Testcase: Verify --uniboost-gamma with --schedule-policy uniboost changes
    the admission order: a small gamma boosts cache-hot requests ahead of a
    queued cold prompt, while a large gamma decays the boost so the cold prompt
    (which arrived first) is admitted first.

    [Test Category] Parameter
    [Test Target] --uniboost-gamma
    """

    @classmethod
    def setUpClass(cls):
        try:
            # 1) Small gamma: strong boost, hot requests jump the cold prompt.
            cls._launch(UNIBOOST_LOW_GAMMA_ARGS)
            cls.low_gamma_rounds = run_mixed_burst(cls.base_url)
            cls._stop(graceful=True)
            # 2) Large gamma: boost decays, arrival order admits the cold prompt.
            cls._launch(UNIBOOST_HIGH_GAMMA_ARGS)
            cls.high_gamma_rounds = run_mixed_burst(cls.base_url)
        except BaseException:
            cls._stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls._stop()

    def _assert_admission_order(self, rounds, *, hot_first: bool, gamma: str):
        expected = "hot" if hot_first else "cold"
        for i, r in enumerate(rounds):
            hot_at = min(h["first_token_at"] for h in r["hots"])
            cold_at = r["cold"]["first_token_at"]
            msg = (
                f"round {i}: gamma={gamma} should admit {expected} first, but "
                f"hot first token arrived at {hot_at:.3f}s and cold at "
                f"{cold_at:.3f}s"
            )
            if hot_first:
                self.assertLess(hot_at, cold_at, msg)
            else:
                self.assertGreater(hot_at, cold_at, msg)

    def test_low_gamma_admits_hot_before_cold(self):
        self._assert_admission_order(
            self.low_gamma_rounds, hot_first=True, gamma=GAMMA_LOW
        )

    def test_high_gamma_admits_cold_before_hot(self):
        self._assert_admission_order(
            self.high_gamma_rounds, hot_first=False, gamma=GAMMA_HIGH
        )


class TestUniboostGammaAda(_LoggedServerMixin, CustomTestCase):
    """Testcase: Verify --enable-uniboost-gamma-ada refits gamma online: after
    more than 256 completions a refit log is emitted and gamma moves away from
    its initial value.

    [Test Category] Parameter
    [Test Target] --enable-uniboost-gamma-ada
    """

    @classmethod
    def setUpClass(cls):
        try:
            cls._launch(GAMMA_ADA_ARGS)
        except BaseException:
            cls._stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls._stop()

    def test_adaptive_gamma_refit(self):
        # 10 waves x 32 concurrent requests = 320 completions, above the
        # 256-sample refit window (GAMMA_ADA_REFIT_EVERY).
        waves, concurrency = 10, 32
        for wave in range(waves):
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [
                    pool.submit(
                        requests.post,
                        self.base_url + "/generate",
                        timeout=120,
                        json={
                            "text": f"Count from {wave} to {wave + 3}.",
                            "sampling_params": {
                                "max_new_tokens": 8,
                                "temperature": 0,
                            },
                        },
                    )
                    for _ in range(concurrency)
                ]
                for future in futures:
                    resp = future.result()
                    self.assertEqual(resp.status_code, 200)
                    self.assertTrue(resp.json()["text"], "empty generation")
        health = requests.get(self.base_url + "/health", timeout=30)
        self.assertEqual(health.status_code, 200)

        # The live gamma is scheduler-internal; the refit log line is the only
        # external evidence that the online tuner fired and moved gamma.
        refits = _REFIT_RE.findall(self._read_logs())
        self.assertGreaterEqual(
            len(refits),
            1,
            "no 'UniBoost gamma-Ada refit' line was logged; the online "
            "tuner did not fire despite >= 256 completed requests",
        )
        moved_gamma = float(refits[-1][1])
        self.assertNotAlmostEqual(
            moved_gamma,
            10.0,
            delta=0.5,
            msg=f"gamma-Ada fired {len(refits)} time(s) but gamma never left "
            f"its initial value (last gamma={moved_gamma})",
        )


if __name__ == "__main__":
    unittest.main()
