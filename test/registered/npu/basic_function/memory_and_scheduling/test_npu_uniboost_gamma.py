import json
import os
import random
import re
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from statistics import median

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
    """Stream /generate and return TTFT and finish reason."""
    start = time.perf_counter()
    ttft = None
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
            meta = chunk.get("meta_info") or {}
            if meta.get("finish_reason"):
                reason = meta["finish_reason"]
                finish_reason = (
                    reason.get("type") if isinstance(reason, dict) else reason
                )
    return {"ttft": ttft, "finish_reason": finish_reason}


def run_mixed_burst(base_url: str, num_hot: int = 8, rounds: int = 3):
    """Per round: a blocker occupies the only slot, then a long cold prompt and
    short shared-prefix requests queue behind it. Under FCFS the cold prompt is
    admitted by arrival order and delays every hot request; under uniboost the
    hot requests' small uncached work is boosted ahead of it."""
    hot_ttfts, cold_ttfts = [], []
    for round_idx in range(rounds):

        def _payload(text: str) -> dict:
            return {
                "text": text,
                "sampling_params": {
                    "max_new_tokens": 8,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                "stream": True,
            }

        with ThreadPoolExecutor(max_workers=num_hot + 2) as pool:
            futures = [
                pool.submit(
                    stream_generate_ttft,
                    base_url,
                    _payload(build_cold_prompt(seed=1000 + round_idx)),
                )
            ]
            time.sleep(0.3)
            futures.append(
                pool.submit(
                    stream_generate_ttft,
                    base_url,
                    _payload(build_cold_prompt(seed=20260101 + round_idx)),
                )
            )
            time.sleep(0.05)
            for i in range(num_hot):
                futures.append(
                    pool.submit(
                        stream_generate_ttft,
                        base_url,
                        _payload(
                            SHARED_PASSAGE
                            + f"\n\nQuestion {round_idx}-{i}: What invention carried "
                            "market prices faster than any courier? Answer in one word."
                        ),
                    )
                )
            results = [f.result() for f in futures]

        for r in results:
            assert r["ttft"] is not None, "no token was streamed back"
            assert r["finish_reason"] in ("stop", "length"), (
                f"unexpected finish_reason: {r['finish_reason']}"
            )
        cold_ttfts.append(results[1]["ttft"])
        hot_ttfts.extend(r["ttft"] for r in results[2:])
    return hot_ttfts, cold_ttfts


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
    """Testcase: Verify --uniboost-gamma with --schedule-policy uniboost:
    cache-hot requests get admitted ahead of a queued cold prompt, so their
    median TTFT is at least 20% lower than the FCFS baseline.

    [Test Category] Parameter
    [Test Target] --uniboost-gamma
    """

    @classmethod
    def setUpClass(cls):
        try:
            # 1) FCFS baseline
            cls._launch(BASE_ARGS)
            cls.fcfs_hot_ttfts, cls.fcfs_cold_ttfts = run_mixed_burst(cls.base_url)
            cls._stop(graceful=True)
            # 2) UniBoost with --uniboost-gamma
            cls._launch(UNIBOOST_ARGS)
            cls.uniboost_hot_ttfts, cls.uniboost_cold_ttfts = run_mixed_burst(
                cls.base_url
            )
        except BaseException:
            cls._stop()
            raise

    @classmethod
    def tearDownClass(cls):
        cls._stop()

    def test_mixed_burst_requests_complete(self):
        self.assertTrue(self.fcfs_hot_ttfts)
        self.assertTrue(self.fcfs_cold_ttfts)
        self.assertTrue(self.uniboost_hot_ttfts)
        self.assertTrue(self.uniboost_cold_ttfts)

    def test_hot_request_ttft_improves(self):
        fcfs_median = median(self.fcfs_hot_ttfts)
        uniboost_median = median(self.uniboost_hot_ttfts)
        self.assertLess(
            uniboost_median,
            fcfs_median * 0.8,
            f"UniBoost did not improve cache-hot TTFT: "
            f"median {uniboost_median:.3f}s vs FCFS {fcfs_median:.3f}s",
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
