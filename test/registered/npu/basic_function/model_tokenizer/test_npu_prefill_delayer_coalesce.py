import re
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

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

register_npu_ci(est_time=1800, suite="full-test-2-npu-a3", nightly=True)

MODEL = QWEN3_0_6B_WEIGHTS_PATH
BASE_ARGS = [
    "--tp",
    "2",
    "--attn-dp-size",
    "2",
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
    "--chunked-prefill-size",
    "512",
    "--max-running-requests",
    "16",
    "--enable-metrics",
    "--enable-prefill-delayer",
]

SHORT_PROMPT = "The capital of France is"
LONG_PROMPT = " ".join(
    ["Describe the complete history of artificial intelligence in detail."] * 30
)
# A decode prompt distinct from SHORT_PROMPT so the prefill burst cannot reuse
# it as a cached prefix.
DECODE_PROMPT = "Count upward: one, two, three, four, five."
# ~50 tokens: per-rank pending tokens stay far below the default fill threshold
# (0.9 x chunk) while still exceeding the configured 0.1 x chunk.
MEDIUM_PROMPT = " ".join(
    ["Describe the history of artificial intelligence in detail."] * 4
)

_WAIT_LE5_RE = re.compile(
    r"^sglang:prefill_delayer_wait_forward_passes_bucket\{[^}]*le=\"5(?:\.0)?\""
    r"[^}]*\}\s+(\S+)$",
    re.M,
)
_WAIT_LE0_RE = re.compile(
    r"^sglang:prefill_delayer_wait_forward_passes_bucket\{[^}]*le=\"0(?:\.0)?\""
    r"[^}]*\}\s+(\S+)$",
    re.M,
)
_WAIT_COUNT_RE = re.compile(
    r"^sglang:prefill_delayer_wait_forward_passes_count(?:\{[^}]*\})?\s+(\S+)$",
    re.M,
)
_OUTCOME_RE_TEMPLATE = (
    r'^sglang:prefill_delayer_outcomes_total\{[^}]*output_reason="%s"[^}]*\}'
    r"\s+(\S+)$"
)


def _generate(base_url: str, text: str, max_new_tokens: int, ignore_eos: bool = False):
    return requests.post(
        f"{base_url}/generate",
        json={
            "text": text,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": ignore_eos,
            },
        },
        timeout=300,
    )


def _assert_generate_ok(test_case: CustomTestCase, response):
    test_case.assertEqual(response.status_code, 200, response.text)
    data = response.json()
    if isinstance(data, list):
        data = data[0]
    test_case.assertTrue(
        data.get("text", "").strip(), f"Empty generation output: {data}"
    )


class _CoalesceServerTestBase(CustomTestCase):
    extra_args = []
    mode_args = ["--prefill-delayer-mode", "coalesce"]

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[*BASE_ARGS, *cls.mode_args, *cls.extra_args],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _metrics(self) -> str:
        response = requests.get(f"{self.base_url}/metrics", timeout=10)
        self.assertEqual(response.status_code, 200, response.text)
        return response.text

    def _wait_for_metrics(self, predicate, timeout: float = 10.0) -> str:
        deadline = time.time() + timeout
        metrics = self._metrics()
        while not predicate(metrics) and time.time() < deadline:
            time.sleep(0.5)
            metrics = self._metrics()
        return metrics

    def _assert_reason_in_metrics(self, reason: str, timeout: float = 10.0):
        expected = f'output_reason="{reason}"'
        metrics = self._wait_for_metrics(lambda text: expected in text, timeout)
        self.assertIn("sglang:prefill_delayer_outcomes_total", metrics)
        self.assertIn('input_estimation="coalesce"', metrics)
        self.assertIn(
            expected,
            metrics,
            f"Expected exactly {expected} in metrics:\n"
            + "\n".join(
                line for line in metrics.splitlines() if "prefill_delayer" in line
            ),
        )

    def _wait_forward_passes_counts(self):
        metrics = self._metrics()
        within = sum(float(v) for v in _WAIT_LE5_RE.findall(metrics))
        zero = sum(float(v) for v in _WAIT_LE0_RE.findall(metrics))
        total = sum(float(v) for v in _WAIT_COUNT_RE.findall(metrics))
        return within, zero, total

    def _outcome_count(self, reason: str) -> float:
        pattern = re.compile(_OUTCOME_RE_TEMPLATE % re.escape(reason), re.M)
        return sum(float(v) for v in pattern.findall(self._metrics()))

    def _assert_reason_delta(self, reason: str, baseline: float, timeout: float = 10.0):
        """At least one new release with `reason` must happen during the burst."""
        deadline = time.time() + timeout
        delta = 0.0
        while time.time() < deadline:
            delta = self._outcome_count(reason) - baseline
            if delta > 0:
                break
            time.sleep(0.5)
        self.assertGreater(
            delta,
            0,
            f'expected new output_reason="{reason}" releases during the burst, '
            "but the counter did not grow",
        )

    def _assert_wait_forward_passes_within_five(self, baseline):
        """At least one burst prefill must be released within 5 forward passes,
        excluding zero-wait samples (e.g. a `no_decode` release). Default
        stall_ticks=10 cannot release the burst within <=5 passes, while
        stall_ticks=1 releases it after 1; use deltas against `baseline` so
        warmup samples are excluded, and subtract the le=0 delta so zero-wait
        samples cannot satisfy the short-wait assertion."""
        deadline = time.time() + 10.0
        base_within, base_zero, base_total = baseline
        within = zero = total = 0.0
        while time.time() < deadline:
            cur_within, cur_zero, cur_total = self._wait_forward_passes_counts()
            within = cur_within - base_within
            zero = cur_zero - base_zero
            total = cur_total - base_total
            if total > 0:
                break
            time.sleep(0.5)
        self.assertGreater(
            total, 0, "no burst prefill wait_forward_passes samples observed"
        )
        self.assertGreater(
            within - zero,
            0,
            "no burst prefill was released within <=5 forward passes "
            f"(delta le=5={within}, le=0={zero}, total={total}); "
            "default stall_ticks=10 would cause this",
        )

    def _run_decode_then_prefills(
        self,
        *,
        decode_count: int = 4,
        prefill_count: int = 6,
        prefill_prompt: str = SHORT_PROMPT,
        prefill_tokens: int = 16,
        decode_prompt: str = LONG_PROMPT,
        decode_tokens: int = 512,
        decode_lead_sleep: float = 0.5,
        on_decode_started=None,
    ):
        """Prime running decode work, then submit a burst of prefill requests."""
        workers = decode_count + prefill_count
        # Release all prefill requests at once so the coalesce group does not
        # accumulate extra hold ticks from staggered arrivals.
        barrier = threading.Barrier(prefill_count)

        def send_prefill(prompt, max_tokens):
            barrier.wait()
            return _generate(self.base_url, prompt, max_tokens)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            decode_futures = [
                executor.submit(
                    _generate, self.base_url, decode_prompt, decode_tokens, True
                )
                for _ in range(decode_count)
            ]
            # The decode requests' initial prefills (released as `no_decode`,
            # wait=0) are done by now and they are actively decoding.
            time.sleep(decode_lead_sleep)
            if on_decode_started is not None:
                on_decode_started()
            prefill_futures = [
                executor.submit(send_prefill, prefill_prompt, prefill_tokens)
                for _ in range(prefill_count)
            ]
            for future in [*decode_futures, *prefill_futures]:
                _assert_generate_ok(self, future.result())

    def _run_short_burst(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(_generate, self.base_url, SHORT_PROMPT, 32)
                for _ in range(4)
            ]
            for future in futures:
                _assert_generate_ok(self, future.result())


class TestPrefillDelayerCoalesceBasics(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-mode coalesce starts and produces
    coalesce delayer metrics.

    [Test Category] Parameter
    [Test Target] --prefill-delayer-mode
    """

    def test_coalesce_workload_metrics(self):
        self._run_short_burst()

        metrics = self._wait_for_metrics(
            lambda text: (
                "sglang:prefill_delayer_outcomes_total" in text
                and 'input_estimation="coalesce"' in text
            )
        )
        self.assertIn("sglang:prefill_delayer_outcomes_total", metrics)
        self.assertIn('input_estimation="coalesce"', metrics)
        self.assertIn("sglang:prefill_delayer_wait_forward_passes", metrics)
        self.assertIn("sglang:prefill_delayer_wait_seconds", metrics)


class TestPrefillDelayerModeLegacy(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-mode legacy uses the legacy delayer and
    ignores the coalesce-only fill/stall/ttft/kv-high parameters even when set.

    [Test Category] Parameter
    [Test Target] --prefill-delayer-mode
    """

    mode_args = ["--prefill-delayer-mode", "legacy"]
    extra_args = [
        "--prefill-delayer-fill-ratio",
        "0.0001",
        "--prefill-delayer-stall-ticks",
        "1",
        "--prefill-delayer-ttft-ticks",
        "1",
        "--prefill-delayer-kv-high-watermark",
        "0.0001",
    ]

    def test_legacy_mode_ignores_coalesce_params(self):
        self._run_short_burst()

        metrics = self._wait_for_metrics(
            lambda text: "sglang:prefill_delayer_outcomes_total" in text
        )
        self.assertIn("sglang:prefill_delayer_outcomes_total", metrics)
        self.assertNotIn('input_estimation="coalesce"', metrics)
        for reason in (
            "interval",
            "no_decode",
            "kv_high",
            "ttft",
            "partial",
            "stall_unaligned",
            "align",
            "fill",
            "stall",
            "fill_wait",
        ):
            self.assertNotIn(f'output_reason="{reason}"', metrics)


class TestPrefillDelayerCoalesceFillRatio(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-fill-ratio release (output_reason=fill).

    [Test Category] Parameter
    [Test Target] --prefill-delayer-fill-ratio
    """

    extra_args = [
        "--prefill-delayer-fill-ratio",
        "0.1",
        "--prefill-delayer-stall-ticks",
        "1000",
        "--prefill-delayer-ttft-ticks",
        "1000",
        "--prefill-delayer-kv-high-watermark",
        "1.0",
    ]

    def test_fill_release_reason(self):
        self._run_decode_then_prefills(
            decode_count=4,
            prefill_count=8,
            prefill_prompt=MEDIUM_PROMPT,
            prefill_tokens=64,
        )

        self._assert_reason_in_metrics("fill")


class TestPrefillDelayerCoalesceStallTicks(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-stall-ticks release.

    [Test Category] Parameter
    [Test Target] --prefill-delayer-stall-ticks
    """

    extra_args = [
        "--prefill-delayer-fill-ratio",
        "1.0",
        "--prefill-delayer-stall-ticks",
        "1",
        "--prefill-delayer-ttft-ticks",
        "10000",
        "--prefill-delayer-kv-high-watermark",
        "1.0",
    ]

    def test_stall_release_reason(self):
        # Long decode window so the default stall_ticks=10 would also fire; the
        # wait histogram delta assertion below checks at least one release
        # waited 1..5 passes, which default stall_ticks=10 cannot produce.
        # Baselines are captured once the decode requests are actively decoding,
        # so their initial prefills (released as `no_decode`, wait=0) are not
        # counted as burst samples.
        baselines = {}

        def capture_baselines():
            baselines["wait"] = self._wait_forward_passes_counts()
            baselines["stall"] = self._outcome_count("stall")

        self._run_decode_then_prefills(
            decode_count=4,
            prefill_count=6,
            decode_prompt=DECODE_PROMPT,
            on_decode_started=capture_baselines,
        )

        self._assert_reason_delta("stall", baselines["stall"])
        self._assert_wait_forward_passes_within_five(baselines["wait"])


class TestPrefillDelayerCoalesceTtftTicks(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-ttft-ticks release.

    [Test Category] Parameter
    [Test Target] --prefill-delayer-ttft-ticks
    """

    extra_args = [
        "--prefill-delayer-fill-ratio",
        "1.0",
        "--prefill-delayer-stall-ticks",
        "10000",
        "--prefill-delayer-ttft-ticks",
        "1",
        "--prefill-delayer-kv-high-watermark",
        "1.0",
    ]

    def test_ttft_release_reason(self):
        # Keep the decode window below the default ttft_ticks=200 passes, so a
        # "ttft" release only happens with ttft_ticks=1.
        self._run_decode_then_prefills(
            decode_count=4, prefill_count=6, decode_tokens=128
        )

        self._assert_reason_in_metrics("ttft")


class TestPrefillDelayerCoalesceKvHighWatermark(_CoalesceServerTestBase):
    """Testcase: Verify --prefill-delayer-kv-high-watermark release.

    [Test Category] Parameter
    [Test Target] --prefill-delayer-kv-high-watermark
    """

    extra_args = [
        "--max-total-tokens",
        "20000",
        "--prefill-delayer-fill-ratio",
        "1.0",
        "--prefill-delayer-stall-ticks",
        "10000",
        "--prefill-delayer-ttft-ticks",
        "10000",
        "--prefill-delayer-kv-high-watermark",
        "0.0001",
    ]

    def test_kv_high_release_reason(self):
        self._run_decode_then_prefills(decode_count=4, prefill_count=6)

        self._assert_reason_in_metrics("kv_high")


if __name__ == "__main__":
    unittest.main()
