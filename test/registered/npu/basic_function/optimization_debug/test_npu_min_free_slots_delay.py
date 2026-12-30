import json
import os
import re
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=400, suite="full-test-8-npu-a3-var", nightly=True)

MAX_RUNNING_REQUESTS = 8
MIN_FREE_SLOTS_DELAY = 4
INITIAL_REQUESTS = 8
QUEUED_REQUESTS = 16
INITIAL_MAX_NEW_TOKENS = 80
# Distinct output lengths make the queued requests finish one at a time, so
# refill prefills are driven by the free-slot threshold instead of draining the
# queue in one shot.
QUEUED_MAX_NEW_TOKENS = [32 + 8 * i for i in range(QUEUED_REQUESTS)]
TPOT_MS_THRESHOLD = 200.0
REQUEST_TIMEOUT = 300
FIRST_TOKEN_TIMEOUT = 60

_PREFILL_RE = re.compile(
    r"Prefill batch.*?#new-seq:\s*(\d+).*?#running-req:\s*(\d+).*?#queue-req:\s*(\d+)"
)
_DECODE_RE = re.compile(r"Decode batch.*?#running-req:\s*(\d+)")


def _prompt(idx: int) -> str:
    body = " ".join(
        f"Sentence {idx}-{j} describes batched prefill and decode scheduling."
        for j in range(10)
    )
    return f"Request {idx}: {body}"


def _read_log_since(path: str, offset: int) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        return f.read()


class TestNpuMinFreeSlotsDelay(CustomTestCase):
    """Testcase: Verify --min-free-slots-delay delays new prefills until at
    least N running-request slots are free, and observe the scheduler forward
    logs (how many requests prefill / decode per batch) plus the measured TPOT.

    [Test Category] Parameter
    [Test Target] --min-free-slots-delay
    """

    @classmethod
    def setUpClass(cls):
        cls.model = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls._log_dir = tempfile.TemporaryDirectory()
        cls._out_log_path = os.path.join(cls._log_dir.name, "out_log.txt")
        cls._err_log_path = os.path.join(cls._log_dir.name, "err_log.txt")
        cls._out_log_file = open(cls._out_log_path, "w+", encoding="utf-8")
        cls._err_log_file = open(cls._err_log_path, "w+", encoding="utf-8")
        other_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--max-running-requests",
            str(MAX_RUNNING_REQUESTS),
            "--min-free-slots-delay",
            str(MIN_FREE_SLOTS_DELAY),
            "--chunked-prefill-size",
            "8192",
            # Log every decode forward so the decode request count is visible
            # for each forward stage.
            "--decode-log-interval",
            "1",
        ]
        # flash_attention_qlens and paged_attention only ship arch22 kernels,
        # so A5 (arch35) runs non-MLA attention through FIA.
        env = {"ASCEND_USE_FIA": "1"} if is_ascend_950() else None
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=other_args,
            env=env,
            return_stdout_stderr=(cls._out_log_file, cls._err_log_file),
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process is not None:
            terminate_and_kill_process_tree(cls.process)
        for name in ("_out_log_file", "_err_log_file"):
            log_file = getattr(cls, name, None)
            if log_file is not None:
                log_file.close()
        log_dir = getattr(cls, "_log_dir", None)
        if log_dir is not None:
            log_dir.cleanup()

    def _stream_generate(self, idx, max_new_tokens, first_token_event=None):
        payload = {
            "text": _prompt(idx),
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
            "stream": True,
        }
        first_ts = None
        last_ts = None
        first_count = 0
        last_count = 0
        with requests.post(
            f"{self.base_url}/generate",
            json=payload,
            stream=True,
            timeout=REQUEST_TIMEOUT,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                body = line[len("data: ") :]
                if body == "[DONE]":
                    break
                event = json.loads(body)
                output_ids = event.get("output_ids") or []
                if not output_ids:
                    continue
                now = time.perf_counter()
                if first_ts is None:
                    first_ts = now
                    first_count = len(output_ids)
                    if first_token_event is not None:
                        first_token_event.set()
                last_ts = now
                last_count = len(output_ids)
        tpot_ms = 0.0
        if first_ts is not None and last_count > first_count:
            tpot_ms = (last_ts - first_ts) * 1000.0 / (last_count - first_count)
        return {"output_tokens": last_count, "tpot_ms": tpot_ms}

    def test_min_free_slots_delay_logs_and_tpot(self):
        server_info = requests.get(f"{self.base_url}/server_info", timeout=30).json()
        self.assertEqual(
            server_info.get("min_free_slots_delay"),
            MIN_FREE_SLOTS_DELAY,
            f"server did not apply --min-free-slots-delay: {server_info}",
        )
        self.assertEqual(server_info.get("max_running_requests"), MAX_RUNNING_REQUESTS)

        # Only inspect logs emitted by this request waves (skip startup and
        # health-check inference logs).
        log_offsets = (
            os.path.getsize(self._out_log_path),
            os.path.getsize(self._err_log_path),
        )

        results = []
        first_token_events = [threading.Event() for _ in range(INITIAL_REQUESTS)]
        with ThreadPoolExecutor(
            max_workers=INITIAL_REQUESTS + QUEUED_REQUESTS
        ) as executor:
            # Wave 1 fills the running batch up to --max-running-requests.
            initial_futures = [
                executor.submit(
                    self._stream_generate,
                    idx,
                    INITIAL_MAX_NEW_TOKENS,
                    first_token_events[idx],
                )
                for idx in range(INITIAL_REQUESTS)
            ]
            for idx, event in enumerate(first_token_events):
                self.assertTrue(
                    event.wait(timeout=FIRST_TOKEN_TIMEOUT),
                    f"initial request {idx} never produced a first token",
                )

            # Wave 2 arrives while the running batch is full, so these requests
            # wait in the queue until --min-free-slots-delay slots free up.
            queued_futures = [
                executor.submit(
                    self._stream_generate,
                    INITIAL_REQUESTS + idx,
                    max_new_tokens,
                )
                for idx, max_new_tokens in enumerate(QUEUED_MAX_NEW_TOKENS)
            ]
            for future in initial_futures + queued_futures:
                results.append(future.result(timeout=REQUEST_TIMEOUT))

        expected_tokens = [INITIAL_MAX_NEW_TOKENS] * INITIAL_REQUESTS + list(
            QUEUED_MAX_NEW_TOKENS
        )
        for idx, (result, expected) in enumerate(zip(results, expected_tokens)):
            self.assertEqual(
                result["output_tokens"],
                expected,
                f"request {idx} did not finish its full decode: {result}",
            )
            self.assertGreater(result["tpot_ms"], 0.0, f"request {idx}: {result}")

        # Wait for the asynchronously captured server logs to include all
        # prefill admissions from both waves.
        total_requests = INITIAL_REQUESTS + QUEUED_REQUESTS
        deadline = time.time() + 10.0
        log_content = ""
        while time.time() < deadline:
            log_content = _read_log_since(
                self._out_log_path, log_offsets[0]
            ) + _read_log_since(self._err_log_path, log_offsets[1])
            prefills = [
                (int(m.group(1)), int(m.group(2)), int(m.group(3)))
                for m in _PREFILL_RE.finditer(log_content)
            ]
            if sum(new_seq for new_seq, _, _ in prefills) >= total_requests:
                break
            time.sleep(0.1)

        prefills = [
            (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            for m in _PREFILL_RE.finditer(log_content)
        ]
        decodes = [int(m.group(1)) for m in _DECODE_RE.finditer(log_content)]

        print(
            "[min-free-slots-delay] forward logs: "
            "prefill batches (#new-seq, #running-req before admission, #queue-req)="
            f"{prefills}; decode batches (#running-req) max="
            f"{max(decodes) if decodes else None}, count={len(decodes)}"
        )

        self.assertGreater(len(prefills), 0, "no 'Prefill batch' forward log found")
        self.assertGreater(len(decodes), 0, "no 'Decode batch' forward log found")
        self.assertGreaterEqual(
            sum(new_seq for new_seq, _, _ in prefills),
            total_requests,
            f"missing prefill admissions in forward logs: {prefills}",
        )

        for new_seq, running, queued in prefills:
            self.assertGreater(new_seq, 0, f"invalid prefill batch: {prefills}")
            free_slots = MAX_RUNNING_REQUESTS - running
            self.assertGreaterEqual(
                free_slots,
                MIN_FREE_SLOTS_DELAY,
                "prefill was admitted before at least "
                f"{MIN_FREE_SLOTS_DELAY} slots were free: {prefills}",
            )
            self.assertLessEqual(
                running + new_seq,
                MAX_RUNNING_REQUESTS,
                f"prefill exceeded --max-running-requests: {prefills}",
            )

        # At least one prefill happened while the batch was still decoding, and
        # prefills were admitted as a batch rather than one by one.
        self.assertTrue(
            any(running > 0 for _, running, _ in prefills),
            f"no prefill was admitted while requests were decoding: {prefills}",
        )
        self.assertGreaterEqual(
            max(new_seq for new_seq, _, _ in prefills),
            MIN_FREE_SLOTS_DELAY,
            f"prefills were not batched by the free-slot threshold: {prefills}",
        )

        # Decode logs report how many requests were in decode at each forward.
        self.assertLessEqual(max(decodes), MAX_RUNNING_REQUESTS)
        self.assertEqual(
            max(decodes),
            MAX_RUNNING_REQUESTS,
            f"decode batch never reached --max-running-requests: {decodes}",
        )

        tpot_values = [result["tpot_ms"] for result in results]
        mean_tpot_ms = sum(tpot_values) / len(tpot_values)
        print(
            f"[min-free-slots-delay] per-request TPOT (ms): "
            f"{[round(v, 2) for v in tpot_values]}"
        )
        print(f"[min-free-slots-delay] mean TPOT: {mean_tpot_ms:.2f} ms")
        self.assertLess(
            mean_tpot_ms,
            TPOT_MS_THRESHOLD,
            f"mean TPOT {mean_tpot_ms:.2f} ms exceeds {TPOT_MS_THRESHOLD} ms",
        )


if __name__ == "__main__":
    unittest.main()
