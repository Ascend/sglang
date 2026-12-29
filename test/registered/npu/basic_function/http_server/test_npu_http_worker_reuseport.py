import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=400, suite="full-test-1-npu-a3", nightly=True)

MODEL = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
TOKENIZER_WORKERS = 4


def _count_listening_sockets(port: int) -> int:
    """Count LISTEN sockets on `port` from the IPv4 and IPv6 /proc tables."""
    count = 0
    for proc_path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(proc_path, "r", encoding="utf-8") as fh:
                lines = fh.read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) < 4 or fields[3] != "0A":
                continue
            _, hex_port = fields[1].rsplit(":", 1)
            if int(hex_port, 16) == port:
                count += 1
    return count


class TestHttpWorkerReuseport(CustomTestCase):
    """Testcase: Verify --enable-http-worker-reuseport gives each Uvicorn worker
    its own SO_REUSEPORT listener and serves concurrent requests.

    [Test Category] Parameter
    [Test Target] --enable-http-worker-reuseport
    """

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls._out_fd, cls.out_path = tempfile.mkstemp(
            prefix="reuseport_out_", suffix=".log"
        )
        os.close(cls._out_fd)
        cls._err_fd, cls.err_path = tempfile.mkstemp(
            prefix="reuseport_err_", suffix=".log"
        )
        os.close(cls._err_fd)
        cls.out_file = open(cls.out_path, "w", encoding="utf-8")
        cls.err_file = open(cls.err_path, "w", encoding="utf-8")

        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "ascend",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--tokenizer-worker-num",
                str(TOKENIZER_WORKERS),
                "--enable-http-worker-reuseport",
            ],
            return_stdout_stderr=(cls.out_file, cls.err_file),
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)
        for fh in (cls.out_file, cls.err_file):
            try:
                fh.close()
            except OSError:
                pass
        for path in (cls.out_path, cls.err_path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _read_logs(self) -> str:
        content = ""
        for path in (self.out_path, self.err_path):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content += f.read()
            except OSError:
                pass
        return content

    def test_log_reports_reuseport_workers(self):
        expected = f"with {TOKENIZER_WORKERS} SO_REUSEPORT workers"
        deadline = time.time() + 30
        logs = ""
        while time.time() < deadline:
            logs = self._read_logs()
            if expected in logs:
                break
            time.sleep(0.5)
        self.assertIn(expected, logs)

    def test_each_worker_has_own_listener(self):
        """SO_REUSEPORT gives every worker its own LISTEN socket on the port;
        a shared inherited socket would show only one LISTEN entry."""
        port = urlparse(self.base_url).port
        deadline = time.time() + 30
        count = _count_listening_sockets(port)
        while time.time() < deadline and count != TOKENIZER_WORKERS:
            time.sleep(0.5)
            count = _count_listening_sockets(port)
        self.assertEqual(
            count,
            TOKENIZER_WORKERS,
            f"expected {TOKENIZER_WORKERS} LISTEN sockets on port {port}, "
            f"found {count}; logs:\n{self._read_logs()}",
        )

    def test_concurrent_requests(self):
        def send_request():
            return requests.post(
                f"{self.base_url}/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 32,
                    },
                },
                timeout=180,
            )

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(send_request) for _ in range(8)]
            for future in futures:
                response = future.result()
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                if isinstance(data, list):
                    data = data[0]
                self.assertIn("Paris", data.get("text", ""))


if __name__ == "__main__":
    unittest.main()
