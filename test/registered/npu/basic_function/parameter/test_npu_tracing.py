"""NPU parameter tests for OTLP tracing flags.

Covers --enable-trace, --trace-modules, --otlp-traces-endpoint and
--otlp-service-name, ported from the GPU integration suite in
test/registered/observability/test_tracing.py (single-card server flow).
"""

import os

# Configure the OTLP exporter for faster test execution. Must be set before
# importing sglang's trace module and launching the server.
os.environ.setdefault("SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS", "50")
os.environ.setdefault("SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE", "4")

import time
import unittest
import uuid

import requests

from sglang.srt.observability.req_time_stats import RequestStage
from sglang.srt.utils import kill_process_tree
from sglang.srt.utils.network import get_free_port
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.eventually import eventually
from sglang.test.otel_collector import LightweightOtlpCollector
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=600, suite="full-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=600, suite="extra-b-test-1-npu-a3")

# Expected spans per trace level, kept in sync with
# test/registered/observability/test_tracing.py.
EXPECTED_SPANS_LEVEL_1 = [
    RequestStage.PREFILL_FORWARD.stage_name,
    RequestStage.DECODE_FORWARD.stage_name,
]
EXPECTED_SPANS_LEVEL_2 = EXPECTED_SPANS_LEVEL_1 + [
    RequestStage.REQUEST_PROCESS.stage_name,
]
EXPECTED_SPANS_LEVEL_3 = EXPECTED_SPANS_LEVEL_2 + [
    RequestStage.DECODE_LOOP.stage_name,
]


def _launch_npu_server(collector, extra_args, env=None):
    """Launch an NPU server that exports OTLP traces to ``collector``."""
    server_env = {
        "ASCEND_USE_FIA": "1",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "grpc",
    }
    if env:
        server_env.update(env)
    return popen_launch_server(
        LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=[
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--enable-trace",
            "--otlp-traces-endpoint",
            f"127.0.0.1:{collector.port}",
            *extra_args,
        ],
        env=server_env,
    )


def _service_names_for_trace(collector, trace_id):
    """Read the resource-level service.name for spans of one trace.

    otel_collector.Span does not expose resource attributes on this branch yet
    (PR #61241 adds Span.resource_attributes on main), so parse the raw OTLP
    payload stored by the collector.
    """
    with collector._lock:
        raw_traces = list(collector._raw_traces)
    names = set()
    for trace_data in raw_traces:
        for resource_spans in trace_data.get("resource_spans", []):
            spans = [
                span
                for scope_spans in resource_spans.get("scope_spans", [])
                for span in scope_spans.get("spans", [])
            ]
            if not any(span.get("trace_id") == trace_id for span in spans):
                continue
            for attr in resource_spans.get("resource", {}).get("attributes", []):
                if attr.get("key") == "service.name":
                    names.add(attr.get("value", {}).get("string_value"))
    return names


class TestNpuTracing(CustomTestCase):
    """Verify OTLP trace export enabled by the tracing parameters on NPU."""

    service_name = "sglang-npu-test"

    @classmethod
    def setUpClass(cls):
        cls.collector = LightweightOtlpCollector(port=get_free_port())
        cls.collector.start()
        time.sleep(0.2)

        cls.process = _launch_npu_server(
            cls.collector,
            [
                "--trace-modules",
                "request,mooncake",
                "--otlp-service-name",
                cls.service_name,
            ],
            env={
                # --otlp-service-name must take precedence over this env var.
                "OTEL_SERVICE_NAME": "sglang-env-test",
                "SGLANG_TRACE_LEVEL": "3",
            },
        )

        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/health_generate")
        assert response.status_code == 200

        # Drop warmup spans so each test starts from a clean collector.
        cls.collector.clear()

    @classmethod
    def tearDownClass(cls):
        if cls.process:
            kill_process_tree(cls.process.pid)
        if cls.collector:
            cls.collector.stop()

    def setUp(self):
        """Wait for spans to be drained before each test."""
        max_wait_seconds = 10
        check_interval = 0.2
        elapsed = 0
        consecutive_zero_count = 0
        required_consecutive_zeros = 3

        while elapsed < max_wait_seconds:
            span_count = self.collector.count_spans()
            if span_count == 0:
                consecutive_zero_count += 1
                if consecutive_zero_count >= required_consecutive_zeros:
                    break
            else:
                consecutive_zero_count = 0
                self.collector.clear()
            time.sleep(check_interval)
            elapsed += check_interval
        else:
            raise RuntimeError(
                f"Timeout waiting for spans to drain after {max_wait_seconds}s. "
                f"Remaining spans: {self.collector.count_spans()}"
            )

    def _send_request_and_wait(self, text, max_new_tokens=16, trace_level=None):
        """Set the trace level, send a generate request and wait for export."""
        if trace_level is not None:
            response = requests.get(
                f"{DEFAULT_URL_FOR_TEST}/set_trace_level?level={trace_level}"
            )
            self.assertEqual(response.status_code, 200)
            self.collector.clear()

        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": text,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                "stream": False,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)

        if trace_level == 0:
            # Tracing is disabled, so wait long enough for a leak to show up.
            time.sleep(2)
        else:
            # Let the batch exporter deliver the spans for this request.
            time.sleep(0.5)

    def _assert_spans_present(self, expected_spans, timeout=30):
        @eventually(timeout=timeout)
        def check_spans():
            span_names = self.collector.get_span_names()
            missing = set(expected_spans) - span_names
            self.assertFalse(
                missing,
                f"Missing spans {sorted(missing)}; got {sorted(span_names)}",
            )

        check_spans()

    def test_otlp_service_name_overrides_env(self):
        """--otlp-service-name overrides OTEL_SERVICE_NAME on exported spans."""
        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/set_trace_level?level=3")
        self.assertEqual(response.status_code, 200)
        self.collector.clear()

        trace_id = uuid.uuid4().bytes
        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            headers={"traceparent": f"00-{trace_id.hex()}-0000000000000001-01"},
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 8,
                    "ignore_eos": True,
                },
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)

        @eventually(timeout=30)
        def check_service_name():
            spans = [
                span for span in self.collector.get_spans() if span.trace_id == trace_id
            ]
            expected_spans = {
                RequestStage.TOKENIZE.stage_name,
                RequestStage.PREFILL_FORWARD.stage_name,
                RequestStage.DECODE_FORWARD.stage_name,
            }
            span_names = {span.name for span in spans}
            self.assertTrue(
                expected_spans.issubset(span_names),
                f"Missing request spans: {expected_spans - span_names}",
            )
            service_names = _service_names_for_trace(self.collector, trace_id)
            self.assertEqual(
                service_names,
                {self.service_name},
                f"Expected service.name={self.service_name!r} for trace "
                f"{trace_id.hex()}, got {service_names}",
            )

        check_service_name()

    def test_trace_level_0(self):
        """Trace level 0 exports no spans."""
        self._send_request_and_wait(
            "The capital of France is", max_new_tokens=5, trace_level=0
        )
        self.assertEqual(
            self.collector.count_spans(),
            0,
            f"Spans collected but expected none: "
            f"{sorted(self.collector.get_span_names())}",
        )

    def test_trace_level_1(self):
        """Trace level 1 exports basic request lifecycle spans."""
        self._send_request_and_wait("The capital of France is", trace_level=1)
        self._assert_spans_present(EXPECTED_SPANS_LEVEL_1)

    def test_trace_level_2(self):
        """Trace level 2 exports request processing spans as well."""
        self._send_request_and_wait("What is AI?", trace_level=2)
        self._assert_spans_present(EXPECTED_SPANS_LEVEL_2)

    def test_trace_level_3(self):
        """Trace level 3 exports the detailed decode loop spans."""
        self._send_request_and_wait("Explain quantum computing", trace_level=3)
        self._assert_spans_present(EXPECTED_SPANS_LEVEL_3)


class TestNpuTraceModulesFilter(CustomTestCase):
    """--trace-modules filters out modules that are not selected."""

    @classmethod
    def setUpClass(cls):
        cls.collector = LightweightOtlpCollector(port=get_free_port())
        cls.collector.start()
        time.sleep(0.2)

        cls.process = _launch_npu_server(
            cls.collector,
            ["--trace-modules", "mooncake"],
            env={"SGLANG_TRACE_LEVEL": "3"},
        )

        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/health_generate")
        assert response.status_code == 200
        cls.collector.clear()

    @classmethod
    def tearDownClass(cls):
        if cls.process:
            kill_process_tree(cls.process.pid)
        if cls.collector:
            cls.collector.stop()

    def test_request_spans_not_exported(self):
        """Request spans are dropped when --trace-modules excludes request."""
        response = requests.get(f"{DEFAULT_URL_FOR_TEST}/set_trace_level?level=3")
        self.assertEqual(response.status_code, 200)
        self.collector.clear()

        response = requests.post(
            f"{DEFAULT_URL_FOR_TEST}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 8,
                    "ignore_eos": True,
                },
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)

        # Wait for the exporter schedule delay, then verify nothing was sent.
        time.sleep(2)
        self.assertEqual(
            self.collector.count_spans(),
            0,
            f"Expected no spans with --trace-modules mooncake, got "
            f"{sorted(self.collector.get_span_names())}",
        )


if __name__ == "__main__":
    unittest.main()
