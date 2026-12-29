"""Cover --disaggregation-decode-first-token-stream on the Ascend PD path.

Decode either sends the token prefill sampled as soon as it admits the request
("admission") or holds it until the request's first decode output
("first_decode"). No token is lost or duplicated either way, and a request that
finishes at admission is sent at once in both modes. Which requests are
streamed at admission is pinned by the CPU unit test
``test/registered/unit/managers/test_batch_result_processor_flush_prefill.py``,
so this file checks that the arg reaches the decode engine and that streaming
stays identical to a non-streamed request in both modes.
"""

import json
import unittest

import requests

from sglang.test.ascend.test_ascend_utils import (
    NPU_PD_LAUNCH_ARGS,
    NpuPDServerMixin,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

register_npu_ci(est_time=300, suite="full-test-4-npu-a3", nightly=True)

PROMPT = "Explain in two sentences why the sky is blue. " * 8


class _FirstTokenStreamBase(NpuPDServerMixin, PDDisaggregationServerBase):
    """Shared request helpers; subclasses own the mode under test.

    unittest also collects this base class, so it must not define ``test_*``
    methods itself; the assertions live here and each subclass wraps them.
    """

    mode: str
    extra_prefill_args = NPU_PD_LAUNCH_ARGS

    @classmethod
    def setUpClass(cls):
        cls.extra_decode_args = NPU_PD_LAUNCH_ARGS + [
            "--num-reserved-decode-tokens",
            "64",
            "--disaggregation-decode-first-token-stream",
            cls.mode,
        ]
        super().setUpClass()

    def _stream(self, prompt, max_new_tokens=16):
        """Stream one request; return its text chunks and the last meta_info."""
        chunks = []
        meta_info = {}
        with requests.post(
            self.lb_url + "/generate",
            json={
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                "stream": True,
            },
            stream=True,
            timeout=self.request_timeout,
        ) as response:
            if response.status_code != 200:
                self.fail(
                    f"streaming request failed ({response.status_code}): "
                    f"{response.text}"
                )
            for line in response.iter_lines():
                if not line:
                    continue
                payload = line.decode("utf-8").removeprefix("data: ")
                if payload == "[DONE]":
                    break
                out = json.loads(payload)
                if out.get("text"):
                    chunks.append(out["text"])
                if out.get("meta_info"):
                    meta_info = out["meta_info"]
        return chunks, meta_info

    def _reassemble(self, chunks):
        """Rebuild the full text from the streamed frames.

        Each frame carries the whole text so far unless the server runs with
        ``--incremental-streaming-output``, where a frame only carries the new
        text.
        """
        if self.get_server_info(self.decode_url)["incremental_streaming_output"]:
            return "".join(chunks)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertTrue(
                current.startswith(previous),
                "a streamed frame went backwards, so a token was lost or repeated",
            )
        return chunks[-1]

    def _assert_mode_reported_by_decode(self):
        info = self.get_server_info(self.decode_url)
        self.assertEqual(info["disaggregation_decode_first_token_stream"], self.mode)

    def _assert_streamed_output_matches_non_streamed(self):
        response = self.generate(PROMPT)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        chunks, meta_info = self._stream(PROMPT)
        # Holding the prefill token back must not drop or duplicate it.
        self.assertTrue(chunks, "the stream carried no text")
        self.assertEqual(self._reassemble(chunks), body["text"])
        self.assertEqual(
            meta_info.get("completion_tokens"),
            body["meta_info"]["completion_tokens"],
        )
        self.assert_engines_healthy()

    def _assert_request_finishing_at_admission_is_streamed(self):
        # A request that finishes at admission is sent there in both modes.
        chunks, meta_info = self._stream(PROMPT, max_new_tokens=1)
        self.assertTrue(self._reassemble(chunks), "the stream carried no text")
        self.assertEqual(meta_info.get("completion_tokens"), 1)
        self.assert_engines_healthy()


class TestNpuPdFirstTokenStreamAdmission(_FirstTokenStreamBase):
    mode = "admission"

    def test_mode_reported_by_decode(self):
        self._assert_mode_reported_by_decode()

    def test_streamed_output_matches_non_streamed(self):
        self._assert_streamed_output_matches_non_streamed()

    def test_request_finishing_at_admission_is_streamed(self):
        self._assert_request_finishing_at_admission_is_streamed()


class TestNpuPdFirstTokenStreamFirstDecode(_FirstTokenStreamBase):
    mode = "first_decode"

    def test_mode_reported_by_decode(self):
        self._assert_mode_reported_by_decode()

    def test_streamed_output_matches_non_streamed(self):
        self._assert_streamed_output_matches_non_streamed()

    def test_request_finishing_at_admission_is_streamed(self):
        self._assert_request_finishing_at_admission_is_streamed()


if __name__ == "__main__":
    unittest.main()
