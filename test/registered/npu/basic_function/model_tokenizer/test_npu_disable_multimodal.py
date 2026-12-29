import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import QWEN3_VL_8B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=800, suite="full-test-1-npu-a3", nightly=True)

# A 1x1 PNG used to verify image acceptance / rejection of the VLM.
_TINY_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
    "hKmMIQAAAABJRU5ErkJggg=="
)


def _image_chat_payload(model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{_TINY_PNG_BASE64}"
                        },
                    },
                    {"type": "text", "text": "What is in this image?"},
                ],
            }
        ],
        "max_tokens": 16,
        "temperature": 0,
    }


class TestDisableMultimodal(CustomTestCase):
    """Testcase: Verify --disable-multimodal serves a multimodal model as text-only
    and rejects image requests, while the default server accepts them.

    [Test Category] Parameter
    [Test Target] --disable-multimodal
    """

    @classmethod
    def setUpClass(cls):
        cls.model = QWEN3_VL_8B_INSTRUCT_WEIGHTS_PATH
        cls.base_url = DEFAULT_URL_FOR_TEST
        base_args = [
            "--trust-remote-code",
            "--mem-fraction-static",
            "0.8",
            "--attention-backend",
            "ascend",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        # 1) Default server: the same image request is accepted.
        default_process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=base_args,
        )
        try:
            cls.default_image_response = requests.post(
                f"{cls.base_url}/v1/chat/completions",
                json=_image_chat_payload(cls.model),
                timeout=240,
            )
        finally:
            terminate_and_kill_process_tree(default_process)

        # 2) Server with --disable-multimodal: serves the VLM as text-only.
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[*base_args, "--disable-multimodal"],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_default_image_request_succeeds(self):
        self.assertEqual(
            self.default_image_response.status_code,
            200,
            self.default_image_response.text,
        )
        content = self.default_image_response.json()["choices"][0]["message"]["content"]
        self.assertTrue(
            content,
            f"empty image response: {self.default_image_response.text}",
        )

    def test_text_only_request_succeeds(self):
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertIn("Paris", data.get("text", ""))

    def test_text_only_chat_completion_succeeds(self):
        """Text-only /v1/chat/completions still works on the same endpoint that
        rejects images."""
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": "The capital of France is"}],
                "max_tokens": 64,
                "temperature": 0,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        content = response.json()["choices"][0]["message"]["content"]
        self.assertIn("Paris", content)

    def test_image_request_rejected(self):
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=_image_chat_payload(self.model),
            timeout=120,
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Model only supports text input", response.text)
        self.assertIn("image_url", response.text)

        # The server must remain healthy after rejecting the image request.
        health = requests.get(f"{self.base_url}/health", timeout=10)
        self.assertEqual(health.status_code, 200)


if __name__ == "__main__":
    unittest.main()
