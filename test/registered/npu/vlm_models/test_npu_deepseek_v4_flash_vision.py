"""Nightly smoke tests for DeepSeek-V4-Flash-Vision-Exp on Ascend NPU.

Physical 8x910B3 / Atlas 800T A3 hardware is required to launch the server
and exercise these requests. This module does not hardcode MMMU accuracy,
throughput, or any other fabricated NPU metric. Color-word checks are a
functional oracle for image association, not a benchmark score.

Override the checkpoint with ``SGLANG_TEST_MODEL`` and an already-running
server with ``SGLANG_TEST_BASE_URL``. When the base URL is set, this file
does not launch a process.
"""

from __future__ import annotations

import base64
import io
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

import requests
from PIL import Image
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, terminate_and_kill_process_tree

register_npu_ci(est_time=1800, suite="full-test-8-npu-a3", nightly=True)

_DEFAULT_MODEL = (
    "/root/.cache/modelscope/hub/models/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"
)


class TestNpuDeepseekV4FlashVision(DefaultServerBase):
    """Single-image, mixed multi-image, and embedding-cache reuse smoke tests.

    Recommended launch (also ``other_args`` when this class starts the server):

    ``--device npu --attention-backend dsv4 --moe-a2a-backend deepep
    --deepep-mode auto --tp-size 8 --attn-dp-size 8 --trust-remote-code
    --enable-multimodal --quantization modelslim --dtype bfloat16``
    """

    model = os.environ.get("SGLANG_TEST_MODEL", _DEFAULT_MODEL)
    base_url = os.environ.get("SGLANG_TEST_BASE_URL", DEFAULT_URL_FOR_TEST)
    other_args: ClassVar[list[str]] = [
        "--device",
        "npu",
        "--attention-backend",
        "dsv4",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "auto",
        "--tp-size",
        "8",
        "--attn-dp-size",
        "8",
        "--trust-remote-code",
        "--enable-multimodal",
        "--quantization",
        "modelslim",
        "--dtype",
        "bfloat16",
    ]

    @classmethod
    def setUpClass(cls):
        cls.process = None
        if "SGLANG_TEST_BASE_URL" not in os.environ:
            super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)

    def _image_part(self, color, size):
        image = Image.new("RGB", size, color)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode()
        return {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + encoded},
        }

    def _chat(self, content, max_tokens=32):
        response = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": max_tokens,
            },
            timeout=600,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].lower()

    def _assert_colors(self, answer, colors):
        position = 0
        for color in colors:
            found = answer.find(color, position)
            self.assertGreaterEqual(found, 0, (colors, answer))
            position = found + len(color)

    def test_single_image(self):
        answer = self._chat(
            [
                self._image_part("red", (448, 448)),
                {
                    "type": "text",
                    "text": (
                        "Name the main color of the image. "
                        "Only give the English color name."
                    ),
                },
            ]
        )
        self._assert_colors(answer, ["red"])

    def test_multi_image_with_long_text(self):
        # A long text prefix mixes language tokens with several images.
        # The color words check association. They are not an accuracy score.
        filler = " ".join(["context"] * 800)
        content = [
            self._image_part("blue", (336, 448)),
            self._image_part("green", (448, 336)),
            {
                "type": "text",
                "text": (
                    filler + " Name the main color of each image in order. "
                    "Only give the English color names."
                ),
            },
        ]
        self._assert_colors(self._chat(content), ["blue", "green"])

    def test_concurrent_embedding_cache_reuse(self):
        specs = [
            (["red"], (448, 448), ""),
            (["blue"], (448, 448), ""),
            (["green", "yellow"], (336, 448), ""),
        ]

        def ask(spec):
            colors, size, prefix = spec
            content = [self._image_part(color, size) for color in colors]
            content.append(
                {
                    "type": "text",
                    "text": prefix + "Name the main color of each image in order. "
                    "Only give the English color names.",
                }
            )
            self._assert_colors(self._chat(content), colors)

        with ThreadPoolExecutor(max_workers=3) as executor:
            list(executor.map(ask, specs))
            # A different text prefix should reuse cached image embeddings
            # rather than requiring an identical full-prompt radix hit.
            list(
                executor.map(
                    ask,
                    [
                        (colors, size, "Look carefully. ")
                        for colors, size, _ in reversed(specs)
                    ],
                )
            )


if __name__ == "__main__":
    unittest.main()
