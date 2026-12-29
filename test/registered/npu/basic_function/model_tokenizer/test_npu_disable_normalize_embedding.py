import math
import unittest

import openai

from sglang.test.ascend.test_ascend_utils import GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=True)

# Absolute tolerance for fp16 NPU kernels: unit-norm vectors give |norm - 1| ~ 1e-3.
NORM_ATOL = 5e-3
# Tolerance for comparing a renormalized raw vector with the normalized one.
COSINE_ATOL = 2e-3
PROMPTS = [
    "What is the capital of China?",
    "Explain the theory of relativity in one sentence.",
    "SGLang is a fast serving framework for large language models and "
    "vision language models.",
]


def _l2_norm(embedding) -> float:
    return math.sqrt(sum(v * v for v in embedding))


class TestDisableNormalizeEmbedding(CustomTestCase):
    """Testcase: Verify --disable-normalize-embedding returns the raw pooled vector
    instead of the L2-normalized one, and only rescales (direction unchanged).

    [Test Category] Parameter
    [Test Target] --disable-normalize-embedding
    """

    @classmethod
    def setUpClass(cls):
        cls.model = GTE_QWEN2_1_5B_INSTRUCT_WEIGHTS_PATH
        cls.root_url = DEFAULT_URL_FOR_TEST
        cls.base_url = DEFAULT_URL_FOR_TEST + "/v1"
        cls.api_key = "sk-123456"
        base_args = [
            "--is-embedding",
            "--enable-metrics",
            "--attention-backend",
            "ascend",
        ]
        # Two servers with the same model: default normalization, then the flag.
        cls.emb_default = cls._request_embeddings(base_args)
        cls.emb_disabled = cls._request_embeddings(
            [*base_args, "--disable-normalize-embedding"]
        )

    @classmethod
    def _request_embeddings(cls, other_args):
        process = popen_launch_server(
            cls.model,
            cls.root_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            api_key=cls.api_key,
            other_args=other_args,
        )
        try:
            client = openai.Client(api_key=cls.api_key, base_url=cls.base_url)
            response = client.embeddings.create(
                model=cls.model, input=PROMPTS, encoding_format="float"
            )
            data = sorted(response.data, key=lambda item: item.index)
            return [list(item.embedding) for item in data]
        finally:
            terminate_and_kill_process_tree(process)

    def test_default_output_is_l2_normalized(self):
        self.assertEqual(len(self.emb_default), len(PROMPTS))
        for prompt, embedding in zip(PROMPTS, self.emb_default):
            norm = _l2_norm(embedding)
            self.assertAlmostEqual(
                norm, 1.0, delta=NORM_ATOL, msg=f"prompt={prompt!r} norm={norm}"
            )

    def test_flag_returns_raw_pooled_vectors(self):
        self.assertEqual(len(self.emb_disabled), len(PROMPTS))
        for prompt, embedding in zip(PROMPTS, self.emb_disabled):
            norm = _l2_norm(embedding)
            self.assertTrue(math.isfinite(norm) and norm > 0)
            self.assertGreater(
                abs(norm - 1.0),
                NORM_ATOL,
                f"--disable-normalize-embedding should return the raw pooled "
                f"vector, but prompt={prompt!r} has L2 norm {norm}",
            )

    def test_flag_only_rescales(self):
        """Disabling normalization must not change the direction of the vector."""
        self.assertEqual(len(self.emb_default), len(PROMPTS))
        self.assertEqual(len(self.emb_disabled), len(PROMPTS))
        for prompt, default, disabled in zip(
            PROMPTS, self.emb_default, self.emb_disabled
        ):
            raw_norm = _l2_norm(disabled)
            renormalized = [v / raw_norm for v in disabled]
            cosine = sum(a * b for a, b in zip(default, renormalized))
            self.assertAlmostEqual(
                cosine,
                1.0,
                delta=COSINE_ATOL,
                msg=f"prompt={prompt!r} cosine(default, disabled/||disabled||)="
                f"{cosine}",
            )
            max_diff = max(abs(a - b) for a, b in zip(default, renormalized))
            self.assertLess(
                max_diff,
                COSINE_ATOL,
                f"prompt={prompt!r} renormalized disabled vector differs from "
                f"default by {max_diff}",
            )


if __name__ == "__main__":
    unittest.main()
