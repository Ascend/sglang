"""Cover --disaggregation-decode-radix-cache-prompt-only on the Ascend PD path.

With the flag, decode keeps only the prompt KV that prefill sent: the KV decode
computes for output tokens is freed when the request finishes, so a later turn
receives those tokens' KV from prefill again and its outputs match a decode
without the radix cache.

Both classes disable the prefill radix cache, so ``cached_tokens`` reports
decode-side reuse only, and both drive fixed token ids, so the page-aligned hit
lengths are exact instead of depending on the tokenizer.
"""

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

register_npu_ci(est_time=600, suite="full-test-4-npu-a3", nightly=True)

# The Ascend server defaults to page_size=128, and the radix tree page-aligns
# both the match key and the insert key, so a prefix shorter than one page can
# never be inserted into or matched from the decode radix cache. Keep the
# prompt well above one page.
_SENTENCE = "The capital of France is Paris, and the capital of Germany is Berlin. "
FIRST_PROMPT = _SENTENCE * 30


class _RadixCacheCase(NpuPDServerMixin, PDDisaggregationServerBase):
    """Shared turns for both flag settings; subclasses own the assertions.

    unittest collects this base class too, so it must not define ``test_*``
    methods itself.
    """

    # Prefill's own radix cache would report a hit on the shared prompt, and
    # `cached_tokens` would then mix prefill reuse with decode reuse.
    extra_prefill_args = NPU_PD_LAUNCH_ARGS + ["--disable-radix-cache"]
    extra_decode_args = NPU_PD_LAUNCH_ARGS + [
        "--num-reserved-decode-tokens",
        "64",
        "--disaggregation-decode-enable-radix-cache",
    ]
    request_timeout = 300

    def _two_turns(self):
        first = self.generate(FIRST_PROMPT)
        self.assertEqual(first.status_code, 200, first.text)
        first_text = first.json()["text"]
        second = self.generate(FIRST_PROMPT + first_text)
        self.assertEqual(second.status_code, 200, second.text)
        return first_text, second.json()["text"]

    def _generate_ids(self, input_ids, max_new_tokens):
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
            },
            timeout=self.request_timeout,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def _shared_prefix_turns(self):
        """Return ``(page_size, prompt_len, turn-2 cached_tokens)``.

        Turn 1 runs a fixed prompt of two whole pages and generates more than
        one page of output; turn 2 sends that prompt plus those output ids. The
        shared prefix therefore covers a full page beyond the prompt, which is
        what separates the two flag settings: the radix tree page-aligns its
        keys, so a hit that only reaches into the prompt looks the same either
        way.
        """
        page_size = self.get_server_info(self.decode_url)["page_size"]
        prompt_ids = list(range(1000, 1000 + 2 * page_size))
        output_tokens = page_size + 32
        first = self._generate_ids(prompt_ids, output_tokens)
        self.assertEqual(len(first["output_ids"]), output_tokens)
        second = self._generate_ids(prompt_ids + first["output_ids"], 1)
        return page_size, len(prompt_ids), second["meta_info"]["cached_tokens"]


class TestNpuPdDecodeRadixCachePromptOnly(_RadixCacheCase):
    extra_decode_args = _RadixCacheCase.extra_decode_args + [
        "--disaggregation-decode-radix-cache-prompt-only",
    ]

    def test_flags_reported_by_decode(self):
        info = self.get_server_info(self.decode_url)
        self.assertTrue(info["disaggregation_decode_enable_radix_cache"])
        self.assertTrue(info["disaggregation_decode_radix_cache_prompt_only"])
        # Prefill keeps its own default cache configuration.
        prefill_info = self.get_server_info(self.prefill_url)
        self.assertFalse(prefill_info["disaggregation_decode_radix_cache_prompt_only"])
        self.assertTrue(prefill_info["disable_radix_cache"])

    def test_repeated_prompt_is_served_consistently(self):
        first = self.generate(FIRST_PROMPT)
        second = self.generate(FIRST_PROMPT)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(first.json()["text"], second.json()["text"])

    def test_multi_turn_output_does_not_depend_on_decode_cache(self):
        # Warm the decode radix cache with one two-turn conversation, then drop
        # the cache and repeat it: prompt-only decode must give the same tokens
        # in both runs, because output KV is never reused from decode.
        warm_first, warm_second = self._two_turns()
        response = requests.post(self.decode_url + "/flush_cache", timeout=60)
        self.assertEqual(response.status_code, 200, response.text)
        cold_first, cold_second = self._two_turns()
        self.assertEqual(warm_first, cold_first)
        self.assertEqual(warm_second, cold_second)
        self.assert_engines_healthy()

    def test_output_token_kv_is_freed_from_the_decode_cache(self):
        # Greedy outputs match whether or not output KV is reused, so compare
        # the cache hits instead: turn 2 shares two pages of prompt plus a full
        # extra page of turn 1's output ids, but only the prompt KV prefill sent
        # stays in the decode tree, so the hit must stop at the page-aligned
        # prompt length.
        page_size, prompt_len, cached = self._shared_prefix_turns()
        self.assertGreater(cached, 0, "decode radix cache never hit")
        self.assertEqual(
            cached,
            prompt_len // page_size * page_size,
            "decode reused output-token KV despite "
            "--disaggregation-decode-radix-cache-prompt-only",
        )


class TestNpuPdDecodeRadixCacheKeepsOutputKv(_RadixCacheCase):
    """Control for the class above: same turns without the prompt-only flag."""

    def test_flags_reported_by_decode(self):
        info = self.get_server_info(self.decode_url)
        self.assertTrue(info["disaggregation_decode_enable_radix_cache"])
        self.assertFalse(info["disaggregation_decode_radix_cache_prompt_only"])
        prefill_info = self.get_server_info(self.prefill_url)
        self.assertTrue(prefill_info["disable_radix_cache"])

    def test_output_token_kv_is_reused_from_the_decode_cache(self):
        # Without the flag decode keeps the KV it computed for turn 1's output
        # tokens, so turn 2 reuses at least the extra page beyond the prompt.
        page_size, prompt_len, cached = self._shared_prefix_turns()
        self.assertGreaterEqual(
            cached,
            prompt_len + page_size,
            "decode did not reuse output-token KV without "
            "--disaggregation-decode-radix-cache-prompt-only",
        )


if __name__ == "__main__":
    unittest.main()
