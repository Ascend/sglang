import time
import unittest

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
BASE_ARGS = [
    "--attention-backend",
    "ascend",
    "--disable-decode-cuda-graph",
    "--disable-prefill-cuda-graph",
]


class _ResponseStoreTestBase(CustomTestCase):
    @classmethod
    def _launch(cls, extra_args):
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[*BASE_ARGS, *extra_args],
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def _create_response(self, payload=None, **overrides):
        body = {
            "model": MODEL,
            "temperature": 0,
            "max_output_tokens": 32,
            "store": True,
        }
        if isinstance(payload, str):
            body["input"] = payload
        elif isinstance(payload, dict):
            body.update(payload)
        body.update(overrides)
        return requests.post(f"{self.base_url}/v1/responses", json=body, timeout=180)

    def _get_response(self, response_id):
        return requests.get(f"{self.base_url}/v1/responses/{response_id}", timeout=30)

    def _wait_for_status(self, response_id, expected_statuses, timeout=120):
        deadline = time.time() + timeout
        last_payload = None
        while time.time() < deadline:
            response = self._get_response(response_id)
            self.assertEqual(response.status_code, 200, response.text)
            last_payload = response.json()
            if last_payload.get("status") in expected_statuses:
                return last_payload
            time.sleep(0.5)
        self.fail(
            f"Response {response_id} did not reach {expected_statuses}; "
            f"last payload: {last_payload}"
        )

    def _assert_generated_response(self, response):
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result["status"], ("completed", "incomplete"), result)
        self.assertTrue(result["id"].startswith("resp_"), result)
        self.assertTrue(result["output"], result)
        self.assertGreater(result["usage"]["output_tokens"], 0, result)
        return result

    def _assert_store_disabled(self, response, param):
        self.assertEqual(response.status_code, 400, response.text)
        error = response.json()["error"]
        self.assertEqual(error["param"], param, error)
        self.assertIn("Response store is disabled", error["message"])
        self.assertIn("--enable-response-store", error["message"])


class TestResponseStoreEnabled(_ResponseStoreTestBase):
    """Testcase: Verify --enable-response-store supports retrieving, chaining,
    background execution, and cancelling stored responses.

    [Test Category] Parameter
    [Test Target] --enable-response-store
    """

    @classmethod
    def setUpClass(cls):
        cls._launch(["--enable-response-store"])

    def test_create_retrieve_and_chain(self):
        first = self._assert_generated_response(
            self._create_response(
                "Remember this word: blueberry. Reply with OK.", store=True
            )
        )
        self.assertIs(first["store"], True)

        retrieved = self._assert_generated_response(self._get_response(first["id"]))
        self.assertEqual(retrieved["id"], first["id"])
        self.assertEqual(retrieved["output"], first["output"])

        follow_up = "What word did I ask you to remember?"
        standalone = self._assert_generated_response(
            self._create_response(follow_up, store=False)
        )
        chained = self._assert_generated_response(
            self._create_response(
                follow_up, previous_response_id=first["id"], store=False
            )
        )
        self.assertEqual(chained["previous_response_id"], first["id"])
        self.assertGreater(
            chained["usage"]["input_tokens"], standalone["usage"]["input_tokens"]
        )
        self.assertEqual(self._get_response(chained["id"]).status_code, 404)

    def test_background_request_and_cancel(self):
        background = self._create_response(
            {
                "input": "Count from 1 to 5.",
                "background": True,
                "max_output_tokens": 8,
            }
        )
        self.assertEqual(background.status_code, 200, background.text)
        background_id = background.json().get("id")
        self.assertTrue(background_id)

        self._wait_for_status(background_id, ("completed", "incomplete"))
        finished = self._assert_generated_response(self._get_response(background_id))
        self.assertEqual(finished["id"], background_id)

        long_background = self._create_response(
            {
                "input": "Write a very long essay about the history of computing.",
                "background": True,
                "max_output_tokens": 2048,
            }
        )
        self.assertEqual(long_background.status_code, 200, long_background.text)
        long_id = long_background.json().get("id")
        self.assertTrue(long_id)

        cancel = requests.post(
            f"{self.base_url}/v1/responses/{long_id}/cancel", timeout=30
        )
        self.assertEqual(cancel.status_code, 200, cancel.text)
        cancel_payload = cancel.json()
        self.assertEqual(cancel_payload.get("id"), long_id)
        self.assertEqual(cancel_payload.get("status"), "cancelled", cancel_payload)

    def test_background_requires_store(self):
        response = self._create_response(
            {"input": "Say hi", "background": True, "store": False}
        )
        self.assertEqual(response.status_code, 400, response.text)
        error = response.json()["error"]
        self.assertEqual(error["param"], "store", error)
        self.assertIn("background=true requires store=true.", error["message"])


class TestResponseStoreDisabled(_ResponseStoreTestBase):
    """Testcase: Verify stateful Responses requests fail clearly when
    --enable-response-store is not set.

    [Test Category] Parameter
    [Test Target] --enable-response-store
    """

    @classmethod
    def setUpClass(cls):
        cls._launch([])

    def test_normal_generation_succeeds_without_store(self):
        created = self._assert_generated_response(
            self._create_response("The capital of France is", store=True)
        )
        self.assertIs(created["store"], True)
        self._assert_store_disabled(self._get_response(created["id"]), "response_id")

    def test_previous_response_id_rejected(self):
        response = self._create_response(
            {
                "input": "The capital of France is",
                "previous_response_id": "resp_123",
            }
        )
        self._assert_store_disabled(response, "previous_response_id")

    def test_background_rejected(self):
        response = self._create_response(
            {"input": "The capital of France is", "background": True, "store": True}
        )
        self._assert_store_disabled(response, "background")

    def test_retrieve_rejected(self):
        response = self._get_response("resp_123")
        self._assert_store_disabled(response, "response_id")


if __name__ == "__main__":
    unittest.main()
