import os
import shutil
import socket
import time
import unittest
from pathlib import Path

import grpc
import requests
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

import sglang
from sglang.srt.utils import kill_process_tree
from sglang.test.ascend.test_ascend_utils import LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_npu_ci(est_time=600, suite="full-test-1-npu-a3", nightly=True)

MODEL = LLAMA_3_2_1B_INSTRUCT_WEIGHTS_PATH
PREBUILT_RUST_EXT_DIR = Path(
    os.environ.get("PREBUILT_RUST_EXT_DIR", "/root/.cache/.cache/npu-pkgs/rust")
)

_FIELD = descriptor_pb2.FieldDescriptorProto


def _deploy_rust_extensions():
    target_dir = Path(sglang.__file__).resolve().parent / "srt" / "rust_extensions"
    if list(target_dir.glob("_server*")):
        return
    if not PREBUILT_RUST_EXT_DIR.is_dir():
        return
    so_files = sorted(PREBUILT_RUST_EXT_DIR.glob("_server*.so"))
    if not so_files:
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    for path in so_files:
        shutil.copy2(path, target_dir / path.name)


def _rust_server_available() -> bool:
    target_dir = Path(sglang.__file__).resolve().parent / "srt" / "rust_extensions"
    return bool(list(target_dir.glob("_server*")))


def _get_free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _build_messages():
    """Minimal descriptors for the Generate gRPC request fields used by tests."""
    file_proto = descriptor_pb2.FileDescriptorProto(
        name="sglang/api/v1/generate_timeout_test.proto",
        package="sglang.api.v1",
        syntax="proto3",
    )

    msg = file_proto.message_type.add(name="StringOrList")
    msg.field.add(
        name="one",
        number=1,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_STRING,
    )

    msg = file_proto.message_type.add(name="SamplingParams")
    for name, number, field_type in (
        ("max_new_tokens", 1, _FIELD.TYPE_INT64),
        ("temperature", 5, _FIELD.TYPE_DOUBLE),
        ("ignore_eos", 18, _FIELD.TYPE_BOOL),
    ):
        msg.field.add(
            name=name,
            number=number,
            label=_FIELD.LABEL_OPTIONAL,
            type=field_type,
        )

    msg = file_proto.message_type.add(name="SamplingParamsOrList")
    msg.oneof_decl.add(name="value")
    field = msg.field.add(
        name="one",
        number=1,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".sglang.api.v1.SamplingParams",
    )
    field.oneof_index = 0

    msg = file_proto.message_type.add(name="TokenIds")
    msg.field.add(
        name="ids",
        number=1,
        label=_FIELD.LABEL_REPEATED,
        type=_FIELD.TYPE_INT64,
    )

    msg = file_proto.message_type.add(name="TokenIdsOrList")
    msg.oneof_decl.add(name="value")
    field = msg.field.add(
        name="one",
        number=1,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".sglang.api.v1.TokenIds",
    )
    field.oneof_index = 0

    msg = file_proto.message_type.add(name="GenerateRequest")
    msg.field.add(
        name="text",
        number=2,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".sglang.api.v1.StringOrList",
    )
    msg.field.add(
        name="input_ids",
        number=3,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".sglang.api.v1.TokenIdsOrList",
    )
    msg.field.add(
        name="stream",
        number=4,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_BOOL,
    )
    msg.field.add(
        name="sampling_params",
        number=5,
        label=_FIELD.LABEL_OPTIONAL,
        type=_FIELD.TYPE_MESSAGE,
        type_name=".sglang.api.v1.SamplingParamsOrList",
    )

    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)
    names = (
        "StringOrList",
        "SamplingParams",
        "SamplingParamsOrList",
        "TokenIds",
        "TokenIdsOrList",
        "GenerateRequest",
    )
    return {
        name: message_factory.GetMessageClass(
            pool.FindMessageTypeByName(f"sglang.api.v1.{name}")
        )
        for name in names
    }


_MESSAGES = _build_messages()


def _make_generate_request(
    *,
    text=None,
    input_ids=None,
    max_new_tokens: int,
    ignore_eos: bool = False,
    stream: bool = False,
):
    params = _MESSAGES["SamplingParams"](
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        ignore_eos=ignore_eos,
    )
    fields = {
        "stream": stream,
        "sampling_params": _MESSAGES["SamplingParamsOrList"](one=params),
    }
    if text is not None:
        fields["text"] = _MESSAGES["StringOrList"](one=text)
    if input_ids is not None:
        fields["input_ids"] = _MESSAGES["TokenIdsOrList"](
            one=_MESSAGES["TokenIds"](ids=input_ids)
        )
    return _MESSAGES["GenerateRequest"](**fields)


def _call_generate(grpc_port: int, request, timeout: float = 60.0):
    channel = grpc.insecure_channel(
        f"127.0.0.1:{grpc_port}", options=[("grpc.enable_http_proxy", 0)]
    )
    try:
        call = channel.unary_stream(
            "/sglang.api.v1.SglangService/Generate",
            request_serializer=lambda req: req.SerializeToString(),
            response_deserializer=lambda payload: payload,
        )
        return list(call(request, timeout=timeout))
    finally:
        channel.close()


class _GrpcServerTestBase(CustomTestCase):
    response_timeout_secs = 60

    @classmethod
    def setUpClass(cls):
        _deploy_rust_extensions()
        if not _rust_server_available():
            raise RuntimeError(
                "sglang.srt.rust_extensions._server is missing; build it with "
                "prepare_rust_server_ext.sh or place _server*.so under "
                f"{PREBUILT_RUST_EXT_DIR}"
            )
        cls.grpc_port = _get_free_port()
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            MODEL,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--attention-backend",
                "ascend",
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--grpc-port",
                str(cls.grpc_port),
                "--grpc-response-timeout-secs",
                str(cls.response_timeout_secs),
            ],
            env={
                "SGLANG_RUST_SERVER": "1",
                "SGLANG_RUST_BUILD_MODE": "never",
            },
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)


class TestGrpcResponseTimeoutLarge(_GrpcServerTestBase):
    """Testcase: Verify --grpc-response-timeout-secs accepts streamed and
    non-streaming generations that complete within the configured timeout.

    [Test Category] Parameter
    [Test Target] --grpc-response-timeout-secs
    """

    response_timeout_secs = 60

    def test_stream_generate_completes(self):
        request = _make_generate_request(
            text="The capital of France is",
            max_new_tokens=32,
            ignore_eos=True,
            stream=True,
        )
        frames = _call_generate(self.grpc_port, request, timeout=60)
        # A streamed call delivers one frame per chunk plus a terminal frame;
        # a regression that stops delivering after the first chunk would drop
        # frames.
        self.assertGreater(
            len(frames), 1, f"expected multiple streamed frames, got {len(frames)}"
        )
        for frame in frames:
            self.assertGreater(len(frame), 0)

        health = requests.get(f"{self.base_url}/health", timeout=10)
        self.assertEqual(health.status_code, 200)

    def test_non_stream_generate_completes(self):
        request = _make_generate_request(
            text="The capital of France is",
            max_new_tokens=8,
        )
        frames = _call_generate(self.grpc_port, request, timeout=60)
        # A non-streaming call produces exactly one terminal response frame.
        self.assertEqual(len(frames), 1)
        self.assertGreater(len(frames[0]), 0)

        health = requests.get(f"{self.base_url}/health", timeout=10)
        self.assertEqual(health.status_code, 200)


class TestGrpcResponseTimeoutExceeded(_GrpcServerTestBase):
    """Testcase: Verify a slow generation exceeds a small per-chunk timeout
    and fails with DEADLINE_EXCEEDED.

    [Test Category] Parameter
    [Test Target] --grpc-response-timeout-secs
    """

    response_timeout_secs = 1

    def test_timeout_returns_deadline_exceeded(self):
        # The timeout bounds the wait for the *next* response event, not the
        # whole generation. NPU decode emits chunks every ~16ms (60+ token/s),
        # so a non-streaming generation keeps resetting the timer on each core
        # event. A long prefill keeps the request silent past the configured
        # 1s instead.
        request = _make_generate_request(
            input_ids=[1000] * 65536,
            max_new_tokens=1,
        )
        start = time.time()
        with self.assertRaises(grpc.RpcError) as context:
            _call_generate(self.grpc_port, request, timeout=30)
        elapsed = time.time() - start

        self.assertEqual(context.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        # The stream-call timeout branch, not the detokenization timeout branch.
        self.assertIn("stream chunk timed out", context.exception.details().lower())
        # Elapsed time must match the configured 1s timeout, well below the
        # client-side 30s deadline.
        self.assertGreaterEqual(elapsed, 0.9)
        self.assertLess(
            elapsed,
            15,
            "Server-side timeout should end the stream well before the client timeout",
        )

        # The engine must stay healthy after the timed-out request was aborted.
        health = requests.get(f"{self.base_url}/health", timeout=10)
        self.assertEqual(health.status_code, 200)


if __name__ == "__main__":
    unittest.main()
