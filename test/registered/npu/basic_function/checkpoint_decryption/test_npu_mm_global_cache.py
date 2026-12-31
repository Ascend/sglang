import base64
import io
import os
import re
import subprocess
import tempfile
import time
import unittest
from urllib.parse import urlparse

import openai
import requests

from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.test.ascend.test_ascend_utils import (
    IMAGES_023_PATH,
    IMAGES_LOGO_PATH,
    KIMI_VL_A3B_INSTRUCT_WEIGHTS_PATH,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    popen_launch_sgl_router,
)
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    popen_launch_pd_server,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_npu_ci(
    est_time=400,
    suite="full-test-4-npu-a3",
    nightly=True,
)


def _data_url_from_image(image_path: str, mime: str = "image/png") -> str:
    """Build an inline data URL for a local image so the OpenAI client can send it."""
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _synthetic_image_data_urls(n: int, reference_path: str) -> list:
    """Generate n mutually distinct images with the same resolution as the reference.

    Same resolution keeps the ViT work comparable to the real images, while
    random content guarantees every request misses the cache.
    """
    import random

    from PIL import Image

    with Image.open(reference_path) as ref:
        size = ref.size

    seed_base = time.time_ns()
    urls = []
    for i in range(n):
        rng = random.Random(seed_base + i)
        raw = bytes(rng.getrandbits(8) for _ in range(size[0] * size[1] * 3))
        img = Image.frombytes("RGB", size, raw)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        urls.append(f"data:image/png;base64,{b64}")
    return urls


def _percentile(sorted_vals: list, p: float) -> float:
    """Linear-interpolated percentile; input must already be sorted."""
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


class TestNpuMmGlobalCache(CustomTestCase):
    """NPU e2e for `--enable-mm-global-cache --mm-global-cache-backend mooncake`.

    Launches an EPD topology (encoder + prefill + decode + LB) on NPU:
      - encoder: --encoder-only --encoder-transfer-backend zmq_to_scheduler,
        --enable-mm-global-cache --mm-global-cache-backend mooncake
      - prefill/decode KV transfer: --disaggregation-transfer-backend ascend
      - card split: encode(gpu0) + prefill(gpu1) + decode(gpu2), each tp=1

    The global mm cache runs on the Mooncake backend. The test self-launches
    ``mooncake_master`` + ``mooncake.http_metadata_server`` and wires the workers
    via MOONCAKE_MASTER / MOONCAKE_TE_META_DATA_SERVER so the cache-hit path runs
    end-to-end (no external Mooncake deployment). TRANSPORT over ``tcp`` keeps the
    host-pinned embedding cache decoupled from the NPU compute device.

    [Test Category] Functional / Performance
    [Test Target] --enable-mm-global-cache / --mm-global-cache-backend=mooncake
    """

    @classmethod
    def _start_mooncake_services(cls):
        """Start mooncake metadata server + master, then wait for readiness."""
        cls.mooncake_master_port = find_available_port(50051)
        cls.mooncake_metrics_port = find_available_port(9003)
        cls.mooncake_metadata_port = find_available_port(8080)

        cls._mooncake_logs = {}
        cls.metadata_service_process = cls._launch_mooncake_service(
            "metadata",
            [
                "python3",
                "-m",
                "mooncake.http_metadata_server",
                "--port",
                str(cls.mooncake_metadata_port),
            ],
            extra_env={"MC_METADATA_HTTP_ALLOW_INSECURE": "1"},
        )
        cls.master_service_process = cls._launch_mooncake_service(
            "master",
            [
                "mooncake_master",
                "--port",
                str(cls.mooncake_master_port),
                "--metrics_port",
                str(cls.mooncake_metrics_port),
            ],
        )
        cls._wait_for_mooncake_services_ready()

    @classmethod
    def _launch_mooncake_service(cls, name, command, extra_env=None):
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        log = tempfile.NamedTemporaryFile(
            prefix=f"mooncake-{name}-", suffix=".log", delete=False
        )
        cls._mooncake_logs[name] = log.name
        with log:
            return subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )

    @classmethod
    def _mooncake_log_tail(cls, name):
        path = cls._mooncake_logs.get(name)
        if not path or not os.path.exists(path):
            return "(no log)"
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-30:])

    @classmethod
    def _wait_for_mooncake_services_ready(cls, timeout: int = 30):
        deadline = time.time() + timeout
        metadata_url = f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata"
        print(f"Waiting for Mooncake services on {metadata_url} ...")
        while time.time() < deadline:
            for name, proc in (
                ("metadata", cls.metadata_service_process),
                ("master", cls.master_service_process),
            ):
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"mooncake_{name} exited prematurely (code={proc.returncode}); "
                        f"log tail:\n{cls._mooncake_log_tail(name)}"
                    )
            try:
                # GET /metadata returns 400 "metadata key is required" when no
                # `key` param is supplied; any HTTP response means the metadata
                # HTTP server is listening, which is exactly what we probe for.
                requests.get(metadata_url, timeout=2)
                print("Mooncake services are ready")
                return
            except requests.RequestException as e:
                print(f"Metadata server not reachable yet: {e}")
            time.sleep(2)
        raise RuntimeError(
            f"Mooncake services not ready within {timeout}s; "
            f"metadata log tail:\n{cls._mooncake_log_tail('metadata')}"
            f"\nmaster log tail:\n{cls._mooncake_log_tail('master')}"
        )

    @classmethod
    def setUpClass(cls):
        parsed = urlparse(DEFAULT_URL_FOR_TEST)
        cls.base_host = parsed.hostname
        base_port = str(parsed.port)
        cls.lb_port = base_port
        cls.encode_port = f"{int(base_port) + 300}"
        cls.prefill_port = f"{int(base_port) + 100}"
        cls.decode_port = f"{int(base_port) + 200}"
        cls.bootstrap_port = f"{int(base_port) + 500}"
        cls.encode_url = f"http://{cls.base_host}:{cls.encode_port}"
        cls.prefill_url = f"http://{cls.base_host}:{cls.prefill_port}"
        cls.decode_url = f"http://{cls.base_host}:{cls.decode_port}"
        cls.lb_url = f"http://{cls.base_host}:{cls.lb_port}"

        cls.model = KIMI_VL_A3B_INSTRUCT_WEIGHTS_PATH
        cls.api_key = "sk-123456"
        os.environ["OPENAI_API_KEY"] = cls.api_key
        os.environ["OPENAI_API_BASE"] = f"{cls.lb_url}/v1"
        cls.image_url = _data_url_from_image(IMAGES_LOGO_PATH)
        # A different image used to verify cache-key isolation (must miss).
        cls.other_image_url = _data_url_from_image(IMAGES_023_PATH)

        # Start the Mooncake services before launching any worker, then snapshot
        # the env so every worker inherits the Mooncake endpoints.
        cls._start_mooncake_services()
        cls.test_env = dict(os.environ)
        cls.test_env.update(
            {
                "MOONCAKE_MASTER": f"127.0.0.1:{cls.mooncake_master_port}",
                "MOONCAKE_PROTOCOL": "tcp",
                "MC_MS_AUTO_DISC": "0",
                "MOONCAKE_DEVICE": "",
                "MOONCAKE_TE_META_DATA_SERVER": (
                    f"http://127.0.0.1:{cls.mooncake_metadata_port}/metadata"
                ),
                "MOONCAKE_GLOBAL_SEGMENT_SIZE": "4294967296",
                "ASCEND_MF_TRANSFER_PROTOCOL": "sdma",
            }
        )
        # AscendTransferEngine (PD KV transfer on prefill/decode) reads
        # ASCEND_MF_STORE_URL; point it at the environment-provided MemFabric
        # ConfigStore so the store_url is not null when initializing the C++ engine.
        cls.test_env["ASCEND_MF_STORE_URL"] = "tcp://127.0.0.1:24667"
        if is_ascend_950():
            # paged_attention_mla only ships arch22 kernels; A5 (arch35) runs
            # the MLA decode path through FIA.
            cls.test_env["ASCEND_USE_FIA"] = "1"

        cls.encode_stdout = io.StringIO()
        cls.encode_stderr = io.StringIO()
        cls.start_encode()
        cls.start_prefill()
        cls.start_decode()
        cls.wait_server_ready(cls.encode_url + "/health", process=cls.process_encode)
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)
        cls.launch_router()
        cls.wait_server_ready(cls.lb_url + "/health", process=cls.process_lb)
        time.sleep(5)

    @staticmethod
    def wait_server_ready(url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, process=None):
        from sglang.utils import wait_for_http_ready

        wait_for_http_ready(url=url, timeout=timeout, process=process)
        print(f"Server {url} is ready")

    @classmethod
    def start_encode(cls):
        encode_args = [
            "--trust-remote-code",
            "--encoder-only",
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--base-gpu-id",
            "0",
            "--tp-size",
            "1",
            "--port",
            cls.encode_port,
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        encode_args += [
            "--enable-mm-global-cache",
            "--mm-global-cache-backend",
            "mooncake",
        ]
        cls.process_encode = popen_launch_server(
            cls.model,
            base_url=cls.encode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=encode_args,
            env=cls.test_env,
            return_stdout_stderr=(cls.encode_stdout, cls.encode_stderr),
        )

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--language-only",
            "--encoder-urls",
            cls.encode_url,
            "--encoder-transfer-backend",
            "zmq_to_scheduler",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-transfer-backend",
            "ascend",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--base-gpu-id",
            "1",
            "--tp-size",
            "1",
            "--port",
            cls.prefill_port,
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            env=cls.test_env,
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--attention-backend",
            "ascend",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "ascend",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--base-gpu-id",
            "2",
            "--tp-size",
            "1",
            "--port",
            cls.decode_port,
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
        ]
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
            env=cls.test_env,
        )

    @classmethod
    def launch_router(cls):
        cls.process_lb = popen_launch_sgl_router(
            cls.model,
            [cls.prefill_url, cls.decode_url],
            host=cls.base_host,
            port=cls.lb_port,
        )

    @classmethod
    def tearDownClass(cls):
        for proc in [
            cls.process_lb,
            cls.process_decode,
            cls.process_prefill,
            cls.process_encode,
        ]:
            if proc:
                try:
                    terminate_and_kill_process_tree(proc)
                except Exception as e:
                    print(f"Error killing process {proc.pid}: {e}")

        for proc in [
            getattr(cls, "master_service_process", None),
            getattr(cls, "metadata_service_process", None),
        ]:
            if proc and proc.poll() is None:
                try:
                    terminate_and_kill_process_tree(proc)
                except Exception as e:
                    print(f"Error killing Mooncake service {proc.pid}: {e}")

    def _client(self):
        return openai.Client(api_key=self.api_key, base_url=f"{self.lb_url}/v1")

    def _parse_cache_log(self):
        """Parse '=== Multi-Level Cache Check ===' lines from the encode server."""
        log = self.encode_stdout.getvalue() + self.encode_stderr.getvalue()
        pattern = re.compile(
            r"Multi-Level Cache Check.*?"
            r"Local Hits:\s*(\d+).*?"
            r"Global Hits:\s*(\d+).*?"
            r"Misses.*?:\s*(\d+)"
        )
        return [(int(m[1]), int(m[2]), int(m[3])) for m in pattern.finditer(log)]

    def _chat(self, client, image_url):
        response = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "What is shown in this image?"},
                    ],
                },
            ],
            temperature=0,
            max_tokens=128,
        )
        text = response.choices[0].message.content
        self.assertIsNotNone(text)
        self.assertGreater(len(text), 0)
        return text

    def _stream_chat(self, client, image_url, max_tokens=128):
        """Send one streaming chat request and return (ttft_s, output_chunks)."""
        t0 = time.perf_counter()
        stream = client.chat.completions.create(
            model="default",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "What is shown in this image?"},
                    ],
                },
            ],
            temperature=0,
            max_tokens=max_tokens,
            stream=True,
        )
        ttft = None
        chunks = 0
        for chunk in stream:
            choices = chunk.choices
            if choices and choices[0].delta and choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
        total = time.perf_counter() - t0
        return (ttft if ttft is not None else total), chunks

    def _wait_cache_entries(self, baseline, expected, timeout=10):
        """Wait until `expected` new cache-check log lines have been flushed."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            entries = self._parse_cache_log()[baseline:]
            if len(entries) >= expected:
                return entries
            time.sleep(0.5)
        return self._parse_cache_log()[baseline:]

    def test_image_cache_hit(self):
        client = self._client()
        baseline = len(self._parse_cache_log())

        # 1) cold request: the image embedding must be computed (miss).
        cold_text = self._chat(client, self.image_url)
        time.sleep(1)
        # 2) warm request: the same image must be served from the global mm cache.
        warm_text = self._chat(client, self.image_url)
        time.sleep(1)
        # 3) isolation: a different image must NOT hit the cached key (miss again).
        self._chat(client, self.other_image_url)
        time.sleep(1)

        entries = self._parse_cache_log()[baseline:]
        print(f"[NPU mm-global-cache] cache log entries: {entries}")
        self.assertEqual(len(entries), 3, "Expected one cache check per request")

        # Cold: nothing cached yet -> local=0, global=0, miss>0.
        first_local, first_global, first_miss = entries[0]
        self.assertEqual(
            first_local, 0, f"First request must not hit local cache: {entries[0]}"
        )
        self.assertEqual(
            first_global, 0, f"First request must not hit global cache: {entries[0]}"
        )
        self.assertGreater(
            first_miss,
            0,
            f"First request should be a cold miss (embedding computed): {entries[0]}",
        )

        # Warm: served from cache with zero GPU recompute.
        second_local, second_global, second_miss = entries[1]
        self.assertGreater(
            second_local + second_global,
            0,
            f"Second request must hit the mm cache: {entries[1]}",
        )
        self.assertEqual(
            second_miss,
            0,
            f"Second request must have 0 GPU-work misses: {entries[1]}",
        )

        # Reuse correctness proxy: greedy (temperature=0) cold vs warm must be
        # semantically consistent about the same image. Byte-equality is NOT
        # asserted on purpose: VLM decoding is not guaranteed deterministic, so
        # exact string match would conflate "cache reused" with "backend stable".
        # Requiring overlapping content words guards against a stale/corrupt
        # cached embedding (which would describe something unrelated) while
        # tolerating benign rephrasing.
        def _content_words(text: str) -> set:
            stopwords = {
                "a",
                "an",
                "the",
                "and",
                "or",
                "of",
                "in",
                "on",
                "to",
                "for",
                "with",
                "this",
                "that",
                "is",
                "are",
                "was",
                "were",
                "be",
                "by",
                "at",
                "it",
                "its",
                "from",
            }
            words = set()
            for w in text.lower().split():
                w = w.strip(".,;:!?()\"'[]-")
                if w and w not in stopwords and len(w) > 2:
                    words.add(w)
            return words

        shared = _content_words(cold_text) & _content_words(warm_text)
        self.assertTrue(
            shared,
            "Cold and warm requests should describe the same image subject: "
            f"cold={cold_text!r} warm={warm_text!r}",
        )

        # Isolation: the different image was never cached -> cold miss.
        third_local, third_global, third_miss = entries[2]
        self.assertEqual(
            third_local, 0, f"Different image must not hit local cache: {entries[2]}"
        )
        self.assertEqual(
            third_global, 0, f"Different image must not hit global cache: {entries[2]}"
        )
        self.assertGreater(
            third_miss,
            0,
            f"Different image should be a distinct-cache miss: {entries[2]}",
        )

    def test_mm_cache_performance_gain(self):
        """Hit TTFT must beat miss TTFT (merged from bench_mm_global_cache.py).

        Measures the two bench scenarios that need no server restart on the
        running cache-enabled topology:
          - high-hit: the same image repeated (all requests hit the mm cache);
          - zero-hit: distinct synthetic images of the same resolution (all miss,
            so every request recomputes the ViT embedding).
        The cache-disabled baseline (bench group A) is not reproduced here since
        it requires relaunching the encoder without the cache flags.
        """
        client = self._client()
        num_requests = 3

        # Warm the cache so the measured requests all hit (timing discarded).
        self._stream_chat(client, self.image_url)

        # High-hit group: repeat the same image, every request must hit.
        baseline = len(self._parse_cache_log())
        hit_ttfts = []
        for _ in range(num_requests):
            ttft, _ = self._stream_chat(client, self.image_url)
            hit_ttfts.append(ttft)
        hit_entries = self._wait_cache_entries(baseline, num_requests)

        # Zero-hit group: mutually distinct images, every request must miss.
        baseline = len(self._parse_cache_log())
        miss_ttfts = []
        for url in _synthetic_image_data_urls(num_requests, IMAGES_LOGO_PATH):
            ttft, _ = self._stream_chat(client, url)
            miss_ttfts.append(ttft)
        miss_entries = self._wait_cache_entries(baseline, num_requests)

        print(
            f"[NPU mm-global-cache] hit entries={hit_entries} "
            f"miss entries={miss_entries}"
        )
        self.assertEqual(
            len(hit_entries), num_requests, "Expected one cache check per hit request"
        )
        self.assertEqual(
            len(miss_entries), num_requests, "Expected one cache check per miss request"
        )
        for entry in hit_entries:
            local, global_, miss = entry
            self.assertGreater(local + global_, 0, f"Expected cache hit: {entry}")
            self.assertEqual(miss, 0, f"Expected no ViT recompute on hit: {entry}")
        for entry in miss_entries:
            local, global_, miss = entry
            self.assertEqual(local + global_, 0, f"Expected cache miss: {entry}")
            self.assertGreater(miss, 0, f"Expected ViT recompute on miss: {entry}")

        hit_p50 = _percentile(sorted(hit_ttfts), 50)
        miss_p50 = _percentile(sorted(miss_ttfts), 50)
        gain = (miss_p50 - hit_p50) / miss_p50 if miss_p50 > 0 else 0.0
        print(
            f"[NPU mm-global-cache] TTFT P50: hit={hit_p50 * 1000:.1f} ms "
            f"miss={miss_p50 * 1000:.1f} ms gain={gain * 100:.1f}%"
        )
        self.assertLess(
            hit_p50,
            miss_p50,
            f"Cache hit TTFT P50 ({hit_p50:.3f}s) should be lower than miss "
            f"TTFT P50 ({miss_p50:.3f}s)",
        )


if __name__ == "__main__":
    unittest.main()
