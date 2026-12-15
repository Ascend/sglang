"""Check one independent greedy generation before starting the timed run."""

import hashlib
import json
import os
from pathlib import Path

import requests

# Dev original (AkiYangDev/sglang issue #15 re-test package) with the hard-coded
# 127.0.0.1:30000 replaced by env vars; the defaults are the dev values.
HOST_IP = os.environ.get("DSV41_HOST", "127.0.0.1")
HOST_PORT = os.environ.get("DSV41_PORT", "30000")

response = requests.post(
    f"http://{HOST_IP}:{HOST_PORT}/generate",
    json={
        "input_ids": json.loads(Path("prompt.ids.json").read_text()),
        "routed_dp_rank": 0,
        "sampling_params": {
            "max_new_tokens": 1024,
            "temperature": 0,
            "ignore_eos": True,
        },
    },
    timeout=200,
)
response.raise_for_status()
data = response.json()
info = data["meta_info"]
ids = data["output_ids"]
if (
    info["cached_tokens"] != 130944
    or info["completion_tokens"] != 1024
    or len(ids) != 1024
):
    raise SystemExit("Unexpected cache or output length")
digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
print("Independent greedy check", len(ids), digest)
if digest != "f99a9a51f505f4acc4f0402a87c8e58c52733bd062764134a57f8bfcdb0728b8":
    raise SystemExit("Generated IDs differ from the reference for this fixed prompt")
