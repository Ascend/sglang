"""Generate the exact input IDs and AISBench sample index for the hot-prefix test."""

import hashlib
import json
import os
import random
from pathlib import Path

model = Path(os.environ.get("MODEL_PATH", "/weights")).resolve(strict=True)
if not (model / "tokenizer.json").is_file():
    raise SystemExit("MODEL_PATH must contain tokenizer.json")
link = Path("tokenizer")
if not link.exists() and not link.is_symlink():
    link.symlink_to(model, target_is_directory=True)
if link.resolve() != model:
    raise SystemExit("Existing tokenizer path points to a different model")

ids = random.Random(42).choices(range(129280), k=131072)
data = json.dumps(ids, separators=(",", ":")).encode()
if (
    hashlib.sha256(data).hexdigest()
    != "0454166df8863602805c79be4bdbc4e9d571ea93d55510ea224cfa5531bb5767"
):
    raise SystemExit("Prompt checksum mismatch")
Path("prompt.ids.json").write_bytes(data)
with Path("ais_samples.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for i in range(1024):
        print(json.dumps(dict(question=str(i), answer="", max_out_len=1024)), file=f)
print("Ready: 1024 requests, 131072 input IDs, 1024 output tokens")
