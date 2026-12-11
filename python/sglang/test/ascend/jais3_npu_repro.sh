#!/usr/bin/env bash
# Print the Jais 3 dense Ascend serve command.
# This script does not run a model and does not print accuracy numbers.
# Exit 0 after printing when an NPU is visible. Exit 2 when it is not.

set -euo pipefail

MODEL="${1:-IFM/Jais-3-0.9B}"
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
export PYTHONPATH="${ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}"

python3 - "$MODEL" <<'PY'
import sys

from sglang.srt.models.jais3_npu import jais3_npu_serve_command

model = sys.argv[1]
print(jais3_npu_serve_command(model))
print(
    "NPU end-to-end accuracy was not measured by this script. "
    "Do not fill an accuracy table from this output."
)
PY

python3 - <<'PY'
import sys

try:
    import torch
except ImportError:
    print("torch is not installed; NPU was not probed.", file=sys.stderr)
    sys.exit(2)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    print("No Ascend NPU is visible. The command above was not executed.", file=sys.stderr)
    sys.exit(2)
PY
