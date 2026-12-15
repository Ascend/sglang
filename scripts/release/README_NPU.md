# SGLang NPU (`sglang-npu`)

`sglang-npu` is the Huawei Ascend NPU distribution of [SGLang](https://github.com/sgl-project/sglang), providing the `sglang` Python package (`import sglang`) and `sglang` CLI for Ascend NPU inference.

> **Important:** Do not install `sglang-npu` and CUDA `sglang` in the same Python environment—both distributions provide the `sglang` import namespace.

## Prerequisites

- **Hardware:** Huawei Ascend NPU (e.g., Atlas A2 / A3 / 950 series)
- **System stack:** Ascend NPU driver and CANN 9.2.0 (`Toolkit`, `Kernels`, and `NNAL`), with the CANN environment sourced (`source /usr/local/Ascend/ascend-toolkit/set_env.sh` or equivalent `set_env.sh` for your CANN installation)
- **Python:** `>= 3.11`

## Installation

`sglang-npu` declares runtime dependencies on CPU `torch`, `torch-npu`, `triton-ascend`, and `sgl-kernel-npu`. Because Ascend wheels are hosted outside the default PyPI index—and installing from default PyPI alone would pull CUDA `torch`—pass the NPU wheel index and PyTorch CPU index alongside PyPI:

```bash
pip install sglang-npu \
  --index-url <NPU_WHEEL_INDEX_URL> \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
```

If you are using `uv`:

```bash
uv pip install sglang-npu \
  --index-url <NPU_WHEEL_INDEX_URL> \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

## Quickstart

Launch an OpenAI-compatible serving endpoint on Ascend NPU:

```bash
python3 -m sglang.launch_server \
  --model-path <MODEL_PATH> \
  --attention-backend ascend
```

## Links

- Repository: https://github.com/sgl-project/sglang
- Ascend NPU Installation Guide: https://docs.sglang.io/hardware-platforms/ascend-npus/getting-started/installation
- Documentation: https://docs.sglang.io
- Issue Tracker: https://github.com/sgl-project/sglang/issues
