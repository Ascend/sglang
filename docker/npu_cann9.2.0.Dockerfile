# syntax=docker/dockerfile:1.7

# The workflow supplies the verified 950 base image per architecture.
ARG BASE_IMAGE=quay.io/ascend/cann:9.3.0-beta.1-950-ubuntu22.04-py3.12@sha256:25daf76d62010904cddc0db7d04e29096e7af314c477d8558cf8ab03a6beae88
FROM ${BASE_IMAGE}

ARG TARGETARCH

ARG PYTORCH_VERSION=2.13.0
ARG TORCHVISION_VERSION=0.28.0
ARG TORCH_NPU_VERSION=2.13.0

ARG TORCH_NPU_INDEX_URL=https://ascend.devcloud.huaweicloud.com/pypi/simple/
ARG PIP_INDEX_URL=https://pypi.org/simple/

ARG TRITON_AARCH64=https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261105160244/triton_ascend-3.6.0%2Bdev20261105160244-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_34_aarch64.whl
ARG TRITON_X86_64=https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/triton-ascend/20261105160244/triton_ascend-3.6.0%2Bdev20261105160244-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_34_x86_64.whl

ARG SGLANG_REF=main

WORKDIR /workspace

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LANGUAGE=en_US:en \
    LC_ALL=en_US.UTF-8 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Fail immediately if the base image and wheel ABI ever drift.
RUN python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version; print(sys.version)'

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel \
    && python3 -m pip config set global.index-url "${PIP_INDEX_URL}"

# Ubuntu 22.04 does not ship GCC 15. Install it from the Ubuntu Toolchain PPA,
# then select it explicitly for C/C++ builds.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        gnupg \
        software-properties-common; \
    add-apt-repository -y ppa:ubuntu-toolchain-r/test; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential \
        ccache \
        clang \
        cmake \
        curl \
        g++-15 \
        gcc-15 \
        git \
        git-lfs \
        libasio-dev \
        libboost-dev \
        libcli11-dev \
        libcurl4-openssl-dev \
        libgflags-dev \
        libgl1-mesa-dri \
        libgl1-mesa-glx \
        libgoogle-glog-dev \
        libgrpc++-dev \
        libibverbs-dev \
        libjsoncpp-dev \
        libmsgpack-dev \
        libnuma-dev \
        libprotobuf-dev \
        libssl-dev \
        libunwind-dev \
        liburing-dev \
        libxxhash-dev \
        libyaml-cpp-dev \
        libzstd-dev \
        locales \
        lld \
        net-tools \
        ninja-build \
        openssl \
        patchelf \
        pkg-config \
        protobuf-compiler-grpc \
        unzip \
        vim \
        wget \
        zlib1g-dev; \
    update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-15 150; \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-15 150; \
    update-alternatives --install /usr/bin/cpp cpp /usr/bin/cpp-15 150; \
    locale-gen en_US.UTF-8; \
    update-ca-certificates; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*

ENV CC=/usr/bin/gcc-15 \
    CXX=/usr/bin/g++-15 \
    HOST_CC=/usr/bin/gcc-15 \
    HOST_CXX=/usr/bin/g++-15 \
    CUDAHOSTCXX=/usr/bin/g++-15

RUN set -eux; \
    gcc --version | head -n 1; \
    g++ --version | head -n 1; \
    test "$(gcc -dumpversion | cut -d. -f1)" -ge 14

RUN git lfs install --system

# torch_npu requires a CPU build of PyTorch. There is currently no torchaudio
# 2.13 release, so installing torchaudio 2.11 here would silently downgrade
# or create an ABI mismatch with PyTorch 2.13.
RUN python3 -m pip install --no-cache-dir \
        "torch==${PYTORCH_VERSION}+cpu" \
        "torchvision==${TORCHVISION_VERSION}+cpu" \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url "${PIP_INDEX_URL}"

RUN python3 -m pip install --no-cache-dir \
        "torch_npu==${TORCH_NPU_VERSION}" \
        --index-url "${TORCH_NPU_INDEX_URL}" \
        --extra-index-url "${PIP_INDEX_URL}"

RUN set -eux; \
    case "${TARGETARCH}" in \
        arm64) TRITON_WHEEL="${TRITON_AARCH64}" ;; \
        amd64) TRITON_WHEEL="${TRITON_X86_64}" ;; \
        *) echo "Unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    python3 -m pip install --no-cache-dir "${TRITON_WHEEL}"

RUN python3 -m pip install --no-cache-dir \
        pybind11 \
        decorator \
        attrs \
        evalscope \
        pytest \
        msgpack \
        cannbot-dsl==0.8.0 \
        tilelang==0.1.15

RUN set -eux; \
    case "${TARGETARCH}" in \
        arm64) MOONCAKE_ARCH=aarch64 ;; \
        amd64) MOONCAKE_ARCH=x86_64 ;; \
        *) echo "Unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    python3 -m pip install --no-cache-dir --force-reinstall --no-deps \
        "https://github.com/kvcache-ai/Mooncake/releases/download/v0.3.14/mooncake_transfer_engine_memfabric-0.3.14-cp312-cp312-manylinux_2_35_${MOONCAKE_ARCH}.whl"

# Fetch SGLang with a shallow clone and keep .git so the manifest can record
# the exact commit.
RUN set -eux; \
    mkdir -p /sgl-workspace/sglang; \
    cd /sgl-workspace/sglang; \
    git init; \
    git remote add origin https://github.com/sgl-project/sglang.git; \
    git fetch --depth 1 origin "${SGLANG_REF}"; \
    git checkout --detach FETCH_HEAD; \
    cd python; \
    test -f pyproject_npu.toml; \
    mv pyproject.toml pyproject.toml.orig; \
    mv pyproject_npu.toml pyproject.toml; \
    python3 -m pip install --no-cache-dir -v -e ".[all_npu]"

# Keep the CANN path supplied by the base image. The versioned directory is
# /usr/local/Ascend/cann-9.3.0-beta.1, not /usr/local/Ascend/cann-9.3.0.
ENV ASCEND_HOME_PATH=${ASCEND_TOOLKIT_HOME}

# Include both architecture-specific directory layouts. The unused path is
# harmless at runtime and avoids breaking ARM64 images.
ENV LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/lib:${ASCEND_HOME_PATH}/x86_64-linux/devlib/device:${ASCEND_HOME_PATH}/aarch64-linux/devlib/device:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/lib:/usr/local/Ascend/driver/lib64:/usr/local/lib:${LD_LIBRARY_PATH}

# Locate trace_rule.py through importlib instead of hard-coding a patch version.
# Fail the build if the expected patch cannot be applied.
RUN set -eux; \
    TRACE_RULE="$(python3 -c 'import importlib.util, pathlib; s = importlib.util.find_spec("torch_npu"); assert s and s.submodule_search_locations; print(pathlib.Path(next(iter(s.submodule_search_locations))) / "dynamo" / "trace_rule.py")')"; \
    test -f "${TRACE_RULE}"; \
    sed -Ei \
        -e '/^[[:space:]]*"torch\.npu\.random\.manual_seed(_all)?",[[:space:]]*$/d' \
        -e 's/^([[:space:]]*)"torch\.npu\.set_device",/\1"torch.npu.random.manual_seed_all",\n\1"torch.npu.random.manual_seed",\n\1"torch.npu.set_device",/' \
        "${TRACE_RULE}"; \
    grep -Eq '"torch\.npu\.random\.manual_seed_all",' "${TRACE_RULE}"; \
    grep -Eq '"torch\.npu\.set_device",' "${TRACE_RULE}"

RUN set -eux; \
    case "${TARGETARCH}" in \
        arm64) \
            ASCEND_ARCH=aarch64; \
            LIBDIR=/usr/lib/aarch64-linux-gnu; \
            ;; \
        amd64) \
            ASCEND_ARCH=x86_64; \
            LIBDIR=/usr/lib/x86_64-linux-gnu; \
            ;; \
        *) \
            echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; \
            exit 1; \
            ;; \
    esac; \
    test -f "${ASCEND_HOME_PATH}/${ASCEND_ARCH}-linux/lib64/libmmpa.so"; \
    install -Dm755 \
        "${ASCEND_HOME_PATH}/${ASCEND_ARCH}-linux/lib64/libmmpa.so" \
        "${LIBDIR}/libmmpa.so"; \
    ldconfig; \
    ldconfig -p | grep libmmpa.so

# The build host does not necessarily expose the Ascend driver. Disable the
# backend auto-load only for this package/ABI smoke test; runtime keeps the
# normal auto-load behavior.
RUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import importlib.metadata as metadata; import sys, torch, triton, tilelang; assert sys.version_info[:2] == (3, 12); assert torch.__version__.split("+")[0] == "2.13.0"; print("python", sys.version.split()[0]); print("torch", torch.__version__); print("torch_npu", metadata.version("torch_npu")); print("triton", triton.__version__); print("tilelang", getattr(tilelang, "__version__", "unknown"))'

RUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import sglang; print("sglang import: ok")'

CMD ["/bin/bash"]

