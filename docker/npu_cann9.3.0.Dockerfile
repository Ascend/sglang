ARG CANN_VERSION=9.3.0.P250
ARG DEVICE_TYPE=950
ARG OS=ubuntu22.04
ARG PYTHON_VERSION=py3.12
ARG SGLANG_TAG=main

FROM quay.io/huangxiaojun/cann:$CANN_VERSION-$DEVICE_TYPE-20261218 AS sgl-router-builder

ARG SGLANG_TAG

ENV DEBIAN_FRONTEND=noninteractive \
    PCRE2_SYS_STATIC=1 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:${PATH}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        pkg-config \
        protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --single-branch \
        --branch "${SGLANG_TAG}" \
        https://github.com/sgl-project/sglang.git \
        /src/sglang \
    && curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf \
        https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain none \
    && cd /src/sglang/sgl-router \
    # Install the toolchain pinned by sgl-router/rust-toolchain.toml.
    && rustup toolchain install \
    && cargo build --locked --release --bin sgl-router \
    && install -Dm755 target/release/sgl-router /out/sgl-router \
    && /out/sgl-router --help >/dev/null

FROM quay.io/huangxiaojun/cann:$CANN_VERSION-$DEVICE_TYPE-20261218

ARG CANN_VERSION
ARG DEVICE_TYPE

ARG PYTORCH_VERSION="2.13.0"
ARG TORCHVISION_VERSION="0.28.0"
ARG TORCHAUDIO_VERSION="2.11.0"
ARG TORCH_NPU_VERSION="2.13.0"
ARG TORCH_NPU_INDEX_URL="https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/"

ARG SGLANG_TAG=main

ARG SGLANG_KERNEL_NPU_TAG=2026.12.0.test13

ARG CANN_SHMEM_VERSION=1.9.0

ARG PIP_INDEX_URL="https://pypi.org/simple/"
ARG PIP_INSTALL="python3 -m pip install --no-cache-dir"
ARG TARGETARCH

ARG DEEPGEMM_ASCEND_REPO=https://github.com/baimangmang3/DeepGEMM-Ascend-public.git
ARG DEEPGEMM_ASCEND_REF=develop/main
COPY --from=sgl-router-builder /out/sgl-router /usr/local/bin/sgl-router

RUN sgl-router --help >/dev/null

WORKDIR /workspace

# Define environments
ENV DEBIAN_FRONTEND=noninteractive

RUN pip config set global.index-url $PIP_INDEX_URL

# Ubuntu 22.04 does not ship GCC 13 by default.
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        gnupg \
        software-properties-common; \
    add-apt-repository -y ppa:ubuntu-toolchain-r/test; \
    rm -rf /var/lib/apt/lists/*

# Install development tools, utilities, and GCC/G++ 13.4.0.
RUN apt-get update -y && apt upgrade -y && apt-get install -y \
    unzip \
    build-essential \
    cmake \
    vim \
    wget \
    curl \
    net-tools \
    zlib1g-dev \
    lld \
    clang \
    locales \
    ccache \
    openssl \
    libssl-dev \
    pkg-config \
    libgl1-mesa-glx \
    libgl1-mesa-dri \
    ca-certificates \
    git \
    ninja-build \
    patchelf \
    libyaml-cpp-dev \
    libgflags-dev \
    libgoogle-glog-dev \
    libjsoncpp-dev \
    libunwind-dev \
    libnuma-dev \
    libasio-dev \
    libboost-dev \
    libcurl4-openssl-dev \
    libgrpc++-dev \
    libprotobuf-dev \
    protobuf-compiler-grpc \
    liburing-dev \
    libmsgpack-dev \
    libzstd-dev \
    libxxhash-dev \
    libcli11-dev \
    libibverbs-dev \
    libdw-dev \
    git-lfs \
    cpp-13=13.4.0-6ubuntu1~22~ppa2 \
    gcc-13=13.4.0-6ubuntu1~22~ppa2 \
    g++-13=13.4.0-6ubuntu1~22~ppa2 \
    && rm -rf /var/cache/apt/* \
    && rm -rf /var/lib/apt/lists/* \
    && update-ca-certificates \
    && locale-gen en_US.UTF-8 \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 130 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 130 \
    && update-alternatives --install /usr/bin/cpp cpp /usr/bin/cpp-13 130 \
    && update-alternatives --set gcc /usr/bin/gcc-13 \
    && update-alternatives --set g++ /usr/bin/g++-13 \
    && update-alternatives --set cpp /usr/bin/cpp-13

ENV CC=/usr/bin/gcc-13 \
    CXX=/usr/bin/g++-13 \
    HOST_CC=/usr/bin/gcc-13 \
    HOST_CXX=/usr/bin/g++-13

RUN set -eux; \
    gcc --version | head -n 1; \
    g++ --version | head -n 1; \
    test "$(gcc-13 -dumpfullversion)" = "13.4.0"; \
    test "$(g++-13 -dumpfullversion)" = "13.4.0"; \
    test "$(gcc -dumpfullversion)" = "13.4.0"; \
    test "$(g++ -dumpfullversion)" = "13.4.0"

ENV LANG=en_US.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=en_US.UTF-8

RUN git lfs install --system

RUN ${PIP_INSTALL} \
    wheel==0.45.1 \
    pybind11 \
    decorator \
    attrs \
    evalscope \
    pytest \
    msgpack \
    cannbot-dsl==0.8.5 \
    apache-tvm-ffi==0.1.12 \
    tilelang==0.1.15

### Install PyTorch and PTA
RUN set -eux; \
    ${PIP_INSTALL} torch==${PYTORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        torchaudio==${TORCHAUDIO_VERSION} \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple/; \
    ${PIP_INSTALL} https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/sglang/torch_npu/torch_npu-2.13.0.post1-cp312-cp312-manylinux_2_28_$(arch).whl

### Install MemFabric
RUN set -eux; \
    case "$DEVICE_TYPE" in \
      950) MF_SOC_VERSION="A5" ;; \
      a3)  MF_SOC_VERSION="A3" ;; \
      *)   echo "Unsupported DEVICE_TYPE for mfcli kernel install: $DEVICE_TYPE" >&2; \
           exit 1 ;; \
    esac; \
    ${PIP_INSTALL} "memfabric-hybrid==1.5.0.dev20261220" -i https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/; \
    command -v mfcli; \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 mfcli kernel install --soc-version "$MF_SOC_VERSION"

RUN ${PIP_INSTALL} https://github.com/kvcache-ai/Mooncake/releases/download/v0.3.14/mooncake_transfer_engine_memfabric-0.3.14-cp312-cp312-manylinux_2_35_$(arch).whl --force --no-deps

RUN ${PIP_INSTALL} "cann-shmem==${CANN_SHMEM_VERSION}" --index-url https://ascend.devcloud.huaweicloud.com/cann/pypi/simple/

## Install triton-ascend
RUN ${PIP_INSTALL} triton-ascend==3.6.0.post3

RUN if [ "${TARGETARCH}" = "arm64" ]; then \
        ${PIP_INSTALL} \
            https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/sglang/deepinfer/deep_select-1.1.0%2Be90f113.20261222.63804-cp312-cp312-linux_aarch64.whl \
            https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/sglang/deepinfer/flash_mla-1.0.0%2Bd19c68a-cp310-abi3-linux_aarch64.whl \
            https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/sglang/deepinfer/sgl_deepgemm_ascend-0.1.6%2Bsgl.e6f54c1d3b4e.torch2.13.0.cann92.nosyrk-cp312-cp312-linux_aarch64.whl \
            https://ascend-triton-open.obs.cn-north-4.myhuaweicloud.com/sglang/deepinfer/tile_kernels-2.2.0-py3-none-any.whl; \
    fi

# Install SGLang
RUN git clone https://github.com/sgl-project/sglang --branch ${SGLANG_TAG} /sgl-workspace/sglang && \
    cd /sgl-workspace/sglang/python && rm -rf pyproject.toml && mv pyproject_npu.toml pyproject.toml && \
    ${PIP_INSTALL} -v -e .[all_npu]

# Preserve the base image's ASCEND_HOME_PATH, which is already architecture- and
# CANN-version-specific, e.g. /usr/local/Ascend/cann-9.3.0-beta.2.
ENV LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/lib:${ASCEND_HOME_PATH}/aarch64-linux/devlib/device:${ASCEND_HOME_PATH}/x86_64-linux/devlib/device:/usr/local/Ascend/driver/lib64:/usr/local/lib:${LD_LIBRARY_PATH}

RUN set -eux; \
    case "${TARGETARCH}" in \
        arm64) \
            ASCEND_ARCH="aarch64"; \
            LIBDIR="/usr/lib/aarch64-linux-gnu"; \
            ;; \
        amd64) \
            ASCEND_ARCH="x86_64"; \
            LIBDIR="/usr/lib/x86_64-linux-gnu"; \
            ;; \
        *) \
            echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; \
            exit 1; \
            ;; \
    esac; \
    install -Dm755 \
        "${ASCEND_HOME_PATH}/${ASCEND_ARCH}-linux/lib64/libmmpa.so" \
        "${LIBDIR}/libmmpa.so"; \
    ldconfig; \
    ldconfig -p | grep libmmpa.so

RUN set -eux; \
    mkdir /tmp/sgl-kernel-npu; \
    cd /tmp/sgl-kernel-npu; \
    wget \
      "https://github.com/sgl-project/sgl-kernel-npu/releases/download/${SGLANG_KERNEL_NPU_TAG}/sgl-kernel-npu-${SGLANG_KERNEL_NPU_TAG}-torch${PYTORCH_VERSION}-py312-cann9.3.0-${DEVICE_TYPE}-$(arch).zip"; \
    unzip ./*.zip; \
    ${PIP_INSTALL} \
        ./sgl_kernel_npu*.whl \
        ./torch_memory_saver*.whl; \
    cd "$(python3 -m pip show deep-ep | awk '/^Location:/ {print $2}')"; \
    ln -sf deep_ep/deep_ep_cpp.so; \
    cd /; \
    rm -rf /tmp/sgl-kernel-npu

RUN set -eux; \
    case "${TARGETARCH}" in \
        amd64) \
            ASCEND_ARCH="x86_64"; \
            ;; \
        arm64) \
            ASCEND_ARCH="aarch64"; \
            ;; \
        *) \
            echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; \
            exit 1; \
            ;; \
    esac; \
    DEEPGEMM_DEV_LIB="${ASCEND_HOME_PATH}/${ASCEND_ARCH}-linux/devlib"; \
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH%:}"; \
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH}:${DEEPGEMM_DEV_LIB}:${DEEPGEMM_DEV_LIB}/device:${DEEPGEMM_DEV_LIB}/linux/${ASCEND_ARCH}"; \
    ${PIP_INSTALL} \
        tree-sitter \
        tree-sitter-cpp; \
    \
    DEEPGEMM_SRC=/tmp/DeepGEMM-Ascend-public; \
    DEEPGEMM_DIST=/tmp/deepgemm-pod-dist; \
    rm -rf "${DEEPGEMM_SRC}" "${DEEPGEMM_DIST}"; \
    \
    git clone \
        --depth 1 \
        --single-branch \
        --branch "${DEEPGEMM_ASCEND_REF}" \
        "${DEEPGEMM_ASCEND_REPO}" \
        "${DEEPGEMM_SRC}"; \
    cd "${DEEPGEMM_SRC}"; \
    git rev-parse HEAD; \
    \
    git submodule update --init --recursive -- \
        third-party/deep-jit \
        third-party/magic_enum; \
    \
    mkdir -p "${DEEPGEMM_DIST}"; \
    DG_USE_LOCAL_VERSION=0 python3 setup.py bdist_wheel \
        --dist-dir "${DEEPGEMM_DIST}"; \
    \
    ${PIP_INSTALL} \
        --no-deps \
        --force-reinstall \
        "${DEEPGEMM_DIST}"/deep_gemm_pod-*.whl; \
    sha256sum "${DEEPGEMM_DIST}"/deep_gemm_pod-*.whl; \
    \
    cd /; \
    python3 -c \
        'import deep_gemm_pod; print(deep_gemm_pod.__version__, deep_gemm_pod.__file__)'; \
    \
    rm -rf "${DEEPGEMM_SRC}" "${DEEPGEMM_DIST}"

CMD ["/bin/bash"]
