# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG ELAN_VERSION=4.2.1
ARG LEAN_TOOLCHAIN=leanprover/lean4:v4.33.1

ENV CUDA_HOME=/usr/local/cuda \
    CUDA_PATH=/usr/local/cuda \
    CUDA_TOOLKIT_PATH=/usr/local/cuda \
    CUDA_OXIDE_LLC=/usr/bin/llc-21 \
    ELAN_HOME=/usr/local/elan \
    LIBCLANG_PATH=/usr/lib/llvm-21/lib \
    LLVM_CONFIG_PATH=/usr/bin/llvm-config-21 \
    PATH=/usr/local/elan/bin:/usr/lib/llvm-21/bin:/usr/local/cuda/bin:${PATH}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        g++ \
        gcc \
        git \
        gnupg \
        libc6-dev \
        make \
        pkg-config \
        python3 \
        python3-pip \
        python3-venv \
        xz-utils \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/apt.llvm.org.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/apt.llvm.org.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
        > /etc/apt/sources.list.d/llvm-toolchain-noble-21.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        clang-21 \
        libclang-common-21-dev \
        lld-21 \
        llvm-21 \
        llvm-21-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* \
    && case "$(uname -m)" in \
        x86_64) \
            elan_arch="x86_64-unknown-linux-gnu"; \
            elan_sha256="4e717523217af592fa2d7b9c479410a31816c065d66ccbf0c2149337cfec0f5c"; \
            ;; \
        aarch64) \
            elan_arch="aarch64-unknown-linux-gnu"; \
            elan_sha256="bb78726ace6a912c7122a389018bcd69d9122ce04659800101392f7db380d3b3"; \
            ;; \
        *) \
            echo "Unsupported architecture: $(uname -m)" >&2; \
            exit 1; \
            ;; \
    esac \
    && curl -fsSL -o /tmp/elan.tar.gz \
        "https://github.com/leanprover/elan/releases/download/v${ELAN_VERSION}/elan-${elan_arch}.tar.gz" \
    && echo "${elan_sha256}  /tmp/elan.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/elan.tar.gz -C /tmp \
    && /tmp/elan-init -y --no-modify-path --default-toolchain "${LEAN_TOOLCHAIN}" \
    && rm -f /tmp/elan.tar.gz /tmp/elan-init \
    && "${ELAN_HOME}/bin/lean" --version \
    && "${ELAN_HOME}/bin/lake" --version \
    && chmod -R a+rwX "${ELAN_HOME}"

WORKDIR /workspaces/cuda-rust/cuda-oxide

CMD ["/bin/bash"]
