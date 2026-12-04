#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Keep the main workspace and isolated rustc-codegen-cuda crate on identical
# Pliron releases. Their type definitions must unify across the compiler pipeline.

set -euo pipefail
export LC_ALL=C

cd "$(dirname "$0")/.."
workspace="Cargo.toml"
codegen="crates/rustc-codegen-cuda/Cargo.toml"
status=0

extract_pinned_version() {
    local file="$1"
    local crate="$2"
    sed -n -E "s/^${crate}[[:space:]]*=[[:space:]]*\\{[[:space:]]*version[[:space:]]*=[[:space:]]*\"=([^\"]+)\".*$/\\1/p" "${file}" | head -1
}

check_pair() {
    local crate="$1"
    local workspace_version codegen_version
    workspace_version="$(extract_pinned_version "${workspace}" "${crate}")"
    codegen_version="$(extract_pinned_version "${codegen}" "${crate}")"

    if [ -z "${workspace_version}" ]; then
        echo "error: ${workspace}: ${crate} has no exact pinned version" >&2
        status=1
    fi
    if [ -z "${codegen_version}" ]; then
        echo "error: ${codegen}: ${crate} has no exact pinned version" >&2
        status=1
    fi
    if [ -n "${workspace_version}" ] && [ -n "${codegen_version}" ] &&
       [ "${workspace_version}" != "${codegen_version}" ]; then
        echo "error: ${crate} drift: workspace=${workspace_version}, rustc-codegen-cuda=${codegen_version}" >&2
        status=1
    fi
    if [ -n "${workspace_version}" ] && [ -n "${codegen_version}" ]; then
        echo "${crate}: ${workspace_version}"
    fi
}

check_pair pliron
check_pair pliron-derive

[ "${status}" -eq 0 ] &&
    echo "OK: workspace and rustc-codegen-cuda use the same exact Pliron releases."
exit "${status}"
