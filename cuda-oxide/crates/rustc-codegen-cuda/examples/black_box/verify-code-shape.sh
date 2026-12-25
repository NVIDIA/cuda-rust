#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Verify the PTX code-shape contracts for `core::hint::black_box` (#1822):
#   1. `fma_guarded` emits separate `mul.f32`/`add.f32` and `mul.f64`/`add.f64`
#      with NO `fma.rn.*` contraction, NO `.local` spill, and NO hardware fence.
#   2. `fma_unprotected_control` (negative control) contracts to `fma.rn.f32`
#      and `fma.rn.f64`.
#   3. `const_fold_barrier` keeps a live multiply/shift-add instead of folding
#      `black_box(7u32) * 6` into the immediate constant `42`.
#   4. The whole module emits zero hardware fences (`membar`/`fence.`).

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ptx="${root}/black_box.ptx"

test -s "${ptx}"

entry_body() {
    local symbol="$1"
    awk -v marker="${symbol}(" '
        !emit && !candidate && index($0, marker) && index($0, ".entry") {
            candidate = 1
        }
        candidate && $0 ~ /^[[:space:]]*;[[:space:]]*$/ {
            candidate = 0
            next
        }
        candidate && $0 ~ /^[[:space:]]*\{[[:space:]]*$/ {
            emit = 1
            candidate = 0
        }
        emit { print }
        emit && index($0, "End function") != 0 { exit }
    ' "${ptx}"
}

require_entry_shape() {
    local symbol="$1"
    local description="$2"
    local pattern="$3"
    if ! entry_body "${symbol}" | grep -E "${pattern}" >/dev/null; then
        echo "error: missing ${description} in ${ptx}:${symbol}" >&2
        exit 1
    fi
}

forbid_entry_shape() {
    local symbol="$1"
    local description="$2"
    local pattern="$3"
    if entry_body "${symbol}" | grep -E "${pattern}" >/dev/null; then
        echo "error: unexpected ${description} in ${ptx}:${symbol}" >&2
        exit 1
    fi
}

require_entry_shape fma_guarded "unfused f32 mul" '\bmul(\.rn)?\.f32\b'
require_entry_shape fma_guarded "unfused f32 add" '\badd(\.rn)?\.f32\b'
require_entry_shape fma_guarded "unfused f64 mul" '\bmul(\.rn)?\.f64\b'
require_entry_shape fma_guarded "unfused f64 add" '\badd(\.rn)?\.f64\b'
forbid_entry_shape fma_guarded "f32 FMA contraction" '\bfma\.rn\.f32\b'
forbid_entry_shape fma_guarded "f64 FMA contraction" '\bfma\.rn\.f64\b'
forbid_entry_shape fma_guarded "scalar local spill" '\.local\b|\bst\.local\b|\bld\.local\b'

require_entry_shape fma_unprotected_control "control f32 FMA" '\bfma\.rn\.f32\b'
require_entry_shape fma_unprotected_control "control f64 FMA" '\bfma\.rn\.f64\b'

require_entry_shape const_fold_barrier "live multiply/scale after black_box(7)" '\b(mul\.lo\.s32|mul\.lo\.u32|mad\.lo\.s32|shl\.b32)\b'
forbid_entry_shape const_fold_barrier "folded immediate 42" '\bmov\.[bu]32[[:space:]]+%r[0-9]+,[[:space:]]*42;'

if grep -E '\b(membar|fence)\.' "${ptx}" >/dev/null; then
    echo "error: unexpected hardware fence in ${ptx}" >&2
    exit 1
fi

echo "PASS: black_box PTX code-shape contract verified"
