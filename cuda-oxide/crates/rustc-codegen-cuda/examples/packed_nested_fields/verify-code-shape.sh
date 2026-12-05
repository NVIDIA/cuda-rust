#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A field reached through a #[repr(packed)] parent is only as aligned as its
# offset there (#1888), so its load must not be wider than that alignment: a
# 4-byte load at byte 1 faults with "misaligned address". The control reads
# the same nested field at an aligned offset, through a byte pointer LLVM can
# prove nothing about, and must keep its 4-byte load: only the field-address
# proof can justify it, so the check cannot pass by narrowing every load.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ptx="${root}/packed_nested_fields.ptx"

test -s "${ptx}"

# Print the body of one PTX entry, skipping a forward declaration.
entry_body() {
    awk -v marker="$1(" '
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

require() {
    if ! entry_body "$1" | grep -Eq "$3"; then
        echo "error: ${ptx}:$1 has no $2" >&2
        exit 1
    fi
}

reject() {
    if entry_body "$1" | grep -Eq "$3"; then
        echo "error: ${ptx}:$1 has $2" >&2
        entry_body "$1" | grep -E "$3" >&2
        exit 1
    fi
}

wide_load='ld\.global[.a-z]*\.[bsuf](32|64)[[:space:]]'
for kernel in packed_nested packed_raw; do
    require "${kernel}" "byte loads of the 1-aligned field" 'ld\.global[.a-z]*\.[bsu]8[[:space:]]'
    reject "${kernel}" "a load wider than the 1-aligned field allows" "${wide_load}"
done
require packed_two_nested "2-byte loads of the 2-aligned field" 'ld\.global[.a-z]*\.[bsu]16[[:space:]]'
reject packed_two_nested "a load wider than the 2-aligned field allows" "${wide_load}"
require natural_raw "4-byte load of the 4-aligned control field" 'ld\.global[.a-z]*\.[bsu]32[[:space:]]'

echo "packed_nested_fields shape: PASS"
