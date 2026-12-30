#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Issue #1890. Check the device function signatures in the pre-opt
# zst_enum_return.ll, so compile-only CI catches a wrong return as well as a
# failed build:
#
#   zero-sized enum (`enum Zst { Only }`)   -> `define void`, no result
#   `#[repr(u8)]` single-variant enum       -> `define { i8 }`, a real byte
#   `#[repr(C)]` single-variant enum        -> `define { i32 }`, a real int
#
# A zero-sized return that kept a result, or a tagged enum lowered as void
# (its tag lost), fails here.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ll="${1:-${root}/zst_enum_return.ll}"

if [[ ! -s "${ll}" ]]; then
    echo "error: missing ${ll}; run cargo oxide build zst_enum_return" >&2
    exit 1
fi

python3 - "${ll}" <<'VERIFY_PY'
import re
import sys

ll_path = sys.argv[1]
ll = open(ll_path, encoding="utf-8").read()
# Strip comments so a mention in a comment cannot satisfy a check.
ll = re.sub(r";[^\n]*", "", ll)

def require_define(ret, symbol, label):
    pattern = r"^define " + re.escape(ret) + r" @" + symbol + r"\("
    if re.search(pattern, ll, flags=re.M) is None:
        found = re.search(r"^define (.*?) @" + symbol + r"\(", ll, flags=re.M)
        got = found.group(1) if found else "no definition"
        raise SystemExit(
            f"error: {label} should be `define {ret}`, found `{got}` in {ll_path}"
        )
    print(f"{label}: define {ret} PASS")

require_define("void", r"zst_enum_return__id_z", "id_z -> Zst")
require_define("void", r"zst_enum_return__Zst__advance", "Zst::advance -> Self")
# `pass::<Zst>` is generic, so its symbol is v0-mangled: `4pass` ... `3Zst`.
require_define("void", r"\S*4pass\S*3Zst\S*", "pass::<Zst> -> Zst")
require_define("{ i8 }", r"zst_enum_return__ret_tagged_u8", "ret_tagged_u8 -> TaggedU8")
require_define("{ i32 }", r"zst_enum_return__ret_tagged_c", "ret_tagged_c -> TaggedC")

print("zst_enum_return code shape: PASS")
VERIFY_PY
