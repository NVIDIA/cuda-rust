#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# 128-bit integer <-> float casts must be expanded by mir-lower, not left for
# the backend. A 128-bit `sitofp`/`uitofp`/`fptosi`/`fptoui` (or the
# `llvm.fpto[su]i.sat.i128` intrinsics) makes LLVM 21/22 `llc` and libNVVM
# emit a compiler-builtins call (`__floattidf`, `__fixdfti`, ...) that the
# device cannot resolve. Check, on the pre-opt wide_int_float_casts.ll:
#
#   every cvt_* device function is defined
#   no conversion instruction takes or produces an i128
#   no call to anything but llvm.ctlz.i64 inside the cvt_* functions
#
# and that the PTX declares no external function.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ll="${1:-${root}/wide_int_float_casts.ll}"
ptx="${2:-${root}/wide_int_float_casts.ptx}"

for f in "${ll}" "${ptx}"; do
    if [[ ! -s "${f}" ]]; then
        echo "error: missing ${f}; run cargo oxide build wide_int_float_casts" >&2
        exit 1
    fi
done

python3 - "${ll}" "${ptx}" <<'VERIFY_PY'
import re
import sys

ll_path, ptx_path = sys.argv[1], sys.argv[2]
# Strip comments so a mention in a comment cannot satisfy or trip a check.
ll = re.sub(r";[^\n]*", "", open(ll_path, encoding="utf-8").read())
ptx = re.sub(r"//[^\n]*", "", open(ptx_path, encoding="utf-8").read())

names = [
    f"cvt_{a}_{b}"
    for a, b in [(i, f) for i in ("i128", "u128") for f in ("f64", "f32", "f16")]
    + [(f, i) for f in ("f64", "f32", "f16") for i in ("i128", "u128")]
]
for name in names:
    match = re.search(
        r"^define [^\n]*@wide_int_float_casts__" + name + r"\(.*?^\}",
        ll,
        flags=re.M | re.S,
    )
    if match is None:
        raise SystemExit(f"error: no definition of {name} in {ll_path}")
    body = match.group(0)
    wide = re.findall(
        r"(?:sitofp|uitofp) i128 |(?:fptosi|fptoui) [^\n]* to i128\b|fpto[su]i_sat[_.]i128",
        body,
    )
    if wide:
        raise SystemExit(f"error: {name} leaves a 128-bit conversion to the backend: {wide}")
    calls = set(re.findall(r"\bcall [^\n]*?@([\w.$]+)\(", body))
    if calls - {"llvm.ctlz.i64", "llvm_ctlz_i64"}:
        raise SystemExit(f"error: {name} calls {sorted(calls)}; expected only llvm.ctlz.i64")
    print(f"{name}: expanded inline PASS")

externs = re.findall(r"\.extern\s+\.func[^\n]*", ptx)
if externs:
    raise SystemExit(f"error: PTX declares external functions: {externs}")
print("PTX declares no external function: PASS")
print("wide_int_float_casts code shape: PASS")
VERIFY_PY
