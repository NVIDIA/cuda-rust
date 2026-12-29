#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Check the entry-normalization contract separately from the numerical oracle.
# Correct GPU results alone do not establish static placement of scratch storage.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ir="${root}/nvvm_entry_allocas.ll"
test -s "${ir}"

# This example has only fixed slots (across both `branch_scratch` and `core_zip`).
# Entry placement is also checkable in a headless compile-only lane, before its
# host runner can produce linked PTX.
python3 - "${ir}" <<'CHECK_IR'
import re
import sys
from pathlib import Path

function = None
block = None
slots = 0
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith("define "):
        function = line
        block = None
    elif line == "}":
        function = None
    elif function and re.fullmatch(r"[A-Za-z0-9_.$]+:", line):
        block = line[:-1]
    elif function and " = alloca " in line:
        slots += 1
        if block != "entry":
            sys.exit(f"error: fixed scratch outside true entry block ({block}): {line.strip()}")
if slots == 0:
    sys.exit("error: example no longer exercises fixed scratch allocations")
CHECK_IR

# The runtime runner writes the split compiler's PTX. It includes a trailing
# NUL, hence grep's -a flag. Compile-only lanes have just the LLVM IR above.
ptx="${root}/nvvm_entry_allocas.ptx"
if [[ -s "${ptx}" ]]; then
    if grep -aEq '(^|[[:space:]])(alloca|stacksave|stackrestore)\.' "${ptx}"; then
        echo "error: fixed scratch introduced dynamic stack instructions in ${ptx}" >&2
        exit 1
    fi
    python3 - "${ptx}" <<'CHECK_PTX'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_bytes().decode("utf-8", errors="ignore")
text = re.sub(
    r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/',
    lambda m: m[1] or " ",
    text,
)
branch = re.search(r"\.visible\s+\.entry\s+branch_scratch\b[^;{]*\{", text)
if not branch:
    sys.exit("error: missing branch_scratch entry in nvvm_entry_allocas.ptx")
consume_call = re.compile(
    r"call(?:\.uni)?\s+(?:\([^()]*\)\s*,\s*)?"
    r"[\w.$]*nvvm_entry_allocas__consume[\w.$]*\s*,\s*"
    r"\(\s*[\w.$]+\s*,\s*(?P<argument>[\w.$]+)\s*\)\s*;"
)
tokens = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|(?P<scope>[{}])"
    r"|\bst\.param(?:::func)?\.(?P<encoding>[\w.]+)\s+"
    r"\[\s*(?P<slot>[\w.$]+)(?P<offset>[^\]]*)\]\s*,[^;]+;"
    r"|(?P<call>\bcall(?:\.uni)?\s+[^;]+;)"
)


def check_argument_stores(argument, stores):
    """Require exact, non-overlapping byte coverage of [0, 16) for `argument`."""
    ranges = []
    for store in stores:
        if store["slot"] != argument:
            continue
        kind = re.fullmatch(r"(?:v([248])\.)?[bsuf](8|16|32|64|128)", store["encoding"])
        offset = re.sub(r"\s+", "", store["offset"])
        if not kind or (offset and not re.fullmatch(r"[+-](?:\d+|0[xX][\da-fA-F]+)", offset)):
            sys.exit(
                f"error: unsupported parameter store for consume argument {argument}: {store[0]}"
            )
        start = int(offset or "0", 16 if "x" in offset.lower() else 10)
        width = int(kind[1] or 1) * int(kind[2]) // 8
        ranges.append((start, start + width))
    written = sorted(byte for start, end in ranges for byte in range(start, end))
    if written != list(range(16)):
        sys.exit(
            f"error: consume argument {argument} needs non-overlapping store coverage "
            f"of bytes [0, 16), got byte ranges {sorted(ranges)}"
        )


# Keep stores within their PTX call scope. Declarations and other instructions
# can appear between the argument writes and the call.
scopes = [[]]
found_consume = False
for token in tokens.finditer(text, branch.end()):
    if token["scope"] == "{":
        scopes.append([])
    elif token["scope"] == "}":
        scopes.pop()
        if not scopes:
            break
    elif token["slot"] is not None:
        scopes[-1].append(token)
    elif token["call"] is not None:
        call = consume_call.fullmatch(token["call"])
        if call:
            check_argument_stores(call["argument"], scopes[-1])
            found_consume = True
        scopes[-1].clear()
if scopes:
    sys.exit("error: unterminated branch_scratch entry in nvvm_entry_allocas.ptx")
if not found_consume:
    sys.exit("error: missing aggregate consume call in branch_scratch")

match = re.search(r"\.visible \.entry core_zip\b.*?\n\}", text, re.DOTALL)
if not match:
    sys.exit("error: missing core_zip entry in nvvm_entry_allocas.ptx")
body = match.group(0)
if re.search(r"\bcall(\.uni)?\b", body):
    sys.exit("error: core_zip still contains an uninlined call (#1687)")
if ".local" in body:
    sys.exit("error: core_zip still allocates a .local stack frame (#1687)")
CHECK_PTX
fi

echo "nvvm_entry_allocas code shape: PASS"
