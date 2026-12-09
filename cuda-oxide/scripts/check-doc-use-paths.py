#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile every `use` of the cuda-oxide and shared host crates in cuda-oxide's markdown.

Readers copy imports from the book and READMEs, but no build reads a fenced
block in a markdown page. This collects each `use cuda_device|cuda_host|
cuda_core|cuda_async|cuda_bindings::...` statement from ```rust fences in
tracked markdown under cuda-oxide/, compiles each path in its own module of a
throwaway crate, and reports every path that does not resolve with the page
and line it came from.

Comments are removed before a statement is read, so a comment inside a
multi-line brace group, or one holding a `;`, does not change the path, and a
commented-out import is not checked. Only import paths are checked: call
sites, items from other crates, and paths mentioned in prose are not.

Markdown outside cuda-oxide/ is out of scope: this runs in the examples-compile
job, whose path filter does not trigger on edits there. Needs the SIMT
toolchain and a CUDA toolkit (CUDA_TOOLKIT_PATH or CUDA_HOME), because
cuda-core builds cuda-bindings. test_check_doc_use_paths.py covers the parser.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCOPE = "cuda-oxide/"
CRATES = ("cuda_device", "cuda_host", "cuda_core", "cuda_async", "cuda_bindings")
FENCE = re.compile(r"^```rust[^\n]*\n(.*?)^```", re.S | re.M)
USE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?use[ \t]+((?:%s)\b[^;]*);" % "|".join(CRATES), re.M
)
IDENT = re.compile(r"[A-Za-z0-9_]")
RAW_STRING = re.compile(r"b?r(#*)\"")


def in_scope(page):
    return page.startswith(SCOPE) and page.endswith(".md")


def markdown_pages():
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", SCOPE],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    return [page for page in tracked if in_scope(page)]


def strip_comments(code):
    """Blank out Rust comments, keeping every newline and every other offset.

    Line comments and nested block comments become spaces. String, raw string
    and char literals are copied unchanged, so `"https://"` or `"/*"` in a
    block cannot start a comment.
    """
    out, i, n = [], 0, len(code)

    def blank(text):
        return re.sub(r"[^\n]", " ", text)

    while i < n:
        if code.startswith("//", i):
            end = code.find("\n", i)
            end = n if end < 0 else end
            out.append(blank(code[i:end]))
            i = end
        elif code.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if code.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif code.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append(blank(code[i:j]))
            i = j
        elif (raw := RAW_STRING.match(code, i)) and not (i and IDENT.match(code[i - 1])):
            close = code.find('"' + raw.group(1), raw.end())
            end = n if close < 0 else close + 1 + len(raw.group(1))
            out.append(code[i:end])
            i = end
        elif code[i] == '"':
            j = i + 1
            while j < n and code[j] != '"':
                j += 2 if code[j] == "\\" else 1
            out.append(code[i : j + 1])
            i = j + 1
        elif code[i] == "'" and (code.startswith("\\", i + 1) or code.startswith("'", i + 2)):
            # A char literal; a lone quote is a lifetime or a label.
            end = code.find("'", i + 3 if code[i + 1] == "\\" else i + 2)
            end = n if end < 0 else end + 1
            out.append(code[i:end])
            i = end
        else:
            out.append(code[i])
            i += 1
    return "".join(out)


def expand(path):
    """`a::{b, c::{d, e}, self} as x` -> [a::b, a::c::d, a::c::e, a]."""
    path = re.sub(r"\s+as\s+\w+", "", path)
    path = re.sub(r"\s+", "", path)
    match = re.fullmatch(r"(.*?)::\{(.*)\}", path)
    if not match:
        return [path]
    head, body = match.groups()
    parts, depth, current = [], 0, ""
    for ch in body:
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
            continue
        depth += ch == "{"
        depth -= ch == "}"
        current += ch
    parts.append(current)
    paths = []
    for part in filter(None, parts):
        paths += [head] if part == "self" else expand(f"{head}::{part}")
    return paths


def imports(text):
    """(line, path) for each crate path a page's ```rust fences import."""
    found = []
    for fence in FENCE.finditer(text):
        code = strip_comments(fence.group(1))
        for use in USE.finditer(code):
            line = text.count("\n", 0, fence.start(1) + use.start()) + 1
            found += [(line, path) for path in expand(use.group(1))]
    return found


def collect():
    """Map each distinct path to the first page:line that imports it."""
    found, pages = {}, set()
    for page in markdown_pages():
        for line, path in imports((ROOT / page).read_text(errors="replace")):
            pages.add(page)
            found.setdefault(path, f"{page}:{line}")
    return found, pages


def write_probe(crate, paths):
    deps = {
        "cuda-device": "cuda-oxide/crates/cuda-device",
        "cuda-host": "cuda-oxide/crates/cuda-host",
        "cuda-core": "cuda-core",
        "cuda-async": "cuda-async",
        "cuda-bindings": "cuda-bindings",
    }
    manifest = [
        '[package]\nname = "doc-use-paths"\nversion = "0.0.0"\nedition = "2024"\n\n'
        "[workspace]\n\n[dependencies]"
    ]
    for name, rel in deps.items():
        features = ', features = ["async"]' if name == "cuda-host" else ""
        manifest.append(f'{name} = {{ path = "{(ROOT / rel).as_posix()}"{features} }}')
    (crate / "Cargo.toml").write_text("\n".join(manifest) + "\n")
    # The probe declares its own [workspace], so it must carry the SIMT pin,
    # and resolves from the SIMT lock rather than from crates.io as of today.
    shutil.copy(ROOT / "cuda-oxide" / "rust-toolchain.toml", crate / "rust-toolchain.toml")
    shutil.copy(ROOT / "cuda-oxide" / "Cargo.lock", crate / "Cargo.lock")
    (crate / "src").mkdir()
    lines = ["#![allow(unused_imports)]"]
    lines += [f"mod p{i} {{ use {path}; }}" for i, path in enumerate(paths)]
    (crate / "src" / "lib.rs").write_text("\n".join(lines) + "\n")


def main():
    if shutil.which("cargo") is None:
        print("error: cargo is required to compile the imports in markdown", file=sys.stderr)
        print("       refusing to report success from a check that cannot run", file=sys.stderr)
        return 1
    found, pages = collect()
    # A rotted fence or `use` pattern would otherwise read as clean docs.
    if len(pages) < 20 or len(found) < 80:
        print(
            f"parse self-test failed: {len(found)} import paths from {len(pages)} pages",
            file=sys.stderr,
        )
        return 1
    paths = sorted(found)
    with tempfile.TemporaryDirectory(prefix="doc-use-paths-") as tmp:
        crate = Path(tmp)
        write_probe(crate, paths)
        # cuda-device, cuda-host and cuda-macros use #![feature] on the stable pin.
        env = dict(os.environ, RUSTC_BOOTSTRAP="1")
        env.setdefault("CARGO_TARGET_DIR", str(crate / "target"))
        result = subprocess.run(
            ["cargo", "check", "--quiet", "--message-format=json"],
            cwd=crate,
            env=env,
            capture_output=True,
            text=True,
        )
    failures = []
    for line in result.stdout.splitlines():
        message = json.loads(line) if line.startswith("{") else {}
        diagnostic = message.get("message") or {}
        if message.get("reason") != "compiler-message" or diagnostic.get("level") != "error":
            continue
        spans = [s for s in diagnostic.get("spans", []) if s.get("file_name") == "src/lib.rs"]
        if not spans:
            continue
        path = paths[spans[0]["line_start"] - 2]
        failures.append(f"{found[path]}: `use {path};` does not resolve: {diagnostic['message']}")
    if failures:
        print("error: imports in markdown that do not compile:", file=sys.stderr)
        for failure in sorted(set(failures)):
            print(f"  {failure}", file=sys.stderr)
        return 1
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
        print("error: the probe crate failed to build for a reason other than an import", file=sys.stderr)
        return 1
    print(f"OK: all {len(paths)} cuda_* import paths in markdown resolve ({len(pages)} pages import them).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
