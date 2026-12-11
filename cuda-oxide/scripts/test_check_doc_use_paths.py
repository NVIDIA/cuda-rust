#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parser tests for check-doc-use-paths.py. Needs only python3.

Run: python3 scripts/test_check_doc_use_paths.py
"""
import importlib.util
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "check_doc_use_paths", Path(__file__).with_name("check-doc-use-paths.py")
)
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def page(code):
    return f"# Title\n\n```rust\n{code}```\n"


class ImportParsing(unittest.TestCase):
    def test_line_comment_inside_a_multi_line_group(self):
        text = page("use cuda_core::{ // note; more\n    LaunchConfig,\n};\n")
        self.assertEqual(guard.imports(text), [(4, "cuda_core::LaunchConfig")])

    def test_block_comments_nest_and_hide_imports(self):
        text = page(
            "/* outer /* inner */ use cuda_core::Gone; */\n"
            "// use cuda_core::AlsoGone;\n"
            "use cuda_host::{/* a, b; */ cuda_module, launch};\n"
        )
        self.assertEqual(
            guard.imports(text),
            [(6, "cuda_host::cuda_module"), (6, "cuda_host::launch")],
        )

    def test_comment_markers_inside_literals_are_text(self):
        # Misreading any literal here either opens a comment that swallows the
        # last import or a string that exposes the commented-out one.
        text = page(
            "let raw = r#\"a \" /* b\"#;\n"
            "let c = '\"';\n"
            "/*\n"
            "use cuda_core::Gone;\n"
            "*/\n"
            "fn f<'a>() {} /*\n"
            "use cuda_core::AlsoGone;\n"
            "*/ const C: char = 'x';\n"
            'let glob = "src/*.rs";\n'
            "use cuda_device::kernel;\n"
        )
        self.assertEqual(guard.imports(text), [(13, "cuda_device::kernel")])

    def test_groups_self_and_aliases_expand(self):
        text = page("pub(crate) use cuda_core::{self as core, memory::{A, b as c}};\n")
        self.assertEqual(
            [path for _, path in guard.imports(text)],
            ["cuda_core", "cuda_core::memory::A", "cuda_core::memory::b"],
        )

    def test_only_cuda_oxide_markdown_is_in_scope(self):
        self.assertTrue(guard.in_scope("cuda-oxide/cuda-oxide-book/index.md"))
        self.assertFalse(guard.in_scope("README.md"))
        self.assertFalse(guard.in_scope("docs/index.md"))
        self.assertFalse(guard.in_scope("cuda-core/README.md"))
        self.assertFalse(guard.in_scope("cuda-oxide/scripts/check-doc-use-paths.py"))


if __name__ == "__main__":
    unittest.main()
