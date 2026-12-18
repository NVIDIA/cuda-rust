/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Builds the static test tile library (`test_lib.tilelib`) from the sources
//! in `gpu/tilelib/`, for the GPU tests that link it.
//!
//! `nvcc` and `tileiras` come from the toolkit. The public toolkit has no
//! `cuda-tile-translate`: `CUTILE_TILE_TRANSLATE` names the executable, and
//! without it the one next to `tileiras` is used. `cargo build --release -p
//! cuda-tile-rs` builds one (see that crate's README).

#![allow(dead_code)]

use crate::common::supports_tile_ir as supports;
use cutile_ir::requirements::Feature;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Runs a toolkit tool and panics with its output when it fails.
pub fn run(tool: &Path, args: &[&std::ffi::OsStr]) {
    let output = Command::new(tool)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {tool:?}: {e}"));
    assert!(
        output.status.success(),
        "{tool:?} {args:?} failed:\n{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The sources of the test library.
pub fn tilelib_sources() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/gpu/tilelib")
}

/// The `cuda-tile-translate` that assembles the library's `.mlir` sources:
/// `CUTILE_TILE_TRANSLATE` when it is set, otherwise the one next to
/// `tileiras` in `bin`, if there is one.
pub fn tile_translate(bin: &Path) -> Option<PathBuf> {
    match std::env::var_os("CUTILE_TILE_TRANSLATE").filter(|path| !path.is_empty()) {
        Some(path) => {
            let path = PathBuf::from(path);
            assert!(
                path.is_file(),
                "CUTILE_TILE_TRANSLATE names {path:?}, which is not a file"
            );
            Some(path)
        }
        None => Some(bin.join("cuda-tile-translate")).filter(|path| path.is_file()),
    }
}

/// Builds `test_lib.tilelib` for the device's architecture into `dir`, with
/// the SIMT implementation in `simt_source`. `translate` assembles the
/// `.mlir` sources; `nvcc` and `tileiras` are taken from `bin`. Intermediate
/// files go to a per-process directory, and the library is renamed into
/// place, so concurrent test processes never see a partial file.
pub fn build_test_tilelib(translate: &Path, bin: &Path, sm: &str, simt_source: &Path, dir: &Path) {
    let src = tilelib_sources();
    let work = dir.join(format!("build-{}", std::process::id()));
    std::fs::create_dir_all(&work).expect("create the test tile-library directory");
    for name in ["interface", "implementation"] {
        run(
            translate,
            &[
                src.join(format!("{name}.mlir")).as_os_str(),
                "--mlir-to-cudatilebc".as_ref(),
                "--preview=simt".as_ref(),
                "--bytecode-version=13.5".as_ref(),
                "-o".as_ref(),
                work.join(format!("{name}.tilebc")).as_os_str(),
            ],
        );
    }
    let arch = sm.trim_start_matches("sm_");
    let fatbin = work.join("test_lib.fatbin");
    run(
        &bin.join("nvcc"),
        &[
            "-O3".as_ref(),
            "-rdc=true".as_ref(),
            "-fatbin".as_ref(),
            "-gencode".as_ref(),
            format!("arch=compute_{arch},code=lto_{arch}").as_ref(),
            simt_source.as_os_str(),
            "-o".as_ref(),
            fatbin.as_os_str(),
        ],
    );
    let library = work.join("test_lib.tilelib");
    run(
        &bin.join("tileiras"),
        &[
            "--preview-create-tile-lib".as_ref(),
            format!(
                "--preview-interface={}",
                work.join("interface.tilebc").display()
            )
            .as_ref(),
            format!(
                "--preview-implementation={}",
                work.join("implementation.tilebc").display()
            )
            .as_ref(),
            format!("--preview-implementation={}", fatbin.display()).as_ref(),
            "-o".as_ref(),
            library.as_os_str(),
        ],
    );
    std::fs::rename(&library, dir.join("test_lib.tilelib")).expect("publish test_lib.tilelib");
    std::fs::remove_dir_all(&work).ok();
}

/// A skipped test passes, and the harness reports it as passed. The CUDA 13.5
/// GPU job sets `CUTILE_REQUIRE_TILELIB=1`: there these tests must run, so a
/// skip fails them instead.
pub fn skip_tilelib(reason: &str) -> bool {
    if std::env::var("CUTILE_REQUIRE_TILELIB").as_deref() == Ok("1") {
        panic!("CUTILE_REQUIRE_TILELIB=1 but the tile library tests cannot run: {reason}");
    }
    eprintln!("SKIP static tile library: {reason}");
    false
}

/// Builds `test_lib.tilelib` for device 0 into a per-architecture directory
/// of the test target directory. Returns the `cuda-tile-translate` used and
/// the library, or `None` (skip) without Tile IR 13.5 foreign-call support,
/// without `nvcc` next to `tileiras`, or without `cuda-tile-translate` (see
/// [`tile_translate`]); a tool that is present but fails is a test failure.
/// With `CUTILE_REQUIRE_TILELIB=1` a skip is a failure too (see
/// [`skip_tilelib`]).
pub fn build_device_tilelib() -> Option<(PathBuf, PathBuf)> {
    if !supports(&[Feature::ForeignCall]) {
        skip_tilelib("the selected toolkit has no Tile IR 13.5 foreign-call support");
        return None;
    }
    let tileiras = cutile_compiler::cuda_tile_runtime_utils::tileiras_binary();
    let bin = tileiras.parent().map(PathBuf::from).unwrap_or_default();
    if !bin.join("nvcc").is_file() {
        skip_tilelib(&format!("no nvcc next to {tileiras:?}"));
        return None;
    }
    let Some(translate) = tile_translate(&bin) else {
        skip_tilelib(&format!(
            "no cuda-tile-translate: CUTILE_TILE_TRANSLATE is not set and none is next to \
             {tileiras:?}"
        ));
        return None;
    };
    let sm = cutile_compiler::cuda_tile_runtime_utils::get_gpu_name(0);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("cutile-test-tilelib")
        .join(&sm);
    build_test_tilelib(
        &translate,
        &bin,
        &sm,
        &tilelib_sources().join("test_lib.cu"),
        &dir,
    );
    Some((translate, dir.join("test_lib.tilelib")))
}
