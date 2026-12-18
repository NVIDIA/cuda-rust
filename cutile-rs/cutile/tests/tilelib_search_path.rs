/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! A foreign declaration that names its tile library
//! (`#[cutile::foreign(tilelib = "..")]`) links it without host
//! configuration: the JIT finds it in the directories of
//! `CUDA_RUST_TILELIB_PATH`. A configured library with the same file name
//! takes precedence over the search.
//!
//! The test sets `CUDA_RUST_TILELIB_PATH` in its own process, so it is a
//! test binary of its own with a single test. It needs a GPU and the static
//! test library (see `gpu/tilelib_build.rs`); it is skipped without them,
//! unless `CUTILE_REQUIRE_TILELIB=1`.

#[path = "common/mod.rs"]
#[allow(dead_code)]
mod common;

#[path = "gpu/tilelib_build.rs"]
mod tilelib_build;

use cutile::prelude::*;
use cutile::tile_kernel::TileLibrarySpec;
use std::path::{Path, PathBuf};

#[cutile::module]
mod kernels {
    use cutile::core::*;

    /// Implemented by the static test library, found by its file name.
    #[cutile::foreign(name = "add_one", tilelib = "test_lib.tilelib")]
    pub unsafe fn add_one(#[inout] x: Tile<f32, { [32] }>) -> Tile<f32, { [32] }>;

    /// A second function of the same library: a kernel that calls both
    /// links the library once.
    #[cutile::foreign(name = "add_n", tilelib = "test_lib.tilelib")]
    pub unsafe fn add_n<const N: i32>(#[inout] x: Tile<f32, { [32] }>) -> Tile<f32, { [32] }>;

    /// The same library under another file name (a symbolic link to it):
    /// linked once too, since libraries are de-duplicated by canonical path.
    #[cutile::foreign(name = "add_n", tilelib = "alias_lib.tilelib")]
    pub unsafe fn add_n_alias<const N: i32>(#[inout] x: Tile<f32, { [32] }>)
        -> Tile<f32, { [32] }>;

    /// A library that is in no directory.
    #[cutile::foreign(name = "add_one", tilelib = "missing_lib.tilelib")]
    pub unsafe fn add_one_missing(#[inout] x: Tile<f32, { [32] }>) -> Tile<f32, { [32] }>;

    // One kernel per case, so that no case reuses another's compiled kernel.

    #[cutile::entry()]
    fn searched_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = x.load();
        x.store(unsafe { add_one(t) });
    }

    #[cutile::entry()]
    fn decoy_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = x.load();
        x.store(unsafe { add_one(t) });
    }

    #[cutile::entry()]
    fn configured_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = x.load();
        x.store(unsafe { add_one(t) });
    }

    /// Two foreign functions of one library: adds 1, then 2.
    #[cutile::entry()]
    fn two_calls_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = unsafe { add_one(x.load()) };
        x.store(unsafe { add_n::<2>(t) });
    }

    /// The same, launched only against the decoy, to read the `tileiras`
    /// command line from the error.
    #[cutile::entry()]
    fn decoy_two_calls_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = unsafe { add_one(x.load()) };
        x.store(unsafe { add_n::<2>(t) });
    }

    /// One function through each name of the library.
    #[cutile::entry()]
    fn alias_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = unsafe { add_one(x.load()) };
        x.store(unsafe { add_n_alias::<2>(t) });
    }

    #[cutile::entry()]
    fn missing_kernel(x: &mut Tensor<f32, { [32] }>) {
        let t = x.load();
        x.store(unsafe { add_one_missing(t) });
    }
}

const SEARCH_PATH: &str = "CUDA_RUST_TILELIB_PATH";

fn input() -> Result<Partition<Tensor<f32>>, Error> {
    let host: Vec<f32> = (0..32).map(|i| i as f32).collect();
    Ok(api::copy_host_vec_to_device(&Arc::new(host))
        .sync()?
        .partition([32]))
}

fn output(x: Partition<Tensor<f32>>) -> Result<Vec<f32>, Error> {
    Ok(x.unpartition().to_host_vec().sync()?)
}

fn plus_one() -> Vec<f32> {
    plus(1.0)
}

fn plus(n: f32) -> Vec<f32> {
    (0..32).map(|i| i as f32 + n).collect()
}

/// The libraries `entry` links when the search path is as set now.
fn linked_libraries(entry: &str) -> Vec<PathBuf> {
    let gpu_name = cutile_compiler::cuda_tile_runtime_utils::get_gpu_name(0);
    let artifacts =
        cutile::compile_api::KernelCompiler::new(kernels::__module_ast_self, "kernels", entry)
            .strides(&[("x", &[1])])
            .target(&gpu_name)
            .bytecode_version(cutile_ir::bytecode::BytecodeVersion::V13_5)
            .compile()
            .expect("compilation failed");
    cutile_compiler::tile_library::link_tile_libraries(artifacts.module(), &[])
        .expect("libraries found")
        .into_iter()
        .map(|library| library.path)
        .collect()
}

/// The `-l` arguments of the `tileiras` command line that a failed launch
/// reports.
fn tileiras_libraries(message: &str) -> Vec<String> {
    let command = message
        .split("command: ")
        .nth(1)
        .unwrap_or_else(|| panic!("no tileiras command in: {message}"));
    let command = command.split("\\n").next().unwrap_or(command);
    let mut args = command.split_whitespace();
    let mut libraries = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "-l" {
            libraries.push(args.next().expect("a path after -l").to_string());
        }
    }
    libraries
}

/// `dirs` joined in the platform's `PATH` syntax, with empty entries
/// between, which the search skips.
fn search_path(dirs: &[&Path]) -> String {
    let separator = if cfg!(windows) { ";" } else { ":" };
    let mut value = String::from(separator);
    for dir in dirs {
        value.push_str(&dir.to_string_lossy());
        value.push_str(separator);
        value.push_str(separator);
    }
    value
}

fn set_search_path(dirs: &[&Path]) {
    // The only test in this binary, so no other thread reads the
    // environment while it changes.
    std::env::set_var(SEARCH_PATH, search_path(dirs));
}

fn directory(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(&dir).expect("create a test directory");
    dir
}

#[test]
fn declared_tile_libraries_are_found_in_the_search_path() -> Result<(), Error> {
    let Some((_, library)) = tilelib_build::build_device_tilelib() else {
        return Ok(());
    };
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cutile-tilelib-search-path-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let empty = directory(&root, "empty");
    let found = directory(&root, "found");
    std::fs::copy(&library, found.join("test_lib.tilelib")).expect("copy the test library");
    // A file with the library's name that is not a tile library: linking it
    // fails.
    let decoy = directory(&root, "decoy");
    std::fs::write(decoy.join("test_lib.tilelib"), b"not a tile library")
        .expect("write the decoy library");

    // Found in the second directory, without any configured library.
    set_search_path(&[&empty, &found]);
    let (x,) = kernels::searched_kernel(input()?).sync()?;
    assert_eq!(output(x)?, plus_one());

    // The first directory that holds the file wins: here the decoy, which
    // `tileiras` rejects.
    set_search_path(&[&decoy, &found]);
    let error = kernels::decoy_kernel(input()?)
        .sync()
        .map(|_| ())
        .expect_err("the decoy library is linked, and rejected");
    let message = format!("{error:?}");
    let decoy_library = std::fs::canonicalize(decoy.join("test_lib.tilelib")).unwrap();
    assert!(
        message.contains(&decoy_library.display().to_string()),
        "the decoy is linked: {message}"
    );

    // A configured library with the declared file name is used instead of
    // the search, which would find the decoy.
    let (x,) = kernels::configured_kernel(input()?)
        .add_tile_libraries([TileLibrarySpec::new(&library)])
        .sync()?;
    assert_eq!(output(x)?, plus_one());

    // Two foreign functions of one library: the library is linked once, and
    // both calls run.
    set_search_path(&[&empty, &found]);
    let canonical = std::fs::canonicalize(found.join("test_lib.tilelib")).unwrap();
    assert_eq!(
        linked_libraries("two_calls_kernel"),
        std::slice::from_ref(&canonical)
    );
    let (x,) = kernels::two_calls_kernel(input()?).sync()?;
    assert_eq!(output(x)?, plus(3.0));

    // The same against the decoy: the command line `tileiras` ran, which the
    // error reports, passes the library once.
    set_search_path(&[&decoy]);
    let error = kernels::decoy_two_calls_kernel(input()?)
        .sync()
        .map(|_| ())
        .expect_err("the decoy library is linked, and rejected");
    assert_eq!(
        tileiras_libraries(&format!("{error:?}")),
        [decoy_library.display().to_string()],
        "one `-l` for two calls into one library"
    );
    set_search_path(&[&empty, &found]);

    // Two names of one file are de-duplicated by canonical path.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            found.join("test_lib.tilelib"),
            found.join("alias_lib.tilelib"),
        )
        .expect("link the alias");
        assert_eq!(linked_libraries("alias_kernel"), [canonical]);
        let (x,) = kernels::alias_kernel(input()?).sync()?;
        assert_eq!(output(x)?, plus(3.0));
    }

    // A library in no directory fails before `tileiras` runs, and says where
    // it looked and how to supply it.
    set_search_path(&[&empty, &found]);
    let error = kernels::missing_kernel(input()?)
        .sync()
        .map(|_| ())
        .expect_err("the missing library fails the launch");
    let message = format!("{error:?}");
    for expected in [
        "`add_one`",
        "missing_lib.tilelib",
        SEARCH_PATH,
        &found.display().to_string(),
        "add_tile_libraries",
    ] {
        assert!(message.contains(expected), "{expected}: {message}");
    }

    std::env::remove_var(SEARCH_PATH);
    let _ = std::fs::remove_dir_all(&root);
    Ok(())
}
