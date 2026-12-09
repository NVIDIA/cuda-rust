/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared CUDA Toolkit discovery for compiler executables, libraries, and libdevice.
//!
//! These helpers return candidate paths in discovery order. They do not require
//! the CUDA Toolkit, a driver, or a GPU to be present.

use std::{
    cmp::Ordering,
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
};

/// Environment variables probed first for explicit CUDA Toolkit roots, in priority order.
/// Checked before versioned `CUDA_PATH_V*` variables and platform default roots.
const ROOT_ENV_VARS: &[&str] = &["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"];

/// Parent directory under which the Windows CUDA installer places versioned `vX.Y` toolkits.
/// Subdirectories are scanned and ordered numerically from newest to oldest.
const WINDOWS_CUDA_DEFAULT_ROOT: &str = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA";

/// Standard Unix CUDA Toolkit installation prefixes probed after explicit environment roots.
/// Ordered to match upstream Linux packaging conventions.
const LINUX_CUDA_DEFAULT_ROOTS: &[&str] = &["/usr/local/cuda", "/opt/cuda"];

/// Filename prefix for versioned Windows libNVVM runtime DLLs (`nvvm64_<ver>.dll`).
/// Matched case-insensitively and sorted numerically from newest to oldest.
const LIBNVVM_WINDOWS_PREFIX: &str = "nvvm64_";

/// Filename prefix for versioned Windows nvJitLink runtime DLLs (`nvJitLink_<ver>.dll`).
/// Matched case-insensitively and sorted numerically from newest to oldest.
const NVJITLINK_WINDOWS_PREFIX: &str = "nvJitLink_";

/// Candidate paths to the libNVVM dynamic library for `target`.
///
/// Probes explicit and default CUDA Toolkit roots first, and on Windows also
/// scans absolute `PATH` directories for versioned `nvvm64_*.dll` files.
pub fn libnvvm_dll_candidates(target: &str) -> Vec<PathBuf> {
    libnvvm_dll_candidates_from_roots(root_candidates(DefaultRoots::for_target(target)), target)
}

/// Candidate paths to the nvJitLink dynamic library for `target`.
///
/// Probes explicit and default CUDA Toolkit roots first, and on Windows also
/// scans absolute `PATH` directories for versioned `nvJitLink_*.dll` files.
pub fn nvjitlink_dll_candidates(target: &str) -> Vec<PathBuf> {
    nvjitlink_dll_candidates_from_roots(root_candidates(DefaultRoots::for_target(target)), target)
}

/// Candidate paths to CUDA `libdevice.10.bc` bitcode for `target`.
///
/// Resolves `<root>/nvvm/libdevice/libdevice.10.bc` across the platform's
/// explicit and default CUDA Toolkit roots in discovery order.
pub fn libdevice_candidates(target: &str) -> Vec<PathBuf> {
    libdevice_candidates_from_roots(root_candidates(DefaultRoots::for_target(target)))
}

/// Candidate paths to a CUDA Toolkit executable (such as `nvcc` or `ptxas`) for `target`.
///
/// Searches `PATH` directories first (excluding empty or relative entries so the
/// current working directory cannot shadow an installed compiler), followed by
/// discovered CUDA Toolkit roots (`bin` and, on Windows, `bin/x64`), appending
/// `.exe` on Windows targets when `name` has no file extension.
pub fn toolkit_executable_candidates(name: &str, target: &str) -> Vec<PathBuf> {
    toolkit_executable_candidates_from_roots_and_path(
        name,
        root_candidates(DefaultRoots::for_target(target)),
        std::env::var_os("PATH").as_deref(),
        target,
    )
}

/// Platform family selector controlling how default CUDA Toolkit roots are enumerated.
/// Derived from the target triple so Linux and Windows rules can be unit-tested anywhere.
#[derive(Clone, Copy)]
enum DefaultRoots {
    /// Unix discovery rules (`ROOT_ENV_VARS` followed by `/usr/local/cuda` and `/opt/cuda`).
    Linux,
    /// Windows discovery rules (`ROOT_ENV_VARS`, `CUDA_PATH_V*`, and `Program Files` `vX.Y`).
    Windows,
}

impl DefaultRoots {
    /// Selects the platform root-discovery rule matching `target`.
    /// Any target triple containing `"windows"` uses Windows toolkit conventions.
    fn for_target(target: &str) -> Self {
        if is_windows_target(target) {
            Self::Windows
        } else {
            Self::Linux
        }
    }
}

/// Enumerates candidate CUDA Toolkit root directories from the ambient process environment.
/// Delegates to [`root_candidates_from_env`] with `std::env::vars_os()`.
fn root_candidates(defaults: DefaultRoots) -> Vec<PathBuf> {
    root_candidates_from_env(std::env::vars_os(), defaults)
}

/// Enumerates candidate CUDA Toolkit root directories from an injected `(key, value)` environment.
/// Preserves explicit override precedence before versioned and default install locations.
fn root_candidates_from_env<I>(env: I, defaults: DefaultRoots) -> Vec<PathBuf>
where
    I: IntoIterator<Item = (OsString, OsString)>,
{
    let entries = env
        .into_iter()
        .filter_map(|(key, value)| key.into_string().ok().map(|key| (key, value)))
        .collect::<Vec<_>>();
    if matches!(defaults, DefaultRoots::Linux) {
        // Match upstream std::env::var semantics, including empty and repeated roots.
        return ROOT_ENV_VARS
            .iter()
            .filter_map(|key| env_value(&entries, key))
            .filter_map(|value| value.to_str())
            .map(PathBuf::from)
            .chain(LINUX_CUDA_DEFAULT_ROOTS.iter().map(PathBuf::from))
            .collect();
    }
    let mut roots = Vec::new();

    for key in ROOT_ENV_VARS {
        if let Some(value) = env_value(&entries, key) {
            push_if_not_empty(&mut roots, value);
        }
    }

    let mut versioned = entries
        .iter()
        .filter(|(key, value)| key.starts_with("CUDA_PATH_V") && !value.is_empty())
        .collect::<Vec<_>>();
    versioned.sort_by(|(left_key, _), (right_key, _)| {
        compare_cuda_path_version_vars(right_key, left_key).then_with(|| left_key.cmp(right_key))
    });
    for (_, value) in versioned {
        push_if_not_empty(&mut roots, value);
    }

    roots.extend(windows_default_roots());

    dedup(roots)
}

/// Looks up `key` in an environment snapshot, returning its raw `OsStr` value if present.
/// Performs an exact key match matching `std::env::var_os` lookup semantics.
fn env_value<'a>(entries: &'a [(String, OsString)], key: &str) -> Option<&'a OsStr> {
    entries
        .iter()
        .find_map(|(entry_key, value)| (entry_key == key).then_some(value.as_os_str()))
}

/// Appends `value` as a `PathBuf` onto `roots` when `value` is non-empty.
/// Prevents unset-or-blank environment overrides from producing relative `.` paths.
fn push_if_not_empty(roots: &mut Vec<PathBuf>, value: &OsStr) {
    if !value.is_empty() {
        roots.push(PathBuf::from(value));
    }
}

/// Discovers versioned CUDA Toolkit directories under the standard Windows `Program Files` prefix.
/// Returns an empty list on non-Windows hosts or when the directory does not exist.
fn windows_default_roots() -> Vec<PathBuf> {
    let base = PathBuf::from(WINDOWS_CUDA_DEFAULT_ROOT);
    versioned_cuda_roots(&base)
}

/// Scans `base` for `vX.Y` subdirectories and sorts them from highest to lowest CUDA version.
/// Non-directories and folders whose names do not start with `v`/`V` + digits are ignored.
fn versioned_cuda_roots(base: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(base) else {
        return Vec::new();
    };
    let mut roots = entries
        .flatten()
        .filter_map(|entry| {
            if !entry.file_type().ok()?.is_dir() {
                return None;
            }
            let path = entry.path();
            let name = path.file_name()?.to_str()?;
            let version = cuda_version_parts(name)?;
            Some((version, name.to_ascii_lowercase(), path))
        })
        .collect::<Vec<_>>();
    roots.sort_by(
        |(left_version, left_name, left_path), (right_version, right_name, right_path)| {
            right_version
                .cmp(left_version)
                .then_with(|| left_name.cmp(right_name))
                .then_with(|| left_path.cmp(right_path))
        },
    );
    roots.into_iter().map(|(_, _, path)| path).collect()
}

/// Collects versioned Windows DLL paths matching `file_prefix` from toolkit roots and `PATH`.
/// Toolkit root subdirectories precede `search_dirs`, with duplicates removed in order.
fn windows_runtime_library_candidates<F, D>(
    roots: &[PathBuf],
    search_dirs: &[PathBuf],
    file_prefix: &str,
    dir_for_root: F,
) -> Vec<PathBuf>
where
    F: Fn(&Path) -> D,
    D: IntoIterator<Item = PathBuf>,
{
    let mut candidates = Vec::new();
    for root in roots {
        for dir in dir_for_root(root) {
            candidates.extend(versioned_windows_dlls(&dir, file_prefix));
        }
    }
    for dir in search_dirs {
        candidates.extend(versioned_windows_dlls(dir, file_prefix));
    }
    dedup(candidates)
}

/// Reads absolute directories from the ambient `PATH` for Windows runtime searches.
/// Excludes empty and relative entries so the working directory is never searched.
fn windows_runtime_search_dirs() -> Vec<PathBuf> {
    windows_path_dirs(std::env::var_os("PATH").as_deref())
}

/// Splits `path` and retains unique absolute directories only.
/// Drops `.`, empty segments, and relative paths to prevent working-directory hijacking.
fn windows_path_dirs(path: Option<&OsStr>) -> Vec<PathBuf> {
    dedup(
        path.into_iter()
            .flat_map(std::env::split_paths)
            .filter(|dir| dir.is_absolute())
            .collect(),
    )
}

/// Scans `directory` for files matching `<file_prefix><version>.dll` and sorts newest-first.
/// Comparison is ASCII case-insensitive on prefix/extension and numeric on version components.
fn versioned_windows_dlls(directory: &Path, file_prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut files = entries
        .flatten()
        .filter_map(|entry| {
            if !entry.file_type().ok()?.is_file() {
                return None;
            }
            let path = entry.path();
            let name = path.file_name()?.to_str()?;
            let version = windows_dll_version(name, file_prefix)?;
            Some((version, name.to_ascii_lowercase(), path))
        })
        .collect::<Vec<_>>();
    files.sort_by(
        |(left_version, left_name, left_path), (right_version, right_name, right_path)| {
            right_version
                .cmp(left_version)
                .then_with(|| left_name.cmp(right_name))
                .then_with(|| left_path.cmp(right_path))
        },
    );
    files.into_iter().map(|(_, _, path)| path).collect()
}

/// Compares two `CUDA_PATH_V*` variable names by their parsed numeric version components.
/// Ensures `CUDA_PATH_V13_10` sorts ahead of `CUDA_PATH_V13_9`.
fn compare_cuda_path_version_vars(left: &str, right: &str) -> Ordering {
    numeric_version_parts(left).cmp(&numeric_version_parts(right))
}

/// Parses a `vX.Y` or `VX.Y` directory name into numeric version components.
/// Returns `None` if the prefix is missing or any dot-separated segment is non-numeric.
fn cuda_version_parts(value: &str) -> Option<Vec<u32>> {
    let version = value
        .strip_prefix('v')
        .or_else(|| value.strip_prefix('V'))?;
    let parts = version
        .split('.')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    (!parts.is_empty()).then_some(parts)
}

/// Extracts numeric version components from a `<file_prefix><ver>.dll` filename.
/// Rejects malformed suffixes, non-UTF-8 slices, or filenames without numeric version digits.
fn windows_dll_version(value: &str, file_prefix: &str) -> Option<Vec<u32>> {
    let prefix = value.get(..file_prefix.len())?;
    if !prefix.eq_ignore_ascii_case(file_prefix) {
        return None;
    }
    let version_with_suffix = value.get(file_prefix.len()..)?;
    let suffix_start = version_with_suffix.len().checked_sub(".dll".len())?;
    let version = version_with_suffix.get(..suffix_start)?;
    let suffix = version_with_suffix.get(suffix_start..)?;
    if !suffix.eq_ignore_ascii_case(".dll") {
        return None;
    }
    numeric_version_parts(version)
}

/// Extracts contiguous ASCII digit runs from `value` as `u32` components.
/// Returns `None` if `value` contains no digits or a component overflows `u32`.
fn numeric_version_parts(value: &str) -> Option<Vec<u32>> {
    let parts = value
        .split(|ch: char| !ch.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    (!parts.is_empty()).then_some(parts)
}

/// Returns `true` when `target` names a Windows target triple.
/// Used to select `.exe` suffixes, DLL naming, and Windows toolkit directory layouts.
fn is_windows_target(target: &str) -> bool {
    target.contains("windows")
}

/// Removes duplicate paths while preserving first-seen discovery priority order.
/// Keeps candidate lists deterministic across overlapping `PATH` and toolkit env vars.
fn dedup(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut deduped = Vec::new();
    for path in paths {
        if !deduped.contains(&path) {
            deduped.push(path);
        }
    }
    deduped
}

/// Builds candidate `libnvvm` library paths from pre-resolved toolkit `roots` for `target`.
/// Checks `nvvm/bin/x64` and `nvvm/bin` on Windows, or `nvvm/lib64/libnvvm.so` on Unix.
fn libnvvm_dll_candidates_from_roots(roots: Vec<PathBuf>, target: &str) -> Vec<PathBuf> {
    if is_windows_target(target) {
        windows_runtime_library_candidates(
            &roots,
            &windows_runtime_search_dirs(),
            LIBNVVM_WINDOWS_PREFIX,
            |root| {
                [
                    root.join("nvvm").join("bin").join("x64"),
                    root.join("nvvm").join("bin"),
                ]
            },
        )
    } else {
        roots
            .into_iter()
            .map(|root| root.join("nvvm").join("lib64").join("libnvvm.so"))
            .collect()
    }
}

/// Builds candidate `nvJitLink` library paths from pre-resolved toolkit `roots` for `target`.
/// Checks `bin/x64` and `bin` on Windows, or `lib64` and `lib` on Unix.
fn nvjitlink_dll_candidates_from_roots(roots: Vec<PathBuf>, target: &str) -> Vec<PathBuf> {
    if is_windows_target(target) {
        windows_runtime_library_candidates(
            &roots,
            &windows_runtime_search_dirs(),
            NVJITLINK_WINDOWS_PREFIX,
            |root| [root.join("bin").join("x64"), root.join("bin")],
        )
    } else {
        roots
            .into_iter()
            .flat_map(|root| ["lib64", "lib"].map(|dir| root.join(dir).join("libnvJitLink.so")))
            .collect()
    }
}

/// Builds candidate `libdevice.10.bc` paths under `<root>/nvvm/libdevice/` for each toolkit root.
/// The relative `nvvm/libdevice/libdevice.10.bc` layout is shared by Linux and Windows toolkits.
fn libdevice_candidates_from_roots(roots: Vec<PathBuf>) -> Vec<PathBuf> {
    roots
        .into_iter()
        .map(|root| root.join("nvvm").join("libdevice").join("libdevice.10.bc"))
        .collect()
}

/// Platform-appropriate filename for a CUDA Toolkit executable `name` on `target`.
/// Appends `.exe` on Windows targets when `name` has no extension; preserves `name` otherwise.
fn toolkit_executable_filename(name: &str, target: &str) -> OsString {
    if is_windows_target(target) && Path::new(name).extension().is_none() {
        OsString::from(format!("{name}.exe"))
    } else {
        OsString::from(name)
    }
}

/// Builds ordered candidate paths for toolkit executable `name` from `path` and toolkit `roots`.
/// Rejects empty or relative `PATH` entries and probes both `bin` and `bin/x64` on Windows.
fn toolkit_executable_candidates_from_roots_and_path(
    name: &str,
    roots: Vec<PathBuf>,
    path: Option<&OsStr>,
    target: &str,
) -> Vec<PathBuf> {
    let exe = toolkit_executable_filename(name, target);
    let mut candidates = Vec::new();
    if is_windows_target(target) {
        for dir in windows_path_dirs(path) {
            candidates.push(dir.join(&exe));
        }
        for root in roots {
            candidates.push(root.join("bin").join(&exe));
            candidates.push(root.join("bin").join("x64").join(&exe));
        }
    } else {
        for dir in path
            .into_iter()
            .flat_map(std::env::split_paths)
            .filter(|dir| dir.is_absolute())
        {
            candidates.push(dir.join(&exe));
        }
        for root in roots {
            candidates.push(root.join("bin").join(&exe));
        }
    }
    dedup(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOWS_TARGET: &str = "x86_64-pc-windows-msvc";
    const LINUX_TARGET: &str = "x86_64-unknown-linux-gnu";

    #[test]
    fn linux_candidates_match_upstream_in_order() {
        for values in [
            [None, None, None],
            [
                Some("/cuda/toolkit"),
                Some("/cuda/home"),
                Some("/cuda/path"),
            ],
            [Some(""), Some("/opt/cuda"), Some("/opt/cuda")],
        ] {
            let env = ROOT_ENV_VARS
                .iter()
                .zip(values)
                .filter_map(|(key, value)| {
                    value.map(|value| (OsString::from(key), OsString::from(value)))
                })
                .chain([(
                    OsString::from("CUDA_PATH_V99_0"),
                    OsString::from("/windows-only"),
                )]);
            let roots = root_candidates_from_env(env, DefaultRoots::Linux);
            let expected: Vec<_> = values
                .into_iter()
                .flatten()
                .chain(["/usr/local/cuda", "/opt/cuda"])
                .map(PathBuf::from)
                .collect();
            assert_eq!(roots, expected);
            assert_eq!(
                libnvvm_dll_candidates_from_roots(roots.clone(), LINUX_TARGET),
                expected
                    .iter()
                    .map(|root| root.join("nvvm/lib64/libnvvm.so"))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                nvjitlink_dll_candidates_from_roots(roots.clone(), LINUX_TARGET),
                expected
                    .iter()
                    .flat_map(|root| {
                        ["lib64", "lib"].map(|dir| root.join(dir).join("libnvJitLink.so"))
                    })
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                libdevice_candidates_from_roots(roots),
                expected
                    .iter()
                    .map(|root| root.join("nvvm/libdevice/libdevice.10.bc"))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn windows_path_does_not_add_the_current_directory() {
        let absolute = std::env::temp_dir().join("cuda-toolkit-path");
        let path = std::env::join_paths([
            Path::new(""),
            Path::new("."),
            Path::new("relative"),
            absolute.as_path(),
            absolute.as_path(),
        ])
        .unwrap();
        assert_eq!(windows_path_dirs(None), Vec::<PathBuf>::new());
        assert_eq!(windows_path_dirs(Some(&path)), [absolute]);
    }

    #[test]
    fn windows_toolkit_candidates_precede_path_candidates() {
        let base = unique_temp_dir("cuda-toolkit-order");
        let toolkit = base.join("toolkit");
        let path_dir = base.join("path");
        std::fs::create_dir_all(toolkit.join("bin")).unwrap();
        std::fs::create_dir_all(&path_dir).unwrap();
        let first = toolkit.join("bin/nvJitLink_130_0.dll");
        let last = path_dir.join("nvJitLink_999_0.dll");
        std::fs::write(&first, []).unwrap();
        std::fs::write(&last, []).unwrap();
        assert_eq!(
            windows_runtime_library_candidates(
                &[toolkit],
                &[path_dir],
                NVJITLINK_WINDOWS_PREFIX,
                |root| [root.join("bin")],
            ),
            [first, last]
        );
        std::fs::remove_dir_all(base).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_runtime_scan_excludes_cwd_dlls() {
        const CHILD: &str = "CUDA_TOOLKIT_DISCOVERY_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let cwd = std::env::current_dir().unwrap();
            let base = cwd.parent().unwrap();
            for (actual, relative, filename) in [
                (
                    libnvvm_dll_candidates(WINDOWS_TARGET),
                    "nvvm/bin/x64",
                    "nvvm64_1_0.dll",
                ),
                (
                    nvjitlink_dll_candidates(WINDOWS_TARGET),
                    "bin",
                    "nvJitLink_1_0.dll",
                ),
            ] {
                assert_eq!(
                    actual.first(),
                    Some(&base.join("toolkit").join(relative).join(filename))
                );
                assert_eq!(actual.last(), Some(&base.join("path").join(filename)));
                assert!(actual.iter().all(|path| !path.starts_with(&cwd)));
            }
            return;
        }
        let base = unique_temp_dir("cuda-toolkit-cwd");
        let cwd = base.join("cwd");
        let toolkit = base.join("toolkit");
        let path = base.join("path");
        for directory in [
            &cwd,
            &cwd.join("relative"),
            &path,
            &toolkit.join("bin"),
            &toolkit.join("nvvm/bin/x64"),
        ] {
            std::fs::create_dir_all(directory).unwrap();
            for filename in ["nvvm64_1_0.dll", "nvJitLink_1_0.dll"] {
                std::fs::write(directory.join(filename), []).unwrap();
            }
        }
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "tests::windows_runtime_scan_excludes_cwd_dlls",
                "--nocapture",
            ])
            .current_dir(&cwd)
            .env(CHILD, "1");
        for (key, _) in std::env::vars_os() {
            if key
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with("CUDA_")
            {
                command.env_remove(key);
            }
        }
        command
            .env(CHILD, "1")
            .env("CUDA_TOOLKIT_PATH", &toolkit)
            .env(
                "PATH",
                std::env::join_paths([Path::new(""), Path::new("."), Path::new("relative"), &path])
                    .unwrap(),
            );
        let output = command
            .output()
            .expect("run discovery in an isolated process");
        std::fs::remove_dir_all(base).unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn unique_temp_dir(prefix: &str) -> PathBuf {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock before UNIX_EPOCH")
            .as_nanos();
        std::env::temp_dir().join(format!("{prefix}-{}-{now}", std::process::id()))
    }

    #[test]
    fn windows_default_roots_are_discovered_in_numeric_order() {
        let base = unique_temp_dir("cuda-toolkit-roots");
        for version in ["v13.9", "v13.10", "v12.99", "not-a-version"] {
            std::fs::create_dir_all(base.join(version)).expect("create Toolkit root fixture");
        }
        std::fs::write(base.join("v99.0"), []).expect("create non-directory fixture");

        let names = versioned_cuda_roots(&base)
            .into_iter()
            .map(|path| {
                path.file_name()
                    .expect("Toolkit root has a file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect::<Vec<_>>();

        assert_eq!(names, ["v13.10", "v13.9", "v12.99"]);
        std::fs::remove_dir_all(base).expect("remove Toolkit root fixture");
    }

    #[test]
    fn windows_targets_do_not_inherit_linux_default_roots() {
        let roots =
            root_candidates_from_env(Vec::<(OsString, OsString)>::new(), DefaultRoots::Windows);

        for root in LINUX_CUDA_DEFAULT_ROOTS {
            assert!(!roots.contains(&PathBuf::from(root)));
        }
    }

    #[test]
    fn versioned_cuda_path_variables_are_sorted_numerically() {
        let roots = root_candidates_from_env(
            vec![
                (
                    OsString::from("CUDA_PATH_V13_9"),
                    OsString::from(r"D:\CUDA\v13.9"),
                ),
                (
                    OsString::from("CUDA_PATH_V13_10"),
                    OsString::from(r"D:\CUDA\v13.10"),
                ),
            ],
            DefaultRoots::Windows,
        );

        assert_eq!(roots.first(), Some(&PathBuf::from(r"D:\CUDA\v13.10")));
        assert_eq!(roots.get(1), Some(&PathBuf::from(r"D:\CUDA\v13.9")));
    }

    #[test]
    fn windows_dll_scan_rejects_malformed_names_without_panicking() {
        for name in [
            "nvJitLink_\u{e9}abc",
            "nvJitLink_\u{1f4a0}ab",
            "nvJitLink_130_0.d\u{e9}",
            "nvJitLink_130_0",
            "nvJitLink_.dll",
            "nvJitLink_4294967296.dll",
        ] {
            assert_eq!(windows_dll_version(name, NVJITLINK_WINDOWS_PREFIX), None);
        }
    }

    #[test]
    fn windows_dll_scan_is_case_insensitive_and_numeric() {
        let root = unique_temp_dir("cuda-toolkit-dlls");
        let directory = root.join("bin").join("x64");
        std::fs::create_dir_all(&directory).expect("create DLL fixture directory");
        for name in [
            "nvJitLink_99_0.dll",
            "nvJitLink_130_9.dll",
            "NVJITLINK_130_10.DLL",
            "not-nvJitLink_999_0.dll",
        ] {
            std::fs::write(directory.join(name), []).expect("create DLL fixture");
        }
        std::fs::create_dir(directory.join("nvJitLink_999_0.dll"))
            .expect("create non-file DLL fixture");

        let candidates = windows_runtime_library_candidates(
            std::slice::from_ref(&root),
            &[],
            NVJITLINK_WINDOWS_PREFIX,
            |root| [root.join("bin").join("x64")],
        );
        let names = candidates
            .into_iter()
            .map(|path| {
                path.file_name()
                    .expect("DLL candidate has a file name")
                    .to_string_lossy()
                    .into_owned()
            })
            .collect::<Vec<_>>();

        assert_eq!(
            names,
            [
                "NVJITLINK_130_10.DLL",
                "nvJitLink_130_9.dll",
                "nvJitLink_99_0.dll",
            ]
        );
        std::fs::remove_dir_all(root).expect("remove DLL fixture");
    }

    #[test]
    fn cuda_path_only_is_first_root() {
        let cuda_path = OsString::from(r"D:\NVIDIA\CUDA\current");
        let roots = root_candidates_from_env(
            vec![(OsString::from("CUDA_PATH"), cuda_path.clone())],
            DefaultRoots::Windows,
        );

        assert_eq!(roots.first(), Some(&PathBuf::from(cuda_path)));
    }

    #[test]
    fn cuda_toolkit_path_precedes_cuda_path() {
        let roots = root_candidates_from_env(
            vec![
                (
                    OsString::from("CUDA_PATH"),
                    OsString::from(r"D:\CUDA\from-cuda-path"),
                ),
                (
                    OsString::from("CUDA_TOOLKIT_PATH"),
                    OsString::from(r"D:\CUDA\from-toolkit-path"),
                ),
            ],
            DefaultRoots::Windows,
        );

        assert_eq!(
            roots.first(),
            Some(&PathBuf::from(r"D:\CUDA\from-toolkit-path"))
        );
        assert_eq!(
            roots.get(1),
            Some(&PathBuf::from(r"D:\CUDA\from-cuda-path"))
        );
    }

    #[test]
    fn spaces_in_cuda_root_are_preserved() {
        let root = PathBuf::from(r"D:\CUDA Toolkit Installs\current");
        let roots = root_candidates_from_env(
            vec![(OsString::from("CUDA_PATH"), root.clone().into_os_string())],
            DefaultRoots::Windows,
        );

        assert!(
            libdevice_candidates_from_roots(roots)
                .contains(&root.join("nvvm").join("libdevice").join("libdevice.10.bc"))
        );
    }

    #[test]
    fn windows_executable_candidates_append_exe_and_exclude_relative_path_entries() {
        let path_dir = std::env::temp_dir().join("cuda-toolkit-win-path-bin");
        let toolkit = std::env::temp_dir().join("cuda-toolkit-win-root");
        let path = std::env::join_paths([
            Path::new(""),
            Path::new("."),
            Path::new("relative"),
            path_dir.as_path(),
        ])
        .unwrap();
        let candidates = toolkit_executable_candidates_from_roots_and_path(
            "nvcc",
            vec![toolkit.clone()],
            Some(&path),
            WINDOWS_TARGET,
        );

        assert_eq!(
            candidates,
            [
                path_dir.join("nvcc.exe"),
                toolkit.join("bin").join("nvcc.exe"),
                toolkit.join("bin").join("x64").join("nvcc.exe"),
            ]
        );
        assert!(
            candidates
                .iter()
                .all(|candidate| candidate.extension() == Some(OsStr::new("exe")))
        );
    }

    #[test]
    fn windows_executable_candidates_preserve_explicit_exe_extension() {
        let toolkit = std::env::temp_dir().join("cuda-toolkit-win-explicit-exe");
        let candidates = toolkit_executable_candidates_from_roots_and_path(
            "nvcc.exe",
            vec![toolkit.clone()],
            None,
            WINDOWS_TARGET,
        );

        assert_eq!(
            candidates,
            [
                toolkit.join("bin").join("nvcc.exe"),
                toolkit.join("bin").join("x64").join("nvcc.exe"),
            ]
        );
    }

    #[test]
    fn linux_executable_candidates_keep_bare_name_and_exclude_relative_path_entries() {
        let path_dir = std::env::temp_dir().join("cuda-toolkit-linux-path-bin");
        let toolkit = PathBuf::from("/usr/local/cuda");
        let path = std::env::join_paths([
            Path::new(""),
            Path::new("."),
            Path::new("relative"),
            path_dir.as_path(),
            toolkit.join("bin").as_path(),
        ])
        .unwrap();
        let candidates = toolkit_executable_candidates_from_roots_and_path(
            "nvcc",
            vec![toolkit.clone(), PathBuf::from("/opt/cuda")],
            Some(&path),
            LINUX_TARGET,
        );

        assert_eq!(
            candidates,
            [
                path_dir.join("nvcc"),
                toolkit.join("bin").join("nvcc"),
                PathBuf::from("/opt/cuda/bin/nvcc"),
            ]
        );
    }
}
