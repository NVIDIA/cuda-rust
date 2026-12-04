/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Runs `lake env lean` on the generated `.lean` file and checks that no
//! shortcuts (`sorry` or custom axioms) were used.
//!
//! ```text
//!   Generated `.lean` string
//!     │
//!     ▼  writes temp file & runs `lake env lean` in `cuda-oxide/oxide-proofs-preview/`
//!   Lean 4 Type-Checker + Kernel
//!     ├── Exit code != 0?                 ──► Reject build (proof failed!)
//!     ├── Output mentions `sorryAx`?      ──► Reject build (unproved theorem!)
//!     └── Axiom other than `propext` /    ──► Reject build (unexpected axiom!)
//!         `Quot.sound`?
//! ```

use std::{
    env,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

/// Monotonic per-process counter guaranteeing unique temp filenames when
/// `verify_module_kernels` checks multiple kernels concurrently in one process.
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Bound each Lean verification process while leaving headroom for slow proof obligations.
const LEAN_PROCESS_TIMEOUT: Duration = Duration::from_secs(300);

/// Process-wide lock serializing lazy `lake build` initialization when
/// `CudaOxide.olean` is absent so concurrent kernel threads do not race.
static LEAN_BUILD_LOCK: Mutex<()> = Mutex::new(());

fn run_with_timeout(command: &mut Command, timeout: Duration) -> io::Result<Output> {
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("Lean verifier stdout was not captured"))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("Lean verifier stderr was not captured"))?;
    let stdout_reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout.read_to_end(&mut bytes).map(|_| bytes)
    });
    let stderr_reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr.read_to_end(&mut bytes).map(|_| bytes)
    });
    let deadline = Instant::now() + timeout;
    let timed_out = loop {
        match child.try_wait() {
            Ok(Some(_)) => break false,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                break true;
            }
            Ok(None) => thread::sleep(Duration::from_millis(20)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        }
    };
    let status = child.wait()?;
    let stdout = stdout_reader
        .join()
        .map_err(|_| io::Error::other("Lean stdout reader panicked"))??;
    let mut stderr = stderr_reader
        .join()
        .map_err(|_| io::Error::other("Lean stderr reader panicked"))??;
    if timed_out {
        stderr.extend_from_slice(
            format!(
                "Lean verifier exceeded its {} second timeout",
                timeout.as_secs()
            )
            .as_bytes(),
        );
    }
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

use dialect_mir::ops::MirFuncOp;
use pliron::{
    builtin::op_interfaces::SymbolOpInterface,
    context::{Context, Ptr},
    linked_list::ContainsLinkedList,
    operation::Operation,
    printable::Printable,
};
use sha2::{Digest, Sha256};

use crate::{
    ExportError,
    codegen::{
        proved_obligation_descriptions, render_lean_module, render_lean_verification_shards,
    },
    reject,
    spec::has_verification_attributes,
    translate::{TranslatedFunction, translate_function},
};

/// Environment variable naming the output file where `cargo oxide lean-export`
/// captures `=== MIR input ===` and `=== Generated Lean ===` at `PostMem2Reg`.
pub const LEAN_EXPORT_FILE_ENV: &str = "CUDA_OXIDE_LEAN_EXPORT_FILE";

/// Optional environment variable filtering `cargo oxide lean-export` capture
/// to a single `#[verify(...)]` kernel symbol name.
pub const LEAN_EXPORT_FUNCTION_ENV: &str = "CUDA_OXIDE_LEAN_EXPORT_FUNCTION";

/// Sidecar file recording all `#[verify(...)]` kernel names seen during an
/// export run, used to report available symbols when `--function` misses.
pub const LEAN_EXPORT_DISCOVERED_ENV: &str = "CUDA_OXIDE_LEAN_EXPORT_DISCOVERED_FILE";

/// Environment flag set by `cargo oxide lean-export` so `PostMem2Reg` captures
/// the MIR and generated Lean module without invoking `lake env lean` or
/// erasing `mir.assert` bounds checks.
pub const LEAN_EXPORT_ONLY_ENV: &str = "CUDA_OXIDE_LEAN_EXPORT_ONLY";

/// Environment flag disabling the content-addressed Lean proof cache (used by
/// `check-exporter.py`, integration tests, and CI proof jobs so every test run
/// invokes the real Lean 4 kernel).
pub const NO_LEAN_CACHE_ENV: &str = "CUDA_OXIDE_NO_LEAN_CACHE";

/// Recursively collect sorted `(relative_path, full_path)` pairs matching `extension` under `root`.
fn collect_files_sorted(root: &Path, extension: &str) -> Vec<(String, PathBuf)> {
    let mut stack = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some(extension) {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned();
                files.push((rel, path));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

/// Compute a content-addressed SHA-256 cache key over the Lean toolchain pin,
/// every compiled `.olean` (or `.lean` source when `.olean`s are absent) in
/// `lean_package_dir`, and the exact generated `lean_source`.
fn proof_cache_key(lean_source: &str, lean_package_dir: &Path) -> Option<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"cuda-oxide-lean-proof-cache-v1\0");
    let toolchain = fs::read(lean_package_dir.join("lean-toolchain")).ok()?;
    hasher.update(&toolchain);
    hasher.update(b"\0");

    let olean_dir = lean_package_dir.join(".lake/build/lib/lean");
    let library_files = if olean_dir.join("CudaOxide.olean").is_file() {
        collect_files_sorted(&olean_dir, "olean")
    } else {
        collect_files_sorted(&lean_package_dir.join("CudaOxide"), "lean")
    };
    if library_files.is_empty() {
        return None;
    }
    for (rel, path) in library_files {
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        let bytes = fs::read(path).ok()?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    hasher.update(b"\0source\0");
    hasher.update((lean_source.len() as u64).to_le_bytes());
    hasher.update(lean_source.as_bytes());

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Some(hex)
}

/// Directory holding verified Lean proof cache markers (`~/.cargo/cuda-oxide/lean-cache`).
fn proof_cache_dir() -> PathBuf {
    if let Some(dir) = env::var_os("CUDA_OXIDE_LEAN_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(home) = env::var_os("HOME") {
        let candidate = PathBuf::from(home).join(".cargo/cuda-oxide/lean-cache");
        if fs::create_dir_all(&candidate).is_ok() {
            return candidate;
        }
    }
    let fallback = env::temp_dir().join("cuda-oxide-lean-cache");
    let _ = fs::create_dir_all(&fallback);
    fallback
}

/// Locate the `cuda-oxide/oxide-proofs-preview` package directory relative to this crate.
pub fn default_lean_package_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("cuda-oxide workspace root")
        .join("oxide-proofs-preview")
}

/// Locate the `lake` build tool on `PATH` or inside `~/.elan/bin/lake`.
/// Returns a fail-closed [`ExportError::Rejected`] error if Lean is not installed.
fn find_lake_executable() -> Result<PathBuf, ExportError> {
    let lake_name = if cfg!(windows) { "lake.exe" } else { "lake" };
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join(lake_name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    let home = env::var_os("ELAN_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME")
                .or_else(|| env::var_os("USERPROFILE"))
                .map(|h| PathBuf::from(h).join(".elan"))
        })
        .ok_or_else(|| {
            reject(
                "lean verifier",
                "could not locate `lake` on PATH or in ~/.elan/bin",
            )
        })?;
    let candidate = home.join("bin").join(lake_name);
    if candidate.is_file() {
        Ok(candidate)
    } else {
        Err(reject(
            "lean verifier",
            format!(
                "could not locate `lake` on PATH or at {}",
                candidate.display()
            ),
        ))
    }
}

/// Return `true` when `CudaOxide.olean` is missing or older than `lean-toolchain`,
/// `lakefile.*`, or any `.lean` source file under `CudaOxide/`.
fn lean_library_needs_build(olean_file: &Path, lean_package_dir: &Path) -> bool {
    let Ok(olean_mtime) = fs::metadata(olean_file).and_then(|m| m.modified()) else {
        return true;
    };
    for root_file in ["lean-toolchain", "lakefile.toml", "lakefile.lean"] {
        if let Ok(mtime) = fs::metadata(lean_package_dir.join(root_file)).and_then(|m| m.modified())
            && mtime > olean_mtime
        {
            return true;
        }
    }
    collect_files_sorted(&lean_package_dir.join("CudaOxide"), "lean")
        .into_iter()
        .any(|(_, path)| {
            fs::metadata(path)
                .and_then(|m| m.modified())
                .is_ok_and(|mtime| mtime > olean_mtime)
        })
}

/// Ensure `CudaOxide.olean` is compiled and up to date inside `lean_package_dir`
/// before invoking Lean on a generated kernel module.
///
/// `lake env lean <file.lean>` only sets `LEAN_PATH` and does not build or
/// refresh `CudaOxide` when `.lake/build/lib/lean/CudaOxide.olean` is missing
/// or older than `CudaOxide/**/*.lean` (for example on a fresh clone, fresh
/// Cargo git checkout, or right after `git pull`). Running `lake build` on
/// miss or staleness keeps `.olean` artifacts synchronized automatically.
pub fn ensure_lean_library_built(lean_package_dir: &Path) -> Result<(), ExportError> {
    if !lean_package_dir.join("lakefile.toml").is_file()
        && !lean_package_dir.join("lakefile.lean").is_file()
    {
        return Ok(());
    }
    let olean_file = lean_package_dir.join(".lake/build/lib/lean/CudaOxide.olean");
    if !lean_library_needs_build(&olean_file, lean_package_dir) {
        return Ok(());
    }
    let lake = find_lake_executable()?;
    let _guard = LEAN_BUILD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !lean_library_needs_build(&olean_file, lean_package_dir) {
        return Ok(());
    }
    let output = Command::new(&lake)
        .arg("build")
        .current_dir(lean_package_dir)
        .output()
        .map_err(|e| {
            reject(
                "lean verifier",
                format!(
                    "failed to execute `lake build` in {}: {e}",
                    lean_package_dir.display()
                ),
            )
        })?;
    if !output.status.success() {
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Err(reject(
            "lean verifier",
            format!(
                "`lake build` failed in {}:\n{}",
                lean_package_dir.display(),
                combined.trim()
            ),
        ));
    }
    Ok(())
}

/// Return `true` when `lake` is installed and the pinned toolchain in `lean_package_dir` resolves.
pub fn is_lean_available(lean_package_dir: &Path) -> bool {
    let Ok(lake) = find_lake_executable() else {
        return false;
    };
    Command::new(lake)
        .arg("--version")
        .current_dir(lean_package_dir)
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Run Lean 4 on `lean_source` (using direct `lean` + `LEAN_PATH` when `.olean` artifacts
/// are already built, falling back to `lake env lean`) and audit proof axioms.
pub fn check_generated_lean(lean_source: &str, lean_package_dir: &Path) -> Result<(), ExportError> {
    let cache_dir = if env::var_os(NO_LEAN_CACHE_ENV).is_some_and(|v| v == "1") {
        None
    } else {
        Some(proof_cache_dir())
    };
    check_generated_lean_in_cache(lean_source, lean_package_dir, cache_dir.as_deref())
}

/// Same as [`check_generated_lean`] with an explicit optional `cache_dir` (pass `None` to bypass caching).
pub fn check_generated_lean_in_cache(
    lean_source: &str,
    lean_package_dir: &Path,
    cache_dir: Option<&Path>,
) -> Result<(), ExportError> {
    let lake = find_lake_executable()?;
    ensure_lean_library_built(lean_package_dir)?;
    let lean_bin = lake.with_file_name(if cfg!(windows) { "lean.exe" } else { "lean" });
    let olean_dir = lean_package_dir.join(".lake/build/lib/lean");
    let use_direct_lean = lean_bin.is_file() && olean_dir.join("CudaOxide.olean").is_file();

    if let Ok(dump_path) = env::var("CUDA_OXIDE_DUMP_LEAN") {
        let _ = fs::write(dump_path, lean_source);
    }

    let cache_marker = cache_dir.and_then(|dir| {
        let _ = fs::create_dir_all(dir);
        proof_cache_key(lean_source, lean_package_dir).map(|key| dir.join(format!("{key}.ok")))
    });
    if let Some(ref marker) = cache_marker
        && marker.is_file()
    {
        return Ok(());
    }

    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let temp_path = env::temp_dir().join(format!(
        "cuda_oxide_verified_{}_{seq}_{unique}.lean",
        std::process::id()
    ));
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp_path)
        .and_then(|mut f| f.write_all(lean_source.as_bytes()))
        .map_err(|e| {
            reject(
                "lean verifier",
                format!("cannot write temporary Lean file: {e}"),
            )
        })?;

    let output = if use_direct_lean {
        run_with_timeout(
            Command::new(&lean_bin)
                .current_dir(lean_package_dir)
                .env("LEAN_PATH", &olean_dir)
                .args(["-j", "2"])
                .arg(&temp_path),
            LEAN_PROCESS_TIMEOUT,
        )
    } else {
        run_with_timeout(
            Command::new(&lake)
                .current_dir(lean_package_dir)
                .args(["env", "lean", "-j", "2"])
                .arg(&temp_path),
            LEAN_PROCESS_TIMEOUT,
        )
    };
    let _ = fs::remove_file(&temp_path);

    let output = output.map_err(|e| {
        reject(
            "lean verifier",
            format!("failed to execute Lean type-checker: {e}"),
        )
    })?;
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    if !output.status.success() {
        let summary = summarize_lean_proof_failure(lean_source, &combined);
        return Err(reject(
            "lean proof check failed",
            format!("{summary}{}", combined.trim()),
        ));
    }
    if combined.contains("sorryAx") || combined.contains("declaration uses 'sorry'") {
        return Err(reject(
            "lean proof check failed",
            format!("admitted proof (`sorry`) detected:\n{}", combined.trim()),
        ));
    }
    for line in combined.lines() {
        if let Some((_, list)) = line.split_once("depends on axioms: [")
            && let Some((inside, _)) = list.split_once(']')
        {
            for axiom in inside.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !matches!(axiom, "propext" | "Quot.sound" | "Classical.choice") {
                    return Err(reject(
                        "lean proof check failed",
                        format!("unexpected axiom `{axiom}` in proof:\n{}", combined.trim()),
                    ));
                }
            }
        }
    }
    if let Some(marker) = cache_marker {
        let tmp = marker.with_extension(format!("tmp.{}_{seq}", std::process::id()));
        if fs::write(&tmp, b"ok\n").is_ok() {
            let _ = fs::rename(&tmp, &marker);
        }
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn lean_process_timeout_kills_child_and_reports_timeout() {
        let mut command = Command::new("sh");
        command.args(["-c", "exec sleep 1"]);

        let output = run_with_timeout(&mut command, Duration::from_millis(10))
            .expect("starts timeout test child");

        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("exceeded its 0 second timeout"),
            "timeout message missing: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Map failing theorem line numbers in Lean 4 compiler output back to plain-English
/// `#[verify(...)]` obligation hints so users and coding agents get actionable feedback.
fn summarize_lean_proof_failure(lean_source: &str, combined: &str) -> String {
    let lines: Vec<&str> = lean_source.lines().collect();
    let mut hints: Vec<&'static str> = Vec::new();
    let mut push_unique = |msg: &'static str| {
        if !hints.contains(&msg) {
            hints.push(msg);
        }
    };

    for out_line in combined.lines() {
        if let Some((_, rest)) = out_line.split_once(".lean:")
            && let Some((line_str, _)) = rest.split_once(':')
            && let Ok(line_no) = line_str.parse::<usize>()
        {
            let idx = line_no.saturating_sub(1);
            let window_start = idx.saturating_sub(6);
            let window_end = (idx + 2).min(lines.len());
            let snippet = lines[window_start..window_end].join("\n");
            if snippet.contains("verify_no_oob_idx_global") || snippet.contains("MirNoOobGlobal") {
                push_unique(
                    "`no_oob_idx` failed on a global slice: add a bounds guard (`if idx < slice.len()`) or strengthen `#[launch_contract(requires = (...))]`.",
                );
            } else if snippet.contains("verify_no_oob_idx_shared")
                || snippet.contains("MirNoOobShared")
            {
                push_unique(
                    "`no_oob_idx` failed on a `SharedArray`: prove every thread's shared-memory index is `< N` under the declared `block = (...)`.",
                );
            } else if snippet.contains("verify_no_data_race_shared")
                || snippet.contains("MirNoSharedRace")
            {
                push_unique(
                    "`no_data_race` failed on a `SharedArray`: separate conflicting writes and peer reads with `thread::sync_threads()` (or `warp::sync_mask(u32::MAX)` within one warp) and ensure single-writer slot ownership per phase.",
                );
            } else if snippet.contains("verify_no_data_race_global")
                || snippet.contains("MirNoGlobalRace")
            {
                push_unique(
                    "`no_data_race` failed on an atomic slice: avoid mixing atomic and non-atomic accesses or using `BlockAtomic` across distinct CTAs.",
                );
            } else if snippet.contains("verify_disjoint_writes")
                || snippet.contains("MirDisjointWrites")
            {
                push_unique(
                    "`disjoint_writes` failed: two distinct `(block, thread)` coordinates can write the same output index.",
                );
            } else if snippet.contains("verify_writes_all_elems")
                || snippet.contains("MirWritesAllElems")
            {
                push_unique(
                    "`writes_all_elems` failed: some in-bounds output element `j < out.len()` is left unwritten or guarded by a runtime condition Lean cannot prove covers `0..out.len()`.",
                );
            } else if snippet.contains("cfgBarriers_valid")
                || snippet.contains("cfgBoth_valid")
                || snippet.contains("verify_uniform_barriers")
                || snippet.contains("mirUni_valid")
            {
                push_unique(
                    "`uniform_barriers` failed: check that `sync_threads()` / `mbarrier` waits are reached uniformly across threads, `SharedArray` reads follow initialized barriers, and async TMA / proxy fences are ordered and drained before reuse or return.",
                );
            } else if snippet.contains("cfgTmem_valid")
                || snippet.contains("verify_tmem_lifecycle")
                || snippet.contains("verify_no_oob_tmem")
            {
                push_unique(
                    "`tmem_lifecycle` failed: check full-warp `tcgen05_alloc` / `tcgen05_dealloc` symmetry on all paths, `tcgen05_commit` -> `mbarrier` wait -> `tcgen05_ld` -> `tcgen05_load_wait` ordering, and `TMEM` column/lane bounds.",
                );
            } else if snippet.contains("mirFunc_valid") || snippet.contains("validSymFunc") {
                push_unique(
                    "inductive loop/CFG invariant check (`validSymFunc`) failed: simplify loop-carried state or hoist complex pointer conditionals outside the loop.",
                );
            }
        }
    }

    if combined.contains("never_accessed") {
        push_unique(
            "a parameter or `SharedArray` listed in `#[verify(...)]` is never accessed in the kernel body; remove unused names from `#[verify(...)]`.",
        );
    }

    if hints.is_empty() {
        String::new()
    } else {
        let mut out = String::from("verifier diagnostic summary:\n");
        for h in hints {
            out.push_str("  - hint: ");
            out.push_str(h);
            out.push('\n');
        }
        out.push_str("raw Lean output:\n");
        out
    }
}

/// Return `true` when `module` contains at least one `mir.func` carrying
/// `#[verify(...)]` obligations.
pub fn has_verified_kernels(ctx: &Context, module: Ptr<Operation>) -> bool {
    let module_ref = module.deref(ctx);
    if module_ref.num_regions() != 1 {
        return false;
    }
    let region = module_ref.get_region(0).deref(ctx);
    let Some(block) = region.get_head() else {
        return false;
    };
    block
        .deref(ctx)
        .iter(ctx)
        .any(|op| MirFuncOp::wrap(ctx, op).is_some() && has_verification_attributes(ctx, op))
}

/// Verify every `mir.func` in `module` that carries `#[verify(...)]` attributes,
/// and elide `mir.assert` bounds checks proven redundant by Lean 4.
///
/// Called by `cuda-oxide-codegen` at the `PostMem2Reg` checkpoint before loop
/// unrolling and LLVM lowering.
pub fn verify_module_kernels(
    ctx: &mut Context,
    module: Ptr<Operation>,
    _verbose: bool,
) -> Result<(), ExportError> {
    let functions: Vec<Ptr<Operation>> = {
        let module_ref = module.deref(ctx);
        if module_ref.num_regions() != 1 {
            return Ok(());
        }
        let region = module_ref.get_region(0).deref(ctx);
        let Some(block) = region.get_head() else {
            return Ok(());
        };
        block
            .deref(ctx)
            .iter(ctx)
            .filter(|&op| {
                MirFuncOp::wrap(ctx, op).is_some() && has_verification_attributes(ctx, op)
            })
            .collect()
    };
    if functions.is_empty() {
        return Ok(());
    }

    let export_file = env::var_os(LEAN_EXPORT_FILE_ENV).map(PathBuf::from);
    let export_fn_filter = env::var(LEAN_EXPORT_FUNCTION_ENV)
        .ok()
        .filter(|name| !name.is_empty());
    let discovered_file = env::var_os(LEAN_EXPORT_DISCOVERED_ENV).map(PathBuf::from);
    let export_only = env::var_os(LEAN_EXPORT_ONLY_ENV).is_some_and(|val| val == "1");

    let lean_dir = default_lean_package_dir();
    let mut prepared = Vec::with_capacity(functions.len());
    let mut lean_shard_groups: Vec<Vec<String>> = Vec::with_capacity(functions.len());
    for func in functions {
        let name = MirFuncOp::wrap(ctx, func)
            .map(|f| f.get_symbol_name(ctx).to_string())
            .unwrap_or_else(|| "<kernel>".to_string());
        if let Some(ref disc_path) = discovered_file
            && let Ok(mut file) = OpenOptions::new().create(true).append(true).open(disc_path)
        {
            let _ = writeln!(file, "{name}");
        }
        let mir_snapshot = if export_file.is_some() {
            Some(func.deref(ctx).disp(ctx).to_string())
        } else {
            None
        };
        let translated = translate_function(ctx, func)?;
        if let (Some(out_path), Some(mir_src)) = (&export_file, mir_snapshot)
            && export_fn_filter
                .as_deref()
                .is_none_or(|wanted| wanted == name)
        {
            let lean_code = render_lean_module(&translated)?;
            append_inspection_bundle(out_path, &mir_src, &lean_code)?;
        }
        if !export_only {
            lean_shard_groups.push(render_lean_verification_shards(&translated)?);
        }
        prepared.push((name, translated));
    }

    if export_only {
        return Ok(());
    }

    // Verify kernels one by one (so multi-kernel crates never multiply peak RSS across K kernels),
    // while overlapping a single kernel's `[ControlFlowOnly, ProgramOnly]` 2-shard pair in parallel
    // (`2 x lean -j 2` = 4 threads saturating 4-vCPU CI, combined peak RSS ~11 GB < 16 GB).
    ensure_lean_library_built(&lean_dir)?;
    for shards in &lean_shard_groups {
        if shards.len() <= 1 {
            for src in shards {
                check_generated_lean(src, &lean_dir)?;
            }
        } else {
            std::thread::scope(|scope| -> Result<(), ExportError> {
                let handles: Vec<_> = shards
                    .iter()
                    .map(|src| scope.spawn(|| check_generated_lean(src, &lean_dir)))
                    .collect();
                for handle in handles {
                    handle.join().unwrap_or_else(|_| {
                        Err(reject("lean verifier", "worker thread panicked"))
                    })?;
                }
                Ok(())
            })?;
        }
    }

    for (name, translated) in &prepared {
        match translated {
            TranslatedFunction::MirProgram {
                spec,
                proven_assert_ops,
                ..
            } => {
                let elided_count = proven_assert_ops.len();
                for &assert_op in proven_assert_ops {
                    Operation::erase(assert_op, ctx);
                }
                let requires_list = if spec.requires.is_empty() {
                    "none".to_string()
                } else {
                    spec.requires
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                eprintln!(
                    "\n[lean-verifier] Verified kernel `{name}` ({}D block = {}x{}x1):",
                    spec.domain, spec.block_size, spec.block_y
                );
                eprintln!("  requires:      {requires_list}");
                for obligation in proved_obligation_descriptions(spec) {
                    eprintln!("  proved:        {obligation}");
                }
                eprintln!(
                    "  bounds elided: {elided_count} proven `mir.assert` check(s) removed before PTX lowering"
                );
                eprintln!(
                    "  note (TCB):    proofs cover memory/barrier/TMEM safety (not output math); TCB: rustc, mir-importer, lean-exporter, Lean 4, mir-lower, LLVM/libNVVM, ptxas, CUDA driver"
                );
            }
            TranslatedFunction::Scalar { .. } => {}
        }
    }
    Ok(())
}

/// Append one `=== MIR input ===` + `=== Generated Lean ===` inspection block
/// to `out_path`, inserting a blank separator line when earlier kernels were
/// already written to the same capture file.
fn append_inspection_bundle(
    out_path: &Path,
    mir_source: &str,
    lean_source: &str,
) -> Result<(), ExportError> {
    let needs_separator = out_path.metadata().is_ok_and(|meta| meta.len() > 0);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_path)
        .map_err(|e| {
            reject(
                "lean-export",
                format!("cannot open export capture {}: {e}", out_path.display()),
            )
        })?;
    let mir_trimmed = mir_source.trim_end();
    if needs_separator {
        writeln!(file).map_err(|e| reject("lean-export", format!("cannot write export: {e}")))?;
    }
    write!(
        file,
        "=== MIR input ===\n{mir_trimmed}\n\n=== Generated Lean ===\n{lean_source}"
    )
    .map_err(|e| reject("lean-export", format!("cannot write export: {e}")))
}
