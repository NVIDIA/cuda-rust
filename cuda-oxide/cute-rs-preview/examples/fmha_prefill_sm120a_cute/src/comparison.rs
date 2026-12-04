/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared process launcher for the SM120a prefill and decode comparisons.

use crate::fixture::Shape;
use std::{
    error::Error,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// Host-side errors from comparison setup, paths, and process execution.
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Return `cute-rs-preview/.venv/bin/python` when it is already populated and up to date.
/// Incomplete auto-installs (`.setup.lock` without a current `.requirements.sha256` stamp)
/// return `None` so `setup_venv.py` repairs or updates the shared environment.
fn prepared_shared_python(preview_dir: &Path) -> Option<PathBuf> {
    let venv = preview_dir.join(".venv");
    let python = venv.join("bin/python");
    if !python.is_file() {
        return None;
    }
    if !venv.join(".setup.lock").is_file() {
        return Some(python);
    }
    let stamp_mtime = std::fs::metadata(venv.join(".requirements.sha256"))
        .and_then(|m| m.modified())
        .ok()?;
    if let Ok(req_mtime) =
        std::fs::metadata(preview_dir.join("requirements.txt")).and_then(|m| m.modified())
        && req_mtime > stamp_mtime
    {
        return None;
    }
    Some(python)
}

/// Choose explicit, environment, local-venv, or shared-venv Python; otherwise run `setup_venv.py`
/// to provision `cute-rs-preview/.venv` before starting GPU verification and timing.
fn resolve_python(
    directory: &Path,
    explicit: Option<&PathBuf>,
    environment: Option<PathBuf>,
) -> Result<PathBuf> {
    if let Some(explicit) = explicit {
        return Ok(explicit.clone());
    }
    if let Some(environment) = environment {
        return Ok(environment);
    }
    let local_python = directory.join(".venv/bin/python");
    if local_python.is_file() {
        return Ok(local_python);
    }
    let preview_dir = directory
        .parent()
        .and_then(Path::parent)
        .ok_or("example directory has no cute-rs-preview root")?;
    if let Some(shared_python) = prepared_shared_python(preview_dir) {
        return Ok(shared_python);
    }
    let setup = preview_dir.join("setup_venv.py");
    if !setup.is_file() {
        return Err(format!("missing comparison setup helper: {}", setup.display()).into());
    }
    let output = Command::new("python3")
        .arg(&setup)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|error| format!("could not start comparison setup with python3: {error}"))?;
    if !output.status.success() {
        return Err(format!("comparison environment setup failed ({})", output.status).into());
    }
    let python = PathBuf::from(String::from_utf8(output.stdout)?.trim());
    if !python.is_file() {
        return Err(format!("setup returned an unavailable Python: {}", python.display()).into());
    }
    Ok(python)
}

/// Reject Python selection in standalone mode and raw output in comparison mode.
pub fn validate_mode(
    rust_only: bool,
    python: Option<&PathBuf>,
    output: Option<&PathBuf>,
) -> std::result::Result<(), String> {
    if rust_only && python.is_some() {
        return Err("--python applies only to the CuTeDSL comparison".into());
    }
    if !rust_only && output.is_some() {
        return Err("--output requires --rust-only".into());
    }
    Ok(())
}

/// Run the Python comparison with the same shape, inputs, and timing options.
#[allow(clippy::too_many_arguments)]
pub fn run(
    workload: &str,
    python: Option<&PathBuf>,
    all_cases: bool,
    shape: Shape,
    input_scale: u32,
    zero_query: bool,
    device: usize,
    warmup: usize,
    iters: usize,
    mode_flag: &str,
    mode: &str,
    json: Option<&PathBuf>,
) -> Result<()> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    let prefill = directory
        .parent()
        .ok_or("example directory has no parent")?
        .join("fmha_prefill_sm120a_cute");
    let script = prefill.join("compare.py");
    let reference = directory.join("reference");
    let kernel = if workload == "decode" {
        "attention_decode.py"
    } else {
        "flash_attention_v2.py"
    };
    if !script.is_file()
        || !reference.join("launch.py").is_file()
        || !reference.join(kernel).is_file()
        || !prefill.join("reference/launch.py").is_file()
    {
        return Err(format!("CuTeDSL comparison requires local compare.py and reference/ assets in {}; use --rust-only for standalone execution", directory.display()).into());
    }
    let python = resolve_python(
        directory,
        python,
        std::env::var_os("CUDA_OXIDE_CUTE_PYTHON").map(PathBuf::from),
    )?;
    // Dispatch before CUDA context creation; Python invokes this binary with --rust-only.
    let mut command = Command::new(&python);
    command
        .arg(script)
        .args(["--workload", workload])
        .arg("--rust-binary")
        .arg(std::env::current_exe()?)
        .args([
            "--seq-q",
            &shape.seq_q.to_string(),
            "--seq-k",
            &shape.seq_k.to_string(),
            "--heads",
            &shape.heads.to_string(),
            "--input-scale",
            &input_scale.to_string(),
            "--device",
            &device.to_string(),
            "--warmup",
            &warmup.to_string(),
            "--iters",
            &iters.to_string(),
            mode_flag,
            mode,
        ])
        .arg(if shape.causal {
            "--causal"
        } else {
            "--noncausal"
        });
    if zero_query {
        command.arg("--zero-query");
    }
    if all_cases {
        command.arg("--all-cases");
    }
    if let Some(path) = json {
        command.arg("--json").arg(path);
    }
    let status = command.status().map_err(|error| format!(
        "could not start CuTeDSL comparison with {}: {error}; select its Python environment with --python or CUDA_OXIDE_CUTE_PYTHON", python.display()))?;
    if !status.success() {
        return Err(format!(
            "CuTeDSL comparison failed with {} ({status})",
            python.display()
        )
        .into());
    }
    Ok(())
}

/// Tests for interpreter overrides and virtualenv fallback order.
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Temporary test directory removed when the fixture is dropped.
    struct TempDirectory(#[doc = "Root directory containing fake interpreter paths."] PathBuf);

    impl TempDirectory {
        /// Create a unique directory for one interpreter-selection test.
        fn new() -> Self {
            /// Process-local counter that keeps temporary test directory names distinct.
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "fmha-python-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        /// Create a placeholder interpreter file at the requested relative path.
        fn interpreter(&self, relative: &str) -> PathBuf {
            let path = self.0.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, "").unwrap();
            path
        }
    }

    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Check that explicit and environment Python choices override discovered virtualenvs.
    #[test]
    fn python_overrides_take_precedence_over_virtualenvs() {
        let temp = TempDirectory::new();
        let directory = temp.0.join("examples/fmha");
        temp.interpreter("examples/fmha/.venv/bin/python");
        temp.interpreter(".venv/bin/python");
        let explicit = PathBuf::from("explicit-python");
        let environment = PathBuf::from("environment-python");
        assert_eq!(
            resolve_python(&directory, Some(&explicit), Some(environment.clone())).unwrap(),
            explicit
        );
        assert_eq!(
            resolve_python(&directory, None, Some(environment.clone())).unwrap(),
            environment
        );
    }

    /// Check local-venv over shared-venv precedence and automatic `setup_venv.py` fallback.
    #[test]
    fn python_prefers_local_then_shared_virtualenv_and_runs_setup_when_missing() {
        let temp = TempDirectory::new();
        let directory = temp.0.join("examples/fmha");
        std::fs::create_dir_all(&directory).unwrap();
        assert!(resolve_python(&directory, None, None).is_err());

        let setup_script = temp.0.join("setup_venv.py");
        let bootstrapped = temp.0.join("bootstrapped/python");
        std::fs::create_dir_all(bootstrapped.parent().unwrap()).unwrap();
        std::fs::write(&bootstrapped, "").unwrap();
        std::fs::write(
            &setup_script,
            format!(
                "import pathlib; print({:?})\n",
                bootstrapped.display().to_string()
            ),
        )
        .unwrap();
        assert_eq!(
            resolve_python(&directory, None, None).unwrap(),
            bootstrapped
        );

        let shared = temp.interpreter(".venv/bin/python");
        assert_eq!(resolve_python(&directory, None, None).unwrap(), shared);
        let local = temp.interpreter("examples/fmha/.venv/bin/python");
        assert_eq!(resolve_python(&directory, None, None).unwrap(), local);
    }
}
