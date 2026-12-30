/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Launch backend selection is fixed on first use, like the JIT debug options.
//! Keep driver launches independent of toolkit discovery, even on a cache miss.

use super::{get_gpu_name, tileiras_fingerprint, ToolkitCapabilities};
use cuda_core::IntoResult;
use cutile_compiler::cuda_tile_runtime_utils::BYTECODE_VERSION_ENV;
use cutile_compiler::error::JITError;
use cutile_ir::{bytecode::BytecodeVersion, capabilities::TargetCapabilities};
use std::{
    env,
    sync::{Arc, OnceLock},
};

#[derive(Clone)]
pub(super) enum JitTarget {
    Assembler(Arc<ToolkitCapabilities>),
    Driver(TargetCapabilities),
}

fn driver_selected() -> Result<bool, JITError> {
    static BACKEND: OnceLock<Result<bool, String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| match env::var_os("CUTILE_JIT_BACKEND").as_deref() {
            None => Ok(false),
            Some(name) if name == "tileiras" => Ok(false),
            Some(name) if name == "driver" => Ok(true),
            Some(name) => Err(format!(
                "invalid CUTILE_JIT_BACKEND={name:?}, expected tileiras or driver"
            )),
        })
        .clone()
        .map_err(JITError::Generic)
}

// Key construction is infallible. An invalid selection fails at target
// resolution before any kernel can be installed.
pub(super) fn backend_fingerprint() -> &'static str {
    match driver_selected() {
        Ok(false) => tileiras_fingerprint(),
        Ok(true) => "cuda-driver-jit",
        Err(_) => "invalid-jit-backend",
    }
}

pub(super) fn require_disk_backend() -> Result<(), JITError> {
    if driver_selected()? {
        return Err(JITError::Generic(
            "CUTILE_JIT_BACKEND=driver has no persistent cuTile CUBIN cache key".into(),
        ));
    }
    Ok(())
}

impl JitTarget {
    pub(super) fn for_device(device_id: usize) -> Result<Self, JITError> {
        if !driver_selected()? {
            return ToolkitCapabilities::for_device(device_id).map(Self::Assembler);
        }
        let mut version = 0;
        // SAFETY: the driver writes one integer to a valid output pointer.
        unsafe { cuda_core::sys::cuDriverGetVersion(&mut version) }
            .result()
            .map_err(|e| JITError::Generic(format!("cannot query CUDA driver version: {e}")))?;
        let requested = env::var_os(BYTECODE_VERSION_ENV);
        let bytecode = driver_bytecode(version, requested.as_deref())?;
        Ok(Self::Driver(TargetCapabilities::new(
            bytecode,
            get_gpu_name(device_id),
        )))
    }

    pub(super) fn target(&self) -> &TargetCapabilities {
        match self {
            Self::Assembler(caps) => &caps.target,
            Self::Driver(target) => target,
        }
    }
}

// The driver API version is a conservative ceiling, not a probe of the
// installed JIT library. Report module load failures without falling back.
fn driver_bytecode(
    version: i32,
    requested: Option<&std::ffi::OsStr>,
) -> Result<BytecodeVersion, JITError> {
    BytecodeVersion::SUPPORTED.into_iter().rev().find(|bc| {
        i32::from(bc.major) * 1000 + i32::from(bc.minor) * 10 <= version
            && requested.is_none_or(|value| value == std::ffi::OsStr::new(&bc.to_string()))
    }).ok_or_else(|| JITError::Generic(format!(
        "no supported Tile IR bytecode for CUDA driver API {version} ({BYTECODE_VERSION_ENV}={requested:?}), use a compatible driver or CUTILE_JIT_BACKEND=tileiras"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_version_and_writer_bound_bytecode() {
        assert_eq!(
            driver_bytecode(13030, None).unwrap(),
            BytecodeVersion::V13_3
        );
        assert_eq!(
            driver_bytecode(14000, None).unwrap(),
            BytecodeVersion::CURRENT
        );
        assert!(driver_bytecode(13010, None).is_err());
        assert_eq!(
            driver_bytecode(13050, Some("13.2".as_ref())).unwrap(),
            BytecodeVersion::V13_2
        );
        for value in ["13.5", "13.3.1", "bad"] {
            assert!(driver_bytecode(13030, Some(value.as_ref())).is_err());
        }
    }
}
