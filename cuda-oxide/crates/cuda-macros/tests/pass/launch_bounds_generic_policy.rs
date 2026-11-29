// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A generic kernel's launch bounds may name its type parameters, and host
//! code generic over the same parameter needs only the parameter's own trait
//! bound to prepare a launch.

use cuda_core::{BlockRequirement, KernelLaunchContract, LaunchConfig1D, LaunchContractError};
use cuda_device::{cuda_module, kernel, launch_bounds, launch_contract};

/// Compile-time tile policy carrying per-specialization launch bounds and loop
/// unroll factors.
trait Tile {
    /// Maximum threads per block for the specialization.
    const MAX_THREADS: u32;
    /// Minimum resident blocks per SM for the specialization.
    const MIN_BLOCKS: u32;
    /// Loop unroll factor for the specialization.
    const UNROLL: u32;
}

/// Narrow 64-thread tile specialization.
enum Small {}

impl Tile for Small {
    const MAX_THREADS: u32 = 64;
    const MIN_BLOCKS: u32 = 2;
    const UNROLL: u32 = 2;
}

/// Wide 256-thread tile specialization.
enum Wide {}

impl Tile for Wide {
    const MAX_THREADS: u32 = 256;
    const MIN_BLOCKS: u32 = 1;
    const UNROLL: u32 = 4;
}

/// Standalone generic kernel with `#[kernel]` placed before `#[launch_bounds]`.
#[kernel]
#[launch_bounds(F::MAX_THREADS, F::MIN_BLOCKS)]
fn standalone<F: Tile>() {}

/// Local module named `cuda_device` to ensure generated markers resolve via
/// `::cuda_device` even when `cuda_device` is shadowed in scope.
mod shadowed_scope {
    mod cuda_device {}

    #[::cuda_device::launch_bounds(F::MAX_THREADS, F::MIN_BLOCKS)]
    #[::cuda_device::kernel]
    pub(super) fn shadowed<F: super::Tile>() {
        let mut i = 0u32;
        #[unroll(F::UNROLL)]
        while i < 8 {
            i += 1;
        }
    }
}

#[cuda_module]
mod kernels {
    use super::*;

    /// Generic kernel whose launch bounds are computed from `F::MAX_THREADS`.
    #[kernel]
    #[launch_bounds(F::MAX_THREADS * 2)]
    #[launch_contract(domain = 1)]
    pub fn tiled<F: Tile>() {}
}

/// Read the maximum thread count recorded in the generated host contract.
fn max_threads<F: Tile>() -> u32 {
    match <kernels::__tiled_CudaKernel<F> as KernelLaunchContract>::SPEC.block() {
        BlockRequirement::MaxThreads(max) => max,
        BlockRequirement::Exact(_) => panic!("unexpected exact block"),
    }
}

/// Generic host code: `F: Tile` is the only bound it needs.
fn prepare<F: Tile>(
    module: &kernels::LoadedModule,
) -> Result<cuda_core::PreparedLaunch<kernels::__tiled_CudaKernel<F>>, LaunchContractError> {
    module.prepare_tiled::<F>(LaunchConfig1D::new(1, F::MAX_THREADS, 0))
}

/// Entry point checking generic host launch contract bounds and shadowed paths.
fn main() {
    assert_eq!(max_threads::<Small>(), 128);
    assert_eq!(max_threads::<Wide>(), 512);
    let _ = prepare::<Small>;
    let _ = prepare::<Wide>;
    let _ = standalone::<Small>;
    let _ = shadowed_scope::shadowed::<Small>;
}
