/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Isolated diagnostic MLIR export profile (`cuda-device-diag-mlir22`) for offline
//! static analysis and cross-checking of native `cuda_device` SIMT kernels.
//!
//! Normal `cuda-oxide` SIMT kernels always compile through the native LLVM/PTX
//! pipeline (`mir-transforms -> mir-lower -> LLVM -> PTX`). Production CUTLASS
//! profiles (`cutlass-full-cute-mlir22` and `cutlass-primitives-mlir22`) reject
//! raw `cuda_device` constructs so they never become a second compilation path.
//!
//! Selecting `CUDA_OXIDE_MLIR_PROFILE=cuda-device-diag-mlir22` explicitly admits
//! the quarantined `cuda_device` mappings needed to feed SIMT kernels into offline
//! MLIR static checkers (such as `cutlass-opt --nvvm-diag=async-contracts=core`).

use crate::{
    CutlassFullCuteMlir22, ExportManifest, MlirAttribute, MlirConsumerProfile, MlirModule,
    MlirOperation, MlirType, OperationInput, OperationTranslation, ProfileError, TranslationError,
    TranslationRegistry, TranslationSession, translate_module, verify_primitives_source,
};
use dialect_nvvm::ops::CpAsyncWaitAllOp;
use pliron::{
    builtin::ops::ModuleOp,
    common_traits::Verify,
    context::{Context, Ptr},
    operation::Operation,
};

/// Quarantined MLIR export profile for offline `cuda_device` static analysis and cross-checking.
///
/// Extends the shared MIR and NVVM primitives subset with raw `cuda_device` synchronization,
/// async-copy, multicast TMA, and `tcgen05` operations while keeping them excluded from
/// `CutlassFullCuteMlir22` and `CutlassPrimitivesMlir22`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceDiagMlir22 {
    /// Validated CUDA target architecture (`sm_90a`, `sm_100a`, `sm_103a`, `sm_107a`, `sm_120a`, or `sm_121a`)
    /// recorded in the export manifest and checked against NVVM architecture floors.
    gpu_arch: String,
}

impl CudaDeviceDiagMlir22 {
    /// Stable profile identifier read from `CUDA_OXIDE_MLIR_PROFILE` and written into
    /// the exported MLIR manifest header.
    pub const NAME: &'static str = "cuda-device-diag-mlir22";

    /// Construct a diagnostic profile for a supported Hopper or Blackwell architecture.
    /// Rejects pre-Hopper or unknown SM strings before translation runs.
    pub fn new(gpu_arch: impl Into<String>) -> Result<Self, ProfileError> {
        let gpu_arch = gpu_arch.into();
        if !matches!(
            gpu_arch.as_str(),
            "sm_90a" | "sm_100a" | "sm_103a" | "sm_107a" | "sm_120a" | "sm_121a"
        ) {
            return Err(ProfileError::UnsupportedArchitecture(gpu_arch));
        }
        Ok(Self { gpu_arch })
    }
}

impl MlirConsumerProfile for CudaDeviceDiagMlir22 {
    /// Return the canonical profile name (`"cuda-device-diag-mlir22"`) used by build caching
    /// and the CUTLASS Backend-B manifest check.
    fn name(&self) -> &'static str {
        Self::NAME
    }

    /// Build the pinned MLIR 22 export manifest with opaque pointers, 64-bit indices,
    /// and this profile's validated GPU architecture.
    fn manifest(&self) -> ExportManifest {
        ExportManifest {
            profile: Self::NAME.into(),
            exporter_version: env!("CARGO_PKG_VERSION").into(),
            pliron_revision: CutlassFullCuteMlir22::PLIRON_REVISION.into(),
            interop_revision: crate::INTEROP_REVISION.into(),
            consumer_revision: CutlassFullCuteMlir22::CONSUMER_REVISION.into(),
            llvm_major: 22,
            gpu_arch: self.gpu_arch.clone(),
            pointer_model: "opaque".into(),
            index_bits: 64,
        }
    }

    /// Assemble and seal the translation registry combining shared MIR/NVVM packs with
    /// [`register_cuda_device_diag_pack`].
    fn build_registry(&self) -> Result<TranslationRegistry, ProfileError> {
        let mut r = TranslationRegistry::new();
        let numeric_arch = if self.gpu_arch == "sm_90a" {
            "sm_100a"
        } else {
            self.gpu_arch.as_str()
        };
        crate::register_builtin_pack(&mut r)?;
        crate::register_mir_core_pack(&mut r)?;
        crate::mir::shared::register_dynamic_shared(&mut r)?;
        crate::register_nvvm_sreg_pack(&mut r)?;
        crate::register_nvvm_tcgen05_pack(&mut r)?;
        crate::register_nvvm_cluster_pack(&mut r)?;
        crate::register_nvvm_sync_restrict_pack(&mut r)?;
        crate::nvvm::numeric::register_nvvm_profile_numeric_pack(&mut r, numeric_arch)?;
        crate::register_nvvm_sm120_pack(&mut r)?;
        register_cuda_device_diag_pack(&mut r)?;
        r.seal();
        Ok(r)
    }

    /// Verify that the source module contains no `cute.*` IR and satisfies all NVVM
    /// minimum-architecture floors for `self.gpu_arch`.
    fn verify_source_module(&self, ctx: &Context, module: &ModuleOp) -> Result<(), ProfileError> {
        verify_primitives_source(ctx, module)?;
        crate::profile::verify_nvvm_architecture(ctx, module, &self.gpu_arch)
    }

    /// Verify the source module, run operation/type translation, and wrap device kernels
    /// in the `gpu.module` envelope expected by `cutlass-opt`.
    fn translate_module(
        &self,
        ctx: &Context,
        module: &ModuleOp,
    ) -> Result<MlirModule, ProfileError> {
        self.verify_source_module(ctx, module)?;
        let mut target = translate_module(
            ctx,
            module,
            &self.build_registry()?,
            &self.translation_config(),
        )?;
        crate::profile::add_cutlass_executable_envelope(&mut target)
            .map_err(ProfileError::ExecutableEnvelope)?;
        Ok(target)
    }
}

/// Register the quarantined `cuda_device` operations admitted only under [`CudaDeviceDiagMlir22`].
///
/// Covers `nvvm.barrier0`, raw `tcgen05_mma_f16` (`cg1`/`cg2`), `tcgen05_commit_shared_cluster`
/// (`cg1`/`cg2`), `cp_async_cg_16`, `cp_async_wait_all`, and 1-CTA 2D multicast TMA loads.
pub fn register_cuda_device_diag_pack(
    registry: &mut TranslationRegistry,
) -> Result<(), TranslationError> {
    crate::nvvm::cluster::register_diag_cluster_ops(registry)?;
    crate::nvvm::tcgen05::register_diag_tcgen05_ops(registry)?;
    crate::nvvm::numeric::register_diag_numeric_ops(registry)?;
    crate::nvvm::sm120::register_diag_sm120_ops(registry)?;
    registry.register_operation::<CpAsyncWaitAllOp>(CpAsyncWaitAllTranslation)?;
    Ok(())
}

/// Translate `cp.async.wait_all` (`v1:i0095`) into its PTX-equivalent commit and zero-group wait.
///
/// PTX defines `cp.async.wait_all` as committing all prior `cp.async` copies and waiting until zero
/// groups remain in flight (`nvvm.cp.async.commit.group` followed by `nvvm.cp.async.wait.group 0`).
struct CpAsyncWaitAllTranslation;

impl OperationTranslation for CpAsyncWaitAllTranslation {
    /// Verify `nvvm.cp_async_wait_all` (`v1:i0095`) with zero operands/results and emit
    /// `nvvm.cp.async.commit.group` followed by `nvvm.cp.async.wait.group 0`.
    fn translate(
        &self,
        ctx: &Context,
        source: Ptr<Operation>,
        mut input: OperationInput,
        _session: &mut TranslationSession<'_>,
    ) -> Result<Vec<MlirOperation>, String> {
        CpAsyncWaitAllOp::new(source)
            .verify(ctx)
            .map_err(|e| e.to_string())?;
        let marker = input.attributes.remove("cuda_oxide_intrinsic_marker");
        if marker != Some(MlirAttribute::String("v1:i0095".into())) {
            return Err(format!(
                "expected intrinsic marker v1:i0095, got {marker:?}"
            ));
        }
        if !input.operands.is_empty()
            || !input.results.is_empty()
            || !input.attributes.is_empty()
            || !input.regions.is_empty()
            || !input.successors.is_empty()
        {
            return Err("cp.async.wait_all accepts no operands, results, or attributes".into());
        }
        let mut commit = MlirOperation::new("nvvm.cp.async.commit.group")?;
        commit.location = input.location.clone();
        let mut wait = MlirOperation::new("nvvm.cp.async.wait.group")?;
        wait.location = input.location;
        wait.properties.insert(
            "n".into(),
            MlirAttribute::Integer {
                value: 0.into(),
                ty: MlirType::Integer(32),
            },
        );
        Ok(vec![commit, wait])
    }
}
