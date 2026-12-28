/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pinned consumer contracts, source validation, and executable GPU module packaging.

use crate::{
    MlirAttribute, MlirBlock, MlirBlockId, MlirModule, MlirOperation, MlirRegion,
    TranslationConfig, TranslationError, TranslationRegistry,
    translate_module as translate_pliron_module,
};
use dialect_cute::smem_mma_ops::{CuteNvfp4MmaAtomOp, CuteTiledGemmOp};
use pliron::{
    builtin::ops::ModuleOp, context::Context, linked_list::ContainsLinkedList, op::Op,
    operation::Operation,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{
    register_builtin_pack, register_cute_cutlass_profile_pack, register_cute_gemm_pack,
    register_cute_sm100_pack, register_mir_core_pack, register_nvvm_cluster_pack,
    register_nvvm_sreg_pack, register_nvvm_tcgen05_pack,
};

/// Everything that makes one textual MLIR contract reproducible.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportManifest {
    /// Stable consumer-profile identity used to distinguish mapping contracts.
    pub profile: String,
    /// Version of the cuda-oxide MLIR exporter that produced the artifact.
    pub exporter_version: String,
    /// Exact Pliron revision whose source IR contract was translated.
    pub pliron_revision: String,
    /// Published upstream printer version and local compatibility adapter revision.
    pub interop_revision: String,
    /// Pinned CUTLASS compiler release expected to accept this target MLIR.
    pub consumer_revision: String,
    /// LLVM/MLIR major version defining the target dialect syntax.
    pub llvm_major: u32,
    /// Validated GPU architecture used for source capability checks and compilation.
    pub gpu_arch: String,
    /// Target pointer representation, currently opaque LLVM pointers.
    pub pointer_model: String,
    /// Bit width used for target index values.
    pub index_bits: u32,
}

impl ExportManifest {
    /// Serialize the complete reproducibility manifest as indented JSON.
    pub fn to_pretty_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Failure to validate, register, or package a source module for the selected consumer.
#[derive(Debug, Error)]
pub enum ProfileError {
    /// A mapping registration or generic translation failure.
    #[error(transparent)]
    Registry(
        #[doc = "Underlying registration or generic translation diagnostic."]
        #[from]
        TranslationError,
    ),
    /// The shared high-level CuTe verifier rejected the source module.
    #[error("CuTe source validation failed before MLIR translation: {0}")]
    CuteSemantics(#[doc = "Diagnostic from the shared CuTe source verifier."] String),
    /// The selected profile rejected a source instruction or metadata contract.
    #[error("primitives source validation failed: {0}")]
    SourceValidation(#[doc = "Reason the source violates the selected profile's contract."] String),
    /// The translated module could not be packaged for CUTLASS binary emission.
    #[error("could not build CUTLASS's executable GPU module envelope: {0}")]
    ExecutableEnvelope(
        #[doc = "Reason a valid executable module envelope could not be constructed."] String,
    ),
    /// The requested target architecture has no reviewed profile.
    #[error("unsupported GPU architecture `{0}` for this MLIR profile")]
    UnsupportedArchitecture(
        #[doc = "Unrecognized or unreviewed target architecture spelling."] String,
    ),
}

/// A pinned target contract plus the mapping packs that implement it.
pub trait MlirConsumerProfile {
    /// Return the stable profile identity used in diagnostics and cache manifests.
    fn name(&self) -> &'static str;
    /// Describe the exact exporter, source IR, consumer, and target contract.
    fn manifest(&self) -> ExportManifest;
    /// Register the profile's reviewed mappings exactly once and seal the resulting registry.
    fn build_registry(&self) -> Result<TranslationRegistry, ProfileError>;

    /// Check profile-specific source rules before any target text is built.
    fn verify_source_module(&self, ctx: &Context, module: &ModuleOp) -> Result<(), ProfileError>;

    /// Configure generic translation diagnostics with this profile's identity.
    fn translation_config(&self) -> TranslationConfig {
        TranslationConfig::new(self.name())
    }

    /// Validate the shared high-level module, then translate it.
    fn translate_module(
        &self,
        ctx: &Context,
        module: &ModuleOp,
    ) -> Result<MlirModule, ProfileError> {
        self.verify_source_module(ctx, module)?;
        let registry = self.build_registry()?;
        Ok(translate_pliron_module(
            ctx,
            module,
            &registry,
            &self.translation_config(),
        )?)
    }
}

/// CuTe mappings supported by the pinned CUTLASS 4.8.1 compiler.
///
/// Each CUTLASS release needs its own profile until its syntax, generated code,
/// and runtime behavior have passed validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutlassFullCuteMlir22 {
    /// Validated GPU architecture used for source capability checks and compilation.
    gpu_arch: String,
}

impl CutlassFullCuteMlir22 {
    /// Exact CUTLASS compiler release defining this profile's accepted dialects.
    pub const CONSUMER_REVISION: &'static str = "cutlass-compiler-v4.8.1";
    /// Exact Pliron revision defining this profile's source IR contract.
    pub const PLIRON_REVISION: &'static str = "435536c8611af34c48c8f73d78e77894a05d103d";

    /// Accept only sm_100a, sm_103a, sm_107a, sm_120a or sm_121a, whose mappings have been validated for this consumer.
    pub fn new(gpu_arch: impl Into<String>) -> Result<Self, ProfileError> {
        let gpu_arch = gpu_arch.into();
        if !matches!(
            gpu_arch.as_str(),
            "sm_100a" | "sm_103a" | "sm_107a" | "sm_120a" | "sm_121a"
        ) {
            return Err(ProfileError::UnsupportedArchitecture(gpu_arch));
        }
        Ok(Self { gpu_arch })
    }
}

impl MlirConsumerProfile for CutlassFullCuteMlir22 {
    fn name(&self) -> &'static str {
        "cutlass-full-cute-mlir22"
    }

    fn manifest(&self) -> ExportManifest {
        ExportManifest {
            profile: self.name().into(),
            exporter_version: env!("CARGO_PKG_VERSION").into(),
            pliron_revision: Self::PLIRON_REVISION.into(),
            interop_revision: crate::INTEROP_REVISION.into(),
            consumer_revision: Self::CONSUMER_REVISION.into(),
            llvm_major: 22,
            gpu_arch: self.gpu_arch.clone(),
            pointer_model: "opaque".into(),
            index_bits: 64,
        }
    }

    fn build_registry(&self) -> Result<TranslationRegistry, ProfileError> {
        let mut registry = TranslationRegistry::new();
        register_builtin_pack(&mut registry)?;
        register_mir_core_pack(&mut registry)?;
        register_nvvm_sreg_pack(&mut registry)?;
        register_nvvm_tcgen05_pack(&mut registry)?;
        register_nvvm_cluster_pack(&mut registry)?;
        crate::register_nvvm_sm120_pack(&mut registry)?;
        crate::register_nvvm_sync_restrict_pack(&mut registry)?;
        crate::nvvm::numeric::register_nvvm_profile_numeric_pack(&mut registry, &self.gpu_arch)?;
        register_cute_cutlass_profile_pack(&mut registry)?;
        register_cute_gemm_pack(&mut registry)?;
        register_cute_sm100_pack(&mut registry)?;
        crate::register_cute_attention_pack(&mut registry)?;
        crate::cute::register_cute_sm100_attention_pack(&mut registry)?;
        registry.seal();
        Ok(registry)
    }

    fn verify_source_module(&self, ctx: &Context, module: &ModuleOp) -> Result<(), ProfileError> {
        // Both backends check the same CuTe operation graph and tensor origins
        // before generating code. Verification leaves the module unchanged.
        dialect_cute::verify::verify_cute_semantics(ctx, module.get_operation())
            .map_err(|error| ProfileError::CuteSemantics(error.to_string()))?;
        verify_nvvm_architecture(ctx, module, &self.gpu_arch)
    }

    fn translate_module(
        &self,
        ctx: &Context,
        module: &ModuleOp,
    ) -> Result<MlirModule, ProfileError> {
        self.verify_source_module(ctx, module)?;
        let registry = self.build_registry()?;
        let mut target =
            translate_pliron_module(ctx, module, &registry, &self.translation_config())?;
        add_cutlass_executable_envelope(&mut target).map_err(ProfileError::ExecutableEnvelope)?;
        Ok(target)
    }
}

/// SM12x consumer Blackwell targets: sm_120a and sm_121a (GB10) share the
/// SM120 instruction set used here (PTX ISA: `mma` block scaling and the FP4
/// `ldmatrix` formats are sm_120a and later in the sm_12x family; no tcgen05).
pub(crate) fn is_sm12x(gpu_arch: &str) -> bool {
    matches!(gpu_arch, "sm_120a" | "sm_121a")
}

/// Check target requirements for both semantic CuTe operations and raw NVVM
/// intrinsics before translating any operation.
pub(crate) fn verify_nvvm_architecture(
    ctx: &Context,
    module: &ModuleOp,
    gpu_arch: &str,
) -> Result<(), ProfileError> {
    let mut pending = vec![module.get_operation()];
    while let Some(ptr) = pending.pop() {
        let id = Operation::get_opid(ptr, ctx);
        if is_sm12x(gpu_arch) && id.to_string().starts_with("nvvm.tcgen05") {
            return Err(ProfileError::SourceValidation(format!(
                "TCGen05 is unsupported on {gpu_arch}"
            )));
        }
        if gpu_arch != "sm_107a"
            && id == dialect_cute::sm100_ops::CuteSm107BlockScaledGemmOp::get_opid_static()
        {
            return Err(ProfileError::SourceValidation(
                "SM107 MXF8F6F4 block-scaled MMA requires sm_107a".into(),
            ));
        }
        // Both CuTe mappings emit SM120.block_scaled directly, without an
        // intervening NVVM register MMA for the check below to inspect.
        if !is_sm12x(gpu_arch)
            && (id == CuteTiledGemmOp::get_opid_static()
                || id == CuteNvfp4MmaAtomOp::get_opid_static())
        {
            return Err(ProfileError::SourceValidation(format!(
                "{id} requires sm_120a or sm_121a, got {gpu_arch}"
            )));
        }
        if !is_sm12x(gpu_arch)
            && id == dialect_nvvm::ops::RegisterMmaOp::get_opid_static()
            && dialect_nvvm::ops::RegisterMmaOp::new(ptr)
                .get_attr_nvvm_register_mma_kind(ctx)
                .as_deref()
                == Some(&dialect_nvvm::ops::RegisterMmaKindAttr::Mxf4)
        {
            return Err(ProfileError::SourceValidation(
                "MXF4 register MMA requires sm_120a or sm_121a".into(),
            ));
        }
        for region in ptr.deref(ctx).regions() {
            for block in region.deref(ctx).iter(ctx) {
                pending.extend(block.deref(ctx).iter(ctx));
            }
        }
    }
    Ok(())
}

/// CUTLASS's binary pass only serializes `gpu.module` operations. Keeping device
/// functions at the top level is syntactically valid but makes the compiler
/// return success without producing PTX or a cubin, so the profile always
/// builds the executable envelope itself.
pub(crate) fn add_cutlass_executable_envelope(module: &mut MlirModule) -> Result<(), String> {
    if module.root.name != "builtin.module" {
        return Err(format!(
            "expected builtin.module root, got {}",
            module.root.name
        ));
    }
    if module.root.regions.len() != 1 || module.root.regions[0].blocks.len() != 1 {
        return Err("builtin.module must contain exactly one top-level block".into());
    }

    let gpu_block_id = next_block_id(&module.root)?;
    let root_block = &mut module.root.regions[0].blocks[0];
    let mut device_operations = std::mem::take(&mut root_block.operations);
    crate::mir::shared::hoist_shared_globals(&mut device_operations)?;

    let mut gpu_module = MlirOperation::new("gpu.module")?;
    gpu_module
        .properties
        .insert("sym_name".into(), MlirAttribute::String("kernels".into()));
    gpu_module.regions.push(MlirRegion {
        blocks: vec![MlirBlock {
            id: gpu_block_id,
            arguments: vec![],
            operations: device_operations,
        }],
    });
    gpu_module.location = module.root.location.clone();

    // The source module name is useful before translation, while CUTLASS's runtime
    // contract names the serialized device module `kernels`.
    module.root.properties.remove("sym_name");
    module
        .root
        .attributes
        .insert("gpu.container_module".into(), MlirAttribute::Unit);
    root_block.operations.push(gpu_module);
    Ok(())
}

/// Choose a fresh block identifier beyond every block already present in the module.
fn next_block_id(operation: &MlirOperation) -> Result<MlirBlockId, String> {
    /// Walk nested regions to update the largest existing block identifier.
    fn visit(operation: &MlirOperation, maximum: &mut u64) {
        for region in &operation.regions {
            for block in &region.blocks {
                *maximum = (*maximum).max(block.id.0);
                for operation in &block.operations {
                    visit(operation, maximum);
                }
            }
        }
    }

    let mut maximum = 0;
    visit(operation, &mut maximum);
    maximum
        .checked_add(1)
        .map(MlirBlockId)
        .ok_or_else(|| "MLIR block id space is exhausted".into())
}

/// Keep the operation-mapping goldens focused on their mapping pack. The
/// executable envelope has its own structural tests below and in the
/// production-shaped integration fixture.
#[cfg(test)]
pub(crate) fn render_mapping_module_without_cutlass_envelope(
    module: &MlirModule,
    source_name: &str,
) -> String {
    let mut unwrapped = module.clone();
    let gpu_module = &module.root.regions[0].blocks[0].operations[0];
    assert_eq!(gpu_module.name, "gpu.module");
    unwrapped.root.regions[0].blocks[0].operations =
        gpu_module.regions[0].blocks[0].operations.clone();
    unwrapped.root.attributes.remove("gpu.container_module");
    unwrapped
        .root
        .properties
        .insert("sym_name".into(), MlirAttribute::String(source_name.into()));
    crate::render_module(&unwrapped).unwrap()
}

/// Compare mapping goldens modulo SSA and block spelling, retaining each binding's identity.
#[cfg(test)]
pub(crate) fn normalize_mlir_identifiers(text: &str) -> String {
    use std::collections::HashMap;

    let mut values = HashMap::new();
    let mut blocks = HashMap::new();
    let mut normalized = String::new();
    let mut characters = text.chars().peekable();
    let mut quoted = false;
    let mut escaped = false;
    while let Some(character) = characters.next() {
        if quoted {
            normalized.push(character);
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                quoted = false;
            }
        } else if character == '"' {
            quoted = true;
            normalized.push(character);
        } else if matches!(character, '%' | '^') {
            let mut name = String::new();
            while let Some(next) = characters.peek().copied() {
                if !next.is_ascii_alphanumeric() && !matches!(next, '_' | '.' | '$' | '-') {
                    break;
                }
                name.push(characters.next().unwrap());
            }
            if name.is_empty() {
                normalized.push(character);
                continue;
            }
            let names = if character == '%' {
                &mut values
            } else {
                &mut blocks
            };
            let next = names.len();
            let index = names.entry(name).or_insert(next);
            normalized.push(character);
            normalized.push_str(&index.to_string());
        } else {
            normalized.push(character);
        }
    }
    normalized
}

#[cfg(test)]
mod tests {
    //! Profile manifest, architecture rejection, and immutable-source verification checks.

    use super::*;
    use pliron::{builtin::op_interfaces::SingleBlockRegionInterface, identifier::Identifier};

    /// Alpha-renaming must not erase changed operands, block references, or string contents.
    #[test]
    fn golden_normalization_preserves_binding_identity_and_strings() {
        let original = "%x = op(%a, %a) [^x, ^next] {note = \"%x ^next\"}";
        let renamed = "%r = op(%input, %input) [^entry, ^exit] {note = \"%x ^next\"}";
        assert_eq!(
            normalize_mlir_identifiers(original),
            normalize_mlir_identifiers(renamed)
        );
        for changed in [
            "%r = op(%input, %other) [^entry, ^exit] {note = \"%x ^next\"}",
            "%r = op(%input, %input) [^entry, ^entry] {note = \"%x ^next\"}",
            "%r = op(%input, %input) [^entry, ^exit] {note = \"%r ^exit\"}",
        ] {
            assert_ne!(
                normalize_mlir_identifiers(original),
                normalize_mlir_identifiers(changed)
            );
        }
    }

    /// Check manifest JSON records the pinned consumer/LLVM contract and the registry is sealed.
    #[test]
    fn profile_is_exact_and_machine_readable() {
        let profile = CutlassFullCuteMlir22::new("sm_120a").unwrap();
        let json = profile.manifest().to_pretty_json().unwrap();

        assert!(json.contains(CutlassFullCuteMlir22::CONSUMER_REVISION));
        assert!(json.contains(CutlassFullCuteMlir22::PLIRON_REVISION));
        assert!(json.contains(crate::INTEROP_REVISION));
        assert!(json.contains("\"llvm_major\": 22"));
        assert!(profile.build_registry().unwrap().is_sealed());
    }

    /// Accept each reviewed target, including B300 sm_103a and Rubin sm_107a.
    #[test]
    fn profile_accepts_the_reviewed_architectures() {
        for arch in ["sm_100a", "sm_103a", "sm_107a", "sm_120a", "sm_121a"] {
            assert_eq!(
                CutlassFullCuteMlir22::new(arch)
                    .unwrap()
                    .manifest()
                    .gpu_arch,
                arch
            );
        }
    }

    /// Reject a target without a reviewed CUTLASS mapping profile.
    #[test]
    fn profile_rejects_an_unproved_architecture() {
        assert!(matches!(
            CutlassFullCuteMlir22::new("sm_90a"),
            Err(ProfileError::UnsupportedArchitecture(arch)) if arch == "sm_90a"
        ));
    }

    /// Both tiled scale formats lower to SM120 block-scaled warp MMA.
    #[test]
    fn tiled_gemm_requires_sm12x() {
        let mut ctx = Context::new();
        dialect_mir::register(&mut ctx);
        dialect_cute::register(&mut ctx);
        let module = ModuleOp::new(&mut ctx, "tiled".try_into().unwrap());
        // Isolate the architecture walk from the separate shared-MMA provenance
        // verifier. Only the operation identity is needed for target selection.
        let gemm = Operation::new(
            &mut ctx,
            CuteTiledGemmOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            0,
        );
        module.append_operation(&mut ctx, gemm, 0);
        for arch in ["sm_120a", "sm_121a"] {
            verify_nvvm_architecture(&ctx, &module, arch).unwrap();
        }
        for arch in ["sm_100a", "sm_103a", "sm_107a"] {
            let err = verify_nvvm_architecture(&ctx, &module, arch).unwrap_err();
            assert!(
                matches!(err, ProfileError::SourceValidation(ref reason)
                if reason.contains("cute.tiled_gemm") && reason.contains(arch)),
                "{err}"
            );
        }
    }

    /// A standalone atom nested in a MIR function must obey the same target
    /// restriction even though it does not use a shared-memory tiled plan.
    #[test]
    fn nvfp4_mma_atom_requires_sm12x() {
        use dialect_mir::{
            ops::{MirFuncOp, MirReturnOp},
            types::MirArrayType,
        };
        use pliron::{
            basic_block::BasicBlock,
            builtin::{
                attributes::TypeAttr,
                op_interfaces::SymbolOpInterface,
                types::{FP32Type, FunctionType, IntegerType, Signedness},
            },
        };

        let ctx = &mut Context::new();
        dialect_mir::register(ctx);
        dialect_cute::register(ctx);
        let module = ModuleOp::new(ctx, "nvfp4".try_into().unwrap());
        let u32_ty = IntegerType::get(ctx, 32, Signedness::Unsigned).into();
        let f32_ty = FP32Type::get(ctx).into();
        let c = MirArrayType::get(ctx, f32_ty, 4).into();
        let a = MirArrayType::get(ctx, u32_ty, 4).into();
        let b = MirArrayType::get(ctx, u32_ty, 2).into();
        let types = vec![c, a, b, u32_ty, u32_ty];
        let signature = FunctionType::get(ctx, types.clone(), vec![c]);
        let func = Operation::new(
            ctx,
            MirFuncOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            1,
        );
        MirFuncOp::new(ctx, func, TypeAttr::new(signature.into()))
            .set_symbol_name(ctx, "atom".try_into().unwrap());
        module.append_operation(ctx, func, 0);
        let block = BasicBlock::new(ctx, None, types);
        block.insert_at_back(func.deref(ctx).get_region(0), ctx);
        let args = block.deref(ctx).arguments().collect::<Vec<_>>();
        let atom = CuteNvfp4MmaAtomOp::new(ctx, args[0], args[1], args[2], args[3], args[4]);
        atom.get_operation().insert_at_back(block, ctx);
        Operation::new(
            ctx,
            MirReturnOp::get_concrete_op_info(),
            vec![],
            vec![atom.accumulator(ctx)],
            vec![],
            0,
        )
        .insert_at_back(block, ctx);

        for arch in ["sm_120a", "sm_121a"] {
            let profile = CutlassFullCuteMlir22::new(arch).unwrap();
            let target = profile.translate_module(ctx, &module).unwrap();
            let text = crate::render_module(&target).unwrap();
            assert!(
                text.contains("cute_nvgpu.arch.mma.SM120.block_scaled"),
                "{text}"
            );
        }
        for arch in ["sm_100a", "sm_103a", "sm_107a"] {
            let profile = CutlassFullCuteMlir22::new(arch).unwrap();
            let err = profile.verify_source_module(ctx, &module).unwrap_err();
            assert!(
                matches!(err, ProfileError::SourceValidation(ref reason)
                if reason.contains("cute.nvfp4_mma_atom") && reason.contains(arch)),
                "{err}"
            );
        }
    }

    /// Check whole-module verification accepts immutable access without rewriting source IR.
    #[test]
    fn profile_verifies_the_live_module_through_an_immutable_context() {
        let mut ctx = Context::new();
        dialect_mir::register(&mut ctx);
        dialect_cute::register(&mut ctx);
        let module = ModuleOp::new(&mut ctx, Identifier::try_from("immutable_verify").unwrap());

        let immutable_ctx = &ctx;
        CutlassFullCuteMlir22::new("sm_120a")
            .unwrap()
            .verify_source_module(immutable_ctx, &module)
            .unwrap();
    }
}
