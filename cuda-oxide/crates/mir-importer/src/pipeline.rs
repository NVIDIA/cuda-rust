/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Compilation pipeline: MIR → `dialect-mir` → LLVM dialect → LLVM IR → PTX.
//!
//! Orchestrates the full compilation flow from collected MIR functions to
//! executable PTX code.
//!
//! # Pipeline Steps
//!
//! ```text
//! MIR -> dialect-mir -> verify -> mem2reg -> annotated loop unroll
//!     -> LLVM dialect -> LLVM IR -> PTX
//! ```
//!
//! Builds with variable debug information skip `mem2reg` and loop unrolling so
//! source variables remain in stable stack slots.
//!
//! # GPU Target Selection
//!
//! The pipeline auto-detects GPU features in the generated LLVM IR and selects
//! an appropriate target:
//!
//! | Feature                       | Target  | Architecture         |
//! |-------------------------------|---------|----------------------|
//! | tcgen05/TMEM                  | sm_100a | Blackwell datacenter |
//! | TMA multicast                 | sm_100a | Blackwell datacenter |
//! | WGMMA                         | sm_90a  | Hopper only          |
//! | TMA/mbarrier                  | sm_100  | Hopper+ compatible   |
//! | bf16x2 add/sub/mul            | sm_90   | Hopper+ compatible   |
//! | other bf16x2 ALU              | sm_80   | Ampere+ compatible   |
//! | INT8 `mma.m16n8k32`           | sm_80   | PTX 7.0+             |
//! | `cp.async` (non-bulk)         | sm_80   | Ampere+              |
//! | Basic CUDA                    | sm_80   | Ampere+ (max compat) |
//!
//! Override with `CUDA_OXIDE_TARGET=<target>` environment variable.

use cuda_oxide_codegen::__private::{
    BackendOptions, DeviceBackend, ModuleArtifactKind, ModulePipelineRequest, OutputFiles,
    PipelineTrace, append_to_module, compile_translated_module, verify_operation,
};
pub use cuda_oxide_codegen::__private::{
    DeviceArchHint, DeviceExternAttrs, DeviceExternDecl, HintLocation, HintWarning, PipelineError,
};
use llvm_export::export::DebugKind;
pub use llvm_export::export::DeviceExternType;
use llvm_export::ops::{DebugGlobalVariableInfo, DebugSourcePosition};
use pliron::builtin::op_interfaces::SymbolOpInterface;
use pliron::context::Context;
use pliron::identifier::Legaliser;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::printable::Printable;
use pliron::r#type::Typed;
use rustc_public::mir::mono::Instance;
use rustc_public::ty::Ty;
use std::collections::BTreeMap;
use std::path::Path;

fn stderr_pipeline_trace(message: &str) {
    eprintln!("{message}");
}

/// A function collected for GPU compilation.
///
/// Represents a monomorphized function instance that will be translated to PTX.
/// For generic functions like `add::<f32>`, the instance contains the concrete
/// type substitutions.
#[derive(Debug, Clone)]
pub struct CollectedFunction {
    /// The monomorphized stable_mir instance (includes concrete generic args).
    pub instance: Instance,
    /// Number of blocks in the rustc MIR body from which `instance.body()` is
    /// converted. The importer verifies that conversion preserved the CFG.
    pub rustc_mir_block_count: usize,
    /// Exact per-block rustc successors for this monomorphized instance under
    /// CUDA Oxide's device runtime-check policy.
    pub rustc_mono_successors: Vec<Vec<usize>>,
    /// True if this is a GPU kernel entry point (has `#[kernel]` attribute).
    pub is_kernel: bool,
    /// The name to export in PTX. For kernels, this is the user-visible name.
    pub export_name: String,
    /// rustc MIR source-scope data used to build inlined debug scopes.
    pub debug_source_scopes: Option<llvm_export::ops::DebugSourceScopeMap>,
    /// rustc's statement-level debug assignments, aligned with stable MIR.
    ///
    /// Stable MIR omits these records, so the codegen bridge carries them in a
    /// sidecar. Full debug uses supported events to keep affected pointer values
    /// in stack slots; other modes emit no extra code.
    pub statement_debug_info: Option<StatementDebugInfoMap>,
    /// The function's `#[inline]` request from rustc's `CodegenFnAttrs`. The
    /// stable_mir API does not expose inline attributes, so this is queried via
    /// `rustc_middle::TyCtxt::codegen_fn_attrs` in `rustc-codegen-cuda` and
    /// threaded through.
    ///
    /// `mir-lower` turns the request into the matching LLVM function attribute
    /// on the definition, so the matched LLVM middle-end (`opt -O2`) honors it
    /// before PTX generation; no separate inliner pass is added. This keeps
    /// helper boundaries, `#[inline(never)]` ones included, from depending
    /// entirely on optimizer heuristics.
    pub inline: Option<dialect_mir::attributes::InlineIntentAttr>,
    /// RDC mode: linkage other than the one ordinary definition. Set for a
    /// function that another crate owns (only the signature is translated,
    /// the module declares it) and for an instance of a generic `#[device]`
    /// function that several crates emit (weak). `None` means this crate
    /// owns the one definition.
    pub linkage: Option<dialect_mir::ops::MirFuncLinkage>,
}

/// Per-function statement debug records aligned with the stable MIR body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatementDebugInfoMap {
    /// One entry per MIR basic block, in block-index order.
    pub blocks: Vec<StatementDebugInfoBlock>,
}

/// Debug records attached to one MIR basic block.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatementDebugInfoBlock {
    /// Records emitted immediately before each primary statement. The vector
    /// length must equal the corresponding stable MIR statement count.
    pub before_statements: Vec<Vec<StatementDebugInfo>>,
    /// Records emitted after the last statement and immediately before the
    /// block terminator.
    pub before_terminator: Vec<StatementDebugInfo>,
}

/// The subset of rustc's internal `StmtDebugInfo` needed by code generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatementDebugInfo {
    /// At this point, source variables associated with `destination` are
    /// represented by the address of `place`.
    ///
    /// This sidecar preserves rustc's internal statement-debug place directly,
    /// so it may contain `ProjectionElem::Index` even though ordinary
    /// `VarDebugInfoContents::Place` rejects runtime indices.
    AssignRef {
        destination: rustc_public::mir::Local,
        place: rustc_public::mir::Place,
    },
    /// The source variables associated with this local no longer have a valid
    /// value and must be reported as unavailable.
    InvalidAssign {
        destination: rustc_public::mir::Local,
    },
}

/// Device artifact format produced by a successful pipeline run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilationArtifactKind {
    /// Textual PTX assembly, loadable by the CUDA driver.
    Ptx,
    /// Post-`opt` RDC LLVM IR only (`llc` skipped on kernel-less `rlib`s).
    RdcIrOnly,
    /// NVVM-compatible LLVM IR, intended for libNVVM/nvJitLink.
    NvvmIr,
    /// Binary LTOIR, intended for nvJitLink.
    Ltoir,
    /// Final cubin image, loadable by the CUDA driver.
    Cubin,
}

/// Launch bounds attached to one kernel entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLaunchBounds {
    /// Maximum threads per block declared by `#[launch_bounds]`.
    pub max_threads: u32,
    /// Requested minimum resident blocks per SM, when explicitly provided.
    pub min_blocks: Option<u32>,
}

/// Output paths, target, and artifact format from successful compilation.
pub struct CompilationResult {
    /// Path to generated LLVM IR (`.ll` file).
    pub ll_path: std::path::PathBuf,
    /// Path to generated PTX assembly (`.ptx` file).
    pub ptx_path: std::path::PathBuf,
    /// Path to the artifact that should be embedded or consumed by the caller.
    pub artifact_path: std::path::PathBuf,
    /// Format of `artifact_path`.
    pub artifact_kind: CompilationArtifactKind,
    /// GPU target architecture used (e.g., `sm_90a`, `sm_80`).
    pub target: String,
    /// Floating-point contraction policy that later compilation stages must
    /// preserve.
    pub allow_fma_contraction: bool,
    /// Per-kernel source launch bounds preserved for post-link diagnostics.
    pub kernel_launch_bounds: BTreeMap<String, KernelLaunchBounds>,
    /// Loop annotations that could not be honoured, for the frontend to report
    /// as compiler warnings.
    pub warnings: Vec<HintWarning>,
    /// In-memory RDC IR, structured symbol tables, and semantic flags when
    /// `PipelineConfig::rdc` is enabled.
    pub rdc_module: Option<cuda_artifact_finalizer::rdc_image::RdcModuleOutput>,
}

/// Configuration for the compilation pipeline.
pub struct PipelineConfig {
    /// Directory for output files (`.ll`, `.ptx`).
    pub output_dir: std::path::PathBuf,
    /// Base name for output files (e.g., `"kernel"` → `kernel.ll`, `kernel.ptx`).
    pub output_name: String,
    /// Optional exact path for a textual CUTLASS MLIR observation.
    ///
    /// The export observes the prepared semantic module before the selected
    /// backend continuation; failures are compilation errors.
    pub mlir_output: Option<std::path::PathBuf>,
    /// Optional explicit MLIR consumer profile (`CUDA_OXIDE_MLIR_PROFILE`) used when exporting MLIR.
    pub mlir_profile: Option<String>,
    /// Device artifact backend. The ordinary backend remains the default.
    pub device_backend: DeviceBackend,
    /// Print progress messages to stdout.
    pub verbose: bool,
    /// Dump the `dialect-mir` module after translation (for debugging).
    pub show_mir_dialect: bool,
    /// Dump the LLVM dialect module after lowering (for debugging).
    pub show_llvm_dialect: bool,
    /// Emit NVVM IR suitable for libNVVM or other NVVM-compatible tools.
    ///
    /// When true:
    /// - Uses full NVPTX datalayout
    /// - Adds `@llvm.used` to preserve kernels from optimization
    /// - Adds `!nvvm.annotations` for all kernels
    /// - Adds `!nvvmir.version` metadata
    /// - Outputs `.ll` file in NVVM IR format
    ///
    /// The output can be compiled to LTOIR using `nvvmCompileProgram -gen-lto`.
    ///
    /// Pre-Blackwell targets use the legacy LLVM 7 dialect; Blackwell and
    /// newer targets use the modern opaque-pointer dialect. Architecture is
    /// controlled by `target_arch` or `device_arch_hint` (normally populated
    /// by `cargo oxide`). When an ordinary build switches to NVVM IR after
    /// detecting libdevice, the pipeline may instead select the module's
    /// feature-based target floor.
    pub emit_nvvm_ir: bool,
    /// Explicit CUDA target used to choose NVVM IR syntax.
    ///
    /// Normally set by `cargo oxide --arch` or `CUDA_OXIDE_TARGET`.
    pub target_arch: Option<String>,
    /// Human-readable name for whatever set `target_arch`, used when a target
    /// error has to say where the target came from.
    ///
    /// Defaults to `"PipelineConfig::target_arch"`. A caller that read the
    /// target from somewhere the user would recognise sets its own label:
    /// `rustc-codegen-cuda` reads `CUDA_OXIDE_TARGET` itself and says so.
    /// Only meaningful when `target_arch` is `Some`.
    pub target_arch_source: &'static str,
    /// Detected architecture of the local GPU (`CUDA_OXIDE_DEVICE_ARCH`).
    ///
    /// Valid hints are used only when no explicit target is provided; invalid
    /// hints always produce a target-selection error.
    pub device_arch_hint: Option<DeviceArchHint>,
    /// Device debug metadata tier.
    pub debug_kind: DebugKind,
    /// Source identities and semantic types for device statics,
    /// keyed by [`device_static_global_key`]. The shared carrier reuses the
    /// reviewed tagged identity rather than defining a second key domain;
    /// source paths remain display-only because same-leaf block statics can
    /// have identical paths.
    ///
    /// The rustc frontend populates this only for full debug builds. Keeping
    /// the map module-scoped lets every per-function reference receive the
    /// same identity before MIR lowering deduplicates physical globals.
    pub debug_global_variables: BTreeMap<String, DebugGlobalVariableInfo>,
    /// Whether ordinary floating-point multiply/add or multiply/subtract
    /// expressions may contract into fused operations.
    ///
    /// Explicit fused operations, such as `f32::mul_add`, are unaffected.
    pub allow_fma_contraction: bool,
    /// Stable per-compilation identity woven into generated module-scope
    /// symbols (`__shared_mem_*`, `__device_global_*`) and the dynamic
    /// shared-memory pool externs (`__dynamic_smem_*`) during MIR lowering.
    ///
    /// The rustc frontend passes the crate's `StableCrateId` hash so that
    /// bundles from different crates define no common module-scope symbol
    /// when `load_all_ptx_bundles_merged` concatenates their PTX (#1277).
    /// `None` keeps the undecorated historical names.
    pub module_disambiguator: Option<u64>,
    /// RDC mode: each crate emits its own device code once, and the final
    /// host link joins call-connected crates. False is whole-program mode.
    pub rdc: bool,
    /// When `rdc` holds and this crate is a pure `rlib` with no kernels or
    /// tile exports, skip per-crate `llc` after middle-end optimization.
    pub rdc_ir_only: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            output_dir: std::env::current_dir().unwrap_or_else(|_| ".".into()),
            output_name: "kernel".to_string(),
            mlir_output: None,
            mlir_profile: None,
            device_backend: DeviceBackend::Native,
            verbose: true,
            show_mir_dialect: false,
            show_llvm_dialect: false,
            emit_nvvm_ir: false,
            target_arch: None,
            target_arch_source: "PipelineConfig::target_arch",
            device_arch_hint: None,
            debug_kind: DebugKind::Off,
            debug_global_variables: BTreeMap::new(),
            allow_fma_contraction: true,
            module_disambiguator: None,
            rdc: false,
            rdc_ir_only: false,
        }
    }
}

/// Rustc-owned source identity for one static, captured before entering the
/// stable-MIR closure. The semantic type is converted separately inside that
/// closure so it remains the Rust type even when initialized storage later
/// lowers to a physical byte array.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebugGlobalVariableIdentity {
    pub name: String,
    pub namespace: Vec<String>,
    pub declaration: DebugSourcePosition,
    pub is_local_to_unit: bool,
}

/// Return the opaque, per-compilation identity used for one device static.
///
/// `StaticDef::name()` is a display path, not an identity: two same-named
/// statics in sibling blocks can have the same path. For ordinary Rust
/// symbols, rustc's codegen symbol includes the DefPath disambiguator needed
/// to keep those allocations distinct and retains upstream crate identity. An
/// explicit `#[export_name]` is preserved verbatim. The symbol is wrapped in a
/// domain tag so neither form can alias a compiler-made promoted key, then used
/// only as a join key within one compilation; source-facing debug names and
/// namespaces are carried separately.
///
/// A user-named symbol (`#[no_mangle]`, `#[export_name = "..."]`) gets the
/// export domain ([`dialect_mir::ops::encode_exported_rust_static_global_key`]),
/// so lowering emits an ordinary device global under that name for host
/// lookup instead of a generated `__device_global_*` one.
pub fn device_static_global_key(static_def: &rustc_public::mir::mono::StaticDef) -> String {
    let symbol = rustc_public::mir::mono::Instance::from(*static_def)
        .mangled_name()
        .to_string();
    if static_has_user_symbol(static_def) {
        dialect_mir::ops::encode_exported_rust_static_global_key(&symbol)
    } else {
        dialect_mir::ops::encode_rust_static_global_key(&symbol)
    }
}

/// Whether the user fixed the static's linkage name with `#[no_mangle]` or
/// `#[export_name = "..."]`, read from rustc's resolved codegen attributes
/// (the same facts rustc's own symbol naming uses).
fn static_has_user_symbol(static_def: &rustc_public::mir::mono::StaticDef) -> bool {
    use rustc_public::CrateDef as _;
    rustc_middle::ty::tls::with(|tcx| {
        let def_id = rustc_public::rustc_internal::internal(tcx, static_def.def_id());
        let attrs = tcx.codegen_fn_attrs(def_id);
        attrs
            .flags
            .contains(rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags::NO_MANGLE)
            || attrs.symbol_name.is_some()
    })
}

/// The type of a device static with every constant in it evaluated.
///
/// `StaticDef::ty()` is the declared type as written: `[u32; N]` keeps `N` an
/// unevaluated constant, which no array-length reader can use. The static's
/// mono instance type is normalized in a fully monomorphic environment (what
/// rustc's own codegen uses for a static), so `N` becomes its value.
pub fn device_static_ty(static_def: &rustc_public::mir::mono::StaticDef) -> Ty {
    rustc_public::mir::mono::Instance::from(*static_def).ty()
}

/// Combine rustc-owned identity with a stable-MIR semantic type.
pub fn build_debug_global_variable_info(
    identity: DebugGlobalVariableIdentity,
    ty: &Ty,
) -> Option<DebugGlobalVariableInfo> {
    if matches!(
        ty.kind(),
        rustc_public::ty::TyKind::RigidTy(
            rustc_public::ty::RigidTy::Ref(_, pointee, _)
                | rustc_public::ty::RigidTy::RawPtr(pointee, _)
        ) if matches!(
            pointee.kind(),
            rustc_public::ty::TyKind::RigidTy(
                rustc_public::ty::RigidTy::Slice(_) | rustc_public::ty::RigidTy::Str
            )
        )
    ) {
        return None;
    }
    let debug_ty = crate::translator::body::debug_type_for_ty(ty)?;
    let semantic_size_bits = ty.layout().ok()?.shape().size.bytes() as u64 * 8;
    if debug_ty.size_bits() != semantic_size_bits {
        // The shared local-variable type builder currently spells every
        // reference as one machine pointer. That is exact for thin references,
        // but not for slices/trait objects. A global DIE whose type size does
        // not match rustc's semantic layout would be actively misleading, so
        // omit it until the richer fat-pointer representation exists.
        return None;
    }
    Some(DebugGlobalVariableInfo {
        name: identity.name,
        namespace: identity.namespace,
        ty: debug_ty,
        declaration: identity.declaration,
        is_local_to_unit: identity.is_local_to_unit,
        is_function_local: false,
    })
}

/// Combine rustc-owned identity with the physical `[T; N]` backing type of a
/// `SharedArray<T, N>` static.
///
/// The declared Rust marker is a ZST and therefore cannot be used as the
/// variable's type. The importer already materializes one shared allocation
/// containing `N` elements of `T`; this builder describes that same object.
pub fn build_debug_shared_array_variable_info(
    identity: DebugGlobalVariableIdentity,
    ty: &Ty,
) -> Option<DebugGlobalVariableInfo> {
    use rustc_public::ty::{GenericArgKind, RigidTy, TyKind};

    let TyKind::RigidTy(RigidTy::Adt(_, generic_args)) = ty.kind() else {
        return None;
    };
    let element_ty = generic_args.0.iter().find_map(|arg| match arg {
        GenericArgKind::Type(ty) => Some(*ty),
        _ => None,
    })?;
    let count = generic_args.0.iter().find_map(|arg| match arg {
        GenericArgKind::Const(value) => value.eval_target_usize().ok(),
        _ => None,
    })?;
    let ty = crate::translator::body::debug_shared_array_type(&element_ty, count)?;
    Some(DebugGlobalVariableInfo {
        name: identity.name,
        namespace: identity.namespace,
        ty,
        declaration: identity.declaration,
        is_local_to_unit: identity.is_local_to_unit,
        is_function_local: false,
    })
}

/// Attach module-owned static identities to every per-function materialization.
/// MIR lowering subsequently uniques these operations by `global_key`.
fn attach_debug_global_variables(
    ctx: &mut Context,
    func_op: pliron::context::Ptr<Operation>,
    globals: &BTreeMap<String, DebugGlobalVariableInfo>,
) {
    if globals.is_empty() {
        return;
    }

    let owner_function = Operation::get_op::<dialect_mir::ops::MirFuncOp>(func_op, ctx)
        .map(|function| function.get_symbol_name(ctx).to_string());
    let region = func_op.deref(ctx).get_region(0);
    let blocks: Vec<_> = region.deref(ctx).iter(ctx).collect();
    let operations: Vec<_> = blocks
        .iter()
        .flat_map(|block| block.deref(ctx).iter(ctx))
        .collect();

    for op in operations {
        if let Some(global) = Operation::get_op::<dialect_mir::ops::MirGlobalAllocOp>(op, ctx) {
            let result_ty = global
                .get_operation()
                .deref(ctx)
                .get_result(0)
                .get_type(ctx);
            let is_debuggable_device_global = result_ty
                .deref(ctx)
                .downcast_ref::<dialect_mir::types::MirPtrType>()
                .is_some_and(|pointer| {
                    matches!(
                        pointer.address_space,
                        dialect_mir::types::address_space::GLOBAL
                            | dialect_mir::types::address_space::CONSTANT
                    )
                });
            if is_debuggable_device_global
                && let Some(key) = global
                    .get_attr_global_key(ctx)
                    .map(|key| String::from(key.clone()))
                && let Some(info) = globals.get(&key)
            {
                llvm_export::ops::set_debug_global_variable(ctx, op, info);
            }
            continue;
        }

        if let Some(shared) = Operation::get_op::<dialect_mir::ops::MirSharedAllocOp>(op, ctx)
            && let Some(key) = shared
                .get_attr_source_key(ctx)
                .map(|key| String::from(key.clone()))
            && let Some(info) = globals.get(&key)
        {
            llvm_export::ops::set_debug_global_variable(ctx, op, info);
            if info.is_function_local
                && let Some(owner) = &owner_function
            {
                llvm_export::ops::set_debug_global_owner_function(ctx, op, owner);
            }
        }
    }
}

/// Merges `config` over the environment-derived backend defaults.
///
/// Environment-derived compatibility options are read once at the rustc
/// frontend boundary. Explicit pipeline configuration retains precedence.
fn backend_options_for(config: &PipelineConfig) -> BackendOptions {
    let mut backend_options =
        BackendOptions::from_env_with_device_hint(config.device_arch_hint.clone());
    if config.target_arch.is_some() {
        backend_options.target_arch = config.target_arch.clone();
        // The label travels with the value it describes. Overriding the
        // target and leaving `from_env`'s "CUDA_OXIDE_TARGET" in place made
        // every target error blame an env var the caller may never have set.
        backend_options.target_arch_source = config.target_arch_source;
    }
    backend_options.verbose = backend_options.verbose || config.verbose;
    backend_options.no_fma = !config.allow_fma_contraction;
    backend_options.module_disambiguator = config.module_disambiguator;
    backend_options.rdc = config.rdc;
    backend_options.rdc_ir_only = config.rdc_ir_only;
    backend_options
}

/// Runs the full compilation pipeline on collected functions.
///
/// # Pipeline Steps
///
/// 1. Register the `dialect-mir`, `dialect-nvvm`, and LLVM dialects
/// 2. Translate each function's MIR body into `dialect-mir`
/// 3. Verify the `dialect-mir` module
/// 4. Unless full variable-debug mode is enabled, run `mem2reg` to promote slot
///    allocas back into SSA
/// 5. In the same modes, unroll annotated loops and clean up changed functions
/// 6. Lower `dialect-mir` → LLVM dialect (via `mir-lower`)
/// 7. Verify the LLVM dialect module
/// 8. Export the LLVM dialect to a `.ll` file (including device extern declarations)
/// 9. Invoke `llc` to generate PTX (or emit LTOIR/NVVM IR when requested)
///
/// # Target Selection
///
/// Automatically detects GPU features (WGMMA, TMA, tcgen05) and selects
/// an appropriate SM target. Can be overridden via `CUDA_OXIDE_TARGET`.
///
/// # Device Externs
///
/// External device function declarations (from `#[device] extern "C" { ... }`)
/// are emitted as LLVM `declare` statements. These are resolved at link time
/// by nvJitLink when linking with external LTOIR (e.g., CCCL libraries).
///
/// # Known Defs
///
/// `known_defs` carries lang-item `DefId`s (FnOnce::Output, Index, IndexMut)
/// resolved by the driver, which holds the `TyCtxt` this crate lacks. The
/// ids are only valid inside the caller's `rustc_internal::run` context.
/// Pass `Default::default()` when no functions need type translation.
///
/// # Errors
///
/// Returns [`PipelineError`] with details on which step failed.
pub fn run_pipeline(
    functions: &[CollectedFunction],
    device_externs: &[DeviceExternDecl],
    config: &PipelineConfig,
    known_defs: crate::translator::facts::KnownDefs,
) -> Result<CompilationResult, PipelineError> {
    // Install the driver-resolved lang-item ids and emitted-function identities
    // for this run. Replace (rather than merge) both thread-local sets so
    // stale state from a previous run on this thread cannot survive.
    crate::translator::facts::set_known_defs(known_defs);
    crate::translator::facts::set_emitted_functions(
        functions
            .iter()
            .map(|func| func.instance.mangled_name().to_string())
            .collect(),
    );

    prepare_output_dir(&config.output_dir)?;
    let _output_lock = lock_pipeline_output(&config.output_dir, &config.output_name)?;

    let mut ctx = Context::new();

    // Step 1: Register dialects
    crate::translator::register_dialects(&mut ctx);

    // Step 2: Create module
    let module_name: pliron::identifier::Identifier = config
        .output_name
        .clone()
        .try_into()
        .unwrap_or_else(|_| "kernel".try_into().unwrap());
    let module = pliron::builtin::ops::ModuleOp::new(&mut ctx, module_name);
    let module_op_ptr = module.get_operation();

    let mut legaliser = Legaliser::default();
    let mut kernel_launch_bounds = BTreeMap::new();
    let mut expected_kernels = Vec::new();
    let has_integer_redux_sync = cuda_oxide_codegen::__private::target_has_integer_redux_sync(
        config.target_arch.as_deref(),
        config.device_arch_hint.as_ref(),
    );

    // Step 3: Translate all functions
    for func in functions {
        if config.verbose {
            eprintln!(
                "Translating {}: {}",
                if func.is_kernel {
                    "kernel"
                } else {
                    "device fn"
                },
                func.export_name
            );
        }

        let body = func
            .instance
            .body()
            .ok_or_else(|| PipelineError::NoBody(func.export_name.clone()))?;
        let mono_successors = crate::translator::body::narrow_target_predicate_switches(
            &body,
            &func.rustc_mono_successors,
            has_integer_redux_sync,
        );

        let func_op_ptr = crate::translator::body::translate_body(
            &mut ctx,
            &body,
            &func.instance,
            func.rustc_mir_block_count,
            &mono_successors,
            func.is_kernel,
            func.inline,
            Some(&func.export_name),
            &mut legaliser,
            config.debug_kind,
            func.debug_source_scopes.as_ref(),
            func.statement_debug_info.as_ref(),
            func.linkage == Some(dialect_mir::ops::MirFuncLinkage::Declaration),
        )
        .map_err(|e| {
            // Use .disp(&ctx) for rich error formatting with location and backtrace
            PipelineError::Translation(format!("{}: {}", func.export_name, e.disp(&ctx)))
        })?;

        if config.debug_kind.variables_enabled() {
            attach_debug_global_variables(&mut ctx, func_op_ptr, &config.debug_global_variables);
        }

        // RDC mode: this crate is not the one owner of the definition.
        if let Some(linkage) = func.linkage
            && let Some(mir_func) = dialect_mir::ops::MirFuncOp::wrap(&ctx, func_op_ptr)
        {
            mir_func.set_linkage(&mut ctx, linkage);
        }

        // Dump the per-function IR BEFORE verification so users can see
        // what the translator produced even when verification fails. If we
        // verified first and bailed, `--show-mir-dialect` / `CUDA_OXIDE_DUMP_MIR`
        // would silently print nothing for the offending function.
        if config.show_mir_dialect {
            eprintln!(
                "\n=== dialect-mir func: {} (pre-verify) ===",
                func.export_name
            );
            eprintln!("{}", func_op_ptr.deref(&ctx).disp(&ctx));
        }

        verify_operation(&ctx, func_op_ptr, &func.export_name)?;

        if func.is_kernel
            && let Some(bounds) = launch_bounds_from_mir_func(&ctx, func_op_ptr)
        {
            kernel_launch_bounds.insert(func.export_name.clone(), bounds);
        }
        if func.is_kernel {
            expected_kernels.push(func.export_name.clone());
        }

        // Append to module
        append_to_module(&ctx, module_op_ptr, func_op_ptr);
    }

    let ll_path = config.output_dir.join(format!("{}.ll", config.output_name));
    let ptx_path = config
        .output_dir
        .join(format!("{}.ptx", config.output_name));
    let cubin_path = config
        .output_dir
        .join(format!("{}.cubin", config.output_name));
    let stale_artifacts = stale_compilation_artifact_paths(&config.output_dir, &config.output_name);

    let backend_options = backend_options_for(config);

    let request = ModulePipelineRequest::for_rust_pipeline(
        device_externs,
        config.emit_nvvm_ir,
        &backend_options,
        config.debug_kind,
        match &config.device_backend {
            DeviceBackend::Native => None,
            DeviceBackend::CutlassMlir(config) => Some(config),
        },
        &expected_kernels,
        OutputFiles {
            llvm_ir: &ll_path,
            ptx: &ptx_path,
            cubin: &cubin_path,
            mlir: config.mlir_output.as_deref(),
            stale_before_export: &stale_artifacts,
        },
        PipelineTrace {
            verbose: config.verbose,
            dump_mir: config.show_mir_dialect,
            dump_llvm: config.show_llvm_dialect,
            sink: Some(stderr_pipeline_trace),
        },
    )
    .with_mlir_profile(config.mlir_profile.as_deref());
    let generated = compile_translated_module(&mut ctx, module_op_ptr, &request)?;

    match generated.artifact_kind {
        ModuleArtifactKind::NvvmIr => {
            write_nvvm_compile_options_sidecar(
                &config.output_dir,
                &config.output_name,
                config.allow_fma_contraction,
                config.debug_kind,
            )?;
            write_expected_kernels_sidecar(&config.output_dir, &config.output_name, functions)?;
            // Publish the target last: its version marker is the completion record
            // that says the sibling options file is required.
            write_nvvm_target_sidecar(&config.output_dir, &config.output_name, &generated.target)?;
            Ok(CompilationResult {
                artifact_path: ll_path.clone(),
                artifact_kind: CompilationArtifactKind::NvvmIr,
                ll_path,
                ptx_path,
                target: generated.target,
                allow_fma_contraction: config.allow_fma_contraction,
                kernel_launch_bounds,
                warnings: generated.warnings,
                rdc_module: generated.rdc_module,
            })
        }
        ModuleArtifactKind::Ptx => Ok(CompilationResult {
            artifact_path: ptx_path.clone(),
            artifact_kind: CompilationArtifactKind::Ptx,
            ll_path,
            ptx_path,
            target: generated.target,
            allow_fma_contraction: config.allow_fma_contraction,
            kernel_launch_bounds,
            warnings: generated.warnings,
            rdc_module: generated.rdc_module,
        }),
        ModuleArtifactKind::RdcIrOnly => Ok(CompilationResult {
            artifact_path: ll_path.clone(),
            artifact_kind: CompilationArtifactKind::RdcIrOnly,
            ll_path,
            ptx_path,
            target: generated.target,
            allow_fma_contraction: config.allow_fma_contraction,
            kernel_launch_bounds,
            warnings: generated.warnings,
            rdc_module: generated.rdc_module,
        }),
        ModuleArtifactKind::Cubin => Ok(CompilationResult {
            artifact_path: cubin_path,
            artifact_kind: CompilationArtifactKind::Cubin,
            ll_path,
            ptx_path,
            target: generated.target,
            allow_fma_contraction: config.allow_fma_contraction,
            kernel_launch_bounds,
            warnings: generated.warnings,
            rdc_module: generated.rdc_module,
        }),
    }
}

fn launch_bounds_from_mir_func(
    ctx: &Context,
    func_op: pliron::context::Ptr<pliron::operation::Operation>,
) -> Option<KernelLaunchBounds> {
    use pliron::builtin::attributes::IntegerAttr;

    let max_key: pliron::identifier::Identifier = "maxntid".try_into().ok()?;
    let min_key: pliron::identifier::Identifier = "minctasm".try_into().ok()?;
    let attributes = &func_op.deref(ctx).attributes;
    let max_threads = attributes
        .get::<IntegerAttr>(&max_key)
        .and_then(|attribute| u32::try_from(attribute.value().to_u64()).ok())?;
    let min_blocks = attributes
        .get::<IntegerAttr>(&min_key)
        .and_then(|attribute| u32::try_from(attribute.value().to_u64()).ok())
        .filter(|value| *value != 0);

    Some(KernelLaunchBounds {
        max_threads,
        min_blocks,
    })
}

/// Ensures the configured output directory exists before any emission step.
///
/// The pipeline writes every generated artifact under `PipelineConfig::output_dir`.
/// Creating the directory at the pipeline boundary lets callers provide fresh
/// sidecar paths without separately seeding them first.
fn prepare_output_dir(output_dir: &Path) -> Result<(), PipelineError> {
    std::fs::create_dir_all(output_dir).map_err(|e| {
        PipelineError::Export(format!(
            "failed to create output directory {}: {}",
            output_dir.display(),
            e
        ))
    })
}

/// Active holder record for a single canonical pipeline lock file.
struct HeldPipelineLock {
    /// Thread currently holding the lock within this process.
    owner: std::thread::ThreadId,
    /// Re-entrant nesting depth for `owner`.
    depth: usize,
    /// Open lock file carrying the OS advisory exclusive lock.
    file: std::fs::File,
}

/// Per-path synchronization state coordinating threads inside one process.
struct PipelineLockState {
    /// Current in-process holder and OS file lock, if held.
    held: std::sync::Mutex<Option<HeldPipelineLock>>,
    /// Wakes threads waiting for the in-process holder to release `held`.
    available: std::sync::Condvar,
}

/// Process-wide table mapping canonical lock-file paths to [`PipelineLockState`].
static PIPELINE_OUTPUT_LOCKS: std::sync::LazyLock<
    std::sync::Mutex<
        std::collections::HashMap<std::path::PathBuf, std::sync::Arc<PipelineLockState>>,
    >,
> = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// Re-entrant per-thread and exclusive cross-thread/cross-process lock guarding
/// `<output_dir>/<output_name>.*` pipeline artifacts.
///
/// Cargo invokes multiple `rustc` processes in parallel for the same crate name
/// (for example `--lib` and `--test` during `cargo oxide test`), and both
/// processes emit and read `<output_dir>/<output_name>.ll` / `.ptx`. Holding
/// this guard across `run_pipeline` and subsequent artifact readback prevents
/// one invocation from deleting or overwriting artifacts while another is
/// linking or reading them.
pub struct PipelineOutputLock {
    /// Shared per-path lock state released when the outermost guard drops.
    state: std::sync::Arc<PipelineLockState>,
}

impl Drop for PipelineOutputLock {
    fn drop(&mut self) {
        let mut held = self
            .state
            .held
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(active) = held.as_mut()
            && active.depth > 1
        {
            active.depth -= 1;
            return;
        }
        if let Some(active) = held.take() {
            if let Err(error) = active.file.unlock() {
                eprintln!("[mir-importer] warning: failed to unlock pipeline lock file: {error}");
            }
            drop(active);
        }
        self.state.available.notify_all();
    }
}

/// Acquires an exclusive cross-process and cross-thread lock for
/// `<output_dir>/<output_name>`, allowing re-entrant acquisition on the same
/// thread.
pub fn lock_pipeline_output(
    output_dir: &Path,
    output_name: &str,
) -> Result<PipelineOutputLock, PipelineError> {
    prepare_output_dir(output_dir)?;
    let canonical_dir = std::fs::canonicalize(output_dir).map_err(|error| {
        PipelineError::Export(format!(
            "failed to resolve output directory {}: {error}",
            output_dir.display()
        ))
    })?;
    let lock_path = canonical_dir.join(format!(".{output_name}.oxide-pipeline.lock"));

    let state = {
        let mut map = PIPELINE_OUTPUT_LOCKS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::sync::Arc::clone(map.entry(lock_path.clone()).or_insert_with(|| {
            std::sync::Arc::new(PipelineLockState {
                held: std::sync::Mutex::new(None),
                available: std::sync::Condvar::new(),
            })
        }))
    };

    let current_thread = std::thread::current().id();
    let mut held = state
        .held
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    loop {
        if let Some(active) = held.as_mut() {
            if active.owner == current_thread {
                active.depth += 1;
                return Ok(PipelineOutputLock {
                    state: std::sync::Arc::clone(&state),
                });
            }
            held = state
                .available
                .wait(held)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            continue;
        }

        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(|error| {
                PipelineError::Export(format!(
                    "failed to open pipeline lock file {}: {error}",
                    lock_path.display()
                ))
            })?;
        file.lock().map_err(|error| {
            PipelineError::Export(format!(
                "failed to acquire pipeline lock {}: {error}",
                lock_path.display()
            ))
        })?;
        *held = Some(HeldPipelineLock {
            owner: current_thread,
            depth: 1,
            file,
        });
        drop(held);
        return Ok(PipelineOutputLock { state });
    }
}

/// Records the resolved NVVM target alongside the emitted `.ll`.
///
/// The `.target` sidecar carries the completion marker that tells the consumer
/// the sibling `.options` file is present and required. These sidecars are a
/// host artifact concern (`oxide-artifacts`), so they stay in `mir-importer`
/// rather than the rustc-free `cuda-oxide-codegen` backend.
fn write_nvvm_target_sidecar(
    output_dir: &Path,
    output_name: &str,
    target: &str,
) -> Result<(), PipelineError> {
    let path = output_dir.join(format!("{output_name}.target"));
    std::fs::write(
        &path,
        format!(
            "{target}\n{}\n",
            oxide_artifacts::COMPILE_OPTIONS_TARGET_MARKER
        ),
    )
    .map_err(|error| {
        PipelineError::Export(format!(
            "failed to record NVVM target in {}: {error}",
            path.display()
        ))
    })
}

/// Records the compile-wide FMA and debug policies that downstream libNVVM and
/// nvJitLink stages must preserve, next to the emitted `.ll`.
fn write_nvvm_compile_options_sidecar(
    output_dir: &Path,
    output_name: &str,
    allow_fma_contraction: bool,
    debug_kind: DebugKind,
) -> Result<(), PipelineError> {
    let path = output_dir.join(format!("{output_name}.options"));
    let debug_policy = match debug_kind {
        DebugKind::Off => oxide_artifacts::ArtifactDebugPolicy::None,
        DebugKind::LineTables => oxide_artifacts::ArtifactDebugPolicy::LineTables,
        DebugKind::Full => oxide_artifacts::ArtifactDebugPolicy::Full,
    };
    let options = oxide_artifacts::ArtifactCompileOptions::new()
        .with_fma_contraction(allow_fma_contraction)
        .with_debug_policy(debug_policy);
    std::fs::write(&path, options.sidecar_text()).map_err(|error| {
        PipelineError::Export(format!(
            "failed to record NVVM compile options in {}: {error}",
            path.display()
        ))
    })
}

/// Records, next to the emitted `.ll`, the kernels its finalized image must
/// define, so that finalizing from files checks them as the embedded route
/// does.
fn write_expected_kernels_sidecar(
    output_dir: &Path,
    output_name: &str,
    functions: &[CollectedFunction],
) -> Result<(), PipelineError> {
    let path = output_dir.join(format!("{output_name}.kernels"));
    let text = cuda_artifact_finalizer::expected_kernels_sidecar_text(
        functions
            .iter()
            .filter(|function| function.is_kernel)
            .map(|function| function.export_name.as_str()),
    );
    std::fs::write(&path, text).map_err(|error| {
        PipelineError::Export(format!(
            "failed to record expected kernels in {}: {error}",
            path.display()
        ))
    })
}

fn stale_compilation_artifact_paths(
    output_dir: &Path,
    output_name: &str,
) -> Vec<std::path::PathBuf> {
    [
        "ll",
        "linked.ll",
        "linked.opt.ll",
        "ptx",
        "target",
        "options",
        "kernels",
        "ltoir",
        "cubin",
        "cubin.target",
    ]
    .into_iter()
    .map(|suffix| output_dir.join(format!("{output_name}.{suffix}")))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use llvm_export::ops::DebugLocalTypeKind;
    use std::fs;

    #[test]
    fn test_pipeline_config_default_values() {
        let config = PipelineConfig::default();

        assert_eq!(config.output_name, "kernel");
        assert_eq!(config.mlir_output, None);
        assert_eq!(config.device_backend, DeviceBackend::Native);
        assert!(config.verbose);
        assert!(!config.show_mir_dialect);
        assert!(!config.show_llvm_dialect);
        assert!(!config.emit_nvvm_ir);
        assert_eq!(config.target_arch, None);
        assert_eq!(config.device_arch_hint, None);
        assert_eq!(config.debug_kind, DebugKind::Off);
    }

    #[test]
    fn static_debug_identity_attaches_to_as1_and_as4_only() {
        use dialect_mir::ops::{MirFuncOp, MirGlobalAllocOp};
        use dialect_mir::types::MirPtrType;
        use pliron::builtin::attributes::{StringAttr, TypeAttr};
        use pliron::builtin::ops::ModuleOp;
        use pliron::builtin::types::{FunctionType, IntegerType, Signedness};
        use pliron::r#type::TypeHandle;

        fn append_global(
            ctx: &mut Context,
            block: pliron::context::Ptr<pliron::basic_block::BasicBlock>,
            result_ty: TypeHandle,
            value_ty: TypeHandle,
            key: &str,
        ) -> pliron::context::Ptr<Operation> {
            let op = Operation::new(
                ctx,
                MirGlobalAllocOp::get_concrete_op_info(),
                vec![result_ty],
                vec![],
                vec![],
                0,
            );
            let global = MirGlobalAllocOp::new(op);
            global.set_attr_global_type(ctx, TypeAttr::new(value_ty));
            global.set_attr_global_key(ctx, StringAttr::new(key.to_string()));
            op.insert_at_back(block, ctx);
            op
        }

        fn info(name: &str, line: i32) -> DebugGlobalVariableInfo {
            DebugGlobalVariableInfo {
                name: name.to_string(),
                namespace: vec!["debug_fixture".to_string(), "kernels".to_string()],
                ty: DebugLocalTypeKind::Basic {
                    name: "u32".to_string(),
                    size_bits: 32,
                    encoding: "DW_ATE_unsigned",
                },
                declaration: DebugSourcePosition {
                    file: std::path::PathBuf::from("/tmp/debug_fixture.rs"),
                    line,
                    column: 1,
                },
                is_local_to_unit: true,
                is_function_local: false,
            }
        }

        let mut ctx = Context::new();
        crate::translator::register_dialects(&mut ctx);

        let module = ModuleOp::new(&mut ctx, "debug_attachment".try_into().unwrap());
        let module_region = module.get_operation().deref(&ctx).get_region(0);
        let module_block = module_region.deref(&ctx).iter(&ctx).next().unwrap();
        let function_ty = FunctionType::get(&ctx, vec![], vec![]);
        let function_op = Operation::new(
            &mut ctx,
            MirFuncOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            1,
        );
        let function = MirFuncOp::new(&mut ctx, function_op, TypeAttr::new(function_ty.into()));
        function.set_symbol_name(&mut ctx, "kernel".try_into().unwrap());
        function_op.insert_at_back(module_block, &ctx);
        let function_region = function_op.deref(&ctx).get_region(0);
        let function_block = pliron::basic_block::BasicBlock::new(&mut ctx, None, vec![]);
        function_block.insert_at_back(function_region, &ctx);

        let value_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signless).into();
        let as1_ty: TypeHandle = MirPtrType::get_global(&mut ctx, value_ty, false).into();
        let as4_ty: TypeHandle = MirPtrType::get_constant(&mut ctx, value_ty, false).into();
        let as3_ty: TypeHandle = MirPtrType::get_shared(&mut ctx, value_ty, false).into();
        let as0_ty: TypeHandle = MirPtrType::get_generic(&mut ctx, value_ty, false).into();
        let ordinary = append_global(&mut ctx, function_block, as1_ty, value_ty, "ordinary");
        let constant = append_global(&mut ctx, function_block, as4_ty, value_ty, "constant");
        let wrong_address_space = append_global(
            &mut ctx,
            function_block,
            as3_ty,
            value_ty,
            "wrong-address-space",
        );
        let generic_address_space = append_global(
            &mut ctx,
            function_block,
            as0_ty,
            value_ty,
            "generic-address-space",
        );
        let missing_identity = append_global(
            &mut ctx,
            function_block,
            as4_ty,
            value_ty,
            "missing-identity",
        );

        let ordinary_info = info("GLOBAL_COUNTER", 7);
        let constant_info = info("SCALE", 11);
        let wrong_address_space_info = info("NOT_A_STATIC_STORAGE_CLASS", 13);
        let globals = BTreeMap::from([
            ("ordinary".to_string(), ordinary_info.clone()),
            ("constant".to_string(), constant_info.clone()),
            ("wrong-address-space".to_string(), wrong_address_space_info),
            (
                "generic-address-space".to_string(),
                info("MUST_NOT_ATTACH_TO_AS0", 15),
            ),
        ]);

        attach_debug_global_variables(&mut ctx, function_op, &globals);

        assert_eq!(
            llvm_export::ops::debug_global_variable(&ctx, ordinary),
            Some(ordinary_info),
            "ordinary AS1 globals must retain their source identity"
        );
        assert_eq!(
            llvm_export::ops::debug_global_variable(&ctx, constant),
            Some(constant_info),
            "constant-memory AS4 globals must retain their source identity"
        );
        assert!(
            llvm_export::ops::debug_global_variable(&ctx, wrong_address_space).is_none(),
            "the importer gate must not attach static metadata to other pointer address spaces"
        );
        assert!(
            llvm_export::ops::debug_global_variable(&ctx, generic_address_space).is_none(),
            "the importer allow-list must fail closed for AS0 rather than accepting every non-shared address space"
        );
        assert!(
            llvm_export::ops::debug_global_variable(&ctx, missing_identity).is_none(),
            "an uncollected global key must continue to fail closed"
        );
    }

    #[test]
    fn global_and_shared_debug_types_fail_closed_for_unsupported_graphs() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_global_debug_types_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&root).unwrap();
        let fixture = root.join("global_debug_types.rs");
        fs::write(
            &fixture,
            r#"
#![allow(dead_code)]

union Word {
    value: u32,
    bytes: [u8; 4],
}

struct SharedMarker<T, const N: usize>(core::marker::PhantomData<T>);
unsafe impl<T, const N: usize> Sync for SharedMarker<T, N> {}
struct ContainsPointer { pointer: *mut u32 }
struct RecursiveNode { next: *const RecursiveNode, value: u32 }

static SCALAR: u64 = 7;
static UNION_VALUE: Word = Word { value: 11 };
static SLICE_VIEW: &[u8] = &[1, 2, 3];
static SHARED_I32: SharedMarker<i32, 32> = SharedMarker(core::marker::PhantomData);
static SHARED_UNION: SharedMarker<Word, 4> = SharedMarker(core::marker::PhantomData);
static SHARED_POINTER: SharedMarker<*mut u32, 4> = SharedMarker(core::marker::PhantomData);
static SHARED_POINTER_STRUCT: SharedMarker<ContainsPointer, 2> = SharedMarker(core::marker::PhantomData);
static SHARED_STRUCT_POINTER: SharedMarker<*mut ContainsPointer, 4> = SharedMarker(core::marker::PhantomData);
static SHARED_OPAQUE_POINTER: SharedMarker<*mut Word, 4> = SharedMarker(core::marker::PhantomData);
static SHARED_RECURSIVE_POINTER: SharedMarker<*const RecursiveNode, 4> = SharedMarker(core::marker::PhantomData);

fn same_leaf(flag: bool) {
    if flag {
        static SAME: SharedMarker<i16, 8> = SharedMarker(core::marker::PhantomData);
        let _ = &SAME;
    } else {
        static SAME: SharedMarker<i16, 8> = SharedMarker(core::marker::PhantomData);
        let _ = &SAME;
    }
}
"#,
        )
        .unwrap();

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let sysroot_output = std::process::Command::new(rustc)
            .args(["--print", "sysroot"])
            .output()
            .expect("query rustc sysroot");
        assert!(sysroot_output.status.success(), "rustc --print sysroot");
        let sysroot = String::from_utf8(sysroot_output.stdout)
            .expect("sysroot path is UTF-8")
            .trim()
            .to_string();
        let args = vec![
            "rustc".to_string(),
            "--edition=2024".to_string(),
            "--crate-type=rlib".to_string(),
            "--crate-name=global_debug_types".to_string(),
            "--emit=metadata".to_string(),
            format!("--out-dir={}", root.display()),
            format!("--sysroot={sysroot}"),
            fixture.display().to_string(),
        ];

        let supported = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                rustc_public::run!(&args, || {
                    use rustc_public::CrateDef as _;

                    let results = rustc_public::local_crate()
                        .statics()
                        .into_iter()
                        .map(|static_def| {
                            let qualified_name = static_def.name().to_string();
                            let identity = DebugGlobalVariableIdentity {
                                name: "FIXTURE_STATIC".to_string(),
                                namespace: vec!["global_debug_types".to_string()],
                                declaration: DebugSourcePosition {
                                    file: std::path::PathBuf::from("global_debug_types.rs"),
                                    line: 1,
                                    column: 1,
                                },
                                is_local_to_unit: true,
                            };
                            (
                                qualified_name,
                                rustc_public::mir::mono::Instance::from(static_def)
                                    .mangled_name()
                                    .to_string(),
                                build_debug_global_variable_info(identity, &static_def.ty())
                                    .is_some(),
                                build_debug_shared_array_variable_info(
                                    DebugGlobalVariableIdentity {
                                        name: "SHARED".to_string(),
                                        namespace: vec!["global_debug_types".to_string()],
                                        declaration: DebugSourcePosition {
                                            file: std::path::PathBuf::from("global_debug_types.rs"),
                                            line: 1,
                                            column: 1,
                                        },
                                        is_local_to_unit: true,
                                    },
                                    &static_def.ty(),
                                ),
                            )
                        })
                        .collect::<Vec<_>>();
                    std::ops::ControlFlow::<(), _>::Continue(results)
                })
            })
            .unwrap()
            .join()
            .unwrap()
            .expect("in-process fixture compilation succeeds");

        fs::remove_dir_all(&root).ok();
        let status = |leaf: &str| {
            supported
                .iter()
                .find(|(name, _, _, _)| name.ends_with(&format!("::{leaf}")))
                .unwrap_or_else(|| panic!("fixture static `{leaf}` was not found"))
                .2
        };
        assert!(status("SCALAR"), "a scalar semantic type is exact");
        assert!(
            !status("UNION_VALUE"),
            "unsupported unions must not acquire a misleading byte-storage DIE"
        );
        assert!(
            !status("SLICE_VIEW"),
            "a fat reference must be omitted while the shared type builder describes only one pointer word"
        );
        let shared = |leaf: &str| {
            supported
                .iter()
                .find(|(name, _, _, _)| name.ends_with(&format!("::{leaf}")))
                .unwrap_or_else(|| panic!("fixture static `{leaf}` was not found"))
                .3
                .as_ref()
        };
        let info = shared("SHARED_I32").expect("a supported shared array gets metadata");
        assert!(matches!(
            &info.ty,
            DebugLocalTypeKind::Array {
                size_bits: 1024,
                count: 32,
                element,
                ..
            } if matches!(element.as_ref(), DebugLocalTypeKind::Basic { size_bits: 32, .. })
        ));
        assert!(shared("SHARED_UNION").is_none());
        // Thin pointers with a supported pointee carry a complete
        // `TypedPointer` graph (#1126) and are admitted, directly and as a
        // composite member.
        let pointer_info =
            shared("SHARED_POINTER").expect("a typed thin-pointer element gets metadata");
        assert!(matches!(
            &pointer_info.ty,
            DebugLocalTypeKind::Array {
                size_bits: 256,
                count: 4,
                element,
                ..
            } if matches!(
                element.as_ref(),
                DebugLocalTypeKind::TypedPointer { size_bits: 64, pointee, .. }
                    if matches!(pointee.as_ref(), DebugLocalTypeKind::Basic { size_bits: 32, .. })
            )
        ));
        assert!(shared("SHARED_POINTER_STRUCT").is_some());
        assert!(
            shared("SHARED_STRUCT_POINTER").is_some(),
            "non-recursive struct pointees carry a complete TypedPointer graph"
        );
        // An unsupported union pointee or a cycle-broken recursive struct
        // pointee falls back to an opaque pointer and is rejected for AS3.
        assert!(
            shared("SHARED_OPAQUE_POINTER").is_none(),
            "legacy untyped pointers must be rejected"
        );
        assert!(
            shared("SHARED_RECURSIVE_POINTER").is_none(),
            "cycle-broken recursive struct pointers must be rejected for AS3"
        );
        let same_leaf: Vec<_> = supported
            .iter()
            .filter(|(name, _, _, _)| name.ends_with("::same_leaf::SAME"))
            .collect();
        assert_eq!(same_leaf.len(), 2, "both block-local statics are collected");
        assert_eq!(
            same_leaf[0].0, same_leaf[1].0,
            "Stable MIR source paths expose the adversarial collision"
        );
        assert_ne!(
            same_leaf[0].1, same_leaf[1].1,
            "mangled static instances are the injective AS3 join keys"
        );
        assert!(same_leaf.iter().all(|entry| entry.3.is_some()));
    }

    #[test]
    fn device_static_global_keys_distinguish_same_path_block_statics() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_static_global_keys_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&root).unwrap();
        let fixture = root.join("static_global_keys.rs");
        fs::write(
            &fixture,
            r#"
#![allow(dead_code)]

fn opposite_blocks(select_left: bool) -> u64 {
    if select_left {
        static VALUE: u64 = 11;
        VALUE + VALUE
    } else {
        static VALUE: u64 = 29;
        VALUE + VALUE
    }
}

fn adversarial_export_name() -> u64 {
    #[unsafe(export_name = "__cuda_oxide_promoted_type_collision")]
    static EXPORTED: u64 = 41;
    EXPORTED
}
"#,
        )
        .unwrap();

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let sysroot_output = std::process::Command::new(rustc)
            .args(["--print", "sysroot"])
            .output()
            .expect("query rustc sysroot");
        assert!(sysroot_output.status.success(), "rustc --print sysroot");
        let sysroot = String::from_utf8(sysroot_output.stdout)
            .expect("sysroot path is UTF-8")
            .trim()
            .to_string();
        let args = vec![
            "rustc".to_string(),
            "--edition=2024".to_string(),
            "--crate-type=rlib".to_string(),
            "--crate-name=static_global_keys".to_string(),
            "--emit=metadata".to_string(),
            "-Zmir-opt-level=0".to_string(),
            format!("--out-dir={}", root.display()),
            format!("--sysroot={sysroot}"),
            fixture.display().to_string(),
        ];

        let (identities, exported) = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                rustc_public::run!(&args, || {
                    use rustc_public::CrateDef as _;

                    let statics = rustc_public::local_crate().statics();
                    let results = statics
                        .iter()
                        .copied()
                        .filter(|static_def| {
                            static_def.name().ends_with("::opposite_blocks::VALUE")
                        })
                        .map(|static_def| {
                            let source_name = static_def.name();
                            let mangled = rustc_public::mir::mono::Instance::from(static_def)
                                .mangled_name()
                                .to_string();
                            let key = device_static_global_key(&static_def);
                            let repeated_key = device_static_global_key(&static_def);
                            let initializer = static_def
                                .eval_initializer()
                                .expect("evaluate block-local static")
                                .read_uint()
                                .expect("read u64 block-local static");
                            (source_name, mangled, key, repeated_key, initializer)
                        })
                        .collect::<Vec<_>>();
                    let exported = statics
                        .into_iter()
                        .find(|static_def| static_def.name().ends_with("::EXPORTED"))
                        .map(|static_def| {
                            let symbol = rustc_public::mir::mono::Instance::from(static_def)
                                .mangled_name()
                                .to_string();
                            let static_key = device_static_global_key(&static_def);
                            let promoted_key =
                                dialect_mir::ops::encode_promoted_global_key(&symbol);
                            (symbol, static_key, promoted_key)
                        })
                        .expect("find adversarial exported static");
                    std::ops::ControlFlow::<(), _>::Continue((results, exported))
                })
            })
            .unwrap()
            .join()
            .unwrap()
            .expect("in-process fixture compilation succeeds");

        fs::remove_dir_all(&root).ok();
        assert_eq!(identities.len(), 2, "both block statics must be discovered");
        assert_eq!(
            identities[0].0, identities[1].0,
            "the regression requires the two source display paths to collide"
        );
        let mut values = identities
            .iter()
            .map(|identity| identity.4)
            .collect::<Vec<_>>();
        values.sort_unstable();
        assert_eq!(values, [11, 29], "the statics have distinct storage values");
        for (_, mangled, key, repeated_key, _) in &identities {
            assert_eq!(
                dialect_mir::ops::rust_static_symbol_from_global_key(key),
                Some(mangled.as_str()),
                "the tagged carrier must preserve rustc's exact symbol identity"
            );
            assert_eq!(
                repeated_key, key,
                "repeated references to one definition must reuse its key"
            );
        }
        assert_ne!(
            identities[0].2, identities[1].2,
            "DefPath disambiguators must keep same-path statics distinct"
        );
        assert_eq!(
            exported.0, "__cuda_oxide_promoted_type_collision",
            "rustc must expose the user-controlled export name as its symbol"
        );
        assert_eq!(
            dialect_mir::ops::rust_static_symbol_from_global_key(&exported.1),
            Some(exported.0.as_str())
        );
        assert_ne!(
            exported.1, exported.2,
            "static and promoted origins must remain distinct for an identical payload"
        );
    }

    #[test]
    fn stale_artifact_invalidation_removes_every_competing_output() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_stale_artifacts_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&root).unwrap();
        for suffix in [
            "ll",
            "linked.ll",
            "linked.opt.ll",
            "ptx",
            "target",
            "options",
            "ltoir",
            "cubin",
            "cubin.target",
        ] {
            fs::write(root.join(format!("kernel.{suffix}")), b"stale").unwrap();
        }
        let cached_cubin =
            root.join(".oxide-artifacts/ltoir-cubin-cache/v1/entries/key/image.cubin");
        fs::create_dir_all(cached_cubin.parent().unwrap()).unwrap();
        fs::write(&cached_cubin, b"persistent cache entry").unwrap();

        let config = PipelineConfig {
            output_dir: root.clone(),
            output_name: "kernel".to_string(),
            mlir_output: None,
            mlir_profile: None,
            device_backend: DeviceBackend::Native,
            verbose: false,
            show_mir_dialect: false,
            show_llvm_dialect: false,
            emit_nvvm_ir: true,
            target_arch: Some("sm_86".to_string()),
            target_arch_source: "PipelineConfig::target_arch",
            device_arch_hint: None,
            debug_kind: DebugKind::Off,
            debug_global_variables: BTreeMap::new(),
            allow_fma_contraction: true,
            module_disambiguator: None,
            rdc: false,
            rdc_ir_only: false,
        };
        let result = run_pipeline(&[], &[], &config, Default::default()).expect("pipeline run");

        assert_eq!(result.artifact_kind, CompilationArtifactKind::NvvmIr);
        assert_ne!(fs::read(&result.ll_path).unwrap(), b"stale");
        for suffix in [
            "linked.ll",
            "linked.opt.ll",
            "ptx",
            "ltoir",
            "cubin",
            "cubin.target",
        ] {
            assert!(!root.join(format!("kernel.{suffix}")).exists(), "{suffix}");
        }
        assert_ne!(fs::read(root.join("kernel.target")).unwrap(), b"stale");
        assert_ne!(fs::read(root.join("kernel.options")).unwrap(), b"stale");
        assert_eq!(
            fs::read(&cached_cubin).unwrap(),
            b"persistent cache entry",
            "content-addressed cache entries must survive compiler cleanup"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn run_pipeline_creates_missing_output_dir_before_export() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_mir_importer_output_dir_{}_{}",
            std::process::id(),
            unique
        ));
        let output_dir = root.join("fresh").join("nested");
        fs::remove_dir_all(&root).ok();
        assert!(!output_dir.exists());

        let config = PipelineConfig {
            output_dir: output_dir.clone(),
            output_name: "empty".to_string(),
            mlir_output: None,
            mlir_profile: None,
            device_backend: DeviceBackend::Native,
            verbose: false,
            show_mir_dialect: false,
            show_llvm_dialect: false,
            emit_nvvm_ir: true,
            target_arch: Some("sm_86".to_string()),
            target_arch_source: "PipelineConfig::target_arch",
            device_arch_hint: None,
            debug_kind: DebugKind::Off,
            debug_global_variables: BTreeMap::new(),
            allow_fma_contraction: true,
            module_disambiguator: None,
            rdc: false,
            rdc_ir_only: false,
        };

        let result = run_pipeline(&[], &[], &config, Default::default()).expect("pipeline run");

        assert!(output_dir.is_dir());
        assert!(result.ll_path.is_file());
        assert_eq!(result.artifact_path, result.ll_path);
        assert_eq!(result.artifact_kind, CompilationArtifactKind::NvvmIr);
        assert_eq!(result.target, "sm_86");
        assert_eq!(
            fs::read_to_string(output_dir.join("empty.target")).unwrap(),
            format!(
                "sm_86\n{}\n",
                oxide_artifacts::COMPILE_OPTIONS_TARGET_MARKER
            )
        );
        assert_eq!(
            fs::read_to_string(output_dir.join("empty.options")).unwrap(),
            oxide_artifacts::ArtifactCompileOptions::new()
                .with_fma_contraction(true)
                .sidecar_text()
        );

        fs::remove_dir_all(&root).expect("clean up temp output dir");
    }

    #[test]
    fn nvvm_sidecar_preserves_deferred_debug_policy() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_nvvm_debug_options_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&root).unwrap();

        for (name, debug_kind, expected_debug) in [
            (
                "off",
                DebugKind::Off,
                oxide_artifacts::ArtifactDebugPolicy::None,
            ),
            (
                "lines",
                DebugKind::LineTables,
                oxide_artifacts::ArtifactDebugPolicy::LineTables,
            ),
            (
                "full",
                DebugKind::Full,
                oxide_artifacts::ArtifactDebugPolicy::Full,
            ),
        ] {
            write_nvvm_compile_options_sidecar(&root, name, false, debug_kind).unwrap();
            let text = fs::read_to_string(root.join(format!("{name}.options"))).unwrap();
            let options =
                oxide_artifacts::ArtifactCompileOptions::from_sidecar_text(&text).unwrap();
            assert!(!options.fma_contraction_enabled());
            assert_eq!(options.debug_policy(), expected_debug);
        }

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn structured_device_extern_survives_pre_lowering_insertion() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_mir_importer_extern_{}_{}",
            std::process::id(),
            unique
        ));
        let config = PipelineConfig {
            output_dir: root.clone(),
            output_name: "extern_only".to_string(),
            mlir_output: None,
            mlir_profile: None,
            device_backend: DeviceBackend::Native,
            verbose: false,
            show_mir_dialect: false,
            show_llvm_dialect: false,
            emit_nvvm_ir: true,
            target_arch: Some("sm_86".to_string()),
            target_arch_source: "PipelineConfig::target_arch",
            device_arch_hint: None,
            debug_kind: DebugKind::Off,
            debug_global_variables: BTreeMap::new(),
            allow_fma_contraction: true,
            module_disambiguator: None,
            rdc: false,
            rdc_ir_only: false,
        };
        let externs = [DeviceExternDecl {
            export_name: "consume_float".to_string(),
            param_types: vec![DeviceExternType::pointer_to(DeviceExternType::Float32, 0)],
            return_type: DeviceExternType::Void,
            attrs: DeviceExternAttrs::default(),
        }];

        let result =
            run_pipeline(&[], &externs, &config, Default::default()).expect("pipeline run");
        let ir = fs::read_to_string(result.ll_path).expect("read exported IR");
        assert!(
            ir.contains("declare void @consume_float(float*)"),
            "structured pointee must survive through export:\n{ir}"
        );
        assert!(
            !ir.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|token| token == "ptr"),
            "legacy device-extern output must not contain opaque pointers:\n{ir}"
        );

        fs::remove_dir_all(&root).expect("clean up temp output dir");
    }

    #[test]
    fn an_explicit_config_target_is_labelled_as_its_own_source() {
        let config = PipelineConfig {
            target_arch: Some("sm_86".to_string()),
            ..PipelineConfig::default()
        };
        let options = backend_options_for(&config);
        assert_eq!(options.target_arch.as_deref(), Some("sm_86"));
        assert_eq!(options.target_arch_source, "PipelineConfig::target_arch");
    }

    #[test]
    fn a_caller_supplied_label_survives_the_override() {
        let config = PipelineConfig {
            target_arch: Some("sm_86".to_string()),
            target_arch_source: "cargo oxide --arch",
            ..PipelineConfig::default()
        };
        assert_eq!(
            backend_options_for(&config).target_arch_source,
            "cargo oxide --arch"
        );
    }

    #[test]
    fn the_env_label_stands_when_the_config_sets_no_target() {
        let config = PipelineConfig::default();
        assert_eq!(config.target_arch, None);
        assert_eq!(
            backend_options_for(&config).target_arch_source,
            "CUDA_OXIDE_TARGET"
        );
    }
    /// A user-named static (`#[no_mangle]`, `#[export_name]`) gets the export
    /// key domain with its exact symbol, a mangled one does not; and a static
    /// whose array length is a named constant translates with the evaluated
    /// length instead of being refused.
    #[test]
    fn device_statics_keep_user_symbols_and_evaluate_named_array_lengths() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_static_names_{}_{}",
            std::process::id(),
            unique
        ));
        fs::create_dir_all(&root).unwrap();
        let fixture = root.join("static_names.rs");
        fs::write(
            &fixture,
            r#"
#![allow(dead_code, static_mut_refs)]
const N: usize = 8;
static NAMED_LEN: [u32; N] = [0; N];
static NESTED_LEN: [[u16; N / 2]; 3] = [[0; N / 2]; 3];
#[unsafe(no_mangle)]
static mut NO_MANGLE: [u32; 4] = [0; 4];
#[unsafe(export_name = "explicit_name")]
static EXPORTED: u32 = 1;
static PLAIN: u32 = 2;
"#,
        )
        .unwrap();

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let sysroot_output = std::process::Command::new(rustc)
            .args(["--print", "sysroot"])
            .output()
            .expect("query rustc sysroot");
        assert!(sysroot_output.status.success(), "rustc --print sysroot");
        let sysroot = String::from_utf8(sysroot_output.stdout)
            .expect("sysroot path is UTF-8")
            .trim()
            .to_string();
        let args = vec![
            "rustc".to_string(),
            "--edition=2024".to_string(),
            "--crate-type=rlib".to_string(),
            "--crate-name=static_names".to_string(),
            "--emit=metadata".to_string(),
            format!("--out-dir={}", root.display()),
            format!("--sysroot={sysroot}"),
            fixture.display().to_string(),
        ];

        // (leaf name, exported symbol, every array length outermost first)
        let statics = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || {
                rustc_public::run!(&args, || {
                    use rustc_public::CrateDef as _;
                    let mut ctx = pliron::context::Context::new();
                    dialect_mir::register(&mut ctx);
                    let results = rustc_public::local_crate()
                        .statics()
                        .into_iter()
                        .map(|static_def| {
                            let key = device_static_global_key(&static_def);
                            let exported =
                                dialect_mir::ops::exported_rust_static_symbol_from_global_key(&key)
                                    .map(str::to_owned);
                            let mut ty = crate::translator::types::translate_type(
                                &mut ctx,
                                &device_static_ty(&static_def),
                            )
                            .expect("every fixture static type translates");
                            let mut lengths = Vec::new();
                            loop {
                                let next = ty
                                    .deref(&ctx)
                                    .downcast_ref::<dialect_mir::types::MirArrayType>()
                                    .map(|array| (array.size(), array.element_type()));
                                let Some((length, element)) = next else { break };
                                lengths.push(length);
                                ty = element;
                            }
                            let name = static_def.name();
                            let leaf = name.rsplit("::").next().unwrap().to_string();
                            (leaf, exported, lengths)
                        })
                        .collect::<Vec<_>>();
                    std::ops::ControlFlow::<(), _>::Continue(results)
                })
            })
            .unwrap()
            .join()
            .unwrap()
            .expect("in-process fixture compilation succeeds");
        fs::remove_dir_all(&root).ok();

        let get = |leaf: &str| {
            statics
                .iter()
                .find(|(name, _, _)| name == leaf)
                .map(|(_, exported, lengths)| (exported.as_deref(), lengths.as_slice()))
                .unwrap_or_else(|| panic!("fixture static `{leaf}` was not found"))
        };
        assert_eq!(get("NAMED_LEN"), (None, &[8][..]));
        assert_eq!(get("NESTED_LEN"), (None, &[3, 4][..]));
        assert_eq!(get("NO_MANGLE"), (Some("NO_MANGLE"), &[4][..]));
        assert_eq!(get("EXPORTED"), (Some("explicit_name"), &[][..]));
        assert_eq!(get("PLAIN"), (None, &[][..]));
    }

    #[test]
    fn lock_pipeline_output_is_reentrant_and_serializes_threads() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_pipeline_lock_test_{}_{}",
            std::process::id(),
            unique
        ));

        let outer = lock_pipeline_output(&root, "shared_crate").expect("outer lock");
        let inner = lock_pipeline_output(&root, "shared_crate").expect("re-entrant inner lock");
        drop(inner);

        let barrier = Arc::new(Barrier::new(2));
        let active_holders = Arc::new(AtomicUsize::new(1));
        let max_concurrent = Arc::new(AtomicUsize::new(1));

        let root_for_worker = root.clone();
        let barrier_for_worker = Arc::clone(&barrier);
        let active_for_worker = Arc::clone(&active_holders);
        let max_for_worker = Arc::clone(&max_concurrent);

        let worker = std::thread::spawn(move || {
            barrier_for_worker.wait();
            let _guard = lock_pipeline_output(&root_for_worker, "shared_crate")
                .expect("worker lock acquisition");
            let current = active_for_worker.fetch_add(1, Ordering::SeqCst) + 1;
            max_for_worker.fetch_max(current, Ordering::SeqCst);
            let _nested = lock_pipeline_output(&root_for_worker, "shared_crate")
                .expect("worker nested lock acquisition");
            active_for_worker.fetch_sub(1, Ordering::SeqCst);
        });

        barrier.wait();
        std::thread::sleep(std::time::Duration::from_millis(25));
        assert_eq!(
            active_holders.fetch_sub(1, Ordering::SeqCst),
            1,
            "worker must wait while main thread holds outer lock"
        );
        drop(outer);

        worker.join().expect("worker thread panicked");
        assert_eq!(
            max_concurrent.load(Ordering::SeqCst),
            1,
            "lock must serialize concurrent threads on the same output artifact"
        );

        fs::remove_dir_all(&root).expect("clean up temp output dir");
    }

    #[test]
    fn lock_pipeline_output_serializes_child_process() {
        const CHILD_DIR_ENV: &str = "CUDA_OXIDE_LOCK_TEST_CHILD_DIR";

        if let Ok(dir) = std::env::var(CHILD_DIR_ENV) {
            let root = std::path::PathBuf::from(dir);
            fs::write(root.join("child_waiting"), b"1").expect("mark child waiting");
            let _guard =
                lock_pipeline_output(&root, "shared_crate").expect("child lock acquisition");
            assert!(
                root.join("parent_released").exists(),
                "child acquired OS file lock before parent released it"
            );
            fs::write(root.join("child_acquired"), b"1").expect("mark child acquired");
            return;
        }

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time before unix epoch")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "cuda_oxide_pipeline_proc_lock_test_{}_{}",
            std::process::id(),
            unique
        ));

        let guard = lock_pipeline_output(&root, "shared_crate").expect("parent lock");
        let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .arg("--exact")
            .arg("pipeline::tests::lock_pipeline_output_serializes_child_process")
            .arg("--nocapture")
            .env(CHILD_DIR_ENV, &root)
            .spawn()
            .expect("spawn child lock process");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !root.join("child_waiting").exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for child process to start"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            !root.join("child_acquired").exists(),
            "child must block on OS file lock while parent holds guard"
        );

        fs::write(root.join("parent_released"), b"1").expect("mark parent releasing");
        drop(guard);

        let status = child.wait().expect("wait for child lock process");
        assert!(status.success(), "child process failed: {status}");
        assert!(root.join("child_acquired").exists());

        fs::remove_dir_all(&root).expect("clean up temp output dir");
    }
}
