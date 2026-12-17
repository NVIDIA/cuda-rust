/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared RDC bundle naming, semantic module metadata, and PTX tool flags.
//!
//! Both `cuda-oxide-codegen` (per-crate compilation) and `rdc_link` (final
//! build-time device linking), plus `cuda-host` (runtime bundle lookup),
//! consume this module so naming and flag generation have one source of truth.

use ptx_parse::{Document, EditScript, split_top_level};
use std::path::PathBuf;

/// Name prefix of a bundle that holds a linked device image (RDC mode).
///
/// In RDC mode a crate's own PTX or NVVM IR bundle can call a `#[device]`
/// function of another crate, so it is not complete alone. The final host
/// link joins such crates and embeds the result as one more bundle. Its
/// name is this prefix and then the names of the bundles it replaces (its
/// members); see [`rdc_linked_image_name`].
pub const RDC_LINKED_IMAGE_BUNDLE: &str = "cuda_oxide_rdc_linked_image_246e25db";

/// Separator between the prefix and each member in the name of a linked
/// image. A bundle name is a Cargo package name, which cannot have a `:`.
const RDC_MEMBER_SEPARATOR: char = ':';

/// `opt` flag that disables SimplifyCFG's switch-to-lookup-table rewrite so
/// switches over shared-memory pointers never become invalid `.global` tables.
const DISABLE_SWITCH_LOOKUP_TABLES: &str = "-switch-to-lookup=false";

/// `llc` flag keeping two-jump loop branches intact for `ptxas` SASS unrolling.
const DISABLE_BRANCH_FOLD: &str = "-disable-branch-fold";

/// Companion `llc` flag paired with [`DISABLE_BRANCH_FOLD`].
const DISABLE_BLOCK_PLACEMENT: &str = "-disable-block-placement";

/// Precision-reflect flags passed to `opt` and `llc` whenever `libdevice.10.bc`
/// is linked so square-root and division match `nvcc` defaults.
pub const LIBDEVICE_PRECISION_REFLECT_ARGS: [&str; 2] = [
    "--nvvm-reflect-add=__CUDA_PREC_SQRT=1",
    "--nvvm-reflect-add=__CUDA_PREC_DIV=1",
];

/// Device IR representation carried inside an RDC `.oxir` container.
///
/// Both the LLVM-to-PTX backend and the libNVVM/nvJitLink backend store their
/// per-crate IR in `.oxir` alongside structured symbol tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RdcPayloadKind {
    /// Post-middle-end LLVM IR destined for `llvm-link` -> `opt` -> `llc`.
    LlvmIr,
    /// Legalized NVVM IR destined for `libNVVM` (`-gen-lto`) -> `nvJitLink`.
    NvvmIr,
}

impl RdcPayloadKind {
    /// Wire tag written into an `.oxir` container header.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LlvmIr => "llvm-ir",
            Self::NvvmIr => "nvvm-ir",
        }
    }

    /// Decode the wire tag from an `.oxir` container header.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "llvm-ir" => Some(Self::LlvmIr),
            "nvvm-ir" => Some(Self::NvvmIr),
            _ => None,
        }
    }
}

/// Portable semantic PTX compilation settings recorded for an RDC module.
///
/// Storing semantic booleans and the optional `+ptxXX` floor instead of local
/// filesystem tool paths keeps `.rlib` containers reproducible across machines
/// and lets the final link merge compatible per-module requirements (`+ptxXX`
/// floor and `libdevice` precision flags).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdcPtxSettings {
    /// True when shared-memory pointers use 32-bit addressing (`--nvptx-short-ptr`).
    pub short_ptr: bool,
    /// True when floating-point multiply-add contraction (`-fp-contract=fast`) is enabled.
    pub allow_fma: bool,
    /// True when line-table-only debug info is active (`.target ..., debug` stripped).
    pub line_table_debug: bool,
    /// True when full variable debug info (`-G` / `llc -O0`) is requested.
    pub debug_variables: bool,
    /// True when middle-end optimization (`opt -O2`) is enabled for this module.
    pub optimize: bool,
    /// True when `libdevice.10.bc` was linked into this module.
    pub uses_libdevice: bool,
    /// Explicit PTX ISA feature (`+ptx87`, etc.) above the target's default floor.
    pub ptx_feature: Option<String>,
}

/// Resolved LLVM command-line binaries used by the final PTX RDC link step.
///
/// Resolved once in the linking host environment rather than read out of cached
/// `.rlib` archives, so prebuilt libraries never embed stale machine paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdcLlvmTools {
    /// Matched-major `llvm-link` binary, required when joining PTX IR modules.
    pub llvm_link: Option<PathBuf>,
    /// Matched-major `opt` binary, used when `RdcPtxSettings::optimize` holds.
    pub opt: Option<PathBuf>,
    /// Resolved `llc` binary that emits the final PTX image.
    pub llc: PathBuf,
}

/// In-memory RDC payload and structured symbol tables produced for one crate.
///
/// Returned directly from `cuda-oxide-codegen` through `mir-importer` to the
/// codegen backend without writing temporary `.link-recipe` files on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdcModuleOutput {
    /// Whether `ir` holds post-`opt` LLVM IR or legalized NVVM IR.
    pub payload_kind: RdcPayloadKind,
    /// Textual LLVM or NVVM IR of the crate's device module.
    pub ir: String,
    /// Sorted exported link names of functions defined in this module.
    pub defined_functions: Vec<String>,
    /// Sorted exported link names of non-intrinsic functions declared in this module.
    pub declared_functions: Vec<String>,
    /// Public roots (kernels, device exports, defined globals) for `opt` internalization.
    pub public_symbols: Vec<String>,
    /// Semantic PTX backend flags when `payload_kind == RdcPayloadKind::LlvmIr`.
    pub ptx_settings: Option<RdcPtxSettings>,
}

/// The name of the linked image that replaces the bundles `members`.
///
/// ```text
/// members ["app", "math-lib"]  ->  "cuda_oxide_rdc_linked_image_246e25db:app:math-lib"
/// ```
pub fn rdc_linked_image_name<'a>(members: impl IntoIterator<Item = &'a str>) -> String {
    let mut name = RDC_LINKED_IMAGE_BUNDLE.to_string();
    for member in members {
        name.push(RDC_MEMBER_SEPARATOR);
        name.push_str(member);
    }
    name
}

/// The members of the linked image with the bundle name `name`; `None`
/// when `name` is not the name of a linked image. The inverse of
/// [`rdc_linked_image_name`].
pub fn rdc_linked_image_members(name: &str) -> Option<impl Iterator<Item = &str>> {
    let rest = name.strip_prefix(RDC_LINKED_IMAGE_BUNDLE)?;
    if !rest.is_empty() && !rest.starts_with(RDC_MEMBER_SEPARATOR) {
        return None;
    }
    Some(
        rest.split(RDC_MEMBER_SEPARATOR)
            .filter(|member| !member.is_empty()),
    )
}

/// True if `name` is the bundle name of a linked device image and not the
/// name of a crate's own bundle.
pub fn is_rdc_linked_image_name(name: &str) -> bool {
    rdc_linked_image_members(name).is_some()
}

/// Build the `opt` command-line arguments for a PTX module or linked RDC group.
///
/// Shared by per-crate compilation (`cuda-oxide-codegen`) and final RDC linking
/// so internalization, `-mcpu`, switch-table suppression, and libdevice
/// precision reflection never drift apart.
pub fn rdc_opt_args(
    public_symbols: &[String],
    target_sm: &str,
    uses_libdevice: bool,
) -> Result<Vec<String>, String> {
    let mut args = if public_symbols.is_empty() {
        vec!["-O2".to_string()]
    } else {
        if let Some(symbol) = public_symbols.iter().find(|symbol| symbol.contains(',')) {
            return Err(format!(
                "external symbol `{symbol}` cannot be represented in LLVM's comma-separated internalization API list"
            ));
        }
        vec![
            "-passes=internalize,default<O2>".to_string(),
            format!("-internalize-public-api-list={}", public_symbols.join(",")),
        ]
    };
    args.push(format!("-mcpu={target_sm}"));
    args.push(DISABLE_SWITCH_LOOKUP_TABLES.to_string());
    if uses_libdevice {
        args.extend(LIBDEVICE_PRECISION_REFLECT_ARGS.map(str::to_string));
    }
    Ok(args)
}

/// Build the `llc` command-line arguments from `target_sm` and semantic `settings`.
///
/// Shared by per-crate PTX emission and final RDC PTX linking so pointer width,
/// branch-folding controls, PTX ISA floor, `-O0` debug mode, FMA contraction,
/// and libdevice precision flags are identical in both stages.
pub fn rdc_llc_args(target_sm: &str, settings: &RdcPtxSettings) -> Vec<String> {
    let mut args = vec!["-march=nvptx64".to_string(), format!("-mcpu={target_sm}")];
    if settings.short_ptr {
        args.push("--nvptx-short-ptr".to_string());
    }
    args.push(DISABLE_BRANCH_FOLD.to_string());
    args.push(DISABLE_BLOCK_PLACEMENT.to_string());
    if let Some(feature) = settings.ptx_feature.as_deref() {
        args.push(format!("-mattr={feature}"));
    }
    if settings.debug_variables {
        args.push("-O0".to_string());
    }
    if settings.allow_fma {
        args.push("-fp-contract=fast".to_string());
    }
    if settings.uses_libdevice {
        args.extend(LIBDEVICE_PRECISION_REFLECT_ARGS.map(str::to_string));
    }
    args
}

/// Remove `, debug` from `.target` directives in PTX emitted for line-table debug.
///
/// `llc` appends `, debug` whenever debug metadata is present, which would force
/// `ptxas` into unoptimized `-G` compilation even when only line tables were
/// requested. Stripping the target flag preserves `.file`/`.loc` line tables
/// while keeping full `ptxas` optimization.
pub fn strip_target_debug_from_ptx_text(ptx: &str) -> Result<String, String> {
    let document = Document::parse(ptx).map_err(|error| error.to_string())?;
    let mut edits = EditScript::new();
    for directive in document
        .directives()
        .iter()
        .filter(|directive| directive.name() == ".target")
    {
        let Some(arguments) = split_top_level(directive.arguments()) else {
            continue;
        };
        if arguments.first().is_none_or(|arch| *arch == "debug")
            || !arguments[1..].contains(&"debug")
        {
            continue;
        }
        let replacement = arguments
            .into_iter()
            .filter(|argument| *argument != "debug")
            .collect::<Vec<_>>()
            .join(", ");
        edits
            .replace(directive.arguments_span(), replacement)
            .map_err(|error| error.to_string())?;
    }
    edits.apply(ptx).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name of a linked image lists its members, and only such a name
    /// reads back as a linked image.
    #[test]
    fn linked_image_names_list_their_members() {
        let name = rdc_linked_image_name(["app", "math-lib"]);
        assert_eq!(name, format!("{RDC_LINKED_IMAGE_BUNDLE}:app:math-lib"));
        let members: Vec<&str> = rdc_linked_image_members(&name).unwrap().collect();
        assert_eq!(members, ["app", "math-lib"]);
        assert!(is_rdc_linked_image_name(&name));
        assert!(!is_rdc_linked_image_name("app"));
        assert!(!is_rdc_linked_image_name(&format!(
            "{RDC_LINKED_IMAGE_BUNDLE}x"
        )));
    }
}
