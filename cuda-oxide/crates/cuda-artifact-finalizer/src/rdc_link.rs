/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Build-time RDC container serialization, call-graph grouping, caching, and linking.
//!
//! In RDC mode (`CUDA_OXIDE_RDC`) each crate compiles its own kernels and
//! `#[device]` functions once and stores a portable `.oxir` container inside
//! its `.rlib`. At the final host link (`CodegenBackend::link`), all crates of
//! the program are known, and this `rustc`-free module joins only the groups
//! of crates connected by cross-crate device calls:
//!
//! ```text
//! crate A (.oxir: defines=[mix]) ──┐
//!                                  ├─► group [B, A] ──► cache check (SHA-256)
//! crate B (.oxir: declares=[mix]) ─┘         │
//!                                            ├─► PTX  : llvm-link -> opt -> llc
//!                                            └─► NVVM : libNVVM -> nvJitLink -lto
//! crate C (.oxir: no cross-crate edge) ──► kept separate (loads own bundle)
//! ```
//!
//! Cross-crate call edges are computed from structured `(defines, declares)`
//! symbol lists recorded by the exporter, never by scraping `.ll` text lines.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use oxide_artifacts::{
    ArtifactBundleSpec, ArtifactCompileOptions, ArtifactDebugPolicy, ArtifactEntryKind,
    ArtifactEntrySpec, ArtifactPayloadKind, ArtifactPayloadSpec,
};
use sha2::{Digest, Sha256};

use crate::provenance::ToolFileIdentity;
use crate::rdc_image::{
    RdcLlvmTools, RdcModuleOutput, RdcPayloadKind, RdcPtxSettings, rdc_linked_image_name,
    rdc_llc_args, rdc_opt_args, strip_target_debug_from_ptx_text,
};
use crate::{CudaArch, DebugPolicy, FinalizationOptions, Finalizer, FinalizerOutput, NamedInput};

/// File-name marker of objects that carry an `.oxir` RDC container.
///
/// Archive extraction filters `.rlib` members by `.rdc-ir.` in the member name
/// before reading bytes from disk, keeping large host `.rcgu.o` objects cold.
pub const IR_OBJECT_KIND: &str = "rdc-ir";

/// File-name marker of host objects that embed a finished RDC linked `.oxart`.
pub const RDC_LINKED_OBJECT_KIND: &str = "rdc-linked";

/// ELF section holding one crate's serialized [`RdcContainer`].
const IR_SECTION: &str = ".oxir";

/// ELF section of the container object that holds the crate's own `.oxart`
/// bundle, as one serialized blob. Excluded from the host link like `.oxir`:
/// the final link of the program decides which bundles the binary holds.
const BUNDLE_SECTION: &str = ".oxbundle";

/// Marker separating the structured header lines from the raw IR payload.
const IR_SEPARATOR: &str = "---device-ir---\n";

/// Container wire-format version written to `format\t1`.
const CONTAINER_FORMAT_VERSION: &str = "2";

/// ELF section flag `SHF_EXCLUDE`: host linkers (`lld`, `wild`, `bfd`) omit
/// `.oxir` from final executables and shared libraries automatically.
const SHF_EXCLUDE: u64 = 0x8000_0000;

/// Domain tag for PTX RDC link-cache digests.
const PTX_CACHE_DOMAIN: &[u8] = b"cuda-oxide/rdc-ptx-link-cache/v1";

/// Domain tag for NVVM/LTOIR RDC link-cache digests.
const NVVM_CACHE_DOMAIN: &[u8] = b"cuda-oxide/rdc-nvvm-link-cache/v1";

/// True when `host_target` supports `.oxir` ELF container objects (64-bit Linux).
///
/// Other hosts remain in whole-program mode.
pub fn host_is_supported(host_target: &str) -> bool {
    host_target.contains("linux")
        && (host_target.starts_with("x86_64") || host_target.starts_with("aarch64"))
}

/// Output directory for linked-image objects, cache entries, and work files.
///
/// Uses `CUDA_OXIDE_PTX_DIR` when set and falls back to the working directory.
pub fn output_dir(ptx_output_dir: Option<&Path>) -> PathBuf {
    ptx_output_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| ".".into()))
}

/// Borrowed inputs used to serialize one crate's `.oxir` container object.
pub struct RdcContainerSpec<'a> {
    /// Rust crate name (normalized with `_`), used in diagnostics and file names.
    pub crate_name: &'a str,
    /// Cargo package name of the crate's own `.oxart` bundle.
    pub bundle: &'a str,
    /// Resolved GPU target architecture (for example `sm_90a` or `sm_120a`).
    pub target: &'a str,
    /// FMA and debug policy recorded for the crate's artifact bundle.
    pub compile_options: ArtifactCompileOptions,
    /// Exported kernel entry names defined by this crate.
    pub kernels: &'a [&'a str],
    /// Device functions of this crate that code outside the program can
    /// call (`#[device(export)]`, `#[tile_export]` implementations). The
    /// link keeps them, also when no kernel calls them.
    pub exports: &'a [&'a str],
    /// `(crate_name, stable_crate_id_hex)` pairs of every crate whose functions
    /// appear in this module, used to reject semver duplicate-crate collisions.
    pub uses: &'a [(String, String)],
    /// In-memory IR payload, symbol tables, and optional PTX settings.
    pub module: &'a RdcModuleOutput,
}

/// Deserialized `.oxir` container for one crate's device module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdcContainer {
    /// Rust crate name, for diagnostics and intermediate file names.
    pub crate_name: String,
    /// Bundle name that a linked image replaces (`CARGO_PKG_NAME`).
    pub bundle: String,
    /// Resolved GPU target architecture (for example `sm_90a`).
    pub target: String,
    /// FMA contraction and debug policy of the crate.
    pub compile_options: ArtifactCompileOptions,
    /// Whether `ir` holds post-`opt` LLVM IR or legalized NVVM IR.
    pub payload_kind: RdcPayloadKind,
    /// Semantic PTX flags when `payload_kind == RdcPayloadKind::LlvmIr`.
    pub ptx_settings: Option<RdcPtxSettings>,
    /// Exported kernel entry names defined in this crate.
    pub kernels: Vec<String>,
    /// Device functions of this crate that the link must keep for callers
    /// outside the program; see [`RdcContainerSpec::exports`].
    pub exports: Vec<String>,
    /// Exported link names of functions defined in this crate.
    pub defined_functions: Vec<String>,
    /// Exported link names of non-intrinsic functions declared in this crate.
    pub declared_functions: Vec<String>,
    /// Public roots (kernels, device exports, defined globals) for `opt`.
    pub public_symbols: Vec<String>,
    /// `(crate_name, stable_crate_id_hex)` pairs used in this module.
    pub uses: Vec<(String, String)>,
    /// Textual LLVM IR or NVVM IR payload.
    pub ir: String,
}

/// Serialize `spec` into an ELF `.o` with a `SHF_EXCLUDE` `.oxir` section
/// and, when the crate has a bundle of its own, a `SHF_EXCLUDE` `.oxbundle`
/// section with that bundle's blob.
///
/// ```text
/// .oxir      header lines + IR      read by the final link, to link the group
/// .oxbundle  the crate's bundle     embedded by the final link only when the
///                                   crate is in no group (it is then complete)
/// ```
///
/// The object defines no symbols, so host linkers never extract it from an
/// `.rlib` on their own and discard both sections if the object is passed
/// directly. `bundle` is `None` for a crate without kernels.
pub fn ir_container_object(
    host_target: &str,
    spec: &RdcContainerSpec<'_>,
    bundle: Option<&[u8]>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use object::write::Object;
    use object::{SectionFlags, SectionKind};

    let architecture = if host_target.starts_with("aarch64") {
        object::Architecture::Aarch64
    } else {
        object::Architecture::X86_64
    };
    let container = encode_container(spec);

    let mut object = Object::new(
        object::BinaryFormat::Elf,
        architecture,
        object::Endianness::Little,
    );
    let section = object.add_section(
        Vec::new(),
        IR_SECTION.as_bytes().to_vec(),
        SectionKind::Other,
    );
    let section = object.section_mut(section);
    section.set_data(container.into_bytes(), 1);
    section.flags = SectionFlags::Elf {
        sh_flags: SHF_EXCLUDE,
    };
    if let Some(bundle) = bundle {
        let section = object.add_section(
            Vec::new(),
            BUNDLE_SECTION.as_bytes().to_vec(),
            SectionKind::Other,
        );
        let section = object.section_mut(section);
        section.set_data(bundle.to_vec(), 1);
        section.flags = SectionFlags::Elf {
            sh_flags: SHF_EXCLUDE,
        };
    }
    Ok(object.write()?)
}

/// Encode `spec` into the deterministic text format stored in `.oxir`.
fn encode_container(spec: &RdcContainerSpec<'_>) -> String {
    let debug_tag = match spec.compile_options.debug_policy() {
        ArtifactDebugPolicy::None => "none",
        ArtifactDebugPolicy::LineTables => "line-tables",
        ArtifactDebugPolicy::Full => "full",
    };
    let fma_tag = usize::from(spec.compile_options.fma_contraction_enabled());
    let mut out = format!(
        "format\t{CONTAINER_FORMAT_VERSION}\n\
         payload\t{}\n\
         crate\t{}\n\
         bundle\t{}\n\
         target\t{}\n\
         fma\t{fma_tag}\n\
         debug\t{debug_tag}\n",
        spec.module.payload_kind.as_str(),
        spec.crate_name,
        spec.bundle,
        spec.target,
    );
    if let Some(ptx) = spec.module.ptx_settings.as_ref() {
        out.push_str(&format!(
            "short-ptr\t{}\nallow-fma\t{}\nline-tables\t{}\ndebug-vars\t{}\noptimize\t{}\nlibdevice\t{}\n",
            usize::from(ptx.short_ptr),
            usize::from(ptx.allow_fma),
            usize::from(ptx.line_table_debug),
            usize::from(ptx.debug_variables),
            usize::from(ptx.optimize),
            usize::from(ptx.uses_libdevice),
        ));
        if let Some(feature) = ptx.ptx_feature.as_deref() {
            out.push_str(&format!("ptx-feature\t{feature}\n"));
        }
    }
    for kernel in spec.kernels {
        out.push_str(&format!("kernel\t{kernel}\n"));
    }
    for export in spec.exports {
        out.push_str(&format!("export\t{export}\n"));
    }
    for defined in &spec.module.defined_functions {
        out.push_str(&format!("define\t{defined}\n"));
    }
    for declared in &spec.module.declared_functions {
        out.push_str(&format!("declare\t{declared}\n"));
    }
    for public in &spec.module.public_symbols {
        out.push_str(&format!("public\t{public}\n"));
    }
    for (name, identity) in spec.uses {
        out.push_str(&format!("uses\t{name}\t{identity}\n"));
    }
    out.push_str(IR_SEPARATOR);
    out.push_str(&spec.module.ir);
    out
}

/// Parse an [`RdcContainer`] from the UTF-8 contents of an `.oxir` section.
fn parse_ir_container(text: &str) -> Option<RdcContainer> {
    let (header, ir) = text.split_once(IR_SEPARATOR)?;
    let values = |key: &str| -> Vec<&str> {
        header
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(name, _)| *name == key)
            .map(|(_, value)| value)
            .collect()
    };
    let one = |key: &str| values(key).into_iter().next();
    if one("format")? != CONTAINER_FORMAT_VERSION {
        return None;
    }
    let payload_kind = RdcPayloadKind::parse(one("payload")?)?;
    let crate_name = one("crate")?.to_string();
    let bundle = one("bundle")
        .map(str::to_string)
        .unwrap_or_else(|| crate_name.clone());
    let target = one("target")?.to_string();
    let fma = one("fma")? == "1";
    let debug = match one("debug")? {
        "none" => ArtifactDebugPolicy::None,
        "line-tables" => ArtifactDebugPolicy::LineTables,
        "full" => ArtifactDebugPolicy::Full,
        _ => return None,
    };
    let compile_options = ArtifactCompileOptions::new()
        .with_fma_contraction(fma)
        .with_debug_policy(debug);
    let ptx_settings = match payload_kind {
        RdcPayloadKind::LlvmIr => Some(RdcPtxSettings {
            short_ptr: one("short-ptr")? == "1",
            allow_fma: one("allow-fma")? == "1",
            line_table_debug: one("line-tables")? == "1",
            debug_variables: one("debug-vars")? == "1",
            optimize: one("optimize")? == "1",
            uses_libdevice: one("libdevice")? == "1",
            ptx_feature: one("ptx-feature").map(str::to_string),
        }),
        RdcPayloadKind::NvvmIr => None,
    };
    let list = |key: &str| values(key).into_iter().map(str::to_string).collect();
    let uses = values("uses")
        .into_iter()
        .filter_map(|entry| entry.split_once('\t'))
        .map(|(name, id)| (name.to_string(), id.to_string()))
        .collect();
    Some(RdcContainer {
        crate_name,
        bundle,
        target,
        compile_options,
        payload_kind,
        ptx_settings,
        kernels: list("kernel"),
        exports: list("export"),
        defined_functions: list("define"),
        declared_functions: list("declare"),
        public_symbols: list("public"),
        uses,
        ir: ir.to_string(),
    })
}

/// Extract the [`RdcContainer`] from an ELF object file's `.oxir` section.
pub fn ir_container_of_object(bytes: &[u8]) -> Option<RdcContainer> {
    use object::{Object, ObjectSection};

    let file = object::File::parse(bytes).ok()?;
    let data = file.section_by_name(IR_SECTION)?.data().ok()?;
    parse_ir_container(std::str::from_utf8(data).ok()?)
}

/// Extract raw member bytes from `rlib` whose member filename contains `.rdc-ir.`.
///
/// Uses `object::ReadCache` so host `.rcgu.o` members inside large `.rlib`
/// archives are never read into memory.
fn rdc_members_of_rlib(path: &Path) -> Vec<Vec<u8>> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let cache = object::ReadCache::new(file);
    let Ok(archive) = object::read::archive::ArchiveFile::parse(&cache) else {
        return Vec::new();
    };
    let marker = format!(".{IR_OBJECT_KIND}.");
    let mut members = Vec::new();
    for member in archive.members().flatten() {
        let selected = member
            .name()
            .windows(marker.len())
            .any(|window| window == marker.as_bytes());
        if selected && let Ok(bytes) = member.data(&cache) {
            members.push(bytes.to_vec());
        }
    }
    members
}

/// One crate's container object, as the final link reads it.
struct LoadedContainer {
    /// Raw bytes of the `.oxir` section: the input of the link-cache key.
    section_bytes: Vec<u8>,
    /// The parsed `.oxir` section.
    container: RdcContainer,
    /// The crate's own `.oxart` bundle blob from `.oxbundle`, if it has one.
    bundle: Option<Vec<u8>>,
}

/// Collect the containers for a final link: the local crate's `.rdc-ir.`
/// objects first, then `.rlib` archive members in link order.
fn collect_containers_with_bytes(
    own_objects: &[PathBuf],
    rlib_paths: &[PathBuf],
) -> Vec<LoadedContainer> {
    use object::{Object, ObjectSection};

    let marker = format!(".{IR_OBJECT_KIND}.");
    let own = own_objects
        .iter()
        .filter(|path| path.to_string_lossy().contains(&marker))
        .filter_map(|path| std::fs::read(path).ok());
    let linked = rlib_paths.iter().flat_map(|rlib| rdc_members_of_rlib(rlib));
    own.chain(linked)
        .filter_map(|obj_bytes| {
            let file = object::File::parse(obj_bytes.as_slice()).ok()?;
            let section_bytes = file.section_by_name(IR_SECTION)?.data().ok()?.to_vec();
            let container = parse_ir_container(std::str::from_utf8(&section_bytes).ok()?)?;
            let bundle = file
                .section_by_name(BUNDLE_SECTION)
                .and_then(|section| section.data().ok())
                .map(<[u8]>::to_vec);
            Some(LoadedContainer {
                section_bytes,
                container,
                bundle,
            })
        })
        .collect()
}

/// Compute the connected components of `modules` over structured symbol tables.
///
/// Two modules belong to the same group when one lists a symbol in
/// `declared_functions` that the other lists in `defined_functions`, directly
/// or transitively. Modules with no cross-crate call edge stay out of every
/// group (only groups of size `>= 2` are returned).
pub fn link_components(modules: &[RdcContainer]) -> Vec<Vec<usize>> {
    /// Find the union-find root of `index` with path halving.
    fn root(group: &mut [usize], mut index: usize) -> usize {
        while group[index] != index {
            group[index] = group[group[index]];
            index = group[index];
        }
        index
    }

    let mut definers: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (index, module) in modules.iter().enumerate() {
        for defined in &module.defined_functions {
            definers.entry(defined.as_str()).or_default().push(index);
        }
    }
    let mut group: Vec<usize> = (0..modules.len()).collect();
    for (index, module) in modules.iter().enumerate() {
        for &other in module
            .declared_functions
            .iter()
            .filter_map(|declared| definers.get(declared.as_str()))
            .flatten()
        {
            let (a, b) = (root(&mut group, index), root(&mut group, other));
            group[a.max(b)] = a.min(b);
        }
    }
    let mut components: Vec<Vec<usize>> = vec![Vec::new(); modules.len()];
    for index in 0..modules.len() {
        let representative = root(&mut group, index);
        components[representative].push(index);
    }
    components.retain(|component| component.len() > 1);
    components
}

/// Report an error when two crates in `crates` define the same kernel name.
fn duplicate_kernel<'a>(
    crates: impl IntoIterator<Item = (&'a str, impl IntoIterator<Item = &'a str>)>,
) -> Option<String> {
    let mut owner: BTreeMap<&str, &str> = BTreeMap::new();
    for (crate_name, kernels) in crates {
        for kernel in kernels {
            match owner.insert(kernel, crate_name) {
                Some(first) if first != crate_name => {
                    return Some(format!(
                        "crates `{first}` and `{crate_name}` both have a kernel with the name \
                         `{kernel}`, and a device call connects them, so they are linked to one \
                         device image; give one of the kernels another name"
                    ));
                }
                _ => {}
            }
        }
    }
    None
}

/// Report an error when `modules` reference two distinct crate identities under
/// the same Rust crate name (two semver versions of one crate in one group).
fn crate_version_clash(modules: &[&RdcContainer]) -> Option<String> {
    let mut seen: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    for module in modules {
        for (name, identity) in &module.uses {
            match seen.insert(name, (identity, &module.crate_name)) {
                Some((first, owner)) if first != identity => {
                    return Some(format!(
                        "the device code of crates `{owner}` and `{}` uses two different crates \
                         with the name `{name}` (two versions of one crate); RDC mode cannot \
                         tell their functions apart; use one version, or build in whole-program \
                         mode (without CUDA_OXIDE_RDC)",
                        module.crate_name
                    ));
                }
                _ => {}
            }
        }
    }
    None
}

/// Format the first setting disagreement between `members[0]` and another member.
fn disagreement<T>(
    members: &[T],
    name: impl Fn(&T) -> &str,
    differ: impl Fn(&T, &T) -> Option<String>,
) -> Option<String> {
    let first = members.first()?;
    members.iter().find_map(|member| {
        let setting = differ(first, member)?;
        Some(format!(
            "crates `{}` and `{}` were compiled with different device settings: {setting}; \
             build them with the same options",
            name(first),
            name(member)
        ))
    })
}

/// Check that every module in `modules` agrees on output kind, target, and
/// compilation policy.
fn settings_mismatch(modules: &[&RdcContainer]) -> Option<String> {
    disagreement(
        modules,
        |module| module.crate_name.as_str(),
        |first, module| {
            if module.payload_kind != first.payload_kind {
                return Some("output mode (PTX and NVVM IR)".to_string());
            }
            if module.target != first.target {
                return Some(format!("target ({} and {})", first.target, module.target));
            }
            if let (Some(a), Some(b)) = (&first.ptx_settings, &module.ptx_settings) {
                if a.optimize != b.optimize {
                    return Some("optimization on and off".to_string());
                }
                if a.short_ptr != b.short_ptr {
                    return Some("shared-memory pointer width".to_string());
                }
                if a.allow_fma != b.allow_fma {
                    return Some("floating-point contraction".to_string());
                }
                if a.line_table_debug != b.line_table_debug {
                    return Some("line-table debug information".to_string());
                }
                if a.debug_variables != b.debug_variables {
                    return Some("full variable debug information".to_string());
                }
            }
            if module.compile_options != first.compile_options {
                return Some("compile options".to_string());
            }
            None
        },
    )
}

/// Merge compatible per-module PTX settings across `modules` after
/// [`settings_mismatch`] has verified agreement on invariants.
///
/// Unions `uses_libdevice` and selects the highest `+ptx<N>` feature floor.
fn merged_ptx_settings(modules: &[&RdcContainer]) -> Option<RdcPtxSettings> {
    let first = modules.first()?.ptx_settings.as_ref()?;
    let uses_libdevice = modules
        .iter()
        .filter_map(|m| m.ptx_settings.as_ref())
        .any(|s| s.uses_libdevice);
    let ptx_rank = |feature: &str| -> u32 {
        feature
            .strip_prefix("+ptx")
            .and_then(|digits| digits.parse::<u32>().ok())
            .unwrap_or(0)
    };
    let ptx_feature = modules
        .iter()
        .filter_map(|m| m.ptx_settings.as_ref()?.ptx_feature.as_deref())
        .max_by_key(|feature| ptx_rank(feature))
        .map(str::to_string);
    Some(RdcPtxSettings {
        short_ptr: first.short_ptr,
        allow_fma: first.allow_fma,
        line_table_debug: first.line_table_debug,
        debug_variables: first.debug_variables,
        optimize: first.optimize,
        uses_libdevice,
        ptx_feature,
    })
}

/// Work directory for PTX group `index` (`work_dir` for group 0, `group-N` after).
fn group_work_dir(work_dir: &Path, index: usize) -> PathBuf {
    if index == 0 {
        work_dir.to_path_buf()
    } else {
        work_dir.join(format!("group-{index}"))
    }
}

/// Readable linked-PTX path for PTX group `index` (`<app>.linked.ptx`, `<app>.linked.1.ptx`, ...).
fn linked_ptx_path(linked_ptx: &Path, index: usize) -> PathBuf {
    if index == 0 {
        linked_ptx.to_path_buf()
    } else {
        linked_ptx.with_extension(format!("{index}.ptx"))
    }
}

/// Shared content-addressed RDC link cache directory beside `work_dir`.
fn cache_dir_for(work_dir: &Path) -> PathBuf {
    work_dir.parent().unwrap_or(work_dir).join("rdc-link-cache")
}

/// Sorted union of all kernel entry names across `modules`.
fn kernels_of_modules<'a>(modules: &[&'a RdcContainer]) -> BTreeSet<&'a str> {
    modules
        .iter()
        .flat_map(|module| module.kernels.iter().map(String::as_str))
        .collect()
}

/// Serialize one linked-image `.oxart` bundle replacing `members`.
fn image_blob<'a>(
    members: impl IntoIterator<Item = &'a str>,
    target: &str,
    compile_options: ArtifactCompileOptions,
    payloads: &[ArtifactPayloadSpec<'_>],
    kernels: &BTreeSet<&str>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let name = rdc_linked_image_name(members);
    let mut spec = ArtifactBundleSpec::new(&name, target).with_compile_options(compile_options);
    for payload in payloads {
        spec = spec.with_payload(payload.clone());
    }
    for kernel in kernels {
        spec = spec.with_entry(ArtifactEntrySpec::new(kernel, ArtifactEntryKind::Kernel));
    }
    Ok(oxide_artifacts::build_artifact_blob(&spec)?)
}

/// Append length-delimited `bytes` to `hasher` so boundaries cannot alias.
fn hash_chunk(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

/// Append a tool binary's path and open-file descriptor identity to `hasher`.
///
/// Returns `None` when the file cannot be opened or lacks a strong identity,
/// causing the caller to skip caching rather than risk a stale hit.
fn hash_tool_file(hasher: &mut Sha256, path: &Path) -> Option<()> {
    let file = File::open(path).ok()?;
    let id = ToolFileIdentity::capture(&file)?;
    #[cfg(unix)]
    if !id.has_unix_identity() {
        return None;
    }
    hash_chunk(hasher, path.as_os_str().as_encoded_bytes());
    hasher.update(id.length.to_le_bytes());
    hasher.update(id.modified_seconds.to_le_bytes());
    hasher.update(id.modified_nanoseconds.to_le_bytes());
    hasher.update(id.device.unwrap_or(0).to_le_bytes());
    hasher.update(id.inode.unwrap_or(0).to_le_bytes());
    hasher.update(id.change_time_seconds.unwrap_or(0).to_le_bytes());
    hasher.update(id.change_time_nanoseconds.unwrap_or(0).to_le_bytes());
    Some(())
}

/// Format a 32-byte SHA-256 digest as lowercase hex.
fn hex_digest(digest: &[u8; 32]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}").expect("writing to String cannot fail");
    }
    out
}

/// Compute the SHA-256 cache key for a PTX RDC link group, or `None` when tool
/// file identities cannot be verified.
fn ptx_cache_key(
    member_section_bytes: &[&[u8]],
    optimize: bool,
    tools: &RdcLlvmTools,
) -> Option<String> {
    let mut hasher = Sha256::new();
    hash_chunk(&mut hasher, PTX_CACHE_DOMAIN);
    hash_tool_file(&mut hasher, tools.llvm_link.as_deref()?)?;
    if optimize && let Some(opt) = tools.opt.as_deref() {
        hash_tool_file(&mut hasher, opt)?;
    } else {
        hash_chunk(&mut hasher, b"no-opt");
    }
    hash_tool_file(&mut hasher, &tools.llc)?;
    hasher.update((member_section_bytes.len() as u64).to_le_bytes());
    for bytes in member_section_bytes {
        hash_chunk(&mut hasher, bytes);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    Some(hex_digest(&digest))
}

/// Compute the SHA-256 cache key for an NVVM/LTOIR RDC link group, or `None`
/// when `Finalizer::provenance_digest` is unavailable.
fn nvvm_cache_key(member_section_bytes: &[&[u8]], provenance: &[u8; 32]) -> String {
    let mut hasher = Sha256::new();
    hash_chunk(&mut hasher, NVVM_CACHE_DOMAIN);
    hash_chunk(&mut hasher, provenance);
    hasher.update((member_section_bytes.len() as u64).to_le_bytes());
    for bytes in member_section_bytes {
        hash_chunk(&mut hasher, bytes);
    }
    let digest: [u8; 32] = hasher.finalize().into();
    hex_digest(&digest)
}

/// Atomically publish `bytes` to `dest` via a sibling temporary file so
/// concurrent builds never observe a partially written cache entry.
fn write_cache_file_atomic(dest: &Path, bytes: &[u8]) {
    let Some(parent) = dest.parent() else {
        return;
    };
    if std::fs::create_dir_all(parent).is_err() {
        return;
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = dest.with_extension(format!("tmp-{}-{stamp}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, dest).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The bundles of the crates that are in no link group, in the order of
/// `bundles`. `bundles` has one entry for each crate of the program;
/// `components` are the link groups, as indices into it.
///
/// ```text
/// crates:      app   math-lib   other     (app calls math-lib)
/// components:  [app, math-lib]
/// result:      bundle of `other`
/// ```
///
/// The bundle of a crate in no group is complete: it is that crate's module.
/// The bundle of a crate in a group has open calls, and the group's linked
/// image takes its place.
fn ungrouped_bundles<'a>(bundles: &[Option<&'a [u8]>], components: &[Vec<usize>]) -> Vec<&'a [u8]> {
    let grouped: BTreeSet<usize> = components.iter().flatten().copied().collect();
    bundles
        .iter()
        .enumerate()
        .filter(|(index, _)| !grouped.contains(index))
        .filter_map(|(_, bundle)| *bundle)
        .collect()
}

/// Run the device link of a program over the containers in `own_objects`
/// and `rlib_paths`, and return every serialized `.oxart` bundle that the
/// binary must hold: one linked image for each group of call-connected
/// crates, then the own bundle of each crate that is in no group.
///
/// `resolve_ptx_tools` is invoked at most once, only when at least one PTX
/// group needs linking.
///
/// `fat_lto` selects what a PTX link does after `llvm-link`: `true` runs
/// `opt` over the joined module (`rdc-fatlto`), `false` passes it to `llc`
/// as it is (`rdc`). An NVVM IR link is an LTOIR link in both modes.
pub fn link_device_image(
    own_objects: &[PathBuf],
    rlib_paths: &[PathBuf],
    work_dir: &Path,
    linked_ptx: &Path,
    fat_lto: bool,
    resolve_ptx_tools: impl FnOnce() -> Result<RdcLlvmTools, String>,
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let loaded = collect_containers_with_bytes(own_objects, rlib_paths);
    let containers: Vec<RdcContainer> = loaded.iter().map(|l| l.container.clone()).collect();
    let components = link_components(&containers);
    let cache_dir = cache_dir_for(work_dir);
    let verbose = std::env::var_os("CUDA_OXIDE_VERBOSE").is_some();

    let mut ptx_groups = Vec::new();
    let mut nvvm_groups = Vec::new();
    for component in &components {
        let members: Vec<&RdcContainer> = component.iter().map(|&i| &containers[i]).collect();
        let raw_bytes: Vec<&[u8]> = component
            .iter()
            .map(|&i| loaded[i].section_bytes.as_slice())
            .collect();
        if let Some(mismatch) = settings_mismatch(&members) {
            return Err(mismatch.into());
        }
        if let Some(duplicate) = duplicate_kernel(
            members
                .iter()
                .map(|m| (m.crate_name.as_str(), m.kernels.iter().map(String::as_str))),
        ) {
            return Err(duplicate.into());
        }
        if let Some(clash) = crate_version_clash(&members) {
            return Err(clash.into());
        }
        match members[0].payload_kind {
            RdcPayloadKind::LlvmIr => ptx_groups.push((members, raw_bytes)),
            RdcPayloadKind::NvvmIr => nvvm_groups.push((members, raw_bytes)),
        }
    }

    let mut blobs = Vec::new();
    if !ptx_groups.is_empty() {
        let tools = resolve_ptx_tools()?;
        for (index, (members, raw_bytes)) in ptx_groups.iter().enumerate() {
            let ptx = link_ptx_group(
                members,
                raw_bytes,
                &tools,
                &group_work_dir(work_dir, index),
                &cache_dir,
                fat_lto,
                verbose,
            )?;
            let _ = std::fs::write(linked_ptx_path(linked_ptx, index), &ptx);
            blobs.push(image_blob(
                members.iter().map(|m| m.bundle.as_str()),
                &members[0].target,
                members[0].compile_options,
                &[ArtifactPayloadSpec::new(
                    ArtifactPayloadKind::Ptx,
                    "rdc-linked-image",
                    &ptx,
                )],
                &kernels_of_modules(members),
            )?);
        }
    }

    // Remove stale `<crate>.linked[.N].ptx` files from previous builds when fewer
    // PTX groups exist now.
    for index in ptx_groups.len().. {
        let stale = linked_ptx_path(linked_ptx, index);
        if std::fs::remove_file(&stale).is_err() && index > 0 {
            break;
        }
    }

    if !nvvm_groups.is_empty() {
        blobs.extend(link_nvvm_groups(&nvvm_groups, &cache_dir, verbose)?);
    }

    let bundles: Vec<Option<&[u8]>> = loaded.iter().map(|l| l.bundle.as_deref()).collect();
    blobs.extend(
        ungrouped_bundles(&bundles, &components)
            .into_iter()
            .map(<[u8]>::to_vec),
    );

    Ok(blobs)
}

/// The symbols that stay public when `opt` runs over the linked module of
/// `modules`: kernel entries, exported device functions and globals.
///
/// ```text
/// kernel                              public   the host launches it
/// #[device(export)], #[tile_export]   public   code outside the program calls it
/// global                              public   the host can look it up by name
/// other #[device] function            left out: deleted once every call is inlined
/// ```
///
/// Uses the structured `defined_functions` set rather than reparsing `.ll`.
fn link_public_symbols(modules: &[&RdcContainer]) -> Vec<String> {
    let kernels = kernels_of_modules(modules);
    let exports: BTreeSet<&str> = modules
        .iter()
        .flat_map(|m| m.exports.iter().map(String::as_str))
        .collect();
    let defined_fns: BTreeSet<&str> = modules
        .iter()
        .flat_map(|m| m.defined_functions.iter().map(String::as_str))
        .collect();
    modules
        .iter()
        .flat_map(|m| m.public_symbols.iter().map(String::as_str))
        .chain(exports.iter().copied())
        .filter(|name| {
            kernels.contains(name) || exports.contains(name) || !defined_fns.contains(name)
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_string)
        .collect()
}

/// Link one PTX RDC group via `llvm-link` -> `opt` -> `llc`, consulting the
/// content-addressed cache in `cache_dir` before spawning external tools.
/// Without `fat_lto` the link has no `opt` step.
fn link_ptx_group(
    modules: &[&RdcContainer],
    raw_bytes: &[&[u8]],
    tools: &RdcLlvmTools,
    work_dir: &Path,
    cache_dir: &Path,
    fat_lto: bool,
    verbose: bool,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let first = modules.first().ok_or("no LLVM IR to link")?;
    let settings = merged_ptx_settings(modules).ok_or("missing PTX settings in RDC container")?;
    let optimize = settings.optimize && fat_lto;
    let cache_key = ptx_cache_key(raw_bytes, optimize, tools);
    if let Some(key) = cache_key.as_deref() {
        let cached_ptx = cache_dir.join(format!("{key}.ptx"));
        if let Ok(bytes) = std::fs::read(&cached_ptx)
            && !bytes.is_empty()
        {
            if verbose {
                eprintln!(
                    "[cuda_artifact_finalizer] RDC PTX link cache hit ({} crates, key {})",
                    modules.len(),
                    &key[..12]
                );
            }
            return Ok(bytes);
        }
    }

    let llvm_link = tools
        .llvm_link
        .as_deref()
        .ok_or("no llvm-link next to the selected llc")?;
    std::fs::create_dir_all(work_dir)?;

    let run = |tool: &str, command: &mut std::process::Command| -> Result<(), String> {
        let output = command
            .output()
            .map_err(|error| format!("failed to run {tool}: {error}"))?;
        if output.status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lines: Vec<&str> = stderr.lines().take(6).collect();
        Err(format!("{tool} failed: {}", lines.join(" | ")))
    };

    let mut inputs = Vec::new();
    for (index, module) in modules.iter().enumerate() {
        let path = work_dir.join(format!("{index}-{}.ll", module.crate_name));
        std::fs::write(&path, &module.ir)?;
        inputs.push(path);
    }
    let linked = work_dir.join("linked.ll");
    run(
        "llvm-link",
        std::process::Command::new(llvm_link)
            .arg("-S")
            .arg("-o")
            .arg(&linked)
            .args(&inputs),
    )?;

    let llc_input = match tools.opt.as_deref() {
        Some(opt) if optimize => {
            let public = link_public_symbols(modules);
            let opt_args = rdc_opt_args(&public, &first.target, settings.uses_libdevice)?;
            let optimized = work_dir.join("linked.opt.ll");
            run(
                "opt",
                std::process::Command::new(opt)
                    .args(&opt_args)
                    .arg(&linked)
                    .arg("-S")
                    .arg("-o")
                    .arg(&optimized),
            )?;
            optimized
        }
        _ => linked,
    };

    let ptx_path = work_dir.join("linked.ptx");
    let llc_args = rdc_llc_args(&first.target, &settings);
    run(
        "llc",
        std::process::Command::new(&tools.llc)
            .args(&llc_args)
            .arg(&llc_input)
            .arg("-o")
            .arg(&ptx_path),
    )?;
    let mut ptx = std::fs::read_to_string(&ptx_path)?;
    if settings.line_table_debug {
        ptx = strip_target_debug_from_ptx_text(&ptx)?;
    }
    for kernel in modules.iter().flat_map(|module| &module.kernels) {
        if !ptx_has_entry(&ptx, kernel) {
            return Err(format!("the linked PTX has no entry `{kernel}`").into());
        }
    }
    let bytes = ptx.into_bytes();
    if let Some(key) = cache_key.as_deref() {
        write_cache_file_atomic(&cache_dir.join(format!("{key}.ptx")), &bytes);
    }
    Ok(bytes)
}

/// Link all NVVM IR RDC groups via `libNVVM` (`-gen-lto`) and `nvJitLink`
/// (`-lto`), consulting `cache_dir` before invoking the CUDA compiler libraries.
#[allow(clippy::type_complexity)]
fn link_nvvm_groups(
    groups: &[(Vec<&RdcContainer>, Vec<&[u8]>)],
    cache_dir: &Path,
    verbose: bool,
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let start = std::time::Instant::now();
    let finalizer = Finalizer::discover()?;
    let discovered = start.elapsed();
    let provenance = finalizer.provenance_digest();

    let mut blobs = Vec::new();
    for (members, raw_bytes) in groups {
        let first = members[0];
        let cache_key = provenance.as_ref().map(|p| nvvm_cache_key(raw_bytes, p));
        if let Some(key) = cache_key.as_deref() {
            let cached_blob = cache_dir.join(format!("{key}.oxart"));
            if let Ok(blob) = std::fs::read(&cached_blob)
                && !blob.is_empty()
            {
                if verbose {
                    eprintln!(
                        "[cuda_artifact_finalizer] RDC LTOIR link cache hit ({} crates, key {})",
                        members.len(),
                        &key[..12]
                    );
                }
                blobs.push(blob);
                continue;
            }
        }

        let arch: CudaArch = first.target.parse()?;
        // Pre-Blackwell unsuffixed targets also carry PTX so newer GPUs can JIT
        // the linked bundle at load time, matching single-crate NVVM bundles.
        let with_ptx = arch.suffix().is_none() && arch.uses_legacy_llvm();
        let debug = match first.compile_options.debug_policy() {
            ArtifactDebugPolicy::None => DebugPolicy::None,
            ArtifactDebugPolicy::LineTables => DebugPolicy::LineTables,
            ArtifactDebugPolicy::Full => DebugPolicy::Full,
        };
        let options = FinalizationOptions::new(arch)
            .with_fma_contraction(first.compile_options.fma_contraction_enabled())
            .with_debug_policy(debug);
        let kernels = kernels_of_modules(members);
        let expected: Vec<&str> = kernels.iter().copied().collect();

        let compile_start = std::time::Instant::now();
        let mut ltoir_modules = Vec::new();
        for member in members {
            let ltoir = finalizer.compiler().compile_nvvm_ir_to_ltoir(
                &member.bundle,
                member.ir.as_bytes(),
                &options,
            )?;
            ltoir_modules.push((format!("{}.ltoir", member.bundle), ltoir));
        }
        let inputs: Vec<NamedInput<'_>> = ltoir_modules
            .iter()
            .map(|(name, ltoir)| NamedInput::new(name, ltoir))
            .collect();
        let compiled = compile_start.elapsed();

        let link_start = std::time::Instant::now();
        let cubin = finalizer.link_ltoir(&inputs, &options, FinalizerOutput::Cubin, &expected)?;
        let ptx = with_ptx
            .then(|| finalizer.link_ltoir(&inputs, &options, FinalizerOutput::Ptx, &expected))
            .transpose()?;
        if verbose {
            let outputs = if ptx.is_some() {
                "cubin and PTX"
            } else {
                "cubin"
            };
            eprintln!(
                "[cuda_artifact_finalizer] RDC LTOIR link: find tools {discovered:.2?}, \
                 NVVM IR to LTOIR {compiled:.2?}, nvJitLink {:.2?} ({outputs})",
                link_start.elapsed()
            );
        }

        let mut payloads = vec![ArtifactPayloadSpec::new(
            ArtifactPayloadKind::Cubin,
            "rdc-linked-image",
            &cubin,
        )];
        if let Some(ptx) = ptx.as_deref() {
            payloads.push(ArtifactPayloadSpec::new(
                ArtifactPayloadKind::Ptx,
                "rdc-linked-image-ptx",
                ptx,
            ));
        }
        let blob = image_blob(
            members.iter().map(|m| m.bundle.as_str()),
            &first.target,
            first.compile_options,
            &payloads,
            &kernels,
        )?;
        if let Some(key) = cache_key.as_deref() {
            write_cache_file_atomic(&cache_dir.join(format!("{key}.oxart")), &blob);
        }
        blobs.push(blob);
    }
    Ok(blobs)
}

/// True if `ptx` defines a `.entry <kernel>(` kernel entry point.
fn ptx_has_entry(ptx: &str, kernel: &str) -> bool {
    ptx.lines().any(|line| {
        line.split_once(".entry ")
            .and_then(|(_, rest)| rest.split_once('('))
            .is_some_and(|(name, _)| name.trim() == kernel)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic [`RdcContainer`] with structured `defines` and
    /// `declares` and an empty IR body, proving grouping never inspects `.ll`.
    fn synthetic_container(crate_name: &str, defines: &[&str], declares: &[&str]) -> RdcContainer {
        RdcContainer {
            crate_name: crate_name.to_string(),
            bundle: crate_name.to_string(),
            target: "sm_89".to_string(),
            compile_options: ArtifactCompileOptions::new(),
            payload_kind: RdcPayloadKind::LlvmIr,
            ptx_settings: Some(RdcPtxSettings {
                short_ptr: true,
                allow_fma: true,
                line_table_debug: false,
                debug_variables: false,
                optimize: true,
                uses_libdevice: false,
                ptx_feature: None,
            }),
            kernels: Vec::new(),
            exports: Vec::new(),
            defined_functions: defines.iter().map(|s| (*s).to_string()).collect(),
            declared_functions: declares.iter().map(|s| (*s).to_string()).collect(),
            public_symbols: Vec::new(),
            uses: Vec::new(),
            ir: String::new(),
        }
    }

    /// Modules are joined only when one declares a function that another
    /// defines in its structured symbol table, with empty `.ir` strings.
    #[test]
    fn only_modules_that_call_each_other_form_a_group() {
        let app = synthetic_container("app", &["kernel"], &["helper"]);
        let lib = synthetic_container("lib", &["helper"], &[]);
        let other = synthetic_container("other", &["local"], &["missing"]);
        assert_eq!(link_components(&[app.clone(), lib.clone()]), [[0, 1]]);
        assert_eq!(link_components(&[lib.clone(), app.clone()]), [[0, 1]]);
        assert!(link_components(std::slice::from_ref(&app)).is_empty());
        assert!(link_components(&[app.clone(), other.clone()]).is_empty());
        assert_eq!(link_components(&[other, app, lib]), [[1, 2]]);
    }

    /// Two pairs of crates form two groups, and a transitive call chain forms
    /// one group spanning every crate of the chain.
    #[test]
    fn groups_follow_the_calls_also_through_more_modules() {
        let app_a = synthetic_container("app_a", &["run"], &["helper_a"]);
        let lib_a = synthetic_container("lib_a", &["helper_a"], &[]);
        let app_b = synthetic_container("app_b", &["run"], &["helper_b"]);
        let lib_b = synthetic_container("lib_b", &["helper_b"], &[]);
        assert_eq!(
            link_components(&[app_a.clone(), app_b, lib_a, lib_b.clone()]),
            [[0, 2], [1, 3]]
        );
        let middle = synthetic_container("middle", &["helper_a"], &["helper_b"]);
        assert_eq!(link_components(&[app_a, lib_b, middle]), [[0, 1, 2]]);
    }

    /// A four-crate diamond forms one group while an unrelated fifth crate stays
    /// out of every group.
    #[test]
    fn a_diamond_of_crates_is_one_group() {
        let app = synthetic_container("app", &["run"], &["left", "right"]);
        let left = synthetic_container("left", &["left"], &["base"]);
        let right = synthetic_container("right", &["right"], &["base"]);
        let base = synthetic_container("base", &["base"], &[]);
        let other = synthetic_container("other", &["offset"], &[]);
        assert_eq!(
            link_components(&[app, other, left, right, base]),
            [[0, 2, 3, 4]]
        );
    }

    /// Two linked crates defining a kernel of the same name report both crates
    /// and the kernel name.
    #[test]
    fn a_kernel_name_in_two_linked_crates_is_an_error() {
        let message = duplicate_kernel([("app_a", vec!["run", "scale"]), ("app_b", vec!["run"])])
            .expect("duplicate must be found");
        assert!(message.contains("`app_a`") && message.contains("`app_b`"));
        assert!(message.contains("`run`"));
        assert!(duplicate_kernel([("app_a", vec!["run"]), ("app_b", vec!["scale"])]).is_none());
        assert!(duplicate_kernel([("app_a", vec!["run", "run"])]).is_none());
    }

    /// Two versions of one crate in the same linked group report an error on
    /// both PTX and NVVM IR containers.
    #[test]
    fn two_versions_of_one_crate_are_an_error() {
        let module = |crate_name: &str, payload_kind: RdcPayloadKind, uses: &[(&str, &str)]| {
            let mut c = synthetic_container(crate_name, &[], &[]);
            c.payload_kind = payload_kind;
            if payload_kind == RdcPayloadKind::NvvmIr {
                c.ptx_settings = None;
            }
            c.uses = uses
                .iter()
                .map(|(n, id)| ((*n).to_string(), (*id).to_string()))
                .collect();
            c
        };
        for kind in [RdcPayloadKind::LlvmIr, RdcPayloadKind::NvvmIr] {
            let app = module("app", kind, &[("app", "a1"), ("util", "01")]);
            let same = module("lib", kind, &[("lib", "b1"), ("util", "01")]);
            let other = module("lib", kind, &[("lib", "b1"), ("util", "02")]);
            assert_eq!(crate_version_clash(&[&app, &same]), None);
            let message = crate_version_clash(&[&app, &other]).expect("clash must be found");
            assert!(message.contains("`app` and `lib`"), "{message}");
            assert!(message.contains("`util`"), "{message}");
        }
    }

    /// Group file paths keep plain names for group 0 and append an index for
    /// additional groups.
    #[test]
    fn more_groups_get_their_index_in_file_names() {
        let linked = Path::new("/out/app.linked.ptx");
        assert_eq!(linked_ptx_path(linked, 0), linked);
        assert_eq!(
            linked_ptx_path(linked, 1),
            Path::new("/out/app.linked.1.ptx")
        );
        let work = Path::new("/out/work");
        assert_eq!(group_work_dir(work, 0), work);
        assert_eq!(group_work_dir(work, 2), Path::new("/out/work/group-2"));
    }

    /// PTX entry detection matches exact entry names with and without parameters.
    #[test]
    fn ptx_entries_are_found_with_and_without_parameters() {
        let ptx = ".visible .entry scale(\n\t.param .u64 scale_param_0\n)\n{\n}\n\
                   .visible .entry noargs()\n{\n}\n\
                   .visible .entry scale_all(\n)\n";
        assert!(ptx_has_entry(ptx, "scale"));
        assert!(ptx_has_entry(ptx, "noargs"));
        assert!(ptx_has_entry(ptx, "scale_all"));
        assert!(!ptx_has_entry(ptx, "scale_al"));
        assert!(!ptx_has_entry(ptx, "missing"));
    }

    /// The fat LTO link deletes a `#[device]` function once every call to it
    /// is inlined, so its public list leaves such functions out. A kernel,
    /// an exported device function (`#[device(export)]`) and a global stay
    /// public, also when the export is in another crate than the kernel.
    #[test]
    fn link_keeps_kernels_exports_and_globals_public() {
        let mut app = synthetic_container("app", &["run", "app_helper"], &["scale"]);
        app.kernels = vec!["run".to_string()];
        app.public_symbols = vec!["COEFFS".to_string(), "run".to_string()];
        let mut lib = synthetic_container("lib", &["scale", "callable"], &[]);
        lib.exports = vec!["callable".to_string()];
        // In RDC mode a crate keeps each of its `#[device]` functions public
        // for its own `opt` run: another crate may call them.
        lib.public_symbols = vec!["callable".to_string(), "scale".to_string()];

        assert_eq!(
            link_public_symbols(&[&app, &lib]),
            ["COEFFS", "callable", "run"]
        );

        // Without the export marker the function is an ordinary `#[device]`
        // function, and the link may delete it.
        lib.exports.clear();
        assert_eq!(link_public_symbols(&[&app, &lib]), ["COEFFS", "run"]);
    }

    /// The binary holds the own bundle of a crate only when the crate is in
    /// no link group. The bundle of a crate in a group has open calls; the
    /// group's linked image takes its place.
    #[test]
    fn only_crates_in_no_group_keep_their_own_bundle() {
        let bundles: [Option<&[u8]>; 4] = [Some(b"app"), None, Some(b"other"), Some(b"lib")];
        // `app` (0) and `lib` (3) call each other; 1 has no kernels and so
        // no bundle; `other` (2) stands alone.
        assert_eq!(ungrouped_bundles(&bundles, &[vec![0, 3]]), [b"other"]);
        assert_eq!(
            ungrouped_bundles(&bundles, &[]),
            [&b"app"[..], b"other", b"lib"]
        );
        assert!(ungrouped_bundles(&bundles, &[vec![0, 2, 3]]).is_empty());
    }

    /// A program of one crate has no group: the device link runs no tool
    /// and returns the crate's bundle as the crate wrote it into the
    /// container object.
    #[test]
    fn device_link_returns_the_bundle_of_a_lone_crate_unchanged() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oxide-rdc-lone-crate-test-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut module = RdcModuleOutput {
            payload_kind: RdcPayloadKind::NvvmIr,
            ir: "; test ir\n".to_string(),
            defined_functions: vec!["run".to_string()],
            declared_functions: Vec::new(),
            public_symbols: vec!["run".to_string()],
            ptx_settings: None,
        };
        let mut object = |name: &str, bundle: Option<&[u8]>| {
            let path = dir.join(format!("{name}.{IR_OBJECT_KIND}.o"));
            module.defined_functions = vec![format!("run_{name}")];
            let bytes = ir_container_object(
                "x86_64-unknown-linux-gnu",
                &RdcContainerSpec {
                    crate_name: name,
                    bundle: name,
                    target: "sm_89",
                    compile_options: ArtifactCompileOptions::new(),
                    kernels: &[],
                    exports: &[],
                    uses: &[],
                    module: &module,
                },
                bundle,
            )
            .unwrap();
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let app = object("app", Some(b"the bundle of app"));
        let no_kernels = object("lib", None);

        let blobs = link_device_image(
            &[app, no_kernels],
            &[],
            &dir.join("work"),
            &dir.join("app.linked.ptx"),
            true,
            || Err("a program without a link group needs no tool".to_string()),
        )
        .unwrap();
        assert_eq!(blobs, [b"the bundle of app".to_vec()]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Both LLVM IR and NVVM IR `.oxir` containers round-trip all structured
    /// fields and semantic flags without embedding local tool paths.
    #[test]
    fn ir_container_round_trips_both_payload_kinds_without_tool_paths() {
        let ptx_mod = RdcModuleOutput {
            payload_kind: RdcPayloadKind::LlvmIr,
            ir: "define void @kernel() {\n  ret void\n}\n".to_string(),
            defined_functions: vec!["helper".to_string(), "kernel".to_string()],
            declared_functions: vec!["upstream_fn".to_string()],
            public_symbols: vec!["helper".to_string(), "kernel".to_string()],
            ptx_settings: Some(RdcPtxSettings {
                short_ptr: true,
                allow_fma: false,
                line_table_debug: true,
                debug_variables: false,
                optimize: true,
                uses_libdevice: true,
                ptx_feature: Some("+ptx87".to_string()),
            }),
        };
        let options = ArtifactCompileOptions::new()
            .with_fma_contraction(false)
            .with_debug_policy(ArtifactDebugPolicy::LineTables);
        let uses = vec![("util".to_string(), "1f".to_string())];
        let obj = ir_container_object(
            "x86_64-unknown-linux-gnu",
            &RdcContainerSpec {
                crate_name: "lib",
                bundle: "math-lib",
                target: "sm_90a",
                compile_options: options,
                kernels: &["kernel"],
                exports: &["helper"],
                uses: &uses,
                module: &ptx_mod,
            },
            None,
        )
        .expect("build ELF container");
        let parsed = ir_container_of_object(&obj).expect("parse ELF container");
        assert_eq!(parsed.crate_name, "lib");
        assert_eq!(parsed.bundle, "math-lib");
        assert_eq!(parsed.target, "sm_90a");
        assert_eq!(parsed.compile_options, options);
        assert_eq!(parsed.payload_kind, RdcPayloadKind::LlvmIr);
        assert_eq!(parsed.ptx_settings, ptx_mod.ptx_settings);
        assert_eq!(parsed.kernels, ["kernel"]);
        assert_eq!(parsed.exports, ["helper"]);
        assert_eq!(parsed.defined_functions, ["helper", "kernel"]);
        assert_eq!(parsed.declared_functions, ["upstream_fn"]);
        assert_eq!(parsed.public_symbols, ["helper", "kernel"]);
        assert_eq!(parsed.uses, uses);
        assert_eq!(parsed.ir, ptx_mod.ir);

        let nvvm_mod = RdcModuleOutput {
            payload_kind: RdcPayloadKind::NvvmIr,
            ir: "; nvvm ir\n".to_string(),
            defined_functions: vec!["helper".to_string()],
            declared_functions: Vec::new(),
            public_symbols: vec!["helper".to_string()],
            ptx_settings: None,
        };
        let nvvm_obj = ir_container_object(
            "aarch64-unknown-linux-gnu",
            &RdcContainerSpec {
                crate_name: "lib_nvvm",
                bundle: "lib-nvvm",
                target: "sm_120a",
                compile_options: ArtifactCompileOptions::new(),
                kernels: &[],
                exports: &[],
                uses: &uses,
                module: &nvvm_mod,
            },
            None,
        )
        .expect("build NVVM ELF container");
        let parsed_nvvm = ir_container_of_object(&nvvm_obj).expect("parse NVVM container");
        assert_eq!(parsed_nvvm.payload_kind, RdcPayloadKind::NvvmIr);
        assert_eq!(parsed_nvvm.ptx_settings, None);
        assert_eq!(parsed_nvvm.uses, uses);
    }

    /// Mismatched targets, optimization toggles, or output modes fail closed,
    /// while compatible `+ptxXX` floors and `uses_libdevice` union cleanly.
    #[test]
    fn mixed_device_settings_are_reported_and_compatible_floors_merge() {
        let app = synthetic_container("app", &[], &[]);
        let mut diff_target = app.clone();
        diff_target.crate_name = "lib".to_string();
        diff_target.target = "sm_90".to_string();
        let msg = settings_mismatch(&[&app, &diff_target]).unwrap();
        assert!(msg.contains("`app` and `lib`") && msg.contains("target (sm_89 and sm_90)"));

        let mut no_opt = app.clone();
        no_opt.crate_name = "lib".to_string();
        no_opt.ptx_settings.as_mut().unwrap().optimize = false;
        let msg = settings_mismatch(&[&app, &no_opt]).unwrap();
        assert!(msg.contains("optimization on and off"));

        let mut nvvm = app.clone();
        nvvm.crate_name = "lib".to_string();
        nvvm.payload_kind = RdcPayloadKind::NvvmIr;
        nvvm.ptx_settings = None;
        let msg = settings_mismatch(&[&app, &nvvm]).unwrap();
        assert!(msg.contains("output mode (PTX and NVVM IR)"));

        let mut with_libdevice_and_isa = app.clone();
        with_libdevice_and_isa.crate_name = "lib".to_string();
        with_libdevice_and_isa
            .ptx_settings
            .as_mut()
            .unwrap()
            .uses_libdevice = true;
        with_libdevice_and_isa
            .ptx_settings
            .as_mut()
            .unwrap()
            .ptx_feature = Some("+ptx87".to_string());
        let mut lower_isa = app.clone();
        lower_isa.ptx_settings.as_mut().unwrap().ptx_feature = Some("+ptx85".to_string());
        assert_eq!(
            settings_mismatch(&[&lower_isa, &with_libdevice_and_isa]),
            None
        );
        let merged = merged_ptx_settings(&[&lower_isa, &with_libdevice_and_isa]).unwrap();
        assert!(merged.uses_libdevice);
        assert_eq!(merged.ptx_feature.as_deref(), Some("+ptx87"));
    }

    /// Repeating a PTX RDC link with unchanged `.oxir` containers and unchanged
    /// tool binaries serves the cached PTX without invoking the tools again.
    #[cfg(unix)]
    #[test]
    fn ptx_link_cache_reuses_identical_link_without_rerunning_tools() {
        use std::os::unix::fs::PermissionsExt;

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "oxide-rdc-cache-test-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let count_file = dir.join("invocations.txt");
        let tool_script = dir.join("fake-tool.sh");
        // Fake tool: appends one line to `invocations.txt` on each run and
        // writes valid PTX containing `.entry run()` to `-o <out>`.
        std::fs::write(
            &tool_script,
            format!(
                "#!/usr/bin/env bash\necho run >> '{}'\nout=''\nwhile [[ $# -gt 0 ]]; do\n  if [[ \"$1\" == \"-o\" ]]; then out=\"$2\"; shift 2; else shift; fi\ndone\nprintf '.version 8.5\\n.target sm_89\\n.visible .entry run()\\n{{\\n\\tret;\\n}}\\n' > \"$out\"\n",
                count_file.display()
            ),
        )
        .unwrap();
        std::fs::set_permissions(&tool_script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let make_obj = |name: &str, kernels: &[&str], defines: &[&str], declares: &[&str]| {
            let path = dir.join(format!("{name}.{IR_OBJECT_KIND}.o"));
            let module = RdcModuleOutput {
                payload_kind: RdcPayloadKind::LlvmIr,
                ir: "; test ir\n".to_string(),
                defined_functions: defines.iter().map(|s| (*s).to_string()).collect(),
                declared_functions: declares.iter().map(|s| (*s).to_string()).collect(),
                public_symbols: kernels.iter().map(|s| (*s).to_string()).collect(),
                ptx_settings: Some(RdcPtxSettings {
                    short_ptr: true,
                    allow_fma: true,
                    line_table_debug: false,
                    debug_variables: false,
                    optimize: true,
                    uses_libdevice: false,
                    ptx_feature: None,
                }),
            };
            let bytes = ir_container_object(
                "x86_64-unknown-linux-gnu",
                &RdcContainerSpec {
                    crate_name: name,
                    bundle: name,
                    target: "sm_89",
                    compile_options: ArtifactCompileOptions::new(),
                    kernels,
                    exports: &[],
                    uses: &[],
                    module: &module,
                },
                // Each crate has a bundle of its own. Both crates are in the
                // one link group, so the link must not return these.
                Some(format!("bundle of {name}").as_bytes()),
            )
            .unwrap();
            std::fs::write(&path, bytes).unwrap();
            path
        };

        let app_obj = make_obj("app", &["run"], &["run"], &["helper"]);
        let lib_obj = make_obj("lib", &[], &["helper"], &[]);
        let work = dir.join("work");
        let linked_ptx = dir.join("app.linked.ptx");
        let tools = RdcLlvmTools {
            llvm_link: Some(tool_script.clone()),
            opt: Some(tool_script.clone()),
            llc: tool_script.clone(),
        };

        // First link, `rdc` mode: cache miss -> runs `llvm-link` + `llc`
        // (2 invocations), and no `opt`.
        let first_blobs = link_device_image(
            &[app_obj.clone(), lib_obj.clone()],
            &[],
            &work,
            &linked_ptx,
            false,
            || Ok(tools.clone()),
        )
        .unwrap();
        assert_eq!(first_blobs.len(), 1);
        let calls_after_first = std::fs::read_to_string(&count_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(calls_after_first, 2);

        // Second link with identical inputs: cache hit -> 0 new invocations!
        let second_blobs = link_device_image(
            &[app_obj.clone(), lib_obj.clone()],
            &[],
            &work,
            &linked_ptx,
            false,
            || Ok(tools.clone()),
        )
        .unwrap();
        assert_eq!(second_blobs, first_blobs);
        let calls_after_second = std::fs::read_to_string(&count_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(
            calls_after_second, 2,
            "second link must hit cache without spawning tools"
        );

        // The same inputs in `rdc-fatlto` mode are another link: it has its
        // own cache entry and runs `llvm-link` + `opt` + `llc`.
        link_device_image(&[app_obj, lib_obj], &[], &work, &linked_ptx, true, || {
            Ok(tools.clone())
        })
        .unwrap();
        let calls_after_fat_lto = std::fs::read_to_string(&count_file)
            .unwrap()
            .lines()
            .count();
        assert_eq!(
            calls_after_fat_lto, 5,
            "the fat LTO link must run opt and must not reuse the rdc image"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
