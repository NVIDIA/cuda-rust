/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! The device link of RDC mode: one LLVM link at the final host link.
//!
//! In RDC mode a crate compiles its own kernels and `#[device]` functions
//! once. A `#[device]` function of another crate is only declared, so the
//! crate's PTX is not complete alone. Each crate therefore also stores its
//! optimized LLVM IR (an "IR container", see [`ir_container_object`]) in its
//! rlib. The final host link is the one place that knows every crate of the
//! program, so it joins them there:
//!
//! ```text
//! crate A: A.opt.ll ─┐
//!                    ├─► llvm-link ─► opt ─► llc ─► one PTX module
//! crate B: B.opt.ll ─┘                                   │
//!                                                        ▼
//!                      extra `.oxart` object with a linked image
//!                      bundle (PTX payload) that names A and B
//! crate C: calls no other crate and no crate calls it: not linked,
//!          its own bundle is complete
//! ```
//!
//! Only crates that a device call connects are joined. Each such group
//! gets its own image, so crates with nothing in common stay separate
//! modules, as in whole-program mode.
//!
//! `opt` sees the whole program there, so it inlines across crates as in
//! whole-program mode. The stages before LLVM (MIR import, transforms,
//! lowering) are the expensive ones, and each function goes through them
//! once. The host library loads the image in place of a crate's own bundle.
//!
//! With NVVM IR output (the libNVVM backend) the same link runs one level
//! down, with NVIDIA's own tools. Each crate's bundle holds its NVVM IR, and
//! the final host link compiles each one to LTOIR and links them with
//! nvJitLink, which inlines across the modules:
//!
//! ```text
//! crate A: A.ll (NVVM IR) ─► libNVVM ─► A.ltoir ─┐
//!                                                ├─► nvJitLink -lto ─► one cubin
//! crate B: B.ll (NVVM IR) ─► libNVVM ─► B.ltoir ─┘
//! ```
//!
//! No link runs when no crate calls a device function of another crate:
//! each crate's own bundle is then complete, as in whole-program mode.
//!
//! The image of an NVVM IR build also holds PTX of the same link when the
//! target is a standard pre-Blackwell one, such as `sm_80`. The cubin runs
//! only on GPUs of its target's generation; the PTX is for a newer GPU.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use cuda_artifact_finalizer::rdc_image::{is_rdc_linked_image_name, rdc_linked_image_name};
use cuda_artifact_finalizer::{
    CudaArch, DebugPolicy, FinalizationOptions, Finalizer, FinalizerOutput, NamedInput,
};
use oxide_artifacts::{
    ArtifactBundleSpec, ArtifactCompileOptions, ArtifactDebugPolicy, ArtifactEntryKind,
    ArtifactEntrySpec, ArtifactPayloadKind, ArtifactPayloadSpec, OwnedArtifactBundle,
};
use rustc_codegen_ssa::{CompiledModules, CrateInfo};

/// Name prefix of the compiled modules that hold this crate's own artifact
/// objects. `join_codegen` gives each one this prefix and an index.
pub(crate) const ARTIFACT_MODULE_PREFIX: &str = "oxide_artifact_embed_";

/// Kind of the objects that embed a crate's device artifact (`.oxart`), as
/// `write_artifact_object` gets it. The file name has the kind between dots.
const ARTIFACT_OBJECT_KIND: &str = "embed";

/// Kind of the objects that carry an IR container, as passed to
/// `write_artifact_object`. The file name has the kind between dots.
pub(crate) const IR_OBJECT_KIND: &str = "rdc-ir";

/// ELF section that holds an IR container.
const IR_SECTION: &str = ".oxir";

/// Line that separates the recipe from the LLVM IR in an IR container.
const IR_SEPARATOR: &str = "---llvm-ir---\n";

/// ELF section flag `SHF_EXCLUDE`: the linker leaves the section out of an
/// executable or shared library. The IR is build-time data only.
const SHF_EXCLUDE: u64 = 0x8000_0000;

/// True if RDC mode is supported for programs of `host_target`: an ELF
/// Linux host, for which [`ir_container_object`] can write its object.
/// Every other host stays in whole-program mode.
pub(crate) fn host_is_supported(host_target: &str) -> bool {
    host_target.contains("linux")
        && (host_target.starts_with("x86_64") || host_target.starts_with("aarch64"))
}

/// One crate's device code as optimized LLVM IR, with the recipe that turns
/// it into PTX. Read back from an IR container.
pub(crate) struct IrModule {
    /// Crate name, for file names and messages.
    crate_name: String,
    /// Name of the crate's own artifact bundle, which the linked image
    /// replaces. It is the Cargo package name when Cargo runs the build.
    bundle: String,
    /// Path of `llvm-link`; `None` if the crate's build found none.
    llvm_link: Option<String>,
    /// Path of `opt`; `None` if the crate was built without `opt`.
    opt: Option<String>,
    /// Path of `llc`.
    llc: String,
    /// `opt` arguments, without the list of external symbols.
    opt_args: Vec<String>,
    /// `llc` arguments, without input and output.
    llc_args: Vec<String>,
    /// Symbols of this module that must stay external after `opt`.
    public: Vec<String>,
    /// Kernel entry names of this module.
    kernels: Vec<String>,
    /// The crates whose functions this module holds, each as its name and
    /// its identity (rustc's stable crate ID, as text). Two versions of one
    /// crate have one name and two identities; see [`crate_version_clash`].
    uses: Vec<(String, String)>,
    /// Device target of the module, for example `sm_90a`.
    target: String,
    /// The LLVM IR text.
    ir: String,
}

/// Build the object that carries one crate's IR container.
///
/// `recipe` is the link recipe that the PTX path wrote (it names the LLVM
/// IR file), `bundle` the name of the crate's artifact bundle, `target`
/// the crate's device target, `kernels` its kernel entry names and `uses`
/// the name and identity of each crate whose functions the IR holds.
/// `None` when the recipe names no readable IR file.
///
/// ```text
/// section .oxir (SHF_EXCLUDE):
///   crate<TAB>name
///   bundle<TAB>name
///   target<TAB>sm_90a
///   kernel<TAB>name                (one line for each kernel)
///   uses<TAB>crate name<TAB>crate identity   (one line for each crate)
///   recipe lines (tools, opt-arg, llc-arg, public), without the `ir` line
///   ---llvm-ir---
///   LLVM IR text
/// ```
///
/// The object goes into the crate's rlib like the artifact object. No
/// symbol names it, so the host linker never extracts it, and the section
/// is excluded from a final image that links it directly.
pub(crate) fn ir_container_object(
    host_target: &str,
    crate_name: &str,
    bundle: &str,
    target: &str,
    kernels: &[&str],
    uses: &[(String, String)],
    recipe: &str,
) -> Result<Option<Vec<u8>>, Box<dyn std::error::Error>> {
    use object::write::Object;
    use object::{SectionFlags, SectionKind};

    let architecture = if host_target.starts_with("aarch64") {
        object::Architecture::Aarch64
    } else {
        object::Architecture::X86_64
    };
    let Some(ir_path) = recipe.lines().find_map(|line| line.strip_prefix("ir\t")) else {
        return Ok(None);
    };
    let Ok(ir) = std::fs::read_to_string(ir_path) else {
        return Ok(None);
    };
    let mut container = format!("crate\t{crate_name}\nbundle\t{bundle}\ntarget\t{target}\n");
    for kernel in kernels {
        container.push_str(&format!("kernel\t{kernel}\n"));
    }
    for (name, identity) in uses {
        container.push_str(&format!("uses\t{name}\t{identity}\n"));
    }
    for line in recipe.lines().filter(|line| !line.starts_with("ir\t")) {
        container.push_str(line);
        container.push('\n');
    }
    container.push_str(IR_SEPARATOR);
    container.push_str(&ir);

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
    Ok(Some(object.write()?))
}

/// Parse the text of an IR container; see [`ir_container_object`]. `None`
/// if the text has no separator or names no `llc`.
fn parse_ir_container(text: &str) -> Option<IrModule> {
    let (recipe, ir) = text.split_once(IR_SEPARATOR)?;
    let values = |key: &str| -> Vec<String> {
        recipe
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(name, _)| *name == key)
            .map(|(_, value)| value.to_string())
            .collect()
    };
    let one = |key: &str| values(key).into_iter().next();
    let crate_name = one("crate")?;
    Some(IrModule {
        bundle: one("bundle").unwrap_or_else(|| crate_name.clone()),
        crate_name,
        llvm_link: one("llvm-link"),
        opt: one("opt"),
        llc: one("llc")?,
        opt_args: values("opt-arg"),
        llc_args: values("llc-arg"),
        public: values("public"),
        kernels: values("kernel"),
        uses: values("uses")
            .iter()
            .filter_map(|value| value.split_once('\t'))
            .map(|(name, identity)| (name.to_string(), identity.to_string()))
            .collect(),
        target: one("target")?,
        ir: ir.to_string(),
    })
}

/// The IR container in one object file, if it has one.
fn ir_module_of_object(bytes: &[u8]) -> Option<IrModule> {
    use object::{Object, ObjectSection};

    let file = object::File::parse(bytes).ok()?;
    let data = file.section_by_name(IR_SECTION)?.data().ok()?;
    parse_ir_container(std::str::from_utf8(data).ok()?)
}

/// The data of each member of the rlib archive at `path` whose file name
/// has `.<kind>.` in it. The archive is read through a cache, so the large
/// host objects of a dependency stay on disk. Empty when the file is not a
/// readable archive.
fn members_of_rlib(path: &Path, kind: &str) -> Vec<Vec<u8>> {
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let cache = object::ReadCache::new(file);
    let Ok(archive) = object::read::archive::ArchiveFile::parse(&cache) else {
        return Vec::new();
    };
    let marker = format!(".{kind}.");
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

/// Read the IR containers of the final image: this crate's own, then the
/// one in the rlib of each crate it links, in rustc's order.
fn collect_ir_modules(compiled_modules: &CompiledModules, crate_info: &CrateInfo) -> Vec<IrModule> {
    let marker = format!(".{IR_OBJECT_KIND}.");
    let mut modules = Vec::new();
    for module in &compiled_modules.modules {
        if module.name.starts_with(ARTIFACT_MODULE_PREFIX)
            && let Some(path) = module.object.as_deref()
            && path.to_string_lossy().contains(&marker)
            && let Ok(bytes) = std::fs::read(path)
        {
            modules.extend(ir_module_of_object(&bytes));
        }
    }
    for cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info
            .used_crate_source
            .get(cnum)
            .and_then(|source| source.rlib.as_deref())
        {
            for bytes in members_of_rlib(rlib, IR_OBJECT_KIND) {
                modules.extend(ir_module_of_object(&bytes));
            }
        }
    }
    modules
}

/// The name of the function that an LLVM IR line defines or declares: the
/// text between the first `@` and the next `(`. `None` for a line that does
/// not start with `keyword` (`"define "` or `"declare "`) and for an LLVM
/// intrinsic, which is not a link symbol.
fn ir_function_name<'a>(line: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = line.strip_prefix(keyword)?;
    let (_, after_at) = rest.split_once('@')?;
    let (name, _) = after_at.split_once('(')?;
    let name = name.trim_matches('"');
    (!name.starts_with("llvm.")).then_some(name)
}

/// The groups of modules that the link must join, as indices into
/// `modules` (LLVM IR texts). Two modules are in one group when one of
/// them declares a function that the other defines, directly or through
/// more modules.
///
/// ```text
/// app: declare @helper     lib: define @helper     other: (no such call)
///        └──────────── one group: [app, lib] ──┘     no group: stays alone
/// ```
///
/// A module that is in no group is complete alone, and no link touches
/// it. So two crates with nothing in common can each have a kernel with
/// the same name, and each stays its own module with its own device
/// globals, as in whole-program mode. Groups come in the order of their
/// first module, and each has two or more modules.
fn link_components(modules: &[&str]) -> Vec<Vec<usize>> {
    /// The representative of the group of `index`.
    fn root(group: &mut [usize], mut index: usize) -> usize {
        while group[index] != index {
            group[index] = group[group[index]];
            index = group[index];
        }
        index
    }
    let definitions: Vec<BTreeSet<&str>> = modules
        .iter()
        .map(|ir| {
            ir.lines()
                .filter_map(|line| ir_function_name(line, "define "))
                .collect()
        })
        .collect();
    let mut group: Vec<usize> = (0..modules.len()).collect();
    for (index, ir) in modules.iter().enumerate() {
        for name in ir
            .lines()
            .filter_map(|line| ir_function_name(line, "declare "))
        {
            for (other, defined) in definitions.iter().enumerate() {
                if other != index && defined.contains(name) {
                    let (a, b) = (root(&mut group, index), root(&mut group, other));
                    group[a.max(b)] = a.min(b);
                }
            }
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

/// The first kernel name that two of the linked crates both have, as an
/// error message; `None` if all names differ. `crates` gives each crate's
/// name with its kernel names.
///
/// A kernel's device symbol is its function name, and one device image
/// can have each name only once. `llvm-link` and nvJitLink report such a
/// clash as a multiply defined symbol; this message comes first and names
/// the crates. Crates that no device call connects are not linked, so the
/// device link never sees their kernel names together.
fn duplicate_kernel<'a>(
    crates: impl IntoIterator<Item = (&'a str, impl IntoIterator<Item = &'a str>)>,
) -> Option<String> {
    let mut owner: std::collections::BTreeMap<&str, &str> = std::collections::BTreeMap::new();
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

/// An error message when the linked crates hold functions of two
/// different crates with one name; `None` if each crate name has one
/// identity.
///
/// ```text
/// app ──► util 1.0 (fn helper)        both versions give the device
/// lib ──► util 2.0 (fn helper)        symbol `util::helper`
/// ```
///
/// The device name of a non-generic function has the crate's name, not
/// its version. The link would take the two `helper` functions for one
/// and keep one body, without a message. Whole-program mode has no such
/// link between crates, so it is the way out until names carry the
/// crate's identity.
fn crate_version_clash(modules: &[&IrModule]) -> Option<String> {
    let mut seen: std::collections::BTreeMap<&str, (&str, &str)> =
        std::collections::BTreeMap::new();
    for module in modules {
        for (name, identity) in &module.uses {
            match seen.insert(name, (identity, &module.crate_name)) {
                Some((first, owner)) if first != identity => {
                    return Some(format!(
                        "the device code of crates `{owner}` and `{}` uses two different crates \
                         with the name `{name}` (two versions of one crate); RDC mode cannot \
                         tell their functions apart; use one version, or build in whole-program \
                         mode (without CUDA_OXIDE_RDC=1)",
                        module.crate_name
                    ));
                }
                _ => {}
            }
        }
    }
    None
}

/// Work folder of the link of group `index`: `work_dir` for the first
/// group, so that a program with one group has its files where tools
/// expect them, and `work_dir/group-<index>` for each more group.
fn group_work_dir(work_dir: &Path, index: usize) -> PathBuf {
    if index == 0 {
        work_dir.to_path_buf()
    } else {
        work_dir.join(format!("group-{index}"))
    }
}

/// Path of the readable PTX file of group `index`: `linked_ptx` for the
/// first group, and for each more group the same name with the index
/// before the extension (`app.linked.ptx`, `app.linked.1.ptx`).
fn linked_ptx_path(linked_ptx: &Path, index: usize) -> PathBuf {
    if index == 0 {
        linked_ptx.to_path_buf()
    } else {
        linked_ptx.with_extension(format!("{index}.ptx"))
    }
}

/// The compile options for the linked image of `members`: those of the
/// members' own PTX bundles in `bundles`, which must all agree.
///
/// The host library reads the options when it assembles the PTX with
/// `ptxas` (floating-point contraction, debug information). The image
/// takes the place of the members' bundles, so it must ask for the same.
fn member_compile_options(
    members: &[&IrModule],
    bundles: &[OwnedArtifactBundle],
) -> Result<ArtifactCompileOptions, String> {
    let mut found: Option<(&str, ArtifactCompileOptions)> = None;
    for bundle in bundles {
        if is_rdc_linked_image_name(&bundle.name)
            || bundle.payload(ArtifactPayloadKind::Ptx).is_none()
            || !members.iter().any(|member| member.bundle == bundle.name)
        {
            continue;
        }
        match found {
            Some((first, options)) if options != bundle.compile_options => {
                return Err(format!(
                    "crates `{first}` and `{}` were compiled with different device settings: \
                     compile options of the PTX bundle; build them with the same options",
                    bundle.name
                ));
            }
            Some(_) => {}
            None => found = Some((&bundle.name, bundle.compile_options)),
        }
    }
    Ok(found.map_or_else(ArtifactCompileOptions::new, |(_, options)| options))
}

/// Link the device code of the final image and return the blob of each
/// linked image bundle (see `cuda_artifact_finalizer::rdc_image`), one for
/// each group of crates that a device call connects.
///
/// ```text
/// crates with IR containers (PTX output)   -> LLVM link, PTX image
/// crates with NVVM IR bundles              -> LTOIR link, cubin image
/// ```
///
/// Empty when no link is needed: fewer than two crates have device code,
/// or no crate calls a device function of another crate. `work_dir`
/// receives the intermediate files of the LLVM link.
///
/// `linked_ptx` is where the PTX of the LLVM link is also written as a
/// readable file: a crate's own `<crate>.ptx` has open calls, and this file
/// is the code that runs. A second group gets `<name>.linked.1.ptx`, and so
/// on. Files of groups that this link does not make are removed, so that
/// an old one does not stay behind.
pub(crate) fn link_device_image(
    compiled_modules: &CompiledModules,
    crate_info: &CrateInfo,
    work_dir: &Path,
    linked_ptx: &Path,
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let modules = collect_ir_modules(compiled_modules, crate_info);
    let bundles = collect_bundles(compiled_modules, crate_info);
    let texts: Vec<&str> = modules.iter().map(|module| module.ir.as_str()).collect();
    let components = link_components(&texts);

    let mut blobs = Vec::new();
    for (index, component) in components.iter().enumerate() {
        let members: Vec<&IrModule> = component.iter().map(|&member| &modules[member]).collect();
        let ptx = link_device_ir(&members, &group_work_dir(work_dir, index))?;
        let _ = std::fs::write(linked_ptx_path(linked_ptx, index), &ptx);

        let kernels: BTreeSet<&str> = members
            .iter()
            .flat_map(|module| module.kernels.iter().map(String::as_str))
            .collect();
        let name = rdc_linked_image_name(members.iter().map(|module| module.bundle.as_str()));
        let mut spec = ArtifactBundleSpec::new(&name, &members[0].target)
            .with_compile_options(member_compile_options(&members, &bundles)?)
            .with_payload(ArtifactPayloadSpec::new(
                ArtifactPayloadKind::Ptx,
                "rdc-linked-image",
                &ptx,
            ));
        for kernel in kernels {
            spec = spec.with_entry(ArtifactEntrySpec::new(kernel, ArtifactEntryKind::Kernel));
        }
        blobs.push(oxide_artifacts::build_artifact_blob(&spec)?);
    }
    // Remove the readable files of groups that this link did not make.
    for index in components.len().. {
        let stale = linked_ptx_path(linked_ptx, index);
        if std::fs::remove_file(&stale).is_err() && index > 0 {
            break;
        }
    }
    blobs.extend(link_nvvm_images(&bundles)?);
    Ok(blobs)
}

/// Read the artifact bundles of the final image: this crate's own artifact
/// objects first, then those in the rlib of each crate it links, in rustc's
/// order. A file or archive member that cannot be read, or that holds no
/// `.oxart` section, contributes nothing.
fn collect_bundles(
    compiled_modules: &CompiledModules,
    crate_info: &CrateInfo,
) -> Vec<OwnedArtifactBundle> {
    let bundles_of = |bytes: &[u8]| {
        oxide_artifacts::read_artifact_bundles_from_object_bytes(bytes).unwrap_or_default()
    };
    let marker = format!(".{ARTIFACT_OBJECT_KIND}.");
    let mut bundles = Vec::new();
    for module in &compiled_modules.modules {
        if module.name.starts_with(ARTIFACT_MODULE_PREFIX)
            && let Some(path) = module.object.as_deref()
            && path.to_string_lossy().contains(&marker)
            && let Ok(bytes) = std::fs::read(path)
        {
            bundles.extend(bundles_of(&bytes));
        }
    }
    for cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info
            .used_crate_source
            .get(cnum)
            .and_then(|source| source.rlib.as_deref())
        {
            for bytes in members_of_rlib(rlib, ARTIFACT_OBJECT_KIND) {
                bundles.extend(bundles_of(&bytes));
            }
        }
    }
    bundles
}

/// The NVVM IR text of `bundle`, without trailing NUL bytes; `None` when
/// the bundle has no NVVM IR payload.
fn nvvm_ir_of(bundle: &OwnedArtifactBundle) -> Option<&str> {
    let bytes = bundle.payload(ArtifactPayloadKind::NvvmIr)?;
    std::str::from_utf8(bytes)
        .ok()
        .map(|text| text.trim_end_matches('\0'))
}

/// The kernel entry names that `bundle` records, in the order of its
/// entry table. Device functions in the table are left out.
fn kernels_of(bundle: &OwnedArtifactBundle) -> Vec<&str> {
    bundle
        .entries
        .iter()
        .filter(|entry| entry.kind == ArtifactEntryKind::Kernel)
        .map(|entry| entry.symbol.as_str())
        .collect()
}

/// The LTOIR form of the device link, for crates built with NVVM IR output.
///
/// For each group of bundles in `bundles` that a device call connects (see
/// [`link_components`]): compiles the NVVM IR of each bundle to LTOIR with
/// libNVVM and links the results with nvJitLink (`-lto`) to one cubin for
/// the bundles' target. nvJitLink inlines across the modules, as `opt`
/// does in the LLVM form. Returns the blob of each image bundle; empty
/// when no NVVM IR bundle declares a function that another one defines.
///
/// For a standard pre-Blackwell target, such as `sm_80`, the image also
/// gets PTX of the same link. A cubin runs only on GPUs of its target's
/// generation, and the host library loads the PTX on a newer GPU. A
/// crate's own NVVM IR bundle has this fallback too; without the PTX, a
/// linked program would lose it.
///
/// The bundles of one group must have one target and one set of compile
/// options; a mixed group is an error.
fn link_nvvm_images(
    bundles: &[OwnedArtifactBundle],
) -> Result<Vec<Vec<u8>>, Box<dyn std::error::Error>> {
    let sources: Vec<(&OwnedArtifactBundle, &str)> = bundles
        .iter()
        .filter(|bundle| !is_rdc_linked_image_name(&bundle.name))
        .filter_map(|bundle| nvvm_ir_of(bundle).map(|ir| (bundle, ir)))
        .collect();
    let texts: Vec<&str> = sources.iter().map(|(_, ir)| *ir).collect();
    let components = link_components(&texts);
    if components.is_empty() {
        return Ok(Vec::new());
    }
    // With `CUDA_OXIDE_VERBOSE`, say where the time of this link goes.
    let verbose = std::env::var_os("CUDA_OXIDE_VERBOSE").is_some();
    let start = std::time::Instant::now();
    let finalizer = Finalizer::discover()?;
    let discovered = start.elapsed();

    let mut blobs = Vec::new();
    for component in &components {
        let members: Vec<(&OwnedArtifactBundle, &str)> =
            component.iter().map(|&member| sources[member]).collect();
        let first = members[0].0;
        if members.iter().any(|(bundle, _)| {
            bundle.target != first.target || bundle.compile_options != first.compile_options
        }) {
            return Err("the crates were compiled with different device settings".into());
        }
        if let Some(duplicate) = duplicate_kernel(
            members
                .iter()
                .map(|(bundle, _)| (bundle.name.as_str(), kernels_of(bundle))),
        ) {
            return Err(duplicate.into());
        }
        let arch: CudaArch = first.target.parse()?;
        let debug = match first.compile_options.debug_policy() {
            ArtifactDebugPolicy::None => DebugPolicy::None,
            ArtifactDebugPolicy::LineTables => DebugPolicy::LineTables,
            ArtifactDebugPolicy::Full => DebugPolicy::Full,
        };
        // Only a standard pre-Blackwell target can run as PTX on a newer
        // GPU; the host library has the same rule for a crate's own bundle.
        let with_ptx = arch.suffix().is_none() && arch.uses_legacy_llvm();
        let options = FinalizationOptions::new(arch)
            .with_fma_contraction(first.compile_options.fma_contraction_enabled())
            .with_debug_policy(debug);
        let kernels: BTreeSet<&str> = members
            .iter()
            .flat_map(|(bundle, _)| kernels_of(bundle))
            .collect();
        let expected: Vec<&str> = kernels.iter().copied().collect();

        let compile_start = start.elapsed();
        let mut modules = Vec::new();
        for (bundle, ir) in &members {
            let ltoir = finalizer.compiler().compile_nvvm_ir_to_ltoir(
                &bundle.name,
                ir.as_bytes(),
                &options,
            )?;
            modules.push((format!("{}.ltoir", bundle.name), ltoir));
        }
        let inputs: Vec<NamedInput<'_>> = modules
            .iter()
            .map(|(name, ltoir)| NamedInput::new(name, ltoir))
            .collect();
        let compiled = start.elapsed();
        let cubin = finalizer.link_ltoir(&inputs, &options, FinalizerOutput::Cubin, &expected)?;
        let ptx = with_ptx
            .then(|| finalizer.link_ltoir(&inputs, &options, FinalizerOutput::Ptx, &expected))
            .transpose()?;
        if verbose {
            eprintln!(
                "[rustc_codegen_cuda] RDC LTOIR link: find tools {:.2}s, NVVM IR to LTOIR {:.2}s, nvJitLink {:.2}s{}",
                discovered.as_secs_f64(),
                (compiled - compile_start).as_secs_f64(),
                (start.elapsed() - compiled).as_secs_f64(),
                if ptx.is_some() {
                    " (cubin and PTX)"
                } else {
                    ""
                }
            );
        }

        let name = rdc_linked_image_name(members.iter().map(|(bundle, _)| bundle.name.as_str()));
        let mut spec = ArtifactBundleSpec::new(&name, &first.target)
            .with_compile_options(first.compile_options)
            .with_payload(ArtifactPayloadSpec::new(
                ArtifactPayloadKind::Cubin,
                "rdc-linked-image",
                &cubin,
            ));
        if let Some(ptx) = ptx.as_deref() {
            spec = spec.with_payload(ArtifactPayloadSpec::new(
                ArtifactPayloadKind::Ptx,
                "rdc-linked-image-ptx",
                ptx,
            ));
        }
        for kernel in expected {
            spec = spec.with_entry(ArtifactEntrySpec::new(kernel, ArtifactEntryKind::Kernel));
        }
        blobs.push(oxide_artifacts::build_artifact_blob(&spec)?);
    }
    Ok(blobs)
}

/// The first difference between the device settings of `modules`, as an
/// error message that names the two crates and the setting; `None` if
/// all modules agree.
///
/// The link compiles the joined module with the first module's recipe, so
/// every other module must have the same target, the same `llc` and `llc`
/// arguments (pointer model, floating-point policy), and the same choice
/// for or against `opt`. Without this check, a crate built with other
/// settings, for example another `--arch`, would get the first crate's
/// settings silently. The `opt` arguments themselves may differ between
/// crates of one build; see [`link_opt_args`].
fn settings_mismatch(modules: &[&IrModule]) -> Option<String> {
    let first = modules.first()?;
    modules.iter().find_map(|module| {
        let setting = if module.target != first.target {
            format!("target ({} and {})", first.target, module.target)
        } else if module.llc != first.llc {
            format!("llc ({} and {})", first.llc, module.llc)
        } else if module.llc_args != first.llc_args {
            "llc arguments".to_string()
        } else if module.opt_args.is_empty() != first.opt_args.is_empty() {
            "optimization on and off".to_string()
        } else {
            return None;
        };
        Some(format!(
            "crates `{}` and `{}` were compiled with different device settings: {setting}; \
             build them with the same options",
            first.crate_name, module.crate_name
        ))
    })
}

/// The `opt` arguments for the joined module, without the list of
/// external symbols.
///
/// The crates of one build do not all have the same arguments: a crate
/// without kernels has no internalize pass, and only a crate that uses
/// libdevice has the libdevice arguments. The joined module needs both,
/// so this takes the arguments of the first module that has the
/// internalize pass (else of the first module) and adds each argument
/// that only another module has. A second pipeline argument (`-O2` or
/// `-passes=`) is not added.
fn link_opt_args(modules: &[&IrModule]) -> Vec<String> {
    let is_pipeline = |arg: &String| arg == "-O2" || arg.starts_with("-passes=");
    let base = modules
        .iter()
        .find(|module| {
            module
                .opt_args
                .iter()
                .any(|arg| arg.contains("internalize"))
        })
        .or(modules.first());
    let mut args = base
        .map(|module| module.opt_args.clone())
        .unwrap_or_default();
    for arg in modules.iter().flat_map(|module| &module.opt_args) {
        if !is_pipeline(arg) && !args.contains(arg) {
            args.push(arg.clone());
        }
    }
    args
}

/// Join the LLVM IR of `modules` and compile the result to one PTX module.
///
/// ```text
/// llvm-link m0.ll m1.ll ..  ->  linked.ll
/// opt <recipe args> -internalize-public-api-list=<kernels, variables> linked.ll -> linked.opt.ll
/// llc <recipe args> linked.opt.ll -> linked.ptx
/// ```
///
/// The tools and arguments are those of the first module's recipe. Every
/// module must agree with it (see [`settings_mismatch`]); a mixed set is
/// an error, and so are two modules with a kernel of the same name (see
/// [`duplicate_kernel`]) and functions of two versions of one crate (see
/// [`crate_version_clash`]). The result must define every kernel of every
/// module.
fn link_device_ir(
    modules: &[&IrModule],
    work_dir: &Path,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let first = modules.first().ok_or("no LLVM IR to link")?;
    if let Some(mismatch) = settings_mismatch(modules) {
        return Err(mismatch.into());
    }
    if let Some(duplicate) = duplicate_kernel(modules.iter().map(|module| {
        (
            module.crate_name.as_str(),
            module.kernels.iter().map(String::as_str),
        )
    })) {
        return Err(duplicate.into());
    }
    if let Some(clash) = crate_version_clash(modules) {
        return Err(clash.into());
    }
    let llvm_link = first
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

    let llc_input = match first.opt.as_deref() {
        Some(opt) if !first.opt_args.is_empty() => {
            let mut public: BTreeSet<&str> = modules
                .iter()
                .flat_map(|module| module.public.iter().map(String::as_str))
                .collect();
            // The image is the whole program: nothing outside it calls a
            // `#[device]` function that a crate exported for the other
            // crates. Make those functions private again, so that `opt`
            // removes each one whose calls are all inlined. Kernels and
            // exported variables (the host looks them up by name) stay.
            let text = std::fs::read_to_string(&linked)?;
            let kernels: BTreeSet<&str> = modules
                .iter()
                .flat_map(|module| module.kernels.iter().map(String::as_str))
                .collect();
            let private_again: BTreeSet<&str> = text
                .lines()
                .filter_map(|line| ir_function_name(line, "define "))
                .filter(|name| public.contains(name) && !kernels.contains(name))
                .collect();
            if let Some(trimmed) = without_used_entries(&text, &private_again) {
                std::fs::write(&linked, trimmed)?;
                public.retain(|name| !private_again.contains(name));
            }
            let public: Vec<&str> = public.into_iter().collect();
            let optimized = work_dir.join("linked.opt.ll");
            run(
                "opt",
                std::process::Command::new(opt)
                    .args(link_opt_args(modules))
                    .arg(format!(
                        "{}{}",
                        mir_importer::INTERNALIZE_LIST_ARG,
                        public.join(",")
                    ))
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
    run(
        "llc",
        std::process::Command::new(&first.llc)
            .args(&first.llc_args)
            .arg(&llc_input)
            .arg("-o")
            .arg(&ptx_path),
    )?;
    let ptx = std::fs::read_to_string(&ptx_path)?;
    for kernel in modules.iter().flat_map(|module| &module.kernels) {
        if !ptx_has_entry(&ptx, kernel) {
            return Err(format!("the linked PTX has no entry `{kernel}`").into());
        }
    }
    Ok(ptx.into_bytes())
}

/// True if the PTX text `ptx` has a kernel entry with the name `kernel`.
///
/// ```text
/// .visible .entry scale(        a kernel with parameters: they follow on the next lines
/// .visible .entry noargs()      a kernel without parameters: all on one line
/// ```
///
/// The name must be the whole text between `.entry ` and the `(`, so that
/// `scale` does not match the entry `scale_all`.
fn ptx_has_entry(ptx: &str, kernel: &str) -> bool {
    ptx.lines().any(|line| {
        line.split_once(".entry ")
            .and_then(|(_, rest)| rest.split_once('('))
            .is_some_and(|(name, _)| name.trim() == kernel)
    })
}

/// LLVM IR text `ir` with the functions in `drop` removed from the
/// `@llvm.used` list, so that `opt` can delete them when nothing calls them.
///
/// ```text
/// @llvm.used = appending global [3 x ptr] [ptr @kernel, ptr @helper, ptr @table], section "llvm.metadata"
///   drop = {helper}  ->
/// @llvm.used = appending global [2 x ptr] [ptr @kernel, ptr @table], section "llvm.metadata"
/// ```
///
/// The whole line goes away when no entry is left. `ir` comes back
/// unchanged when it has no such list. `None` when the list does not have
/// the form above; the caller then keeps every function public.
fn without_used_entries(ir: &str, drop: &BTreeSet<&str>) -> Option<String> {
    const HEAD: &str = "@llvm.used = appending global [";
    let Some(start) = ir.lines().position(|line| line.starts_with(HEAD)) else {
        return Some(ir.to_string());
    };
    let line = ir.lines().nth(start)?;
    let (_, rest) = line[HEAD.len()..].split_once(" x ptr] [")?;
    let (entries, tail) = rest.split_once(']')?;
    let mut kept = Vec::new();
    for entry in entries.split(", ") {
        let name = entry.strip_prefix("ptr @")?;
        if !drop.contains(name.trim_matches('"')) {
            kept.push(entry);
        }
    }
    let replacement = (!kept.is_empty())
        .then(|| format!("{HEAD}{} x ptr] [{}]{tail}", kept.len(), kept.join(", ")));
    let mut out = String::with_capacity(ir.len());
    for (index, line) in ir.lines().enumerate() {
        match (index == start, &replacement) {
            (true, Some(replacement)) => out.push_str(replacement),
            (true, None) => continue,
            (false, _) => out.push_str(line),
        }
        out.push('\n');
    }
    Some(out)
}

/// Directory for the linked-image object and the link's work files: next
/// to the crate's other device outputs when `CUDA_OXIDE_PTX_DIR` names one,
/// otherwise the working directory, as for the artifact objects.
pub(crate) fn output_dir(ptx_output_dir: Option<&Path>) -> PathBuf {
    ptx_output_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| ".".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Modules are joined only when one declares a function that another
    /// defines. LLVM intrinsics and functions that no module defines do
    /// not count, and a module with no such call stays out of every group.
    #[test]
    fn only_modules_that_call_each_other_form_a_group() {
        let app = "declare i32 @helper(i32)\n\
                   declare float @llvm.fabs.f32(float)\n\
                   define ptx_kernel void @kernel(ptr %out) {\n";
        let lib = "define i32 @helper(i32 %x) {\n";
        let other = "declare i32 @missing(i32)\ndefine void @local() {\n";
        assert_eq!(link_components(&[app, lib]), [[0, 1]]);
        assert_eq!(link_components(&[lib, app]), [[0, 1]]);
        assert!(link_components(&[app]).is_empty());
        assert!(link_components(&[app, other]).is_empty());
        assert_eq!(link_components(&[other, app, lib]), [[1, 2]]);
    }

    /// Two pairs of crates give two groups, and a chain of calls gives one
    /// group that has every crate of the chain.
    #[test]
    fn groups_follow_the_calls_also_through_more_modules() {
        let app_a = "declare i32 @helper_a(i32)\ndefine ptx_kernel void @run() {\n";
        let lib_a = "define i32 @helper_a(i32 %x) {\n";
        let app_b = "declare i32 @helper_b(i32)\ndefine ptx_kernel void @run() {\n";
        let lib_b = "define i32 @helper_b(i32 %x) {\n";
        assert_eq!(
            link_components(&[app_a, app_b, lib_a, lib_b]),
            [[0, 2], [1, 3]]
        );
        let middle = "declare i32 @helper_b(i32)\ndefine i32 @helper_a(i32 %x) {\n";
        assert_eq!(link_components(&[app_a, lib_b, middle]), [[0, 1, 2]]);
    }

    /// Two linked crates with a kernel of the same name give an error that
    /// names both crates and the kernel. One crate can list a name twice.
    #[test]
    fn a_kernel_name_in_two_linked_crates_is_an_error() {
        let message = duplicate_kernel([("app_a", vec!["run", "scale"]), ("app_b", vec!["run"])])
            .expect("duplicate must be found");
        assert!(message.contains("`app_a`") && message.contains("`app_b`"));
        assert!(message.contains("`run`"));
        assert!(duplicate_kernel([("app_a", vec!["run"]), ("app_b", vec!["scale"])]).is_none());
        assert!(duplicate_kernel([("app_a", vec!["run", "run"])]).is_none());
    }

    /// A diamond of crates is one group: the application calls two
    /// libraries, and both call one base library.
    #[test]
    fn a_diamond_of_crates_is_one_group() {
        let app = "declare i32 @left(i32)\ndeclare i32 @right(i32)\n\
                   define ptx_kernel void @run() {\n";
        let left = "declare i32 @base(i32)\ndefine i32 @left(i32 %x) {\n";
        let right = "declare i32 @base(i32)\ndefine i32 @right(i32 %x) {\n";
        let base = "define i32 @base(i32 %x) {\n";
        let other = "define ptx_kernel void @offset() {\n";
        assert_eq!(
            link_components(&[app, other, left, right, base]),
            [[0, 2, 3, 4]]
        );
    }

    /// Functions of two versions of one crate in the linked crates are an
    /// error that names the crate; one version in several crates is not.
    #[test]
    fn two_versions_of_one_crate_are_an_error() {
        let module = |crate_name: &str, uses: &[(&str, &str)]| IrModule {
            crate_name: crate_name.to_string(),
            bundle: crate_name.to_string(),
            llvm_link: None,
            opt: None,
            llc: "llc".to_string(),
            opt_args: Vec::new(),
            llc_args: Vec::new(),
            public: Vec::new(),
            kernels: Vec::new(),
            uses: uses
                .iter()
                .map(|(name, identity)| (name.to_string(), identity.to_string()))
                .collect(),
            target: "sm_89".to_string(),
            ir: String::new(),
        };
        let app = module("app", &[("app", "a1"), ("util", "01")]);
        let same = module("lib", &[("lib", "b1"), ("util", "01")]);
        let other = module("lib", &[("lib", "b1"), ("util", "02")]);
        assert_eq!(crate_version_clash(&[&app, &same]), None);
        let message = crate_version_clash(&[&app, &other]).expect("clash must be found");
        assert!(message.contains("`app` and `lib`"), "{message}");
        assert!(message.contains("`util`"), "{message}");
        // One crate alone can hold both versions too.
        let both = module("app", &[("util", "01"), ("util", "02")]);
        assert!(crate_version_clash(&[&both]).is_some());
    }

    /// The first group keeps the plain file names; each more group gets
    /// its index in the name.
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

    /// The entry check finds a kernel with parameters and one without, and
    /// it does not take a longer name for the kernel.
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

    /// Functions that the final image makes private leave `@llvm.used`;
    /// other entries and other lines stay as they are.
    #[test]
    fn dropped_functions_leave_the_used_list() {
        let ir = "target triple = \"nvptx64-nvidia-cuda\"\n\
                  @llvm.used = appending global [3 x ptr] [ptr @kernel, ptr @helper, ptr @table], section \"llvm.metadata\"\n\
                  define void @kernel() {\n";
        let drop = BTreeSet::from(["helper"]);
        assert_eq!(
            without_used_entries(ir, &drop).unwrap(),
            "target triple = \"nvptx64-nvidia-cuda\"\n\
             @llvm.used = appending global [2 x ptr] [ptr @kernel, ptr @table], section \"llvm.metadata\"\n\
             define void @kernel() {\n"
        );
        // Every entry dropped: no list is left.
        let all = BTreeSet::from(["helper", "kernel", "table"]);
        assert_eq!(
            without_used_entries(ir, &all).unwrap(),
            "target triple = \"nvptx64-nvidia-cuda\"\ndefine void @kernel() {\n"
        );
        // No list: nothing to do. An unknown form: no answer.
        assert_eq!(
            without_used_entries("define void @f() {\n", &drop).unwrap(),
            "define void @f() {\n"
        );
        assert_eq!(
            without_used_entries("@llvm.used = appending global [1 x i8*] [i8* @f]\n", &drop),
            None
        );
    }

    /// An IR container survives the trip through its object file: the
    /// recipe fields, the bundle name, the target, the kernels and the IR
    /// text come back,
    /// and the `ir` path line of the recipe is not stored.
    #[test]
    fn ir_container_round_trips_through_its_object() {
        let dir = std::env::temp_dir().join(format!("oxide-ir-container-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ir_path = dir.join("lib.opt.ll");
        let ir = "define void @kernel() {\n  ret void\n}\n";
        std::fs::write(&ir_path, ir).unwrap();
        let recipe = format!(
            "ir\t{}\nllvm-link\t/tools/llvm-link\nopt\t/tools/opt\nllc\t/tools/llc\n\
             opt-arg\t-passes=internalize,default<O2>\nllc-arg\t-mcpu=sm_90a\n\
             public\tkernel\npublic\thelper\n",
            ir_path.display()
        );
        let object = ir_container_object(
            "x86_64-unknown-linux-gnu",
            "lib",
            "math-lib",
            "sm_90a",
            &["kernel"],
            &[("util".to_string(), "1f".to_string())],
            &recipe,
        )
        .unwrap()
        .expect("the recipe names a readable IR file");
        let module = ir_module_of_object(&object).expect("the object holds a container");
        assert_eq!(module.crate_name, "lib");
        assert_eq!(module.bundle, "math-lib");
        assert_eq!(module.target, "sm_90a");
        assert_eq!(module.kernels, ["kernel"]);
        assert_eq!(module.uses, [("util".to_string(), "1f".to_string())]);
        assert_eq!(module.llvm_link.as_deref(), Some("/tools/llvm-link"));
        assert_eq!(module.opt.as_deref(), Some("/tools/opt"));
        assert_eq!(module.llc, "/tools/llc");
        assert_eq!(module.opt_args, ["-passes=internalize,default<O2>"]);
        assert_eq!(module.llc_args, ["-mcpu=sm_90a"]);
        assert_eq!(module.public, ["kernel", "helper"]);
        assert_eq!(module.ir, ir);
        std::fs::remove_file(&ir_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A module built for another target, or without `opt` when the others
    /// have it, stops the link with a message that names both crates and
    /// the setting; equal modules pass.
    #[test]
    fn mixed_device_settings_are_reported() {
        let module = |crate_name: &str, target: &str, opt_args: &[&str]| IrModule {
            crate_name: crate_name.to_string(),
            bundle: crate_name.to_string(),
            llvm_link: None,
            opt: Some("opt".to_string()),
            llc: "llc".to_string(),
            opt_args: opt_args.iter().map(|arg| arg.to_string()).collect(),
            llc_args: vec!["-mcpu=sm_89".to_string()],
            public: Vec::new(),
            kernels: Vec::new(),
            uses: Vec::new(),
            target: target.to_string(),
            ir: String::new(),
        };
        let app = module("app", "sm_89", &["-O2"]);
        assert_eq!(
            settings_mismatch(&[&app, &module("lib", "sm_89", &["-O2"])]),
            None
        );

        let message = settings_mismatch(&[&app, &module("lib", "sm_90", &["-O2"])]).unwrap();
        assert!(message.contains("`app` and `lib`"), "{message}");
        assert!(message.contains("target (sm_89 and sm_90)"), "{message}");

        let message = settings_mismatch(&[&app, &module("lib", "sm_89", &[])]).unwrap();
        assert!(message.contains("optimization on and off"), "{message}");

        // Different `opt` arguments are no mismatch. The link takes the
        // internalize pipeline and each argument that one module has.
        let lib = module("lib", "sm_89", &["-O2", "-mcpu=sm_89", "-libdevice"]);
        let app = module(
            "app",
            "sm_89",
            &["-passes=internalize,default<O2>", "-mcpu=sm_89"],
        );
        let modules = [&lib, &app];
        assert_eq!(settings_mismatch(&modules), None);
        assert_eq!(
            link_opt_args(&modules),
            [
                "-passes=internalize,default<O2>",
                "-mcpu=sm_89",
                "-libdevice"
            ]
        );
    }

    /// RDC mode needs an ELF Linux host; other hosts keep whole-program mode.
    #[test]
    fn rdc_needs_an_elf_linux_host() {
        assert!(host_is_supported("x86_64-unknown-linux-gnu"));
        assert!(host_is_supported("aarch64-unknown-linux-gnu"));
        assert!(!host_is_supported("x86_64-pc-windows-msvc"));
        assert!(!host_is_supported("aarch64-apple-darwin"));
    }
}
