/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#![allow(clippy::disallowed_methods)]

use super::*;

pub(super) fn append_global_alloc(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    global_key: &str,
    constant: bool,
) -> Ptr<Operation> {
    let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
    append_global_alloc_typed(ctx, block, global_key, constant, !constant, i32_ty)
}

fn append_global_alloc_typed(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    global_key: &str,
    constant: bool,
    is_mutable: bool,
    global_ty: TypeHandle,
) -> Ptr<Operation> {
    let result_ty = if constant {
        MirPtrType::get_constant(ctx, global_ty, is_mutable)
    } else {
        MirPtrType::get_global(ctx, global_ty, is_mutable)
    };
    let op = Operation::new(
        ctx,
        mir::MirGlobalAllocOp::get_concrete_op_info(),
        vec![result_ty.into()],
        vec![],
        vec![],
        0,
    );
    let alloc = mir::MirGlobalAllocOp::new(op);
    alloc.set_attr_global_type(ctx, TypeAttr::new(global_ty));
    alloc.set_attr_global_key(ctx, StringAttr::new(global_key.to_string()));
    op.insert_at_back(block, ctx);
    op
}

#[test]
fn convert_global_alloc_deduplicates_matching_storage_across_pointer_mutability() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let i32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signless).into();
    append_global_alloc_typed(&mut ctx, block, "same-global", false, false, i32_ty);
    append_global_alloc_typed(&mut ctx, block, "same-global", false, true, i32_ty);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect("pointer-carrier mutability does not change physical global storage");

    let top = module_top_block(&ctx, module_ptr);
    let globals = top
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .filter(|global| global.source_global_key(&ctx).as_deref() == Some("same-global"))
        .count();
    assert_eq!(globals, 1);
    assert_eq!(
        count_ops::<llvm::AddressOfOp>(&ctx, &kernel_blocks(&ctx, module_ptr)),
        2
    );
}

#[test]
fn convert_global_alloc_rejects_conflicting_key_declarations() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let byte_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Signless).into();
    let word_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signless).into();
    let empty_words: TypeHandle = MirArrayType::get(&mut ctx, word_ty, 0).into();

    let byte =
        append_global_alloc_typed(&mut ctx, block, "conflicting-global", false, false, byte_ty);
    let byte = mir::MirGlobalAllocOp::new(byte);
    byte.set_alignment_value(&mut ctx, 1);
    byte.mark_immutable(&mut ctx);

    let words = append_global_alloc_typed(
        &mut ctx,
        block,
        "conflicting-global",
        false,
        false,
        empty_words,
    );
    let words = mir::MirGlobalAllocOp::new(words);
    words.set_alignment_value(&mut ctx, 4);
    words.mark_immutable(&mut ctx);
    append_mir_return(&mut ctx, block, vec![]);

    let error = crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("one global_key must not name incompatible type/alignment storage");
    assert!(
        error.to_string().contains("incompatible declaration"),
        "{error}"
    );
}

/// Append an immutable initialized global typed as `global_ty` over `hex`.
fn append_initialized_view(
    ctx: &mut Context,
    block: Ptr<BasicBlock>,
    global_key: &str,
    global_ty: TypeHandle,
    hex: &str,
) {
    let op = append_global_alloc_typed(ctx, block, global_key, false, false, global_ty);
    let alloc = mir::MirGlobalAllocOp::new(op);
    alloc.set_alignment_value(ctx, 4);
    alloc.mark_immutable(ctx);
    let initializer_key: Identifier = "global_initializer_hex".try_into().unwrap();
    op.deref_mut(ctx)
        .attributes
        .set(initializer_key, StringAttr::new(hex.to_string()));
}

/// Lower one module declaring `"shared-alloc"` as `[8 x u8]` and as
/// `[u32; 2]`, in the given order, and count the globals it produces.
fn lowered_globals_for_two_views(words_first: bool) -> usize {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let byte_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
    let word_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
    let bytes: TypeHandle = MirArrayType::get(&mut ctx, byte_ty, 8).into();
    let words: TypeHandle = MirArrayType::get(&mut ctx, word_ty, 2).into();
    let views = if words_first {
        [words, bytes]
    } else {
        [bytes, words]
    };
    for view in views {
        append_initialized_view(&mut ctx, block, "shared-alloc", view, "0100000035000000");
    }
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    top.deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .filter(|global| global.source_global_key(&ctx).as_deref() == Some("shared-alloc"))
        .count()
}

/// One read-only rustc allocation reached through two MIR types stays one
/// symbol, so pointers through either view compare equal, whichever view
/// lowering meets first.
#[test]
fn immutable_initialized_global_shares_storage_across_typed_views() {
    assert_eq!(lowered_globals_for_two_views(false), 1);
    assert_eq!(lowered_globals_for_two_views(true), 1);
}

/// A later view of shared storage still has to prove its layout against the
/// shared bytes; sharing a key is not a way around the layout check.
#[test]
fn typed_view_of_shared_storage_must_match_its_bytes() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let byte_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
    let word_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
    let bytes: TypeHandle = MirArrayType::get(&mut ctx, byte_ty, 8).into();
    let too_many_words: TypeHandle = MirArrayType::get(&mut ctx, word_ty, 3).into();
    append_initialized_view(&mut ctx, block, "shared-alloc", bytes, "0100000035000000");
    append_initialized_view(
        &mut ctx,
        block,
        "shared-alloc",
        too_many_words,
        "0100000035000000",
    );
    append_mir_return(&mut ctx, block, vec![]);

    let error = crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("a 12-byte view of 8 initialized bytes must be rejected");
    assert!(error.to_string().contains("byte-compatible"), "{error}");
}

#[test]
fn device_global_declaration_identity_covers_every_storage_property() {
    let ctx = make_ctx();
    let i32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signless).into();
    let i64_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Signless).into();
    let base = DeviceGlobalDeclaration {
        mir_type: i32_ty,
        alignment: 4,
        addr_space: llvm_addr::GLOBAL,
        initializer_hex: Some("00000000".to_string()),
        initializer_relocations: Some("reloc-a".to_string()),
        debug_info: None,
        immutable: true,
    };

    let mut changed = base.clone();
    changed.mir_type = i64_ty;
    assert!(base != changed);
    changed = base.clone();
    changed.alignment = 8;
    assert!(base != changed);
    changed = base.clone();
    changed.addr_space = llvm_addr::CONSTANT;
    assert!(base != changed);
    changed = base.clone();
    changed.initializer_hex = Some("01000000".to_string());
    assert!(base != changed);
    changed = base.clone();
    changed.initializer_relocations = Some("reloc-b".to_string());
    assert!(base != changed);
    changed = base.clone();
    changed.debug_info = Some(llvm::DebugGlobalVariableInfo {
        name: "COUNTER".to_string(),
        namespace: vec!["my_crate".to_string()],
        ty: llvm::DebugLocalTypeKind::Basic {
            name: "u32".to_string(),
            size_bits: 32,
            encoding: "DW_ATE_unsigned",
        },
        declaration: llvm::DebugSourcePosition {
            file: PathBuf::from("/tmp/global.rs"),
            line: 7,
            column: 1,
        },
        is_local_to_unit: true,
        is_function_local: false,
    });
    assert!(base != changed);
    changed = base.clone();
    changed.immutable = false;
    assert!(base != changed);
}

#[test]
fn convert_global_alloc_places_in_global_or_constant_addrspace() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    append_global_alloc(&mut ctx, block, "ordinary_static", false);
    let constant_key = dialect_mir::ops::encode_rust_static_global_key("_ZN7my_mod3KEYE");
    append_global_alloc(&mut ctx, block, &constant_key, true);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let globals: Vec<_> = top
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .collect();
    let global_addr_global = globals
        .iter()
        .find(|g| g.address_space(&ctx) == llvm_addr::GLOBAL)
        .expect("expected one global in addrspace(1)");
    let global_addr_const = globals
        .iter()
        .find(|g| g.address_space(&ctx) == llvm_addr::CONSTANT)
        .expect("expected one global in addrspace(4)");

    // Constant-memory globals reuse the Rust mangled name so host code can
    // resolve them by name via `cuModuleGetGlobal`; ordinary globals get
    // `__device_global_<hash>`, hashed from their key.
    assert_eq!(
        global_addr_const.get_symbol_name(&ctx).to_string(),
        "_ZN7my_mod3KEYE",
        "constant globals must keep the raw rustc symbol payload as their name"
    );
    assert!(
        global_addr_global
            .get_symbol_name(&ctx)
            .to_string()
            .starts_with("__device_global_"),
        "ordinary device globals get the __device_global_ prefix"
    );
    // The host writes constant memory after load: it stays rooted and must not
    // be folded to its initializer. Private device globals stay ordinary.
    assert!(global_addr_const.is_retained(&ctx));
    assert!(global_addr_const.is_host_written(&ctx));
    assert!(!global_addr_global.is_retained(&ctx));
    assert!(!global_addr_global.is_host_written(&ctx));
}

/// A user-named ordinary static (`#[no_mangle]` / `#[export_name]`, export key
/// domain) keeps its name in `addrspace(1)` and stays rooted for host lookup;
/// a mangled one keeps the generated name; a second key claiming an existing
/// symbol is refused.
#[test]
fn exported_device_global_keeps_its_user_symbol() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let exported = dialect_mir::ops::encode_exported_rust_static_global_key("ODT_SYM_IN");
    let mangled = dialect_mir::ops::encode_rust_static_global_key("_ZN3odt6SYM_INE");
    append_global_alloc(&mut ctx, block, &exported, false);
    append_global_alloc(&mut ctx, block, &mangled, false);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let globals: Vec<_> = top
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .collect();
    assert_eq!(globals.len(), 2);
    let named = globals
        .iter()
        .find(|g| g.get_symbol_name(&ctx).to_string() == "ODT_SYM_IN")
        .expect("the user-named static keeps its symbol");
    assert_eq!(named.address_space(&ctx), llvm_addr::GLOBAL);
    assert!(named.is_retained(&ctx));
    assert!(named.is_host_written(&ctx));
    let generated = globals
        .iter()
        .find(|g| g.get_symbol_name(&ctx).to_string() != "ODT_SYM_IN")
        .unwrap();
    assert!(
        generated
            .get_symbol_name(&ctx)
            .to_string()
            .starts_with("__device_global_")
    );
    assert!(!generated.is_retained(&ctx));

    // Another key whose user symbol equals an existing global's name.
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    append_global_alloc(&mut ctx, block, &exported, false);
    let clash = dialect_mir::ops::encode_rust_static_global_key("ODT_SYM_IN");
    let clash_name = super::super::common::keyed_global_name(&ctx, "__device_global", &clash);
    let colliding = dialect_mir::ops::encode_exported_rust_static_global_key(&clash_name);
    append_global_alloc(&mut ctx, block, &colliding, false);
    append_global_alloc(&mut ctx, block, &clash, false);
    append_mir_return(&mut ctx, block, vec![]);
    let error = crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("two keys mapping to one symbol must be refused");
    assert!(
        format!("{error:?}").contains("map to the same symbol"),
        "{error:?}"
    );
}

#[test]
fn as1_and_as4_global_debug_info_survive_lowering_with_distinct_semantic_types() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let ordinary = append_global_alloc(&mut ctx, block, "crate::GLOBAL_COUNTER", false);
    let constant_key = dialect_mir::ops::encode_rust_static_global_key("_ZN5crate5COEFFE");
    let constant = append_global_alloc(&mut ctx, block, &constant_key, true);
    let ordinary_info = llvm::DebugGlobalVariableInfo {
        name: "GLOBAL_COUNTER".to_string(),
        namespace: vec!["crate".to_string(), "state".to_string()],
        ty: llvm::DebugLocalTypeKind::Basic {
            name: "u32".to_string(),
            size_bits: 32,
            encoding: "DW_ATE_unsigned",
        },
        declaration: llvm::DebugSourcePosition {
            file: PathBuf::from("/tmp/global.rs"),
            line: 7,
            column: 1,
        },
        is_local_to_unit: true,
        is_function_local: false,
    };
    let constant_info = llvm::DebugGlobalVariableInfo {
        name: "COEFF".to_string(),
        namespace: vec!["crate".to_string(), "kernels".to_string()],
        ty: llvm::DebugLocalTypeKind::Struct {
            name: "ConstantMemory".to_string(),
            size_bits: 32,
            members: vec![llvm::DebugTypeMember {
                name: "0".to_string(),
                offset_bits: 0,
                ty: llvm::DebugLocalTypeKind::Struct {
                    name: "UnsafeCell".to_string(),
                    size_bits: 32,
                    members: vec![llvm::DebugTypeMember {
                        name: "value".to_string(),
                        offset_bits: 0,
                        ty: llvm::DebugLocalTypeKind::Basic {
                            name: "f32".to_string(),
                            size_bits: 32,
                            encoding: "DW_ATE_float",
                        },
                    }],
                },
            }],
        },
        declaration: llvm::DebugSourcePosition {
            file: PathBuf::from("/tmp/global.rs"),
            line: 11,
            column: 1,
        },
        is_local_to_unit: true,
        is_function_local: false,
    };
    llvm::set_debug_global_variable(&mut ctx, ordinary, &ordinary_info);
    llvm::set_debug_global_variable(&mut ctx, constant, &constant_info);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let globals: Vec<_> = top
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .collect();
    let ordinary = globals
        .iter()
        .find(|global| global.address_space(&ctx) == llvm_addr::GLOBAL)
        .expect("ordinary global");
    let constant = globals
        .iter()
        .find(|global| global.address_space(&ctx) == llvm_addr::CONSTANT)
        .expect("constant global");

    assert_eq!(
        llvm::debug_global_variable(&ctx, ordinary.get_operation()),
        Some(ordinary_info),
        "source identity and semantic type must survive MIR-to-LLVM lowering"
    );
    assert_eq!(
        llvm::debug_global_variable(&ctx, constant.get_operation()),
        Some(constant_info),
        "AS4 must retain the source ConstantMemory/UnsafeCell/f32 graph rather than its physical byte storage"
    );
}

#[test]
fn immutable_marking_survives_lowering_and_is_not_assumed() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);

    // Two ordinary addrspace(1) globals, distinguished by their source key.
    // Only the promoted one claims immutability; the plain static must not
    // acquire it, or the exporter would write `constant` for storage the
    // host can still overwrite by symbol.
    let promoted = append_global_alloc(&mut ctx, block, "promoted_table", false);
    mir::MirGlobalAllocOp::new(promoted).mark_immutable(&mut ctx);
    append_global_alloc(&mut ctx, block, "plain_static", false);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let globals: Vec<llvm::GlobalOp> = top
        .deref(&ctx)
        .iter(&ctx)
        .filter_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .collect();
    let by_key = |key: &str| -> llvm::GlobalOp {
        *globals
            .iter()
            .find(|g| g.source_global_key(&ctx).as_deref() == Some(key))
            .unwrap_or_else(|| panic!("no lowered global carries source key {key}"))
    };

    assert!(
        by_key("promoted_table").is_constant(&ctx),
        "a global marked immutable in MIR must stay immutable through lowering"
    );
    assert!(
        !by_key("plain_static").is_constant(&ctx),
        "lowering must not infer immutability; only the promoted-constant \
             sites may claim it"
    );
}

#[test]
fn convert_global_alloc_rejects_conflicting_immutability() {
    // A plain static and a promoted constant that end up sharing one key
    // differ only in the immutable flag; that alone must fail closed
    // instead of silently reusing the first allocation's storage.
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    append_global_alloc(&mut ctx, block, "collision", false);
    let promoted = append_global_alloc(&mut ctx, block, "collision", false);
    mir::MirGlobalAllocOp::new(promoted).mark_immutable(&mut ctx);
    append_mir_return(&mut ctx, block, vec![]);

    let error = crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("a shared string with different origins must fail closed");
    assert!(
        error.to_string().contains("incompatible declaration"),
        "{error}"
    );
}

#[test]
fn initialized_global_lowers_to_byte_storage() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let op = append_global_alloc(&mut ctx, block, "nan_payload", false);
    let alloc = mir::MirGlobalAllocOp::new(op);
    alloc.set_alignment_value(&mut ctx, 4);
    let initializer_key: Identifier = "global_initializer_hex".try_into().unwrap();
    op.deref_mut(&ctx)
        .attributes
        .set(initializer_key, StringAttr::new("3412c07f".to_string()));
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let global = top
        .deref(&ctx)
        .iter(&ctx)
        .find_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .expect("expected lowered device global");
    let global_ty = global.get_type(&ctx);
    let global_ty_ref = global_ty.deref(&ctx);
    let array_ty = global_ty_ref
        .downcast_ref::<ArrayType>()
        .expect("initialized global must use byte-array storage");
    assert_eq!(array_ty.size(), 4);
    let elem_ty = array_ty.elem_type();
    let elem_ty_ref = elem_ty.deref(&ctx);
    let elem = elem_ty_ref
        .downcast_ref::<IntegerType>()
        .expect("byte-array element must be an integer");
    assert_eq!(elem.width(), 8);
    assert_eq!(global.get_alignment(&ctx), Some(4));
    assert_eq!(global.initializer_hex(&ctx).as_deref(), Some("3412c07f"));
}

#[test]
fn relocated_global_lowers_to_segmented_storage() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let word_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
    let mir_global_ty: TypeHandle = MirArrayType::get(&mut ctx, word_ty, 3).into();
    let result_ty = MirPtrType::get_global(&mut ctx, mir_global_ty, false);
    let op = Operation::new(
        &mut ctx,
        mir::MirGlobalAllocOp::get_concrete_op_info(),
        vec![result_ty.into()],
        vec![],
        vec![],
        0,
    );
    let alloc = mir::MirGlobalAllocOp::new(op);
    alloc.set_attr_global_type(&ctx, TypeAttr::new(mir_global_ty));
    alloc.set_attr_global_key(&ctx, StringAttr::new("reference_table".to_string()));
    alloc.set_alignment_value(&mut ctx, 8);
    op.deref_mut(&ctx).attributes.set(
        "global_initializer_hex".try_into().unwrap(),
        StringAttr::new("000000000000000000000000000000000000000000000000".to_string()),
    );
    let encoded =
        llvm::encode_global_initializer_relocations(&[llvm::GlobalInitializerRelocation {
            source_offset: 8,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 4,
            target_key: "target_static".to_string(),
        }]);
    op.deref_mut(&ctx).attributes.set(
        "global_initializer_relocations".try_into().unwrap(),
        StringAttr::new(encoded.clone()),
    );
    op.insert_at_back(block, &ctx);
    append_mir_return(&mut ctx, block, vec![]);

    crate::lower_mir_to_llvm(&mut ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(&ctx, module_ptr);
    let global = top
        .deref(&ctx)
        .iter(&ctx)
        .find_map(|op| Operation::get_op::<llvm::GlobalOp>(op, &ctx))
        .expect("expected lowered device global");
    let global_ty = global.get_type(&ctx);
    let global_ty_ref = global_ty.deref(&ctx);
    let storage = global_ty_ref
        .downcast_ref::<StructType>()
        .expect("relocated initializer must use segmented struct storage");
    assert_eq!(storage.num_fields(), 3);
    assert_eq!(
        global.source_global_key(&ctx).as_deref(),
        Some("reference_table")
    );
    assert_eq!(
        global.initializer_relocations(&ctx).as_deref(),
        Some(encoded.as_str())
    );
}

#[test]
fn relocated_global_uses_packed_storage_for_unaligned_pointer_slot() {
    let mut ctx = make_ctx();
    let encoded =
        llvm::encode_global_initializer_relocations(&[llvm::GlobalInitializerRelocation {
            source_offset: 1,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 0,
            target_key: "target_static".to_string(),
        }]);

    let storage = relocated_initializer_storage_type(&mut ctx, 9, 1, &encoded)
        .expect("unaligned relocation should use packed storage");
    let storage_ref = storage.deref(&ctx);
    let struct_ty = storage_ref
        .downcast_ref::<StructType>()
        .expect("relocated initializer must use struct storage");
    assert_eq!(struct_ty.layout(), StructLayout::Packed);
    assert_eq!(struct_ty.num_fields(), 2);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, storage),
        Some((9, 1))
    );

    let fields: Vec<_> = struct_ty.fields().collect();
    let literal_ref = fields[0].deref(&ctx);
    let literal = literal_ref
        .downcast_ref::<ArrayType>()
        .expect("leading literal span must be a byte array");
    assert_eq!(literal.size(), 1);
    let pointer_ref = fields[1].deref(&ctx);
    let pointer = pointer_ref
        .downcast_ref::<IntegerType>()
        .expect("relocation slot must be an integer carrier");
    assert_eq!(pointer.width(), 64);
}

#[test]
fn relocated_global_uses_packed_storage_for_underaligned_allocation() {
    let mut ctx = make_ctx();
    let encoded =
        llvm::encode_global_initializer_relocations(&[llvm::GlobalInitializerRelocation {
            source_offset: 0,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 0,
            target_key: "target_static".to_string(),
        }]);

    let storage = relocated_initializer_storage_type(&mut ctx, 8, 1, &encoded)
        .expect("underaligned allocation should use packed storage");
    let storage_ref = storage.deref(&ctx);
    let struct_ty = storage_ref
        .downcast_ref::<StructType>()
        .expect("relocated initializer must use struct storage");
    assert_eq!(struct_ty.layout(), StructLayout::Packed);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, storage),
        Some((8, 1))
    );
}

#[test]
fn relocated_global_keeps_naturally_aligned_storage_unpacked() {
    let mut ctx = make_ctx();
    let encoded =
        llvm::encode_global_initializer_relocations(&[llvm::GlobalInitializerRelocation {
            source_offset: 8,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 0,
            target_key: "target_static".to_string(),
        }]);

    let storage = relocated_initializer_storage_type(&mut ctx, 16, 8, &encoded)
        .expect("aligned relocation should keep ordinary storage");
    let storage_ref = storage.deref(&ctx);
    let struct_ty = storage_ref
        .downcast_ref::<StructType>()
        .expect("relocated initializer must use struct storage");
    assert_eq!(struct_ty.layout(), StructLayout::Unpacked);
}

#[test]
fn relocated_global_rejects_overlapping_slots() {
    let mut ctx = make_ctx();
    let (module_ptr, block) = build_kernel(&mut ctx, vec![], vec![]);
    let word_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
    let mir_global_ty: TypeHandle = MirArrayType::get(&mut ctx, word_ty, 2).into();
    let result_ty = MirPtrType::get_global(&mut ctx, mir_global_ty, false);
    let op = Operation::new(
        &mut ctx,
        mir::MirGlobalAllocOp::get_concrete_op_info(),
        vec![result_ty.into()],
        vec![],
        vec![],
        0,
    );
    let alloc = mir::MirGlobalAllocOp::new(op);
    alloc.set_attr_global_type(&ctx, TypeAttr::new(mir_global_ty));
    alloc.set_attr_global_key(&ctx, StringAttr::new("overlap".to_string()));
    alloc.set_alignment_value(&mut ctx, 8);
    op.deref_mut(&ctx).attributes.set(
        "global_initializer_hex".try_into().unwrap(),
        StringAttr::new("00000000000000000000000000000000".to_string()),
    );
    let encoded = llvm::encode_global_initializer_relocations(&[
        llvm::GlobalInitializerRelocation {
            source_offset: 0,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 0,
            target_key: "a".to_string(),
        },
        llvm::GlobalInitializerRelocation {
            source_offset: 0,
            width_bytes: 8,
            target_address_space: llvm_addr::GLOBAL,
            target_addend: 0,
            target_key: "b".to_string(),
        },
    ]);
    op.deref_mut(&ctx).attributes.set(
        "global_initializer_relocations".try_into().unwrap(),
        StringAttr::new(encoded),
    );
    op.insert_at_back(block, &ctx);
    append_mir_return(&mut ctx, block, vec![]);

    let error = crate::lower_mir_to_llvm(&mut ctx, module_ptr)
        .expect_err("overlapping relocations must fail closed");
    assert!(error.to_string().contains("overlaps"), "{error}");
}

/// Regression helper for issue #1902: materialize an initialized device static
/// with `global_ty`, read it as a whole value via `mir.load`, lower the module,
/// and return the lowered `(global_op, load_op, exported_ir)`.
fn lower_whole_value_initialized_global(
    ctx: &mut Context,
    global_key: &str,
    global_ty: TypeHandle,
    initializer_hex: &str,
    alignment: u64,
) -> (llvm::GlobalOp, llvm::LoadOp, String) {
    let (module_ptr, block) = build_kernel(ctx, vec![], vec![]);
    let alloc_op = append_global_alloc_typed(ctx, block, global_key, false, false, global_ty);
    let alloc = mir::MirGlobalAllocOp::new(alloc_op);
    alloc.set_alignment_value(ctx, alignment);
    alloc.mark_immutable(ctx);
    alloc_op.deref_mut(ctx).attributes.set(
        "global_initializer_hex".try_into().unwrap(),
        StringAttr::new(initializer_hex.to_string()),
    );
    let global_ptr = alloc_op.deref(ctx).get_result(0);
    let load_op = Operation::new(
        ctx,
        mir::MirLoadOp::get_concrete_op_info(),
        vec![global_ty],
        vec![global_ptr],
        vec![],
        0,
    );
    load_op.insert_at_back(block, ctx);
    append_mir_return(ctx, block, vec![]);

    crate::lower_mir_to_llvm(ctx, module_ptr).expect("lowering failed");

    let top = module_top_block(ctx, module_ptr);
    let global = top
        .deref(ctx)
        .iter(ctx)
        .find_map(|op| Operation::get_op::<llvm::GlobalOp>(op, ctx))
        .expect("expected lowered device global");
    let body = kernel_blocks(ctx, module_ptr);
    let load = find_first::<llvm::LoadOp>(ctx, &body).expect("expected lowered llvm.load");
    let module_op = Operation::get_op::<pliron::builtin::ops::ModuleOp>(module_ptr, ctx)
        .expect("expected module op");
    let ir = llvm_export::export::export_module_to_string(ctx, &module_op)
        .expect("LLVM IR export failed");
    (global, load, ir)
}

/// Assert that the exported LLVM IR contains a `load <llvm_ty>, ptr addrspace(1) ..., align <align>` line.
fn assert_load_line(ir: &str, llvm_ty: &str, align: u32) {
    let prefix = format!("load {llvm_ty}, ptr addrspace(1)");
    let suffix = format!(", align {align}");
    assert!(
        ir.lines()
            .any(|line| line.contains(&prefix) && line.trim_end().ends_with(&suffix)),
        "expected load `{prefix} ...{suffix}` in IR:\n{ir}"
    );
}

#[test]
fn packed_struct_of_scalars_static_lowers_whole_value_load() {
    let mut ctx = make_ctx();
    let u16_ty: TypeHandle = IntegerType::get(&ctx, 16, Signedness::Unsigned).into();
    let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
    // G_PS shape from #1902: #[repr(packed)] struct PS { a: u16, b: u32 }
    // field 1 sits at byte 2 (natural LLVM offset would be 4), size 6, align 1.
    let ps: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
        &mut ctx,
        "PS".into(),
        vec!["a".into(), "b".into()],
        vec![u16_ty, u32_ty],
        vec![0, 1],
        vec![0, 2],
        6,
        1,
    )
    .into();

    let (global, load, ir) =
        lower_whole_value_initialized_global(&mut ctx, "g_ps", ps, "111122220000", 1);

    assert_eq!(global.get_alignment(&ctx), Some(1));
    assert_eq!(
        llvm_export::ops::op_alignment(&ctx, load.get_operation()),
        Some(1)
    );
    let load_ty = load
        .get_operation()
        .deref(&ctx)
        .get_result(0)
        .get_type(&ctx);
    let load_ty_ref = load_ty.deref(&ctx);
    let struct_ty = load_ty_ref
        .downcast_ref::<StructType>()
        .expect("packed static load result must be an LLVM struct");
    assert_eq!(struct_ty.layout(), StructLayout::Packed);
    drop(load_ty_ref);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, load_ty),
        Some((6, 1))
    );
    assert!(
        ir.contains("[6 x i8] c\"\\11\\11\\22\\22\\00\\00\", align 1"),
        "unexpected global IR:\n{ir}"
    );
    assert_load_line(&ir, "<{ i16, i32 }>", 1);
}

#[test]
fn packed_struct_with_array_field_static_lowers_whole_value_load() {
    let mut ctx = make_ctx();
    let u64_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
    let u64_arr: TypeHandle = MirArrayType::get(&mut ctx, u64_ty, 1).into();
    // G_PA shape from #1902: #[repr(packed)] struct PA { f0: [u64; 1], f1: u64 }
    // offsets [0, 8] and size 16 match natural layout, only align differs (1 vs 8).
    let pa: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
        &mut ctx,
        "PA".into(),
        vec!["f0".into(), "f1".into()],
        vec![u64_arr, u64_ty],
        vec![0, 1],
        vec![0, 8],
        16,
        1,
    )
    .into();

    let (global, load, ir) = lower_whole_value_initialized_global(
        &mut ctx,
        "g_pa",
        pa,
        "11110000000000002222000000000000",
        1,
    );

    assert_eq!(global.get_alignment(&ctx), Some(1));
    assert_eq!(
        llvm_export::ops::op_alignment(&ctx, load.get_operation()),
        Some(1)
    );
    let load_ty = load
        .get_operation()
        .deref(&ctx)
        .get_result(0)
        .get_type(&ctx);
    let load_ty_ref = load_ty.deref(&ctx);
    let struct_ty = load_ty_ref
        .downcast_ref::<StructType>()
        .expect("packed static load result must be an LLVM struct");
    assert_eq!(struct_ty.layout(), StructLayout::Packed);
    drop(load_ty_ref);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, load_ty),
        Some((16, 1))
    );
    assert_load_line(&ir, "<{ [1 x i64], i64 }>", 1);
}

#[test]
fn array_of_packed_structs_static_lowers_whole_value_load() {
    let mut ctx = make_ctx();
    let u64_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
    // [P1; 1] shape from #1902: #[repr(packed)] struct P1 { f0: u64 }
    let p1: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
        &mut ctx,
        "P1".into(),
        vec!["f0".into()],
        vec![u64_ty],
        vec![0],
        vec![0],
        8,
        1,
    )
    .into();
    let p1_arr: TypeHandle = MirArrayType::get(&mut ctx, p1, 1).into();

    let (global, load, ir) =
        lower_whole_value_initialized_global(&mut ctx, "g_p1", p1_arr, "1111000000000000", 1);

    assert_eq!(global.get_alignment(&ctx), Some(1));
    assert_eq!(
        llvm_export::ops::op_alignment(&ctx, load.get_operation()),
        Some(1)
    );
    let load_ty = load
        .get_operation()
        .deref(&ctx)
        .get_result(0)
        .get_type(&ctx);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, load_ty),
        Some((8, 1))
    );
    assert_load_line(&ir, "[1 x <{ i64 }>]", 1);
}

#[test]
fn repr_rust_reordered_static_stays_unpacked_control() {
    let mut ctx = make_ctx();
    let u8_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
    let u16_ty: TypeHandle = IntegerType::get(&ctx, 16, Signedness::Unsigned).into();
    let u64_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
    // G_R1 control from #1902: repr(Rust) struct rustc reorders to [b, c, a].
    let r1: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
        &mut ctx,
        "R1".into(),
        vec!["a".into(), "b".into(), "c".into()],
        vec![u8_ty, u64_ty, u16_ty],
        vec![1, 2, 0],
        vec![10, 0, 8],
        16,
        8,
    )
    .into();

    let (global, load, ir) = lower_whole_value_initialized_global(
        &mut ctx,
        "g_r1",
        r1,
        "01000000000000000200030000000000",
        8,
    );

    assert_eq!(global.get_alignment(&ctx), Some(8));
    assert_eq!(
        llvm_export::ops::op_alignment(&ctx, load.get_operation()),
        Some(8)
    );
    let load_ty = load
        .get_operation()
        .deref(&ctx)
        .get_result(0)
        .get_type(&ctx);
    let load_ty_ref = load_ty.deref(&ctx);
    let struct_ty = load_ty_ref
        .downcast_ref::<StructType>()
        .expect("repr(Rust) static load result must be an LLVM struct");
    assert_eq!(struct_ty.layout(), StructLayout::Unpacked);
    drop(load_ty_ref);
    assert_eq!(
        crate::convert::types::llvm_type_size_align(&ctx, load_ty),
        Some((16, 8))
    );
    assert_load_line(&ir, "{ i64, i16, i8, [5 x i8] }", 8);
}

#[test]
fn packed_n_statics_preserve_rust_alignment_and_trailing_padding() {
    // #[repr(packed(2))] struct P2 { a: u32, b: u32 }: rustc 8/2 vs LLVM <{ i32, i32 }> 8/1.
    {
        let mut ctx = make_ctx();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let p2: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "P2".into(),
            vec!["a".into(), "b".into()],
            vec![u32_ty, u32_ty],
            vec![0, 1],
            vec![0, 4],
            8,
            2,
        )
        .into();
        let (global, load, ir) =
            lower_whole_value_initialized_global(&mut ctx, "g_p2", p2, "0100000002000000", 2);
        assert_eq!(global.get_alignment(&ctx), Some(2));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(2)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((8, 1))
        );
        assert_load_line(&ir, "<{ i32, i32 }>", 2);
    }

    // [P2; 2]: size 16, align 2.
    {
        let mut ctx = make_ctx();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let p2: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "P2".into(),
            vec!["a".into(), "b".into()],
            vec![u32_ty, u32_ty],
            vec![0, 1],
            vec![0, 4],
            8,
            2,
        )
        .into();
        let p2_arr: TypeHandle = MirArrayType::get(&mut ctx, p2, 2).into();
        let (global, load, ir) = lower_whole_value_initialized_global(
            &mut ctx,
            "g_p2_arr",
            p2_arr,
            "01000000020000000300000004000000",
            2,
        );
        assert_eq!(global.get_alignment(&ctx), Some(2));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(2)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((16, 1))
        );
        assert_load_line(&ir, "[2 x <{ i32, i32 }>]", 2);
    }

    // Enclosing #[repr(C)] struct Outer { tag: u8, p2: P2 }: offsets [0, 2], size 10, align 2.
    {
        let mut ctx = make_ctx();
        let u8_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let p2: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "P2".into(),
            vec!["a".into(), "b".into()],
            vec![u32_ty, u32_ty],
            vec![0, 1],
            vec![0, 4],
            8,
            2,
        )
        .into();
        let outer: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "OuterP2".into(),
            vec!["tag".into(), "p2".into()],
            vec![u8_ty, p2],
            vec![0, 1],
            vec![0, 2],
            10,
            2,
        )
        .into();
        let (global, load, ir) = lower_whole_value_initialized_global(
            &mut ctx,
            "g_outer_p2",
            outer,
            "aa000100000002000000",
            2,
        );
        assert_eq!(global.get_alignment(&ctx), Some(2));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(2)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((10, 1))
        );
        assert_load_line(&ir, "{ i8, [1 x i8], <{ i32, i32 }> }", 2);
    }

    // #[repr(packed(4))] struct P4 { a: u64, b: u64 }: rustc 16/4 vs LLVM <{ i64, i64 }> 16/1.
    {
        let mut ctx = make_ctx();
        let u64_ty: TypeHandle = IntegerType::get(&ctx, 64, Signedness::Unsigned).into();
        let p4: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "P4".into(),
            vec!["a".into(), "b".into()],
            vec![u64_ty, u64_ty],
            vec![0, 1],
            vec![0, 8],
            16,
            4,
        )
        .into();
        let (global, load, ir) = lower_whole_value_initialized_global(
            &mut ctx,
            "g_p4",
            p4,
            "01000000000000000200000000000000",
            4,
        );
        assert_eq!(global.get_alignment(&ctx), Some(4));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(4)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((16, 1))
        );
        assert_load_line(&ir, "<{ i64, i64 }>", 4);
    }

    // #[repr(C, packed(2))] struct P2Pad { a: u32, b: u8 }: size 6, align 2, 1 trailing pad byte,
    // and [P2Pad; 2]: stride 6, total size 12, align 2.
    {
        let mut ctx = make_ctx();
        let u8_ty: TypeHandle = IntegerType::get(&ctx, 8, Signedness::Unsigned).into();
        let u32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Unsigned).into();
        let p2_pad: TypeHandle = dialect_mir::types::MirStructType::get_with_full_layout(
            &mut ctx,
            "P2Pad".into(),
            vec!["a".into(), "b".into()],
            vec![u32_ty, u8_ty],
            vec![0, 1],
            vec![0, 4],
            6,
            2,
        )
        .into();
        let (global, load, ir) =
            lower_whole_value_initialized_global(&mut ctx, "g_p2_pad", p2_pad, "010000000200", 2);
        assert_eq!(global.get_alignment(&ctx), Some(2));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(2)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((6, 1))
        );
        assert_load_line(&ir, "<{ i32, i8, [1 x i8] }>", 2);

        let p2_pad_arr: TypeHandle = MirArrayType::get(&mut ctx, p2_pad, 2).into();
        let (global, load, ir) = lower_whole_value_initialized_global(
            &mut ctx,
            "g_p2_pad_arr",
            p2_pad_arr,
            "010000000200030000000400",
            2,
        );
        assert_eq!(global.get_alignment(&ctx), Some(2));
        assert_eq!(
            llvm_export::ops::op_alignment(&ctx, load.get_operation()),
            Some(2)
        );
        let load_ty = load
            .get_operation()
            .deref(&ctx)
            .get_result(0)
            .get_type(&ctx);
        assert_eq!(
            crate::convert::types::llvm_type_size_align(&ctx, load_ty),
            Some((12, 1))
        );
        assert_load_line(&ir, "[2 x <{ i32, i8, [1 x i8] }>]", 2);
    }
}
