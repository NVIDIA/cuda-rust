/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Profile-isolation tests verifying that `CutlassFullCuteMlir22` and
//! `CutlassPrimitivesMlir22` reject raw `cuda_device` operations while
//! `CudaDeviceDiagMlir22` translates them cleanly.

use cuda_oxide_mlir_export::{
    CudaDeviceDiagMlir22, CutlassFullCuteMlir22, CutlassPrimitivesMlir22, MlirConsumerProfile,
    render_module,
};
use dialect_mir::{
    ops::{MirConstantOp, MirFuncOp, MirReturnOp},
    types::MirPtrType,
};
use dialect_nvvm::ops::{
    Barrier0Op, CpAsyncBulkTensorG2sTile2dMulticastOp, CpAsyncCg16Op, CpAsyncWaitAllOp,
    Tcgen05CommitSharedClusterCg2Op, Tcgen05CommitSharedClusterOp, Tcgen05MmaF16Cg2Op,
    Tcgen05MmaF16Op,
};
use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::{IntegerAttr, StringAttr, TypeAttr},
        op_interfaces::{SingleBlockRegionInterface, SymbolOpInterface},
        ops::ModuleOp,
        types::{FunctionType, IntegerType, Signedness},
    },
    context::{Context, Ptr},
    identifier::Identifier,
    op::Op,
    operation::Operation,
    r#type::TypeHandle,
    utils::apint::APInt,
    value::Value,
};
use std::num::NonZeroUsize;

/// Minimal Pliron kernel builder exposing pointer and integer arguments for profile-isolation checks.
struct DiagFixture {
    /// Pliron IR context owning dialect registrations and operations.
    ctx: Context,
    /// Root module containing the test kernel.
    module: ModuleOp,
    /// Entry block receiving operations before `mir.return`.
    block: Ptr<BasicBlock>,
}

impl DiagFixture {
    /// Construct a single-block `gpu_kernel` with generic, global, shared, and cluster pointers plus scalars.
    fn new(cluster_dim_x: Option<u64>) -> Self {
        let mut ctx = Context::new();
        dialect_mir::register(&mut ctx);
        dialect_nvvm::register(&mut ctx);
        let u8_ty = IntegerType::get(&ctx, 8, Signedness::Unsigned);
        let u16_ty = IntegerType::get(&ctx, 16, Signedness::Unsigned);
        let u32_ty = IntegerType::get(&ctx, 32, Signedness::Unsigned);
        let i32_ty = IntegerType::get(&ctx, 32, Signedness::Signed);
        let u64_ty = IntegerType::get(&ctx, 64, Signedness::Unsigned);
        let i1_ty = IntegerType::get(&ctx, 1, Signedness::Signless);
        let args: Vec<TypeHandle> = vec![
            MirPtrType::get(&mut ctx, u8_ty.into(), true, 0).into(), // 0: generic ptr
            MirPtrType::get(&mut ctx, u8_ty.into(), false, 1).into(), // 1: global ptr
            MirPtrType::get(&mut ctx, u8_ty.into(), true, 3).into(), // 2: shared ptr (AS3)
            MirPtrType::get(&mut ctx, u8_ty.into(), true, 7).into(), // 3: cluster ptr (AS7)
            u32_ty.into(),                                           // 4: u32 (tmem / idesc)
            u64_ty.into(),                                           // 5: u64 (smem desc)
            i32_ty.into(),                                           // 6: i32 (tma coord)
            u16_ty.into(),                                           // 7: u16 (cta mask)
            i1_ty.into(),                                            // 8: i1 (enable_d)
        ];
        let module = ModuleOp::new(&mut ctx, Identifier::try_from("diag_isolation").unwrap());
        let fn_ty = FunctionType::get(&ctx, args.clone(), vec![]);
        let fn_op = Operation::new(
            &mut ctx,
            MirFuncOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            1,
        );
        fn_op.deref_mut(&ctx).attributes.set(
            "gpu_kernel".try_into().unwrap(),
            StringAttr::new("true".into()),
        );
        if let Some(cx) = cluster_dim_x {
            for (attr, val) in [
                ("cluster_dim_x", cx),
                ("cluster_dim_y", 1),
                ("cluster_dim_z", 1),
            ] {
                fn_op.deref_mut(&ctx).attributes.set(
                    attr.try_into().unwrap(),
                    IntegerAttr::new(u32_ty, APInt::from_u64(val, NonZeroUsize::new(32).unwrap())),
                );
            }
        }
        let func = MirFuncOp::new(&mut ctx, fn_op, TypeAttr::new(fn_ty.into()));
        func.set_symbol_name(&mut ctx, "diag_probe".try_into().unwrap());
        module.append_operation(&mut ctx, fn_op, 0);
        let block = BasicBlock::new(&mut ctx, None, args);
        block.insert_at_back(fn_op.deref(&ctx).get_region(0), &ctx);
        Self { ctx, module, block }
    }

    /// Fetch entry block argument `idx`.
    fn arg(&self, idx: usize) -> Value {
        self.block.deref(&self.ctx).get_argument(idx)
    }

    /// Emit an unsigned `MirConstantOp` of `bits` width.
    fn constant(&mut self, bits: u32, value: u64) -> Value {
        let ty = IntegerType::get(&self.ctx, bits, Signedness::Unsigned);
        let op = Operation::new(
            &mut self.ctx,
            MirConstantOp::get_concrete_op_info(),
            vec![ty.into()],
            vec![],
            vec![],
            0,
        );
        MirConstantOp::new(op).set_attr_value(
            &self.ctx,
            IntegerAttr::new(
                ty,
                APInt::from_u64(value, NonZeroUsize::new(bits as usize).unwrap()),
            ),
        );
        op.insert_at_back(self.block, &self.ctx);
        op.deref(&self.ctx).get_result(0)
    }

    /// Append a marked NVVM operation followed by `mir.return`.
    fn finish_with<T: Op>(&mut self, marker: &str, operands: Vec<Value>) {
        let op = Operation::new(
            &mut self.ctx,
            T::get_concrete_op_info(),
            vec![],
            operands,
            vec![],
            0,
        );
        op.deref_mut(&self.ctx).attributes.set(
            "cuda_oxide_intrinsic_marker".try_into().unwrap(),
            StringAttr::new(marker.into()),
        );
        op.insert_at_back(self.block, &self.ctx);
        let ret = Operation::new(
            &mut self.ctx,
            MirReturnOp::get_concrete_op_info(),
            vec![],
            vec![],
            vec![],
            0,
        );
        ret.insert_at_back(self.block, &self.ctx);
    }

    /// Assert both production profiles reject the module with the expected op name while `CudaDeviceDiagMlir22` accepts it.
    fn assert_quarantined(&self, expected_op_name: &str) -> String {
        let full_err = CutlassFullCuteMlir22::new("sm_100a")
            .unwrap()
            .translate_module(&self.ctx, &self.module)
            .unwrap_err()
            .to_string();
        assert!(
            full_err.contains(expected_op_name),
            "CutlassFullCuteMlir22 should reject {expected_op_name}, got: {full_err}"
        );

        let prim_err = CutlassPrimitivesMlir22::new("sm_100a")
            .unwrap()
            .translate_module(&self.ctx, &self.module)
            .unwrap_err()
            .to_string();
        assert!(
            prim_err.contains(expected_op_name),
            "CutlassPrimitivesMlir22 should reject {expected_op_name}, got: {prim_err}"
        );

        let diag = CudaDeviceDiagMlir22::new("sm_100a")
            .unwrap()
            .translate_module(&self.ctx, &self.module)
            .expect("CudaDeviceDiagMlir22 must accept quarantined cuda_device op");
        render_module(&diag).unwrap()
    }
}

/// Check that all eight raw `cuda_device` operations are rejected by both production profiles
/// (16 rejection checks total) and accepted by `CudaDeviceDiagMlir22`.
#[test]
fn production_profiles_reject_all_quarantined_cuda_device_ops() {
    // 1. Barrier0Op (`thread::sync_threads()`)
    let mut f = DiagFixture::new(None);
    f.finish_with::<Barrier0Op>("v1:i0034", vec![]);
    let mlir = f.assert_quarantined("nvvm.barrier0");
    assert!(mlir.contains("\"nvvm.barrier\"()"), "{mlir}");

    // 2 & 3. Tcgen05MmaF16Op (`cg1`) and Tcgen05MmaF16Cg2Op (`cg2`)
    let mut f = DiagFixture::new(None);
    let ops = vec![f.arg(4), f.arg(5), f.arg(5), f.arg(4), f.arg(8)];
    f.finish_with::<Tcgen05MmaF16Op>("v1:i0351", ops);
    let mlir = f.assert_quarantined("nvvm.tcgen05_mma_f16");
    assert!(
        mlir.contains("cta_1") && mlir.contains("collectorop<discard>"),
        "{mlir}"
    );

    let mut f = DiagFixture::new(Some(2));
    let ops = vec![f.arg(4), f.arg(5), f.arg(5), f.arg(4), f.arg(8)];
    f.finish_with::<Tcgen05MmaF16Cg2Op>("v1:i0362", ops);
    let mlir = f.assert_quarantined("nvvm.tcgen05_mma_f16_cg2");
    assert!(
        mlir.contains("cta_2") && mlir.contains("collectorop<discard>"),
        "{mlir}"
    );

    // 4 & 5. Tcgen05CommitSharedClusterOp (`cg1`) and `_cg2`, including AS7 peer-CTA barrier pointer!
    let mut f = DiagFixture::new(Some(2));
    let peer_bar = f.arg(3);
    f.finish_with::<Tcgen05CommitSharedClusterOp>("v1:i0349", vec![peer_bar]);
    let mlir = f.assert_quarantined("nvvm.tcgen05_commit_shared_cluster");
    assert!(mlir.contains("cta_1"), "{mlir}");
    assert!(mlir.contains("(!llvm.ptr<7>) -> (i32)"), "{mlir}");

    let mut f = DiagFixture::new(Some(2));
    let peer_bar = f.arg(3);
    f.finish_with::<Tcgen05CommitSharedClusterCg2Op>("v1:i0364", vec![peer_bar]);
    let mlir = f.assert_quarantined("nvvm.tcgen05_commit_shared_cluster_cg2");
    assert!(mlir.contains("cta_2"), "{mlir}");
    assert!(mlir.contains("(!llvm.ptr<7>) -> (i32)"), "{mlir}");

    // 6 & 7. CpAsyncCg16Op and CpAsyncWaitAllOp
    let mut f = DiagFixture::new(None);
    let (dst, src) = (f.arg(2), f.arg(1));
    f.finish_with::<CpAsyncCg16Op>("v1:i0092", vec![dst, src]);
    let mlir = f.assert_quarantined("nvvm.cp_async_cg_16");
    assert!(
        mlir.contains("size = 16 : i32") && mlir.contains("load_cache_modifier cg"),
        "{mlir}"
    );

    let mut f = DiagFixture::new(None);
    f.finish_with::<CpAsyncWaitAllOp>("v1:i0095", vec![]);
    let mlir = f.assert_quarantined("nvvm.cp_async_wait_all");
    assert!(
        mlir.contains("\"nvvm.cp.async.commit.group\"")
            && mlir.contains("\"nvvm.cp.async.wait.group\"")
            && mlir.contains("n = 0 : i32"),
        "{mlir}"
    );

    // 8. CpAsyncBulkTensorG2sTile2dMulticastOp with dynamic i16 CTA mask wired into slot 6
    let mut f = DiagFixture::new(Some(2));
    let zero_hint = f.constant(64, 0);
    let ops = vec![
        f.arg(3),
        f.arg(2),
        f.arg(0),
        f.arg(6),
        f.arg(6),
        f.arg(7),
        zero_hint,
    ];
    f.finish_with::<CpAsyncBulkTensorG2sTile2dMulticastOp>("v1:i0330", ops);
    let mlir = f.assert_quarantined("nvvm.cp_async_bulk_tensor_g2s_tile_2d_multicast");
    assert!(
        mlir.contains("(%v3, %v0, %v6, %v6, %v2, %v7)")
            && mlir.contains("operandSegmentSizes = array<i32: 1, 1, 2, 1, 0, 1, 0, 0>")
            && !mlir.contains("isCTAOnly"),
        "{mlir}"
    );
}
