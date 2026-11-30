/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Renders a [`TranslatedFunction`] into a `.lean` source file containing only the
//! 1-to-1 `MirFunc` definition and declarative contract obligations (`ControlFlowCfg`
//! is derived inside Lean 4 from `mirFunc`).

use crate::{
    ExportError,
    spec::{KernelVerificationSpec, ReqExpr, ReqRel},
    translate::{
        TranslatedFunction,
        program::{
            MirCfgNote, MirParamKind, MirProgramData, MirRhs, MirStmt, MirTerminator, MirWaitKind,
        },
    },
};

/// Render mode for [`render_mir_program_module`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum RenderMode {
    /// Emit all obligations in one `.lean` module.
    Full,
    /// Emit only `mirFunc` + `UniformBarriers` / `TmemLifecycleMir` (standalone control-flow shard).
    ControlFlowOnly,
    /// Emit `mirFunc` + all `Mir.Program` obligations (`MirNoSharedRace` takes `hunif` proved by `ControlFlowOnly`).
    ProgramOnly,
}

/// Render any [`TranslatedFunction`] into a complete Lean 4 file.
pub fn render_lean_module(translated: &TranslatedFunction) -> Result<String, ExportError> {
    match translated {
        TranslatedFunction::Scalar {
            width,
            arity,
            let_lines,
            returned_var,
        } => Ok(format!(
            "-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
             -- SPDX-License-Identifier: Apache-2.0\n\
             -- Generated from scalar MIR. This file is a model, not a proof certificate.\n\
             import CudaOxide.Mir.Scalar\n\n\
             namespace CudaOxide.Generated\n\n\
             def program : CudaOxide.Mir.Scalar.Expr {width} {arity} :=\n{}\n  {returned_var}\n\n\
             def evaluate (inputs : Fin {arity} → BitVec {width}) : BitVec {width} := program.eval inputs\n\n\
             end CudaOxide.Generated\n",
            let_lines.join("\n"),
        )),
        TranslatedFunction::MirProgram { spec, program, .. } => {
            render_mir_program_module(spec, program, RenderMode::Full)
        }
    }
}

/// Render a [`TranslatedFunction`] into one or more Lean 4 proof shards so large kernels
/// verify control-flow obligations (`UniformBarriers` + `TmemLifecycleMir`) and `MirFunc`
/// arithmetic/race obligations in separate `lean` OS processes without accumulating both
/// `mimalloc` WHNF heaps simultaneously on 16 GB CI runners.
pub fn render_lean_verification_shards(
    translated: &TranslatedFunction,
) -> Result<Vec<String>, ExportError> {
    match translated {
        TranslatedFunction::MirProgram { spec, program, .. }
            if program.blocks.len() > 64
                && (spec.uniform_barriers || spec.tmem_lifecycle || program.num_barriers > 0) =>
        {
            Ok(vec![
                render_mir_program_module(spec, program, RenderMode::ControlFlowOnly)?,
                render_mir_program_module(spec, program, RenderMode::ProgramOnly)?,
            ])
        }
        _ => Ok(vec![render_lean_module(translated)?]),
    }
}

/// Return grouped, human-readable obligation descriptions proven for `spec`.
pub fn proved_obligation_descriptions(spec: &KernelVerificationSpec) -> Vec<String> {
    let fmt_ids = |prefix: &str, ids: &[usize]| -> String {
        ids.iter()
            .map(|id| format!("{prefix} {id}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut items = Vec::new();
    if !spec.no_oob_idx.is_empty() {
        items.push(format!(
            "no_oob_idx({}) -> CudaOxide.Contracts.Program.MirNoOobGlobal",
            fmt_ids("param", &spec.no_oob_idx)
        ));
    }
    if !spec.disjoint_writes.is_empty() {
        items.push(format!(
            "disjoint_writes({}) -> CudaOxide.Contracts.Program.MirDisjointWrites",
            fmt_ids("param", &spec.disjoint_writes)
        ));
    }
    if !spec.writes_all_elems.is_empty() {
        items.push(format!(
            "writes_all_elems({}) -> CudaOxide.Contracts.Program.MirWritesAllElems",
            fmt_ids("param", &spec.writes_all_elems)
        ));
    }
    if !spec.no_oob_shared.is_empty() {
        items.push(format!(
            "no_oob_idx({}) -> CudaOxide.Contracts.Program.MirNoOobShared",
            fmt_ids("shared", &spec.no_oob_shared)
        ));
    }
    if !spec.no_global_race.is_empty() {
        items.push(format!(
            "no_data_race({}) -> CudaOxide.Contracts.Program.MirNoGlobalRace",
            fmt_ids("param", &spec.no_global_race)
        ));
    }
    if !spec.no_data_race.is_empty() {
        items.push(format!(
            "no_data_race({}) -> CudaOxide.Contracts.Program.MirNoSharedRace",
            fmt_ids("shared", &spec.no_data_race)
        ));
    }
    if spec.uniform_barriers {
        items.push("uniform_barriers -> CudaOxide.Contracts.ControlFlow.UniformBarriers".into());
    }
    if spec.tmem_lifecycle {
        items.push(
            "tmem_lifecycle -> CudaOxide.Contracts.ControlFlow.TmemLifecycleMir + CudaOxide.Contracts.Program.MirNoOobTmem"
                .into(),
        );
    }
    items
}

/// Format a [`MirCfgNote`] into its `CudaOxide.Mir.Program.MirCfgNote` Lean constructor.
fn format_cfg_note(note: &MirCfgNote) -> String {
    match note {
        MirCfgNote::MbarInit(b, cnt) => format!("(.mbarInit {b} {cnt})"),
        MirCfgNote::MbarInval(b) => format!("(.mbarInval {b})"),
        MirCfgNote::ProxyFenceAsyncShared => ".proxyFenceAsyncShared".to_string(),
        MirCfgNote::TmaCommitGroup => ".tmaCommitGroup".to_string(),
        MirCfgNote::TmaWaitGroupRead(mp) => format!("(.tmaWaitGroupRead {mp})"),
        MirCfgNote::GridDepWait => ".gridDepWait".to_string(),
        MirCfgNote::GridDepTrigger => ".gridDepTrigger".to_string(),
        MirCfgNote::UnverifiedGlobalAccess => ".unverifiedGlobalAccess".to_string(),
        MirCfgNote::TmemRelinquishPermit(cg2) => format!("(.tmemRelinquishPermit {cg2})"),
        MirCfgNote::TmemCommit(b, cg2, mc) => format!("(.tmemCommit {b} {cg2} {mc})"),
        MirCfgNote::TmemLoadWait => ".tmemLoadWait".to_string(),
        MirCfgNote::TmemLoadUse(ld) => format!("(.tmemLoadUse {ld})"),
        MirCfgNote::TmemStore(drains) => format!("(.tmemStore {drains})"),
        MirCfgNote::TmemStoreWait(ids) => {
            if ids.is_empty() {
                ".tmemStoreWait".to_string()
            } else {
                let list = ids
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("(.tmemStoreWait [{list}])")
            }
        }
        MirCfgNote::TmemFenceBeforeSync => ".tmemFenceBeforeSync".to_string(),
        MirCfgNote::TmemFenceAfterSync => ".tmemFenceAfterSync".to_string(),
        MirCfgNote::WarpVoteSync(mv) => format!("(.warpVoteSync {mv})"),
        MirCfgNote::ClusterArrive(is_rel) => format!("(.clusterArrive {is_rel})"),
        MirCfgNote::ClusterWait => ".clusterWait".to_string(),
        MirCfgNote::WarpElect(mv) => format!("(.warpElect {mv})"),
        MirCfgNote::NamedBarrier(b, cnt, al) => format!("(.namedBarrier {b} {cnt} {al})"),
        MirCfgNote::MulticastMask(mv) => format!("(.multicastMask {mv})"),
        MirCfgNote::MbarClusterAddr(b, av) => format!("(.mbarClusterAddr {b} {av})"),
        MirCfgNote::CpAsyncCommitGroup => ".cpAsyncCommitGroup".to_string(),
        MirCfgNote::CpAsyncWaitGroup(mp) => format!("(.cpAsyncWaitGroup {mp})"),
    }
}

/// Format a [`MirRhs`] into its `CudaOxide.Mir.Program.Rhs` Lean constructor.
fn format_mir_rhs(rhs: &MirRhs) -> String {
    match rhs {
        MirRhs::Copy(src) => format!("(.copy {src})"),
        MirRhs::ConstInt(w, val) => format!("(.constInt {w} {val})"),
        MirRhs::ConstBool(b) => format!("(.constBool {b})"),
        MirRhs::Sreg(r) => format!("(.sreg .{r})"),
        MirRhs::Index1D => ".index1D".to_string(),
        MirRhs::Coord2DU32 => ".coord2DU32".to_string(),
        MirRhs::SlicePtr(p) => format!("(.slicePtr {p})"),
        MirRhs::SliceLen(p) => format!("(.sliceLen {p})"),
        MirRhs::SharedBase(s) => format!("(.sharedBase {s})"),
        MirRhs::MapSharedRank(p, r) => format!("(.mapSharedRank {p} {r})"),
        MirRhs::BinOp(op, w, l, r) => format!("(.binOp .{op} {w} {l} {r})"),
        MirRhs::CheckedOvf(op, w, l, r) => format!("(.checkedOvf .{op} {w} {l} {r})"),
        MirRhs::CmpOp(op, l, r) => format!("(.cmpOp .{op} {l} {r})"),
        MirRhs::NotBool(s) => format!("(.notBool {s})"),
        MirRhs::IntCast(dw, s) => format!("(.intCast {dw} {s})"),
        MirRhs::PtrOffset(b, i) => format!("(.ptrOffset {b} {i})"),
        MirRhs::Load(p, None) => format!("(.load {p})"),
        MirRhs::Load(p, Some(nb)) => format!("(.load {p} (some {nb}))"),
        MirRhs::MbarTryWait(b, s, pv, wk) => {
            let wk_str = match wk {
                MirWaitKind::CtaAcquire => ".ctaAcquire",
                MirWaitKind::ClusterAcquire => ".clusterAcquire",
                MirWaitKind::ClusterRelaxed => ".clusterRelaxed",
            };
            format!("(.mbarTryWait {b} {s} {pv} {wk_str})")
        }
        MirRhs::CvtaShared(p) => format!("(.cvtaShared {p})"),
        MirRhs::Tcgen05SmemDesc(a, lbo, sbo, base, mode, swz) => {
            format!("(.tcgen05SmemDesc {a} {lbo} {sbo} {base} {mode} {swz})")
        }
        MirRhs::LoadTmemBase(p, None) => format!("(.loadTmemBase {p})"),
        MirRhs::LoadTmemBase(p, Some(nb)) => format!("(.loadTmemBase {p} 0 (some {nb}))"),
        MirRhs::AtomicOp(is_w, sc, p, id, w) => {
            format!("(.atomicOp {is_w} .{} {p} {id} {w})", sc.lean_name())
        }
        MirRhs::OpaqueUint(id, w) => format!("(.opaqueUint {id} {w})"),
        MirRhs::CtaUint1(id, w, s) => format!("(.ctaUint1 {id} {w} {s})"),
        MirRhs::CtaConst => ".ctaConst".to_string(),
        MirRhs::CtaUnary(s) => format!("(.ctaUnary {s})"),
        MirRhs::CtaBin(l, r) => format!("(.ctaBin {l} {r})"),
        MirRhs::WarpElectPred => ".warpElectPred".to_string(),
        MirRhs::OpaqueVal => ".opaqueVal".to_string(),
    }
}

/// Format a [`ReqExpr`] into its `CudaOxide.Mir.Program.ReqExpr` Lean constructor tree.
fn format_req_expr(expr: &ReqExpr) -> String {
    match expr {
        ReqExpr::Const(v) => format!("(.const {v})"),
        ReqExpr::Scalar(p) => format!("(.scalar {p})"),
        ReqExpr::SliceLen(p) => format!("(.sliceLen {p})"),
        ReqExpr::Add(l, r) => format!("(.add {} {})", format_req_expr(l), format_req_expr(r)),
        ReqExpr::Sub(l, r) => format!("(.sub {} {})", format_req_expr(l), format_req_expr(r)),
        ReqExpr::Mul(l, r) => format!("(.mul {} {})", format_req_expr(l), format_req_expr(r)),
    }
}

/// Format a [`ReqRel`] into a `CudaOxide.Mir.Program.ReqRel` Lean record literal.
fn format_req_rel(rel: &ReqRel) -> String {
    format!(
        "{{ cmp := {}, lhs := {}, rhs := {} }}",
        rel.cmp.lean_ctor(),
        format_req_expr(&rel.lhs),
        format_req_expr(&rel.rhs),
    )
}

/// Render a 1-to-1 [`MirProgramData`] (`CudaOxide.Mir.Program.MirFunc`) and its declarative
/// safety obligations under `mode`.
fn render_mir_program_module(
    spec: &KernelVerificationSpec,
    program: &MirProgramData,
    mode: RenderMode,
) -> Result<String, ExportError> {
    let bx = u64::from(spec.block_size);
    let by = u64::from(spec.block_y);
    let cdx = u64::from(spec.cluster_dim_x);
    let param_strs: Vec<String> = program
        .params
        .iter()
        .map(|pk| match pk {
            MirParamKind::Scalar(w) => format!("(.scalar {w})"),
            MirParamKind::Slice(m) => format!("(.slice {m})"),
            MirParamKind::DisjointSlice => ".disjointSlice".to_string(),
        })
        .collect();
    let req_strs: Vec<String> = spec.requires.iter().map(format_req_rel).collect();
    let shared_strs: Vec<String> = program
        .shared_decls
        .iter()
        .map(|(_, sz, eb)| format!("{{ size := {sz}, elemBytes := {eb} }}"))
        .collect();

    let mut blk_strs = Vec::with_capacity(program.blocks.len());
    for blk in &program.blocks {
        let arg_strs: Vec<String> = blk
            .args
            .iter()
            .map(|&(vid, w)| format!("⟨{vid}, {w}⟩"))
            .collect();
        let stmt_strs: Vec<String> = blk
            .stmts
            .iter()
            .map(|s| match s {
                MirStmt::Assign(dst, rhs) => format!("(.assign {dst} {})", format_mir_rhs(rhs)),
                MirStmt::Store(p, v, false) => format!("(.store {p} {v})"),
                MirStmt::Store(p, v, true) => format!("(.store {p} {v} true)"),
                MirStmt::AtomicStore(sc, p, v) => {
                    format!("(.atomicStore .{} {p} {v})", sc.lean_name())
                }
                MirStmt::AssertCond(aid, c) => format!("(.assertCond {aid} {c})"),
                MirStmt::SyncThreads => ".syncThreads".to_string(),
                MirStmt::ClusterSync(false) => ".clusterSync".to_string(),
                MirStmt::ClusterSync(true) => "(.clusterSync true)".to_string(),
                MirStmt::SyncWarp(mv) => format!("(.syncWarp (some {mv}))"),
                MirStmt::BarrierSlotCheck(p) => format!("(.barrierSlotCheck {p})"),
                MirStmt::TmaCopyS2G(p) => format!("(.tmaCopyS2G {p})"),
                MirStmt::ClusterRankCheck(r) => format!("(.clusterRankCheck {r})"),
                MirStmt::MbarArrive(b, s, is_rel, is_cl) => {
                    format!("(.mbarArrive {b} {s} {is_rel} {is_cl})")
                }
                MirStmt::MbarArriveExpectTx(b, s, tx_v, is_cl) => {
                    format!("(.mbarArriveExpectTx {b} {s} {tx_v} {is_cl})")
                }
                MirStmt::TmaCopyG2S(p, b, s, cg2, mc) => {
                    format!("(.tmaCopyG2S {p} {b} {s} 0 {cg2} {mc})")
                }
                MirStmt::ClcTryCancel(p, b, s, mc) => {
                    format!("(.clcTryCancel {p} {b} {s} {mc})")
                }
                MirStmt::TmemAlloc(p, cols_v, cg2) => {
                    format!("(.tmemAlloc {p} {cols_v} {cg2} false)")
                }
                MirStmt::TmemDealloc(addr_v, cols_v, cg2) => {
                    format!("(.tmemDealloc {addr_v} {cols_v} {cg2})")
                }
                MirStmt::Tcgen05Mma(tv, iv, dvs, cg2) => {
                    let list = dvs
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("(.tcgen05Mma {tv} {iv} [{list}] {cg2})")
                }
                MirStmt::Tcgen05Cp(tv, dv, hl, wc, cg2) => {
                    format!("(.tcgen05Cp {tv} {dv} {hl} {wc} {cg2})")
                }
                MirStmt::Tcgen05Ld(ld, tv, hl, wc) => {
                    format!("(.tcgen05Ld {ld} {tv} {hl} {wc})")
                }
                MirStmt::TmemAccess(tv, hl, wc, wr) => {
                    format!("(.tmemAccess {tv} {hl} {wc} {wr})")
                }
                MirStmt::CfgNote(note) => format!("(.cfgNote {})", format_cfg_note(note)),
            })
            .collect();
        let term_str = match &blk.term {
            MirTerminator::Ret => ".ret".to_string(),
            MirTerminator::Unreachable => ".unreachable".to_string(),
            MirTerminator::Goto(dst, args) => {
                let a = args
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("(.goto {dst} [{a}])")
            }
            MirTerminator::CondBr(c, tb, ta, fb, fa) => {
                let tas = ta
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let fas = fa
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("(.condBr {c} {tb} [{tas}] {fb} [{fas}])")
            }
        };
        blk_strs.push(format!(
            "    {{ args := [{}], isLoopHeader := {}, stmts := [{}], term := {term_str} }}",
            arg_strs.join(", "),
            blk.is_loop_header,
            stmt_strs.join(", "),
        ));
    }

    let rf_shared_line = if program.race_free_shared.is_empty() {
        String::new()
    } else {
        let rfs = program
            .race_free_shared
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("  , raceFreeShared := [{rfs}]\n")
    };

    let need_uniform_barriers =
        spec.uniform_barriers || (program.num_barriers > 0 && !spec.tmem_lifecycle);

    if mode == RenderMode::ControlFlowOnly {
        let mut cf_theorems = vec![
            "theorem mirUni_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false mirFunc cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true :=\n  \
             by mir_refl_rhs\n\n\
             theorem mirWarpUni_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith cfgWarpAllowDiv mirFunc cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true :=\n  \
             by mir_prove_warp_uni mirUni_valid\n\n\
             theorem cfgDerived_eq :\n    \
             CudaOxide.Mir.ControlFlow.deriveControlFlowCfg mirFunc cfgUniConds cfgWarpUniConds = cfgDerived :=\n  \
             by mir_refl_rhs"
                .to_string(),
        ];
        let mut cf_axioms = Vec::new();
        if need_uniform_barriers && spec.tmem_lifecycle {
            cf_theorems.push(
                "theorem cfgBoth_valid :\n    \
                 CudaOxide.Proofs.ControlFlow.checkBothControlFlowWith cfgDerived cfgStateMap = true :=\n  \
                 by mir_refl_rhs\n\n\
                 theorem verify_uniform_barriers :\n    \
                 CudaOxide.Contracts.ControlFlow.UniformBarriers mirFunc := by\n  \
                 exact CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs mirUni_valid mirWarpUni_valid (CudaOxide.Proofs.ControlFlow.checkUniformBarriersWith_of_both cfgBoth_valid) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)\n\n\
                 theorem verify_tmem_lifecycle :\n    \
                 CudaOxide.Contracts.ControlFlow.TmemLifecycleMir mirFunc := by\n  \
                 exact CudaOxide.Proofs.ControlFlow.tmem_lifecycle_mir_of_certs mirUni_valid mirWarpUni_valid (CudaOxide.Proofs.ControlFlow.checkTmemLifecycleWith_of_both cfgBoth_valid) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)"
                    .to_string(),
            );
            cf_axioms.push("#print axioms verify_uniform_barriers".to_string());
            cf_axioms.push("#print axioms verify_tmem_lifecycle".to_string());
        } else if need_uniform_barriers {
            cf_theorems.push(
                "theorem cfgBarriers_valid :\n    \
                 CudaOxide.Proofs.ControlFlow.checkUniformBarriersWith cfgDerived cfgStateMap = true :=\n  \
                 by mir_refl_rhs\n\n\
                 theorem verify_uniform_barriers :\n    \
                 CudaOxide.Contracts.ControlFlow.UniformBarriers mirFunc := by\n  \
                 exact CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs mirUni_valid mirWarpUni_valid cfgBarriers_valid (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)"
                    .to_string(),
            );
            cf_axioms.push("#print axioms verify_uniform_barriers".to_string());
        } else if spec.tmem_lifecycle {
            cf_theorems.push(
                "theorem cfgTmem_valid :\n    \
                 CudaOxide.Proofs.ControlFlow.checkTmemLifecycleWith cfgDerived cfgStateMap = true :=\n  \
                 by mir_refl_rhs\n\n\
                 theorem verify_tmem_lifecycle :\n    \
                 CudaOxide.Contracts.ControlFlow.TmemLifecycleMir mirFunc := by\n  \
                 exact CudaOxide.Proofs.ControlFlow.tmem_lifecycle_mir_of_certs mirUni_valid mirWarpUni_valid cfgTmem_valid (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)"
                    .to_string(),
            );
            cf_axioms.push("#print axioms verify_tmem_lifecycle".to_string());
        }
        return Ok(format!(
            "-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
             -- SPDX-License-Identifier: Apache-2.0\n\
             import CudaOxide\n\n\
             set_option maxRecDepth 65536\n\
             set_option maxHeartbeats 20000000\n\n\
             namespace CudaOxide.Generated\n\
             open CudaOxide.Proofs.Program\n\
             open CudaOxide.Proofs.ControlFlow\n\n\
             def mirFunc : CudaOxide.Mir.Program.MirFunc :=\n  \
             {{ domain := {}\n  \
             , blockDimX := {bx}\n  \
             , blockDimY := {by}\n  \
             , clusterDimX := {cdx}\n  \
             , u32Coords := {}\n  \
             , params := [{}]\n  \
             , requires := [{}]\n  \
             , sharedDecls := [{}]\n  \
             , numBarriers := {}\n\
             {rf_shared_line}  , blocks := [\n{}\n    ]\n  }}\n\n\
             cfg_def_mir_control_flow mirFunc\n\n\
             {}\n\n\
             {}\n\n\
             end CudaOxide.Generated\n",
            spec.domain,
            spec.u32_coordinates,
            param_strs.join(", "),
            req_strs.join(", "),
            shared_strs.join(", "),
            program.num_barriers,
            blk_strs.join(",\n"),
            cf_theorems.join("\n\n"),
            cf_axioms.join("\n"),
        ));
    }

    let include_cf = mode == RenderMode::Full;
    let need_cfg = include_cf && (need_uniform_barriers || spec.tmem_lifecycle);
    let cfg_section = if need_cfg {
        "cfg_def_mir_control_flow mirFunc\n\n"
    } else {
        ""
    };

    let mut theorems = vec![
        "mir_def_sym_table mirFunc\n\n\
         theorem mirFunc_valid :\n    \
         CudaOxide.Proofs.Program.validSymFunc mirFunc symTable = true :=\n  \
         by first | exact mirValidWitness | mir_refl_rhs\n\n\
         theorem mirAllEvents_eq :\n    \
         CudaOxide.Proofs.Program.collectSymAllEventsWith mirFunc symSummary symTable = (symMemEvents, symAssertEvents, symTmemEvents) :=\n  \
         by mir_refl_rhs\n\n\
         theorem mirEvents_eq :\n    \
         CudaOxide.Proofs.Program.collectSymMemEvents mirFunc symTable = symMemEvents :=\n  \
         CudaOxide.Proofs.Program.collectSymMemEvents_of_all mirSummary_eq mirAllEvents_eq"
            .to_string(),
    ];
    if !program.candidate_asserts.is_empty() {
        theorems.push(
            "theorem mirAsserts_eq :\n    \
             CudaOxide.Proofs.Program.collectSymAssertEvents mirFunc symTable = symAssertEvents :=\n  \
             CudaOxide.Proofs.Program.collectSymAssertEvents_of_all mirSummary_eq mirAllEvents_eq"
                .to_string(),
        );
    }
    if spec.tmem_lifecycle {
        theorems.push(
            "theorem mirTmem_eq :\n    \
             CudaOxide.Proofs.Program.collectSymTmemEvents mirFunc symTable = symTmemEvents :=\n  \
             CudaOxide.Proofs.Program.collectSymTmemEvents_of_all mirSummary_eq mirAllEvents_eq"
                .to_string(),
        );
    }
    if program.has_cluster_rank_checks {
        theorems.push(
            "theorem mirRanks_eq :\n    \
             CudaOxide.Proofs.Program.collectSymRankEvents mirFunc symTable = symRankEvents :=\n  \
             by mir_refl_rhs"
                .to_string(),
        );
    }
    let mut axiom_prints = vec!["#print axioms mirFunc_valid".to_string()];

    for &p in &spec.no_oob_idx {
        let thm = format!("verify_no_oob_idx_param{p}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirNoOobGlobal mirFunc {p} := by\n  \
             apply vcNoOobGlobal_of_table mirFunc_valid mirEvents_eq (by mir_bind_events)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    for &p in &spec.disjoint_writes {
        let thm = format!("verify_disjoint_writes_param{p}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirDisjointWrites mirFunc {p} := by\n  \
             apply vcDisjointWrites_of_table mirFunc_valid mirEvents_eq (by mir_bind_pairs)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    for &p in &spec.no_global_race {
        let thm = format!("verify_no_data_race_param{p}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirNoGlobalRace mirFunc {p} := by\n  \
             apply vcNoGlobalRace_of_table mirFunc_valid mirEvents_eq (by mir_bind_pairs)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    for &p in &spec.writes_all_elems {
        let thm = format!("verify_writes_all_elems_param{p}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirWritesAllElems mirFunc {p} := by\n  \
             apply vcWritesAllElems rfl (by mir_bind_writes)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    for &sid in &spec.no_oob_shared {
        let thm = format!("verify_no_oob_idx_shared{sid}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirNoOobShared mirFunc {sid} := by\n  \
             apply vcNoOobShared_of_table mirFunc_valid mirEvents_eq (by mir_bind_nat) (by mir_bind_events)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    if need_cfg {
        theorems.push(
            "theorem mirUni_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false mirFunc cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true :=\n  \
             by mir_refl_rhs\n\n\
             theorem mirWarpUni_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith cfgWarpAllowDiv mirFunc cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true :=\n  \
             by mir_prove_warp_uni mirUni_valid\n\n\
             theorem cfgDerived_eq :\n    \
             CudaOxide.Mir.ControlFlow.deriveControlFlowCfg mirFunc cfgUniConds cfgWarpUniConds = cfgDerived :=\n  \
             by mir_refl_rhs"
                .to_string(),
        );
    }
    if include_cf && need_uniform_barriers {
        theorems.push(
            "theorem cfgBarriers_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkUniformBarriersWith cfgDerived cfgStateMap = true :=\n  \
             by mir_refl_rhs\n\n\
             theorem verify_uniform_barriers :\n    \
             CudaOxide.Contracts.ControlFlow.UniformBarriers mirFunc := by\n  \
             exact CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs mirUni_valid mirWarpUni_valid cfgBarriers_valid (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)"
                .to_string(),
        );
        axiom_prints.push("#print axioms verify_uniform_barriers".to_string());
    }
    for &sid in &spec.no_data_race {
        let thm = format!("verify_no_data_race_shared{sid}");
        let (hdr, arg) = if include_cf {
            ("", "verify_uniform_barriers")
        } else {
            (
                " (hunif : CudaOxide.Contracts.ControlFlow.UniformBarriers mirFunc)",
                "hunif",
            )
        };
        theorems.push(format!(
            "theorem {thm}{hdr} :\n    \
             CudaOxide.Contracts.Program.MirNoSharedRace mirFunc {sid} := by\n  \
             apply vcNoSharedRace_of_table {arg} mirFunc_valid mirEvents_eq (by mir_bind_shared_pairs)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }
    if spec.tmem_lifecycle {
        theorems.push(
            "theorem verify_no_oob_tmem :\n    \
             CudaOxide.Contracts.Program.MirNoOobTmem mirFunc := by\n  \
             apply vcNoOobTmem_of_table mirFunc_valid mirTmem_eq (by mir_bind_tmem)\n  \
             mir_vc mirFunc"
                .to_string(),
        );
        axiom_prints.push("#print axioms verify_no_oob_tmem".to_string());
    }
    if spec.tmem_lifecycle && include_cf {
        theorems.push(
            "theorem cfgTmem_valid :\n    \
             CudaOxide.Proofs.ControlFlow.checkTmemLifecycleWith cfgDerived cfgStateMap = true :=\n  \
             by mir_refl_rhs\n\n\
             theorem verify_tmem_lifecycle :\n    \
             CudaOxide.Contracts.ControlFlow.TmemLifecycleMir mirFunc := by\n  \
             exact CudaOxide.Proofs.ControlFlow.tmem_lifecycle_mir_of_certs mirUni_valid mirWarpUni_valid cfgTmem_valid (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)"
                .to_string(),
        );
        axiom_prints.push("#print axioms verify_tmem_lifecycle".to_string());
    }
    if program.has_cluster_rank_checks {
        theorems.push(
            "theorem verify_no_oob_cluster_rank :\n    \
             CudaOxide.Contracts.Program.MirNoOobClusterRank mirFunc := by\n  \
             apply vcNoOobClusterRank_of_table mirFunc_valid mirRanks_eq (by mir_bind_ranks)\n  \
             mir_vc mirFunc"
                .to_string(),
        );
        axiom_prints.push("#print axioms verify_no_oob_cluster_rank".to_string());
    }
    for &(aid, _) in &program.candidate_asserts {
        let thm = format!("verify_assert_redundant_{aid}");
        theorems.push(format!(
            "theorem {thm} :\n    \
             CudaOxide.Contracts.Program.MirAssertRedundant mirFunc {aid} := by\n  \
             apply vcAssertRedundant_of_table mirFunc_valid mirAsserts_eq (by mir_bind_asserts)\n  \
             mir_vc mirFunc"
        ));
        axiom_prints.push(format!("#print axioms {thm}"));
    }

    Ok(format!(
        "-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n\
         -- SPDX-License-Identifier: Apache-2.0\n\
         -- Generated line by line from PostMem2Reg dialect-mir (`CudaOxide.Mir.Program.MirFunc`).\n\
         import CudaOxide\n\n\
         set_option linter.unusedSimpArgs false\n\
         set_option maxRecDepth 65536\n\
         set_option maxHeartbeats 20000000\n\n\
         namespace CudaOxide.Generated\n\
         open CudaOxide.Proofs.Program\n\
         open CudaOxide.Proofs.ControlFlow\n\n\
         def mirFunc : CudaOxide.Mir.Program.MirFunc :=\n  \
         {{ domain := {}\n  \
         , blockDimX := {bx}\n  \
         , blockDimY := {by}\n  \
         , clusterDimX := {cdx}\n  \
         , u32Coords := {}\n  \
         , params := [{}]\n  \
         , requires := [{}]\n  \
         , sharedDecls := [{}]\n  \
         , numBarriers := {}\n\
         {rf_shared_line}  , blocks := [\n{}\n    ]\n  }}\n\n\
         {cfg_section}{}\n\n\
         {}\n\n\
         end CudaOxide.Generated\n",
        spec.domain,
        spec.u32_coordinates,
        param_strs.join(", "),
        req_strs.join(", "),
        shared_strs.join(", "),
        program.num_barriers,
        blk_strs.join(",\n"),
        theorems.join("\n\n"),
        axiom_prints.join("\n"),
    ))
}
