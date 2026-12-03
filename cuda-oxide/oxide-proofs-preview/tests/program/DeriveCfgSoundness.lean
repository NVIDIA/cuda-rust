/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide

/-!
Soundness proofs and regression tests for Lean-side CFG derivation (`CudaOxide.Mir.DeriveCfg`):
1. Formal soundness of `IdxExpr.exclusiveUpperBound` (including `.clusterCtaidX` and `.bitXor`)
   and `nextPow2Gt64`.
2. Exact lossless uniform branch-correlation keys (`UniBranchKey` / `UniGuardKey`):
   rejects Tier-2 local scratch reuse, `% 65536` constant collisions, `% 4096` varId collisions,
   narrowing `intCast` aliasing, and reassigned entry arguments while accepting canonical
   equivalent comparisons (`beta != 0`, `0 != beta`, `!(beta == 0)`, widened `(beta as u64) != 0`)
   and shared outer acyclic uniform splits.
3. Sound width truncation, shift-amount masking (`sh % max 1 w`), `[min, max]` range tracking
   (using lower bounds on both `.multicastMask` and `.mbarArriveExpectTx`), cluster-only evaluation
   on `maxPeerFanIn` and `.multicastMask`, and global-map immutability (no stale `gC`/`gR`/`gPO`/`gCE`
   on reassigned `BlockArg`s or `entryArgSet ∩ nonEntryArgs`), while preserving valid
   `1u16 << cluster_ctaidX`, `cluster_ctaidX ^ 1`, and non-zero phi-joined masks / tx counts.
-/
namespace DeriveCfgSoundnessTests

open CudaOxide.Mir.Program CudaOxide.Mir.ControlFlow
open CudaOxide.Contracts.Program CudaOxide.Contracts.ControlFlow
open CudaOxide.Proofs.ControlFlow

private def checkDerivedBarriers (f : MirFunc) (uni : List Nat := []) : Bool :=
  let cfg := deriveControlFlowCfg f uni []
  let sm := CudaOxide.Proofs.ControlFlow.inferStateMap cfg
  CudaOxide.Proofs.ControlFlow.checkUniformBarriersWith cfg sm

private def mkWarpProdCons (params : List ParamKind) (entryArgs : List BlockArg)
    (prodStmts : List Stmt) (prodCond : Nat)
    (consStmts : List Stmt) (consCond : Nat) : MirFunc :=
  { domain := 1, blockDimX := 64, blockDimY := 1, numBarriers := 1
  , params := params
  , blocks := [
      { args := entryArgs
      , stmts := [.assign 2 (.sreg .tidX), .assign 3 (.constInt 32 0),
                  .assign 4 (.cmpOp .eq 2 3)]
      , term := .condBr 4 1 [] 2 [] },
      { stmts := [.assign 5 (.constInt 32 1), .cfgNote (.mbarInit 0 5)]
      , term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 6 (.constInt 32 32), .assign 7 (.binOp .div 32 2 6),
                  .assign 8 (.cmpOp .eq 7 3)]
      , term := .condBr 8 3 [] 5 [] },
      { stmts := prodStmts
      , term := .condBr prodCond 4 [] 10 [] },
      { stmts := [.assign 10 (.constInt 32 32), .assign 11 (.binOp .rem 32 2 10),
                  .assign 12 (.cmpOp .eq 11 3)]
      , term := .condBr 12 9 [] 10 [] },
      { stmts := [.assign 15 (.cmpOp .eq 7 5)]
      , term := .condBr 15 6 [] 10 [] },
      { stmts := consStmts
      , term := .condBr consCond 7 [] 10 [] },
      { stmts := [.assign 14 (.mbarTryWait 0 3 3 .ctaAcquire)]
      , term := .condBr 14 8 [] 7 [] },
      { stmts := [], term := .goto 10 [] },
      { stmts := [.mbarArrive 0 3 true false], term := .goto 10 [] },
      { stmts := [], term := .ret }
    ] }

-- Negative regression 1a: Tier-2 local scratch reuse (same operand & condition varId)
private def bugTier2Collision :=
  mkWarpProdCons [.scalar 32, .scalar 32] [⟨0, 0⟩, ⟨1, 0⟩]
    [.assign 50 (.binOp .add 32 0 5), .assign 51 (.cmpOp .eq 50 3)] 51
    [.assign 13 (.constInt 32 2), .assign 50 (.binOp .add 32 1 13), .assign 51 (.cmpOp .eq 50 3)] 51

theorem tier2Collision_rejected : checkDerivedBarriers bugTier2Collision [51] = false := rfl

-- Negative regression 1a2: Tier-2 local scratch operand reuse with distinct condition varIds
private def bugTier2OperandReuse :=
  mkWarpProdCons [.scalar 32, .scalar 32] [⟨0, 0⟩, ⟨1, 0⟩]
    [.assign 50 (.binOp .add 32 0 5), .assign 51 (.cmpOp .eq 50 3)] 51
    [.assign 13 (.constInt 32 2), .assign 50 (.binOp .add 32 1 13), .assign 52 (.cmpOp .eq 50 3)] 52

theorem tier2OperandReuse_rejected : checkDerivedBarriers bugTier2OperandReuse [51, 52] = false := rfl

-- Negative regression 1b: mod-65536 constant collision (`beta == 0` vs `beta == 65536`)
private def bugMod65536 :=
  mkWarpProdCons [.scalar 32] [⟨0, 0⟩]
    [.assign 20 (.cmpOp .eq 0 3)] 20
    [.assign 21 (.constInt 32 65536), .assign 22 (.cmpOp .eq 0 21)] 22

theorem mod65536_rejected : checkDerivedBarriers bugMod65536 [20, 22] = false := rfl

-- Negative regression 1c: narrowing `intCast` aliasing (`(beta as u8) != 0` vs `beta != 0`)
private def bugNarrowCast :=
  mkWarpProdCons [.scalar 32] [⟨0, 0⟩]
    [.assign 19 (.intCast 8 0), .assign 20 (.cmpOp .ne 19 3)] 20
    [.assign 22 (.cmpOp .ne 0 3)] 22

theorem narrowCast_rejected : checkDerivedBarriers bugNarrowCast [20, 22] = false := rfl

-- Negative regression 1d: mod-4096 varId collision (`param 0 == 0` vs `param 4096 == 0`)
private def bugMod4096 :=
  mkWarpProdCons [.scalar 32, .scalar 32] [⟨0, 0⟩, ⟨4096, 0⟩]
    [.assign 20 (.cmpOp .eq 0 3)] 20
    [.assign 22 (.cmpOp .eq 4096 3)] 22

theorem mod4096_rejected : checkDerivedBarriers bugMod4096 [20, 22] = false := rfl

-- Negative regression 1e: reassigned entry parameter must not be treated as globally immutable
private def bugReassignedEntryArg :=
  mkWarpProdCons [.scalar 32] [⟨0, 0⟩]
    [.assign 20 (.cmpOp .ne 0 3)] 20
    [.assign 0 (.binOp .add 32 0 5), .assign 22 (.cmpOp .ne 0 3)] 22

theorem reassignedEntryArg_rejected : checkDerivedBarriers bugReassignedEntryArg [20, 22] = false := rfl

-- Positive regression 1: canonical equivalent predicates (`0 != (beta as u64)` vs `!(beta == 0)`)
private def posCanonicalUniform :=
  mkWarpProdCons [.scalar 32] [⟨0, 0⟩]
    [.assign 19 (.intCast 64 0), .assign 18 (.constInt 64 0), .assign 20 (.cmpOp .ne 18 19)] 20
    [.assign 21 (.cmpOp .eq 0 3), .assign 22 (.notBool 21)] 22

theorem canonicalUniform_accepted : checkDerivedBarriers posCanonicalUniform [20, 22] = true := rfl

-- Positive regression 2: shared outer acyclic opaque uniform split dominating both producer & consumer
private def posSharedOuterOpaqueUniform : MirFunc :=
  { domain := 1, blockDimX := 64, blockDimY := 1, numBarriers := 1
  , params := [.scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩]
      , stmts := [.assign 2 (.sreg .tidX), .assign 3 (.constInt 32 0),
                  .assign 4 (.cmpOp .eq 2 3)]
      , term := .condBr 4 1 [] 2 [] },
      { stmts := [.assign 5 (.constInt 32 1), .cfgNote (.mbarInit 0 5)]
      , term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 50 (.binOp .add 32 0 5), .assign 50 (.binOp .add 32 50 5),
                  .assign 51 (.cmpOp .ne 50 3), .assign 51 (.copy 51)]
      , term := .condBr 51 3 [] 9 [] },
      { stmts := [.assign 6 (.constInt 32 32), .assign 7 (.binOp .div 32 2 6),
                  .assign 8 (.cmpOp .eq 7 3)]
      , term := .condBr 8 4 [] 5 [] },
      { stmts := [.assign 10 (.constInt 32 32), .assign 11 (.binOp .rem 32 2 10),
                  .assign 12 (.cmpOp .eq 11 3)]
      , term := .condBr 12 8 [] 9 [] },
      { stmts := [.assign 15 (.cmpOp .eq 7 5)]
      , term := .condBr 15 6 [] 9 [] },
      { stmts := [.assign 14 (.mbarTryWait 0 3 3 .ctaAcquire)]
      , term := .condBr 14 7 [] 6 [] },
      { stmts := [], term := .goto 9 [] },
      { stmts := [.mbarArrive 0 3 true false], term := .goto 9 [] },
      { stmts := [], term := .ret }
    ] }

theorem sharedOuterOpaqueUniform_accepted : checkDerivedBarriers posSharedOuterOpaqueUniform [51] = true := rfl

-- Negative regression 2a: `hasClusterRank` `intCast` truncation bypass on `maxPeerFanIn`
private def bugClusterFanInTrunc : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.constInt 32 255),
                  .assign 6 (.binOp .add 32 4 5),
                  .assign 7 (.intCast 8 6),
                  .assign 8 (.constInt 8 255),
                  .assign 9 (.binOp .div 8 7 8),
                  .assign 10 (.mapSharedRank 1 9),
                  .cfgNote (.mbarClusterAddr 0 10),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

theorem clusterFanInTrunc_rejected : checkDerivedBarriers bugClusterFanInTrunc [] = false := rfl

-- Negative regression 2b: direct `binOp .add 8` wraparound on `cluster_ctaidX`
private def bugBinOpAdd8Wrap : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.constInt 8 255),
                  .assign 6 (.binOp .add 8 4 5),
                  .assign 7 (.binOp .div 8 6 5),
                  .assign 8 (.mapSharedRank 1 7),
                  .cfgNote (.mbarClusterAddr 0 8),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

theorem binOpAdd8Wrap_rejected : checkDerivedBarriers bugBinOpAdd8Wrap [] = false := rfl

-- Negative regression 2c/2d: `shr`/`shl` shift masking `sh % max 1 w` on `u8` cluster rank
private def bugShrModWidth : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.intCast 8 4),
                  .assign 6 (.constInt 8 8),
                  .assign 7 (.binOp .shr 8 5 6),
                  .assign 8 (.mapSharedRank 1 7),
                  .cfgNote (.mbarClusterAddr 0 8),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

private def bugShlModWidth : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 64), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.intCast 8 4),
                  .assign 6 (.constInt 8 8),
                  .assign 7 (.binOp .shl 8 5 6),
                  .assign 8 (.mapSharedRank 1 7),
                  .cfgNote (.mbarClusterAddr 0 8),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

theorem shrModWidth_rejected : checkDerivedBarriers bugShrModWidth [] = false := rfl
theorem shlModWidth_rejected : checkDerivedBarriers bugShlModWidth [] = false := rfl

-- Negative regressions 3a-3f: multicast mask lower bound (`> 0`), thread independence, & range wraparound
private def bugMulticastTruncZero : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .assign 1 (.constInt 32 255),
                  .assign 2 (.binOp .add 32 0 1),
                  .assign 3 (.intCast 8 2),
                  .assign 4 (.constInt 8 128),
                  .assign 5 (.binOp .div 8 3 4),
                  .cfgNote (.multicastMask 5),
                  .clusterSync false]
      , term := .ret }
    ] }

private def bugMulticastBareRank : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .cfgNote (.multicastMask 0),
                  .clusterSync false]
      , term := .ret }
    ] }

private def bugMulticastTidX : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX),
                  .assign 1 (.constInt 32 1),
                  .assign 2 (.binOp .add 32 0 1),
                  .cfgNote (.multicastMask 2),
                  .clusterSync false]
      , term := .ret }
    ] }

private def bugMulticastPhiZero : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := [.scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩]
      , stmts := [.assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 16 0)], term := .goto 3 [3] },
      { stmts := [.assign 4 (.constInt 16 3)], term := .goto 3 [4] },
      { args := [⟨5, 0⟩]
      , stmts := [.cfgNote (.multicastMask 5), .clusterSync false]
      , term := .ret }
    ] }

private def bugRangeShlWrap : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .assign 1 (.intCast 8 0),
                  .assign 2 (.constInt 8 129),
                  .assign 3 (.binOp .shl 8 2 1),
                  .cfgNote (.multicastMask 3),
                  .clusterSync false]
      , term := .ret }
    ] }

private def bugRangeBitOrCap : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 16, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .assign 1 (.constInt 32 65536),
                  .assign 2 (.binOp .bitOr 32 0 1),
                  .cfgNote (.multicastMask 2),
                  .clusterSync false]
      , term := .ret }
    ] }

theorem multicastTruncZero_rejected : checkDerivedBarriers bugMulticastTruncZero [] = false := rfl
theorem multicastBareRank_rejected : checkDerivedBarriers bugMulticastBareRank [] = false := rfl
theorem multicastTidX_rejected : checkDerivedBarriers bugMulticastTidX [] = false := rfl
theorem multicastPhiZero_rejected : checkDerivedBarriers bugMulticastPhiZero [2] = false := rfl
theorem rangeShlWrap_rejected : checkDerivedBarriers bugRangeShlWrap [] = false := rfl
theorem rangeBitOrCap_rejected : checkDerivedBarriers bugRangeBitOrCap [] = false := rfl

-- Positive regressions 3-5: valid `1u16 << cluster_ctaidX`, non-zero phi mask, and `cluster_ctaidX ^ 1`
private def posSelfMaskShift : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .clusterCtaidX),
                  .assign 1 (.constInt 16 1),
                  .assign 2 (.intCast 16 0),
                  .assign 3 (.binOp .shl 16 1 2),
                  .cfgNote (.multicastMask 3),
                  .clusterSync false]
      , term := .ret }
    ] }

private def posMulticastPhiNonzero : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := [.scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩]
      , stmts := [.assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 16 1)], term := .goto 3 [3] },
      { stmts := [.assign 4 (.constInt 16 3)], term := .goto 3 [4] },
      { args := [⟨5, 0⟩]
      , stmts := [.cfgNote (.multicastMask 5), .clusterSync false]
      , term := .ret }
    ] }

private def posClusterPeerXor : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 0 (.sreg .tidX), .assign 1 (.constInt 32 0), .assign 2 (.cmpOp .eq 0 1)]
      , term := .condBr 2 1 [] 2 [] },
      { stmts := [.assign 3 (.constInt 32 32), .cfgNote (.mbarInit 0 3)]
      , term := .goto 2 [] },
      { stmts := [.clusterSync false,
                  .assign 4 (.sreg .clusterCtaidX),
                  .assign 5 (.constInt 32 1),
                  .assign 6 (.binOp .bitXor 32 4 5),
                  .assign 7 (.mapSharedRank 1 6),
                  .cfgNote (.mbarClusterAddr 0 7),
                  .mbarArrive 0 1 true true,
                  .clusterSync false]
      , term := .ret }
    ] }

theorem selfMaskShift_accepted : checkDerivedBarriers posSelfMaskShift [] = true := rfl
theorem multicastPhiNonzero_accepted : checkDerivedBarriers posMulticastPhiNonzero [2] = true := rfl
theorem clusterPeerXor_accepted : checkDerivedBarriers posClusterPeerXor [] = true := rfl

-- Negative regressions 5a-5c & positive witness 6: `mbarArriveExpectTx` uses lower bound (`Prod.fst`)
private def mkExpectTxPhi (txA txB : Nat) : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, numBarriers := 1, params := [.scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩]
      , stmts := [.assign 1 (.sreg .tidX), .assign 2 (.constInt 32 0), .assign 3 (.cmpOp .eq 1 2)]
      , term := .condBr 3 1 [] 2 [] },
      { stmts := [.assign 4 (.constInt 32 1), .cfgNote (.mbarInit 0 4)], term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads, .assign 5 (.cmpOp .eq 0 2)]
      , term := .condBr 5 3 [] 4 [] },
      { stmts := [.assign 6 (.constInt 32 txA)], term := .goto 5 [6] },
      { stmts := [.assign 7 (.constInt 32 txB)], term := .goto 5 [7] },
      { args := [⟨8, 0⟩], stmts := [], term := .condBr 3 6 [] 7 [] },
      { stmts := [.mbarArriveExpectTx 0 2 8 false], term := .goto 7 [] },
      { stmts := [.syncThreads], term := .ret }
    ] }

private def bugExpectTxPhiZero : MirFunc := mkExpectTxPhi 0 128
private def posExpectTxPhiNonzero : MirFunc := mkExpectTxPhi 128 256

private def bugExpectTxClusterRank : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 1 (.sreg .tidX), .assign 2 (.constInt 32 0), .assign 3 (.cmpOp .eq 1 2)]
      , term := .condBr 3 1 [] 2 [] },
      { stmts := [.assign 4 (.constInt 32 1), .cfgNote (.mbarInit 0 4)], term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads, .assign 5 (.sreg .clusterCtaidX)]
      , term := .condBr 3 3 [] 4 [] },
      { stmts := [.mbarArriveExpectTx 0 2 5 false], term := .goto 4 [] },
      { stmts := [.syncThreads], term := .ret }
    ] }

private def bugExpectTxShlWrap : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 1 (.sreg .tidX), .assign 2 (.constInt 32 0), .assign 3 (.cmpOp .eq 1 2)]
      , term := .condBr 3 1 [] 2 [] },
      { stmts := [.assign 4 (.constInt 32 1), .cfgNote (.mbarInit 0 4)], term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 5 (.sreg .clusterCtaidX), .assign 6 (.intCast 8 5),
                  .assign 7 (.constInt 8 128), .assign 8 (.binOp .shl 8 7 6)]
      , term := .condBr 3 3 [] 4 [] },
      { stmts := [.mbarArriveExpectTx 0 2 8 false], term := .goto 4 [] },
      { stmts := [.syncThreads], term := .ret }
    ] }

theorem expectTxPhiZero_rejected : checkDerivedBarriers bugExpectTxPhiZero [5] = false := rfl
theorem expectTxClusterRank_rejected : checkDerivedBarriers bugExpectTxClusterRank [] = false := rfl
theorem expectTxShlWrap_rejected : checkDerivedBarriers bugExpectTxShlWrap [] = false := rfl
theorem expectTxPhiNonzero_accepted : checkDerivedBarriers posExpectTxPhiNonzero [5] = true := rfl

-- Negative regressions 6a-6e: no stale global `gC`/`gR`/`gPO`/`gCE` on reassigned `BlockArg`s or `entryArgSet ∩ nonEntryArgs`
private def bugReassignedBlockArgUkIntra : MirFunc :=
  { domain := 1, blockDimX := 64, blockDimY := 1, numBarriers := 1, params := [.scalar 32, .scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩, ⟨1, 0⟩]
      , stmts := [.assign 2 (.sreg .tidX), .assign 3 (.constInt 32 0), .assign 4 (.cmpOp .eq 2 3)]
      , term := .condBr 4 1 [] 2 [] },
      { stmts := [.assign 5 (.constInt 32 1), .cfgNote (.mbarInit 0 5)], term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 6 (.constInt 32 32), .assign 7 (.binOp .div 32 2 6), .assign 8 (.cmpOp .eq 7 3)]
      , term := .condBr 8 3 [] 5 [] },
      { stmts := [.assign 20 (.cmpOp .eq 0 3)], term := .condBr 20 4 [] 10 [] },
      { stmts := [.assign 10 (.constInt 32 32), .assign 11 (.binOp .rem 32 2 10), .assign 12 (.cmpOp .eq 11 3)]
      , term := .condBr 12 9 [] 10 [] },
      { stmts := [.assign 15 (.cmpOp .eq 7 5)], term := .condBr 15 6 [3] 10 [] },
      { args := [⟨50, 0⟩]
      , stmts := [.assign 13 (.constInt 32 2), .assign 50 (.binOp .add 32 1 13), .assign 22 (.cmpOp .eq 0 50)]
      , term := .condBr 22 7 [] 10 [] },
      { stmts := [.assign 14 (.mbarTryWait 0 3 3 .ctaAcquire)], term := .condBr 14 8 [] 7 [] },
      { stmts := [], term := .goto 10 [] },
      { stmts := [.mbarArrive 0 3 true false], term := .goto 10 [] },
      { stmts := [], term := .ret }
    ] }

private def bugReassignedBlockArgUkInter : MirFunc :=
  { domain := 1, blockDimX := 64, blockDimY := 1, numBarriers := 1, params := [.scalar 32, .scalar 32]
  , blocks := [
      { args := [⟨0, 0⟩, ⟨1, 0⟩]
      , stmts := [.assign 2 (.sreg .tidX), .assign 3 (.constInt 32 0), .assign 4 (.cmpOp .eq 2 3)]
      , term := .condBr 4 1 [] 2 [] },
      { stmts := [.assign 5 (.constInt 32 1), .cfgNote (.mbarInit 0 5)], term := .goto 2 [] },
      { stmts := [.cfgNote .proxyFenceAsyncShared, .syncThreads,
                  .assign 6 (.constInt 32 32), .assign 7 (.binOp .div 32 2 6), .assign 8 (.cmpOp .eq 7 3)]
      , term := .condBr 8 3 [] 5 [] },
      { stmts := [.assign 20 (.cmpOp .eq 0 3)], term := .condBr 20 4 [] 11 [] },
      { stmts := [.assign 10 (.constInt 32 32), .assign 11 (.binOp .rem 32 2 10), .assign 12 (.cmpOp .eq 11 3)]
      , term := .condBr 12 10 [] 11 [] },
      { stmts := [.assign 15 (.cmpOp .eq 7 5)], term := .condBr 15 6 [3] 11 [] },
      { args := [⟨50, 0⟩]
      , stmts := [.assign 13 (.constInt 32 2), .assign 50 (.binOp .add 32 1 13)]
      , term := .goto 7 [] },
      { stmts := [.assign 22 (.cmpOp .eq 0 50)], term := .condBr 22 8 [] 11 [] },
      { stmts := [.assign 14 (.mbarTryWait 0 3 3 .ctaAcquire)], term := .condBr 14 9 [] 8 [] },
      { stmts := [], term := .goto 11 [] },
      { stmts := [.mbarArrive 0 3 true false], term := .goto 11 [] },
      { stmts := [], term := .ret }
    ] }

private def bugReassignedBlockArgMulticast : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := []
  , blocks := [
      { stmts := [.assign 1 (.constInt 16 1)], term := .goto 1 [1] },
      { args := [⟨5, 0⟩]
      , stmts := [.assign 5 (.opaqueUint 0 16), .cfgNote (.multicastMask 5), .clusterSync false]
      , term := .ret }
    ] }

private def bugEntryNonEntryArgCollision : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, clusterDimX := 2, numBarriers := 1, params := [.scalar 16]
  , blocks := [
      { args := [⟨0, 0⟩]
      , stmts := [.cfgNote (.multicastMask 0), .assign 1 (.constInt 16 1)]
      , term := .goto 1 [1] },
      { args := [⟨0, 0⟩]
      , stmts := [.clusterSync false]
      , term := .ret }
    ] }

private def bugReassignedBlockArgSyncWarp : MirFunc :=
  { domain := 1, blockDimX := 32, blockDimY := 1, numBarriers := 0, params := []
  , blocks := [
      { stmts := [.assign 1 (.constInt 32 4294967295)], term := .goto 1 [1] },
      { args := [⟨5, 0⟩]
      , stmts := [.assign 5 (.opaqueUint 0 32), .syncWarp (some 5)]
      , term := .ret }
    ] }

theorem reassignedBlockArgUkIntra_rejected : checkDerivedBarriers bugReassignedBlockArgUkIntra [20, 22] = false := rfl
theorem reassignedBlockArgUkInter_rejected : checkDerivedBarriers bugReassignedBlockArgUkInter [20, 22] = false := rfl
theorem reassignedBlockArgMulticast_rejected : checkDerivedBarriers bugReassignedBlockArgMulticast [] = false := rfl
theorem entryNonEntryArgCollision_rejected : checkDerivedBarriers bugEntryNonEntryArgCollision [] = false := rfl
theorem reassignedBlockArgSyncWarp_rejected : checkDerivedBarriers bugReassignedBlockArgSyncWarp [] = false := rfl

#print axioms nextPow2Gt64_sound
#print axioms idxExpr_eval_lt_exclusiveUpperBound
#print axioms uniBranchKey_negate_involutive
#print axioms tier2Collision_rejected
#print axioms tier2OperandReuse_rejected
#print axioms mod65536_rejected
#print axioms narrowCast_rejected
#print axioms mod4096_rejected
#print axioms reassignedEntryArg_rejected
#print axioms canonicalUniform_accepted
#print axioms sharedOuterOpaqueUniform_accepted
#print axioms clusterFanInTrunc_rejected
#print axioms binOpAdd8Wrap_rejected
#print axioms shrModWidth_rejected
#print axioms shlModWidth_rejected
#print axioms multicastTruncZero_rejected
#print axioms multicastBareRank_rejected
#print axioms multicastTidX_rejected
#print axioms multicastPhiZero_rejected
#print axioms rangeShlWrap_rejected
#print axioms rangeBitOrCap_rejected
#print axioms selfMaskShift_accepted
#print axioms multicastPhiNonzero_accepted
#print axioms clusterPeerXor_accepted
#print axioms expectTxPhiZero_rejected
#print axioms expectTxClusterRank_rejected
#print axioms expectTxShlWrap_rejected
#print axioms expectTxPhiNonzero_accepted
#print axioms reassignedBlockArgUkIntra_rejected
#print axioms reassignedBlockArgUkInter_rejected
#print axioms reassignedBlockArgMulticast_rejected
#print axioms entryNonEntryArgCollision_rejected
#print axioms reassignedBlockArgSyncWarp_rejected

end DeriveCfgSoundnessTests
