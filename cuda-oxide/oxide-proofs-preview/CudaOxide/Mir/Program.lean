/-
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-/

import CudaOxide.Mir.Program.Syntax
import CudaOxide.Mir.StaticSummary
import CudaOxide.Mir.Uniformity

/-!
# Operational Semantics of `PostMem2Reg` MIR (`CudaOxide.Mir.Program`)

Defines the per-thread small-step execution model (`ThreadCtx`, `InputEnv`,
`Val`, `evalRhs`, `execStmts`, `Reachable`, `ReachableTrapFree`) over the
1-to-1 `MirFunc` representation split across:
- `CudaOxide.Mir.Program.Syntax` (AST types & fixed-width word arithmetic),
- `CudaOxide.Mir.StaticSummary` (`Assoc16` / `NatSet16`, `idesc`, `expect_tx`),
- `CudaOxide.Mir.Uniformity` (CTA & 1D warp block-uniformity primitives).
-/
namespace CudaOxide.Mir.Program

/-- Coordinates of one executing GPU hardware thread. -/
structure ThreadCtx where
  /-- CTA grid X coordinate (`blockIdx.x`). -/
  bx : Nat
  /-- CTA grid Y coordinate (`blockIdx.y`). -/
  by_ : Nat
  /-- Intra-CTA thread X coordinate (`threadIdx.x`). -/
  tx : Nat
  /-- Intra-CTA thread Y coordinate (`threadIdx.y`). -/
  ty : Nat
  deriving Repr, DecidableEq

/-- True when `t` lies within the valid `(blockDimX, blockDimY)` CTA bounds and 32-bit PTX
    `ctaid` hardware range of `f` (`by_ = 0` on 1D kernels). -/
def MirFunc.validThread (f : MirFunc) (t : ThreadCtx) : Prop :=
  t.tx < f.blockDimX ∧
  t.ty < f.blockDimY ∧
  t.bx < 4294967296 ∧
  t.by_ < 4294967296 ∧
  (if f.domain == 1 then t.by_ = 0 else True) ∧
  (if f.u32Coords then t.bx * f.blockDimX + t.tx < 4294967296 else True)

/-- Uniform kernel launch arguments (`scalar` values, `sliceLen` element counts, `mbarFlag`
    completion witnesses, and per-thread opaque uints). -/
structure InputEnv where
  /-- Runtime unsigned value of scalar parameter `p`. -/
  scalar : Nat → Nat
  /-- Runtime element count `.len()` of slice parameter `p`. -/
  sliceLen : Nat → Nat
  /-- Completion witness for `mbarrier_try_wait_parity` on `(barId, slot)`. -/
  mbarFlag : Nat → Nat → Bool := fun _ _ => false
  /-- Arbitrary runtime unsigned value returned by an opaque operation `id` on thread `t`. -/
  opaqueUint : ThreadCtx → Nat → Nat := fun _ _ => 0
  /-- CTA-uniform 32-bit grid dimension `gridDim.{x, y, z}` (`dim = 0, 1, 2`). -/
  nctaid : Nat → Nat := fun _ => 1
  /-- Hardware-elected lane (`0..31` mod 32) per warp for `elect.sync`. -/
  electLane : Nat → Nat := fun _ => 0

/-- Conjunction of bit-width bounds `env.scalar i < 2 ^ w` and `env.sliceLen i < 2 ^ 64` over `params`. -/
def paramBoundsProp (env : InputEnv) : Nat → List ParamKind → Prop
  | _, [] => True
  | idx, (.scalar w) :: rest =>
      (if 0 < w then env.scalar idx < 2 ^ w else True) ∧ paramBoundsProp env (idx + 1) rest
  | idx, _ :: rest =>
      env.sliceLen idx ≤ 9223372036854775807 ∧ paramBoundsProp env (idx + 1) rest

/-- Evaluate a host-checked `ReqExpr` in `Nat` under `env`. -/
def ReqExpr.eval (env : InputEnv) : ReqExpr → Nat
  | .const v => v
  | .scalar p => env.scalar p
  | .sliceLen p => env.sliceLen p
  | .add a b => a.eval env + b.eval env
  | .sub a b => a.eval env - b.eval env
  | .mul a b => a.eval env * b.eval env

/-- Host `u64::checked_{add,sub,mul}` non-overflow and non-underflow guards for `ReqExpr`. -/
def ReqExpr.checkedOk (env : InputEnv) : ReqExpr → Prop
  | .const v => v < 18446744073709551616
  | .scalar _ | .sliceLen _ => True
  | .add a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      a.eval env + b.eval env < 18446744073709551616
  | .sub a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      b.eval env ≤ a.eval env
  | .mul a b =>
      a.checkedOk env ∧ b.checkedOk env ∧
      a.eval env * b.eval env < 18446744073709551616

/-- Propositional truth of one host-checked `ReqRel` under `env` (`u64`-checked arithmetic + comparison). -/
def ReqRel.holds (env : InputEnv) (rel : ReqRel) : Prop :=
  rel.lhs.checkedOk env ∧
  rel.rhs.checkedOk env ∧
  match rel.cmp with
  | .ge => rel.rhs.eval env ≤ rel.lhs.eval env
  | .gt => rel.rhs.eval env < rel.lhs.eval env
  | .le => rel.lhs.eval env ≤ rel.rhs.eval env
  | .lt => rel.lhs.eval env < rel.rhs.eval env
  | .eq => rel.lhs.eval env = rel.rhs.eval env
  | .ne => rel.lhs.eval env ≠ rel.rhs.eval env

/-- Conjunction of host-checked `#[launch_contract(requires = (...))]` relations over `rels`. -/
def reqRelsHold (env : InputEnv) : List ReqRel → Prop
  | [] => True
  | r :: rest => r.holds env ∧ reqRelsHold env rest

/-- True when `env` satisfies scalar/slice bit-width bounds and host `requires` relations of `f`. -/
def MirFunc.validInput (f : MirFunc) (env : InputEnv) : Prop :=
  paramBoundsProp env 0 f.params ∧ reqRelsHold env f.requires

/-- Runtime value held by an SSA variable during concrete execution of `MirFunc`. -/
inductive Val where
  /-- Unsigned machine integer value. -/
  | int (n : Nat)
  /-- Boolean predicate value (`i1`). -/
  | bool (b : Bool)
  /-- Typed element pointer `(space, bufId, elemOffset)`. -/
  | ptr (space : AddrSpace) (bufId offset : Nat)
  /-- `.shared::cta` byte offset into `SharedArray` `sharedId` (`cvta_generic_to_shared_offset`). -/
  | smemOff (sharedId byteOff : Nat)
  /-- 64-bit `tcgen05` shared-memory matrix descriptor into `SharedArray` `sharedId` at `byteOff`. -/
  | smemDesc (sharedId byteOff : Nat)
  /-- 32-bit Blackwell `TMEM` address `(lane << 16) + col` relative to an `allocCols` allocation. -/
  | tmemPtr (allocCols relAddr : Nat)
  /-- Non-index float/aggregate value. -/
  | unk
  deriving Repr, DecidableEq

/-- True when `(lbo, sbo, base, mode, swizzle)` is a valid PTX ISA Table 49 relative-mode
    `tcgen05` shared-memory descriptor layout within `SharedArray` `sid` (`O(1)` bitwise/`Nat.ble`). -/
def MirFunc.validTcgen05Desc (f : MirFunc) (sid lbo sbo base : Nat) (mode : Bool) (swizzle : Nat) : Bool :=
  let decl := f.sharedDecls.getD sid { size := 0 }
  let capBytes := decl.size * max 1 decl.elemBytes
  (lbo &&& 15) == 0 && (lbo >>> 18) == 0 && Nat.ble lbo capBytes &&
  !(sbo == 0) && (sbo &&& 15) == 0 && (sbo >>> 18) == 0 && Nat.ble sbo capBytes &&
  base == 0 && !mode &&
  (swizzle == 0 || swizzle == 1 || swizzle == 2 || swizzle == 4 || swizzle == 6)

/-- Concrete register map from SSA variable ID to its runtime `Val`. -/
abbrev RegFile := Nat → Val

/-- Update one SSA variable `dst` in `regs`. -/
def RegFile.set (regs : RegFile) (dst : Nat) (v : Val) : RegFile :=
  fun k => if k == dst then v else regs k

/-- Bind a block's formal `BlockArg` list in parallel from `callerRegs` onto `baseRegs`. -/
def bindBlockArgs (callerRegs baseRegs : RegFile) : List BlockArg → List Nat → RegFile
  | [], _ | _, [] => baseRegs
  | fa :: fas, av :: avs =>
      bindBlockArgs callerRegs (baseRegs.set fa.varId (callerRegs av)) fas avs

/-- Evaluate the unsigned `width`-bit overflow flag of `mir.checked_add` / `checked_sub` / `checked_mul`. -/
def evalCheckedOvf (op : BinOp) (width a b : Nat) : Bool :=
  if width == 0 then false
  else
    let m := 2 ^ width
    match op with
    | .add => decide (m ≤ a % m + b % m)
    | .sub => decide (a % m < b % m)
    | .mul => decide (m ≤ (a % m) * (b % m))
    | _ => true

/-- Multiplication by one cannot overflow the result's unsigned width. -/
theorem evalCheckedOvf_mul_one (width a : Nat) :
    evalCheckedOvf .mul (width + 1) a 1 = false := by
  have hmod : a % 2 ^ (width + 1) < 2 ^ (width + 1) :=
    Nat.mod_lt _ (Nat.pow_pos (by decide))
  have hone : 1 % 2 ^ (width + 1) = 1 :=
    Nat.mod_eq_of_lt (by
      have hpow : 0 < 2 ^ width := Nat.pow_pos (by decide)
      simp only [Nat.pow_succ]
      omega)
  simp only [evalCheckedOvf, hone, Nat.mul_one]
  exact decide_eq_false_iff_not.mpr (by omega)

/-- Evaluate one `Rhs` expression in `(f, env, t, regs)`. -/
def evalRhs (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (regs : RegFile) : Rhs → Val
  | .copy src => regs src
  | .constInt w val => .int (wordMod w val)
  | .constBool b => .bool b
  | .sreg .tidX => .int t.tx
  | .sreg .tidY => .int t.ty
  | .sreg .ctaidX => .int t.bx
  | .sreg .ctaidY => .int t.by_
  | .sreg .ntidX => .int f.blockDimX
  | .sreg .ntidY => .int f.blockDimY
  | .sreg .nctaidX => .int (wordMod 32 (env.nctaid 0))
  | .sreg .nctaidY => .int (wordMod 32 (env.nctaid 1))
  | .sreg .nctaidZ => .int (wordMod 32 (env.nctaid 2))
  | .sreg .laneId => .int ((t.ty * f.blockDimX + t.tx) % 32)
  | .sreg .clusterCtaidX => .int (t.bx % max 1 f.clusterDimX)
  | .index1D => .int (wordMod 64 (t.bx * f.blockDimX + t.tx))
  | .coord2DU32 =>
      let col := wordMod 64 (evalBinOp .add 32 (evalBinOp .mul 32 t.bx f.blockDimX) t.tx)
      let row := wordMod 64 (evalBinOp .add 32 (evalBinOp .mul 32 t.by_ f.blockDimY) t.ty)
      .int (evalBinOp .add 64 (evalBinOp .shl 64 row 32) col)
  | .paramScalar p => .int (env.scalar p)
  | .slicePtr p => .ptr .global p 0
  | .sliceLen p => .int (env.sliceLen p)
  | .sharedBase s => .ptr .shared s 0
  | .mapSharedRank ptr _ => regs ptr
  | .binOp op w l r =>
      match regs l, regs r with
      | .int a, .int b => .int (evalBinOp op w a b)
      | .smemOff sid base, .int d =>
          if op == .add then .smemOff sid (base + d)
          else if op == .shr && d == 4 then .smemDesc sid base
          else .unk
      | .int d, .smemOff sid base =>
          if op == .add then .smemOff sid (d + base) else .unk
      | .smemDesc sid base, .int d =>
          if op == .add then .smemDesc sid (base + d * 16)
          else if op == .bitAnd || op == .bitOr then .smemDesc sid base
          else .unk
      | .int d, .smemDesc sid base =>
          if op == .add then .smemDesc sid (d * 16 + base)
          else if op == .bitAnd || op == .bitOr then .smemDesc sid base
          else .unk
      | .tmemPtr cols rel, .int d =>
          if op == .add then .tmemPtr cols (wordMod w (rel + d)) else .unk
      | .int d, .tmemPtr cols rel =>
          if op == .add then .tmemPtr cols (wordMod w (d + rel)) else .unk
      | _, _ => .unk
  | .cmpOp op l r =>
      match regs l, regs r with
      | .int a, .int b => .bool (evalCmpOp op a b)
      | _, _ => .unk
  | .checkedOvf op w l r =>
      match regs l, regs r with
      | .int a, .int b => .bool (evalCheckedOvf op w a b)
      | _, _ => .unk
  | .notBool src =>
      match regs src with
      | .bool b => .bool (!b)
      | _ => .unk
  | .intCast dstW src =>
      match regs src with
      | .int a => .int (wordMod dstW a)
      | .smemOff sid b => if 32 ≤ dstW then .smemOff sid b else .unk
      | _ => .unk
  | .ptrOffset base idx =>
      match regs base, regs idx with
      | .ptr sp bid off, .int delta => .ptr sp bid (off + delta)
      | _, _ => .unk
  | .load _ _ => .unk
  | .mbarTryWait barId slotVar _ waitKind =>
      if waitKind == .clusterRelaxed then .unk
      else
        let s := match regs slotVar with | .int k => k | _ => 0
        .bool (env.mbarFlag barId s)
  | .cvtaShared ptr =>
      match regs ptr with
      | .ptr .shared sid off =>
          let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
          .smemOff sid (off * eb)
      | _ => .unk
  | .tcgen05SmemDesc addr lbo sbo base mode swizzle =>
      match regs addr, regs lbo, regs sbo, regs base, regs mode, regs swizzle with
      | .smemOff sid byteOff, .int lboV, .int sboV, .int baseV, .bool modeB, .int swzV =>
          if f.validTcgen05Desc sid lboV sboV baseV modeB swzV then
            .smemDesc sid byteOff
          else .unk
      | _, _, _, _, _, _ => .unk
  | .loadTmemBase _ _ _ => .unk
  | .atomicOp _ _ _ id w => if 1 < w then .int (wordMod w (env.opaqueUint t id)) else .unk
  | .opaqueUint id w | .ctaUint1 id w _ => .int (wordMod w (env.opaqueUint t id))
  | .warpElectPred =>
      let linTid := t.ty * f.blockDimX + t.tx
      .bool (decide (linTid % 32 = env.electLane (linTid / 32) % 32))
  | .ctaConst | .ctaUnary _ | .ctaBin _ _ | .opaqueVal => .unk

/-- Memory access event observed while executing a basic block. -/
structure MemEvent where
  /-- `true` for `Stmt.store` / `atomicStore` / RMW `atomicOp` / `tmaCopyG2S` / `tmemAlloc`, `false` for reads. -/
  isWrite : Bool
  /-- Target address space (`.global` or `.shared`). -/
  space : AddrSpace
  /-- Parameter index (for `.global`) or `SharedArray` ID (for `.shared`). -/
  bufId : Nat
  /-- Evaluated element offset (`0`-based). -/
  index : Nat
  /-- Monotonic CTA barrier phase (`syncThreads` count executed prior to this event). -/
  phase : Nat
  /-- Monotonic intra-warp barrier phase (`syncWarp` count executed prior to this event). -/
  warpPhase : Nat := 0
  /-- `some (barId, slot)` when released by an `mbarrier` arrival or TMA transfer on `BAR[slot]`. -/
  syncBar : Option (Nat × Nat) := none
  /-- `some scope` when executed via a PTX atomic operation, or `none` for non-atomic accesses. -/
  atomicScope : Option AtomicScope := none
  deriving Repr, DecidableEq

/-- Blackwell Tensor Memory (`TMEM`) access event observed while executing a basic block. -/
structure TmemEvent where
  /-- Dynamically allocated `TMEM` column capacity (`tcgen05_alloc`). -/
  allocCols : Nat
  /-- Evaluated 32-bit `(lane << 16) + col` address relative to the allocation base. -/
  relAddr : Nat
  /-- Number of `TMEM` lanes accessed (`4..128`). -/
  heightLanes : Nat
  /-- Number of 32-bit `TMEM` columns accessed (`1..256`). -/
  widthCols : Nat
  /-- True for `tcgen05.ld` / `tcgen05.st`, which must stay inside the warp's 32-lane slice. -/
  warpRestricted : Bool
  deriving Repr, DecidableEq

/-- Scan `stmts` within the current basic block for a release `Stmt.mbarArrive`, continuing across up
    to `hopFuel` unconditional zero-arg `.goto` blocks (`SharedArray::index` hops) if not reassigned. -/
def findBlockArriveLocal : List Stmt → Option (Nat × Nat) × Bool × List Nat
  | [] => (none, false, [])
  | .mbarArrive b s true _ :: _ => (some (b, s), false, [])
  | .syncThreads :: _ | .clusterSync _ :: _ => (none, true, [])
  | .assign dst _ :: rest =>
      let (res, stopped, defs) := findBlockArriveLocal rest
      match res with
      | some (b, s) => if dst == s then (none, stopped, dst :: defs) else (some (b, s), stopped, dst :: defs)
      | none => (none, stopped, dst :: defs)
  | _ :: rest => findBlockArriveLocal rest

/-- Multi-hop `.goto` extension of `findBlockArriveLocal` bounded by `hopFuel` block transitions. -/
def findTrailArrive (f : MirFunc) : Nat → Terminator → List Stmt → Option (Nat × Nat)
  | hopFuel, term, stmts =>
      let (localRes, stopped, localDefs) := findBlockArriveLocal stmts
      match localRes with
      | some bs => some bs
      | none =>
          if stopped then none
          else
            match hopFuel, term with
            | fuel + 1, .goto dst [] =>
                let dstBlk := f.blockAt dst
                if dst < f.blocks.length && dstBlk.args.isEmpty then
                  match findTrailArrive f fuel dstBlk.term dstBlk.stmts with
                  | some (b, s) => if localDefs.contains s then none else some (b, s)
                  | none => none
                else none
            | _, _ => none

/-- Scan `stmts` (and up to `hopFuel` zero-arg `.goto` hops) for a trailing `MirCfgNote.namedBarrier`. -/
def findBlockNamedBarLocal : List Stmt → Option Nat × Bool
  | [] => (none, false)
  | .cfgNote (.namedBarrier nb _ _) :: _ => (some nb, false)
  | .syncThreads :: _ | .clusterSync _ :: _ => (none, true)
  | _ :: rest => findBlockNamedBarLocal rest

/-- Multi-hop `.goto` extension of `findBlockNamedBarLocal`. -/
def findTrailNamedBar (f : MirFunc) : Nat → Terminator → List Stmt → Option Nat
  | hopFuel, term, stmts =>
      let (localRes, stopped) := findBlockNamedBarLocal stmts
      match localRes with
      | some nb => some nb
      | none =>
          if stopped then none
          else
            match hopFuel, term with
            | fuel + 1, .goto dst [] =>
                let dstBlk := f.blockAt dst
                if dst < f.blocks.length && dstBlk.args.isEmpty then
                  findTrailNamedBar f fuel dstBlk.term dstBlk.stmts
                else none
            | _, _ => none

/-- Execute a list of statements sequentially from `(regs, phases)`, accumulating `MemEvent`s and `TmemEvent`s. -/
def execStmts (f : MirFunc) (env : InputEnv) (t : ThreadCtx)
    (regs : RegFile) (phases : Nat × Nat) (term : Terminator) :
    List Stmt → RegFile × (Nat × Nat) × List MemEvent × List TmemEvent
  | [] => (regs, phases, [], [])
  | stmt :: rest =>
      match stmt with
      | .assign dst (.load ptr nOpt) =>
          let nbar := match nOpt with | some nb => some (2000, nb + 1) | none => none
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2,
                   syncBar := if sp == .shared then nbar else none }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst .unk) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst (.loadTmemBase ptr colsHint nOpt) =>
          let cols := f.resolveTmemCols colsHint
          let nbar := match nOpt with | some nb => some (2000, nb + 1) | none => none
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2,
                   syncBar := if sp == .shared then nbar else none }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst (.tmemPtr cols 0)) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst (.atomicOp isW scope ptr id w) =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := isW, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, atomicScope := some scope }]
            | _ => []
          let v := if 1 < w then .int (wordMod w (env.opaqueUint t id)) else .unk
          let (r', p', evs, tevs) := execStmts f env t (regs.set dst v) phases term rest
          (r', p', ev ++ evs, tevs)
      | .assign dst rhs =>
          let v := evalRhs f env t regs rhs
          execStmts f env t (regs.set dst v) phases term rest
      | .store ptr _val _ =>
          let sbar := match findTrailArrive f 8 term rest with
            | some (b, sv) => match regs sv with | .int sVal => some (b, sVal) | _ => none
            | none => none
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := true, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, syncBar := if sp == .shared then sbar else none }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .atomicStore scope ptr _val =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := true, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2, atomicScope := some scope }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .barrierSlotCheck ptr | .tmaCopyS2G ptr =>
          let ev := match regs ptr with
            | .ptr sp bid off =>
                [{ isWrite := false, space := sp, bufId := bid, index := off,
                   phase := phases.1, warpPhase := phases.2 }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .assertCond _ _ | .clusterRankCheck _ | .mbarArrive _ _ _ _ | .mbarArriveExpectTx _ _ _ _ | .cfgNote _ =>
          execStmts f env t regs phases term rest
      | .syncThreads | .clusterSync _ =>
          execStmts f env t regs (phases.1 + 1, phases.2) term rest
      | .syncWarp maskVarOpt =>
          let nextPhases := if f.resolveSyncWarpFull maskVarOpt then (phases.1, phases.2 + 1) else phases
          execStmts f env t regs nextPhases term rest
      | .tmaCopyG2S ptr barId slotVar spanHint _ _ =>
          let span := max 1 (f.resolveTmaSpan ptr barId spanHint)
          let ev := match regs ptr, regs slotVar with
            | .ptr sp bid off, .int sVal =>
                (List.range span).map fun k =>
                  { isWrite := true, space := sp, bufId := bid, index := off + k,
                    phase := phases.1, warpPhase := phases.2, syncBar := some (barId, sVal) }
            | _, _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .clcTryCancel ptr barId slotVar _ =>
          let ev := match regs ptr, regs slotVar with
            | .ptr sp bid off, .int sVal =>
                let eb := max 1 (f.sharedDecls.getD bid { size := 0, elemBytes := 8 }).elemBytes
                let span := max 1 ((16 + eb - 1) / eb)
                (List.range span).map fun k =>
                  { isWrite := true, space := sp, bufId := bid, index := off + k,
                    phase := phases.1, warpPhase := phases.2, syncBar := some (barId, sVal) }
            | _, _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemAlloc ptr _cols _ _ =>
          let nbar := match findTrailNamedBar f 4 term rest with
            | some nb => some (2000, nb + 1)
            | none => none
          let ev :=
            if t.tx % 32 == 0 then
              match regs ptr with
              | .ptr sp bid off =>
                  [{ isWrite := true, space := sp, bufId := bid, index := off,
                     phase := phases.1, warpPhase := phases.2,
                     syncBar := if sp == .shared then nbar else none }]
              | _ => []
            else []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemDealloc addrVar colsVar _ =>
          let cols := f.resolveDeallocCols colsVar
          let tev := match regs addrVar with
            | .tmemPtr aCols rel =>
                [{ allocCols := aCols, relAddr := rel, heightLanes := 128,
                   widthCols := cols, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)
      | .tcgen05Mma tmemVar idescVar descVars isCg2 =>
          let (hl, wc) := f.resolveIdescShape idescVar isCg2
          let descEvs := descVars.zipIdx.flatMap fun (dv, rank) =>
            let span := max 1 (if rank == 0 then hl * 32 else (if isCg2 then wc / 2 else wc) * 32)
            match regs dv with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', descEvs ++ evs, tev ++ tevs)
      | .tcgen05Cp tmemVar descVar hl wc _ =>
          let span := max 1 (hl * wc * 4)
          let descEv := match regs descVar with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := false }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', descEv ++ evs, tev ++ tevs)
      | .tcgen05Ld _ tmemVar hl wc =>
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := true }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)
      | .smemDescRead descVar tileBytes =>
          let span := max 1 tileBytes
          let ev := match regs descVar with
            | .smemDesc sid byteOff =>
                let eb := max 1 (f.sharedDecls.getD sid { size := 0 }).elemBytes
                (List.range span).map fun k =>
                  { isWrite := false, space := .shared, bufId := sid,
                    index := (byteOff + k) / eb, phase := phases.1, warpPhase := phases.2 }
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', ev ++ evs, tevs)
      | .tmemAccess tmemVar hl wc wr =>
          let tev := match regs tmemVar with
            | .tmemPtr cols rel =>
                [{ allocCols := cols, relAddr := rel, heightLanes := hl,
                   widthCols := wc, warpRestricted := wr }]
            | _ => []
          let (r', p', evs, tevs) := execStmts f env t regs phases term rest
          (r', p', evs, tev ++ tevs)

/-- Initial register file at kernel entry (`block 0`). -/
def initialRegs (f : MirFunc) (env : InputEnv) : RegFile :=
  let b0 := f.blockAt 0
  ((List.range b0.args.length).zip b0.args).foldl (fun acc (idx, ba) =>
    match f.params[idx]? with
    | some (.scalar _) => acc.set ba.varId (.int (env.scalar idx))
    | _ => acc.set ba.varId .unk) (fun _ => .unk)

/-- Inductive small-step reachability of `(blockIdx, entryRegs, entryPhases)` for thread `t`
    executing `f` on `env` across arbitrary branches and loop iterations. -/
inductive Reachable (f : MirFunc) (env : InputEnv) (t : ThreadCtx) :
    Nat → RegFile → (Nat × Nat) → Prop where
  /-- Kernel starts at `block 0` in phases `(0, 0)` with `initialRegs f env`. -/
  | entry (hpos : 0 < f.blocks.length) :
      Reachable f env t 0 (initialRegs f env) (0, 0)
  /-- Unconditional `mir.goto target args` transition. -/
  | stepGoto {b target : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {args : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .goto target args)
      (hdst : target < f.blocks.length) :
      Reachable f env t target (bindBlockArgs outRegs outRegs (f.blockAt target).args args) outPhases
  /-- Conditional `mir.cond_br` taking `thenBlk` unless `outRegs cond = .bool false`.
      A `.unk` condition, such as a comparison on a loaded value, may take either arm. -/
  | stepCondTrue {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond ≠ .bool false)
      (hdst : tBlk < f.blocks.length) :
      Reachable f env t tBlk (bindBlockArgs outRegs outRegs (f.blockAt tBlk).args tArgs) outPhases
  /-- Conditional `mir.cond_br` taking `elseBlk` unless `outRegs cond = .bool true`.
      A `.unk` condition may take either arm. -/
  | stepCondFalse {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : Reachable f env t b regs phases)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond ≠ .bool true)
      (hdst : fBlk < f.blocks.length) :
      Reachable f env t fBlk (bindBlockArgs outRegs outRegs (f.blockAt fBlk).args fArgs) outPhases

/-- Shorthand: `MemEvent` `ev` is emitted during some reachable execution step of `(f, env, t)`. -/
def EmitsEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (ev : MemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    Reachable f env t b regs phases ∧
    ev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.1

/-- Shorthand: `TmemEvent` `tev` is emitted during some reachable execution step of `(f, env, t)`. -/
def EmitsTmemEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (tev : TmemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    Reachable f env t b regs phases ∧
    tev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.2

/-- True when every `Stmt.assertCond _ cond` in `stmts` evaluates `cond` to `.bool true`
    (meaning no retained runtime `mir.assert` check traps while executing `stmts`). -/
def stmtsNoTrap (f : MirFunc) (env : InputEnv) (t : ThreadCtx)
    (regs : RegFile) (phases : Nat × Nat) (term : Terminator) : List Stmt → Bool
  | [] => true
  | stmt :: rest =>
      match stmt with
      | .assertCond _ cond =>
          (regs cond == .bool true) && stmtsNoTrap f env t regs phases term rest
      | .assign dst (.load _ _) =>
          stmtsNoTrap f env t (regs.set dst .unk) phases term rest
      | .assign dst (.loadTmemBase _ colsHint _) =>
          stmtsNoTrap f env t (regs.set dst (.tmemPtr (f.resolveTmemCols colsHint) 0)) phases term rest
      | .assign dst rhs =>
          stmtsNoTrap f env t (regs.set dst (evalRhs f env t regs rhs)) phases term rest
      | .syncThreads | .clusterSync _ =>
          stmtsNoTrap f env t regs (phases.1 + 1, phases.2) term rest
      | .syncWarp maskVarOpt =>
          let nextPhases := if f.resolveSyncWarpFull maskVarOpt then (phases.1, phases.2 + 1) else phases
          stmtsNoTrap f env t regs nextPhases term rest
      | _ =>
          stmtsNoTrap f env t regs phases term rest

/-- Inductive small-step reachability of `(blockIdx, entryRegs, entryPhases)` where every
    `Stmt.assertCond` executed along predecessor blocks evaluated to `.bool true`. -/
inductive ReachableTrapFree (f : MirFunc) (env : InputEnv) (t : ThreadCtx) :
    Nat → RegFile → (Nat × Nat) → Prop where
  /-- Kernel starts at `block 0` in phases `(0, 0)` with `initialRegs f env`. -/
  | entry (hpos : 0 < f.blocks.length) :
      ReachableTrapFree f env t 0 (initialRegs f env) (0, 0)
  /-- Trap-free unconditional `mir.goto target args` transition. -/
  | stepGoto {b target : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {args : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .goto target args)
      (hdst : target < f.blocks.length) :
      ReachableTrapFree f env t target (bindBlockArgs outRegs outRegs (f.blockAt target).args args) outPhases
  /-- Trap-free conditional `mir.cond_br` taking `thenBlk` when `outRegs cond = .bool true`. -/
  | stepCondTrue {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond = .bool true)
      (hdst : tBlk < f.blocks.length) :
      ReachableTrapFree f env t tBlk (bindBlockArgs outRegs outRegs (f.blockAt tBlk).args tArgs) outPhases
  /-- Trap-free conditional `mir.cond_br` taking `elseBlk` when `outRegs cond = .bool false`. -/
  | stepCondFalse {b tBlk fBlk cond : Nat} {phases outPhases : Nat × Nat} {regs outRegs : RegFile}
      {evs : List MemEvent} {tevs : List TmemEvent} {tArgs fArgs : List Nat}
      (hreach : ReachableTrapFree f env t b regs phases)
      (hnotrap : stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true)
      (hexec : execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = (outRegs, outPhases, evs, tevs))
      (hterm : (f.blockAt b).term = .condBr cond tBlk tArgs fBlk fArgs)
      (hcond : outRegs cond = .bool false)
      (hdst : fBlk < f.blocks.length) :
      ReachableTrapFree f env t fBlk (bindBlockArgs outRegs outRegs (f.blockAt fBlk).args fArgs) outPhases

/-- Trap-free reachability implies general `Reachable`. -/
theorem ReachableTrapFree.toReachable {f : MirFunc} {env : InputEnv} {t : ThreadCtx}
    {b : Nat} {phases : Nat × Nat} {regs : RegFile} (h : ReachableTrapFree f env t b regs phases) :
    Reachable f env t b regs phases := by
  induction h with
  | entry hpos => exact Reachable.entry hpos                 -- Base entry block `0`
  | stepGoto _ _ hex hterm hdst ih => exact Reachable.stepGoto ih hex hterm hdst
  | stepCondTrue _ _ hex hterm hc hdst ih =>
      exact Reachable.stepCondTrue ih hex hterm (by rw [hc]; simp) hdst
  | stepCondFalse _ _ hex hterm hc hdst ih =>
      exact Reachable.stepCondFalse ih hex hterm (by rw [hc]; simp) hdst

/-- `MemEvent` `ev` is emitted on a trap-free execution path (every `Stmt.assertCond`
    along predecessor blocks and inside the emitting block evaluates to `.bool true`). -/
def EmitsTrapFreeEvent (f : MirFunc) (env : InputEnv) (t : ThreadCtx) (ev : MemEvent) : Prop :=
  ∃ b : Nat, ∃ phases : Nat × Nat, ∃ regs : RegFile,
    ReachableTrapFree f env t b regs phases ∧
    stmtsNoTrap f env t regs phases (f.blockAt b).term (f.blockAt b).stmts = true ∧
    ev ∈ (execStmts f env t regs phases (f.blockAt b).term (f.blockAt b).stmts).2.2.1

/-- Every `EmitsTrapFreeEvent` is also a reachable `EmitsEvent`. -/
theorem EmitsTrapFreeEvent.toEmitsEvent {f : MirFunc} {env : InputEnv} {t : ThreadCtx} {ev : MemEvent} :
    EmitsTrapFreeEvent f env t ev → EmitsEvent f env t ev
  | ⟨b, phases, regs, hr, _, hmem⟩ => ⟨b, phases, regs, hr.toReachable, hmem⟩

end CudaOxide.Mir.Program
