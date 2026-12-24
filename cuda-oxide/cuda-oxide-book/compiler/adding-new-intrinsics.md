# Adding New Intrinsics

Nearly all GPU instructions in `cuda-oxide` (~95% of `dialect-nvvm`) are generated from reviewed TOML and JSON inputs by `cuda-intrinsics-gen`; use [Catalog-Generated Intrinsics](catalog-generated-intrinsics.md) whenever an instruction fits that model.

This chapter walks through the **five compiler stages** every GPU intrinsic crosses (whether generated or hand-written) and shows how to wire up a hand-written intrinsic when an operation needs custom verification or multi-instruction lowering that the catalog cannot express.

---

## The Five Stages

```text
1. cuda-device    pub fn threadIdx_x() -> u32          (#[inline(never)] stub)
       │
       ▼
2. dialect-nvvm   nvvm.read_ptx_sreg_tid_x             (verified Pliron op)
       │
       ▼
3. mir-importer   try_dispatch_intrinsic()             (replaces Call with NVVM op)
       │
       ▼
4. mir-lower      MirToLlvmConversion::convert()       (emits LLVM intrinsic or inline PTX)
       │
       ▼
5. llvm-export    call i32 @llvm.nvvm.read.ptx.sreg.tid.x()  ──►  mov.u32 %r1, %tid.x;
```

At Stage 4, every op lowers to either:
- **An LLVM NVVM intrinsic call** (`call_intrinsic`) when LLVM's NVPTX backend already defines one (`%tid.x`, shuffles, votes, barriers).
- **Convergent inline PTX** (`inline_asm_convergent`) when LLVM has no built-in or drops required PTX modifiers (`trap`, `wgmma`, `mbarrier` variants).

---

## Walkthrough 1: Zero-Operand Register Read (`threadIdx_x`)

*(Note: `threadIdx_x` is catalog-generated today under `ops/generated/sreg.rs`; we use its generated output here because it is the smallest end-to-end example.)*

### 1. Stub in `cuda-device` (`crates/cuda-device/src/thread.rs`)

```rust
#[inline(never)]
pub fn threadIdx_x() -> u32 {
    unreachable!("threadIdx_x called outside CUDA kernel context")
}
```

`#[inline(never)]` keeps the call visible in MIR so `rustc` does not inline `unreachable!()` before `mir-importer` sees it, and the collector skips the stub body automatically.

### 2. Pliron op in `dialect-nvvm` (`crates/dialect-nvvm/src/ops/`)

Hand-written ops live in `asm.rs`, `atomic.rs`, `cluster.rs`, `debug.rs`, `grid.rs`, `memory.rs`, or `wgmma.rs` (never inside `ops/generated/`, which `cuda-intrinsics-gen` overwrites):

```rust
#[pliron_op(name = "nvvm.read_ptx_sreg_tid_x", dialect = "nvvm", format)]
pub struct ReadPtxSregTidXOp;

impl Verify for ReadPtxSregTidXOp {
    fn verify(&self, ctx: &Context) -> Result<(), Error> {
        let op = &*self.get_operation().deref(ctx);
        if op.get_num_operands() != 0 || op.get_num_results() != 1 {
            return verify_err!(op.loc(), "expected 0 operands and 1 result");
        }
        Ok(())
    }
}
```

### 3. Dispatch in `mir-importer` (`crates/mir-importer/src/translator/terminator/`)

`try_dispatch_intrinsic` matches the callee's fully qualified name (`CrateDef::name()`), emits the `dialect-nvvm` op, writes its result into the prepared MIR destination slot, and branches to the target block:

```rust
"cuda_intrinsics::__cuda_oxide_intrinsic_abi_v1::i0001"
| "cuda_device::thread::threadIdx_x"
| "cuda_device::threadIdx_x" => {
    require_arity(name, args.len(), 0, &loc)?;
    Ok(Some(helpers::emit_generated_nvvm_intrinsic(
        ctx, body, ReadPtxSregTidXOp::get_concrete_op_info(),
        "v1:i0001", destination, target, block_ptr, prev_op,
        value_map, block_map, loc,
    )?))
}
```

### 4. Lower in `mir-lower` (`crates/mir-lower/src/convert/`)

Implement `MirToLlvmConversion` using underscore-separated intrinsic names (Pliron identifiers do not allow dots):

```rust
#[op_interface_impl]
impl MirToLlvmConversion for ReadPtxSregTidXOp {
    fn convert(
        &self,
        ctx: &mut Context,
        rewriter: &mut DialectConversionRewriter,
        _operands_info: &OperandsInfo,
    ) -> Result<()> {
        convert_zero_operand_scalar_direct(
            ctx,
            rewriter,
            self.get_operation(),
            32,
            "llvm_nvvm_read_ptx_sreg_tid_x",
        )
    }
}
```

### 5. Export in `llvm-export`

`llvm-export` automatically rewrites `llvm_nvvm_*` underscores back to dots (`@llvm.nvvm.read.ptx.sreg.tid.x`), and `llc` emits `mov.u32 %r1, %tid.x;`. Because `%tid.x` is a per-lane register read rather than a cross-lane collective, it does not need `convergent`.

---

## Walkthrough 2: Convergent Multi-Operand Intrinsic (`shuffle_xor`)

Warp shuffles add two twists: a safe full-warp wrapper in Rust, an extra mode-specific clamp constant in LLVM, and the `convergent` attribute.

1. **Wrapper + stub (`cuda-device/src/warp.rs`)**: `shuffle_xor(var, lane_mask)` is a plain `#[inline(always)]` Rust wrapper that passes `u32::MAX` into the `#[inline(never)]` stub `shuffle_xor_sync(mask, var, lane_mask)`. Only `shuffle_xor_sync` needs compiler dispatch:
   ```text
   User call:       warp::shuffle_xor(val, lane_mask)                (2 args, inline wrapper)
   Compiler stub:   warp::shuffle_xor_sync(u32::MAX, val, lane_mask) (3 args, matched in MIR)
   LLVM intrinsic:  @llvm.nvvm.shfl.sync.bfly.i32(mask, val, lane_mask, 31) #0
   ```
2. **Lowering (`mir-lower/src/convert/intrinsics/warp.rs`)**: Appends the warp-width clamp `31` as the fourth `i32` operand.
3. **Convergence (`llvm-export/src/export/`)**: `is_convergent_intrinsic` matches `"llvm.nvvm.shfl"` and attaches `#0` (`attributes #0 = { convergent }`) so LLVM never hoists the shuffle out of control flow.

### Inline PTX alternative

When an instruction has no LLVM intrinsic, emit inline PTX via `inline_asm_convergent` in `mir-lower`:

```rust
// One 32-bit shared pointer input (`r`), one 64-bit token output (`=l`)
inline_asm_convergent(
    ctx,
    i64_ty.into(),
    vec![ptr_val],
    "mbarrier.arrive.shared.b64 $0, [$1];",
    "=l,r",
);
```

Common PTX register constraints: `h` (`u16` / `f16`), `r` (`u32`), `l` (`u64`), `f` (`f32`), `d` (`f64`), prefixed with `=` for outputs.

---

## Hand-Written Checklist

Touch these files only when `intrinsics/catalog.json` genuinely cannot express the operation:

1. `cuda-oxide/crates/cuda-device/src/<module>.rs`: `#[inline(never)]` stub (`unreachable!()`).
2. `cuda-oxide/crates/dialect-nvvm/src/ops/<module>.rs`: `#[pliron_op]` + `Verify` + `register()`.
3. `cuda-oxide/crates/mir-importer/src/translator/terminator/mod.rs`: `match` arm in `try_dispatch_intrinsic()`.
4. `cuda-oxide/crates/mir-lower/src/convert/interface_impls.rs` + `intrinsics/<module>.rs`: `MirToLlvmConversion` impl.
5. `cuda-oxide/crates/llvm-export/src/export/`: add prefix to `is_convergent_intrinsic()` if thread-collective.

For standard instructions, skip steps 2-4 and follow [Catalog-Generated Intrinsics](catalog-generated-intrinsics.md).
