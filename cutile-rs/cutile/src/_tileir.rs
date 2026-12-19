/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/// CUDA 13.5 multicast reduction combiners. Min/Max interpret integers as
/// signed; Umin/Umax interpret their bit patterns as unsigned.
pub mod multimem {
    mod sealed {
        pub trait Sealed {}
    }
    pub trait Mode: sealed::Sealed {}
    pub struct Add;
    pub struct Min;
    pub struct Max;
    pub struct And;
    pub struct Or;
    pub struct Xor;
    pub struct Umin;
    pub struct Umax;
    impl sealed::Sealed for Add {}
    impl Mode for Add {}
    impl sealed::Sealed for Min {}
    impl Mode for Min {}
    impl sealed::Sealed for Max {}
    impl Mode for Max {}
    impl sealed::Sealed for And {}
    impl Mode for And {}
    impl sealed::Sealed for Or {}
    impl Mode for Or {}
    impl sealed::Sealed for Xor {}
    impl Mode for Xor {}
    impl sealed::Sealed for Umin {}
    impl Mode for Umin {}
    impl sealed::Sealed for Umax {}
    impl Mode for Umax {}
}

/// Rust bindings for individual CUDA Tile IR operations.
///
/// Use this module to select instruction operands and attributes explicitly.
/// Pointer accesses and optimizer promises have caller obligations documented
/// on each unsafe operation. Value operations retain their ordinary signatures.
/// Kernel types and convenience methods are available through [`crate::core`].
/// See the [Tile IR instruction reference](https://docs.nvidia.com/cuda/tile-ir/latest/sections/operations.html).
#[cutile_macro::module(tile_rust_crate = true)]
pub mod tileir {
    pub use super::multimem;
    use crate::_core::core::*;
    pub use crate::_core::{
        allocation, atomic, cmp_ordering, dim_map, fast_acc, ftz, nan, ordering, overflow, padding,
        predicate, reverse, rounding, saturating, scope, signedness, tma, Latency,
    };

    // Execution

    /// Grid dimensions `(gridDim.x, gridDim.y, gridDim.z)`.
    #[cuda_tile::op(name="cuda_tile.get_num_tile_blocks", since="V13_2", params=[])]
    pub fn get_num_tile_blocks() -> (i32, i32, i32) {
        unreachable!()
    }

    /// Current block id `(blockIdx.x, blockIdx.y, blockIdx.z)`.
    #[cuda_tile::op(name="cuda_tile.get_tile_block_id", since="V13_2", params=[])]
    pub fn get_tile_block_id() -> (i32, i32, i32) {
        unreachable!()
    }

    // Tiles and reductions

    /// Broadcast a tile to a new shape (size-1 dims expand).
    #[cuda_tile::op(name="cuda_tile.broadcast", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn broadcast<E: ElementType, const S: [i32; N], const R: [i32; N]>(
        source: Tile<E, S>,
        shape: Shape<R>,
    ) -> Tile<E, R> {
        unreachable!()
    }

    /// Concatenate `lhs` and `rhs` along `dim`. All other dims must match.
    #[cuda_tile::op(name="cuda_tile.cat", since="V13_2", params=["lhs", "rhs"], attribute_params=["dim:integer"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn cat<E: ElementType, const SLhs: [i32; N], const SRhs: [i32; N], const SOut: [i32; N]>(
        lhs: Tile<E, SLhs>,
        rhs: Tile<E, SRhs>,
        dim: i32,
    ) -> Tile<E, SOut> {
        unreachable!()
    }

    /// Tile filled with a compile-time `value`.
    #[cuda_tile::op(name="cuda_tile.constant", since="V13_2", params=[], attribute_params=["value:dense"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn constant<E: ElementType, const S: [i32; N]>(value: E, shape: Shape<S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Extract a subtile. Result shape must evenly divide source shape.
    /// `indices` are slice indices (not byte offsets).
    #[cuda_tile::op(name="cuda_tile.extract", since="V13_2", params=["source", "...indices"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn extract<E: ElementType, const SIn: [i32; N], const SOut: [i32; N]>(
        source: Tile<E, SIn>,
        indices: [Tile<i32, { [] }>; N],
    ) -> Tile<E, SOut> {
        unreachable!()
    }

    /// Insert a subtile at slice indices, not element offsets. Tile IR 13.4+.
    ///
    /// # Safety
    /// For each axis, `indices[axis]` must be in
    /// `0..(SOut[axis] / SIn[axis])`. Source shape must divide destination
    /// shape evenly. Out-of-bounds indices are undefined behavior.
    #[cuda_tile::op(name="cuda_tile.insert", since="V13_4", params=["source", "destination", "...indices"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn insert<E: ElementType, const SIn: [i32; N], const SOut: [i32; N]>(
        source: Tile<E, SIn>,
        destination: Tile<E, SOut>,
        indices: [Tile<i32, { [] }>; N],
    ) -> Tile<E, SOut> {
        unreachable!()
    }

    /// 1D sequence `[0, 1, …, N-1]`.
    #[cuda_tile::op(name = "cuda_tile.iota", since = "V13_2")]
    pub fn iota<E: ElementType, const S: [i32; 1]>(shape: Shape<S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Permute dimensions per the index array (e.g. `[1, 0]` = transpose).
    #[cuda_tile::op(name="cuda_tile.permute", since="V13_2", params=["source"], attribute_params=["permutation:array"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn permute<E: ElementType, const A: [i32; N], const I: [i32; N], const R: [i32; N]>(
        source: Tile<E, A>,
        permutation: Array<I>,
    ) -> Tile<E, R> {
        unreachable!()
    }

    /// Reshape a tile (element count must match).
    #[cuda_tile::op(name="cuda_tile.reshape", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6, M = 6)]
    pub fn reshape<E: ElementType, const S: [i32; N], const R: [i32; M]>(
        source: Tile<E, S>,
        shape: Shape<R>,
    ) -> Tile<E, R> {
        unreachable!()
    }

    /// Generic reduce along `dim` with closure `f` and `identity`.
    /// Closure body lowers to a Tile IR region at compile time.
    #[cuda_tile::op(name="cuda_tile.reduce", since="V13_2", params=["operand"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn reduce<E: ElementType, const S: [i32; N], F>(
        operand: Tile<E, S>,
        dim: i32,
        identity: E,
        f: F,
    ) -> Tile<E, S>
    where
        F: Fn(E, E) -> E,
    {
        unreachable!()
    }

    /// Prefix sum along `dim`. The compiler emits the addf/addi region.
    #[cuda_tile::op(name="cuda_tile.scan", since="V13_2", params=["operand"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn scan_sum<E: ElementType, const S: [i32; N], R: reverse::Mode>(
        operand: Tile<E, S>,
        dim: i32,
        reverse: R,
        identity: E,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Generic prefix scan along `dim`. Closure body lowers to a Tile IR region.
    #[cuda_tile::op(name="cuda_tile.scan", since="V13_2", params=["operand"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn scan<E: ElementType, const S: [i32; N], R: reverse::Mode, F>(
        operand: Tile<E, S>,
        dim: i32,
        reverse: R,
        identity: E,
        f: F,
    ) -> Tile<E, S>
    where
        F: Fn(E, E) -> E,
    {
        unreachable!()
    }

    /// `cond ? val_if_true : val_if_false` (element-wise).
    #[cuda_tile::op(name="cuda_tile.select", since="V13_2", params=["cond", "val_if_true", "val_if_false"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn select<E: ElementType, const S: [i32; N]>(
        cond: Tile<bool, S>,
        val_if_true: Tile<E, S>,
        val_if_false: Tile<E, S>,
    ) -> Tile<E, S> {
        unreachable!()
    }

    // Tokens and execution dependencies

    /// Creates a new unordered token.
    #[cuda_tile::op(name="cuda_tile.make_token", since="V13_2", params=[])]
    pub fn new_token_unordered() -> Token {
        unreachable!()
    }

    /// Allow PDL-dependent kernels to be scheduled. Tile IR 13.4+.
    /// Every CTA must signal or exit. This is not a memory fence; it is a
    /// no-op below sm_90 or without an applicable PDL launch relationship.
    ///
    /// # Safety
    /// Dependent kernels must wait before conflicting accesses. Neither
    /// kernel may rely on concurrent execution, and all allocations must
    /// remain alive until their last use, not just until this signal.
    #[cuda_tile::op(name="cuda_tile.gdc_launch_dependents_tko", since="V13_4", params=["token"])]
    pub unsafe fn gdc_launch_dependents_tko(token: Option<Token>) -> Token {
        unreachable!()
    }

    /// Wait for PDL predecessor completion and visibility of its stores.
    /// Tile IR 13.4+; a no-op below sm_90 or without a PDL launch relationship.
    ///
    /// # Safety
    /// Token-order every predecessor-dependent access after the returned
    /// token. Merely putting a load after this call in source is insufficient.
    /// Work before the wait must not race unfinished predecessor work.
    #[cuda_tile::op(name="cuda_tile.gdc_wait_tko", since="V13_4", params=["token"])]
    pub unsafe fn gdc_wait_tko(token: Option<Token>) -> Token {
        unreachable!()
    }

    /// Token-ordered proxy alias fence. Tile IR 13.4+.
    ///
    /// # Safety
    /// Chain earlier and later accesses through the input/output tokens.
    /// The fence does not establish allocation validity or cross-thread
    /// synchronization by itself; callers must uphold those contracts.
    #[cuda_tile::op(name="cuda_tile.memory_fence_alias_tko", since="V13_4", params=["token"])]
    pub unsafe fn memory_fence_alias_tko(token: Token) -> Token {
        unreachable!()
    }

    /// Allocate `num_elem` elements for the current IR block. Tile IR 13.3+.
    /// Size and nonzero power-of-two byte alignment must be compile-time constants.
    ///
    /// # Safety
    /// The allocation is uninitialized and cannot outlive its IR block.
    /// Local addresses must not escape the current tile thread. Global
    /// addresses may be shared only with proper synchronization, and no
    /// access may outlive the allocating block even in global mode.
    #[cuda_tile::op(name="cuda_tile.alloca", since="V13_3", params=[], attribute_params=["num_elem:integer", "alignment:integer"], static_params=["visibility={Global: global=unit}"])]
    pub unsafe fn alloca<E: ElementType, G: allocation::Mode>(
        num_elem: i64,
        alignment: i64,
        visibility: G,
    ) -> PointerTile<*mut E, { [] }> {
        unreachable!()
    }

    /// Combine independent tokens into one that depends on all of them.
    #[cuda_tile::op(name="cuda_tile.join_tokens", since="V13_2", params=["tokens"])]
    pub fn join_tokens(tokens: &[Token]) -> Token {
        unreachable!()
    }

    // Conversions

    /// Float-to-float conversion (e.g. `f32` → `f16`).
    #[cuda_tile::op(name = "cuda_tile.ftof", since="V13_2", params = ["x"], static_params = ["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>, Full: rounding_mode=#cuda_tile.rounding<full>, NearestAway: rounding_mode=#cuda_tile.rounding<nearest_away>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ftof<EIn: ElementType, EOut: ElementType, const S: [i32; N], R: rounding::Mode>(
        x: Tile<EIn, S>,
        rounding: R,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Float-to-integer conversion. Destination signedness is inferred from `EOut`.
    #[cuda_tile::op(name = "cuda_tile.ftoi", since="V13_2", params = ["x"], static_params = ["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>, Full: rounding_mode=#cuda_tile.rounding<full>, NearestIntToZero: rounding_mode=#cuda_tile.rounding<nearest_int_to_zero>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ftoi<EIn: ElementType, EOut: ElementType, const S: [i32; N], R: rounding::Mode>(
        x: Tile<EIn, S>,
        rounding: R,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Float-to-integer conversion with explicit saturation. Enabling
    /// saturation requires Tile IR 13.4; disabled retains the older behavior.
    ///
    /// # Safety
    /// The operand and destination types must support the requested conversion.
    /// With saturation disabled, out-of-range inputs follow Tile IR semantics.
    #[cuda_tile::op(name="cuda_tile.ftoi", since="V13_2", params=["x"], named_attributes=["rounding_mode=nearest_int_to_zero"], static_params=["saturation={Enabled: saturating=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn ftoi_saturating<
        EIn: ElementType,
        EOut: ElementType,
        const S: [i32; N],
        SMode: saturating::Mode,
    >(
        x: Tile<EIn, S>,
        saturation: SMode,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Integer-to-float conversion. Source signedness is inferred from `EIn`.
    #[cuda_tile::op(name = "cuda_tile.itof", since="V13_2", params = ["x"], static_params = ["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>, Full: rounding_mode=#cuda_tile.rounding<full>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn itof<EIn: ElementType, EOut: ElementType, const S: [i32; N], R: rounding::Mode>(
        x: Tile<EIn, S>,
        rounding: R,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Integer extension. Signedness is inferred from `EIn` by the JIT.
    #[cuda_tile::op(name="cuda_tile.exti", since="V13_2", params=["from"], named_attributes=["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn exti<EIn: ElementType, EOut: ElementType, const S: [i32; N]>(
        from: Tile<EIn, S>,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Integer truncation.
    #[cuda_tile::op(name = "cuda_tile.trunci", since="V13_2", params = ["from"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn trunci<EIn: ElementType, EOut: ElementType, const S: [i32; N], O: overflow::Mode>(
        from: Tile<EIn, S>,
        overflow: O,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Bit-reinterpretation between same-size types.
    #[cuda_tile::op(name="cuda_tile.bitcast", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn bitcast<EIn: ElementType, EOut: ElementType, const S: [i32; N]>(
        source: Tile<EIn, S>,
    ) -> Tile<EOut, S> {
        unreachable!()
    }

    /// Convert integer to pointer.
    #[cuda_tile::op(name="cuda_tile.int_to_ptr", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn int_to_ptr<SRC_T: ElementType, PTR_T: ElementType, const S: [i32; N]>(
        source: Tile<SRC_T, S>,
    ) -> PointerTile<*mut PTR_T, S> {
        unreachable!()
    }

    /// Convert pointer to integer.
    #[cuda_tile::op(name="cuda_tile.ptr_to_int", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ptr_to_int<E: ElementType, const S: [i32; N]>(
        source: PointerTile<*mut E, S>,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Cast pointer type — reinterpret pointers as pointing to a different type.
    #[cuda_tile::op(name="cuda_tile.ptr_to_ptr", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ptr_to_ptr<EIn: ElementType, EOut: ElementType, const S: [i32; N]>(
        source: PointerTile<*mut EIn, S>,
    ) -> PointerTile<*mut EOut, S> {
        unreachable!()
    }

    /// Attach the explicit `ptr_attr<none>` classification. Tile IR 13.4+.
    /// Tensor/view constructors preserve its presence; an unclassified pointer
    /// and an explicitly classified pointer are distinct Tile IR types.
    ///
    /// # Safety
    /// This does not create storage or establish access permissions. All
    /// subsequent accesses must satisfy the original pointer's invariants.
    #[cuda_tile::op(name="cuda_tile.ptr_to_ptr", since="V13_4", params=["source"], pointer_attribute="none")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn ptr_with_attr_none<E: ElementType, const S: [i32; N]>(
        source: PointerTile<*mut E, S>,
    ) -> PointerTile<*mut E, S> {
        unreachable!()
    }

    // Integer arithmetic

    /// Element-wise integer add. `overflow` lets the compiler assume no
    /// signed/unsigned/both wrap.
    #[cuda_tile::op(name = "cuda_tile.addi", since="V13_2", params = ["lhs", "rhs"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn addi<E: ElementType, const S: [i32; N], O: overflow::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        overflow: O,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer subtract.
    #[cuda_tile::op(name = "cuda_tile.subi", since="V13_2", params = ["lhs", "rhs"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn subi<E: ElementType, const S: [i32; N], O: overflow::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        overflow: O,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer multiply.
    #[cuda_tile::op(name = "cuda_tile.muli", since="V13_2", params = ["lhs", "rhs"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn muli<E: ElementType, const S: [i32; N], O: overflow::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        overflow: O,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer divide. `Zero` rounding = truncation;
    /// `PositiveInf` = ceiling div; `NegativeInf` = floor div (signed only).
    #[cuda_tile::op(name = "cuda_tile.divi", since="V13_2", params = ["lhs", "rhs"], static_params = ["rounding={Zero: rounding=#cuda_tile.rounding<zero>, NearestEven: rounding=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding=#cuda_tile.rounding<negative_inf>, Approx: rounding=#cuda_tile.rounding<approx>, Full: rounding=#cuda_tile.rounding<full>}"], named_attributes = ["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn divi<E: ElementType, const S: [i32; N], R: rounding::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        rounding: R,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer remainder. Result sign matches dividend.
    #[cuda_tile::op(name = "cuda_tile.remi", since="V13_2", params = ["lhs", "rhs"], named_attributes = ["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn remi<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer negation.
    #[cuda_tile::op(name = "cuda_tile.negi", since="V13_2", params = ["x"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn negi<E: ElementType, const S: [i32; N], O: overflow::Mode>(
        x: Tile<E, S>,
        overflow: O,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer absolute value. Note: cuTile maps signed ints to `i64` (not `i32`).
    #[cuda_tile::op(name="cuda_tile.absi", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn absi<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Multiply high — upper N bits of `x * y` for N-bit integer `E`.
    #[cuda_tile::op(name="cuda_tile.mulhii", since="V13_2", params=["x", "y"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn mulhii<E: ElementType, const S: [i32; N]>(x: Tile<E, S>, y: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer maximum. Signedness inferred from `E`.
    #[cuda_tile::op(name="cuda_tile.maxi", since="V13_2", params=["lhs", "rhs"], named_attributes=["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn maxi<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise integer minimum. Signedness inferred from `E`.
    #[cuda_tile::op(name="cuda_tile.mini", since="V13_2", params=["lhs", "rhs"], named_attributes=["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn mini<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Integer Tensor-Core matrix multiply-accumulate.
    #[cuda_tile::op(
        name = "cuda_tile.mmai", since="V13_2",
        params = ["lhs", "rhs", "acc"],
        static_params = [
            "signedness_lhs={Signed: signedness_lhs=#cuda_tile.signedness<signed>, Unsigned: signedness_lhs=#cuda_tile.signedness<unsigned>}",
            "signedness_rhs={Signed: signedness_rhs=#cuda_tile.signedness<signed>, Unsigned: signedness_rhs=#cuda_tile.signedness<unsigned>}"
        ]
    )]
    #[cuda_tile::variadic_op(N = 3)]
    pub fn mmai<
        EIn: ElementType,
        const LHS: [i32; N],
        const RHS: [i32; N],
        const ACC: [i32; N],
        SL: signedness::Mode,
        SR: signedness::Mode,
    >(
        lhs: Tile<EIn, LHS>,
        rhs: Tile<EIn, RHS>,
        acc: Tile<i32, ACC>,
        signedness_lhs: SL,
        signedness_rhs: SR,
    ) -> Tile<i32, ACC> {
        unreachable!()
    }

    // Floating-point and matrix arithmetic

    /// Element-wise float add.
    #[cuda_tile::op(name="cuda_tile.addf", since="V13_2", params=["lhs", "rhs"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn addf<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float subtract.
    #[cuda_tile::op(name="cuda_tile.subf", since="V13_2", params=["lhs", "rhs"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn subf<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float multiply.
    #[cuda_tile::op(name="cuda_tile.mulf", since="V13_2", params=["lhs", "rhs"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn mulf<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float divide.
    #[cuda_tile::op(name="cuda_tile.divf", since="V13_2", params=["lhs", "rhs"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn divf<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float remainder.
    #[cuda_tile::op(name = "cuda_tile.remf", since="V13_2", params = ["lhs", "rhs"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn remf<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float negation.
    #[cuda_tile::op(name="cuda_tile.negf", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn negf<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float absolute value.
    #[cuda_tile::op(name="cuda_tile.absf", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn absf<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise `atan2(x, y)`.
    #[cuda_tile::op(name = "cuda_tile.atan2", since="V13_2", params = ["x", "y"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn atan2<E: ElementType, const S: [i32; N]>(x: Tile<E, S>, y: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Fused multiply-add: `lhs * rhs + acc` with one rounding step.
    #[cuda_tile::op(name="cuda_tile.fma", since="V13_2", params=["lhs", "rhs", "acc"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn fma<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        acc: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Floating-point Tensor-Core matrix multiply-accumulate.
    #[cuda_tile::op(name = "cuda_tile.mmaf", since="V13_2", params = ["lhs", "rhs", "acc"])]
    #[cuda_tile::variadic_op(N = 3)]
    pub fn mmaf<
        EIn: ElementType,
        EOut: ElementType,
        const LHS: [i32; N],
        const RHS: [i32; N],
        const ACC: [i32; N],
    >(
        lhs: Tile<EIn, LHS>,
        rhs: Tile<EIn, RHS>,
        acc: Tile<EOut, ACC>,
    ) -> Tile<EOut, ACC> {
        unreachable!()
    }

    /// Tensor-Core multiply-accumulate with explicit fast accumulation.
    /// Tile IR 13.3+ when fast accumulation is enabled.
    ///
    /// # Safety
    /// The selected input/accumulator types must support fast accumulation;
    /// enabling it permits the reduced-precision accumulation defined by Tile IR.
    #[cuda_tile::op(name="cuda_tile.mmaf", since="V13_2", params=["lhs", "rhs", "acc"], static_params=["fast={Enabled: fast_acc=unit}"])]
    #[cuda_tile::variadic_op(N = 3)]
    pub unsafe fn mmaf_with_fast_acc<
        EIn: ElementType,
        EOut: ElementType,
        const LHS: [i32; N],
        const RHS: [i32; N],
        const ACC: [i32; N],
        F: fast_acc::Mode,
    >(
        lhs: Tile<EIn, LHS>,
        rhs: Tile<EIn, RHS>,
        acc: Tile<EOut, ACC>,
        fast: F,
    ) -> Tile<EOut, ACC> {
        unreachable!()
    }

    /// Pack a numeric tile into bytes.
    ///
    /// This is the generic Tile IR pack operation for rank-1 sub-byte values.
    /// Reshape multi-dimensional tiles to rank 1 before packing, or use
    /// `Tile<f4e2m1fn, ...>::pack(shape)` for shaped NVFP4 tiles.
    #[cuda_tile::op(name = "cuda_tile.pack", since="V13_3", params = ["source"])]
    pub fn pack<EIn: ElementType, EByte: ByteElement, const S: [i32; 1], const R: [i32; 1]>(
        source: Tile<EIn, S>,
    ) -> Tile<EByte, R> {
        unreachable!()
    }

    /// Unpack a byte tile into a numeric tile.
    ///
    /// This is the generic Tile IR unpack operation for rank-1 sub-byte values.
    /// It can be used with `Tile<u8, ...>` when raw byte interop is needed.
    /// Reshape the result after unpacking if a matrix tile is needed, or use
    /// `Tile<f4e2m1fnx2, ...>::unpack(shape)` for shaped NVFP4 storage tiles.
    #[cuda_tile::op(name = "cuda_tile.unpack", since="V13_3", params = ["source"])]
    pub fn unpack<EOut: ElementType, EByte: ByteElement, const S: [i32; 1], const R: [i32; 1]>(
        source: Tile<EByte, S>,
    ) -> Tile<EOut, R> {
        unreachable!()
    }

    /// Floating-point Tensor-Core matrix multiply-accumulate with block-scaled inputs.
    ///
    /// For NVFP4, pass logical `Tile<f4e2m1fn, ...>` operands produced by
    /// unpacking packed `f4e2m1fnx2` or `u8` byte tiles. `lhs_scale` and
    /// `rhs_scale` provide the per-block scale values, typically with the K
    /// dimension reduced by the block size used by the quantized data layout.
    /// Accumulation is always `f32`.
    #[cuda_tile::op(
        name = "cuda_tile.mmaf_scaled", since="V13_3", min_arch="sm_100",
        params = ["lhs", "rhs", "acc", "lhs_scale", "rhs_scale"]
    )]
    #[cuda_tile::variadic_op(N = 3)]
    pub fn mmaf_scaled<
        EIn: ElementType,
        EScale: ElementType,
        const LHS: [i32; N],
        const RHS: [i32; N],
        const ACC: [i32; N],
        const LHS_SCALE: [i32; N],
        const RHS_SCALE: [i32; N],
    >(
        lhs: Tile<EIn, LHS>,
        rhs: Tile<EIn, RHS>,
        acc: Tile<f32, ACC>,
        lhs_scale: Tile<EScale, LHS_SCALE>,
        rhs_scale: Tile<EScale, RHS_SCALE>,
    ) -> Tile<f32, ACC> {
        unreachable!()
    }

    /// Element-wise `source ^ exponent`.
    #[cuda_tile::op(name="cuda_tile.pow", since="V13_2", params=["source", "exponent"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn pow<E: ElementType, const S: [i32; N]>(
        source: Tile<E, S>,
        exponent: Tile<E, S>,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Tile IR's floating-exponent spelling; `pow` remains available.
    ///
    /// # Safety
    /// Operands must satisfy the Tile IR floating-point power domain.
    #[cuda_tile::op(name="cuda_tile.fpowf", since="V13_2", params=["source", "exponent"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn fpowf<E: ElementType, const S: [i32; N]>(
        source: Tile<E, S>,
        exponent: Tile<E, S>,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Floating-point power with a signed integer exponent. Tile IR 13.4+.
    ///
    /// # Safety
    /// The exponent element type must be i1, i8, i16, or i32 and is always
    /// interpreted as signed. Operands must satisfy the power domain.
    #[cuda_tile::op(name="cuda_tile.fpowi", since="V13_4", params=["source", "exponent"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn fpowi<E: ElementType, I: ElementType, const S: [i32; N]>(
        source: Tile<E, S>,
        exponent: Tile<I, S>,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float maximum. `-0.0 < +0.0`.
    #[cuda_tile::op(name="cuda_tile.maxf", since="V13_2", params=["lhs", "rhs"], static_params=["nan={Enabled: propagate_nan=unit}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn maxf<E: ElementType, const S: [i32; N], P: nan::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        nan: P,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise float minimum.
    #[cuda_tile::op(name="cuda_tile.minf", since="V13_2", params=["lhs", "rhs"], static_params=["nan={Enabled: propagate_nan=unit}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn minf<E: ElementType, const S: [i32; N], P: nan::Mode, F: ftz::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        nan: P,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise ceiling.
    #[cuda_tile::op(name="cuda_tile.ceil", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ceil<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise floor.
    #[cuda_tile::op(name="cuda_tile.floor", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn floor<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise sine (radians).
    #[cuda_tile::op(name="cuda_tile.sin", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn sin<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise cosine (radians).
    #[cuda_tile::op(name="cuda_tile.cos", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn cos<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise tangent (radians).
    #[cuda_tile::op(name="cuda_tile.tan", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn tan<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise hyperbolic sine.
    #[cuda_tile::op(name="cuda_tile.sinh", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn sinh<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise hyperbolic cosine.
    #[cuda_tile::op(name="cuda_tile.cosh", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn cosh<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise hyperbolic tangent.
    #[cuda_tile::op(name="cuda_tile.tanh", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn tanh<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Hyperbolic tangent with explicit Tile IR rounding.
    ///
    /// # Safety
    /// The element type and rounding mode must form a supported Tile IR pair.
    #[cuda_tile::op(name="cuda_tile.tanh", since="V13_2", params=["x"], static_params=["rounding={Approx: rounding_mode=#cuda_tile.rounding<approx>, Full: rounding_mode=#cuda_tile.rounding<full>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn tanh_with_rounding<E: ElementType, const S: [i32; N], R: rounding::Mode>(
        x: Tile<E, S>,
        rounding: R,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise `e^x`.
    #[cuda_tile::op(name="cuda_tile.exp", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn exp<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Exponential with explicit Tile IR rounding. Nondefault modes need 13.3+.
    ///
    /// # Safety
    /// The element type and rounding mode must form a supported Tile IR pair.
    #[cuda_tile::op(name="cuda_tile.exp", since="V13_2", params=["x"], static_params=["rounding={Approx: rounding_mode=#cuda_tile.rounding<approx>, Full: rounding_mode=#cuda_tile.rounding<full>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn exp_with_rounding<E: ElementType, const S: [i32; N], R: rounding::Mode>(
        x: Tile<E, S>,
        rounding: R,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise `2^x`.
    #[cuda_tile::op(name="cuda_tile.exp2", since="V13_2", params=["x"], static_params=["ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn exp2<E: ElementType, const S: [i32; N], F: ftz::Mode>(
        x: Tile<E, S>,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise natural log.
    #[cuda_tile::op(name="cuda_tile.log", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn log<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise base-2 logarithm.
    #[cuda_tile::op(name="cuda_tile.log2", since="V13_2", params=["x"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn log2<E: ElementType, const S: [i32; N]>(x: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise square root.
    #[cuda_tile::op(name="cuda_tile.sqrt", since="V13_2", params=["x"], static_params=["rounding={NearestEven: rounding_mode=#cuda_tile.rounding<nearest_even>, PositiveInf: rounding_mode=#cuda_tile.rounding<positive_inf>, NegativeInf: rounding_mode=#cuda_tile.rounding<negative_inf>, Zero: rounding_mode=#cuda_tile.rounding<zero>, Approx: rounding_mode=#cuda_tile.rounding<approx>}", "ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn sqrt<E: ElementType, const S: [i32; N], R: rounding::Mode, F: ftz::Mode>(
        x: Tile<E, S>,
        rounding: R,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise `1 / sqrt(x)` (faster than `1.0 / sqrt(x)`).
    #[cuda_tile::op(name="cuda_tile.rsqrt", since="V13_2", params=["x"], static_params=["ftz={Enabled: flush_to_zero=unit}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn rsqrt<E: ElementType, const S: [i32; N], F: ftz::Mode>(
        x: Tile<E, S>,
        ftz: F,
    ) -> Tile<E, S> {
        unreachable!()
    }

    // Comparisons and bitwise operations

    /// Element-wise integer compare with explicit predicate.
    #[cuda_tile::op(
        name = "cuda_tile.cmpi", since="V13_2",
        params = ["lhs", "rhs"],
        static_params = ["predicate={Equal: comparison_predicate=#cuda_tile.cmp_predicate<equal>, NotEqual: comparison_predicate=#cuda_tile.cmp_predicate<not_equal>, LessThan: comparison_predicate=#cuda_tile.cmp_predicate<less_than>, LessThanOrEqual: comparison_predicate=#cuda_tile.cmp_predicate<less_than_or_equal>, GreaterThan: comparison_predicate=#cuda_tile.cmp_predicate<greater_than>, GreaterThanOrEqual: comparison_predicate=#cuda_tile.cmp_predicate<greater_than_or_equal>}"],
        named_attributes = ["signedness=inferred_signedness"]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn cmpi<E: ElementType, const S: [i32; N], P: predicate::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        predicate: P,
    ) -> Tile<bool, S> {
        unreachable!()
    }

    /// Element-wise float compare. `Ordered` requires both operands non-NaN;
    /// `Unordered` returns `true` if either is NaN.
    #[cuda_tile::op(
        name = "cuda_tile.cmpf", since="V13_2",
        params = ["lhs", "rhs"],
        static_params = [
            "predicate={Equal: comparison_predicate=#cuda_tile.cmp_predicate<equal>, NotEqual: comparison_predicate=#cuda_tile.cmp_predicate<not_equal>, LessThan: comparison_predicate=#cuda_tile.cmp_predicate<less_than>, LessThanOrEqual: comparison_predicate=#cuda_tile.cmp_predicate<less_than_or_equal>, GreaterThan: comparison_predicate=#cuda_tile.cmp_predicate<greater_than>, GreaterThanOrEqual: comparison_predicate=#cuda_tile.cmp_predicate<greater_than_or_equal>}",
            "ordering={Unordered: comparison_ordering=#cuda_tile.comparison_ordering<unordered>, Ordered: comparison_ordering=#cuda_tile.comparison_ordering<ordered>}"
        ]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn cmpf<E: ElementType, const S: [i32; N], P: predicate::Mode, Ord: cmp_ordering::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        predicate: P,
        ordering: Ord,
    ) -> Tile<bool, S> {
        unreachable!()
    }

    /// Element-wise bitwise AND.
    #[cuda_tile::op(name="cuda_tile.andi", since="V13_2", params=["lhs", "rhs"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn andi<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise bitwise OR.
    #[cuda_tile::op(name="cuda_tile.ori", since="V13_2", params=["lhs", "rhs"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn ori<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise bitwise XOR.
    #[cuda_tile::op(name="cuda_tile.xori", since="V13_2", params=["lhs", "rhs"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn xori<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise left shift.
    #[cuda_tile::op(name = "cuda_tile.shli", since="V13_2", params = ["lhs", "rhs"], static_params = ["overflow={None: , NoSignedWrap: overflow=#cuda_tile.overflow<no_signed_wrap>, NoUnsignedWrap: overflow=#cuda_tile.overflow<no_unsigned_wrap>, NoWrap: overflow=#cuda_tile.overflow<no_wrap>}"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn shli<E: ElementType, const S: [i32; N], O: overflow::Mode>(
        lhs: Tile<E, S>,
        rhs: Tile<E, S>,
        overflow: O,
    ) -> Tile<E, S> {
        unreachable!()
    }

    /// Element-wise right shift. Arithmetic for signed `E`, logical for unsigned.
    #[cuda_tile::op(name="cuda_tile.shri", since="V13_2", params=["lhs", "rhs"], named_attributes=["signedness=inferred_signedness"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn shri<E: ElementType, const S: [i32; N]>(lhs: Tile<E, S>, rhs: Tile<E, S>) -> Tile<E, S> {
        unreachable!()
    }

    // Atomic and memory operations

    /// Atomic read-modify-write. `mode` selects the op (`atomic::*`),
    /// `memory_ordering` excludes `Weak`. Returns `(old_values, token)`.
    ///
    /// # Safety
    /// Dereferences raw device pointers, like [`load_ptr_tko`] and
    /// [`store_ptr_tko`]: forming and offsetting the pointer tile is safe, but
    /// the read-modify-write is not. Every lane's address (masked lanes
    /// excepted — they are never dereferenced) must point to a valid,
    /// correctly-aligned `E` the kernel is allowed to write for the launch's
    /// lifetime, and the caller upholds the memory-model contract of the
    /// chosen `memory_ordering`/`memory_scope` with respect to every other
    /// access to that location.
    #[cuda_tile::op(name="cuda_tile.atomic_rmw_tko", since="V13_2", params=["pointers", "arg"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn atomic_rmw_tko<
        E: ElementType,
        const S: [i32; N],
        M: atomic::Mode,
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        pointers: PointerTile<*mut E, S>,
        arg: Tile<E, S>,
        mode: M,
        memory_ordering: O,
        memory_scope: Sc,
        mask: Option<Tile<bool, S>>,
        token: Option<Token>,
    ) -> (Tile<E, S>, Token) {
        unreachable!()
    }

    /// Atomic compare-and-swap. Bitwise comparison: NaN ≠ NaN, ±0.0 distinct
    /// if their bit patterns differ. Returns `(old_values, token)`.
    ///
    /// # Safety
    /// Dereferences raw device pointers, like [`load_ptr_tko`] and
    /// [`store_ptr_tko`]: forming and offsetting the pointer tile is safe, but
    /// the compare-and-swap is not. Every lane's address (masked lanes
    /// excepted — they are never dereferenced) must point to a valid,
    /// correctly-aligned `E` the kernel is allowed to write for the launch's
    /// lifetime, and the caller upholds the memory-model contract of the
    /// chosen `memory_ordering`/`memory_scope` with respect to every other
    /// access to that location.
    #[cuda_tile::op(name="cuda_tile.atomic_cas_tko", since="V13_2", params=["pointers", "cmp", "val"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn atomic_cas_tko<
        E: ElementType,
        const S: [i32; N],
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        pointers: PointerTile<*mut E, S>,
        cmp: Tile<E, S>,
        val: Tile<E, S>,
        memory_ordering: O,
        memory_scope: Sc,
        mask: Option<Tile<bool, S>>,
        token: Option<Token>,
    ) -> (Tile<E, S>, Token) {
        unreachable!()
    }

    /// Gather from a pointer tile. Returns `(loaded_values, token)`.
    /// `memory_ordering` ⊆ {Weak, Relaxed, Acquire}; `Weak` drops scope.
    ///
    /// # Safety
    /// Dereferences raw device pointers. Like `core::ptr::read`, forming and
    /// offsetting the pointer tile is safe, but the load is not: every lane's
    /// address (masked lanes excepted) must point to a valid, correctly-aligned
    /// `E` the kernel is allowed to read for the launch's lifetime.
    #[cuda_tile::op(name="cuda_tile.load_ptr_tko", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn load_ptr_tko<
        E: ElementType,
        P: PointerTo<E>,
        const S: [i32; N],
        O: ordering::LoadMode,
        Sc: scope::Mode,
        const CYCLES: i32,
    >(
        source: PointerTile<P, S>,
        memory_ordering: O,
        memory_scope: Option<Sc>,
        mask: Option<Tile<bool, S>>,
        padding_value: Option<E>,
        token: Option<Token>,
        latency: Latency<CYCLES>,
    ) -> (Tile<E, S>, Token) {
        unreachable!()
    }

    /// Scatter to a pointer tile. Returns the completion token.
    /// `memory_ordering` ⊆ {Weak, Relaxed, Release}; `Weak` drops scope.
    ///
    /// # Safety
    /// Dereferences raw device pointers. Like `core::ptr::write`, forming and
    /// offsetting the pointer tile is safe, but the store is not: every lane's
    /// address (masked lanes excepted) must point to a valid, correctly-aligned
    /// `E` the kernel is allowed to write, with no aliasing that would race
    /// another access, for the launch's lifetime.
    #[cuda_tile::op(name="cuda_tile.store_ptr_tko", since="V13_2", params=["destination", "value"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn store_ptr_tko<
        E: ElementType,
        P: PointerTo<E> + PointerMut,
        const S: [i32; N],
        O: ordering::StoreMode,
        Sc: scope::Mode,
        const CYCLES: i32,
    >(
        destination: PointerTile<P, S>,
        value: Tile<E, S>,
        memory_ordering: O,
        memory_scope: Option<Sc>,
        mask: Option<Tile<bool, S>>,
        token: Option<Token>,
        latency: Latency<CYCLES>,
    ) -> Token {
        unreachable!()
    }

    /// Raw load from a partition, strided, or gather/scatter view.
    /// `index` is an array or tuple in tensor-axis order; a gather's sparse
    /// axis takes a 1D integer tile, and the other axes take scalar indices.
    /// `inbounds` has one compile-time boolean per index (true needs 13.4+).
    ///
    /// # Safety
    /// All unpadded accesses must be valid. Each true inbounds entry promises
    /// that axis is in bounds. Supply a token ordering all conflicting accesses
    /// and keep the view's storage alive. Weak ordering ignores memory_scope.
    #[cuda_tile::op(name = "cuda_tile.load_view_tko", since = "V13_2")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn load_view_raw<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        O: ordering::LoadMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &V,
        index: I,
        token: Option<Token>,
        memory_ordering: O,
        memory_scope: Sc,
        tma: T,
        latency: Option<i32>,
        inbounds: [bool; N],
        shape: Shape<S>,
    ) -> (Tile<E, S>, Token) {
        unreachable!()
    }

    /// Raw store through a partition, strided, or gather/scatter view.
    /// Index, hint and inbounds conventions match [`load_view_raw`].
    ///
    /// # Safety
    /// The addressed storage must be writable, alive, and free of conflicting
    /// unordered accesses. True inbounds entries must hold for every lane.
    /// In particular, repeated scatter indices must not create a write race.
    #[cuda_tile::op(name = "cuda_tile.store_view_tko", since = "V13_2")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn store_view_raw<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        O: ordering::StoreMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &V,
        value: Tile<E, S>,
        index: I,
        token: Option<Token>,
        memory_ordering: O,
        memory_scope: Sc,
        tma: T,
        latency: Option<i32>,
        inbounds: [bool; N],
    ) -> Token {
        unreachable!()
    }

    /// Raw atomic reduction through an unpadded partition or strided view.
    /// Gather/scatter views and exchange mode are not supported by Tile IR.
    ///
    /// # Safety
    /// Every addressed location must be valid, writable and correctly aligned
    /// for the selected atomic operation. Order other conflicting accesses
    /// with the supplied token and keep storage alive through completion.
    #[cuda_tile::op(name = "cuda_tile.atomic_red_view_tko", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn atomic_red_view_raw<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        M: atomic::Mode,
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        view: &V,
        value: Tile<E, S>,
        index: I,
        mode: M,
        memory_ordering: O,
        memory_scope: Sc,
        token: Option<Token>,
    ) -> Token {
        unreachable!()
    }

    /// Query a partition view's index-space shape as scalar tile values.
    #[cuda_tile::op(name = "cuda_tile.get_index_space_shape", since="V13_2", params = ["src"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn get_index_space_shape<E: ElementType, const S: [i32; N]>(
        src: &Partition<E, S>,
    ) -> [i32; N] {
        unreachable!()
    }

    /// Query a tensor view's dynamic shape as scalar tile values.
    #[cuda_tile::op(name = "cuda_tile.get_tensor_shape", since="V13_2", params = ["src"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn get_tensor_shape<E: ElementType, const S: [i32; N]>(src: &Tensor<E, S>) -> [i32; N] {
        unreachable!()
    }

    /// Load a tile from a partition view at `index`. `tma::Disabled` suppresses
    /// TMA lowering. `memory_ordering` ⊆ {Weak, Relaxed, Acquire}.
    // TODO (hme): Mark loads from shared refs as unsafe and add `_unchecked` suffix.
    #[cuda_tile::op(name = "load_view_tko", since="V13_2", params = ["view", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn load_view_tko<
        E: ElementType,
        const D: [i32; N],
        O: ordering::LoadMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &Partition<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Tile<E, D> {
        unreachable!()
    }

    /// `load_view_tko` for a proof-bounded read-only partition.
    #[cuda_tile::op(name = "load_view_tko", since="V13_2", params = ["view", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn load_view_tko_bounded<
        E: ElementType,
        const D: [i32; N],
        O: ordering::LoadMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &BoundedPartition<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Tile<E, D> {
        unreachable!()
    }

    /// Load a tile from a mutable partition.
    ///
    /// # Safety
    /// The index must designate a tile in the partition. Order any conflicting
    /// stores before this read using the view's token and appropriate memory scope.
    #[cuda_tile::op(name = "load_view_tko", since="V13_2", params = ["view", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn load_view_tko_mut<
        E: ElementType,
        const D: [i32; N],
        O: ordering::LoadMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &PartitionMut<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Tile<E, D> {
        unreachable!()
    }

    /// Store a tile into a bounded mutable partition.
    ///
    /// # Safety
    /// The index must lie within the bounds promised by this view. The caller
    /// must own the destination tile or synchronize all conflicting accesses.
    #[cuda_tile::op(name = "store_view_tko", since="V13_2", params = ["view", "tile", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn store_view_tko_bounded<
        E: ElementType,
        const D: [i32; N],
        O: ordering::StoreMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &mut BoundedPartitionMut<E, D>,
        tile: Tile<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Token {
        unreachable!()
    }

    /// Store a tile into a `PartitionMut` at `index`. Returns the completion token.
    /// `memory_ordering` ⊆ {Weak, Relaxed, Release}.
    ///
    /// # Safety
    /// The index must designate a tile in the partition. The caller must own the
    /// destination tile or synchronize all conflicting accesses.
    #[cuda_tile::op(name = "store_view_tko", since="V13_2", params = ["view", "tile", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn store_view_tko_mut<
        E: ElementType,
        const D: [i32; N],
        O: ordering::StoreMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &mut PartitionMut<E, D>,
        tile: Tile<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Token {
        unreachable!()
    }

    /// Store a tile into a mapped mutable partition at `index`.
    /// `memory_ordering` ⊆ {Weak, Relaxed, Release}.
    ///
    /// # Safety
    /// The mapped index must lie in this block's writable region. Order all
    /// accesses that conflict with this store.
    #[cuda_tile::op(name = "store_view_tko", since="V13_2", params = ["view", "tile", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn store_view_tko_mapped_mut<
        E: ElementType,
        const D: [i32; N],
        const M: [i32; N],
        O: ordering::StoreMode,
        Sc: scope::Mode,
        T: tma::Mode,
    >(
        view: &mut MappedPartitionMut<E, D, M>,
        tile: Tile<E, D>,
        index: [i32; N],
        memory_ordering: O,
        memory_scope: Sc,
        latency: Option<i32>,
        tma: T,
    ) -> Token {
        unreachable!()
    }

    /// Build a `Tensor` view from a base pointer, shape, strides, and a token.
    ///
    /// # Safety
    /// Every addressed element must be within live storage aligned for `E`.
    /// The shape and strides must describe that storage, and the token must
    /// order any prior accesses that conflict with uses of the view.
    #[cuda_tile::op(name="cuda_tile.make_tensor_view", since="V13_2",
                    params=["base", "shape.dims", "strides.dims"],
                    has_variadic_params=true,
                    output_type_params=["strides"],
                    output_type_meta=["base", "shape", "strides", "token"]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_tensor_view<E: ElementType, const D: [i32; N], const C: [i32; N]>(
        base: PointerTile<*mut E, { [] }>,
        shape: Shape<D>,
        strides: Array<C>,
        token: Token,
    ) -> Tensor<E, D> {
        unreachable!()
    }

    /// Build a read-only partition view. Prefer `tensor.partition(tile)`.
    ///
    /// Pass `padding::None` to omit the Tile IR `padding_value` type
    /// parameter, or a real padding marker such as `padding::Zero` to include
    /// it. Pass `dim_map::Identity` to omit `dim_map`, or an `Array` dim map
    /// to include it.
    ///
    /// # Safety
    /// `token` must order the view's loads after all writes they may observe.
    /// Passing a fresh unordered token after a tensor store would let safe
    /// `Partition::load` race that store. Normally pass `tensor_view.token()`.
    /// The returned lifetime is not tied to `tensor_view`; its storage must
    /// remain valid and no conflicting writes may overlap any view access.
    #[cuda_tile::op(name="cuda_tile.make_partition_view", since="V13_2",
                    params=["tensor_view"],
                    output_type_params=["tensor_view", "padding_value", "dim_map"],
                    output_type_meta=["token", "tensor_view.shape()"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_partition_view<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        P: padding::Mode,
        M: dim_map::Mode,
    >(
        tensor_view: &Tensor<E, TENSOR_SHAPE>,
        tile: Shape<TILE_SHAPE>,
        padding_value: P,
        dim_map: M,
        token: Token,
    ) -> Partition<'a, E, TILE_SHAPE> {
        unreachable!()
    }

    /// The high-level read partition limits slabbed parameters to the current CTA.
    #[cuda_tile::op(name="cuda_tile.make_partition_view", since="V13_2",
                    params=["tensor_view"],
                    output_type_params=["tensor_view", "padding_value", "dim_map"],
                    output_type_meta=["token", "tensor_view.shape()"], cta_local=true)]
    #[cuda_tile::variadic_op(N = 6)]
    pub(crate) unsafe fn make_cta_local_partition_view<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        P: padding::Mode,
        M: dim_map::Mode,
    >(
        tensor_view: &'a Tensor<E, TENSOR_SHAPE>,
        tile: Shape<TILE_SHAPE>,
        padding_value: P,
        dim_map: M,
        token: Token,
    ) -> Partition<'a, E, TILE_SHAPE> {
        unreachable!()
    }

    /// Build a mutable partition view. Prefer `tensor.partition_mut(tile)`.
    ///
    /// Pass `padding::None` to omit the Tile IR `padding_value` type parameter,
    /// or a real padding marker such as `padding::Zero` to include it.
    ///
    /// # Safety
    ///
    /// The returned partition lifetime is not tied to the tensor argument, and
    /// callers must preserve the aliasing guarantees required by mutable view
    /// access.
    #[cuda_tile::op(name="cuda_tile.make_partition_view", since="V13_2",
                    params=["tensor_view"],
                    output_type_params=["tensor_view", "padding_value"],
                    output_type_meta=["token", "tensor_view.shape()"]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_partition_view_mut<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        P: padding::Mode,
    >(
        tensor_view: &Tensor<E, TENSOR_SHAPE>,
        shape: Shape<TILE_SHAPE>,
        padding_value: P,
        token: Token,
    ) -> PartitionMut<'a, E, TILE_SHAPE> {
        unreachable!()
    }

    /// Build a mapped mutable partition view.
    ///
    /// This is used by generated entry wrappers for
    /// `MappedPartitionMut<_, _, _>` parameters.
    ///
    /// # Safety
    /// The map and tile shape must assign each block a valid writable region
    /// of the backing tensor. Keep that storage live and ensure exclusive
    /// access to the region for the lifetime of the mutable view.
    #[cuda_tile::op(name="cuda_tile.make_partition_view", since="V13_2",
                    params=["tensor_view"],
                    output_type_params=["tensor_view", "padding_value"],
                    output_type_meta=["token"]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_mapped_partition_view<
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        const MAP_SHAPE: [i32; N],
        P: padding::Mode,
    >(
        tensor_view: &Tensor<E, TENSOR_SHAPE>,
        shape: Shape<TILE_SHAPE>,
        padding_value: P,
        token: Token,
    ) -> MappedPartitionMut<E, TILE_SHAPE, MAP_SHAPE> {
        unreachable!()
    }

    /// Build a nested mutable partition view from an already partitioned
    /// mutable tensor. This still partitions the full tensor view; the compiler
    /// attaches metadata so tile accesses are offset by the enclosing CTA tile.
    ///
    /// # Safety
    /// The nested tiles must stay inside the enclosing block's writable
    /// region. Keep the backing storage live and ensure exclusive access
    /// while the returned mutable view is in use.
    #[cuda_tile::op(name="cuda_tile.make_partition_view", since="V13_2",
                    params=["tensor_view"],
                    output_type_params=["tensor_view", "padding_value"],
                    output_type_meta=["token", "tensor_view.shape()"]
    )]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_nested_partition_view_mut<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        P: padding::Mode,
    >(
        tensor_view: &Tensor<E, TENSOR_SHAPE>,
        shape: Shape<TILE_SHAPE>,
        padding_value: P,
        token: Token,
    ) -> PartitionMut<'a, E, TILE_SHAPE> {
        unreachable!()
    }

    /// Pointer to a kernel-module global declared via the `global` op.
    #[cuda_tile::op(name="cuda_tile.get_global", since="V13_2", params=[], named_attributes=["name:symbol_ref"])]
    pub fn get_global<E: ElementType>() -> PointerTile<*mut E, { [] }> {
        unreachable!()
    }

    /// `result[i] = ptr[i] + offset`.
    #[cuda_tile::op(name="cuda_tile.offset", since="V13_2", params=["ptr", "offset"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn addptr<P: Pointer, const D: [i32; N]>(
        ptr: PointerTile<P, D>,
        offset: i32,
    ) -> PointerTile<P, D> {
        unreachable!()
    }

    /// `result[i] = ptr[i] + offset[i]`.
    #[cuda_tile::op(name="cuda_tile.offset", since="V13_2", params=["ptr", "offset"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn addptr_tile<I: ElementType, P: Pointer, const D: [i32; N]>(
        ptr: PointerTile<P, D>,
        offset: Tile<I, D>,
    ) -> PointerTile<P, D> {
        unreachable!()
    }

    /// Broadcast a `PointerTile` to a new shape (size-1 dims expand).
    #[cuda_tile::op(name="cuda_tile.broadcast", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6, method = "broadcast")]
    pub fn broadcast_ptr<P: Pointer, const S: [i32; N], const R: [i32; N]>(
        source: PointerTile<P, S>,
        shape: Shape<R>,
    ) -> PointerTile<P, R> {
        unreachable!()
    }

    /// Reshape a `PointerTile` (element count must match).
    #[cuda_tile::op(name="cuda_tile.reshape", since="V13_2", params=["source"])]
    #[cuda_tile::variadic_op(N = 6, M = 6, method = "reshape")]
    pub fn reshape_ptr<P: Pointer, const S: [i32; N], const R: [i32; M]>(
        source: PointerTile<P, S>,
        shape: Shape<R>,
    ) -> PointerTile<P, R> {
        unreachable!()
    }

    /// Token-ordered debug print for a single tile argument.
    #[cuda_tile::op(name = "cuda_tile.print_tko", since="V13_2", params = ["arg"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub fn print_tko<E: ElementType, const S: [i32; N]>(
        str: &str,
        arg: Tile<E, S>,
        token: Option<Token>,
    ) -> Token {
        unreachable!()
    }

    // Optimization assumptions

    /// Full-width divisibility predicate; all predicate arguments are JIT constants.
    ///
    /// # Safety
    /// The promised divisibility must hold for every selected lane. `every`
    /// and `along` must both be present or both absent, as in Tile IR div_by.
    #[cuda_tile::op(name = "cuda_tile.assume", since = "V13_2")]
    pub unsafe fn assume_div_by_raw<T>(
        x: T,
        divisor: u64,
        every: Option<i64>,
        along: Option<i64>,
    ) -> T {
        unreachable!()
    }

    /// Full-width inclusive signed bounds; bounds are JIT constants.
    ///
    /// # Safety
    /// Every integer lane must lie within the provided signed bounds.
    #[cuda_tile::op(name = "cuda_tile.assume", since = "V13_2")]
    pub unsafe fn assume_bounds_raw<T>(x: T, lower: Option<i64>, upper: Option<i64>) -> T {
        unreachable!()
    }

    /// One same-elements group size per tile axis, including ranks above four.
    /// Group sizes are JIT constants.
    ///
    /// # Safety
    /// The integer/pointer lanes must satisfy the Tile IR same_elements
    /// predicate for every specified group.
    #[cuda_tile::op(name = "cuda_tile.assume", since = "V13_2")]
    pub unsafe fn assume_same_elements_raw<T, const N: usize>(x: T, groups: [i64; N]) -> T {
        unreachable!()
    }

    /// View-based atomic reduction: element-wise
    /// `view[index] := mode(view[index], value)` without returning old
    /// values (use `atomic_rmw_tko` when old values are needed). `mode`
    /// selects the op (`atomic::*`): integer modes for `i32`/`i64`, `AddF`
    /// for `f16`/`bf16`/`f32`/`f64`. `memory_ordering` must be `Relaxed`;
    /// `memory_scope` ⊆ {TileBlock, Device}. Returns the completion token.
    ///
    /// # Safety
    /// The index must designate a valid tile for atomic access. Concurrent
    /// updates to the same elements must use compatible atomic operations
    /// with a scope that covers the participating threads.
    #[cuda_tile::op(name="cuda_tile.atomic_red_view_tko", since="V13_3", params=["view", "value", "index"])]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn atomic_red_view_tko<
        E: ElementType,
        const D: [i32; N],
        M: atomic::Mode,
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        view: &mut PartitionMut<E, D>,
        value: Tile<E, D>,
        index: [i32; N],
        mode: M,
        memory_ordering: O,
        memory_scope: Sc,
    ) -> Token {
        unreachable!()
    }

    // ── GatherScatterView ────────────────────────────────────────────────────

    /// Sparse-indexed view into a tensor.
    ///
    /// One dimension (`SPARSE_DIM`) uses a 1D tile of integer indices for
    /// gather/scatter; all other dimensions are traversed densely.
    /// Created by [`make_gather_scatter_view`]; loaded with
    /// [`load_gather_scatter_view_tko`].
    // TODO (hme): document safety
    #[cuda_tile::ty(name="!cuda_tile.gather_scatter_view",
                    type_params=["tile"],
                    type_params_optional=["padding_value"])]
    #[cuda_tile::variadic_struct(N = 6)]
    pub struct GatherScatterView<
        'a,
        E: ElementType,
        const TILE_SHAPE: [i32; N],
        const SPARSE_DIM: i32,
    > {
        _marker: ::core::marker::PhantomData<(&'a (), E)>,
    }

    /// Build a `GatherScatterView` from a tensor.
    ///
    /// `_tile` encodes the output tile shape (a `Shape<TILE_SHAPE>` witness).
    /// `SPARSE_DIM` selects which tensor dimension uses sparse indexing.
    /// `_padding` selects out-of-bounds fill; nonzero padding modes require
    /// floating-point elements. Requires Tile IR 13.3.
    ///
    /// # Safety
    /// The tensor must describe valid live storage for every subsequent
    /// unmasked access. Consumers must respect access bounds, aliasing and
    /// token ordering; constructing a view does not establish ownership.
    #[cuda_tile::op(name = "cuda_tile.make_gather_scatter_view", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_gather_scatter_view<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        const SPARSE_DIM: i32,
        P: padding::Mode,
    >(
        tensor_view: &'a Tensor<E, TENSOR_SHAPE>,
        _tile: Shape<TILE_SHAPE>,
        _padding: P,
    ) -> GatherScatterView<'a, E, TILE_SHAPE, SPARSE_DIM> {
        unreachable!()
    }

    /// Load a tile from a `GatherScatterView`.
    ///
    /// `sparse_index`: 1-D tile of integer indices into the sparse dimension.
    /// `dense_index`: scalar index for the dense dimension.
    /// Returns `(Tile<E, TILE_SHAPE>, Token)` with a fresh completion token.
    /// This convenience form is two-dimensional; use `load_view_raw` for
    /// other ranks, explicit hints, or optional input tokens.
    ///
    /// # Safety
    /// Every unpadded address must be valid and readable. The input token
    /// must order conflicting prior accesses; sparse indices must not
    /// introduce a data race with concurrent writes.
    #[cuda_tile::op(name = "cuda_tile.load_gather_scatter_view_tko", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn load_gather_scatter_view_tko<
        E: ElementType,
        const TILE_SHAPE: [i32; N],
        const SPARSE_DIM: i32,
        const SPARSE_IDX_SIZE: i32,
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        view: &GatherScatterView<'_, E, TILE_SHAPE, SPARSE_DIM>,
        sparse_index: Tile<i32, { [SPARSE_IDX_SIZE] }>,
        dense_index: i32,
        token: Token,
        memory_ordering: O,
        memory_scope: Sc,
    ) -> (Tile<E, TILE_SHAPE>, Token) {
        unreachable!()
    }

    // ── StridedView ──────────────────────────────────────────────────────────

    /// Strided view into a tensor with configurable per-dimension traversal.
    ///
    /// `TRAVERSAL_STRIDES` controls how far to step per tile along each
    /// dimension; `DIM_MAP` maps tile axes to tensor axes. Created by
    /// [`make_strided_view`]; loaded with [`load_strided_view_tko`].
    // TODO (hme): document safety
    #[cuda_tile::ty(name="!cuda_tile.strided_view",
                    type_params=["tile"],
                    type_params_optional=["traversal_strides", "dim_map", "padding_value"])]
    #[cuda_tile::variadic_struct(N = 6)]
    pub struct StridedView<
        'a,
        E: ElementType,
        const TILE_SHAPE: [i32; N],
        const TRAVERSAL_STRIDES: [i32; N],
        const DIM_MAP: [i32; N],
    > {
        _marker: ::core::marker::PhantomData<(&'a (), E)>,
    }

    /// Build a `StridedView` from a tensor.
    ///
    /// `TRAVERSAL_STRIDES` and `DIM_MAP` are encoded as const generic
    /// parameters on the return type; pass them via a turbofish or return-type
    /// annotation. `_tile` is a shape witness for `TILE_SHAPE`.
    ///
    /// # Safety
    /// The tensor must describe valid live storage. Consumers must uphold
    /// bounds and token ordering, including overlaps between traversals.
    #[cuda_tile::op(name = "cuda_tile.make_strided_view", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn make_strided_view<
        'a,
        E: ElementType,
        const TENSOR_SHAPE: [i32; N],
        const TILE_SHAPE: [i32; N],
        const TRAVERSAL_STRIDES: [i32; N],
        const DIM_MAP: [i32; N],
        P: padding::Mode,
    >(
        tensor_view: &'a Tensor<E, TENSOR_SHAPE>,
        _tile: Shape<TILE_SHAPE>,
        _padding: P,
    ) -> StridedView<'a, E, TILE_SHAPE, TRAVERSAL_STRIDES, DIM_MAP> {
        unreachable!()
    }

    /// Load a tile from a `StridedView`.
    ///
    /// `index` is an N-element array of scalar indices, one per tile
    /// dimension. Returns `(Tile<E, TILE_SHAPE>, Token)`.
    ///
    /// # Safety
    /// Every unpadded address must be valid and readable, and the input
    /// token must order conflicting prior accesses to the same storage.
    #[cuda_tile::op(name = "cuda_tile.load_strided_view_tko", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn load_strided_view_tko<
        E: ElementType,
        const TILE_SHAPE: [i32; N],
        const TRAVERSAL_STRIDES: [i32; N],
        const DIM_MAP: [i32; N],
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        view: &StridedView<'_, E, TILE_SHAPE, TRAVERSAL_STRIDES, DIM_MAP>,
        index: [i32; N],
        token: Token,
        memory_ordering: O,
        memory_scope: Sc,
    ) -> (Tile<E, TILE_SHAPE>, Token) {
        unreachable!()
    }

    /// Classify an NVLink peer pointer. Requires Tile IR 13.5.
    ///
    /// Use the result with ordinary pointer/view loads, stores, and atomics.
    /// Inter-GPU signaling uses system-scope release/acquire operations;
    /// chain their tokens to the data accesses they publish or consume.
    /// Classification itself neither signals nor waits for a peer.
    ///
    /// # Safety
    /// Every lane must refer to live, accessible peer memory on the NVLink
    /// fabric. Classification does not enable peer access or retain storage.
    #[cuda_tile::op(name="cuda_tile.ptr_to_ptr", since="V13_5", params=["source"], pointer_attribute="unicast")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn ptr_with_attr_unicast<E: ElementType, const S: [i32; N]>(
        source: PointerTile<*mut E, S>,
    ) -> PointerTile<*mut E, S> {
        unreachable!()
    }

    /// Classify a CUDA multicast mapping. Requires Tile IR 13.5.
    ///
    /// Build a partition view for the `multimem_*_view_tko` operations.
    /// Ordinary loads, stores, and atomics cannot access this classification.
    /// Changing between ordinary and multicast aliases also requires a
    /// token-ordered alias fence and any necessary inter-GPU synchronization.
    ///
    /// # Safety
    /// Every lane must address a live CUDA multicast mapping backed by all
    /// participants, with access enabled on an NVLink SHARP-capable NVSwitch.
    /// Ordinary device allocations cannot be reclassified as multicast memory.
    #[cuda_tile::op(name="cuda_tile.ptr_to_ptr", since="V13_5", params=["source"], pointer_attribute="multicast")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn ptr_with_attr_multicast<E: ElementType, const S: [i32; N]>(
        source: PointerTile<*mut E, S>,
    ) -> PointerTile<*mut E, S> {
        unreachable!()
    }

    /// Raw atomic view reduction with CUDA 13.5 inbounds promises.
    /// False entries preserve the behavior of [`atomic_red_view_raw`].
    ///
    /// # Safety
    /// All requirements of [`atomic_red_view_raw`] apply. Each true entry
    /// additionally promises that every accessed tile is in bounds on that axis.
    #[cuda_tile::op(name = "cuda_tile.atomic_red_view_tko", since = "V13_3")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn atomic_red_view_tko_with_inbounds<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        M: atomic::Mode,
        O: ordering::AtomicMode,
        Sc: scope::Mode,
    >(
        view: &V,
        value: Tile<E, S>,
        index: I,
        mode: M,
        memory_ordering: O,
        memory_scope: Sc,
        token: Option<Token>,
        inbounds: [bool; N],
    ) -> Token {
        unreachable!()
    }

    /// Load and reduce the corresponding tile from all multicast participants.
    /// Requires Tile IR 13.5, sm_100/103/107 and NVLink SHARP-capable NVSwitch.
    /// Float min/max accept f16/bf16; other float reductions accept Add only.
    ///
    /// # Safety
    /// The partition view must carry `ptr_attr<multicast>` and refer to live
    /// multicast storage with readable backing on every participant. Order
    /// conflicting accesses, retain all mappings through completion, and honor
    /// every true inbounds promise. Tokens do not synchronize independent GPUs.
    #[cuda_tile::op(name = "cuda_tile.multimem_load_reduce_view_tko", since = "V13_5")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn multimem_load_reduce_view_tko<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        R: multimem::Mode,
        O: ordering::LoadMode,
        Sc: scope::Mode,
    >(
        view: &V,
        index: I,
        reduction: R,
        memory_ordering: O,
        memory_scope: Sc,
        token: Option<Token>,
        inbounds: [bool; N],
        shape: Shape<S>,
    ) -> (Tile<E, S>, Token) {
        unreachable!()
    }

    /// Atomically combine a tile into every multicast participant's storage.
    /// Requires Tile IR 13.5 and sm_100/103/107. Floating point accepts Add only.
    ///
    /// # Safety
    /// The partition view must describe live writable multicast mappings on an
    /// NVLink SHARP-capable NVSwitch. All participants must agree on the memory
    /// protocol; retain mappings and honor inbounds promises through completion.
    #[cuda_tile::op(name = "cuda_tile.multimem_reduce_view_tko", since = "V13_5")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn multimem_reduce_view_tko<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        R: multimem::Mode,
        O: ordering::AtomicStoreMode,
        Sc: scope::Mode,
    >(
        view: &V,
        value: Tile<E, S>,
        index: I,
        reduction: R,
        memory_ordering: O,
        memory_scope: Sc,
        token: Option<Token>,
        inbounds: [bool; N],
    ) -> Token {
        unreachable!()
    }

    /// Store a tile to every multicast participant. Requires Tile IR 13.5 and
    /// sm_100/103/107.
    ///
    /// # Safety
    /// The partition view must describe live writable multicast mappings on an
    /// NVLink SHARP-capable NVSwitch. Prevent unordered conflicting accesses on
    /// every participant and honor all inbounds promises through completion.
    #[cuda_tile::op(name = "cuda_tile.multimem_store_view_tko", since = "V13_5")]
    #[cuda_tile::variadic_op(N = 6)]
    pub unsafe fn multimem_store_view_tko<
        E: ElementType,
        const S: [i32; N],
        V,
        I,
        O: ordering::StoreMode,
        Sc: scope::Mode,
    >(
        view: &V,
        value: Tile<E, S>,
        index: I,
        memory_ordering: O,
        memory_scope: Sc,
        token: Option<Token>,
        inbounds: [bool; N],
    ) -> Token {
        unreachable!()
    }
}
