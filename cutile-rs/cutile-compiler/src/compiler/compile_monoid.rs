/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Frontend lowering for the monoid-typed tile reductions: `t.reduce_axis::<D>(op)`
//! and `t.scan_axis::<D>(op, dir)`. Each recognizes a bare combine closure or a
//! named monoid, certifies or vouches the operand, and synthesizes the existing
//! `reduce_dim`/`scan` call that the op compilers already lower.
//!
//! The syn-to-symbolic bridge that feeds [`super::monoid_certify`] lives here as
//! well, keeping the pure algebra in `monoid_certify` free of `syn`.

use super::_function::CUDATileFunctionCompiler;
use super::_value::{CompilerContext, TileRustValue};
use super::tile_rust_type::TileRustType;
use crate::error::JITError;
use crate::generics::GenericVars;
use cutile_ir::ir::{BlockId, Module};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{parse_quote, Expr, Token};

/// How a certified inline combine lowers.
enum InlineLowering {
    /// A single combine region: seed with `identity` and run the original
    /// closure (arithmetic, lattice, and element-expressible conjugates such as
    /// harmonic).
    Direct { identity: Expr },
    /// Transport of structure: pre-map `pre` over the whole tile, reduce/scan the
    /// element-level base monoid seeded by `base_identity`, then post-map `post`
    /// over the result. Used when `pre`/`post` are tile ops with no element-level
    /// form (log-sum-exp).
    Conjugate {
        pre: &'static str,
        post: &'static str,
        base_identity: Expr,
    },
}

impl<'m> CUDATileFunctionCompiler<'m> {
    /// Recognize `t.reduce_axis::<DIM>(op)` where `op` is a bare combine closure
    /// or a named monoid, and lower it through the closure-reduce path: it is
    /// equivalent to `reduce_dim(t, DIM, identity, combine)`, which
    /// `compile_reduce_op` lowers (building the combine region and the reduced
    /// result shape). For a bare closure the identity is not supplied by the
    /// caller; it is solved while certifying the combine. Returns `None` for any
    /// other method or operand form so the normal path continues.
    pub(crate) fn compile_reduce_method(
        &self,
        module: &mut Module,
        block_id: BlockId,
        method_call: &syn::ExprMethodCall,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
        return_type: Option<TileRustType>,
    ) -> Result<Option<TileRustValue>, JITError> {
        if method_call.method != "reduce_axis" {
            return Ok(None);
        }
        let Some(turbofish) = &method_call.turbofish else {
            return self.jit_error_result(
                &method_call.method.span(),
                "`reduce_axis` needs an explicit axis, e.g. `reduce_axis::<1>(..)`",
            );
        };
        let dim_arg = turbofish.args.iter().find_map(|arg| match arg {
            syn::GenericArgument::Const(expr) => Some(expr.clone()),
            _ => None,
        });
        let Some(dim_arg) = dim_arg else {
            return self.jit_error_result(
                &method_call.method.span(),
                "`reduce_axis` axis must be a const generic, e.g. `reduce_axis::<1>(..)`",
            );
        };
        if method_call.args.len() != 1 {
            return Ok(None);
        }
        // A bare closure is certified (reduce needs a commutative monoid); a
        // named monoid is vouched through its trait impls.
        let receiver = &method_call.receiver;
        match &method_call.args[0] {
            Expr::Closure(_) => {
                let combine = method_call.args[0].clone();
                match self.certify_inline_monoid(
                    module,
                    block_id,
                    receiver,
                    &combine,
                    generic_vars,
                    ctx,
                    true,
                )? {
                    InlineLowering::Direct { identity } => self.lower_reduce_direct(
                        module,
                        block_id,
                        receiver,
                        &dim_arg,
                        &identity,
                        &combine,
                        generic_vars,
                        ctx,
                        return_type,
                    ),
                    InlineLowering::Conjugate {
                        pre,
                        post,
                        base_identity,
                    } => self.lower_reduce_conjugate(
                        module,
                        block_id,
                        receiver,
                        &dim_arg,
                        pre,
                        post,
                        &base_identity,
                        generic_vars,
                        ctx,
                        return_type,
                    ),
                }
            }
            Expr::Path(op_path) => {
                let Some((identity, combine)) = self.named_monoid_operands(
                    module,
                    block_id,
                    receiver,
                    op_path,
                    generic_vars,
                    ctx,
                    "reduce",
                )?
                else {
                    return Ok(None);
                };
                self.lower_reduce_direct(
                    module,
                    block_id,
                    receiver,
                    &dim_arg,
                    &identity,
                    &combine,
                    generic_vars,
                    ctx,
                    return_type,
                )
            }
            _ => Ok(None),
        }
    }

    /// Lower a direct reduce: `reduce_dim(receiver, dim, identity, combine)`,
    /// which `compile_reduce_op` turns into a single combine region.
    #[allow(clippy::too_many_arguments)]
    fn lower_reduce_direct(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        dim: &Expr,
        identity: &Expr,
        combine: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
        return_type: Option<TileRustType>,
    ) -> Result<Option<TileRustValue>, JITError> {
        let mut args: Punctuated<Expr, Token![,]> = Punctuated::new();
        args.push(receiver.clone());
        args.push(dim.clone());
        args.push(identity.clone());
        args.push(combine.clone());
        let synthesized = syn::ExprCall {
            attrs: Vec::new(),
            func: Box::new(parse_quote!(reduce_dim)),
            paren_token: syn::token::Paren::default(),
            args,
        };
        self.compile_reduce_op(
            module,
            block_id,
            &synthesized,
            generic_vars,
            ctx,
            return_type,
        )
    }

    /// Lower a conjugated reduce by transport of structure:
    /// `post(reduce_dim(pre(receiver), dim, base_identity, |a, b| a + b))`. The
    /// `pre`/`post` tile maps and the base `+` reuse the existing tile-op and
    /// reduce lowering, so no element-level transcendental is needed.
    #[allow(clippy::too_many_arguments)]
    fn lower_reduce_conjugate(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        dim: &Expr,
        pre: &str,
        post: &str,
        base_identity: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
        return_type: Option<TileRustType>,
    ) -> Result<Option<TileRustValue>, JITError> {
        // Pre-map `pre` over the tile, then reduce the base monoid over the
        // bound result. Binding the pre-mapped tile (rather than nesting
        // `pre(t)` inside `reduce_dim`) gives the base reduce a plain operand and
        // lets the pre-map carry the type hint the tile op needs.
        const PRE_VAR: &str = "__cutile_conjugate_premapped";
        let Some(premapped) =
            self.compile_tile_map(module, block_id, pre, receiver, generic_vars, ctx)?
        else {
            return Ok(None);
        };
        let previous = ctx.vars.insert(PRE_VAR.to_string(), premapped);

        let mut args: Punctuated<Expr, Token![,]> = Punctuated::new();
        args.push(syn::parse_str(PRE_VAR).expect("pre-map variable should parse"));
        args.push(dim.clone());
        args.push(base_identity.clone());
        args.push(Self::base_add_closure());
        let inner = syn::ExprCall {
            attrs: Vec::new(),
            func: Box::new(parse_quote!(reduce_dim)),
            paren_token: syn::token::Paren::default(),
            args,
        };
        let reduced =
            self.compile_reduce_op(module, block_id, &inner, generic_vars, ctx, return_type);
        match previous {
            Some(value) => {
                ctx.vars.insert(PRE_VAR.to_string(), value);
            }
            None => {
                ctx.vars.remove(PRE_VAR);
            }
        }

        let Some(reduced) = reduced? else {
            return Ok(None);
        };
        self.post_map(module, block_id, post, reduced, generic_vars, ctx)
    }

    /// Recognize `t.scan_axis::<DIM>(op, dir)` and lower it through the scan
    /// path: it is equivalent to `scan(t, DIM, dir, identity, combine)`, which
    /// `compile_scan_op` lowers (building the combine region; scan is
    /// shape-preserving). Returns `None` for any other method/operand form so
    /// the normal path continues.
    pub(crate) fn compile_scan_method(
        &self,
        module: &mut Module,
        block_id: BlockId,
        method_call: &syn::ExprMethodCall,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
    ) -> Result<Option<TileRustValue>, JITError> {
        if method_call.method != "scan_axis" {
            return Ok(None);
        }
        let Some(turbofish) = &method_call.turbofish else {
            return self.jit_error_result(
                &method_call.method.span(),
                "`scan_axis` needs an explicit axis, e.g. `scan_axis::<1>(.., dir)`",
            );
        };
        let dim_arg = turbofish.args.iter().find_map(|arg| match arg {
            syn::GenericArgument::Const(expr) => Some(expr.clone()),
            _ => None,
        });
        let Some(dim_arg) = dim_arg else {
            return self.jit_error_result(
                &method_call.method.span(),
                "`scan_axis` axis must be a const generic, e.g. `scan_axis::<1>(.., dir)`",
            );
        };
        if method_call.args.len() != 2 {
            return Ok(None);
        }
        let dir_arg = method_call.args[1].clone();
        // A bare closure is certified (scan preserves order, so associativity
        // suffices); a named monoid is vouched through its trait impls.
        let receiver = &method_call.receiver;
        match &method_call.args[0] {
            Expr::Closure(_) => {
                let combine = method_call.args[0].clone();
                match self.certify_inline_monoid(
                    module,
                    block_id,
                    receiver,
                    &combine,
                    generic_vars,
                    ctx,
                    false,
                )? {
                    InlineLowering::Direct { identity } => self.lower_scan_direct(
                        module,
                        block_id,
                        receiver,
                        &dim_arg,
                        &dir_arg,
                        &identity,
                        &combine,
                        generic_vars,
                        ctx,
                    ),
                    InlineLowering::Conjugate {
                        pre,
                        post,
                        base_identity,
                    } => self.lower_scan_conjugate(
                        module,
                        block_id,
                        receiver,
                        &dim_arg,
                        &dir_arg,
                        pre,
                        post,
                        &base_identity,
                        generic_vars,
                        ctx,
                    ),
                }
            }
            Expr::Path(op_path) => {
                let Some((identity, combine)) = self.named_monoid_operands(
                    module,
                    block_id,
                    receiver,
                    op_path,
                    generic_vars,
                    ctx,
                    "scan",
                )?
                else {
                    return Ok(None);
                };
                self.lower_scan_direct(
                    module,
                    block_id,
                    receiver,
                    &dim_arg,
                    &dir_arg,
                    &identity,
                    &combine,
                    generic_vars,
                    ctx,
                )
            }
            _ => Ok(None),
        }
    }

    /// Lower a direct scan: `scan(receiver, dim, dir, identity, combine)`.
    #[allow(clippy::too_many_arguments)]
    fn lower_scan_direct(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        dim: &Expr,
        dir: &Expr,
        identity: &Expr,
        combine: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
    ) -> Result<Option<TileRustValue>, JITError> {
        let mut args: Punctuated<Expr, Token![,]> = Punctuated::new();
        args.push(receiver.clone());
        args.push(dim.clone());
        args.push(dir.clone());
        args.push(identity.clone());
        args.push(combine.clone());
        let synthesized = syn::ExprCall {
            attrs: Vec::new(),
            func: Box::new(parse_quote!(scan)),
            paren_token: syn::token::Paren::default(),
            args,
        };
        self.compile_scan_op(module, block_id, &synthesized, generic_vars, ctx)
    }

    /// Lower a conjugated scan by transport of structure (a φ-conjugated scan
    /// telescopes just as the reduce does):
    /// `post(scan(pre(receiver), dim, dir, base_identity, |a, b| a + b))`.
    #[allow(clippy::too_many_arguments)]
    fn lower_scan_conjugate(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        dim: &Expr,
        dir: &Expr,
        pre: &str,
        post: &str,
        base_identity: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
    ) -> Result<Option<TileRustValue>, JITError> {
        const PRE_VAR: &str = "__cutile_conjugate_premapped";
        let Some(premapped) =
            self.compile_tile_map(module, block_id, pre, receiver, generic_vars, ctx)?
        else {
            return Ok(None);
        };
        let previous = ctx.vars.insert(PRE_VAR.to_string(), premapped);

        let mut args: Punctuated<Expr, Token![,]> = Punctuated::new();
        args.push(syn::parse_str(PRE_VAR).expect("pre-map variable should parse"));
        args.push(dim.clone());
        args.push(dir.clone());
        args.push(base_identity.clone());
        args.push(Self::base_add_closure());
        let inner = syn::ExprCall {
            attrs: Vec::new(),
            func: Box::new(parse_quote!(scan)),
            paren_token: syn::token::Paren::default(),
            args,
        };
        let scanned = self.compile_scan_op(module, block_id, &inner, generic_vars, ctx);
        match previous {
            Some(value) => {
                ctx.vars.insert(PRE_VAR.to_string(), value);
            }
            None => {
                ctx.vars.remove(PRE_VAR);
            }
        }

        let Some(scanned) = scanned? else {
            return Ok(None);
        };
        self.post_map(module, block_id, post, scanned, generic_vars, ctx)
    }

    /// Compile a tile-level map `op(operand)` (`exp`/`log`). The op's return type
    /// equals the operand tile's type, which the op's return-type inference needs
    /// since there is no surrounding type annotation to read it from.
    fn compile_tile_map(
        &self,
        module: &mut Module,
        block_id: BlockId,
        op: &str,
        operand: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
    ) -> Result<Option<TileRustValue>, JITError> {
        let Some(operand_value) =
            self.compile_expression(module, block_id, operand, generic_vars, ctx, None)?
        else {
            return Ok(None);
        };
        let ty = operand_value.ty.clone();
        let call = Self::map_call(op, operand);
        self.compile_expression(module, block_id, &call, generic_vars, ctx, Some(ty))
    }

    /// Apply a tile-level post-map `post(reduced)` by binding the reduced result
    /// to a synthetic variable and compiling the call. The map preserves the
    /// tile's type, so the reduced value's own type is the return-type hint.
    /// Restores the variable table afterwards so the synthetic name never escapes.
    fn post_map(
        &self,
        module: &mut Module,
        block_id: BlockId,
        post: &str,
        reduced: TileRustValue,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
    ) -> Result<Option<TileRustValue>, JITError> {
        const TMP: &str = "__cutile_conjugate_reduced";
        let ty = reduced.ty.clone();
        let previous = ctx.vars.insert(TMP.to_string(), reduced);
        let tmp_operand: Expr = syn::parse_str(TMP).expect("post-map operand should parse");
        let post_expr = Self::map_call(post, &tmp_operand);
        let result =
            self.compile_expression(module, block_id, &post_expr, generic_vars, ctx, Some(ty));
        match previous {
            Some(value) => {
                ctx.vars.insert(TMP.to_string(), value);
            }
            None => {
                ctx.vars.remove(TMP);
            }
        }
        result
    }

    /// Build the call for a tile-level map on `arg`. Most maps take a single
    /// operand (`exp(x)`, `log(x)`, `log2(x)`); `exp2` additionally takes an
    /// `ftz` mode, so it is spelled `exp2(x, ftz::Disabled)` (no flush-to-zero).
    fn map_call(func_name: &str, arg: &Expr) -> Expr {
        let func: Expr = syn::parse_str(func_name).expect("map function name should parse");
        let mut args: Punctuated<Expr, Token![,]> = Punctuated::new();
        args.push(arg.clone());
        if func_name == "exp2" {
            args.push(syn::parse_str("ftz::Disabled").expect("ftz mode should parse"));
        }
        Expr::Call(syn::ExprCall {
            attrs: Vec::new(),
            func: Box::new(func),
            paren_token: syn::token::Paren::default(),
            args,
        })
    }

    /// The base combine `|a, b| a + b` for an additive conjugation.
    fn base_add_closure() -> Expr {
        syn::parse_str("|a, b| a + b").expect("base combine should parse")
    }

    /// Certify a bare combine closure and return how it lowers: a `Direct`
    /// single-region reduce/scan with a solved identity, or a `Conjugate`
    /// three-stage composition for transport-of-structure monoids.
    /// `require_commutative` is set for `reduce_axis` (an unordered tree
    /// reduction); `scan_axis` leaves it unset (order-preserving).
    fn certify_inline_monoid(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        combine: &Expr,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
        require_commutative: bool,
    ) -> Result<InlineLowering, JITError> {
        // Element type from the receiver tile.
        let recv = self
            .compile_expression(module, block_id, receiver, generic_vars, ctx, None)?
            .ok_or_else(|| {
                self.jit_error(&receiver.span(), "could not resolve the receiver tile")
            })?;
        let elem = recv
            .ty
            .type_instance
            .get_rust_element_instance_ty()
            .ok_or_else(|| {
                self.jit_error(&receiver.span(), "could not resolve the element type")
            })?;
        let kind = Self::elem_kind(&elem).ok_or_else(|| {
            self.jit_error(
                &receiver.span(),
                &format!("inline monoid is not supported for element type `{elem}`"),
            )
        })?;
        // Combine closure `|a, b| ..` to a symbolic expression.
        let Expr::Closure(closure) = combine else {
            return Err(self.jit_error(
                &combine.span(),
                "inline monoid combine must be a closure `|a, b| ..`",
            ));
        };
        let (pa, pb) = Self::closure_params(closure).ok_or_else(|| {
            self.jit_error(
                &combine.span(),
                "inline monoid combine must take two parameters",
            )
        })?;
        let sym = Self::expr_to_sym(&closure.body, &pa, &pb).ok_or_else(|| {
            self.jit_error(
                &combine.span(),
                "cannot certify this combine as a monoid; implement `Monoid` for a named type instead",
            )
        })?;
        use super::monoid_certify::Classification;
        Ok(match super::monoid_certify::classify(&sym, kind) {
            Classification::CommutativeMonoid { identity } => InlineLowering::Direct {
                identity: Self::identity_expr(identity),
            },
            // A conjugation is commutative (its base is `+`), so it is admitted for
            // both reduce and scan, and lowers through the three-stage path.
            Classification::ConjugateMonoid { conjugation, .. } => InlineLowering::Conjugate {
                pre: Self::conj_map_name(conjugation.pre),
                post: Self::conj_map_name(conjugation.post),
                base_identity: Self::identity_expr(conjugation.base_identity),
            },
            // A plain monoid is fine for an order-preserving scan, but not for an
            // unordered tree reduction.
            Classification::Monoid { identity } => {
                if require_commutative {
                    return Err(self.jit_error(
                        &combine.span(),
                        "combine is not commutative; `reduce_axis` needs a commutative monoid \
                         (use `scan_axis` for an order-preserving scan)",
                    ));
                }
                InlineLowering::Direct {
                    identity: Self::identity_expr(identity),
                }
            }
            Classification::Semigroup => {
                return Err(self.jit_error(
                    &combine.span(),
                    &format!(
                        "combine has no identity in `{elem}`, so it is a semigroup, not a monoid"
                    ),
                ));
            }
            Classification::NotAssociative => {
                return Err(self.jit_error(
                    &combine.span(),
                    "combine is not associative, so it is not a valid monoid",
                ));
            }
            Classification::Unknown => {
                return Err(self.jit_error(
                    &combine.span(),
                    "cannot certify this combine as a monoid; implement `Monoid` for a named \
                     type instead",
                ));
            }
        })
    }

    /// The tile-level function name for a conjugation map.
    fn conj_map_name(map: super::monoid_certify::ConjMap) -> &'static str {
        use super::monoid_certify::ConjMap;
        match map {
            ConjMap::Exp => "exp",
            ConjMap::Log => "log",
            ConjMap::Exp2 => "exp2",
            ConjMap::Log2 => "log2",
        }
    }

    /// Vouch a named monoid operand (`Sum`, `Max`, ...) by synthesizing its
    /// `(identity, combine)` exprs from its trait impls: `<Op as Monoid<E>>::IDENTITY`
    /// and `|a, b| <Op as Semigroup<E>>::combine(a, b)`, with `E` the receiver's
    /// element type. `op_label` names the operation (`"reduce"`/`"scan"`) in
    /// parse-error messages. Returns `Ok(None)` when the operand or receiver is not
    /// a form this path handles, so the caller falls through to the normal path.
    fn named_monoid_operands(
        &self,
        module: &mut Module,
        block_id: BlockId,
        receiver: &Expr,
        op_path: &syn::ExprPath,
        generic_vars: &GenericVars,
        ctx: &mut CompilerContext,
        op_label: &str,
    ) -> Result<Option<(Expr, Expr)>, JITError> {
        let Some(op_name) = op_path.path.segments.last().map(|s| s.ident.to_string()) else {
            return Ok(None);
        };
        // The element type comes from the receiver tile. Compiling a variable
        // receiver just resolves the existing value (no new op).
        let Some(recv) =
            self.compile_expression(module, block_id, receiver, generic_vars, ctx, None)?
        else {
            return Ok(None);
        };
        let Some(elem) = recv.ty.type_instance.get_rust_element_instance_ty() else {
            return Ok(None);
        };
        let identity: Expr = syn::parse_str(&format!("<{op_name} as Monoid<{elem}>>::IDENTITY"))
            .map_err(|e| JITError::Generic(format!("{op_label} monoid identity: {e}")))?;
        let combine: Expr = syn::parse_str(&format!(
            "|a, b| <{op_name} as Semigroup<{elem}>>::combine(a, b)"
        ))
        .map_err(|e| JITError::Generic(format!("{op_label} monoid combine: {e}")))?;
        Ok(Some((identity, combine)))
    }

    /// The two parameter names of a two-argument closure, or `None`.
    fn closure_params(closure: &syn::ExprClosure) -> Option<(String, String)> {
        fn pat_ident(p: &syn::Pat) -> Option<String> {
            match p {
                syn::Pat::Ident(pi) => Some(pi.ident.to_string()),
                syn::Pat::Type(pt) => pat_ident(&pt.pat),
                _ => None,
            }
        }
        let mut it = closure.inputs.iter();
        let a = pat_ident(it.next()?)?;
        let b = pat_ident(it.next()?)?;
        if it.next().is_some() {
            return None;
        }
        Some((a, b))
    }

    /// Translate a combine-closure body into a `monoid_certify::Sym` over the
    /// two operands `pa`/`pb`, or `None` for a shape the certifier cannot read.
    fn expr_to_sym(e: &Expr, pa: &str, pb: &str) -> Option<super::monoid_certify::Sym> {
        use super::monoid_certify::Sym;
        match e {
            Expr::Paren(p) => Self::expr_to_sym(&p.expr, pa, pb),
            Expr::Group(g) => Self::expr_to_sym(&g.expr, pa, pb),
            Expr::Path(p) => {
                let id = p.path.get_ident()?.to_string();
                if id == pa {
                    Some(Sym::VarA)
                } else if id == pb {
                    Some(Sym::VarB)
                } else {
                    None
                }
            }
            Expr::Lit(l) => Some(Sym::Const(Self::lit_to_rational(&l.lit)?)),
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
                Some(Sym::Neg(Box::new(Self::expr_to_sym(&u.expr, pa, pb)?)))
            }
            Expr::Binary(b) => {
                let l = Box::new(Self::expr_to_sym(&b.left, pa, pb)?);
                let r = Box::new(Self::expr_to_sym(&b.right, pa, pb)?);
                match b.op {
                    syn::BinOp::Add(_) => Some(Sym::Add(l, r)),
                    syn::BinOp::Sub(_) => Some(Sym::Sub(l, r)),
                    syn::BinOp::Mul(_) => Some(Sym::Mul(l, r)),
                    syn::BinOp::Div(_) => {
                        // Normalize `1 / x` to a reciprocal so the harmonic-mean
                        // conjugation template can match.
                        if let Sym::Const(c) = l.as_ref() {
                            if c.num == 1 && c.den == 1 {
                                return Some(Sym::Recip(r));
                            }
                        }
                        Some(Sym::Div(l, r))
                    }
                    syn::BinOp::BitAnd(_) => Some(Sym::BitAnd(l, r)),
                    syn::BinOp::BitOr(_) => Some(Sym::BitOr(l, r)),
                    syn::BinOp::BitXor(_) => Some(Sym::BitXor(l, r)),
                    _ => None,
                }
            }
            Expr::Call(call) => {
                let name = match &*call.func {
                    Expr::Path(p) => p.path.segments.last()?.ident.to_string(),
                    _ => return None,
                };
                let arg = |i: usize| Self::expr_to_sym(&call.args[i], pa, pb);
                match (name.as_str(), call.args.len()) {
                    ("max", 2) => Some(Sym::Max(Box::new(arg(0)?), Box::new(arg(1)?))),
                    ("min", 2) => Some(Sym::Min(Box::new(arg(0)?), Box::new(arg(1)?))),
                    ("exp", 1) => Some(Sym::Exp(Box::new(arg(0)?))),
                    ("log" | "ln", 1) => Some(Sym::Log(Box::new(arg(0)?))),
                    ("exp2", 1) => Some(Sym::Exp2(Box::new(arg(0)?))),
                    ("log2", 1) => Some(Sym::Log2(Box::new(arg(0)?))),
                    _ => None,
                }
            }
            Expr::MethodCall(m) => {
                let recv = Self::expr_to_sym(&m.receiver, pa, pb);
                match (m.method.to_string().as_str(), m.args.len()) {
                    ("max", 1) => Some(Sym::Max(
                        Box::new(recv?),
                        Box::new(Self::expr_to_sym(&m.args[0], pa, pb)?),
                    )),
                    ("min", 1) => Some(Sym::Min(
                        Box::new(recv?),
                        Box::new(Self::expr_to_sym(&m.args[0], pa, pb)?),
                    )),
                    ("exp", 0) => Some(Sym::Exp(Box::new(recv?))),
                    ("ln" | "log", 0) => Some(Sym::Log(Box::new(recv?))),
                    ("exp2", 0) => Some(Sym::Exp2(Box::new(recv?))),
                    ("log2", 0) => Some(Sym::Log2(Box::new(recv?))),
                    ("recip", 0) => Some(Sym::Recip(Box::new(recv?))),
                    ("powi" | "powf", 1) => Some(Sym::Pow(
                        Box::new(recv?),
                        Self::expr_to_rational(&m.args[0])?,
                    )),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn lit_to_rational(lit: &syn::Lit) -> Option<super::monoid_certify::Rational> {
        use super::monoid_certify::Rational;
        match lit {
            syn::Lit::Int(i) => Some(Rational::int(i.base10_parse::<i128>().ok()?)),
            syn::Lit::Float(f) => Self::decimal_str_to_rational(f.base10_digits()),
            _ => None,
        }
    }

    fn expr_to_rational(e: &Expr) -> Option<super::monoid_certify::Rational> {
        use super::monoid_certify::Rational;
        match e {
            Expr::Lit(l) => Self::lit_to_rational(&l.lit),
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
                let r = Self::expr_to_rational(&u.expr)?;
                Some(Rational::new(-r.num, r.den))
            }
            Expr::Paren(p) => Self::expr_to_rational(&p.expr),
            _ => None,
        }
    }

    /// Parse a plain decimal string (`"0.5"`, `"2"`, `"2.0"`) into an exact
    /// rational. Rejects exponent/other forms (returns `None`).
    fn decimal_str_to_rational(s: &str) -> Option<super::monoid_certify::Rational> {
        use super::monoid_certify::Rational;
        let (int_part, frac_part) = match s.split_once('.') {
            Some((i, f)) => (i, f),
            None => (s, ""),
        };
        if int_part.is_empty() && frac_part.is_empty() {
            return None;
        }
        if !int_part.chars().all(|c| c.is_ascii_digit())
            || !frac_part.chars().all(|c| c.is_ascii_digit())
        {
            return None;
        }
        let digits = format!("{int_part}{frac_part}");
        let num: i128 = digits.parse().ok()?;
        let den: i128 = 10_i128.checked_pow(frac_part.len() as u32)?;
        Some(Rational::new(num, den))
    }

    fn elem_kind(elem: &str) -> Option<super::monoid_certify::ElemKind> {
        use super::monoid_certify::ElemKind::*;
        Some(match elem {
            "f16" => F16,
            "bf16" => BF16,
            "f32" => F32,
            "f64" => F64,
            "i8" => I8,
            "i16" => I16,
            "i32" => I32,
            "i64" => I64,
            "u8" => U8,
            "u16" => U16,
            "u32" => U32,
            "u64" => U64,
            _ => return None,
        })
    }

    /// Spell a solved identity as an expression the reduce/scan identity reader
    /// (`reduce_identity_f64`/`_i64`) evaluates: `0`/`1` literals, the
    /// `NEG_INFINITY`/`INFINITY`/`LEAST`/`GREATEST` keywords, or a literal.
    fn identity_expr(iv: super::monoid_certify::IdentityValue) -> Expr {
        use super::monoid_certify::IdentityValue::*;
        let s = match iv {
            Zero => "0".to_string(),
            One => "1".to_string(),
            NegInf => "NEG_INFINITY".to_string(),
            PosInf => "INFINITY".to_string(),
            TypeMin => "LEAST".to_string(),
            TypeMax => "GREATEST".to_string(),
            Int(k) => k.to_string(),
            Float(x) => {
                let r = format!("{x}");
                if r.contains('.') || r.contains('e') {
                    r
                } else {
                    format!("{r}.0")
                }
            }
        };
        syn::parse_str(&s).expect("identity expression should parse")
    }
}
