// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Structural certification of scalar "combine" expressions.
//!
//! Given a symbolic binary operator written over the two operands `a` and `b`,
//! this module decides whether the operator forms a monoid (or commutative
//! monoid) and, when it does, what its two-sided identity is.
//!
//! The decision is made by *recognition*, not by a general-purpose solver:
//!
//! * The arithmetic family `{+, -, *, constant-division, negation, integer
//!   powers}` is expanded into a canonical multivariate polynomial. Polynomial
//!   equality exactly decides associativity, commutativity, and the identity
//!   for this family.
//! * A bare lattice operation (`max`/`min`) is recognized directly.
//! * A handful of "transport of structure" templates recognize operators of the
//!   form `outer(inner(wrap(a), wrap(b)))` where `(outer, wrap)` is an inverse
//!   pair and `inner` is a known monoid. The composite inherits associativity
//!   and the identity from `inner`.
//!
//! Anything outside these shapes is reported as "not provable" (a semigroup
//! with no detected structure), never guessed. A brute-force evaluator is
//! provided purely as a test oracle; it is never consulted by `classify`.

use std::collections::BTreeMap;

/// A symbolic scalar expression over the combine operands.
///
/// `VarA` and `VarB` are the two operands of the combine. `VarC` is reserved
/// for the internal associativity rewrite and is never expected in a
/// user-supplied expression.
#[derive(Clone, Debug, PartialEq)]
pub enum Sym {
    Const(Rational),
    VarA,
    VarB,
    VarC,
    Add(Box<Sym>, Box<Sym>),
    Sub(Box<Sym>, Box<Sym>),
    Mul(Box<Sym>, Box<Sym>),
    Div(Box<Sym>, Box<Sym>),
    Neg(Box<Sym>),
    Recip(Box<Sym>),
    Exp(Box<Sym>),
    Log(Box<Sym>),
    Exp2(Box<Sym>),
    Log2(Box<Sym>),
    Pow(Box<Sym>, Rational),
    Max(Box<Sym>, Box<Sym>),
    Min(Box<Sym>, Box<Sym>),
    BitAnd(Box<Sym>, Box<Sym>),
    BitOr(Box<Sym>, Box<Sym>),
    BitXor(Box<Sym>, Box<Sym>),
}

/// An exact rational number, kept normalized: `den > 0`, reduced by `gcd`, and
/// `0` stored as `0/1`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rational {
    pub num: i128,
    pub den: i128,
}

/// The element type the combine will run over. Governs which identity values
/// are representable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ElementKind {
    F16,
    BF16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

/// A representable identity element.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum IdentityValue {
    Zero,
    One,
    NegInf,
    PosInf,
    TypeMin,
    TypeMax,
    Int(i128),
    Float(f64),
}

/// The verdict for a combine over a particular element type.
///
/// The variants distinguish a *disproof* (`NotAssociative`) from an *unknown*
/// (`Unknown`, outside the fragment this module decides) — a plain boolean
/// would conflate the two. Commutativity matters only for the monoid cases
/// (`reduce` needs a commutative monoid, `scan` any monoid), so it is a variant
/// distinction there and is not tracked for the cases no consumer acts on.
#[derive(Clone, Debug, PartialEq)]
pub enum Classification {
    /// Proven associative and commutative, with this in-type identity.
    CommutativeMonoid { identity: IdentityValue },
    /// Proven a commutative monoid by transport of structure: the combine has the
    /// form `post(pre(a) + pre(b))` for a tile-level bijection `pre` whose inverse
    /// is `post`. It lowers as a three-stage composition (pre-map the tile, reduce
    /// the base monoid, post-map the result) rather than a single combine region,
    /// since `pre`/`post` are tile ops with no element-level form. `identity` is
    /// the overall monoid identity `post(base_identity)`.
    ConjugateMonoid {
        identity: IdentityValue,
        conjugation: Conjugation,
    },
    /// Proven associative, with this in-type identity, but not commutative.
    Monoid { identity: IdentityValue },
    /// Proven associative, but with no in-type identity (a semigroup).
    Semigroup,
    /// Proven not associative.
    NotAssociative,
    /// Outside the fragment this module decides — neither proven nor disproven.
    Unknown,
}

/// A transport-of-structure decomposition of a conjugated monoid
/// `post(pre(a) ⊕ pre(b))`: the tile-level maps `pre`/`post` and the
/// element-level base monoid `⊕` that the reduction runs in its region.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Conjugation {
    /// `pre` (φ), mapped over the whole tile before the reduction.
    pub pre: ConjugateMap,
    /// `post` (φ⁻¹), mapped over the reduced result.
    pub post: ConjugateMap,
    /// The base monoid combined element-wise in the reduction region.
    pub base: ConjugateBase,
    /// The base monoid's identity, seeding the reduction.
    pub base_identity: IdentityValue,
}

/// A tile-level element-wise map usable as a conjugation `pre`/`post`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConjugateMap {
    Exp,
    Log,
    Exp2,
    Log2,
}

/// The base monoid combined under a conjugation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConjugateBase {
    Add,
}

// ---------------------------------------------------------------------------
// Rational arithmetic
// ---------------------------------------------------------------------------

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rational {
    /// Build a normalized rational. Panics on a zero denominator.
    pub fn new(num: i128, den: i128) -> Self {
        assert!(den != 0, "zero denominator");
        let (mut n, mut d) = (num, den);
        if d < 0 {
            n = -n;
            d = -d;
        }
        let g = gcd(n, d);
        let g = if g == 0 { 1 } else { g };
        Rational {
            num: n / g,
            den: d / g,
        }
    }

    /// A whole number as a rational.
    pub fn int(n: i128) -> Self {
        Rational::new(n, 1)
    }
    fn zero() -> Self {
        Rational::new(0, 1)
    }
    fn one() -> Self {
        Rational::new(1, 1)
    }

    fn add(self, o: Rational) -> Rational {
        Rational::new(self.num * o.den + o.num * self.den, self.den * o.den)
    }
    fn mul(self, o: Rational) -> Rational {
        Rational::new(self.num * o.num, self.den * o.den)
    }
    fn neg(self) -> Rational {
        Rational::new(-self.num, self.den)
    }

    fn is_zero(self) -> bool {
        self.num == 0
    }
    fn is_one(self) -> bool {
        self.num == 1 && self.den == 1
    }
    fn is_integer(self) -> bool {
        self.den == 1
    }
    fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

// ---------------------------------------------------------------------------
// Multivariate polynomials over A (0), B (1), C (2)
// ---------------------------------------------------------------------------

/// A monomial: sorted `(var-index, power)` pairs, each variable at most once,
/// every power positive. The empty vector is the constant monomial.
type Monomial = Vec<(u8, u32)>;

/// A polynomial as a map from monomial to coefficient. Zero coefficients are
/// never stored, so equality of maps is equality of polynomials.
type Poly = BTreeMap<Monomial, Rational>;

fn poly_insert(p: &mut Poly, m: Monomial, c: Rational) {
    if c.is_zero() {
        return;
    }
    let sum = p.get(&m).copied().unwrap_or_else(Rational::zero).add(c);
    // Keep the map free of zero coefficients so map equality is exact equality.
    if sum.is_zero() {
        p.remove(&m);
    } else {
        p.insert(m, sum);
    }
}

fn poly_const(r: Rational) -> Poly {
    let mut p = Poly::new();
    poly_insert(&mut p, vec![], r);
    p
}

fn poly_var(i: u8) -> Poly {
    let mut p = Poly::new();
    poly_insert(&mut p, vec![(i, 1)], Rational::one());
    p
}

fn poly_add(a: &Poly, b: &Poly) -> Poly {
    let mut out = a.clone();
    for (m, c) in b {
        poly_insert(&mut out, m.clone(), *c);
    }
    out
}

fn poly_neg(a: &Poly) -> Poly {
    let mut out = Poly::new();
    for (m, c) in a {
        poly_insert(&mut out, m.clone(), c.neg());
    }
    out
}

fn poly_sub(a: &Poly, b: &Poly) -> Poly {
    poly_add(a, &poly_neg(b))
}

/// Merge two monomials by summing the powers of shared variables.
fn mono_mul(a: &Monomial, b: &Monomial) -> Monomial {
    let mut map: BTreeMap<u8, u32> = BTreeMap::new();
    for &(v, p) in a.iter().chain(b.iter()) {
        *map.entry(v).or_insert(0) += p;
    }
    map.into_iter().collect()
}

fn poly_mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (ma, ca) in a {
        for (mb, cb) in b {
            poly_insert(&mut out, mono_mul(ma, mb), ca.mul(*cb));
        }
    }
    out
}

/// Expand a symbolic expression into a polynomial, or `None` if it leaves the
/// polynomial family (transcendentals, lattice ops, non-constant division,
/// negative or fractional powers).
///
/// `allow_div` must be set only for floating-point element types. Division by a
/// constant is modeled as multiplication by the exact rational reciprocal,
/// which is faithful for reals but not for integers, where division truncates
/// (`(a / 2) * 2 != a`). For integer element types, any division leaves the
/// polynomial family so the combine is not certified from this normal form.
fn to_poly(f: &Sym, allow_div: bool) -> Option<Poly> {
    Some(match f {
        Sym::Const(r) => poly_const(*r),
        Sym::VarA => poly_var(0),
        Sym::VarB => poly_var(1),
        Sym::VarC => poly_var(2),
        Sym::Add(x, y) => poly_add(&to_poly(x, allow_div)?, &to_poly(y, allow_div)?),
        Sym::Sub(x, y) => poly_sub(&to_poly(x, allow_div)?, &to_poly(y, allow_div)?),
        Sym::Mul(x, y) => poly_mul(&to_poly(x, allow_div)?, &to_poly(y, allow_div)?),
        Sym::Neg(x) => poly_neg(&to_poly(x, allow_div)?),
        Sym::Div(x, y) => {
            if !allow_div {
                return None;
            }
            let py = to_poly(y, allow_div)?;
            // Division is polynomial only by a non-zero constant.
            let c = poly_as_const(&py)?;
            if c.is_zero() {
                return None;
            }
            let inv = Rational::new(c.den, c.num);
            poly_mul(&to_poly(x, allow_div)?, &poly_const(inv))
        }
        Sym::Pow(x, p) => {
            if !p.is_integer() || p.num < 0 {
                return None;
            }
            let base = to_poly(x, allow_div)?;
            let mut acc = poly_const(Rational::one());
            for _ in 0..p.num {
                acc = poly_mul(&acc, &base);
            }
            acc
        }
        Sym::Recip(_)
        | Sym::Exp(_)
        | Sym::Log(_)
        | Sym::Exp2(_)
        | Sym::Log2(_)
        | Sym::Max(_, _)
        | Sym::Min(_, _)
        | Sym::BitAnd(_, _)
        | Sym::BitOr(_, _)
        | Sym::BitXor(_, _) => return None,
    })
}

/// If a polynomial is a bare constant, return it (zero polynomial => 0).
fn poly_as_const(p: &Poly) -> Option<Rational> {
    if p.is_empty() {
        return Some(Rational::zero());
    }
    if p.len() == 1 {
        if let Some(c) = p.get(&vec![]) {
            return Some(*c);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Substitution and the associativity rewrite
// ---------------------------------------------------------------------------

/// Replace every `VarA` with `a` and every `VarB` with `b`, leaving `VarC`
/// untouched.
fn subst(f: &Sym, a: &Sym, b: &Sym) -> Sym {
    match f {
        Sym::Const(r) => Sym::Const(*r),
        Sym::VarA => a.clone(),
        Sym::VarB => b.clone(),
        Sym::VarC => Sym::VarC,
        Sym::Add(x, y) => Sym::Add(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::Sub(x, y) => Sym::Sub(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::Mul(x, y) => Sym::Mul(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::Div(x, y) => Sym::Div(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::Neg(x) => Sym::Neg(Box::new(subst(x, a, b))),
        Sym::Recip(x) => Sym::Recip(Box::new(subst(x, a, b))),
        Sym::Exp(x) => Sym::Exp(Box::new(subst(x, a, b))),
        Sym::Log(x) => Sym::Log(Box::new(subst(x, a, b))),
        Sym::Exp2(x) => Sym::Exp2(Box::new(subst(x, a, b))),
        Sym::Log2(x) => Sym::Log2(Box::new(subst(x, a, b))),
        Sym::Pow(x, p) => Sym::Pow(Box::new(subst(x, a, b)), *p),
        Sym::Max(x, y) => Sym::Max(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::Min(x, y) => Sym::Min(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::BitAnd(x, y) => Sym::BitAnd(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::BitOr(x, y) => Sym::BitOr(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
        Sym::BitXor(x, y) => Sym::BitXor(Box::new(subst(x, a, b)), Box::new(subst(y, a, b))),
    }
}

// ---------------------------------------------------------------------------
// Identity solving for the polynomial family
// ---------------------------------------------------------------------------

/// Split a polynomial by the power of `var`, returning, for each power, the
/// polynomial formed by the remaining variables.
fn group_by_var(p: &Poly, var: u8) -> BTreeMap<u32, Poly> {
    let mut out: BTreeMap<u32, Poly> = BTreeMap::new();
    for (m, c) in p {
        let mut power = 0u32;
        let mut rest: Monomial = Vec::new();
        for &(v, pw) in m {
            if v == var {
                power = pw;
            } else {
                rest.push((v, pw));
            }
        }
        poly_insert(out.entry(power).or_default(), rest, *c);
    }
    out
}

/// View a polynomial that uses only `var` (plus constants) as a dense vector of
/// coefficients indexed by power. `None` if any other variable appears.
fn univar(p: &Poly, var: u8) -> Option<Vec<Rational>> {
    let mut coeffs: Vec<Rational> = Vec::new();
    for (m, c) in p {
        let power = match m.as_slice() {
            [] => 0u32,
            [(v, pw)] if *v == var => *pw,
            _ => return None,
        };
        let idx = power as usize;
        if coeffs.len() <= idx {
            coeffs.resize(idx + 1, Rational::zero());
        }
        coeffs[idx] = coeffs[idx].add(*c);
    }
    Some(coeffs)
}

/// Drop trailing (high-order) zero coefficients.
fn trim(mut c: Vec<Rational>) -> Vec<Rational> {
    while c.last().map(|r| r.is_zero()).unwrap_or(false) {
        c.pop();
    }
    c
}

fn eval_univar(coeffs: &[Rational], e: Rational) -> Rational {
    let mut acc = Rational::zero();
    let mut pow = Rational::one();
    for c in coeffs {
        acc = acc.add(c.mul(pow));
        pow = pow.mul(e);
    }
    acc
}

/// Solve `f(a, e) = a` and `f(e, a) = a` simultaneously for a constant `e`.
///
/// `p` is the polynomial of `f(a, b)`. Returns the unique rational identity, or
/// `None` if there is no constant two-sided identity.
fn solve_identity_value(p: &Poly) -> Option<Rational> {
    let mut constraints: Vec<Vec<Rational>> = Vec::new();

    // Right identity: f(a, e) - a = 0 for all a. Group by the power of A; each
    // coefficient (a polynomial in B) must vanish at B = e.
    let d_right = poly_sub(p, &poly_var(0));
    for (_power, coeff) in group_by_var(&d_right, 0) {
        constraints.push(univar(&coeff, 1)?);
    }

    // Left identity: f(e, a) - a = 0 for all a. Group by the power of B; each
    // coefficient (a polynomial in A) must vanish at A = e.
    let d_left = poly_sub(p, &poly_var(1));
    for (_power, coeff) in group_by_var(&d_left, 1) {
        constraints.push(univar(&coeff, 0)?);
    }

    let mut candidate: Option<Rational> = None;
    let mut nonlinear: Vec<Vec<Rational>> = Vec::new();

    for c in constraints {
        let c = trim(c);
        match c.len() {
            0 => {}           // identically zero: no information
            1 => return None, // nonzero constant: unsatisfiable
            2 => {
                // c0 + c1 * e = 0  =>  e = -c0 / c1
                let root = Rational::new(-c[0].num * c[1].den, c[0].den * c[1].num);
                match candidate {
                    None => candidate = Some(root),
                    Some(prev) if prev != root => return None,
                    _ => {}
                }
            }
            _ => nonlinear.push(c),
        }
    }

    let e = candidate?;
    for c in &nonlinear {
        if !eval_univar(c, e).is_zero() {
            return None;
        }
    }
    Some(e)
}

// ---------------------------------------------------------------------------
// Element-type helpers
// ---------------------------------------------------------------------------

fn is_float(elem: ElementKind) -> bool {
    matches!(
        elem,
        ElementKind::F16 | ElementKind::BF16 | ElementKind::F32 | ElementKind::F64
    )
}

fn int_range(elem: ElementKind) -> Option<(i128, i128)> {
    Some(match elem {
        ElementKind::I8 => (i8::MIN as i128, i8::MAX as i128),
        ElementKind::I16 => (i16::MIN as i128, i16::MAX as i128),
        ElementKind::I32 => (i32::MIN as i128, i32::MAX as i128),
        ElementKind::I64 => (i64::MIN as i128, i64::MAX as i128),
        ElementKind::U8 => (0, u8::MAX as i128),
        ElementKind::U16 => (0, u16::MAX as i128),
        ElementKind::U32 => (0, u32::MAX as i128),
        ElementKind::U64 => (0, u64::MAX as i128),
        _ => return None,
    })
}

/// Map a rational identity to an in-type `IdentityValue`, or `None` when it is
/// not representable in `elem`.
fn map_identity(e: Rational, elem: ElementKind) -> Option<IdentityValue> {
    if e.is_zero() {
        return Some(IdentityValue::Zero);
    }
    if e.is_one() {
        return Some(IdentityValue::One);
    }
    if e.is_integer() {
        let k = e.num;
        if is_float(elem) {
            return Some(IdentityValue::Int(k));
        }
        let (lo, hi) = int_range(elem)?;
        return if k >= lo && k <= hi {
            Some(IdentityValue::Int(k))
        } else {
            None
        };
    }
    // Non-integer rational: representable only in floating point.
    if is_float(elem) {
        Some(IdentityValue::Float(e.to_f64()))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Recognition strategies
// ---------------------------------------------------------------------------

fn is_ab_pair(x: &Sym, y: &Sym) -> bool {
    matches!((x, y), (Sym::VarA, Sym::VarB) | (Sym::VarB, Sym::VarA))
}

/// An associative, commutative result: a commutative monoid when an in-type
/// identity exists, otherwise a (commutative) semigroup.
fn commutative_with(identity: Option<IdentityValue>) -> Classification {
    match identity {
        Some(identity) => Classification::CommutativeMonoid { identity },
        None => Classification::Semigroup,
    }
}

/// A bare `max`/`min` of the two operands.
fn classify_lattice(f: &Sym, elem: ElementKind) -> Option<Classification> {
    let identity = match f {
        Sym::Max(x, y) if is_ab_pair(x, y) => {
            if is_float(elem) {
                IdentityValue::NegInf
            } else {
                IdentityValue::TypeMin
            }
        }
        Sym::Min(x, y) if is_ab_pair(x, y) => {
            if is_float(elem) {
                IdentityValue::PosInf
            } else {
                IdentityValue::TypeMax
            }
        }
        _ => return None,
    };
    Some(Classification::CommutativeMonoid { identity })
}

/// Check that the two operands of an inner commutative op are `wrap(a)` and
/// `wrap(b)` in some order, where `wrap` is tested by `is_wrap`.
fn wraps_ab(x: &Sym, y: &Sym, is_wrap: impl Fn(&Sym) -> Option<u8>) -> bool {
    match (is_wrap(x), is_wrap(y)) {
        (Some(i), Some(j)) => (i, j) == (0, 1) || (i, j) == (1, 0),
        _ => false,
    }
}

/// Transport-of-structure templates: `outer(inner(wrap(a), wrap(b)))` with
/// `(outer, wrap)` an inverse pair and `inner = Add`.
fn classify_conjugation(f: &Sym, elem: ElementKind) -> Option<Classification> {
    // log-sum-exp: Log(Exp(a) + Exp(b)), identity = Log(0) = -inf.
    if let Sym::Log(inner) = f {
        if let Sym::Add(x, y) = inner.as_ref() {
            let is_exp = |s: &Sym| match s {
                Sym::Exp(v) => var_index(v),
                _ => None,
            };
            if wraps_ab(x, y, is_exp) {
                // Lowered as `log(reduce(exp(t), +))`: exp/log are tile ops with
                // no element-level form, so the combine region runs only the base
                // `+`. The overall identity is `log(0) = -inf`.
                return Some(if is_float(elem) {
                    Classification::ConjugateMonoid {
                        identity: IdentityValue::NegInf,
                        conjugation: Conjugation {
                            pre: ConjugateMap::Exp,
                            post: ConjugateMap::Log,
                            base: ConjugateBase::Add,
                            base_identity: IdentityValue::Zero,
                        },
                    }
                } else {
                    Classification::Semigroup
                });
            }
        }
    }

    // log2-sum-exp2: Log2(Exp2(a) + Exp2(b)), the base-2 analogue, identity -inf.
    if let Sym::Log2(inner) = f {
        if let Sym::Add(x, y) = inner.as_ref() {
            let is_exp2 = |s: &Sym| match s {
                Sym::Exp2(v) => var_index(v),
                _ => None,
            };
            if wraps_ab(x, y, is_exp2) {
                return Some(if is_float(elem) {
                    Classification::ConjugateMonoid {
                        identity: IdentityValue::NegInf,
                        conjugation: Conjugation {
                            pre: ConjugateMap::Exp2,
                            post: ConjugateMap::Log2,
                            base: ConjugateBase::Add,
                            base_identity: IdentityValue::Zero,
                        },
                    }
                } else {
                    Classification::Semigroup
                });
            }
        }
    }

    // harmonic: Recip(Recip(a) + Recip(b)), identity = Recip(0) = +inf.
    if let Sym::Recip(inner) = f {
        if let Sym::Add(x, y) = inner.as_ref() {
            let is_recip = |s: &Sym| match s {
                Sym::Recip(v) => var_index(v),
                _ => None,
            };
            if wraps_ab(x, y, is_recip) {
                return Some(commutative_with(
                    is_float(elem).then_some(IdentityValue::PosInf),
                ));
            }
        }
    }

    // No Lp-norm (`Pow(Pow(a,p) + Pow(b,p), 1/p)`) template: the conjugation
    // `x |-> x^p` is a bijection only on the non-negative reals, but the element
    // types admit signed (and zero) values. For even `p` the identity 0 fails
    // for negatives (the operator collapses to |a|); for odd `p >= 3` a
    // fractional root of a negative is NaN, breaking associativity too. With no
    // non-negative-float element type to gate on, no `p != 1` is sound, and
    // `p == 1` already reduces to `a + b` on the polynomial path. Such combines
    // fall through to `Unknown` and are not certified.

    None
}

fn var_index(s: &Sym) -> Option<u8> {
    match s {
        Sym::VarA => Some(0),
        Sym::VarB => Some(1),
        _ => None,
    }
}

/// The arithmetic family, decided exactly through polynomial normal forms.
fn classify_poly(f: &Sym, elem: ElementKind) -> Option<Classification> {
    // Rational reciprocals only model division faithfully over the reals.
    let allow_div = is_float(elem);
    let p_ab = to_poly(f, allow_div)?;

    // Commutativity: compare f(a, b) with f(b, a).
    let f_ba = subst(f, &Sym::VarB, &Sym::VarA);
    let p_ba = to_poly(&f_ba, allow_div)?;
    let commutative = p_ab == p_ba;

    // Associativity: compare f(f(a, b), c) with f(a, f(b, c)).
    let left = subst(f, f, &Sym::VarC);
    let inner_bc = subst(f, &Sym::VarB, &Sym::VarC);
    let right = subst(f, &Sym::VarA, &inner_bc);
    let associative = match (to_poly(&left, allow_div), to_poly(&right, allow_div)) {
        (Some(l), Some(r)) => l == r,
        _ => false,
    };

    let identity = solve_identity_value(&p_ab).and_then(|e| map_identity(e, elem));

    Some(if !associative {
        Classification::NotAssociative
    } else if let Some(identity) = identity {
        if commutative {
            Classification::CommutativeMonoid { identity }
        } else {
            Classification::Monoid { identity }
        }
    } else {
        Classification::Semigroup
    })
}

/// Whether an element type is a signed integer.
fn is_signed_int(elem: ElementKind) -> bool {
    matches!(
        elem,
        ElementKind::I8 | ElementKind::I16 | ElementKind::I32 | ElementKind::I64
    )
}

/// Bitwise combines are commutative monoids over the integer element types: AND
/// (identity all-ones), OR and XOR (identity zero). Bitwise is not polynomial,
/// so these are recognized structurally. Floats have no bitwise ops, so this
/// returns `None` for a float element type.
fn classify_bitwise(f: &Sym, elem: ElementKind) -> Option<Classification> {
    if is_float(elem) {
        return None;
    }
    let identity = match f {
        // All-ones: `-1` for signed, the type maximum for unsigned (matching the
        // named `BitAnd` catalog).
        Sym::BitAnd(x, y) if is_ab_pair(x, y) => {
            if is_signed_int(elem) {
                IdentityValue::Int(-1)
            } else {
                IdentityValue::TypeMax
            }
        }
        Sym::BitOr(x, y) if is_ab_pair(x, y) => IdentityValue::Zero,
        Sym::BitXor(x, y) if is_ab_pair(x, y) => IdentityValue::Zero,
        _ => return None,
    };
    Some(Classification::CommutativeMonoid { identity })
}

/// Classify a combine expression over a given element type.
pub fn classify(f: &Sym, elem: ElementKind) -> Classification {
    if let Some(c) = classify_lattice(f, elem) {
        return c;
    }
    if let Some(c) = classify_bitwise(f, elem) {
        return c;
    }
    if let Some(c) = classify_conjugation(f, elem) {
        return c;
    }
    if let Some(c) = classify_poly(f, elem) {
        return c;
    }
    Classification::Unknown
}

// ---------------------------------------------------------------------------
// Brute-force oracle (tests only)
// ---------------------------------------------------------------------------

/// Evaluate a combine over `i8` with wrapping two's-complement arithmetic.
///
/// Returns `None` for operations excluded from the integer oracle: division,
/// transcendentals, `Pow`, `Recip`, and non-integer constants.
#[cfg(test)]
fn eval_i8(f: &Sym, a: i8, b: i8) -> Option<i8> {
    match f {
        Sym::Const(r) => {
            if r.den == 1 && r.num >= i8::MIN as i128 && r.num <= i8::MAX as i128 {
                Some(r.num as i8)
            } else {
                None
            }
        }
        Sym::VarA => Some(a),
        Sym::VarB => Some(b),
        Sym::VarC => None,
        Sym::Add(x, y) => Some(eval_i8(x, a, b)?.wrapping_add(eval_i8(y, a, b)?)),
        Sym::Sub(x, y) => Some(eval_i8(x, a, b)?.wrapping_sub(eval_i8(y, a, b)?)),
        Sym::Mul(x, y) => Some(eval_i8(x, a, b)?.wrapping_mul(eval_i8(y, a, b)?)),
        Sym::Neg(x) => Some(eval_i8(x, a, b)?.wrapping_neg()),
        Sym::Max(x, y) => Some(eval_i8(x, a, b)?.max(eval_i8(y, a, b)?)),
        Sym::Min(x, y) => Some(eval_i8(x, a, b)?.min(eval_i8(y, a, b)?)),
        Sym::BitAnd(x, y) => Some(eval_i8(x, a, b)? & eval_i8(y, a, b)?),
        Sym::BitOr(x, y) => Some(eval_i8(x, a, b)? | eval_i8(y, a, b)?),
        Sym::BitXor(x, y) => Some(eval_i8(x, a, b)? ^ eval_i8(y, a, b)?),
        Sym::Div(_, _)
        | Sym::Recip(_)
        | Sym::Exp(_)
        | Sym::Log(_)
        | Sym::Exp2(_)
        | Sym::Log2(_)
        | Sym::Pow(_, _) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Convenience constructors.
    fn c(n: i128) -> Sym {
        Sym::Const(Rational::int(n))
    }
    fn add(x: Sym, y: Sym) -> Sym {
        Sym::Add(Box::new(x), Box::new(y))
    }
    fn sub(x: Sym, y: Sym) -> Sym {
        Sym::Sub(Box::new(x), Box::new(y))
    }
    fn mul(x: Sym, y: Sym) -> Sym {
        Sym::Mul(Box::new(x), Box::new(y))
    }
    fn div(x: Sym, y: Sym) -> Sym {
        Sym::Div(Box::new(x), Box::new(y))
    }
    fn a() -> Sym {
        Sym::VarA
    }
    fn b() -> Sym {
        Sym::VarB
    }

    fn expr_add() -> Sym {
        add(a(), b())
    }
    fn expr_mul() -> Sym {
        mul(a(), b())
    }
    fn expr_sub() -> Sym {
        sub(a(), b())
    }
    fn expr_affine3() -> Sym {
        add(add(a(), b()), c(3))
    }
    fn expr_2ab() -> Sym {
        mul(c(2), mul(a(), b()))
    }
    fn expr_a_plus_b_plus_b() -> Sym {
        add(add(a(), b()), b())
    }
    fn expr_max() -> Sym {
        Sym::Max(Box::new(a()), Box::new(b()))
    }
    fn expr_min() -> Sym {
        Sym::Min(Box::new(a()), Box::new(b()))
    }
    fn expr_logsumexp() -> Sym {
        Sym::Log(Box::new(add(
            Sym::Exp(Box::new(a())),
            Sym::Exp(Box::new(b())),
        )))
    }
    fn expr_log2sumexp2() -> Sym {
        Sym::Log2(Box::new(add(
            Sym::Exp2(Box::new(a())),
            Sym::Exp2(Box::new(b())),
        )))
    }
    fn expr_bitand() -> Sym {
        Sym::BitAnd(Box::new(a()), Box::new(b()))
    }
    fn expr_bitor() -> Sym {
        Sym::BitOr(Box::new(a()), Box::new(b()))
    }
    fn expr_bitxor() -> Sym {
        Sym::BitXor(Box::new(a()), Box::new(b()))
    }
    fn expr_lp(p: i128) -> Sym {
        Sym::Pow(
            Box::new(add(
                Sym::Pow(Box::new(a()), Rational::int(p)),
                Sym::Pow(Box::new(b()), Rational::int(p)),
            )),
            Rational::new(1, p),
        )
    }
    fn expr_harmonic() -> Sym {
        Sym::Recip(Box::new(add(
            Sym::Recip(Box::new(a())),
            Sym::Recip(Box::new(b())),
        )))
    }

    fn comm_monoid(identity: IdentityValue) -> Classification {
        Classification::CommutativeMonoid { identity }
    }

    #[test]
    fn add_is_monoid_with_zero() {
        assert_eq!(
            classify(&expr_add(), ElementKind::F32),
            comm_monoid(IdentityValue::Zero)
        );
    }

    #[test]
    fn mul_is_monoid_with_one() {
        assert_eq!(
            classify(&expr_mul(), ElementKind::F32),
            comm_monoid(IdentityValue::One)
        );
    }

    #[test]
    fn max_identity_depends_on_type() {
        assert_eq!(
            classify(&expr_max(), ElementKind::F32),
            comm_monoid(IdentityValue::NegInf)
        );
        assert_eq!(
            classify(&expr_max(), ElementKind::I32),
            comm_monoid(IdentityValue::TypeMin)
        );
    }

    #[test]
    fn min_identity_depends_on_type() {
        assert_eq!(
            classify(&expr_min(), ElementKind::F32),
            comm_monoid(IdentityValue::PosInf)
        );
        assert_eq!(
            classify(&expr_min(), ElementKind::I32),
            comm_monoid(IdentityValue::TypeMax)
        );
    }

    #[test]
    fn affine_identity_maps_to_minus_three() {
        assert_eq!(
            classify(&expr_affine3(), ElementKind::I32),
            comm_monoid(IdentityValue::Int(-3))
        );
    }

    #[test]
    fn scaled_product_splits_by_element_type() {
        // 2*a*b is a commutative monoid over F32 with identity 1/2 ...
        match classify(&expr_2ab(), ElementKind::F32) {
            Classification::CommutativeMonoid {
                identity: IdentityValue::Float(x),
            } => assert!((x - 0.5).abs() < 1e-12),
            other => panic!("expected CommutativeMonoid Float(~0.5), got {other:?}"),
        }
        // ... but only a semigroup over I32 (1/2 is not an integer).
        assert_eq!(
            classify(&expr_2ab(), ElementKind::I32),
            Classification::Semigroup
        );
    }

    #[test]
    fn subtraction_is_not_associative() {
        assert_eq!(
            classify(&expr_sub(), ElementKind::F32),
            Classification::NotAssociative
        );
    }

    #[test]
    fn division_by_variable_is_unknown() {
        // Division by a non-constant leaves the polynomial family, so the
        // combine is neither proven nor disproven — not disproven-associative.
        assert_eq!(
            classify(&div(a(), b()), ElementKind::F32),
            Classification::Unknown
        );
    }

    #[test]
    fn integer_division_combine_is_unknown() {
        // `(a / 2) * 2 + b` normalizes to `a + b` over the rationals, but
        // integer division truncates, so over i32 it leaves the polynomial
        // family and is reported `Unknown` (not falsely disproven).
        let f = add(mul(div(a(), c(2)), c(2)), b());
        assert_eq!(classify(&f, ElementKind::I32), Classification::Unknown);
        // Over f32 the same expression is exact (`a + b`) and is a monoid.
        assert_eq!(
            classify(&f, ElementKind::F32),
            comm_monoid(IdentityValue::Zero)
        );
    }

    #[test]
    fn a_plus_2b_is_not_associative() {
        assert_eq!(
            classify(&expr_a_plus_b_plus_b(), ElementKind::F32),
            Classification::NotAssociative
        );
    }

    #[test]
    fn projection_is_semigroup() {
        // f(a, b) = a is associative but not commutative and has no identity.
        assert_eq!(classify(&a(), ElementKind::F32), Classification::Semigroup);
    }

    #[test]
    fn log_sum_exp_is_conjugate_monoid() {
        assert_eq!(
            classify(&expr_logsumexp(), ElementKind::F32),
            Classification::ConjugateMonoid {
                identity: IdentityValue::NegInf,
                conjugation: Conjugation {
                    pre: ConjugateMap::Exp,
                    post: ConjugateMap::Log,
                    base: ConjugateBase::Add,
                    base_identity: IdentityValue::Zero,
                },
            }
        );
    }

    #[test]
    fn log_sum_exp_has_no_identity_over_integers() {
        // exp/log are not meaningful over integers, so there is no in-type
        // identity: a semigroup, not a certified monoid.
        assert_eq!(
            classify(&expr_logsumexp(), ElementKind::I32),
            Classification::Semigroup
        );
    }

    #[test]
    fn lp_norm_is_not_certified() {
        // An Lp norm has no identity over signed floats: for p = 2,
        // f(-3, 0) = sqrt(9) = 3 != -3, so 0 is not a two-sided identity; for
        // odd p a fractional root of a negative is NaN. There is no
        // non-negative-float element type to gate on, so these fall through to
        // `Unknown` (not certified) rather than being a false-positive monoid.
        assert_eq!(
            classify(&expr_lp(2), ElementKind::F32),
            Classification::Unknown
        );
        assert_eq!(
            classify(&expr_lp(3), ElementKind::F32),
            Classification::Unknown
        );
    }

    #[test]
    fn harmonic_is_commutative_monoid() {
        assert_eq!(
            classify(&expr_harmonic(), ElementKind::F64),
            comm_monoid(IdentityValue::PosInf)
        );
    }

    #[test]
    fn log2_sum_exp2_is_conjugate_monoid() {
        assert_eq!(
            classify(&expr_log2sumexp2(), ElementKind::F32),
            Classification::ConjugateMonoid {
                identity: IdentityValue::NegInf,
                conjugation: Conjugation {
                    pre: ConjugateMap::Exp2,
                    post: ConjugateMap::Log2,
                    base: ConjugateBase::Add,
                    base_identity: IdentityValue::Zero,
                },
            }
        );
    }

    #[test]
    fn bitwise_and_identity_is_all_ones_per_signedness() {
        // AND's identity is all-ones: `-1` for signed, the type maximum for
        // unsigned. OR and XOR have identity zero.
        assert_eq!(
            classify(&expr_bitand(), ElementKind::I32),
            comm_monoid(IdentityValue::Int(-1))
        );
        assert_eq!(
            classify(&expr_bitand(), ElementKind::U32),
            comm_monoid(IdentityValue::TypeMax)
        );
        assert_eq!(
            classify(&expr_bitor(), ElementKind::U32),
            comm_monoid(IdentityValue::Zero)
        );
        assert_eq!(
            classify(&expr_bitxor(), ElementKind::I16),
            comm_monoid(IdentityValue::Zero)
        );
    }

    #[test]
    fn bitwise_is_not_certified_over_floats() {
        // Floats have no bitwise ops, so a bitwise combine is not a float monoid.
        assert_eq!(
            classify(&expr_bitand(), ElementKind::F32),
            Classification::Unknown
        );
    }

    // -- the brute-force oracle ------------------------------------------

    fn brute_assoc_i8(f: &Sym) -> bool {
        for ai in i8::MIN as i16..=i8::MAX as i16 {
            for bi in i8::MIN as i16..=i8::MAX as i16 {
                for ci in i8::MIN as i16..=i8::MAX as i16 {
                    let (a, b, cc) = (ai as i8, bi as i8, ci as i8);
                    let left = eval_i8(f, a, b).and_then(|ab| eval_i8(f, ab, cc));
                    let right = eval_i8(f, b, cc).and_then(|bc| eval_i8(f, a, bc));
                    if let (Some(l), Some(r)) = (left, right) {
                        if l != r {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    #[test]
    #[ignore = "exhaustive 256^3 sweep; run explicitly with --ignored"]
    fn oracle_matches_prover_on_integer_corpus() {
        let corpus: Vec<(&str, Sym)> = vec![
            ("a+b", expr_add()),
            ("a*b", expr_mul()),
            ("a-b", expr_sub()),
            ("2*a*b", expr_2ab()),
            ("a+b+b", expr_a_plus_b_plus_b()),
            ("max", expr_max()),
            ("min", expr_min()),
        ];
        for (name, f) in corpus {
            // The three associative-holding verdicts count as "proved
            // associative"; `NotAssociative`/`Unknown` do not.
            let proved = matches!(
                classify(&f, ElementKind::I8),
                Classification::CommutativeMonoid { .. }
                    | Classification::ConjugateMonoid { .. }
                    | Classification::Monoid { .. }
                    | Classification::Semigroup
            );
            let brute = brute_assoc_i8(&f);
            assert_eq!(proved, brute, "associativity mismatch for {name}");
        }
    }
}
