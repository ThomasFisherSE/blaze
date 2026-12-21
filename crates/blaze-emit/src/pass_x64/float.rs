//! `f32` and `f64` with SSE2 alone (pass/float.rs's and pass/float/math.rs's meanings): an
//! operation moves its operands from their cells into `xmm0`..`xmm2` (`movq`/`movd`),
//! computes, and moves the result back to the cell, its bits zero-extended.
//!
//! What the base set has no instruction for:
//! - the roundings (`floor`, `ceil`, `ftrunc`, `nearest`, `fround`; SSE4.1's `roundsd` is an
//!   extension): computed in `f64` (an `f32` widened exactly first, narrowed exactly after).
//!   A magnitude of 2^52 or more is already integral (as are an infinity and a NaN, kept); a
//!   smaller one truncates exactly through `cvttsd2si` and back, then steps by one toward the
//!   mode's side; `nearest` (ties to even) is `(|x| + 2^52) - 2^52` in the default rounding;
//!   every result takes `x`'s sign (an integral result has its operand's, `-0.5` rounding to
//!   `-0.0`);
//! - `fneg`, `fabs`, `fcopysign`: the sign bit in integer registers;
//! - the IEEE min/max pairs: `ucomis` and the bits (`-0.0` below `+0.0`, as Arm's FMIN/FMINNM:
//!   an equal pair's bits ORed for a minimum, ANDed for a maximum);
//! - `fma` (rounded once): C's `fma`/`fmaf`; `fmuladd` ("fused or not") a multiply then an
//!   add; `frem`: `fmod`/`fmodf`;
//! - the conversions to an integer saturate as Rust's casts (`NaN` 0, past the range its
//!   bound), around `cvttsd2si`'s one out-of-range answer, `1 << 63`;
//! - an unsigned 64-bit integer to a float: halved with its low bit kept sticky when its top
//!   bit is set, converted, doubled (exact rounding: the dropped bit only breaks ties).
//!
//! Every condition of `fcmp` is one or two flags of `ucomis` (unordered sets `ZF`, `PF`, `CF`).
//! `f16` and `f128` are only moved here; legalize made their arithmetic calls.

use blaze_lir::FloatCond;

use super::int::{alu, mask};
use super::*;

/// The vector registers an operation computes in.
const V0: XReg = 0;
const V1: XReg = 1;
const V2: XReg = 2;

/// `f64` bits: 2^52, 2^63, 2^127, -2^127, 2^128, -1.0, 0.5.
const F64_2_52: u64 = (1023 + 52) << 52;
const F64_2_63: u64 = (1023 + 63) << 52;
const F64_2_127: u64 = (1023 + 127) << 52;
const F64_NEG_2_127: u64 = (1 << 63) | F64_2_127;
const F64_2_128: u64 = (1023 + 128) << 52;
const F64_NEG_1: u64 = (1 << 63) | (1023 << 52);
const F64_HALF: u64 = 1022 << 52;
/// `f32` bits: +inf (2^128 is past `f32::MAX`), 2^127, -2^127, -1.0.
const F32_INF: u64 = 0xff << 23;
const F32_2_127: u64 = (127 + 127) << 23;
const F32_NEG_2_127: u64 = (1 << 31) | F32_2_127;
const F32_NEG_1: u64 = (1 << 31) | (127 << 23);

/// SSE2 scalar opcodes of [`x::fp_bin`] (`F2`/`F3 0F op`).
const ADD: u8 = 0x58;
const MUL: u8 = 0x59;
const SUB: u8 = 0x5c;
const DIV: u8 = 0x5e;
const SQRT: u8 = 0x51;
/// `cvtss2sd` at `F3`, `cvtsd2ss` at `F2`: the prefix is the source's width.
const CVT: u8 = 0x5a;

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    /// Whether `ty` is an `f32` (`Some(false)`) or an `f64` (`Some(true)`).
    fn float_ty(ty: Ty) -> Option<bool> {
        FloatWidth::of(ty).and_then(FloatWidth::computed)
    }

    fn float_of(&self, inst: usize, op: Op, value: Value) -> Result<bool, EmitError> {
        Self::float_ty(self.view.ty(value)).ok_or(unsupported(inst, op, "a float operand that is not an `f32` or `f64` (legalize makes `f16` and `f128` calls)"))
    }

    fn result_float(&self, inst: usize, op: Op) -> Result<bool, EmitError> {
        self.float_of(inst, op, Value(inst as u32))
    }

    /// `v = ` `value`'s float, through `rax`.
    fn fld(&mut self, v: XReg, value: Value, double: bool) {
        self.ld(RAX, value);
        x::mov_gpr_to_xmm(self.code, double, v, RAX);
    }

    /// `inst = ` the float in `v`, its bits zero-extended (`movd` zero-extends).
    fn fst(&mut self, v: XReg, inst: usize, double: bool) {
        x::mov_xmm_to_gpr(self.code, double, RAX, v);
        self.st(RAX, inst);
    }

    /// `v = ` the float of `bits`, through `rax`.
    fn fconst(&mut self, v: XReg, bits: u64, double: bool) {
        self.imm(RAX, bits);
        x::mov_gpr_to_xmm(self.code, double, v, RAX);
    }

    /// `xmm0 = ` `value` as an `f64` (an `f32` widened, exactly).
    fn fld_wide(&mut self, value: Value, double: bool) {
        self.fld(V0, value, double);
        if !double {
            x::fp_bin(self.code, false, CVT, V0, V0);
        }
    }

    pub(super) fn float(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        match op {
            Op::Fconst => {
                if self.result_float(inst, op)? {
                    return Err(unsupported(inst, op, "an `f64` constant in one word"));
                }
                self.imm(RAX, u64::from(o.imm()));
                self.st(RAX, inst);
            }
            Op::FconstWide => {
                let words = o.constant();
                if Self::float_ty(view.ty(Value(inst as u32))) != Some(true) || words.len() != 2 {
                    return Err(unsupported(inst, op, "a wide float constant of other than `f64` (`f16`, `f128`)"));
                }
                self.imm(RAX, u64::from(words[0]) | (u64::from(words[1]) << 32));
                self.st(RAX, inst);
            }
            Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv => {
                let (a, b) = (o.value(), o.value());
                let double = self.float_of(inst, op, a)?;
                self.fld(V0, a, double);
                self.fld(V1, b, double);
                let opcode = match op {
                    Op::Fadd => ADD,
                    Op::Fsub => SUB,
                    Op::Fmul => MUL,
                    _ => DIV,
                };
                x::fp_bin(self.code, double, opcode, V0, V1);
                self.fst(V0, inst, double);
            }
            Op::Sqrt => {
                let a = o.value();
                let double = self.float_of(inst, op, a)?;
                self.fld(V0, a, double);
                x::fp_bin(self.code, double, SQRT, V0, V0);
                self.fst(V0, inst, double);
            }
            Op::Fneg | Op::Fabs | Op::Fcopysign => {
                let a = o.value();
                let double = self.float_of(inst, op, a)?;
                let sign = if double { 1u64 << 63 } else { 1 << 31 };
                self.ld(RAX, a);
                match op {
                    Op::Fneg => {
                        self.imm(RCX, sign);
                        x::alu_rr(self.code, true, alu::XOR, RAX, RCX);
                    }
                    Op::Fabs => {
                        self.imm(RCX, mask(if double { 64 } else { 32 }) & !sign);
                        x::alu_rr(self.code, true, alu::AND, RAX, RCX);
                    }
                    _ => {
                        let b = o.value();
                        self.ld(RDX, b);
                        self.imm(RCX, sign);
                        x::alu_rr(self.code, true, alu::AND, RDX, RCX);
                        x::not_r(self.code, true, RCX);
                        x::alu_rr(self.code, true, alu::AND, RAX, RCX);
                        x::alu_rr(self.code, true, alu::OR, RAX, RDX);
                    }
                }
                self.st(RAX, inst);
            }
            Op::Floor | Op::Ceil | Op::Ftrunc | Op::Nearest | Op::Fround => {
                let a = o.value();
                let double = self.float_of(inst, op, a)?;
                self.fld_wide(a, double);
                x::mov_xmm_to_gpr(self.code, true, RAX, V0);
                self.round(op);
                x::mov_gpr_to_xmm(self.code, true, V0, RAX);
                if !double {
                    x::fp_bin(self.code, true, CVT, V0, V0);
                }
                self.fst(V0, inst, double);
            }
            Op::FminNum | Op::FmaxNum | Op::Fminimum | Op::Fmaximum => {
                let (a, b) = (o.value(), o.value());
                let double = self.float_of(inst, op, a)?;
                self.fld(V0, a, double);
                self.fld(V1, b, double);
                self.min_max(op, double);
                self.st(RAX, inst);
            }
            Op::Fma | Op::Fmuladd => {
                let (a, b, c) = (o.value(), o.value(), o.value());
                let double = self.float_of(inst, op, a)?;
                self.fld(V0, a, double);
                self.fld(V1, b, double);
                self.fld(V2, c, double);
                match op {
                    Op::Fma => self.call_routine(if double { Routine::Fma } else { Routine::Fmaf }),
                    _ => {
                        x::fp_bin(self.code, double, MUL, V0, V1);
                        x::fp_bin(self.code, double, ADD, V0, V2);
                    }
                }
                self.fst(V0, inst, double);
            }
            Op::Frem => {
                let (a, b) = (o.value(), o.value());
                let double = self.float_of(inst, op, a)?;
                self.fld(V0, a, double);
                self.fld(V1, b, double);
                self.call_routine(if double { Routine::Fmod } else { Routine::Fmodf });
                self.fst(V0, inst, double);
            }
            Op::Fcmp => {
                let cond = o.float_cond();
                let (a, b) = (o.value(), o.value());
                let double = self.float_of(inst, op, a)?;
                self.fcmp(cond, a, b, double);
                self.st(RAX, inst);
            }
            Op::Fpext | Op::Fptrunc => {
                let a = o.value();
                let from = self.float_of(inst, op, a)?;
                let to = self.result_float(inst, op)?;
                if from == to || to != (op == Op::Fpext) {
                    return Err(unsupported(inst, op, "`fpext` or `fptrunc` not between `f32` and `f64`"));
                }
                self.fld(V0, a, from);
                x::fp_bin(self.code, from, CVT, V0, V0);
                self.fst(V0, inst, to);
            }
            Op::FptoSi | Op::FptoUi if view.ty(Value(inst as u32)) == Ty::I128 => self.float_to_wide(inst, op)?,
            Op::SitoFp | Op::UitoFp if view.ty(view.operands(inst).value()) == Ty::I128 => self.wide_to_float(inst, op)?,
            Op::FptoSi | Op::FptoUi => {
                let a = o.value();
                let double = self.float_of(inst, op, a)?;
                let width = self.result_width(inst, op)?;
                if width < 8 {
                    return Err(unsupported(inst, op, "a float to an `i1`"));
                }
                self.fld_wide(a, double);
                match (op, width) {
                    (Op::FptoUi, 64) => self.to_u64(),
                    _ => {
                        self.to_i64();
                        if width < 64 {
                            // Clamped to the narrower type's range.
                            let (max, min) = match op {
                                Op::FptoSi => (mask(width - 1), !mask(width - 1)),
                                _ => (mask(width), 0),
                            };
                            self.imm(RCX, max);
                            x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
                            x::cmovcc(self.code, true, Cc::G, RAX, RCX);
                            self.imm(RCX, min);
                            x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
                            x::cmovcc(self.code, true, Cc::L, RAX, RCX);
                        }
                    }
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::SitoFp | Op::UitoFp => {
                let a = o.value();
                let width = self.width_of(inst, op, a)?;
                let double = self.result_float(inst, op)?;
                self.ld(RAX, a);
                match (op, width) {
                    (Op::SitoFp, _) => {
                        self.sext(RAX, width);
                        x::cvtsi2f(self.code, double, V0, RAX);
                    }
                    (_, 64) => {
                        // Top bit clear: as signed. Set: `(x >> 1) | (x & 1)`, converted,
                        // doubled.
                        x::test_rr(self.code, true, RAX, RAX);
                        let big = self.forward(Some(Cc::L));
                        x::cvtsi2f(self.code, double, V0, RAX);
                        let done = self.forward(None);
                        self.land(big);
                        x::mov_rr(self.code, true, RCX, RAX);
                        x::alu_ri(self.code, true, alu::I_AND, RCX, 1);
                        x::shift_ri(self.code, true, alu::SHR, RAX, 1);
                        x::alu_rr(self.code, true, alu::OR, RAX, RCX);
                        x::cvtsi2f(self.code, double, V0, RAX);
                        x::fp_bin(self.code, double, ADD, V0, V0);
                        self.land(done);
                    }
                    // Zero-extended below 64 bits: the signed conversion is exact for it.
                    _ => x::cvtsi2f(self.code, double, V0, RAX),
                }
                self.fst(V0, inst, double);
            }
            _ => return Err(unsupported(inst, op, "this float operation (none other is routed here: a router bug)")),
        }
        Ok(())
    }

    /// `rax = op(rax)`, the bits of an `f64` (the module's doc, "the roundings"); takes `rcx`,
    /// `rdx`, `xmm0`..`xmm2`.
    fn round(&mut self, op: Op) {
        // rdx: x; rax: |x|.
        x::mov_rr(self.code, true, RDX, RAX);
        x::shift_ri(self.code, true, alu::SHL, RAX, 1);
        x::shift_ri(self.code, true, alu::SHR, RAX, 1);
        // |x| >= 2^52, an infinity or a NaN (their bits above 2^52's as integers): x itself.
        self.imm(RCX, F64_2_52);
        x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
        let keep = self.forward(Some(Cc::Ae));
        x::mov_gpr_to_xmm(self.code, true, V0, RAX);
        match op {
            Op::Nearest => {
                x::mov_gpr_to_xmm(self.code, true, V1, RCX);
                x::fp_bin(self.code, true, ADD, V0, V1);
                x::fp_bin(self.code, true, SUB, V0, V1);
                x::mov_xmm_to_gpr(self.code, true, RAX, V0);
            }
            _ => {
                // t = trunc(|x|), in rcx and xmm1.
                x::cvttsd2si(self.code, RCX, V0);
                x::cvtsi2f(self.code, true, V1, RCX);
                let mut skips: [u32; 2] = [0; 2];
                let mut n = 0;
                match op {
                    Op::Floor | Op::Ceil => {
                        // A step away from zero when |x| is past t and x is on the mode's side:
                        // `floor` a negative, `ceil` a positive.
                        x::test_rr(self.code, true, RDX, RDX);
                        skips[n] = self.forward(Some(if op == Op::Floor { Cc::Ge } else { Cc::L }));
                        n += 1;
                        x::ucomis(self.code, true, V1, V0);
                        skips[n] = self.forward(Some(Cc::Ae));
                        n += 1;
                    }
                    Op::Fround => {
                        // A step away from zero when |x| - t >= 0.5 (exact: both below 2^52).
                        x::movfp_rr(self.code, true, V2, V0);
                        x::fp_bin(self.code, true, SUB, V2, V1);
                        self.imm(RAX, F64_HALF);
                        x::mov_gpr_to_xmm(self.code, true, V0, RAX);
                        x::ucomis(self.code, true, V2, V0);
                        skips[n] = self.forward(Some(Cc::B));
                        n += 1;
                    }
                    _ => {}
                }
                if n > 0 {
                    x::alu_ri(self.code, true, alu::I_ADD, RCX, 1);
                    x::cvtsi2f(self.code, true, V1, RCX);
                    for &at in &skips[..n] {
                        self.land(at);
                    }
                }
                x::mov_xmm_to_gpr(self.code, true, RAX, V1);
            }
        }
        // x's sign onto the integral magnitude.
        x::shift_ri(self.code, true, alu::SHR, RDX, 63);
        x::shift_ri(self.code, true, alu::SHL, RDX, 63);
        x::alu_rr(self.code, true, alu::OR, RAX, RDX);
        let done = self.forward(None);
        self.land(keep);
        x::mov_rr(self.code, true, RAX, RDX);
        self.land(done);
    }

    /// `rax = ` the bits of `op(xmm0, xmm1)` (the module's doc, "the IEEE min/max pairs").
    fn min_max(&mut self, op: Op, double: bool) {
        let min = matches!(op, Op::FminNum | Op::Fminimum);
        let mut take_a: [u32; 2] = [0; 2];
        let mut take_b: [u32; 2] = [0; 2];
        let (mut na, mut nb) = (0, 0);
        let mut nan = None;
        match op {
            Op::FminNum | Op::FmaxNum => {
                // A NaN gives the other (both NaN: the second, a NaN).
                x::ucomis(self.code, double, V0, V0);
                take_b[nb] = self.forward(Some(Cc::P));
                nb += 1;
                x::ucomis(self.code, double, V1, V1);
                take_a[na] = self.forward(Some(Cc::P));
                na += 1;
                x::ucomis(self.code, double, V0, V1);
            }
            _ => {
                x::ucomis(self.code, double, V0, V1);
                nan = Some(self.forward(Some(Cc::P)));
            }
        }
        // Ordered from here.
        let differ = self.forward(Some(Cc::Ne));
        // Equal: only `+0.0` and `-0.0` differ in bits.
        x::mov_xmm_to_gpr(self.code, double, RAX, V0);
        x::mov_xmm_to_gpr(self.code, double, RCX, V1);
        x::alu_rr(self.code, true, if min { alu::OR } else { alu::AND }, RAX, RCX);
        let done_equal = self.forward(None);
        self.land(differ);
        // The flags still `ucomis a, b`'s: a minimum takes b when a is above it.
        take_b[nb] = self.forward(Some(if min { Cc::A } else { Cc::B }));
        nb += 1;
        for &at in &take_a[..na] {
            self.land(at);
        }
        x::mov_xmm_to_gpr(self.code, double, RAX, V0);
        let done_a = self.forward(None);
        for &at in &take_b[..nb] {
            self.land(at);
        }
        x::mov_xmm_to_gpr(self.code, double, RAX, V1);
        let mut done_b = None;
        if let Some(nan) = nan {
            done_b = Some(self.forward(None));
            // A NaN operand: a NaN (the sum of the two is one, quiet).
            self.land(nan);
            x::fp_bin(self.code, double, ADD, V0, V1);
            x::mov_xmm_to_gpr(self.code, double, RAX, V0);
        }
        self.land(done_equal);
        self.land(done_a);
        if let Some(at) = done_b {
            self.land(at);
        }
    }

    /// `rax = ` 1 or 0: `cond` of `a` and `b` (the module's doc).
    fn fcmp(&mut self, cond: FloatCond, a: Value, b: Value, double: bool) {
        // (swapped, the first flag, the second and how they join: AND for `oeq`, OR for `une`).
        let (swap, cc, second) = match cond {
            FloatCond::False | FloatCond::True => {
                self.imm(RAX, u64::from(cond == FloatCond::True));
                return;
            }
            FloatCond::Oeq => (false, Cc::E, Some((Cc::Np, alu::AND))),
            FloatCond::Une => (false, Cc::Ne, Some((Cc::P, alu::OR))),
            FloatCond::Ogt => (false, Cc::A, None),
            FloatCond::Oge => (false, Cc::Ae, None),
            FloatCond::Olt => (true, Cc::A, None),
            FloatCond::Ole => (true, Cc::Ae, None),
            // Unordered sets ZF: ZF clear is ordered and unequal; ZF set equal or unordered.
            FloatCond::One => (false, Cc::Ne, None),
            FloatCond::Ueq => (false, Cc::E, None),
            FloatCond::Ord => (false, Cc::Np, None),
            FloatCond::Uno => (false, Cc::P, None),
            // Unordered sets CF.
            FloatCond::Ult => (false, Cc::B, None),
            FloatCond::Ule => (false, Cc::Be, None),
            FloatCond::Ugt => (true, Cc::B, None),
            FloatCond::Uge => (true, Cc::Be, None),
        };
        self.fld(V0, a, double);
        self.fld(V1, b, double);
        match swap {
            true => x::ucomis(self.code, double, V1, V0),
            false => x::ucomis(self.code, double, V0, V1),
        }
        x::setcc_zext(self.code, cc, RAX);
        if let Some((cc, join)) = second {
            x::setcc_zext(self.code, cc, RCX);
            x::alu_rr(self.code, true, join, RAX, RCX);
        }
    }

    /// `rax = ` the `f64` in `xmm0` as an `i64`, saturating, `NaN` 0; takes `rcx`.
    fn to_i64(&mut self) {
        x::ucomis(self.code, true, V0, V0);
        let nan = self.forward(Some(Cc::P));
        x::cvttsd2si(self.code, RAX, V0);
        // `1 << 63` is MIN, or out of range: past MAX when x is positive.
        self.imm(RCX, 1 << 63);
        x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
        let in_range = self.forward(Some(Cc::Ne));
        x::mov_xmm_to_gpr(self.code, true, RCX, V0);
        x::test_rr(self.code, true, RCX, RCX);
        let negative = self.forward(Some(Cc::L));
        self.imm(RAX, i64::MAX as u64);
        let done = self.forward(None);
        self.land(nan);
        self.imm(RAX, 0);
        self.land(in_range);
        self.land(negative);
        self.land(done);
    }

    /// `rax = ` the `f64` in `xmm0` as a `u64`, saturating, `NaN` and below zero 0; takes
    /// `rcx`, `xmm1`.
    fn to_u64(&mut self) {
        x::ucomis(self.code, true, V0, V0);
        let nan = self.forward(Some(Cc::P));
        self.fconst(V1, F64_2_63, true);
        x::ucomis(self.code, true, V0, V1);
        let big = self.forward(Some(Cc::Ae));
        // Below 2^63: as signed; a negative answer (x <= -1, or far below) is 0.
        x::cvttsd2si(self.code, RAX, V0);
        x::test_rr(self.code, true, RAX, RAX);
        let done_small = self.forward(Some(Cc::Ge));
        let zero_neg = self.forward(None);
        // 2^63 and up: x - 2^63 converted, its top bit set; at 2^64 and up the conversion is
        // out of range (`1 << 63`): MAX.
        self.land(big);
        self.fconst(V1, F64_2_63, true);
        x::fp_bin(self.code, true, SUB, V0, V1);
        x::cvttsd2si(self.code, RAX, V0);
        x::test_rr(self.code, true, RAX, RAX);
        let past = self.forward(Some(Cc::L));
        self.imm(RCX, 1 << 63);
        x::alu_rr(self.code, true, alu::OR, RAX, RCX);
        let done_big = self.forward(None);
        self.land(past);
        self.imm(RAX, u64::MAX);
        let done_past = self.forward(None);
        self.land(nan);
        self.land(zero_neg);
        self.imm(RAX, 0);
        self.land(done_small);
        self.land(done_big);
        self.land(done_past);
    }

    /// `sitofp`/`uitofp` from `i128`: the integer in `rdi:rsi`, the float back in `xmm0`.
    fn wide_to_float(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let a = self.view.operands(inst).value();
        let double = self.result_float(inst, op)?;
        self.ldw(RDI, a, 0);
        self.ldw(RSI, a, 1);
        self.call_routine(match (op == Op::SitoFp, double) {
            (true, true) => Routine::Floattidf,
            (false, true) => Routine::Floatuntidf,
            (true, false) => Routine::Floattisf,
            (false, false) => Routine::Floatuntisf,
        });
        self.fst(V0, inst, double);
        Ok(())
    }

    /// `fptosi`/`fptoui` to `i128`: `NaN` and every value out of range decided here (pass/
    /// runtime.rs's doc: the system's routines leave them undefined), the rest by the routine
    /// (the float in `xmm0`, the result back in `rax:rdx`).
    fn float_to_wide(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let a = self.view.operands(inst).value();
        let double = self.float_of(inst, op, a)?;
        let bits = |d: u64, s: u64| if double { d } else { s };
        self.fld(V0, a, double);
        let mut done = [0u32; 3];
        let mut n = 0;
        if op == Op::FptoSi {
            x::ucomis(self.code, double, V0, V0);
            done[n] = self.wide_when(Cc::P, 0, 0);
            n += 1;
            // x >= 2^127: MAX (ordered from here).
            self.fconst(V1, bits(F64_2_127, F32_2_127), double);
            x::ucomis(self.code, double, V0, V1);
            done[n] = self.wide_when(Cc::Ae, u64::MAX, u64::MAX >> 1);
            n += 1;
            // x < -2^127: MIN (-2^127 itself is MIN, in range).
            self.fconst(V1, bits(F64_NEG_2_127, F32_NEG_2_127), double);
            x::ucomis(self.code, double, V0, V1);
            done[n] = self.wide_when(Cc::B, 0, 1 << 63);
            n += 1;
        } else {
            // NaN or x <= -1.0: 0 (`be` holds when unordered); (-1, 0) truncates to 0.
            self.fconst(V1, bits(F64_NEG_1, F32_NEG_1), double);
            x::ucomis(self.code, double, V0, V1);
            done[n] = self.wide_when(Cc::Be, 0, 0);
            n += 1;
            // x >= 2^128 (for `f32`, +inf): MAX.
            self.fconst(V1, bits(F64_2_128, F32_INF), double);
            x::ucomis(self.code, double, V0, V1);
            done[n] = self.wide_when(Cc::Ae, u64::MAX, u64::MAX);
            n += 1;
        }
        self.call_routine(match (op == Op::FptoSi, double) {
            (true, true) => Routine::Fixdfti,
            (false, true) => Routine::Fixunsdfti,
            (true, false) => Routine::Fixsfti,
            (false, false) => Routine::Fixunssfti,
        });
        for &at in &done[..n] {
            self.land(at);
        }
        self.stw(RAX, inst, 0);
        self.stw(RDX, inst, 1);
        Ok(())
    }

    /// When `cc` holds: `rax:rdx = lo:hi` and a jump to the end, whose field it answers.
    fn wide_when(&mut self, cc: Cc, lo: u64, hi: u64) -> u32 {
        let over = self.forward(Some(cc.invert()));
        self.imm(RAX, lo);
        self.imm(RDX, hi);
        let jump = self.forward(None);
        self.land(over);
        jump
    }
}
