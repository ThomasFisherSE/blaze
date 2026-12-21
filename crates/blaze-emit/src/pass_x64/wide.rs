//! `i128` (pass/wide.rs's meanings): a value's 16-byte cell holds its low word at 0 and its high
//! word at 8; an operation loads both words of each operand, computes with the carries and
//! stores both words. Division and remainder are calls of the runtime's routines (`__udivti3`
//! and kin, System V: the dividend in `rdi:rsi`, the divisor in `rdx:rcx`, the result in
//! `rax:rdx`), after the zero and overflow checks LIR asks. The overflow operations give a wide
//! pair: the wrapped result in the cell, the flag in the third word.

use super::int::{alu, cc_of, is_signed};
use super::*;

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    /// `lo:hi = value`.
    fn ld2(&mut self, lo: XReg, hi: XReg, value: Value) {
        self.ldw(lo, value, 0);
        self.ldw(hi, value, 1);
    }

    /// `inst = lo:hi`.
    fn st2(&mut self, lo: XReg, hi: XReg, inst: usize) {
        self.stw(lo, inst, 0);
        self.stw(hi, inst, 1);
    }

    pub(super) fn wide(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        match op {
            Op::Iconst => {
                let value = i128::from(o.imm() as i32);
                self.imm(RAX, value as u64);
                self.imm(RDX, (value >> 64) as u64);
                self.st2(RAX, RDX, inst);
            }
            Op::IconstWide => {
                let words = o.constant();
                if words.len() != 4 {
                    return Err(unsupported(inst, op, "a 128-bit constant of other than four words"));
                }
                self.imm(RAX, u64::from(words[0]) | (u64::from(words[1]) << 32));
                self.imm(RDX, u64::from(words[2]) | (u64::from(words[3]) << 32));
                self.st2(RAX, RDX, inst);
            }
            Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RAX, RDX, a);
                self.ld2(R8, R9, b);
                let (lo, hi) = match op {
                    Op::Add => (alu::ADD, alu::ADC),
                    Op::Sub => (alu::SUB, alu::SBB),
                    Op::And => (alu::AND, alu::AND),
                    Op::Or => (alu::OR, alu::OR),
                    _ => (alu::XOR, alu::XOR),
                };
                x::alu_rr(self.code, true, lo, RAX, R8);
                x::alu_rr(self.code, true, hi, RDX, R9);
                self.st2(RAX, RDX, inst);
            }
            Op::Mul => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RAX, R9, a);
                self.ld2(R10, R11, b);
                x::mov_rr(self.code, true, R8, RAX);
                // a0·b0 whole, plus the low halves of a0·b1 and a1·b0 into the high word.
                x::mul_r64(self.code, R10);
                x::imul_rr(self.code, true, R8, R11);
                x::alu_rr(self.code, true, alu::ADD, RDX, R8);
                x::imul_rr(self.code, true, R9, R10);
                x::alu_rr(self.code, true, alu::ADD, RDX, R9);
                self.st2(RAX, RDX, inst);
            }
            Op::Neg => {
                self.ld2(RAX, RDX, o.value());
                // -(hi:lo) = neg lo; hi = -(hi + borrow).
                x::neg_r(self.code, true, RAX);
                x::alu_ri(self.code, true, alu::I_ADC, RDX, 0);
                x::neg_r(self.code, true, RDX);
                self.st2(RAX, RDX, inst);
            }
            Op::Not => {
                self.ld2(RAX, RDX, o.value());
                x::not_r(self.code, true, RAX);
                x::not_r(self.code, true, RDX);
                self.st2(RAX, RDX, inst);
            }
            Op::Shl | Op::Lshr | Op::Ashr => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RAX, RDX, a);
                // The amount modulo 128: `cl`'s low 6 bits shift within a word pair, bit 6
                // moves a whole word.
                self.ldw(RCX, b, 0);
                match op {
                    Op::Shl => {
                        x::double_shift_cl(self.code, true, RDX, RAX);
                        x::shift_cl(self.code, true, alu::SHL, RAX);
                    }
                    Op::Lshr => {
                        x::double_shift_cl(self.code, false, RAX, RDX);
                        x::shift_cl(self.code, true, alu::SHR, RDX);
                    }
                    _ => {
                        x::double_shift_cl(self.code, false, RAX, RDX);
                        x::shift_cl(self.code, true, alu::SAR, RDX);
                    }
                }
                // test cl, 64
                self.bytes(&[0xf6, 0xc1, 0x40]);
                let done = self.forward(Some(Cc::E));
                match op {
                    Op::Shl => {
                        x::mov_rr(self.code, true, RDX, RAX);
                        self.imm(RAX, 0);
                    }
                    Op::Lshr => {
                        x::mov_rr(self.code, true, RAX, RDX);
                        self.imm(RDX, 0);
                    }
                    _ => {
                        x::mov_rr(self.code, true, RAX, RDX);
                        x::shift_ri(self.code, true, alu::SAR, RDX, 63);
                    }
                }
                self.land(done);
                self.st2(RAX, RDX, inst);
            }
            Op::Icmp => {
                let cond = o.int_cond();
                let (a, b) = (o.value(), o.value());
                match cond {
                    blaze_lir::IntCond::Eq | blaze_lir::IntCond::Ne => {
                        self.ld2(RAX, RDX, a);
                        self.ld2(R8, R9, b);
                        x::alu_rr(self.code, true, alu::XOR, RAX, R8);
                        x::alu_rr(self.code, true, alu::XOR, RDX, R9);
                        x::alu_rr(self.code, true, alu::OR, RAX, RDX);
                        x::setcc_zext(self.code, cc_of(cond), RAX);
                    }
                    _ => {
                        // `cmp lo; sbb hi` sets the flags of the 128-bit `x - y`: a less-than
                        // is `x < y` as is, a greater-than `y < x`.
                        let swap = matches!(
                            cond,
                            blaze_lir::IntCond::Ugt | blaze_lir::IntCond::Ule | blaze_lir::IntCond::Sgt | blaze_lir::IntCond::Sle
                        );
                        let (x0, y0) = if swap { (b, a) } else { (a, b) };
                        self.ld2(RAX, RDX, x0);
                        self.ld2(R8, R9, y0);
                        x::alu_rr(self.code, true, alu::CMP, RAX, R8);
                        x::alu_rr(self.code, true, alu::SBB, RDX, R9);
                        let less = match (is_signed(cond), swap) {
                            (false, false) => match cond {
                                blaze_lir::IntCond::Ult => Cc::B,
                                _ => Cc::Ae,
                            },
                            (false, true) => match cond {
                                blaze_lir::IntCond::Ugt => Cc::B,
                                _ => Cc::Ae,
                            },
                            (true, false) => match cond {
                                blaze_lir::IntCond::Slt => Cc::L,
                                _ => Cc::Ge,
                            },
                            (true, true) => match cond {
                                blaze_lir::IntCond::Sgt => Cc::L,
                                _ => Cc::Ge,
                            },
                        };
                        x::setcc_zext(self.code, less, RAX);
                    }
                }
                self.st(RAX, inst);
            }
            Op::Zext | Op::Sext => {
                let a = o.value();
                let from = self.width_of(inst, op, a)?;
                self.ld(RAX, a);
                match op {
                    Op::Zext => self.imm(RDX, 0),
                    _ => {
                        self.sext(RAX, from);
                        x::mov_rr(self.code, true, RDX, RAX);
                        x::shift_ri(self.code, true, alu::SAR, RDX, 63);
                    }
                }
                self.st2(RAX, RDX, inst);
            }
            Op::Trunc => {
                let width = self.result_width(inst, op)?;
                self.ldw(RAX, o.value(), 0);
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Udiv | Op::Sdiv | Op::Urem | Op::Srem => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RDX, RCX, b);
                // Zero is both words zero.
                x::mov_rr(self.code, true, RAX, RDX);
                x::alu_rr(self.code, true, alu::OR, RAX, RCX);
                self.trap_if_zero(RAX);
                self.ld2(RDI, RSI, a);
                if op == Op::Sdiv {
                    // `-1` is both words all ones; `MIN` a low word of 0 and a high of 1 << 63.
                    x::mov_rr(self.code, true, RAX, RDX);
                    x::alu_rr(self.code, true, alu::AND, RAX, RCX);
                    x::alu_ri(self.code, true, alu::I_CMP, RAX, -1);
                    let not_minus_one = self.forward(Some(Cc::Ne));
                    self.imm(RAX, 1 << 63);
                    x::alu_rr(self.code, true, alu::XOR, RAX, RSI);
                    x::alu_rr(self.code, true, alu::OR, RAX, RDI);
                    let not_min = self.forward(Some(Cc::Ne));
                    self.trap(blaze_code::trap::DIV_OVERFLOW);
                    self.land(not_min);
                    self.land(not_minus_one);
                }
                self.call_routine(match op {
                    Op::Udiv => Routine::Udivti3,
                    Op::Urem => Routine::Umodti3,
                    Op::Sdiv => Routine::Divti3,
                    _ => Routine::Modti3,
                });
                self.st2(RAX, RDX, inst);
            }
            Op::UaddSat | Op::UsubSat | Op::SaddSat | Op::SsubSat => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RAX, RDX, a);
                self.ld2(R8, R9, b);
                let add = matches!(op, Op::UaddSat | Op::SaddSat);
                x::alu_rr(self.code, true, if add { alu::ADD } else { alu::SUB }, RAX, R8);
                x::alu_rr(self.code, true, if add { alu::ADC } else { alu::SBB }, RDX, R9);
                match op {
                    Op::UaddSat | Op::UsubSat => {
                        let ok = self.forward(Some(Cc::Ae));
                        let bound = if add { u64::MAX } else { 0 };
                        self.imm(RAX, bound);
                        self.imm(RDX, bound);
                        self.land(ok);
                    }
                    _ => {
                        let ok = self.forward(Some(Cc::No));
                        // MAX when the wrapped result reads negative, MIN when positive.
                        x::shift_ri(self.code, true, alu::SAR, RDX, 63);
                        x::mov_rr(self.code, true, RAX, RDX);
                        self.imm(RCX, 1 << 63);
                        x::alu_rr(self.code, true, alu::XOR, RDX, RCX);
                        self.land(ok);
                    }
                }
                self.st2(RAX, RDX, inst);
            }
            Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap | Op::Bitrev => {
                let a = o.value();
                self.ld2(RSI, RDI, a);
                match op {
                    Op::Clz | Op::Ctz => {
                        // The count of the word that decides, plus 64 when it is the second.
                        let (first, second) = if op == Op::Clz { (RDI, RSI) } else { (RSI, RDI) };
                        x::mov_rr(self.code, true, RAX, first);
                        x::test_rr(self.code, true, RAX, RAX);
                        let in_second = self.forward(Some(Cc::E));
                        self.bits(op, 64);
                        let done = self.forward(None);
                        self.land(in_second);
                        x::mov_rr(self.code, true, RAX, second);
                        self.bits(op, 64);
                        x::alu_ri(self.code, true, alu::I_ADD, RAX, 64);
                        self.land(done);
                        self.imm(RDX, 0);
                    }
                    Op::Popcnt => {
                        x::mov_rr(self.code, true, RAX, RSI);
                        self.popcount(RAX);
                        x::mov_rr(self.code, true, RSI, RAX);
                        x::mov_rr(self.code, true, RAX, RDI);
                        self.popcount(RAX);
                        x::alu_rr(self.code, true, alu::ADD, RAX, RSI);
                        self.imm(RDX, 0);
                    }
                    Op::Bswap => {
                        x::mov_rr(self.code, true, RAX, RDI);
                        x::bswap(self.code, true, RAX);
                        x::mov_rr(self.code, true, RDX, RSI);
                        x::bswap(self.code, true, RDX);
                    }
                    _ => {
                        x::mov_rr(self.code, true, RAX, RDI);
                        self.reverse64(RAX);
                        x::mov_rr(self.code, true, RDI, RAX);
                        x::mov_rr(self.code, true, RAX, RSI);
                        self.reverse64(RAX);
                        x::mov_rr(self.code, true, RDX, RAX);
                        x::mov_rr(self.code, true, RAX, RDI);
                    }
                }
                self.st2(RAX, RDX, inst);
            }
            Op::UaddOverflow | Op::SaddOverflow | Op::UsubOverflow | Op::SsubOverflow => {
                let (a, b) = (o.value(), o.value());
                self.ld2(RAX, RDX, a);
                self.ld2(R8, R9, b);
                let add = matches!(op, Op::UaddOverflow | Op::SaddOverflow);
                x::alu_rr(self.code, true, if add { alu::ADD } else { alu::SUB }, RAX, R8);
                x::alu_rr(self.code, true, if add { alu::ADC } else { alu::SBB }, RDX, R9);
                let cc = if matches!(op, Op::UaddOverflow | Op::UsubOverflow) { Cc::B } else { Cc::O };
                x::setcc_zext(self.code, cc, RCX);
                self.wide_pair(inst, op)?;
            }
            Op::UmulOverflow | Op::SmulOverflow => {
                let (a, b) = (o.value(), o.value());
                self.ld2(R8, R9, a);
                self.ld2(R10, R11, b);
                if op == Op::SmulOverflow {
                    // The magnitudes' product, its sign put back (the sign of `a ^ b` in `rdi`
                    // on the stack of registers: kept in `rdi` until the end).
                    x::mov_rr(self.code, true, RDI, R9);
                    x::alu_rr(self.code, true, alu::XOR, RDI, R11);
                    self.magnitude(R8, R9);
                    self.magnitude(R10, R11);
                }
                self.umul_wide();
                if op == Op::SmulOverflow {
                    // Past the signed range unless the magnitude is below 2^127, or exactly
                    // 2^127 with a negative sign.
                    x::test_rr(self.code, true, RDX, RDX);
                    let below = self.forward(Some(Cc::Ge));
                    x::test_rr(self.code, true, RDI, RDI);
                    let flagged = self.forward(Some(Cc::Ge));
                    x::test_rr(self.code, true, RAX, RAX);
                    let flagged_lo = self.forward(Some(Cc::Ne));
                    self.imm(R8, 1 << 63);
                    x::alu_rr(self.code, true, alu::CMP, RDX, R8);
                    let exact_min = self.forward(Some(Cc::E));
                    self.land(flagged);
                    self.land(flagged_lo);
                    self.imm(RCX, 1);
                    self.land(exact_min);
                    self.land(below);
                    // The sign put back.
                    x::test_rr(self.code, true, RDI, RDI);
                    let positive = self.forward(Some(Cc::Ge));
                    x::neg_r(self.code, true, RAX);
                    x::alu_ri(self.code, true, alu::I_ADC, RDX, 0);
                    x::neg_r(self.code, true, RDX);
                    self.land(positive);
                }
                self.wide_pair(inst, op)?;
            }
            _ => {
                return Err(unsupported(inst, op, "an `i128` rotation, minimum, maximum or high multiply (no reached function asks)"));
            }
        }
        Ok(())
    }

    /// `lo:hi = |lo:hi|` (as unsigned).
    fn magnitude(&mut self, lo: XReg, hi: XReg) {
        x::test_rr(self.code, true, hi, hi);
        let positive = self.forward(Some(Cc::Ge));
        x::neg_r(self.code, true, lo);
        x::alu_ri(self.code, true, alu::I_ADC, hi, 0);
        x::neg_r(self.code, true, hi);
        self.land(positive);
    }

    /// The unsigned 128-bit product of `r8:r9` and `r10:r11` in `rax:rdx`, and in `rcx` whether
    /// it overflowed: the bits from 128 up are not all zero, the cross-product test over the
    /// halves (`a1·b1`, the high halves of `a0·b1` and `a1·b0`, the middle sum's carries).
    /// Keeps `rdi`. `a0`, `a1` are `r8`, `r9`; `b0`, `b1` are `r10`, `r11`; `rsi` gathers the
    /// overflow (nonzero when it did).
    fn umul_wide(&mut self) {
        // a1 != 0 && b1 != 0: a1·b1 is at least 2^128.
        x::test_rr(self.code, true, R9, R9);
        x::setcc_zext(self.code, Cc::Ne, RAX);
        x::test_rr(self.code, true, R11, R11);
        x::setcc_zext(self.code, Cc::Ne, RCX);
        x::alu_rr(self.code, true, alu::AND, RAX, RCX);
        x::mov_rr(self.code, true, RSI, RAX);
        // a0·b1: its high half overflows; its low half starts the middle word (`r11`, as b1
        // is not read again).
        x::mov_rr(self.code, true, RAX, R8);
        x::mul_r64(self.code, R11);
        x::alu_rr(self.code, true, alu::OR, RSI, RDX);
        x::mov_rr(self.code, true, R11, RAX);
        // a1·b0: the same, its low half's carry out of the middle word an overflow.
        x::mov_rr(self.code, true, RAX, R9);
        x::mul_r64(self.code, R10);
        x::alu_rr(self.code, true, alu::OR, RSI, RDX);
        x::alu_rr(self.code, true, alu::ADD, R11, RAX);
        x::setcc_zext(self.code, Cc::B, RAX);
        x::alu_rr(self.code, true, alu::OR, RSI, RAX);
        // a0·b0: the low word, and its high half plus the middle word's carry an overflow.
        x::mov_rr(self.code, true, RAX, R8);
        x::mul_r64(self.code, R10);
        x::alu_rr(self.code, true, alu::ADD, RDX, R11);
        x::setcc_zext(self.code, Cc::B, R9);
        x::alu_rr(self.code, true, alu::OR, RSI, R9);
        x::test_rr(self.code, true, RSI, RSI);
        x::setcc_zext(self.code, Cc::Ne, RCX);
    }

    /// Stores `rax:rdx` and the flag in `rcx` as `inst`'s wide pair.
    fn wide_pair(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        if self.wide_pair_at[inst] == NONE {
            return Err(unsupported(inst, op, "a 128-bit overflow operation whose result is not a wide pair"));
        }
        self.stw(RAX, inst, 0);
        self.stw(RDX, inst, 1);
        self.stw(RCX, inst, 2);
        Ok(())
    }
}
