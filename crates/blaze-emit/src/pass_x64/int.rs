//! Integers and pointers of at most 64 bits (pass.rs `lower`'s and pass/int.rs's meanings): each
//! loads its operands, zero-extended (the cell invariant), computes in whole 64-bit registers and
//! stores a result zero-extended to its width. An `i128` goes to wide.rs; a cell of any type is
//! copied whole by the moves (`freeze`, `bitcast`, `select`, `project`).

use blaze_lir::IntCond;

use super::*;

/// The x86-64 condition of `cond` after `cmp a, b`.
pub(super) fn cc_of(cond: IntCond) -> Cc {
    match cond {
        IntCond::Eq => Cc::E,
        IntCond::Ne => Cc::Ne,
        IntCond::Ult => Cc::B,
        IntCond::Ule => Cc::Be,
        IntCond::Ugt => Cc::A,
        IntCond::Uge => Cc::Ae,
        IntCond::Slt => Cc::L,
        IntCond::Sle => Cc::Le,
        IntCond::Sgt => Cc::G,
        IntCond::Sge => Cc::Ge,
    }
}

pub(super) const fn is_signed(cond: IntCond) -> bool {
    matches!(cond, IntCond::Slt | IntCond::Sle | IntCond::Sgt | IntCond::Sge)
}

pub(super) const fn mask(width: u32) -> u64 {
    match width {
        64.. => u64::MAX,
        width => (1 << width) - 1,
    }
}

/// `sub`, `add`, `and`, `or`, `xor`, `cmp`, `adc`, `sbb` of [`x::alu_rr`] and [`x::alu_ri`].
pub(super) mod alu {
    pub(crate) const ADD: u8 = 0x01;
    pub(crate) const OR: u8 = 0x09;
    pub(crate) const ADC: u8 = 0x11;
    pub(crate) const SBB: u8 = 0x19;
    pub(crate) const AND: u8 = 0x21;
    pub(crate) const SUB: u8 = 0x29;
    pub(crate) const XOR: u8 = 0x31;
    pub(crate) const CMP: u8 = 0x39;
    /// The `/digit` of each in `alu_ri`.
    pub(crate) const I_ADD: u8 = 0;
    pub(crate) const I_ADC: u8 = 2;
    pub(crate) const I_AND: u8 = 4;
    pub(crate) const I_SUB: u8 = 5;
    pub(crate) const I_CMP: u8 = 7;
    /// The `/digit` of [`super::x::shift_ri`] and `shift_cl`.
    pub(crate) const ROL: u8 = 0;
    pub(crate) const ROR: u8 = 1;
    pub(crate) const SHL: u8 = 4;
    pub(crate) const SHR: u8 = 5;
    pub(crate) const SAR: u8 = 7;
}

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    /// Copies every word of `from`'s cell to `inst`'s.
    pub(super) fn copy_cell(&mut self, inst: usize, from: Value) {
        for w in 0..self.words_of(from) {
            self.ldw(RAX, from, w);
            self.stw(RAX, inst, w);
        }
    }

    pub(super) fn int(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let result = view.ty(Value(inst as u32));
        let first_ty = |view: View<'_>| view.ty(view.operands(inst).value());
        let wide = match op {
            Op::Iconst
            | Op::IconstWide
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Neg
            | Op::Not
            | Op::Shl
            | Op::Lshr
            | Op::Ashr
            | Op::Udiv
            | Op::Sdiv
            | Op::Urem
            | Op::Srem
            | Op::Zext
            | Op::Sext
            | Op::UaddSat
            | Op::UsubSat
            | Op::SaddSat
            | Op::SsubSat
            | Op::Rotl
            | Op::Rotr
            | Op::Umulhi
            | Op::Smulhi
            | Op::Umin
            | Op::Umax
            | Op::Smin
            | Op::Smax => result == Ty::I128,
            Op::Trunc
            | Op::Clz
            | Op::Ctz
            | Op::Popcnt
            | Op::Bswap
            | Op::Bitrev
            | Op::UaddOverflow
            | Op::SaddOverflow
            | Op::UsubOverflow
            | Op::SsubOverflow
            | Op::UmulOverflow
            | Op::SmulOverflow => first_ty(view) == Ty::I128,
            Op::Icmp => {
                let mut o = view.operands(inst);
                o.int_cond();
                view.ty(o.value()) == Ty::I128
            }
            _ => false,
        };
        if wide {
            return self.wide(inst, op);
        }
        let mut o = view.operands(inst);
        match op {
            Op::Iconst => {
                let width = self.result_width(inst, op)?;
                let word = o.imm();
                let value = match width {
                    ..=32 => u64::from(word) & mask(width),
                    _ => i64::from(word as i32) as u64,
                };
                self.imm(RAX, value);
                self.st(RAX, inst);
            }
            Op::IconstWide => {
                let width = self.result_width(inst, op)?;
                let words = o.constant();
                if width != 64 || words.len() != 2 {
                    return Err(unsupported(inst, op, "a wide constant of other than 64 bits"));
                }
                self.imm(RAX, u64::from(words[0]) | (u64::from(words[1]) << 32));
                self.st(RAX, inst);
            }
            Op::Null => {
                self.result_width(inst, op)?;
                self.imm(RAX, 0);
                self.st(RAX, inst);
            }
            Op::Add | Op::Sub | Op::Mul | Op::And | Op::Or | Op::Xor => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                match op {
                    Op::Add => x::alu_rr(self.code, true, alu::ADD, RAX, RCX),
                    Op::Sub => x::alu_rr(self.code, true, alu::SUB, RAX, RCX),
                    Op::Mul => x::imul_rr(self.code, true, RAX, RCX),
                    Op::And => x::alu_rr(self.code, true, alu::AND, RAX, RCX),
                    Op::Or => x::alu_rr(self.code, true, alu::OR, RAX, RCX),
                    _ => x::alu_rr(self.code, true, alu::XOR, RAX, RCX),
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Neg | Op::Not => {
                let width = self.result_width(inst, op)?;
                self.ld(RAX, o.value());
                match op {
                    Op::Neg => x::neg_r(self.code, true, RAX),
                    _ => x::not_r(self.code, true, RAX),
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Udiv | Op::Urem => {
                self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                self.trap_if_zero(RCX);
                self.imm(RDX, 0);
                x::div_r64(self.code, RCX);
                self.st(if op == Op::Udiv { RAX } else { RDX }, inst);
            }
            Op::Sdiv | Op::Srem => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                self.trap_if_zero(RCX);
                self.sext(RAX, width);
                self.sext(RCX, width);
                // `MIN / -1` traps (LIR's meaning; `idiv` would fault at 64 bits); `MIN % -1`
                // is 0, and any `x % -1` is, so `-1` skips the `idiv` for `srem`.
                x::alu_ri(self.code, true, alu::I_CMP, RCX, -1);
                let not_minus_one = self.forward(Some(Cc::Ne));
                match op {
                    Op::Sdiv => {
                        let min = match width {
                            64 => i64::MIN,
                            width => -(1i64 << (width - 1)),
                        };
                        self.imm(RDX, min as u64);
                        x::alu_rr(self.code, true, alu::CMP, RAX, RDX);
                        let not_min = self.forward(Some(Cc::Ne));
                        self.trap(blaze_code::trap::DIV_OVERFLOW);
                        self.land(not_min);
                        self.land(not_minus_one);
                        x::cqo(self.code);
                        x::idiv_r64(self.code, RCX);
                    }
                    _ => {
                        self.imm(RDX, 0);
                        let done = self.forward(None);
                        self.land(not_minus_one);
                        x::cqo(self.code);
                        x::idiv_r64(self.code, RCX);
                        self.land(done);
                        x::mov_rr(self.code, true, RAX, RDX);
                    }
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Shl | Op::Lshr | Op::Ashr => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.width_of(inst, op, b)?;
                self.ld(RAX, a);
                // The amount modulo the width, a power of two; at 1 bit it is 0.
                if width > 1 {
                    self.ld(RCX, b);
                    x::alu_ri(self.code, false, alu::I_AND, RCX, width as i32 - 1);
                    let ext = match op {
                        Op::Shl => alu::SHL,
                        Op::Lshr => alu::SHR,
                        _ => {
                            self.sext(RAX, width);
                            alu::SAR
                        }
                    };
                    x::shift_cl(self.code, true, ext, RAX);
                    self.narrow(RAX, width);
                }
                self.st(RAX, inst);
            }
            Op::Rotl | Op::Rotr => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                // A rotation turns by the amount modulo the width at each width (1 and 2 bytes:
                // the count's low 5 bits, then modulo the width; 4 and 8: the low 5 or 6 bits).
                if width > 1 {
                    self.ld(RCX, b);
                    let ext = if op == Op::Rotl { alu::ROL } else { alu::ROR };
                    x::shift_cl_sized(self.code, (width / 8) as u8, ext, RAX);
                    self.narrow(RAX, width);
                }
                self.st(RAX, inst);
            }
            Op::Umulhi | Op::Smulhi => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                match width {
                    64 => {
                        match op {
                            Op::Umulhi => x::mul_r64(self.code, RCX),
                            _ => x::imul_1op_r64(self.code, RCX),
                        }
                        self.st(RDX, inst);
                    }
                    _ => {
                        // Below 64 bits the whole product fits 64: its high half a shift away.
                        if op == Op::Smulhi {
                            self.sext(RAX, width);
                            self.sext(RCX, width);
                        }
                        x::imul_rr(self.code, true, RAX, RCX);
                        let ext = if op == Op::Smulhi { alu::SAR } else { alu::SHR };
                        x::shift_ri(self.code, true, ext, RAX, width as u8);
                        self.narrow(RAX, width);
                        self.st(RAX, inst);
                    }
                }
            }
            Op::UaddSat | Op::UsubSat | Op::SaddSat | Op::SsubSat => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                let signed = matches!(op, Op::SaddSat | Op::SsubSat);
                let add = matches!(op, Op::UaddSat | Op::SaddSat);
                match (signed, width) {
                    (false, _) if !add => {
                        // Below zero: 0.
                        x::alu_rr(self.code, true, alu::SUB, RAX, RCX);
                        let ok = self.forward(Some(Cc::Ae));
                        self.imm(RAX, 0);
                        self.land(ok);
                    }
                    (false, 64) => {
                        x::alu_rr(self.code, true, alu::ADD, RAX, RCX);
                        let ok = self.forward(Some(Cc::Ae));
                        self.imm(RAX, u64::MAX);
                        self.land(ok);
                    }
                    (false, _) => {
                        // The exact sum fits 64 bits: clamped to the width's most.
                        x::alu_rr(self.code, true, alu::ADD, RAX, RCX);
                        self.imm(RDX, mask(width));
                        x::alu_rr(self.code, true, alu::CMP, RAX, RDX);
                        x::cmovcc(self.code, true, Cc::A, RAX, RDX);
                    }
                    (true, 64) => {
                        x::alu_rr(self.code, true, if add { alu::ADD } else { alu::SUB }, RAX, RCX);
                        let ok = self.forward(Some(Cc::No));
                        // The wrapped result's sign is the true one's opposite: MAX when it
                        // reads negative, MIN when positive.
                        x::shift_ri(self.code, true, alu::SAR, RAX, 63);
                        self.imm(RCX, 1 << 63);
                        x::alu_rr(self.code, true, alu::XOR, RAX, RCX);
                        self.land(ok);
                    }
                    (true, _) => {
                        self.sext(RAX, width);
                        self.sext(RCX, width);
                        x::alu_rr(self.code, true, if add { alu::ADD } else { alu::SUB }, RAX, RCX);
                        let max = mask(width - 1);
                        self.imm(RDX, max);
                        x::alu_rr(self.code, true, alu::CMP, RAX, RDX);
                        x::cmovcc(self.code, true, Cc::G, RAX, RDX);
                        self.imm(RDX, !max);
                        x::alu_rr(self.code, true, alu::CMP, RAX, RDX);
                        x::cmovcc(self.code, true, Cc::L, RAX, RDX);
                    }
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Umin | Op::Umax | Op::Smin | Op::Smax => {
                let width = self.result_width(inst, op)?;
                let (a, b) = (o.value(), o.value());
                self.ld(RAX, a);
                self.ld(RCX, b);
                if matches!(op, Op::Smin | Op::Smax) {
                    self.sext(RAX, width);
                    self.sext(RCX, width);
                }
                x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
                let cc = match op {
                    Op::Umin => Cc::A,
                    Op::Umax => Cc::B,
                    Op::Smin => Cc::G,
                    _ => Cc::L,
                };
                x::cmovcc(self.code, true, cc, RAX, RCX);
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::UaddOverflow | Op::SaddOverflow | Op::UsubOverflow | Op::SsubOverflow | Op::UmulOverflow | Op::SmulOverflow => {
                self.overflow(inst, op)?
            }
            Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap | Op::Bitrev => {
                let width = self.result_width(inst, op)?;
                self.ld(RAX, o.value());
                self.bits(op, width);
                self.st(RAX, inst);
            }
            Op::Icmp => {
                self.result_width(inst, op)?;
                let cond = o.int_cond();
                let (a, b) = (o.value(), o.value());
                let width = self.width_of(inst, op, a)?;
                self.ld(RAX, a);
                self.ld(RCX, b);
                if is_signed(cond) {
                    self.sext(RAX, width);
                    self.sext(RCX, width);
                }
                x::alu_rr(self.code, true, alu::CMP, RAX, RCX);
                x::setcc_zext(self.code, cc_of(cond), RAX);
                self.st(RAX, inst);
            }
            Op::Select => {
                let (cond, a, b) = (o.value(), o.value(), o.value());
                self.width_of(inst, op, cond)?;
                self.ld(RDX, cond);
                x::test_rr(self.code, true, RDX, RDX);
                // `mov` and `cmov` keep the flags: every word picks on the one test.
                for w in 0..self.words_of(Value(inst as u32)) {
                    self.ldw(RAX, a, w);
                    self.ldw(RCX, b, w);
                    x::cmovcc(self.code, true, Cc::E, RAX, RCX);
                    self.stw(RAX, inst, w);
                }
            }
            Op::Zext | Op::Freeze | Op::PtrAddr | Op::Expose | Op::FromExposed | Op::Bitcast => {
                let a = o.value();
                if self.words_of(a) != self.words_of(Value(inst as u32)) && op != Op::Zext {
                    return Err(unsupported(inst, op, "a move between values of other sizes"));
                }
                if op == Op::Zext {
                    self.result_width(inst, op)?;
                    self.width_of(inst, op, a)?;
                }
                self.copy_cell(inst, a);
            }
            Op::PtrWithAddr => {
                self.result_width(inst, op)?;
                let (_, addr) = (o.value(), o.value());
                self.ld(RAX, addr);
                self.st(RAX, inst);
            }
            Op::Sext | Op::Trunc => {
                let width = self.result_width(inst, op)?;
                let a = o.value();
                let from = self.width_of(inst, op, a)?;
                self.ld(RAX, a);
                if op == Op::Sext {
                    self.sext(RAX, from);
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Project => {
                let (pair, k) = (o.value(), o.imm());
                if self.wide_pair_at[pair.index()] != NONE {
                    // A wide pair: member 0 the `i128` (words 0 and 1), member 1 its flag.
                    match k {
                        0 => {
                            for w in 0..2 {
                                self.ldw(RAX, pair, w);
                                self.stw(RAX, inst, w);
                            }
                        }
                        _ => {
                            self.ldw(RAX, pair, 2);
                            self.st(RAX, inst);
                        }
                    }
                    return Ok(());
                }
                // An `asm` result of three to eight outputs: member `k` at word `k`.
                if crate::pass::frame::is_asm_multi(self.view, pair.index()) {
                    if k >= self.words_of(pair) || self.words_of(Value(inst as u32)) != 1 {
                        return Err(unsupported(inst, op, "a member of an `asm` result that is not one of its one-word outputs"));
                    }
                    self.ldw(RAX, pair, k);
                    self.st(RAX, inst);
                    return Ok(());
                }
                if k > 1 || self.words_of(pair) != 2 || self.words_of(Value(inst as u32)) != 1 {
                    return Err(unsupported(inst, op, "a member of a compound that is not a pair of one-word values"));
                }
                self.ldw(RAX, pair, k);
                self.st(RAX, inst);
            }
            Op::PtrAdd => {
                self.result_width(inst, op)?;
                let (ptr, by) = (o.value(), o.value());
                let width = self.width_of(inst, op, by)?;
                self.ld(RAX, ptr);
                self.ld(RCX, by);
                self.sext(RCX, width);
                x::alu_rr(self.code, true, alu::ADD, RAX, RCX);
                self.st(RAX, inst);
            }
            _ => return Err(unsupported(inst, op, "an operation the integer lowering does not name")),
        }
        Ok(())
    }

    /// An overflow operation: the wrapped result at cell +0, whether it overflowed at +8.
    fn overflow(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let mut o = self.view.operands(inst);
        let (a, b) = (o.value(), o.value());
        let width = self.width_of(inst, op, a)?;
        if self.words_of(Value(inst as u32)) != 2 {
            return Err(unsupported(inst, op, "an overflow operation whose result is not a pair"));
        }
        let signed = matches!(op, Op::SaddOverflow | Op::SsubOverflow | Op::SmulOverflow);
        self.ld(RAX, a);
        self.ld(RCX, b);
        if signed {
            self.sext(RAX, width);
            self.sext(RCX, width);
        }
        // rax: the result's 64 bits; rdx: the flag.
        match (op, width) {
            (Op::UsubOverflow, _) => {
                x::alu_rr(self.code, true, alu::SUB, RAX, RCX);
                x::setcc_zext(self.code, Cc::B, RDX);
            }
            (Op::UaddOverflow, 64) => {
                x::alu_rr(self.code, true, alu::ADD, RAX, RCX);
                x::setcc_zext(self.code, Cc::B, RDX);
            }
            (Op::SaddOverflow | Op::SsubOverflow, 64) => {
                x::alu_rr(self.code, true, if op == Op::SaddOverflow { alu::ADD } else { alu::SUB }, RAX, RCX);
                x::setcc_zext(self.code, Cc::O, RDX);
            }
            (Op::UmulOverflow, 64) => {
                x::mul_r64(self.code, RCX);
                x::setcc_zext(self.code, Cc::B, RDX);
            }
            (Op::SmulOverflow, 64) => {
                x::imul_rr(self.code, true, RAX, RCX);
                x::setcc_zext(self.code, Cc::O, RDX);
            }
            (_, _) => {
                // Below 64 bits the exact result fits 64 (a product of two 32-bit values too).
                match op {
                    Op::UaddOverflow | Op::SaddOverflow => x::alu_rr(self.code, true, alu::ADD, RAX, RCX),
                    Op::SsubOverflow => x::alu_rr(self.code, true, alu::SUB, RAX, RCX),
                    _ => x::imul_rr(self.code, true, RAX, RCX),
                }
                // Overflowed when the exact result differs from itself extended back from the
                // width.
                x::mov_rr(self.code, true, RDX, RAX);
                match signed {
                    true => self.sext(RDX, width),
                    false => self.narrow(RDX, width),
                }
                x::alu_rr(self.code, true, alu::CMP, RDX, RAX);
                x::setcc_zext(self.code, Cc::Ne, RDX);
            }
        }
        self.narrow(RAX, width);
        self.stw(RAX, inst, 0);
        self.stw(RDX, inst, 1);
        Ok(())
    }

    /// `rax = op(rax)` at `width` (`clz`, `ctz`, `popcnt`, `bswap`, `bitrev`), `rax`
    /// zero-extended in and out; takes `rcx`, `rdx`.
    pub(super) fn bits(&mut self, op: Op, width: u32) {
        match op {
            Op::Clz | Op::Ctz => {
                // A zero counts `width`; else `bsr`'s index from the top, or `bsf`'s.
                x::test_rr(self.code, true, RAX, RAX);
                let zero = self.forward(Some(Cc::E));
                match op {
                    Op::Clz => {
                        x::bit_scan(self.code, true, RCX, RAX);
                        self.imm(RAX, u64::from(width - 1));
                        x::alu_rr(self.code, true, alu::SUB, RAX, RCX);
                    }
                    _ => x::bit_scan(self.code, false, RAX, RAX),
                }
                let done = self.forward(None);
                self.land(zero);
                self.imm(RAX, u64::from(width));
                self.land(done);
            }
            Op::Popcnt => self.popcount(RAX),
            Op::Bswap => match width {
                64 => x::bswap(self.code, true, RAX),
                32 => x::bswap(self.code, false, RAX),
                // rol ax, 8; then zero-extended
                16 => {
                    self.bytes(&[0x66, 0xc1, 0xc0, 0x08]);
                    self.narrow(RAX, 16);
                }
                // A value of one byte or less is its own byte swap.
                _ => {}
            },
            _ => {
                self.reverse64(RAX);
                if width < 64 {
                    x::shift_ri(self.code, true, alu::SHR, RAX, (64 - width) as u8);
                }
            }
        }
    }

    /// `r = popcount(r)` over 64 bits (no POPCNT in the base set: the parallel sum of bit
    /// counts, Hacker's Delight 5-2); takes `rcx`, `rdx` (`r` is neither).
    pub(super) fn popcount(&mut self, r: XReg) {
        x::mov_rr(self.code, true, RCX, r);
        x::shift_ri(self.code, true, alu::SHR, RCX, 1);
        self.imm(RDX, 0x5555_5555_5555_5555);
        x::alu_rr(self.code, true, alu::AND, RCX, RDX);
        x::alu_rr(self.code, true, alu::SUB, r, RCX);
        self.imm(RDX, 0x3333_3333_3333_3333);
        x::mov_rr(self.code, true, RCX, r);
        x::alu_rr(self.code, true, alu::AND, r, RDX);
        x::shift_ri(self.code, true, alu::SHR, RCX, 2);
        x::alu_rr(self.code, true, alu::AND, RCX, RDX);
        x::alu_rr(self.code, true, alu::ADD, r, RCX);
        x::mov_rr(self.code, true, RCX, r);
        x::shift_ri(self.code, true, alu::SHR, RCX, 4);
        x::alu_rr(self.code, true, alu::ADD, r, RCX);
        self.imm(RDX, 0x0f0f_0f0f_0f0f_0f0f);
        x::alu_rr(self.code, true, alu::AND, r, RDX);
        self.imm(RDX, 0x0101_0101_0101_0101);
        x::imul_rr(self.code, true, r, RDX);
        x::shift_ri(self.code, true, alu::SHR, r, 56);
    }

    /// `r = ` its 64 bits in reverse order: bits, pairs and nibbles swapped in place, then the
    /// bytes; takes `rcx`, `rdx` (`r` is neither).
    pub(super) fn reverse64(&mut self, r: XReg) {
        for (shift, m) in [(1u8, 0x5555_5555_5555_5555u64), (2, 0x3333_3333_3333_3333), (4, 0x0f0f_0f0f_0f0f_0f0f)] {
            self.imm(RDX, m);
            x::mov_rr(self.code, true, RCX, r);
            x::shift_ri(self.code, true, alu::SHR, RCX, shift);
            x::alu_rr(self.code, true, alu::AND, RCX, RDX);
            x::alu_rr(self.code, true, alu::AND, r, RDX);
            x::shift_ri(self.code, true, alu::SHL, r, shift);
            x::alu_rr(self.code, true, alu::OR, r, RCX);
        }
        x::bswap(self.code, true, r);
    }
}
