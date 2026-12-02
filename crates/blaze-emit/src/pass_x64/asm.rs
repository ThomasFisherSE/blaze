//! `asm`: one x86-64 `asm!` block (blaze-lir func.rs `AsmRec`; blaze-build walk/asm.rs and
//! blaze-body-build asm.rs make it) in the x86-64 Reference tier.
//!
//! Every LIR value lives in its cell and no register is held across an instruction
//! (pass_x64.rs), so the block owns every caller-saved register while it runs:
//!
//! 1. Each operand gets a register: an explicit one (`in("eax") a`) as named, then each class
//!    operand the first free register of its class, in [`GPR_POOL`] or [`XMM_POOL`] order
//!    (`reg_abcd` only `rax`, `rcx`, `rdx`: `rbx` is LLVM's, and so rustc's, reserved base
//!    register). Every operand gets its own register (the Reference lets a late output share
//!    an input's; it never requires it). Refused as explicit operands, by name: `rbx`, `rbp`,
//!    `rsp` (the checker's reserved registers, refused again here as no register of this tier),
//!    `r12`..`r15` (callee-saved: the prologue saves only `rbp`), the high bytes `ah`..`dh`,
//!    and `ymm`/`zmm`/`k` registers (a cell holds at most 16 bytes).
//! 2. Inputs (`in`, `inout`, `inlateout`) are loaded from their cells: a general register takes
//!    the cell's low 8 bytes (the value zero-extended, a float its bits); an `xmm` register the
//!    cell's low 8 bytes (`movsd`, the upper half zeroed) or, for a 16-byte value (an `i128`,
//!    which a 128-bit vector operand is legalized to, or an `f128`), all 16 (`movdqu`). Bits of
//!    a register past the value are unspecified, as the Reference says of a narrower value.
//! 3. The template is read by the x86-64 assembler (asm_x64.rs): text pieces as they are, each
//!    placeholder as its register's name under its modifier (rustc's, for `reg` and
//!    `reg_abcd`: none and `r` the 64-bit name, `e` 32, `x` 16, `l` the low byte, `h` the high
//!    byte of `rax`..`rdx`; `reg_byte`: the byte register; `xmm_reg`: none and `x` `xmm`, `y`
//!    `ymm`), a `sym` operand as `$sym<n>` (asm_x64.rs takes `call {sym}`: an import word's
//!    call site), and in AT&T syntax (`options(att_syntax)`) each register with its `%`.
//! 4. Outputs are stored to the result's cell: one output to the cell itself, two to the
//!    pair's words, three to eight to the words of its 64-byte cell (pass/frame.rs
//!    `CellClass::W64`), member `k` at word `k`. A general register's output is zero-extended
//!    to its width first (the cell invariant); an `xmm` output of 4 or 8 bytes goes through
//!    `rax` once every general output is stored, so no operand register is overwritten while
//!    it still holds an output.
//!
//! The options need nothing here and are honoured by that: no value is held in a register
//! across the block, so without `nomem` the block may touch any memory, and without
//! `preserves_flags` change the flags; without `nostack` it may push below `rsp`, the frame's
//! bottom (nothing lives below it: there is no red zone in this tier). `noreturn` is the LIR
//! `unreachable` that follows the block. A `clobber_abi` needs no spills for the same reason.
//! A `label` operand (`asm_br`) is refused by name.

use core::alloc::Allocator;

use blaze_lir::{
    Op, Ty, Value,
    func::{AsmOperandKind, AsmPieceRec, AsmRec, RefId},
};

use super::{EmitError, FloatWidth, Pass, RAX, RSP, XReg, unsupported, x};
use crate::RelocTo;
use crate::asm_x64::{Assembler, AsmError, Syntax};
use crate::pass::frame::{ASM_MEMBERS_MOST, is_asm_multi};
use crate::pass::sites::{SiteRow, SiteTo};

/// The most operands one block may have here.
const OPERANDS_MOST: usize = 32;

/// The general registers a class operand takes, in order: every caller-saved one (System V
/// AMD64 psABI 3.2.1: all but `rbx`, `rbp`, `rsp`, `r12`..`r15`).
const GPR_POOL: [XReg; 9] = [RAX, 1, 2, 6, 7, 8, 9, 10, 11];

/// The `xmm` registers a class operand takes: `xmm0`..`xmm15` are all caller-saved.
const XMM_POOL: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

const GPR64: [&[u8]; 16] = [b"rax", b"rcx", b"rdx", b"rbx", b"rsp", b"rbp", b"rsi", b"rdi", b"r8", b"r9", b"r10", b"r11", b"r12", b"r13", b"r14", b"r15"];
const GPR32: [&[u8]; 16] = [b"eax", b"ecx", b"edx", b"ebx", b"esp", b"ebp", b"esi", b"edi", b"r8d", b"r9d", b"r10d", b"r11d", b"r12d", b"r13d", b"r14d", b"r15d"];
const GPR16: [&[u8]; 16] = [b"ax", b"cx", b"dx", b"bx", b"sp", b"bp", b"si", b"di", b"r8w", b"r9w", b"r10w", b"r11w", b"r12w", b"r13w", b"r14w", b"r15w"];
const GPR8: [&[u8]; 16] = [b"al", b"cl", b"dl", b"bl", b"spl", b"bpl", b"sil", b"dil", b"r8b", b"r9b", b"r10b", b"r11b", b"r12b", b"r13b", b"r14b", b"r15b"];
const HIGH8: [&[u8]; 4] = [b"ah", b"ch", b"dh", b"bh"];

/// A register bank.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bank {
    Gpr,
    Xmm,
}

/// A class operand's class.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    /// `reg`.
    Reg,
    /// `reg_abcd`: `rax`, `rbx`, `rcx`, `rdx` (here without `rbx`).
    Abcd,
    /// `reg_byte`.
    Byte,
    /// `xmm_reg`.
    Xmm,
}

/// One operand, placed.
#[derive(Clone, Copy, Debug)]
struct Placed {
    bank: Bank,
    reg: u8,
    /// A class operand's class (a placeholder may name it); `None` for an explicit register.
    class: Option<Class>,
    /// Its index among the block's `sym` operands.
    sym: Option<u32>,
    /// The value it takes in, for `in`, `inout` and `inlateout`.
    input: Option<Value>,
    /// Its member of the result, for `out`, `lateout`, `inout` and `inlateout`.
    member: Option<u32>,
}

/// The bank and number of explicit register `name` (the Reference's x86-64 register names), or
/// why it is refused.
fn explicit(name: &[u8]) -> Result<(Bank, u8), &'static str> {
    let find = |table: &[&[u8]]| table.iter().position(|&t| t == name);
    if let Some(n) = find(&GPR64).or_else(|| find(&GPR32)).or_else(|| find(&GPR16)).or_else(|| find(&GPR8)) {
        return match n {
            3 => Err("`rbx` as an `asm!` operand (LLVM reserves it)"),
            4 => Err("the stack pointer as an `asm!` operand"),
            5 => Err("the frame pointer `rbp` as an `asm!` operand"),
            12..=15 => Err("a callee-saved register r12..r15 as an `asm!` operand (the Reference tier saves none)"),
            n => Ok((Bank::Gpr, n as u8)),
        };
    }
    if find(&HIGH8).is_some() {
        return Err("a high-byte register (`ah`..`dh`) as an `asm!` operand");
    }
    if let Some(digits) = name.strip_prefix(b"xmm") {
        let n = match digits {
            [d] if d.is_ascii_digit() => d - b'0',
            [b'1', d] if (b'0'..=b'5').contains(d) => 10 + (d - b'0'),
            _ => return Err("an `xmm` register past `xmm15` (AVX-512) as an `asm!` operand"),
        };
        return Ok((Bank::Xmm, n));
    }
    if name.starts_with(b"ymm") || name.starts_with(b"zmm") || name.starts_with(b"k") {
        return Err("a `ymm`, `zmm` or mask register as an `asm!` operand (a cell holds at most 16 bytes)");
    }
    Err("a register name the x86-64 `asm!` rules have not")
}

/// Class `name`, or why it is refused.
fn class(name: &[u8]) -> Result<Class, &'static str> {
    match name {
        b"reg" => Ok(Class::Reg),
        b"reg_abcd" => Ok(Class::Abcd),
        b"reg_byte" => Ok(Class::Byte),
        b"xmm_reg" => Ok(Class::Xmm),
        b"ymm_reg" | b"zmm_reg" | b"kreg" | b"kreg0" => Err("an `asm!` operand of class `ymm_reg`, `zmm_reg` or `kreg` (a cell holds at most 16 bytes)"),
        _ => Err("an `asm!` register class x86-64 has not (`reg`, `reg_abcd`, `reg_byte`, `xmm_reg`)"),
    }
}

/// Register `p`'s name under template modifier `modifier` (0 for none), as rustc renders it
/// (rustc_codegen_llvm asm.rs `modifier_to_llvm`).
fn render(p: Placed, modifier: u32) -> Result<&'static [u8], &'static str> {
    let n = usize::from(p.reg);
    let m = char::from_u32(modifier).unwrap_or('?');
    match p.class {
        Some(Class::Reg | Class::Abcd) => match m {
            '\0' | 'r' => Ok(GPR64[n]),
            'e' => Ok(GPR32[n]),
            'x' => Ok(GPR16[n]),
            'l' => Ok(GPR8[n]),
            'h' if p.class == Some(Class::Abcd) && n < 4 => Ok(HIGH8[n]),
            _ => Err("a template modifier the `reg` class has not (`r`, `e`, `x`, `l`; `h` for `reg_abcd`)"),
        },
        Some(Class::Byte) => match m {
            '\0' => Ok(GPR8[n]),
            _ => Err("a template modifier on a `reg_byte` operand"),
        },
        Some(Class::Xmm) => {
            const XMM: [&[u8]; 16] = [b"xmm0", b"xmm1", b"xmm2", b"xmm3", b"xmm4", b"xmm5", b"xmm6", b"xmm7", b"xmm8", b"xmm9", b"xmm10", b"xmm11", b"xmm12", b"xmm13", b"xmm14", b"xmm15"];
            const YMM: [&[u8]; 16] = [b"ymm0", b"ymm1", b"ymm2", b"ymm3", b"ymm4", b"ymm5", b"ymm6", b"ymm7", b"ymm8", b"ymm9", b"ymm10", b"ymm11", b"ymm12", b"ymm13", b"ymm14", b"ymm15"];
            match m {
                '\0' | 'x' => Ok(XMM[n]),
                'y' => Ok(YMM[n]),
                _ => Err("a template modifier the `xmm_reg` class has not here (`x`, `y`)"),
            }
        }
        None => Err("an `asm!` placeholder naming an explicit register operand"),
    }
}

/// Bytes a value of `ty` takes in its cell: 8 (a one-word value) or 16 (`i128`, `f128`); `Err`
/// for a type no cell of this tier holds as one operand.
fn bytes_of(width: Option<u32>, ty: Ty) -> Result<u32, &'static str> {
    if ty == Ty::I128 {
        return Ok(16);
    }
    if width.is_some() {
        return Ok(8);
    }
    match FloatWidth::of(ty) {
        Some(FloatWidth::Quad) => Ok(16),
        Some(_) => Ok(8),
        None => Err("an `asm!` operand of a type no cell holds as one value (a vector or a compound: legalize did not lower it)"),
    }
}

impl<A: Allocator + Clone> Pass<'_, '_, A> {
    /// `asm` instruction `inst` (see the module's comment).
    pub(super) fn asm(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        let id = o.asm();
        let inputs = o.values();
        let rec = view.asms[id.index()];
        let operands = view.asm_operands_of(id);
        if operands.len() > OPERANDS_MOST {
            return Err(unsupported(inst, op, "an `asm!` block of more than 32 operands"));
        }

        // The result's members: none, the one output's type, a pair, or up to eight words.
        let result = view.ty(Value(inst as u32));
        let outputs = operands.iter().filter(|it| AsmOperandKind::from_byte(it.kind).is_some_and(AsmOperandKind::gives)).count();
        let members = match outputs {
            0 | 1 => None,
            n if n <= ASM_MEMBERS_MOST => {
                let members = view.members(result);
                if members.len() != n {
                    return Err(unsupported(inst, op, "an `asm!` block whose result's members are not its outputs"));
                }
                if n > 2 && !is_asm_multi(view, inst) {
                    return Err(unsupported(inst, op, "an `asm!` block of three or more outputs without its 64-byte cell"));
                }
                Some(members)
            }
            _ => return Err(unsupported(inst, op, "an `asm!` block of more than eight outputs")),
        };

        // 1. Registers: explicit ones and `sym`s first, then classes.
        let mut placed: [Option<Placed>; OPERANDS_MOST] = [None; OPERANDS_MOST];
        let (mut gpr_used, mut xmm_used) = (0u32, 0u32);
        let (mut next_input, mut next_member, mut syms) = (0usize, 0u32, 0u32);
        for (i, rec) in operands.iter().enumerate() {
            let kind = AsmOperandKind::from_byte(rec.kind).ok_or(unsupported(inst, op, "an `asm!` operand of no known kind"))?;
            match kind {
                AsmOperandKind::Sym => {
                    // The reference must be a function's: its import word is what `call` reads.
                    self.func_place(inst, op, RefId(rec.aux))?;
                    placed[i] = Some(Placed { bank: Bank::Gpr, reg: 0, class: None, sym: Some(syms), input: None, member: None });
                    syms += 1;
                    continue;
                }
                AsmOperandKind::Label => return Err(unsupported(inst, op, "a `label` operand of `asm!` (an `asm_br`) on x86-64")),
                _ => {}
            }
            let input = kind.takes().then(|| {
                next_input += 1;
                inputs.get(next_input - 1)
            });
            let member = kind.gives().then(|| {
                next_member += 1;
                next_member - 1
            });
            let name = view.asm_str(rec.reg_first, rec.reg_len);
            if rec.class != 0 {
                let c = class(name).map_err(|why| unsupported(inst, op, why))?;
                let bank = if c == Class::Xmm { Bank::Xmm } else { Bank::Gpr };
                placed[i] = Some(Placed { bank, reg: u8::MAX, class: Some(c), sym: None, input, member });
                continue;
            }
            let (bank, reg) = explicit(name).map_err(|why| unsupported(inst, op, why))?;
            let used = match bank {
                Bank::Gpr => &mut gpr_used,
                Bank::Xmm => &mut xmm_used,
            };
            if *used & (1 << reg) != 0 {
                return Err(unsupported(inst, op, "two `asm!` operands in one explicit register"));
            }
            *used |= 1 << reg;
            placed[i] = Some(Placed { bank, reg, class: None, sym: None, input, member });
        }
        for p in placed.iter_mut().flatten() {
            let Some(c) = p.class else { continue };
            let (pool, used): (&[u8], &mut u32) = match c {
                Class::Xmm => (&XMM_POOL[..], &mut xmm_used),
                Class::Abcd => (&GPR_POOL[..3], &mut gpr_used),
                Class::Reg | Class::Byte => (&GPR_POOL[..], &mut gpr_used),
            };
            let free = pool.iter().copied().find(|&r| *used & (1 << r) == 0);
            let reg = free.ok_or(unsupported(inst, op, "an `asm!` block of more class operands than the class has free registers"))?;
            *used |= 1 << reg;
            p.reg = reg;
        }

        // 2. Inputs.
        for p in placed.iter().flatten() {
            let Some(v) = p.input else { continue };
            let ty = view.ty(v);
            let bytes = bytes_of(self.width(ty), ty).map_err(|why| unsupported(inst, op, why))?;
            let at = self.word_at(v.index(), 0);
            match (p.bank, bytes) {
                (Bank::Gpr, 8) => x::load_disp(self.code, 8, p.reg, RSP, at),
                (Bank::Gpr, _) => return Err(unsupported(inst, op, "an `i128` or `f128` `asm!` operand in a general register")),
                (Bank::Xmm, 8) => x::load_fp_disp(self.code, true, p.reg, RSP, at),
                (Bank::Xmm, _) => x::movdqu_load(self.code, p.reg, RSP, at),
            }
        }

        // 3. The template.
        let syntax = match rec.options & AsmRec::ATT_SYNTAX != 0 {
            true => Syntax::Att,
            false => Syntax::Intel,
        };
        let mut reader = Assembler::new(syntax, self.code, syms, self.scratch);
        let refused = |e: AsmError| EmitError::Asm { inst: inst as u32, line: e.line, why: e.why, token: e.token };
        for piece in view.asm_pieces_of(id) {
            match piece.kind {
                AsmPieceRec::TEXT => reader.feed(view.asm_str(piece.a, piece.b)).map_err(refused)?,
                AsmPieceRec::OPERAND => {
                    let p = placed.get(piece.a as usize).copied().flatten().ok_or(unsupported(inst, op, "an `asm!` placeholder past its operands"))?;
                    if let Some(s) = p.sym {
                        if piece.b != 0 {
                            return Err(unsupported(inst, op, "a template modifier on a `sym` operand"));
                        }
                        let mut buf = [0u8; 16];
                        buf[..4].copy_from_slice(b"$sym");
                        let mut len = 4;
                        let mut digits = [0u8; 10];
                        let (mut v, mut nd) = (s, 0usize);
                        loop {
                            digits[nd] = b'0' + (v % 10) as u8;
                            nd += 1;
                            v /= 10;
                            if v == 0 {
                                break;
                            }
                        }
                        for &d in digits[..nd].iter().rev() {
                            buf[len] = d;
                            len += 1;
                        }
                        reader.feed(&buf[..len]).map_err(refused)?;
                        continue;
                    }
                    let name = render(p, piece.b).map_err(|why| unsupported(inst, op, why))?;
                    if syntax == Syntax::Att {
                        reader.feed(b"%").map_err(refused)?;
                    }
                    reader.feed(name).map_err(refused)?;
                }
                _ => return Err(unsupported(inst, op, "an `asm!` template piece of no known kind")),
            }
        }
        let sites = reader.finish().map_err(refused)?;
        if !sites.is_empty() {
            // The `sym` operands in order, their function places.
            let mut places = [0u32; OPERANDS_MOST];
            let mut k = 0usize;
            for rec in operands.iter() {
                if AsmOperandKind::from_byte(rec.kind) == Some(AsmOperandKind::Sym) {
                    places[k] = self.func_place(inst, op, RefId(rec.aux))?;
                    k += 1;
                }
            }
            for s in sites.iter() {
                let place = places[s.sym as usize];
                self.form.sites.push(SiteRow { at: s.field, call: true, to: SiteTo::Import(RelocTo::Func(place)) });
            }
        }

        // 4. Outputs: general registers first, then `xmm` ones through `rax`.
        let cell = |p: &Pass<'_, '_, A>, member: u32| -> (Ty, i32) {
            match members {
                None => (result, p.word_at(inst, 0)),
                Some(ms) => (Ty(ms[member as usize]), p.word_at(inst, member)),
            }
        };
        for p in placed.iter().flatten().filter(|p| p.bank == Bank::Gpr) {
            let Some(member) = p.member else { continue };
            let (ty, at) = cell(self, member);
            let bytes = bytes_of(self.width(ty), ty).map_err(|why| unsupported(inst, op, why))?;
            if bytes != 8 {
                return Err(unsupported(inst, op, "an `i128` or `f128` `asm!` output in a general register"));
            }
            self.narrow_ty(p.reg, ty);
            x::store_disp(self.code, 8, p.reg, RSP, at);
        }
        for p in placed.iter().flatten().filter(|p| p.bank == Bank::Xmm) {
            let Some(member) = p.member else { continue };
            let (ty, at) = cell(self, member);
            let bytes = bytes_of(self.width(ty), ty).map_err(|why| unsupported(inst, op, why))?;
            match bytes {
                8 => {
                    let wide = self.width(ty).map_or(FloatWidth::of(ty) == Some(FloatWidth::Double), |w| w > 32);
                    x::mov_xmm_to_gpr(self.code, wide, RAX, p.reg);
                    self.narrow_ty(RAX, ty);
                    x::store_disp(self.code, 8, RAX, RSP, at);
                }
                _ if members.is_none() => x::movdqu_store(self.code, p.reg, RSP, at),
                _ => return Err(unsupported(inst, op, "a 16-byte `asm!` output beside another output")),
            }
        }
        Ok(())
    }
}
