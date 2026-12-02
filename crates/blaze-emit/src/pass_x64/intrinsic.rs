//! `target_intrinsic` of an x86-64 intrinsic (blaze-lir target_x86.rs, the one home of the
//! rows) in the x86-64 Reference tier.
//!
//! Every LIR value lives in its cell and no register is held across an instruction
//! (pass_x64.rs), so the row's instructions may use every caller-saved register. The operands
//! that are not immediates (integers, and the addresses of vectors and of a vector result) are
//! loaded from their cells into `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9` in order; the row's
//! text is assembled by the x86-64 assembler (asm_x64.rs) with `{imm}` the immediate's low
//! byte; an integer result is read from `rax`, a pair's from `rax` and `rdx`, each narrowed to
//! its type (the cell invariant) and stored to the result's cell.

use core::alloc::Allocator;

use blaze_lir::target_x86::{Arg, Ret, Template, X86Intrinsic};
use blaze_lir::{Op, Ty};

use super::{EmitError, Pass, R8, R9, RAX, RCX, RDI, RDX, RSI, RSP, XReg, unsupported, x};
use crate::asm_x64::{AsmError, Assembler, Syntax};

/// The registers the operands that are not immediates are loaded into, in order.
const ARGS: [XReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];

/// The most immediates a row takes (`llvm.prefetch.p0`'s three).
const IMMS_MOST: usize = 3;

/// `n` in decimal, in `buf`.
fn decimal(n: u8, buf: &mut [u8; 3]) -> &[u8] {
    let digits = [n / 100, n / 10 % 10, n % 10];
    let skip = match n {
        0..=9 => 2,
        10..=99 => 1,
        _ => 0,
    };
    for (slot, d) in buf.iter_mut().zip(digits) {
        *slot = b'0' + d;
    }
    &buf[skip..]
}

impl<A: Allocator + Clone> Pass<'_, '_, A> {
    /// `target_intrinsic` `inst` of x86-64 intrinsic `row` (see the module's comment).
    pub(super) fn x86_intrinsic(&mut self, inst: usize, op: Op, row: &X86Intrinsic) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        let _ = o.intrinsic();
        let values = o.values();
        let (tys, count) = row.operands();
        if values.len() != count {
            return Err(unsupported(inst, op, "an x86-64 intrinsic called with other than its row's operands"));
        }

        // Immediates read, the other operands loaded.
        let mut imms = [0u8; IMMS_MOST];
        let (mut n_imm, mut n_reg) = (0usize, 0usize);
        for (k, v) in values.iter().enumerate() {
            if view.ty(v) != tys[k] {
                return Err(unsupported(inst, op, "an x86-64 intrinsic's operand not of its row's type"));
            }
            if row.args.get(k) == Some(&Arg::Imm) {
                if view.op(v.index()) != Op::Iconst || n_imm == IMMS_MOST {
                    return Err(unsupported(inst, op, "an x86-64 intrinsic's immediate that is not a constant"));
                }
                // `iconst`'s one data word holds the value's low 32 bits at every width: the
                // instruction takes the low byte.
                imms[n_imm] = view.data[v.index()] as u8;
                n_imm += 1;
                continue;
            }
            let at = self.word_at(v.index(), 0);
            x::load_disp(self.code, 8, ARGS[n_reg], RSP, at);
            n_reg += 1;
        }

        // The instructions.
        let mut reader = Assembler::new(Syntax::Intel, self.code, 0, self.scratch);
        let refused = |e: AsmError| EmitError::Asm { inst: inst as u32, line: e.line, why: e.why, token: e.token };
        match row.template {
            Template::Text(text) => {
                let mut rest = text.as_bytes();
                while let Some(at) = rest.windows(5).position(|w| w == b"{imm}") {
                    reader.feed(&rest[..at]).map_err(refused)?;
                    let mut buf = [0u8; 3];
                    reader.feed(decimal(imms[0], &mut buf)).map_err(refused)?;
                    rest = &rest[at + 5..];
                }
                reader.feed(rest).map_err(refused)?;
            }
            Template::Prefetch => {
                // `llvm.prefetch.p0(p, rw, locality, cache)`: a data prefetch by locality; an
                // instruction-cache one is no instruction (LLVM's X86 lowering).
                let [_rw, locality, cache] = imms;
                if cache != 0 {
                    let text: &[u8] = match locality {
                        0 => b"prefetchnta byte ptr [rdi]",
                        1 => b"prefetcht2 byte ptr [rdi]",
                        2 => b"prefetcht1 byte ptr [rdi]",
                        3 => b"prefetcht0 byte ptr [rdi]",
                        _ => return Err(unsupported(inst, op, "`llvm.prefetch.p0` of a locality past 3")),
                    };
                    reader.feed(text).map_err(refused)?;
                }
            }
        }
        let sites = reader.finish().map_err(refused)?;
        if !sites.is_empty() {
            return Err(unsupported(inst, op, "an x86-64 intrinsic's instructions naming a symbol (a table bug)"));
        }

        // The result.
        match row.ret {
            Ret::None | Ret::Vec(_) => {}
            Ret::Int(ty) => {
                self.narrow_ty(RAX, ty);
                let at = self.word_at(inst, 0);
                x::store_disp(self.code, 8, RAX, RSP, at);
            }
            Ret::Pair(a, b) => {
                let members = view.members(view.ty(blaze_lir::Value(inst as u32)));
                if members.len() != 2 || Ty(members[0]) != a || Ty(members[1]) != b {
                    return Err(unsupported(inst, op, "an x86-64 intrinsic's pair result not of its row's types"));
                }
                self.narrow_ty(RAX, a);
                self.narrow_ty(RDX, b);
                let (lo, hi) = (self.word_at(inst, 0), self.word_at(inst, 1));
                x::store_disp(self.code, 8, RAX, RSP, lo);
                x::store_disp(self.code, 8, RDX, RSP, hi);
            }
        }
        Ok(())
    }
}
