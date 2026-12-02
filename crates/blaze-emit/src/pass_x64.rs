//! The x86-64 Reference tier: the record form of [`crate::emit`] for an x86-64 core (System V,
//! the base x86-64 instruction set with SSE2 and nothing past it). One forward pass over the
//! blocks in layout order, as the AArch64 pass (pass.rs) is: every value lives in its frame cell,
//! each instruction loads its operands, computes in caller-saved registers and stores its result,
//! so no register holds a value across an instruction and a call may take every caller-saved one.
//!
//! # The frame
//!
//! ```text
//! push rbp; mov rbp, rsp            ; blaze-code unwind.rs form 2: CFA = rbp + 16 from byte 4
//! sub rsp, FRAME                    ; patched at the end; a jump to the probe tail past 4 KiB
//! [and rsp, -ALIGN]                 ; a slot aligned past 16
//! ```
//!
//! From `rsp` up: the outgoing stack arguments (the most any call passes, sized before the first
//! block), then the value cells and the stack slots (pass/frame.rs's colorings, shared with the
//! AArch64 pass), then the staging words of block arguments. `rsp` does not move between the
//! prologue and the epilogue, so a landing block finds its frame as the call left it (the
//! unwinder restores `rsp` to its value at the call). A cell holds its value ZERO-EXTENDED to 64
//! bits, as the AArch64 pass's do (lib.rs, "Values"); a two-word value (`i128`, `f128`, a pair)
//! its low word at 0 and its high word at 8.
//!
//! # Calls (System V AMD64 psABI 3.2.3)
//!
//! An integer or pointer argument takes the next of `rdi rsi rdx rcx r8 r9`; an `i128` the next
//! two if both are free, else 16 bytes of the stack at a 16-byte boundary; a float the next of
//! `xmm0`..`xmm7`; past them, the stack in 8-byte words. A `byval` argument is copied whole onto
//! the stack (its class MEMORY); an `sret` pointer goes first, in `rdi`, and the callee returns it
//! in `rax`. A variadic call sets `al` to the vector registers it used. Returns: integers in `rax`
//! then `rdx`, floats in `xmm0` then `xmm1`. A call of a function goes through its import word
//! (`call [rip + x]`: a `RipCall` site of blaze-code record.rs), an indirect one through `r11`.
//!
//! # Unwinding
//!
//! Each call that may unwind gets a row covering its call instruction (pass/unwind.rs's rules:
//! none inside cleanup code, `Continue` for `resume`'s `_Unwind_Resume`). A landing block is
//! entered with the exception pointer in `rax` (the pinned library's gcc.rs `UNWIND_DATA_REG`,
//! DWARF registers 0 and 1: `rax`, `rdx`).
//!
//! # Traps
//!
//! `ud1 eax, [eax + code]` (blaze-code x64.rs `trap`): a LIR `trap`'s code, and the emitter's own
//! (division by zero, a signed division's overflow, `unreachable`).
//!
//! `asm!` blocks are assembled by blaze's own x86-64 assembler (pass_x64/asm.rs, asm_x64.rs).
//!
//! Refused by name: `asm!` with `label` operands, naked functions, a C-variadic definition, vector operations (made
//! scalar by legalize before this pass), the conversions of `f16` (no F16C in the base set), the
//! machine register reads, and the atomics of an `i128` (no `cmpxchg16b` in the base set).

use core::alloc::Allocator;

use blaze_code::record::Held;
use blaze_code::unwind::{Action, Row};
use blaze_lir::{
    Block, BlockKind, Flags, Op, Scalar, Ty, Value, View,
    func::{Conv, Ext, NONE, ParamKind, ParamRec, SigId, SigRec},
    op::Target,
};
use blaze_own::{AVec, Alloc, Vec};

use crate::pass::FloatWidth;
use crate::pass::frame;
use crate::pass::sites::{Form, SiteRow, SiteTo};
use crate::sota::enc_x64::{self as x, Cc, R8, R9, R10, R11, RAX, RBP, RCX, RDI, RDX, RSI, RSP, XReg};
use crate::{EmitError, Isa, RelocTo, Routine};

mod asm;
mod intrinsic;
mod call;
mod float;
mod int;
mod mem;
mod wide;

/// The frame's bound: a cell's displacement from `rsp` fits 32 bits with room to spare.
const FRAME_LIMIT: u64 = 1 << 24;
/// A page: past it, the frame is probed a page at a time (the probe tail).
const PAGE: u32 = 4096;
/// The integer argument registers, in order.
pub(crate) const ARG_GPRS: [XReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
/// The integer return registers, in order.
const RET_GPRS: [XReg; 2] = [RAX, RDX];

/// What a rel32 field reaches.
#[derive(Clone, Copy, Debug)]
enum Label {
    Block(u32),
    /// The data row placed `i`th, in the code part.
    Data(u32),
}

/// Where a System V argument or parameter is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Place {
    Gpr(XReg),
    /// An `i128`: low word, high word.
    Gpr2(XReg, XReg),
    Xmm(u8, FloatWidth),
    /// Bytes `at..at + len` of the stacked area (the caller's `rsp` at the call is 0).
    Stack { at: u32, len: u32 },
}

/// One walk over a signature's values (psABI 3.2.3, "Parameter Passing").
#[derive(Clone, Copy, Default)]
pub(crate) struct Walk {
    gpr: usize,
    xmm: u8,
    stack: u32,
}

impl Walk {
    /// The place of the next value of `ty`; `None` for a type no register class holds (a
    /// compound, a vector).
    pub(crate) fn next(&mut self, ty: Ty) -> Option<Place> {
        if let Some(w) = FloatWidth::of(ty) {
            if self.xmm < 8 {
                self.xmm += 1;
                return Some(Place::Xmm(self.xmm - 1, w));
            }
            return Some(match w {
                FloatWidth::Quad => self.memory(16, 16),
                _ => self.memory(8, 8),
            });
        }
        if !ty.is_scalar() {
            return None;
        }
        match ty.elem() {
            Scalar::I128 => match self.gpr + 2 <= ARG_GPRS.len() {
                true => {
                    self.gpr += 2;
                    Some(Place::Gpr2(ARG_GPRS[self.gpr - 2], ARG_GPRS[self.gpr - 1]))
                }
                false => Some(self.memory(16, 16)),
            },
            Scalar::None => None,
            _ => match self.gpr < ARG_GPRS.len() {
                true => {
                    self.gpr += 1;
                    Some(Place::Gpr(ARG_GPRS[self.gpr - 1]))
                }
                false => Some(self.memory(8, 8)),
            },
        }
    }

    /// `len` bytes of the stacked area at `align` (each word-rounded).
    pub(crate) fn memory(&mut self, len: u32, align: u32) -> Place {
        let at = self.stack.next_multiple_of(align.max(8));
        self.stack = at + len.next_multiple_of(8);
        Place::Stack { at, len }
    }

    /// The vector registers taken: `al` of a variadic call.
    pub(crate) fn xmms(&self) -> u8 {
        self.xmm
    }

    /// The stacked area's bytes.
    pub(crate) fn stacked(&self) -> u32 {
        self.stack
    }
}

/// A call's unwind row as the pass sees it: its instruction and, for an `invoke`, its landing
/// block, resolved to an offset once every block is placed.
#[derive(Clone, Copy)]
struct CallRow {
    start: u32,
    len: u32,
    landing: Option<Block>,
}

pub(crate) struct Pass<'a, 'c, A: Allocator> {
    view: View<'a>,
    scratch: Alloc<'c>,
    code: &'c mut Vec<u8, A>,
    form: &'c mut Form<A>,
    rows: &'c mut Vec<Row, A>,
    calls: AVec<'c, CallRow>,
    /// Per block: whether it is cleanup code (pass/unwind.rs's rule).
    cleanup: AVec<'c, bool>,
    rets: &'a [ParamRec],
    /// The `sret` parameter's cell, returned in `rax`.
    sret: Option<usize>,
    /// (the rel32 field, what it reaches).
    patches: AVec<'c, (u32, Label)>,
    block_at: AVec<'c, u32>,
    data_index: AVec<'c, u32>,
    placed: AVec<'c, u32>,
    cell_at: AVec<'c, u32>,
    wide_pair_at: AVec<'c, u32>,
    slot_at: AVec<'c, u32>,
    /// The outgoing stack arguments' bytes: where the cells start, from `rsp`.
    out: u32,
    /// Where the staging words start, from the cells' start.
    staging_at: u32,
    staging: u32,
    sole_switch_default: AVec<'c, u32>,
    block: Block,
}

/// Runs the pass over `view` (legalized, verified), writing the instructions and the rows that
/// follow them to `code`, the record form's rows to `form` and the unwind rows to `rows`.
pub(crate) fn run<A: Allocator + Clone>(
    view: View<'_>,
    isa: Isa,
    code: &mut Vec<u8, A>,
    form: &mut Form<A>,
    rows: &mut Vec<Row, A>,
    scratch: Alloc<'_>,
) -> Result<(), EmitError> {
    if isa.arch != crate::Arch::X86_64 {
        return Err(EmitError::Signature { why: "the x86-64 pass emits x86-64 alone" });
    }
    if isa.os != crate::Os::Linux {
        return Err(EmitError::Signature { why: "an x86-64 system other than Linux (its thread-locals and its unwinder)" });
    }
    if view.head.ptr_bits != 64 {
        return Err(EmitError::Signature { why: "a target whose pointers are not 64 bits" });
    }
    let Some(&sig_rec) = usize::try_from(view.head.sig).ok().and_then(|i| view.sigs.get(i)) else {
        return Err(EmitError::Signature { why: "no signature row" });
    };
    if view.head.attrs & blaze_lir::func::FnAttrs::NAKED != 0 {
        return Err(EmitError::Signature { why: "a `#[unsafe(naked)]` function on x86-64 (its `naked_asm!` is not assembled)" });
    }
    if sig_rec.bits & SigRec::VARIADIC != 0 {
        return Err(EmitError::Signature { why: crate::pass::variadic::VARIADIC_DEFINITION });
    }
    let sig = view.sig(SigId(view.head.sig));
    check_sig(sig_rec, sig.params)?;

    let cells = frame::layout_cells(view, scratch)?;
    let slots = frame::pack_slots(view, cells.end, scratch)?;
    let staging_at = slots.end.next_multiple_of(8);
    let out = outgoing(view)?;
    if u64::from(out) + staging_at >= FRAME_LIMIT {
        return Err(EmitError::TooLarge { what: "the frame (16 MiB)" });
    }
    let most_align = slots.most_align;
    let mut block_at = AVec::with_capacity_in(view.blocks(), scratch);
    block_at.resize(view.blocks(), NONE);
    let mut data_index = AVec::with_capacity_in(view.datas.len(), scratch);
    data_index.resize(view.datas.len(), NONE);
    let mut cleanup = AVec::with_capacity_in(view.blocks(), scratch);
    cleanup.resize(view.blocks(), false);
    let mut pass = Pass {
        view,
        scratch,
        code,
        form,
        rows,
        calls: AVec::new_in(scratch),
        cleanup,
        rets: sig.rets,
        sret: None,
        patches: AVec::new_in(scratch),
        block_at,
        data_index,
        placed: AVec::new_in(scratch),
        cell_at: cells.cell_at,
        wide_pair_at: cells.wide_pair_at,
        slot_at: slots.slot_at,
        out,
        staging_at: staging_at as u32,
        staging: 0,
        sole_switch_default: frame::sole_switch_defaults(view, scratch),
        block: Block(0),
    };

    // The prologue (blaze-code unwind.rs form 2), then the frame's room, patched at the end.
    pass.bytes(&[0x55, 0x48, 0x89, 0xe5]);
    let frame_at = pass.here();
    pass.bytes(&[0x48, 0x81, 0xec, 0, 0, 0, 0]);
    if most_align > 16 {
        let mask = i32::try_from(-(most_align as i64)).map_err(|_| EmitError::TooLarge { what: "a slot's alignment" })?;
        pass.bytes(&[0x48, 0x81, 0xe4]);
        pass.bytes(&mask.to_le_bytes());
    }
    pass.params(sig.params)?;
    pass.find_cleanup();
    for block in 0..view.blocks() {
        let b = Block(block as u32);
        pass.block_at[block] = pass.here();
        pass.block = b;
        pass.block_entry(b);
        let next = (block + 1 < view.blocks()).then_some(block as u32 + 1);
        let range = view.block(b);
        for inst in view.params(b).end..range.end {
            pass.lower(inst, next)?;
        }
    }
    pass.finish(frame_at)
}

/// The signature's rules: the C convention, at most one `sret`.
fn check_sig(rec: SigRec, params: &[ParamRec]) -> Result<(), EmitError> {
    if rec.conv != Conv::C as u8 {
        return Err(EmitError::Signature { why: "a calling convention other than the target's C one" });
    }
    if params.iter().filter(|it| it.kind == ParamKind::Sret as u8).count() > 1 {
        return Err(EmitError::Signature { why: "more than one `sret` parameter" });
    }
    Ok(())
}

/// The most stacked bytes any call of `view` passes, rounded to 16: the outgoing area at the
/// frame's bottom, so `rsp` never moves in the body.
fn outgoing(view: View<'_>) -> Result<u32, EmitError> {
    let mut most = 0u32;
    for inst in 0..view.len() {
        let op = view.op(inst);
        if !matches!(op, Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect) {
            continue;
        }
        let mut o = view.operands(inst);
        match op {
            Op::Call | Op::Invoke => {
                o.reference();
            }
            _ => {
                o.value();
            }
        }
        let sig_id = o.sig();
        if matches!(op, Op::Invoke | Op::InvokeIndirect) {
            o.block();
            o.block();
        }
        let args = o.values();
        let sig = view.sig(sig_id);
        let walk = call::classify(view, sig.params, args, inst, op)?;
        most = most.max(walk.stacked());
    }
    Ok(most.next_multiple_of(16))
}

pub(crate) fn unsupported(inst: usize, op: Op, why: &'static str) -> EmitError {
    EmitError::Unsupported { inst: inst as u32, op, why }
}

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    fn here(&self) -> u32 {
        self.code.len() as u32
    }

    fn bytes(&mut self, b: &[u8]) {
        self.code.extend_from_slice(b);
    }

    /// The width of a value of `ty` in a cell: an integer of at most 64 bits or a pointer.
    fn width(&self, ty: Ty) -> Option<u32> {
        if !ty.is_scalar() {
            return None;
        }
        match ty.elem() {
            Scalar::I1 => Some(1),
            Scalar::I8 => Some(8),
            Scalar::I16 => Some(16),
            Scalar::I32 => Some(32),
            Scalar::I64 => Some(64),
            Scalar::Ptr => Some(self.view.head.ptr_bits),
            Scalar::None | Scalar::I128 | Scalar::F16 | Scalar::F32 | Scalar::F64 | Scalar::F128 => None,
        }
    }

    fn width_of(&self, inst: usize, op: Op, value: Value) -> Result<u32, EmitError> {
        self.width(self.view.ty(value)).ok_or(unsupported(
            inst,
            op,
            "a value that is not an integer or pointer of at most 64 bits (i128, a float, a vector, a compound)",
        ))
    }

    fn result_width(&self, inst: usize, op: Op) -> Result<u32, EmitError> {
        self.width_of(inst, op, Value(inst as u32))
    }

    /// The displacement from `rsp` of word `w` of `value`'s cell (word 2 a wide pair's flag;
    /// words 2..8 an `asm` result's members past the second, pass/frame.rs `W64`).
    fn word_at(&self, value: usize, w: u32) -> i32 {
        let off = match w {
            0 | 1 => self.cell_at[value] + 8 * w,
            _ if self.wide_pair_at[value] != NONE => self.wide_pair_at[value],
            _ => self.cell_at[value] + 8 * w,
        };
        (self.out + off) as i32
    }

    /// How many 8-byte words a value takes (pass.rs `words_of`).
    fn words_of(&self, value: Value) -> u32 {
        let ty = self.view.ty(value);
        match ty.compound_row() {
            Some(_) if self.wide_pair_at[value.index()] != NONE => 3,
            Some(_) if frame::is_asm_multi(self.view, value.index()) => self.view.members(ty).len() as u32,
            Some(_) => 2,
            None if ty == Ty::I128 => 2,
            None => FloatWidth::of(ty).map_or(1, FloatWidth::words),
        }
    }

    /// `r = ` word `w` of `value`'s cell.
    fn ldw(&mut self, r: XReg, value: Value, w: u32) {
        let at = self.word_at(value.index(), w);
        x::load_disp(self.code, 8, r, RSP, at);
    }

    /// Word `w` of `inst`'s cell ` = r`.
    fn stw(&mut self, r: XReg, inst: usize, w: u32) {
        let at = self.word_at(inst, w);
        x::store_disp(self.code, 8, r, RSP, at);
    }

    fn ld(&mut self, r: XReg, value: Value) {
        self.ldw(r, value, 0);
    }

    fn st(&mut self, r: XReg, inst: usize) {
        self.stw(r, inst, 0);
    }

    /// Zero-extends the low `width` bits of `r` over it: the cell invariant.
    fn narrow(&mut self, r: XReg, width: u32) {
        match width {
            1 => x::alu_ri(self.code, false, 4, r, 1),
            8 => x::movzx_b(self.code, r, r),
            16 => x::movzx_w(self.code, r, r),
            32 => x::mov_rr(self.code, false, r, r),
            _ => {}
        }
    }

    /// Zero-extends a one-word value of `ty` in `r` from its bits: an integer's width, a
    /// float's (the bits above it unspecified where it arrives).
    fn narrow_ty(&mut self, r: XReg, ty: Ty) {
        match (self.width(ty), FloatWidth::of(ty)) {
            (Some(width), _) => self.narrow(r, width),
            (None, Some(FloatWidth::Single)) => self.narrow(r, 32),
            (None, Some(FloatWidth::Half)) => self.narrow(r, 16),
            _ => {}
        }
    }

    /// Sign-extends the low `width` bits of `r` over it.
    fn sext(&mut self, r: XReg, width: u32) {
        match width {
            1 => {
                x::shift_ri(self.code, true, 4, r, 63);
                x::shift_ri(self.code, true, 7, r, 63);
            }
            8 => x::movsx_b(self.code, r, r),
            16 => x::movsx_w(self.code, r, r),
            32 => x::movsxd(self.code, r, r),
            _ => {}
        }
    }

    fn imm(&mut self, r: XReg, value: u64) {
        x::mov_imm64(self.code, r, value);
    }

    /// `jmp` or `jcc` to `to`, its rel32 patched at the end.
    fn jump(&mut self, cc: Option<Cc>, to: Label) {
        let at = match cc {
            None => x::jmp_rel32(self.code),
            Some(cc) => x::jcc_rel32(self.code, cc),
        };
        self.patches.push((at as u32, to));
    }

    /// A forward `jmp`/`jcc` landed later by [`Self::land`]: its rel32 field.
    fn forward(&mut self, cc: Option<Cc>) -> u32 {
        (match cc {
            None => x::jmp_rel32(self.code),
            Some(cc) => x::jcc_rel32(self.code, cc),
        }) as u32
    }

    /// Points the forward jump whose field is at `at` here.
    fn land(&mut self, at: u32) {
        let rel = self.here() as i32 - (at as i32 + 4);
        self.code[at as usize..at as usize + 4].copy_from_slice(&rel.to_le_bytes());
    }

    /// A `jmp`/`jcc` back to `top`, already placed.
    fn back(&mut self, cc: Option<Cc>, top: u32) {
        let at = match cc {
            None => x::jmp_rel32(self.code),
            Some(cc) => x::jcc_rel32(self.code, cc),
        } as u32;
        let rel = top as i32 - (at as i32 + 4);
        self.code[at as usize..at as usize + 4].copy_from_slice(&rel.to_le_bytes());
    }

    /// `ud1` with `code` (blaze-code x64.rs).
    fn trap(&mut self, code: u32) {
        let bytes = blaze_code::x64::trap(code);
        self.bytes(&bytes);
    }

    /// Target intrinsic `inst`: `llvm.x86.sse2.pause` with no operand and no result is `pause`
    /// (`F3 90`; a core without SSE2 runs it as `rep nop`); a row of blaze-lir target_x86.rs
    /// is its instructions (pass_x64/intrinsic.rs). Any other name, an aarch64 barrier among
    /// them, is refused by name.
    fn target_intrinsic(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let mut o = self.view.operands(inst);
        let name = self.view.intrinsic_name(o.intrinsic());
        if let Some(row) = blaze_lir::target_x86::named(name) {
            return self.x86_intrinsic(inst, op, row);
        }
        if name != b"llvm.x86.sse2.pause" {
            return Err(unsupported(inst, op, "a target intrinsic blaze has no x86-64 encoding for (it has `llvm.x86.sse2.pause` and blaze-lir target_x86.rs's rows)"));
        }
        if !o.values().is_empty() {
            return Err(unsupported(inst, op, "`llvm.x86.sse2.pause` with operands"));
        }
        self.bytes(&[0xf3, 0x90]);
        Ok(())
    }

    /// Traps with `DIV_ZERO` when `r` is zero.
    fn trap_if_zero(&mut self, r: XReg) {
        x::test_rr(self.code, true, r, r);
        let ok = self.forward(Some(Cc::Ne));
        self.trap(blaze_code::trap::DIV_ZERO);
        self.land(ok);
    }

    /// A call site of `to`'s import word (`call [rip + x]`); answers the call instruction's
    /// start and length for its unwind row.
    fn call_import(&mut self, to: RelocTo) -> (u32, u32) {
        let start = self.here();
        let field = x::call_rip_got(self.code) as u32;
        self.form.sites.push(SiteRow { at: field, call: true, to: SiteTo::Import(to) });
        (start, self.here() - start)
    }

    /// `r = ` `to`'s import word (`mov r, [rip + x]`: a load site).
    fn load_import(&mut self, r: XReg, to: RelocTo) {
        let field = x::mov_rip_got(self.code, r) as u32;
        self.form.sites.push(SiteRow { at: field, call: false, to: SiteTo::Import(to) });
    }

    /// Calls `routine` (its arguments already in place): it never unwinds, so no row.
    fn call_routine(&mut self, routine: Routine) {
        self.call_import(RelocTo::Routine(routine));
    }

    /// The parameters, from their registers and the caller's stacked area to their cells.
    fn params(&mut self, params: &'a [ParamRec]) -> Result<(), EmitError> {
        let view = self.view;
        let entry = view.params(Block(0));
        let mut walk = Walk::default();
        // The `sret` pointer is the first argument (psABI 3.2.3, "Returning of Values").
        for (inst, param) in entry.clone().zip(params) {
            if param.kind == ParamKind::Sret as u8 {
                let Some(Place::Gpr(r)) = walk.next(Ty::PTR) else {
                    return Err(EmitError::Signature { why: "an `sret` parameter not in the first register" });
                };
                self.st(r, inst);
                self.sret = Some(inst);
            }
        }
        for (inst, param) in entry.zip(params) {
            if param.kind == ParamKind::Sret as u8 {
                continue;
            }
            let ty = view.ty(Value(inst as u32));
            if param.kind == ParamKind::Byval as u8 {
                let (size, align) = call::byval_of(view, param).map_err(|why| EmitError::Signature { why })?;
                let Place::Stack { at, .. } = walk.memory(size, 1 << align) else { unreachable!("memory is the stack") };
                // The copy the caller made is the parameter: its address.
                x::lea_base_disp(self.code, true, RAX, RBP, 16 + at as i32);
                self.st(RAX, inst);
                continue;
            }
            let place = walk.next(ty).ok_or(EmitError::Signature {
                why: "an entry parameter that is not an integer, a pointer, a float or an `i128`",
            })?;
            match place {
                Place::Gpr(r) => {
                    let width = self.width(ty).ok_or(EmitError::Signature { why: "an entry parameter of no integer width" })?;
                    self.narrow(r, width);
                    self.st(r, inst);
                }
                Place::Gpr2(lo, hi) => {
                    self.stw(lo, inst, 0);
                    self.stw(hi, inst, 1);
                }
                Place::Xmm(v, w) => self.xmm_in(v, w, inst),
                Place::Stack { at, len } => {
                    for k in 0..len.div_ceil(8) {
                        x::load_disp(self.code, 8, RAX, RBP, 16 + (at + 8 * k) as i32);
                        if len <= 8 {
                            self.narrow_ty(RAX, ty);
                        }
                        self.stw(RAX, inst, k);
                    }
                }
            }
        }
        Ok(())
    }

    /// Vector register `v`'s float of width `w` to `inst`'s cell, zero-extended.
    fn xmm_in(&mut self, v: u8, w: FloatWidth, inst: usize) {
        match w {
            FloatWidth::Quad => {
                let at = self.word_at(inst, 0);
                x::movdqu_store(self.code, v, RSP, at);
            }
            FloatWidth::Double => {
                x::mov_xmm_to_gpr(self.code, true, RAX, v);
                self.st(RAX, inst);
            }
            FloatWidth::Single => {
                x::mov_xmm_to_gpr(self.code, false, RAX, v);
                self.st(RAX, inst);
            }
            FloatWidth::Half => {
                x::mov_xmm_to_gpr(self.code, false, RAX, v);
                x::movzx_w(self.code, RAX, RAX);
                self.st(RAX, inst);
            }
        }
    }

    /// `value`'s float of width `w` to vector register `v`.
    fn xmm_out(&mut self, v: u8, w: FloatWidth, value: Value) {
        match w {
            FloatWidth::Quad => {
                let at = self.word_at(value.index(), 0);
                x::movdqu_load(self.code, v, RSP, at);
            }
            _ => {
                self.ld(RAX, value);
                x::mov_gpr_to_xmm(self.code, true, v, RAX);
            }
        }
    }

    /// Finds the cleanup code (pass/unwind.rs's rule): every block reached by ordinary edges
    /// from a `cleanup` or `terminate` landing block.
    fn find_cleanup(&mut self) {
        let view = self.view;
        let mut todo: AVec<'_, Block> = AVec::new_in(self.scratch);
        for b in 0..view.blocks() {
            if matches!(view.block_kind(Block(b as u32)), BlockKind::Cleanup | BlockKind::Terminate) {
                self.cleanup[b] = true;
                todo.push(Block(b as u32));
            }
        }
        while let Some(block) = todo.pop() {
            let cleanup = &mut self.cleanup;
            crate::pass::unwind::successors(&view, view.terminator(block), |next| {
                if !cleanup[next.index()] {
                    cleanup[next.index()] = true;
                    todo.push(next);
                }
            });
        }
    }

    /// At a block's first byte: a landing block's one parameter, the exception pointer the
    /// unwinder put in `rax`, to its cell.
    fn block_entry(&mut self, block: Block) {
        if self.view.block_kind(block).is_landing() {
            let param = self.view.params(block).start;
            self.st(RAX, param);
        }
    }

    /// The call instruction `[start, start + len)` was just put: its row (none inside cleanup
    /// code, unless `force`, `resume`'s).
    fn call_row(&mut self, start: u32, len: u32, landing: Option<Block>, force: bool) {
        match landing {
            Some(_) => self.calls.push(CallRow { start, len, landing }),
            None if !force && self.cleanup[self.block.index()] => {}
            None => self.calls.push(CallRow { start, len, landing: None }),
        }
    }

    /// Moves `to`'s arguments into its block's parameters (all read before any is written)
    /// and jumps there, unless it is `next` (pass.rs `edge`).
    fn edge(&mut self, to: Target<'_>, next: Option<u32>) -> Result<(), EmitError> {
        let start = self.view.params(to.block).start;
        let n = to.args.len();
        let span = |p: &Self, v: usize, words: u32| (p.word_at(v, 0), p.word_at(v, 0) + 8 * words as i32);
        let clobbered = to.args.iter().enumerate().any(|(k, arg)| {
            let (a0, a1) = span(self, arg.index(), self.words_of(arg).min(2));
            (0..k).any(|j| {
                let p = start + j;
                let (p0, p1) = span(self, p, self.words_of(Value(p as u32)).min(2));
                a0 < p1 && p0 < a1
            }) || self.words_of(arg) == 3
        });
        match clobbered {
            false => {
                for (k, arg) in to.args.iter().enumerate() {
                    if self.word_at(arg.index(), 0) != self.word_at(start + k, 0) {
                        for w in 0..self.words_of(arg) {
                            self.ldw(RAX, arg, w);
                            self.stw(RAX, start + k, w);
                        }
                    }
                }
            }
            true => {
                let most = to.args.iter().map(|arg| self.words_of(arg)).max().unwrap_or(2).max(2);
                let words = u32::try_from(most as usize * n).map_err(|_| EmitError::TooLarge { what: "a block's arguments" })?;
                if u64::from(self.out) + u64::from(self.staging_at) + 8 * u64::from(words) >= FRAME_LIMIT {
                    return Err(EmitError::TooLarge { what: "the frame (16 MiB)" });
                }
                self.staging = self.staging.max(words);
                let base = (self.out + self.staging_at) as i32;
                for (k, arg) in to.args.iter().enumerate() {
                    for w in 0..self.words_of(arg) {
                        self.ldw(RAX, arg, w);
                        x::store_disp(self.code, 8, RAX, RSP, base + 8 * (most as i32 * k as i32 + w as i32));
                    }
                }
                for (k, arg) in to.args.iter().enumerate() {
                    for w in 0..self.words_of(arg) {
                        x::load_disp(self.code, 8, RAX, RSP, base + 8 * (most as i32 * k as i32 + w as i32));
                        self.stw(RAX, start + k, w);
                    }
                }
            }
        }
        if next != Some(to.block.0) {
            self.jump(None, Label::Block(to.block.0));
        }
        Ok(())
    }

    /// Where the value a switch fell through on is at the `unreachable` at `inst` (pass.rs
    /// `held_at_unreachable`): `rax`, when the `unreachable` begins its block and that block's
    /// one incoming edge is a switch's default with no arguments.
    fn held_at_unreachable(&self, inst: usize) -> Held {
        let first = self.view.block(self.block).start == inst;
        let sole = self.sole_switch_default.get(self.block.index()).copied().unwrap_or(NONE);
        match first && sole != NONE {
            true => Held::Reg(RAX),
            false => Held::Unknown,
        }
    }

    /// Instruction `inst`, not a parameter. `next` is the block placed after this one.
    fn lower(&mut self, inst: usize, next: Option<u32>) -> Result<(), EmitError> {
        let view = self.view;
        let op = view.op(inst);
        let flags = view.flags(inst);
        // As pass.rs: promises and hints dropped, meanings honoured (an atomic's ordering is
        // honoured by x86-64's strong order, `seq_cst` stores by `xchg`).
        const ORDERING: u8 = 0x7;
        const ORDERINGS: u8 = 0x3f;
        let honoured = match op {
            Op::Load | Op::Store => Flags::VOLATILE.0,
            Op::AtomicLoad | Op::AtomicStore | Op::AtomicRmw => ORDERING | Flags::VOLATILE.0,
            Op::Cmpxchg => ORDERINGS | Flags::WEAK.0 | Flags::VOLATILE.0,
            Op::Fence => ORDERING | Flags::SINGLE_THREAD.0,
            _ => 0,
        };
        if op.info().flags.meanings_only(flags).0 & !honoured != 0 {
            return Err(unsupported(inst, op, "a flag that is a meaning it does not honour (`volatile` on a bulk operation)"));
        }
        let mut o = view.operands(inst);
        match op {
            Op::Uninit | Op::Assume | Op::SlotLive | Op::SlotDead => {}
            Op::Param => return Err(unsupported(inst, op, "a parameter after a block's first instruction")),
            Op::Jump => self.edge(o.target(), next)?,
            Op::Br => {
                let cond = o.value();
                let (then, otherwise) = (o.target(), o.target());
                self.ld(RAX, cond);
                x::test_rr(self.code, true, RAX, RAX);
                match then.args.is_empty() {
                    true => self.jump(Some(Cc::Ne), Label::Block(then.block.0)),
                    false => {
                        let skip = self.forward(Some(Cc::E));
                        self.edge(then, None)?;
                        self.land(skip);
                    }
                }
                self.edge(otherwise, next)?;
            }
            Op::Switch => self.switch(inst, op, next)?,
            Op::Return => self.ret(inst, op)?,
            Op::Trap => {
                let code = o.imm();
                if code >= blaze_code::trap::DIV_ZERO {
                    return Err(unsupported(inst, op, "a trap code from 0xff00 up (the emitter's own codes)"));
                }
                self.trap(code);
            }
            Op::Unreachable => {
                let at = self.here();
                self.trap(blaze_code::trap::UNREACHABLE);
                let held = self.held_at_unreachable(inst);
                self.form.unreachables.push((at, held));
            }
            Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect => {
                self.call(inst, op)?;
                if matches!(op, Op::Invoke | Op::InvokeIndirect) {
                    let mut o = view.operands(inst);
                    match op {
                        Op::Invoke => {
                            o.reference();
                        }
                        _ => {
                            o.value();
                        }
                    }
                    o.sig();
                    let normal = o.block();
                    if next != Some(normal.0) {
                        self.jump(None, Label::Block(normal.0));
                    }
                }
            }
            Op::TailCall | Op::TailCallIndirect => self.tail_call(inst, op)?,
            Op::Resume => {
                let exception = o.value();
                self.ld(RDI, exception);
                let (start, len) = self.call_import(RelocTo::Routine(Routine::UnwindResume));
                self.call_row(start, len, None, true);
            }
            Op::Asm => self.asm(inst, op)?,
            Op::AsmBr => return Err(unsupported(inst, op, "an `asm!` block with `label` operands on x86-64")),
            Op::Suspend | Op::Cancelled => {
                return Err(unsupported(inst, op, "a suspend reached the emitter: the coroutine pass did not run"));
            }
            Op::TargetIntrinsic => self.target_intrinsic(inst, op)?,
            Op::FrameAddress | Op::ReturnAddress | Op::StackPointer => {
                return Err(unsupported(inst, op, "a machine register read (frame or return address, stack pointer)"));
            }
            Op::Vconst
            | Op::Splat
            | Op::Extract
            | Op::Insert
            | Op::Shuffle
            | Op::Swizzle
            | Op::ReduceAdd
            | Op::ReduceMul
            | Op::ReduceAnd
            | Op::ReduceOr
            | Op::ReduceXor
            | Op::ReduceUmin
            | Op::ReduceUmax
            | Op::ReduceSmin
            | Op::ReduceSmax
            | Op::ReduceFadd
            | Op::ReduceFmul
            | Op::ReduceFmin
            | Op::ReduceFmax
            | Op::Bitmask
            | Op::MaskedLoad
            | Op::MaskedStore
            | Op::Gather
            | Op::Scatter => return Err(unsupported(inst, op, "a vector operation")),
            Op::Fconst
            | Op::FconstWide
            | Op::Fadd
            | Op::Fsub
            | Op::Fmul
            | Op::Fdiv
            | Op::Frem
            | Op::FminNum
            | Op::FmaxNum
            | Op::Fminimum
            | Op::Fmaximum
            | Op::Fcopysign
            | Op::Fneg
            | Op::Fabs
            | Op::Sqrt
            | Op::Floor
            | Op::Ceil
            | Op::Ftrunc
            | Op::Nearest
            | Op::Fround
            | Op::Fma
            | Op::Fmuladd
            | Op::Fcmp
            | Op::Fpext
            | Op::Fptrunc
            | Op::FptoUi
            | Op::FptoSi
            | Op::UitoFp
            | Op::SitoFp => self.float(inst, op)?,
            Op::Iconst
            | Op::IconstWide
            | Op::Null
            | Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Neg
            | Op::Udiv
            | Op::Sdiv
            | Op::Urem
            | Op::Srem
            | Op::And
            | Op::Or
            | Op::Xor
            | Op::Not
            | Op::Shl
            | Op::Lshr
            | Op::Ashr
            | Op::Rotl
            | Op::Rotr
            | Op::Umulhi
            | Op::Smulhi
            | Op::UaddSat
            | Op::SaddSat
            | Op::UsubSat
            | Op::SsubSat
            | Op::Umin
            | Op::Umax
            | Op::Smin
            | Op::Smax
            | Op::UaddOverflow
            | Op::SaddOverflow
            | Op::UsubOverflow
            | Op::SsubOverflow
            | Op::UmulOverflow
            | Op::SmulOverflow
            | Op::Clz
            | Op::Ctz
            | Op::Popcnt
            | Op::Bswap
            | Op::Bitrev
            | Op::Icmp
            | Op::Select
            | Op::Zext
            | Op::Sext
            | Op::Trunc
            | Op::Bitcast
            | Op::Freeze
            | Op::Project
            | Op::PtrAdd
            | Op::PtrAddr
            | Op::Expose
            | Op::FromExposed
            | Op::PtrWithAddr => self.int(inst, op)?,
            Op::FuncAddr
            | Op::DataAddr
            | Op::TlsAddr
            | Op::SlotAddr
            | Op::Load
            | Op::Store
            | Op::Memcpy
            | Op::Memmove
            | Op::Memset
            | Op::Memcmp
            | Op::AtomicLoad
            | Op::AtomicStore
            | Op::AtomicRmw
            | Op::Cmpxchg
            | Op::Fence => self.mem(inst, op)?,
        }
        Ok(())
    }

    fn switch(&mut self, inst: usize, op: Op, next: Option<u32>) -> Result<(), EmitError> {
        let mut o = self.view.operands(inst);
        let scrutinee = o.value();
        let default = o.target();
        let wide = self.view.ty(scrutinee) == Ty::I128;
        match wide {
            true => {
                self.ldw(RAX, scrutinee, 0);
                self.ldw(RDX, scrutinee, 1);
            }
            false => {
                self.width_of(inst, op, scrutinee)?;
                self.ld(RAX, scrutinee);
            }
        }
        for (words, to) in o.cases(scrutinee) {
            match wide {
                true => {
                    if words.len() != 4 {
                        return Err(unsupported(inst, op, "a 128-bit switch case of other than four words"));
                    }
                    let lo = u64::from(words[0]) | (u64::from(words[1]) << 32);
                    let hi = u64::from(words[2]) | (u64::from(words[3]) << 32);
                    self.imm(RCX, lo);
                    x::alu_rr(self.code, true, 0x31, RCX, RAX);
                    self.imm(R8, hi);
                    x::alu_rr(self.code, true, 0x31, R8, RDX);
                    x::alu_rr(self.code, true, 0x09, RCX, R8);
                }
                false => {
                    let value = words.iter().rev().fold(0u64, |it, &word| (it << 32) | u64::from(word));
                    match value <= i32::MAX as u64 {
                        true => x::alu_ri(self.code, true, 7, RAX, value as i32),
                        false => {
                            self.imm(RCX, value);
                            x::alu_rr(self.code, true, 0x39, RAX, RCX);
                        }
                    }
                }
            }
            match to.args.is_empty() {
                true => self.jump(Some(Cc::E), Label::Block(to.block.0)),
                false => {
                    let skip = self.forward(Some(Cc::Ne));
                    self.edge(to, None)?;
                    self.land(skip);
                }
            }
        }
        self.edge(default, next)
    }

    fn ret(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let values = self.view.operands(inst).values();
        if values.len() != self.rets.len() {
            return Err(unsupported(inst, op, "a return of other than the signature's values"));
        }
        let rets = self.rets;
        let (mut gpr, mut xmm) = (0usize, 0u8);
        for (value, ret) in values.iter().zip(rets) {
            let ty = Ty(ret.ty);
            if let Some(w) = FloatWidth::of(ty) {
                if xmm >= 2 {
                    return Err(unsupported(inst, op, "a return past `xmm1`"));
                }
                self.xmm_out(xmm, w, value);
                xmm += 1;
                continue;
            }
            if ty == Ty::I128 {
                if gpr != 0 {
                    return Err(unsupported(inst, op, "an `i128` return beside another integer return"));
                }
                self.ldw(RAX, value, 0);
                self.ldw(RDX, value, 1);
                gpr = 2;
                continue;
            }
            let width = self.width_of(inst, op, value)?;
            let Some(&r) = RET_GPRS.get(gpr) else {
                return Err(unsupported(inst, op, "a return past `rdx`"));
            };
            self.ld(r, value);
            if ret.ext == Ext::Sext as u8 {
                self.sext(r, width);
            }
            gpr += 1;
        }
        if let Some(sret) = self.sret {
            if gpr != 0 {
                return Err(unsupported(inst, op, "a return beside an `sret` parameter"));
            }
            self.ld(RAX, Value(sret as u32));
        }
        // `leave; ret`
        self.bytes(&[0xc9, 0xc3]);
        Ok(())
    }

    /// The frame's size, the probe tail, the unwind rows, the data, and every patch.
    fn finish(mut self, frame_at: u32) -> Result<(), EmitError> {
        let frame = (u64::from(self.out) + u64::from(self.staging_at) + 8 * u64::from(self.staging)).next_multiple_of(16);
        if frame >= FRAME_LIMIT {
            return Err(EmitError::TooLarge { what: "the frame (16 MiB)" });
        }
        let frame = frame as u32;
        match frame <= PAGE {
            // `sub rsp, imm32`.
            true => self.code[frame_at as usize + 3..frame_at as usize + 7].copy_from_slice(&frame.to_le_bytes()),
            false => {
                // `jmp tail` (5 bytes) and two `nop`s over the `sub`; the tail probes each page
                // it takes, so no access passes the guard page below the stack (pass/probe.rs).
                let tail = self.here();
                let rel = tail as i32 - (frame_at as i32 + 5);
                self.code[frame_at as usize] = 0xe9;
                self.code[frame_at as usize + 1..frame_at as usize + 5].copy_from_slice(&rel.to_le_bytes());
                self.code[frame_at as usize + 5] = 0x90;
                self.code[frame_at as usize + 6] = 0x90;
                // mov r11d, frame
                self.bytes(&[0x41, 0xbb]);
                self.bytes(&frame.to_le_bytes());
                let top = self.here();
                // cmp r11, 4096; jbe done
                x::alu_ri(self.code, true, int::alu::I_CMP, R11, PAGE as i32);
                let done = self.forward(Some(Cc::Be));
                // sub rsp, 4096; or qword [rsp], 0; sub r11, 4096; jmp top
                x::alu_ri(self.code, true, int::alu::I_SUB, RSP, PAGE as i32);
                self.bytes(&[0x48, 0x83, 0x0c, 0x24, 0x00]);
                x::alu_ri(self.code, true, int::alu::I_SUB, R11, PAGE as i32);
                self.back(None, top);
                self.land(done);
                // sub rsp, r11; jmp back past the `sub`
                x::alu_rr(self.code, true, int::alu::SUB, RSP, R11);
                self.back(None, frame_at + 7);
            }
        }
        // The unwind rows, each landing an offset.
        for call in self.calls.iter() {
            let row = match call.landing {
                None => Row { start: call.start, len: call.len, landing: 0, action: Action::Continue },
                Some(block) => {
                    let action = match self.view.block_kind(block) {
                        BlockKind::Cleanup => Action::Cleanup,
                        BlockKind::Catch => Action::Catch,
                        BlockKind::Terminate => Action::Terminate,
                        BlockKind::Normal | BlockKind::Cold => {
                            return Err(EmitError::Record { why: "an unwind edge to a block that is not a landing block" });
                        }
                    };
                    let landing = self.block_at[block.index()];
                    if landing == NONE {
                        return Err(EmitError::Record { why: "an unwind edge to a block never placed" });
                    }
                    Row { start: call.start, len: call.len, landing, action }
                }
            };
            self.rows.push(row);
        }
        self.form.insts = self.here();
        crate::pass::sites::place_rows(self.view, &mut self.placed, &mut self.data_index, &mut *self.code, self.form)?;
        if self.code.len() > u32::MAX as usize / 2 {
            return Err(EmitError::TooLarge { what: "the code (2 GiB)" });
        }
        let patches = core::mem::replace(&mut self.patches, AVec::new_in(self.scratch));
        for &(at, to) in patches.iter() {
            let target = match to {
                Label::Block(block) => self.block_at[block as usize],
                Label::Data(index) => self.form.data_at[index as usize],
            };
            let rel = target as i32 - (at as i32 + 4);
            self.code[at as usize..at as usize + 4].copy_from_slice(&rel.to_le_bytes());
        }
        Ok(())
    }
}
