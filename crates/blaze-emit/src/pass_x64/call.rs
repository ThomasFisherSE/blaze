//! System V calls (the module doc of pass_x64.rs, "Calls"): each argument's place, a call's
//! arguments and returns, and the tail call.

use blaze_lir::op::Values;
use blaze_lir::func::{RefId, RefKind};

use super::*;

/// The most alignment a `byval` copy may ask, as log2: the outgoing area's 16.
const MOST_BYVAL_ALIGN: u8 = 4;

/// A `byval` parameter's pointee: its size and log2 alignment, from its facts.
pub(crate) fn byval_of(view: View<'_>, param: &ParamRec) -> Result<(u32, u8), &'static str> {
    let Some(facts) = view.facts(param) else { return Err("a `byval` parameter whose size is not told") };
    if facts.align > MOST_BYVAL_ALIGN {
        return Err("a `byval` parameter aligned past 16 bytes");
    }
    Ok((facts.size, facts.align))
}

/// The place of argument `arg` of `param` (`None` for a variadic value, classed by its type).
fn place(view: View<'_>, walk: &mut Walk, param: Option<&ParamRec>, arg: Value, inst: usize, op: Op) -> Result<Place, EmitError> {
    let place = match param {
        Some(p) if p.kind == ParamKind::Byval as u8 => {
            let (size, align) = byval_of(view, p).map_err(|why| unsupported(inst, op, why))?;
            Some(walk.memory(size, 1 << align))
        }
        Some(p) => walk.next(Ty(p.ty)),
        None => walk.next(view.ty(arg)),
    };
    place.ok_or(unsupported(inst, op, "an argument that is not an integer, a pointer, a float or an `i128`"))
}

fn is_sret(param: Option<&ParamRec>) -> bool {
    param.is_some_and(|p| p.kind == ParamKind::Sret as u8)
}

/// The walk over a call's arguments, the `sret` first: what the pre-pass sizes the outgoing
/// area by and the call places by, one classification.
pub(crate) fn classify(view: View<'_>, params: &[ParamRec], args: Values<'_>, inst: usize, op: Op) -> Result<Walk, EmitError> {
    let mut walk = Walk::default();
    if params.iter().any(|p| p.kind == ParamKind::Sret as u8) {
        walk.next(Ty::PTR);
    }
    for (k, arg) in args.iter().enumerate() {
        if !is_sret(params.get(k)) {
            place(view, &mut walk, params.get(k), arg, inst, op)?;
        }
    }
    Ok(walk)
}

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    /// The place of function reference `r`, refused unless it is a function's.
    pub(super) fn func_place(&self, inst: usize, op: Op, r: RefId) -> Result<u32, EmitError> {
        let rec = self.view.reference(r);
        match rec.kind == RefKind::Func as u32 {
            true => Ok(rec.place),
            false => Err(unsupported(inst, op, "a reference to a static or thread-local where a function is called")),
        }
    }

    /// A `call`, `call_indirect`, `invoke` or `invoke_indirect`: its stacked arguments and
    /// `byval` copies first (`rep movsb` takes `rdi`, `rsi`, `rcx`), then the registers, then
    /// the call and its row, then the returns to the cell.
    pub(super) fn call(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        let (direct, indirect) = match op {
            Op::Call | Op::Invoke => (Some(o.reference()), None),
            _ => (None, Some(o.value())),
        };
        let sig_id = o.sig();
        let landing = match op {
            Op::Invoke | Op::InvokeIndirect => {
                let _normal = o.block();
                Some(o.block())
            }
            _ => None,
        };
        let args = o.values();
        let sig = view.sig(sig_id);
        let rec = view.sigs[sig_id.index()];
        check_sig(rec, sig.params)?;
        let variadic = rec.bits & SigRec::VARIADIC != 0;
        if args.len() < sig.params.len() || (!variadic && args.len() != sig.params.len()) {
            return Err(unsupported(inst, op, "arguments other than the signature's parameters"));
        }
        let callee = match direct {
            Some(r) => Some(self.func_place(inst, op, r)?),
            None => None,
        };
        let mut walk = Walk::default();
        let mut sret = None;
        for (k, arg) in args.iter().enumerate() {
            if is_sret(sig.params.get(k)) {
                walk.next(Ty::PTR);
                sret = Some(arg);
            }
        }
        let mut regs: AVec<'_, (Value, Place, bool)> = AVec::new_in(self.scratch);
        for (k, arg) in args.iter().enumerate() {
            let param = sig.params.get(k);
            if is_sret(param) {
                continue;
            }
            let sext = param.is_some_and(|p| p.ext == Ext::Sext as u8);
            match place(view, &mut walk, param, arg, inst, op)? {
                Place::Stack { at, len } if param.is_some_and(|p| p.kind == ParamKind::Byval as u8) => {
                    // The copy is the argument (class MEMORY): `rep movsb` from the pointer.
                    x::lea_base_disp(self.code, true, RDI, RSP, at as i32);
                    self.ld(RSI, arg);
                    self.imm(RCX, u64::from(len));
                    x::rep_movsb(self.code);
                }
                Place::Stack { at, len } => {
                    for w in 0..len.div_ceil(8) {
                        self.ldw(RAX, arg, w);
                        if sext && len <= 8 {
                            let width = self.width_of(inst, op, arg)?;
                            self.sext(RAX, width);
                        }
                        x::store_disp(self.code, 8, RAX, RSP, (at + 8 * w) as i32);
                    }
                }
                place => regs.push((arg, place, sext)),
            }
        }
        if let Some(arg) = sret {
            self.ld(RDI, arg);
        }
        for &(arg, place, sext) in regs.iter() {
            match place {
                Place::Gpr(r) => {
                    self.ld(r, arg);
                    if sext {
                        let width = self.width_of(inst, op, arg)?;
                        self.sext(r, width);
                    }
                }
                Place::Gpr2(lo, hi) => {
                    self.ldw(lo, arg, 0);
                    self.ldw(hi, arg, 1);
                }
                Place::Xmm(v, w) => self.xmm_out(v, w, arg),
                Place::Stack { .. } => unreachable!("stacked arguments were stored above"),
            }
        }
        if variadic {
            x::mov_al_imm8(self.code, walk.xmms());
        }
        let (start, len) = match (callee, indirect) {
            (Some(place), _) => self.call_import(RelocTo::Func(place)),
            (None, Some(pointer)) => {
                self.ld(R11, pointer);
                let start = self.here();
                x::call_r64(self.code, R11);
                (start, self.here() - start)
            }
            (None, None) => return Err(unsupported(inst, op, "a call that names no callee")),
        };
        self.call_row(start, len, landing, false);
        self.returns(inst, op, sig.rets)
    }

    /// A call's returns from their registers to `inst`'s cell: one value is the cell, two are
    /// a pair's words.
    fn returns(&mut self, inst: usize, op: Op, rets: &[ParamRec]) -> Result<(), EmitError> {
        let (mut gpr, mut xmm) = (0usize, 0u8);
        for (k, ret) in rets.iter().enumerate() {
            let ty = Ty(ret.ty);
            if let Some(w) = FloatWidth::of(ty) {
                if xmm >= 2 {
                    return Err(unsupported(inst, op, "a return past `xmm1`"));
                }
                match (rets.len(), w) {
                    (1, _) => self.xmm_in(xmm, w, inst),
                    (_, FloatWidth::Single | FloatWidth::Double) => {
                        x::mov_xmm_to_gpr(self.code, w == FloatWidth::Double, RAX, xmm);
                        self.stw(RAX, inst, k as u32);
                    }
                    _ => return Err(unsupported(inst, op, "an `f16` or `f128` return beside another return")),
                }
                xmm += 1;
                continue;
            }
            if ty == Ty::I128 {
                if rets.len() != 1 {
                    return Err(unsupported(inst, op, "an `i128` return beside another return"));
                }
                self.stw(RAX, inst, 0);
                self.stw(RDX, inst, 1);
                continue;
            }
            let width = self.width(ty).ok_or(unsupported(inst, op, "a return that is not an integer, a pointer or a float"))?;
            let Some(&r) = RET_GPRS.get(gpr) else {
                return Err(unsupported(inst, op, "a return past `rdx`"));
            };
            self.narrow(r, width);
            self.stw(r, inst, k as u32);
            gpr += 1;
        }
        Ok(())
    }

    /// A `tail_call` or `tail_call_indirect`: the register arguments loaded from this frame,
    /// the callee's address in `r11`, the frame torn down (`leave`), then `jmp r11`.
    pub(super) fn tail_call(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        let (direct, indirect) = match op {
            Op::TailCall => (Some(o.reference()), None),
            _ => (None, Some(o.value())),
        };
        let sig_id = o.sig();
        let args = o.values();
        let sig = view.sig(sig_id);
        let Some(&rec) = view.sigs.get(sig_id.index()) else {
            return Err(unsupported(inst, op, "a tail call whose signature index is out of range"));
        };
        check_sig(rec, sig.params)?;
        if rec.bits & SigRec::VARIADIC != 0 {
            return Err(unsupported(inst, op, "a variadic tail call"));
        }
        if args.len() != sig.params.len() {
            return Err(unsupported(inst, op, "arguments other than the signature's parameters"));
        }
        if sig.rets.len() != self.rets.len()
            || !sig.rets.iter().zip(self.rets).all(|(a, b)| a.ty == b.ty && a.kind == b.kind && a.ext == b.ext)
        {
            return Err(unsupported(inst, op, "a tail call whose return signature differs from the caller"));
        }
        let callee = match direct {
            Some(r) => Some(self.func_place(inst, op, r)?),
            None => None,
        };
        let mut walk = Walk::default();
        let mut sret = None;
        for (k, arg) in args.iter().enumerate() {
            if is_sret(sig.params.get(k)) {
                walk.next(Ty::PTR);
                sret = Some(arg);
            }
        }
        let mut regs: AVec<'_, (Value, Place, bool)> = AVec::new_in(self.scratch);
        for (k, arg) in args.iter().enumerate() {
            let param = sig.params.get(k);
            if is_sret(param) {
                continue;
            }
            if param.is_some_and(|p| p.kind == ParamKind::Byval as u8) {
                return Err(unsupported(inst, op, "a `byval` tail-call argument"));
            }
            let sext = param.is_some_and(|p| p.ext == Ext::Sext as u8);
            match place(view, &mut walk, param, arg, inst, op)? {
                Place::Stack { .. } => return Err(unsupported(inst, op, "a stacked tail-call argument")),
                place => regs.push((arg, place, sext)),
            }
        }
        if let Some(arg) = sret {
            self.ld(RDI, arg);
        }
        for &(arg, place, sext) in regs.iter() {
            match place {
                Place::Gpr(r) => {
                    self.ld(r, arg);
                    if sext {
                        let width = self.width_of(inst, op, arg)?;
                        self.sext(r, width);
                    }
                }
                Place::Gpr2(lo, hi) => {
                    self.ldw(lo, arg, 0);
                    self.ldw(hi, arg, 1);
                }
                Place::Xmm(v, w) => self.xmm_out(v, w, arg),
                Place::Stack { .. } => unreachable!("refused above"),
            }
        }
        match (callee, indirect) {
            (Some(place), _) => self.load_import(R11, RelocTo::Func(place)),
            (None, Some(pointer)) => self.ld(R11, pointer),
            (None, None) => return Err(unsupported(inst, op, "a tail call that names no callee")),
        }
        // `leave; jmp r11`
        self.bytes(&[0xc9]);
        x::jmp_r64(self.code, R11);
        Ok(())
    }
}
