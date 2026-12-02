//! Memory: loads and stores, the addresses of functions, data, thread-locals and slots, the bulk
//! routines and the atomics (pass.rs's, pass/bulk.rs's, pass/tls_index.rs's and pass/atomic.rs's
//! meanings).
//!
//! # Addresses
//!
//! A function's, a static's and a vtable's address is its import word's (a `RipLoad` site:
//! `mov r, [rip + word]`). The function's own data is reached `rip`-relatively: a row holding
//! no address follows the instructions (`lea r, [rip + row]`, patched at the end), a row holding
//! one lives in the relro part (`lea r, [rip + row]`, a `RipRelro` site the layout completes).
//!
//! # Thread-locals (pass/tls_index.rs's sequence, with x86-64's thread pointer)
//!
//! ```text
//! mov  rdi, [rip + DESC]      ; the descriptor
//! mov  rcx, [rdi + 8]         ; root: bit 63 the flag (blaze-code tls.rs `ROOT_OWN`), bits
//! shl  rcx, 1                 ;   0..63 the root's offset from the thread pointer, SIGNED: the
//! sar  rcx, 1                 ;   executable's TLS block is below it on x86-64 (variant II)
//! mov  rdx, fs:[0]            ; the thread pointer
//! add  rdx, rcx               ; the root's address
//! mov  rax, [rdx]             ; the table
//! mov  rsi, [rip + INDEX]
//! test rax, rax; je slow
//! cmp  rsi, [rax]; jae slow   ; len
//! mov  rax, [rax + 32 + rsi * 8]
//! test rax, rax; jne done
//! slow: call [rip + GETTER]   ; rdi the descriptor, rsi the index, rdx the root's address
//! done:
//! ```
//!
//! # Atomics
//!
//! x86-64's memory order is TSO (SDM Vol. 3A 9.2.2): every load acquires and every store
//! releases, so an atomic load is a `mov`, a store a `mov` (`seq_cst`: `xchg`, which is locked,
//! so no later load passes it), `acquire`, `release` and `acq_rel` fences nothing, a `seq_cst`
//! one `mfence`. `xchg` and `add`/`sub` are one locked instruction; the rest a `lock cmpxchg`
//! loop. An `i128` atomic is refused (no `cmpxchg16b` in the base set).

use blaze_lir::{AtomicRmw, Ordering, func::{DataId, RefKind}};

use super::int::alu;
use super::*;

/// What a value takes in memory: its bytes (1, 2, 4, 8) or two words (16).
fn mem_bytes(width: Option<u32>, float: Option<FloatWidth>, ty: Ty) -> Option<u32> {
    match (width, float) {
        (Some(8), _) => Some(1),
        (Some(16), _) => Some(2),
        (Some(32), _) => Some(4),
        (Some(64), _) => Some(8),
        (_, Some(FloatWidth::Half)) => Some(2),
        (_, Some(FloatWidth::Single)) => Some(4),
        (_, Some(FloatWidth::Double)) => Some(8),
        (_, Some(FloatWidth::Quad)) => Some(16),
        _ if ty == Ty::I128 => Some(16),
        _ => None,
    }
}

impl<'a, 'c, A: Allocator + Clone> Pass<'a, 'c, A> {
    /// The bytes of a load or store of `value`.
    fn access_bytes(&self, inst: usize, op: Op, value: Value) -> Result<u32, EmitError> {
        let ty = self.view.ty(value);
        mem_bytes(self.width(ty), FloatWidth::of(ty), ty).ok_or(unsupported(
            inst,
            op,
            "a load or store of other than a whole-byte integer, a pointer or a float (an `i1`, a vector, a compound)",
        ))
    }

    /// The access size of an atomic of `value`: 1, 2, 4 or 8 bytes.
    fn atomic_bytes(&self, inst: usize, op: Op, value: Value) -> Result<u8, EmitError> {
        let ty = self.view.ty(value);
        if ty == Ty::I128 {
            return Err(unsupported(inst, op, "an `i128` atomic on x86-64 (no `cmpxchg16b` in the base set)"));
        }
        match self.width(ty) {
            Some(8) => Ok(1),
            Some(16) => Ok(2),
            Some(32) => Ok(4),
            Some(64) => Ok(8),
            Some(1) => Err(unsupported(inst, op, "an atomic of an `i1` (memory holds whole bytes)")),
            _ => Err(unsupported(inst, op, "an atomic of other than an integer or pointer of 8 to 64 bits")),
        }
    }

    pub(super) fn mem(&mut self, inst: usize, op: Op) -> Result<(), EmitError> {
        let view = self.view;
        let mut o = view.operands(inst);
        match op {
            Op::Load => {
                let bytes = self.access_bytes(inst, op, Value(inst as u32))?;
                let (ptr, off) = (o.value(), o.offset());
                self.ld(RCX, ptr);
                self.load_words(inst, op, bytes, off)?;
            }
            Op::Store => {
                let (value, ptr, off) = (o.value(), o.value(), o.offset());
                let bytes = self.access_bytes(inst, op, value)?;
                self.ld(RCX, ptr);
                match bytes {
                    16 => {
                        let high = off.checked_add(8).ok_or(unsupported(inst, op, "a store's offset past 2 GiB"))?;
                        self.ldw(RAX, value, 0);
                        x::store_disp(self.code, 8, RAX, RCX, off);
                        self.ldw(RAX, value, 1);
                        x::store_disp(self.code, 8, RAX, RCX, high);
                    }
                    _ => {
                        self.ld(RAX, value);
                        x::store_disp(self.code, bytes as u8, RAX, RCX, off);
                    }
                }
            }
            Op::SlotAddr => {
                self.result_width(inst, op)?;
                let slot = o.slot();
                let at = self.out + self.slot_at[slot.index()];
                x::lea_base_disp(self.code, true, RAX, RSP, at as i32);
                self.st(RAX, inst);
            }
            Op::FuncAddr => {
                self.result_width(inst, op)?;
                let place = self.func_place(inst, op, o.reference())?;
                self.load_import(RAX, RelocTo::Func(place));
                self.st(RAX, inst);
            }
            Op::DataAddr => {
                self.result_width(inst, op)?;
                let rec = view.reference(o.reference());
                if rec.kind == RefKind::Static as u32 {
                    self.load_import(RAX, RelocTo::Static(rec.place));
                } else if rec.kind == RefKind::Vtable as u32 {
                    self.load_import(RAX, RelocTo::Vtable(rec.place));
                } else if rec.kind == RefKind::Data as u32 {
                    let row = rec.place;
                    if view.datas[row as usize].align > crate::pass::MOST_DATA_ALIGN {
                        return Err(unsupported(inst, op, crate::pass::DATA_ALIGN_PAST));
                    }
                    let index = crate::pass::sites::place_row(&mut self.placed, &mut self.data_index, row);
                    let field = x::lea_rip_rel(self.code, RAX) as u32;
                    match view.data_relocs_of(DataId(row)).is_empty() {
                        // After the instructions: patched once every row is placed.
                        true => self.patches.push((field, Label::Data(index))),
                        // In the relro part: the layout completes the field.
                        false => self.form.sites.push(SiteRow { at: field, call: false, to: SiteTo::Relro(index) }),
                    }
                } else {
                    return Err(unsupported(inst, op, "`data_addr` of other than a static, a vtable or the function's own data"));
                }
                self.st(RAX, inst);
            }
            Op::TlsAddr => {
                self.result_width(inst, op)?;
                let rec = view.reference(o.reference());
                if rec.kind != RefKind::Tls as u32 {
                    return Err(unsupported(inst, op, "`tls_addr` of other than a thread-local"));
                }
                self.load_import(RDI, RelocTo::TlsDesc);
                x::load_disp(self.code, 8, RCX, RDI, blaze_code::tls::DESC_ROOT);
                x::shift_ri(self.code, true, alu::SHL, RCX, 1);
                x::shift_ri(self.code, true, alu::SAR, RCX, 1);
                x::mov_fs0(self.code, RDX);
                x::alu_rr(self.code, true, alu::ADD, RDX, RCX);
                x::load_disp(self.code, 8, RAX, RDX, 0);
                self.load_import(RSI, RelocTo::TlsIndex(rec.place));
                x::test_rr(self.code, true, RAX, RAX);
                let no_table = self.forward(Some(Cc::E));
                x::load_disp(self.code, 8, RCX, RAX, blaze_code::tls::TABLE_LEN);
                x::alu_rr(self.code, true, alu::CMP, RSI, RCX);
                let too_short = self.forward(Some(Cc::Ae));
                x::mov_rr(self.code, true, RCX, RSI);
                x::shift_ri(self.code, true, alu::SHL, RCX, 3);
                x::alu_rr(self.code, true, alu::ADD, RCX, RAX);
                x::load_disp(self.code, 8, RAX, RCX, blaze_code::tls::TABLE_SLOTS);
                x::test_rr(self.code, true, RAX, RAX);
                let found = self.forward(Some(Cc::Ne));
                // slow: the getter makes the table, grows it or makes the copy.
                self.land(no_table);
                self.land(too_short);
                self.call_import(RelocTo::TlsGetter);
                self.land(found);
                self.st(RAX, inst);
            }
            Op::Memcpy | Op::Memmove | Op::Memset => {
                let (dst, src, len) = (o.value(), o.value(), o.value());
                self.width_of(inst, op, len)?;
                self.ld(RDI, dst);
                self.ld(RSI, src);
                self.ld(RDX, len);
                self.call_routine(match op {
                    Op::Memcpy => Routine::Memcpy,
                    Op::Memmove => Routine::Memmove,
                    _ => Routine::Memset,
                });
            }
            Op::Memcmp => {
                let (a, b, len) = (o.value(), o.value(), o.value());
                self.width_of(inst, op, len)?;
                self.ld(RDI, a);
                self.ld(RSI, b);
                self.ld(RDX, len);
                self.call_routine(Routine::Memcmp);
                // A C `int` in `eax`: the bits above it are unspecified.
                self.narrow(RAX, 32);
                self.st(RAX, inst);
            }
            Op::Fence => {
                let flags = view.flags(inst);
                let ordering = flags.ordering().ok_or(unsupported(inst, op, "an ordering that is none of the five"))?;
                if ordering == Ordering::SeqCst && !flags.contains(blaze_lir::Flags::SINGLE_THREAD) {
                    x::mfence(self.code);
                }
            }
            Op::AtomicLoad => {
                view.flags(inst).ordering().ok_or(unsupported(inst, op, "an ordering that is none of the five"))?;
                let bytes = self.atomic_bytes(inst, op, Value(inst as u32))?;
                self.ld(RCX, o.value());
                x::load_disp(self.code, bytes, RAX, RCX, 0);
                self.st(RAX, inst);
            }
            Op::AtomicStore => {
                let ordering = view.flags(inst).ordering().ok_or(unsupported(inst, op, "an ordering that is none of the five"))?;
                let (value, ptr) = (o.value(), o.value());
                let bytes = self.atomic_bytes(inst, op, value)?;
                self.ld(RAX, value);
                self.ld(RCX, ptr);
                match ordering {
                    Ordering::SeqCst => x::xchg_mem(self.code, bytes, RCX, RAX),
                    _ => x::store_disp(self.code, bytes, RAX, RCX, 0),
                }
            }
            Op::AtomicRmw => {
                view.flags(inst).ordering().ok_or(unsupported(inst, op, "an ordering that is none of the five"))?;
                let (rmw, ptr, value) = (o.rmw(), o.value(), o.value());
                let bytes = self.atomic_bytes(inst, op, value)?;
                let width = self.width_of(inst, op, value)?;
                self.ld(RCX, ptr);
                self.ld(RAX, value);
                match rmw {
                    AtomicRmw::Xchg => x::xchg_mem(self.code, bytes, RCX, RAX),
                    AtomicRmw::Add => x::lock_xadd(self.code, bytes, RCX, RAX),
                    AtomicRmw::Sub => {
                        x::neg_r(self.code, true, RAX);
                        x::lock_xadd(self.code, bytes, RCX, RAX);
                    }
                    _ => self.rmw_loop(rmw, bytes, width),
                }
                self.narrow(RAX, width);
                self.st(RAX, inst);
            }
            Op::Cmpxchg => {
                let flags = view.flags(inst);
                flags.ordering().ok_or(unsupported(inst, op, "an ordering that is none of the five"))?;
                flags.failure().ok_or(unsupported(inst, op, "a failure ordering that is none of the five"))?;
                let (ptr, expected, new) = (o.value(), o.value(), o.value());
                let bytes = self.atomic_bytes(inst, op, expected)?;
                let width = self.width_of(inst, op, expected)?;
                if self.words_of(Value(inst as u32)) != 2 {
                    return Err(unsupported(inst, op, "a cmpxchg whose result is not a pair"));
                }
                self.ld(RCX, ptr);
                self.ld(RAX, expected);
                self.ld(RDX, new);
                // A weak exchange is the strong one: `lock cmpxchg` never fails spuriously.
                x::lock_cmpxchg(self.code, bytes, RCX, RDX);
                x::setcc_zext(self.code, Cc::E, RSI);
                self.narrow(RAX, width);
                self.stw(RAX, inst, 0);
                self.stw(RSI, inst, 1);
            }
            _ => return Err(unsupported(inst, op, "an operation the memory lowering does not name (a router bug)")),
        }
        Ok(())
    }

    /// `inst = ` the `bytes` at `[rcx + off]`: one zero-extended word, or two.
    fn load_words(&mut self, inst: usize, op: Op, bytes: u32, off: i32) -> Result<(), EmitError> {
        match bytes {
            16 => {
                let high = off.checked_add(8).ok_or(unsupported(inst, op, "a load's offset past 2 GiB"))?;
                x::load_disp(self.code, 8, RAX, RCX, off);
                self.stw(RAX, inst, 0);
                x::load_disp(self.code, 8, RAX, RCX, high);
                self.stw(RAX, inst, 1);
            }
            _ => {
                x::load_disp(self.code, bytes as u8, RAX, RCX, off);
                self.st(RAX, inst);
            }
        }
        Ok(())
    }

    /// `rax = ` the old value of `[rcx]` and `[rcx] = old rmw rax` by a `lock cmpxchg` loop
    /// (the operand moved to `rsi`; the new value made in `rdx`).
    fn rmw_loop(&mut self, rmw: AtomicRmw, bytes: u8, width: u32) {
        let signed = matches!(rmw, AtomicRmw::Max | AtomicRmw::Min);
        x::mov_rr(self.code, true, RSI, RAX);
        if signed {
            self.sext(RSI, width);
        }
        x::load_disp(self.code, bytes, RAX, RCX, 0);
        let top = self.here();
        x::mov_rr(self.code, true, RDX, RAX);
        match rmw {
            AtomicRmw::And => x::alu_rr(self.code, true, alu::AND, RDX, RSI),
            AtomicRmw::Nand => {
                x::alu_rr(self.code, true, alu::AND, RDX, RSI);
                x::not_r(self.code, true, RDX);
            }
            AtomicRmw::Or => x::alu_rr(self.code, true, alu::OR, RDX, RSI),
            AtomicRmw::Xor => x::alu_rr(self.code, true, alu::XOR, RDX, RSI),
            _ => {
                // The larger or smaller of the old value (as the comparison reads it) and the
                // operand.
                if signed {
                    self.sext(RDX, width);
                }
                x::alu_rr(self.code, true, alu::CMP, RDX, RSI);
                let take = match rmw {
                    AtomicRmw::Max => Cc::L,
                    AtomicRmw::Min => Cc::G,
                    AtomicRmw::Umax => Cc::B,
                    _ => Cc::A,
                };
                x::cmovcc(self.code, true, take, RDX, RSI);
            }
        }
        // On a mismatch `rax` gets the value now there, and the loop makes the new one again.
        x::lock_cmpxchg(self.code, bytes, RCX, RDX);
        self.back(Some(Cc::Ne), top);
    }
}
