//! Native System V AMD64 (`x86_64`) Non-LLVM SOTA Optimizing Emitter (`TierName::Sota`).
//!
//! Shares the exact same `blaze-lir` mid-end (`SROA -> aegraph -> reassociation -> strength
//! reduction -> LICM -> bounded x86-64 e-graph superoptimizer`), then lowers directly to
//! native x86-64 machine code with:
//!
//! - **Loop-Weighted, Coalescing Chordal-SSA Register Allocation** over System V AMD64 GPRs
//!   (`rdi, rsi, rdx, rcx, r8, r9, rax, rbx, r12..r15`; `r10`/`r11` scratch) and `xmm0..xmm13`
//! - **Frameless Leaf Functions**: zero `push rbp; mov rbp, rsp` when no calls/spills/slots/callee-saves
//! - **3-Operand `lea` Fusion**: `add(a, shl(b, 1/2/3))` -> `lea [a + b*scale]`, non-destructive
//!   `add(a, b)` -> `lea [a + b]`, `add(a, imm32)` -> `lea [a + imm32]`, `mul(x, 3/5/9)` -> `lea [x + x*{2,4,8}]`
//! - **SIB Scaled Addressing**: `load`/`store(add/ptr_add(base, shl(idx, log2(size))))` -> `[base + idx*size]`
//! - **3-Operand `imul r, r, imm32`**, native 32-bit zero-extending ALU ops, `xor r32, r32` zeroing
//! - **Fused `test`/`cmp` + `jcc`/`cmovcc`**, **Granlund–Montgomery magic-multiply `udiv`** (`mul r64` -> `rdx`),
//!   **bitops** (`bswap`/`popcnt`/`lzcnt`/`tzcnt`/`rol`/`ror`), **atomics** (`lock xadd`/`xchg`/`mfence`)
//! - **Release AOT Export Mode (`CallMode::DirectBl`)**: direct `call rel32` (`RelocKind::Pc32`) +
//!   **Tail-Call Optimization** (`jmp rel32` / `jmp r11`) + cold-block sinking + 16-byte loop alignment!

use crate::Allocator;
use blaze_code::record::{Held, OWN_CODE, OWN_RELRO, Space, Symbol, Target, TrapKind, TrapRow, Word};
use blaze_lir::{
    AtomicRmw, Block, Flags, FloatCond, IntCond, Op, Ordering, Ty, View,
    func::{Conv, IntrinsicId, ParamKind, RefId, RefKind, SigId},
};
use blaze_own::{Alloc, Vec};
use blaze_tier::{Emitted, Named, Names, Outside, Reloc, RelocKind, TierError, TierName};

use super::{CallMode, EmitProfile};
use super::enc_x64::{
    self as x64, Cc, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, XReg,
};
use super::layout::{compute_block_layout, compute_fast_block_layout};
use super::regalloc::{self, is_fp_ty, is_vec128_ty, is_vec256_ty, is_vec512_ty, is_vec_mask_ty};
use super::release_opts::{MagicUdiv64, compute_magic_udiv64, detect_tail_calls};

const TIER: TierName = TierName::Sota;

/// System V AMD64 integer argument registers (`rdi, rsi, rdx, rcx, r8, r9`).
const SYSV_ARG_GPR: [XReg; 6] = [RDI, RSI, RDX, RCX, R8, R9];
/// System V AMD64 FP argument registers (`xmm0..xmm7`).
const SYSV_ARG_FP: [XReg; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Caller-saved allocatable GPRs (`r10`/`r11` permanently reserved as scratch/cycle-breakers).
const CALLER_SAVED_X64: &[XReg] = &[R8, R9, RDI, RSI, RAX, RDX, RCX];
/// Callee-saved allocatable GPRs (`rbx, r12..r15`).
const CALLEE_SAVED_X64: &[XReg] = &[RBX, R12, R13, R14, R15];
/// Caller-saved allocatable XMMs (`xmm14`/`xmm15` permanently reserved as FP scratch).
const CALLER_SAVED_XMM: &[XReg] = &[8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 7];

const XMM14: XReg = 14;
const XMM15: XReg = 15;
/// Maximum byte length for x86-64 `Sota`'s inline overlap-safe `Op::Memmove`.
const SOTA_X64_MEMMOVE_INLINE_MOST: u64 = 32;

#[inline]
fn to_idx<T>(n: T) -> usize
where
    usize: TryFrom<T>,
{
    usize::try_from(n).unwrap_or(usize::MAX)
}

#[inline]
fn u32_of<T>(n: T) -> u32
where
    u32: TryFrom<T>,
{
    u32::try_from(n).unwrap_or(u32::MAX)
}

#[inline]
fn i32_of<T>(n: T) -> i32
where
    i32: TryFrom<T>,
{
    i32::try_from(n).unwrap_or(i32::MAX)
}

#[inline]
fn i64_of<T>(n: T) -> i64
where
    i64: TryFrom<T>,
{
    i64::try_from(n).unwrap_or(i64::MAX)
}

#[inline]
fn u8_of<T>(n: T) -> u8
where
    u8: TryFrom<T>,
{
    u8::try_from(n).unwrap_or(u8::MAX)
}

#[inline]
fn trunc_u32(n: u64) -> u32 {
    let b = n.to_le_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn rel32_delta(target: usize, disp_at: usize) -> i32 {
    let next_ip = disp_at.saturating_add(4);
    if target >= next_ip {
        i32_of(target - next_ip)
    } else {
        i32_of(next_ip - target).wrapping_neg()
    }
}

#[inline]
fn spill_off(spill_base: i32, s: u32) -> i32 {
    spill_base.wrapping_add(i32_of(s).wrapping_mul(8))
}

#[inline]
fn at_u32(s: &[u32], i: usize) -> u32 {
    s.get(i).copied().unwrap_or(0)
}

#[inline]
fn at_u8(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

#[inline]
fn at_bool(s: &[bool], i: usize) -> bool {
    s.get(i).copied().unwrap_or(false)
}

#[inline]
fn at_usize(s: &[usize], i: usize) -> usize {
    s.get(i).copied().unwrap_or(0)
}

#[inline]
fn at_i32(s: &[i32], i: usize) -> i32 {
    s.get(i).copied().unwrap_or(0)
}

#[inline]
fn at_opt<T: Copy>(s: &[Option<T>], i: usize) -> Option<T> {
    s.get(i).copied().flatten()
}

#[inline]
fn at_loc(s: &[X64Loc], i: usize) -> X64Loc {
    s.get(i).copied().unwrap_or(X64Loc::None)
}

#[inline]
fn at_fusion(s: &[X64Fusion], i: usize) -> X64Fusion {
    s.get(i).copied().unwrap_or(X64Fusion::None)
}

#[inline]
fn ty_at(s: &[u16], i: usize) -> Ty {
    Ty(s.get(i).copied().unwrap_or(0))
}

#[inline]
fn set_at<T>(s: &mut [T], i: usize, v: T) {
    if let Some(slot) = s.get_mut(i) {
        *slot = v;
    }
}

#[inline]
fn inc_u32(s: &mut [u32], i: usize) {
    if let Some(slot) = s.get_mut(i) {
        *slot += 1;
    }
}

#[inline]
fn inc_sat_u32(s: &mut [u32], i: usize) {
    if let Some(slot) = s.get_mut(i) {
        *slot = slot.saturating_add(1);
    }
}

#[inline]
fn patch_rel32(code: &mut [u8], disp_at: usize, target_off: usize) {
    let rel = rel32_delta(target_off, disp_at);
    if let Some(slot) = code.get_mut(disp_at..disp_at + 4) {
        slot.copy_from_slice(&rel.to_le_bytes());
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VecW {
    W128,
    W256,
    W512,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum X64Loc {
    None,
    Gpr(XReg),
    Xmm(XReg),
    GprSpill(u32),
    XmmSpill(u32),
    VecSpill(u32),
    Vec256Spill(u32),
    Vec512Spill(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum X64Fusion {
    None,
    /// `add(a, shl(b, k))` (`k in 1..=3`) -> `lea rd, [a + b*(1<<k)]`.
    LeaAddScale { a: u32, b: u32, scale_log2: u8, imm_inst: u32 },
    /// `load`/`store` on `slot_addr(s)` -> `[rsp + off]`.
    MemRspOff { off: i32 },
    /// `load`/`store` on `add`/`ptr_add(base, imm32)` -> `[base + off]`.
    MemBaseOff { base: u32, off: i32, imm_inst: u32 },
    /// `load`/`store` on `add`/`ptr_add(base, shl(idx, log2(size)))` -> `[base + idx*size]`.
    MemSib { base: u32, idx: u32, scale_log2: u8, shift_imm: u32 },
    /// `br(icmp(cond, a, b))` -> `cmp`/`test` + `jcc`.
    CmpBr { cond: IntCond, a: u32, b: u32, op_ty: Ty },
    /// `br(icmp(eq/ne, and(x, imm32), 0))` -> `test r, imm32` + `jz/jnz`.
    TestImmBr { val: u32, mask_imm: u32, zero_inst: u32, w64: bool, on_nonzero: bool },
    /// `select(icmp(cond, a, b), t, f)` -> `cmp` + `cmovcc`.
    CmpSelect { cond: IntCond, a: u32, b: u32, op_ty: Ty },
    /// Contractible `fadd(acc, fmul(a, b))` -> FMA3 `vfmadd231{sd,ss,pd,ps}` / `vfmadd213`!
    Fma { a: u32, b: u32, acc: u32 },
    /// A `trunc` to `i64` that is a view of an `i128`'s low or high half: not made, its
    /// location the half's (set once the allocator has placed `src`).
    HalfOf { src: u32, hi: bool },
    /// At the first of a 64-bit `mul` (`lo`) and `umulhi` (`hi`) of the same operands: one
    /// `mul` writes `rdx:rax`, each moved to its value's location.
    MulWide { lo: u32, hi: u32 },
    /// At the second of those two: made by `first`'s `mul`, its location taken there.
    MadeBy { first: u32 },
}

#[derive(Clone, Copy)]
struct ActiveX64 {
    end: usize,
    reg: XReg,
    inst: usize,
    weight: u32,
    /// The high half of an `i128` (its location in `loc_hi`).
    hi: bool,
}

#[derive(Clone, Copy)]
struct Rel32Patch {
    disp_at: usize,
    target_block: u32,
}

#[inline]
fn cc_of(c: IntCond) -> Cc {
    match c {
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

#[inline]
fn is_supported_x64_scalar(ty: Ty) -> bool {
    ty == Ty::NONE || ty.is_ptr() || is_fp_ty(ty).is_some() || (ty.is_scalar() && ty.is_int() && ty.bits(64) <= 64)
}

#[inline]
fn mem_bytes_of(ty: Ty) -> Option<(u8, bool)> {
    if let Some(double) = is_fp_ty(ty) {
        return Some((if double { 8 } else { 4 }, true));
    }
    if ty.is_ptr() {
        return Some((8, false));
    }
    if ty.is_scalar() && ty.is_int() {
        let b = match ty.bits(64) {
            8 => 1,
            16 => 2,
            32 => 4,
            64 => 8,
            _ => return None,
        };
        return Some((b, false));
    }
    None
}

#[inline]
fn extract_const_u64(view: &View<'_>, inst: usize) -> Option<u64> {
    let op = view.op(inst);
    let ty = ty_at(view.tys, inst);
    if !(ty.is_scalar() && ty.is_int()) {
        return None;
    }
    let bits = ty.bits(64);
    if bits > 64 {
        return None;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    match op {
        Op::Iconst => {
            let w = at_u32(view.data, inst);
            let v = if bits <= 32 { u64::from(w) } else { i64::from(w.cast_signed()).cast_unsigned() };
            Some(v & mask)
        }
        Op::IconstWide => {
            let at = to_idx(at_u32(view.data, inst));
            let lo = u64::from(at_u32(view.extra, at));
            let hi = if ty.const_words() >= 2 { u64::from(at_u32(view.extra, at + 1)) } else { 0 };
            Some((lo | (hi << 32)) & mask)
        }
        _ => None,
    }
}

/// An `i128` constant's bits: an `iconst`'s one word sign-extended (as pass_x64/wide.rs reads
/// it), an `iconst_wide`'s four words, lowest first.
fn extract_const_u128(view: &View<'_>, inst: usize) -> Option<u128> {
    if ty_at(view.tys, inst) != Ty::I128 {
        return None;
    }
    match view.op(inst) {
        Op::Iconst => Some(i128::from(at_u32(view.data, inst).cast_signed()).cast_unsigned()),
        Op::IconstWide => {
            let at = to_idx(at_u32(view.data, inst));
            Some((0..4).fold(0u128, |acc, k| acc | (u128::from(at_u32(view.extra, at + k)) << (32 * k))))
        }
        _ => None,
    }
}

/// Where one 64-bit half of an `i128` (or a narrow value read as a low half) is, as a source:
/// its allocated location, or the bits a constant or a `zext`'s high half holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum X64Half {
    Loc(X64Loc),
    Imm(u64),
}

/// What an `i128` operation needs of the registers. The tier keeps an `i128` as two 64-bit
/// halves, each allocated as an integer of its own (`loc_of` the low, `loc_hi` the high).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum X64Wide {
    /// Done in `r10`/`r11` alone, each half read from and written to where it is.
    InPlace,
    /// Its operands staged into fixed registers (`rax`, `rcx`, `rdx`, `rsi`, `rdi`, `r8`,
    /// `r9`) by a parallel move, computed there and moved out: no value lives in one of those
    /// across it (the allocator's `clobber_pos`).
    Staged,
    /// A call of a compiler_builtins routine (`__udivti3` and kin, `__floattidf` and kin):
    /// staged as [`X64Wide::Staged`], a call position (`call_pos`).
    Routine,
}

/// How the tier makes `inst` when it makes or reads an `i128`, or `None` for an instruction
/// of no `i128` (or one the general arms take: a parameter, a call, a `project`, a
/// terminator). `check_x64_subset` admits exactly the instructions this names.
fn x64_wide_kind(view: &View<'_>, inst: usize) -> Option<X64Wide> {
    let op = view.op(inst);
    let ty = ty_at(view.tys, inst);
    // A unary op's operand is its `data`; a binary op's `data` is where its operands are in
    // `extra`.
    let first = || ty_at(view.tys, to_idx(at_u32(view.data, inst)));
    let wide_operand = || {
        let at = to_idx(at_u32(view.data, inst));
        match op {
            Op::Icmp => ty_at(view.tys, to_idx(at_u32(view.extra, at + 1))) == Ty::I128,
            Op::Store => ty_at(view.tys, to_idx(at_u32(view.extra, at))) == Ty::I128,
            _ if is_x64_overflow_op(op) => ty_at(view.tys, to_idx(at_u32(view.extra, at))) == Ty::I128,
            _ => false,
        }
    };
    if ty == Ty::I128 {
        return match op {
            Op::Iconst | Op::IconstWide | Op::Uninit | Op::Freeze | Op::Zext | Op::Sext | Op::Not | Op::Neg | Op::Add | Op::Sub
            | Op::And | Op::Or | Op::Xor | Op::Select | Op::Load => Some(X64Wide::InPlace),
            Op::Shl | Op::Lshr | Op::Ashr => {
                let amount = to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst)) + 1));
                Some(if extract_const_u128(view, amount).is_some() { X64Wide::InPlace } else { X64Wide::Staged })
            }
            Op::Mul | Op::Rotl | Op::Rotr | Op::Umin | Op::Umax | Op::Smin | Op::Smax | Op::UaddSat | Op::SaddSat | Op::UsubSat
            | Op::SsubSat | Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap | Op::Bitrev => Some(X64Wide::Staged),
            Op::Udiv | Op::Sdiv | Op::Urem | Op::Srem | Op::FptoSi | Op::FptoUi => Some(X64Wide::Routine),
            _ => None,
        };
    }
    match op {
        Op::Trunc if first() == Ty::I128 => Some(X64Wide::InPlace),
        Op::Icmp | Op::Store if wide_operand() => Some(X64Wide::InPlace),
        Op::SitoFp | Op::UitoFp if first() == Ty::I128 => Some(X64Wide::Routine),
        _ if is_x64_overflow_op(op) && wide_operand() => Some(X64Wide::Staged),
        _ => None,
    }
}

/// The refusal of an operation on or of an `i128` the tier does not make, by its kind.
fn x64_wide_refusal(op: Op) -> &'static str {
    match op {
        Op::Bitcast => "an x86-64 i128 bitcast",
        Op::Umulhi | Op::Smulhi => "an x86-64 i128 high multiply",
        Op::Switch => "an x86-64 switch on an i128",
        Op::AtomicLoad | Op::AtomicStore | Op::AtomicRmw | Op::Cmpxchg => "an x86-64 i128 atomic (not lock-free on the base set)",
        Op::Zext | Op::Sext => "an x86-64 widening to i128 of other than an integer of at most 64 bits",
        Op::FptoSi | Op::FptoUi | Op::SitoFp | Op::UitoFp => "an x86-64 i128 conversion of other than f32 or f64",
        _ => "an x86-64 i128 operation of another kind",
    }
}

fn check_x64_sig(view: &View<'_>, sig_id: SigId, inst: Option<u32>) -> Result<(), TierError> {
    let Some(rec) = view.sigs.get(sig_id.index()) else {
        return Err(TierError::Refused { tier: TIER, inst, what: "missing signature" });
    };
    // `extern "sysv64"` is the C convention here (Linux and macOS x86-64 are System V).
    if !matches!(Conv::from_byte(rec.conv), Some(Conv::C | Conv::SysV64)) {
        return Err(TierError::Refused { tier: TIER, inst, what: "a non-C x86-64 signature" });
    }
    // A variadic callee is called as any other, `al` its vector registers' count; a variadic
    // function of its own reads its arguments by `va_start`, which the tier has not.
    if inst.is_none() && rec.bits & blaze_lir::func::SigRec::VARIADIC != 0 {
        return Err(TierError::Refused { tier: TIER, inst, what: "a variadic x86-64 function" });
    }
    let sig = view.sig(sig_id);
    for (k, p) in sig.params.iter().enumerate() {
        if !matches!(ParamKind::from_byte(p.kind), Some(ParamKind::Value | ParamKind::Sret)) {
            return Err(TierError::Refused { tier: TIER, inst, what: "byval parameter on x86-64" });
        }
        // The `sret` pointer is the first argument (psABI 3.2.3), and the emitter returns it.
        if ParamKind::from_byte(p.kind) == Some(ParamKind::Sret) && (k != 0 || !sig.rets.is_empty()) {
            return Err(TierError::Refused { tier: TIER, inst, what: "an x86-64 `sret` parameter not first or beside a return" });
        }
        let ty = Ty(p.ty);
        if !is_x64_value_ty(ty) {
            return Err(TierError::Refused { tier: TIER, inst, what: "unsupported x86-64 param type" });
        }
    }
    if sig.rets.len() > 2 {
        return Err(TierError::Refused { tier: TIER, inst, what: "x86-64 return > 2 values" });
    }
    for r in sig.rets {
        let ty = Ty(r.ty);
        if ParamKind::from_byte(r.kind) != Some(ParamKind::Value) || !is_x64_value_ty(ty) {
            return Err(TierError::Refused { tier: TIER, inst, what: "unsupported x86-64 return type" });
        }
        // An `i128` comes back in `rax:rdx` (psABI 3.2.3, class INTEGER twice): alone.
        if ty == Ty::I128 && sig.rets.len() != 1 {
            return Err(TierError::Refused { tier: TIER, inst, what: "an x86-64 i128 return beside another value" });
        }
    }
    Ok(())
}

/// A type the tier keeps in registers: a scalar of at most 64 bits, a float, a pointer, or an
/// `i128` (two 64-bit halves).
#[inline]
fn is_x64_value_ty(ty: Ty) -> bool {
    ty != Ty::NONE && (is_supported_x64_scalar(ty) || ty == Ty::I128)
}

/// Where System V passes one parameter (psABI 3.2.3, "Parameter Passing").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum X64Arg {
    Gpr(XReg),
    /// An `i128`: two consecutive integer registers, the low half first.
    Gpr2(XReg, XReg),
    Xmm(XReg),
    /// An eightbyte of the argument area at this offset (from the caller's `rsp` at the call).
    Stack(u32),
    /// An `i128` in memory, 16-byte aligned (its alignment), when fewer than two integer
    /// registers are left: whole, never split, and the registers stay for the parameters after.
    Stack2(u32),
}

/// A call's signature, where its arguments start in `extra`, and how many there are (a
/// variadic callee's past its signature's parameters too); an `invoke`'s two blocks come before
/// its arguments.
fn x64_call_args(view: &View<'_>, inst: usize) -> (SigId, usize, usize) {
    let at = to_idx(at_u32(view.data, inst));
    let args_at = if matches!(view.op(inst), Op::Invoke | Op::InvokeIndirect) { at + 5 } else { at + 3 };
    (SigId(at_u32(view.extra, at + 1)), args_at, to_idx(at_u32(view.extra, args_at - 1)))
}

/// The bytes of a call's argument area (System V's stacked arguments), 0 when every argument
/// is in a register.
fn x64_call_stack_bytes(view: &View<'_>, inst: usize) -> u32 {
    let (_, args_at, argc) = x64_call_args(view, inst);
    let mut sysv = SysvArgs::default();
    for k in 0..argc {
        sysv.next(ty_at(view.tys, to_idx(at_u32(view.extra, args_at + k))));
    }
    sysv.stack
}

/// System V's classification of a signature's parameters in order: each takes the next free
/// register of its class or the next place in the argument area.
#[derive(Default)]
struct SysvArgs {
    gpr: usize,
    fp: usize,
    stack: u32,
}

impl SysvArgs {
    fn next(&mut self, ty: Ty) -> X64Arg {
        if is_fp_ty(ty).is_some() {
            if let Some(&r) = SYSV_ARG_FP.get(self.fp) {
                self.fp += 1;
                return X64Arg::Xmm(r);
            }
        } else if ty == Ty::I128 {
            if let (Some(&lo), Some(&hi)) = (SYSV_ARG_GPR.get(self.gpr), SYSV_ARG_GPR.get(self.gpr + 1)) {
                self.gpr += 2;
                return X64Arg::Gpr2(lo, hi);
            }
            let at = self.stack.next_multiple_of(16);
            self.stack = at + 16;
            return X64Arg::Stack2(at);
        } else if let Some(&r) = SYSV_ARG_GPR.get(self.gpr) {
            self.gpr += 1;
            return X64Arg::Gpr(r);
        }
        let at = self.stack;
        self.stack += 8;
        X64Arg::Stack(at)
    }
}

#[inline]
fn is_x64_vec_ty(ty: Ty, has_avx2: bool, has_avx512: bool) -> Option<(u32, bool, VecW)> {
    if let Some((vsize, vfp)) = is_vec128_ty(ty) {
        return Some((vsize, vfp, VecW::W128));
    }
    if has_avx2 {
        if let Some((vsize, vfp)) = is_vec256_ty(ty) {
            return Some((vsize, vfp, VecW::W256));
        }
    }
    if has_avx512 {
        if let Some((vsize, vfp)) = is_vec512_ty(ty) {
            return Some((vsize, vfp, VecW::W512));
        }
    }
    None
}

fn check_x64_subset(view: &View<'_>, counts: X64Counts, has_fma: bool, has_avx2: bool, has_avx512: bool) -> Result<(), TierError> {
    if view.head.ptr_bits != 64 || view.blocks() == 0 {
        return Err(TierError::Refused { tier: TIER, inst: None, what: "non-64-bit or empty x86-64 func" });
    }
    for b in 0..view.blocks() {
        // A landing block is entered with the exception pointer in `rax` (the pinned library's
        // gcc.rs `UNWIND_DATA_REG`): its one parameter.
        if view.block_kind(Block(u32_of(b))).is_landing() {
            let params = view.params(Block(u32_of(b)));
            if params.len() != 1 || ty_at(view.tys, params.start) != Ty::PTR {
                return Err(TierError::Refused { tier: TIER, inst: None, what: "x86-64 landing block whose parameter is not one pointer" });
            }
        }
    }
    check_x64_sig(view, SigId(view.head.sig), None)?;
    for inst in 0..view.len() {
        let ty = ty_at(view.tys, inst);
        let vec_ty = is_x64_vec_ty(ty, has_avx2, has_avx512);
        let mask_ty = is_vec_mask_ty(ty);
        if !is_supported_x64_scalar(ty) && ty != Ty::I128 && vec_ty.is_none() && mask_ty.is_none() && !is_x64_pair(view, inst) {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-scalar x86-64 type" });
        }
        let op = view.op(inst);
        // An `i128` made or read: by `x64_wide_kind`'s arms, or by the general ones that pass it
        // whole (a parameter, a call's arguments and result, a `project` of a pair, an edge's
        // arguments, a return).
        let passes_wide = matches!(
            op,
            Op::Param
                | Op::Project
                | Op::Call
                | Op::CallIndirect
                | Op::Invoke
                | Op::InvokeIndirect
                | Op::TailCall
                | Op::TailCallIndirect
                | Op::Jump
                | Op::Br
                | Op::Return
        );
        if x64_wide_kind(view, inst).is_none() && !passes_wide {
            let mut reads_wide = ty == Ty::I128;
            regalloc::for_each_use(view, inst, |v| reads_wide |= ty_at(view.tys, to_idx(v)) == Ty::I128);
            if reads_wide {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: x64_wide_refusal(op) });
            }
        }
        if matches!(op, Op::Zext | Op::Sext) && ty == Ty::I128 {
            let from = ty_at(view.tys, to_idx(at_u32(view.data, inst)));
            if !(from.is_scalar() && from.is_int() && from.bits(64) <= 64) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: x64_wide_refusal(op) });
            }
        }
        if matches!(op, Op::FptoSi | Op::FptoUi) && ty == Ty::I128 && is_fp_ty(ty_at(view.tys, to_idx(at_u32(view.data, inst)))).is_none() {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: x64_wide_refusal(op) });
        }
        if matches!(op, Op::SitoFp | Op::UitoFp) && ty_at(view.tys, to_idx(at_u32(view.data, inst))) == Ty::I128 && is_fp_ty(ty).is_none() {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: x64_wide_refusal(op) });
        }
        // A `project` is in its pair's block, or an `invoke`'s in that invoke's normal block
        // (whose one predecessor is the invoke's, verify.rs `EdgeKind::Normal`): its location is
        // taken at the producer, so its live range starts there and holds through every block
        // laid between (the allocator's loop extension sees the block's values alone, and no
        // loop can hold the normal block without the invoke's).
        if op == Op::Project {
            let at = to_idx(at_u32(view.data, inst));
            let (src, field) = (to_idx(at_u32(view.extra, at)), to_idx(at_u32(view.extra, at + 1)));
            let in_its_block = src < inst && !(src..inst).any(|k| view.op(k).is_terminator());
            let after_its_invoke = src < inst
                && matches!(view.op(src), Op::Invoke | Op::InvokeIndirect)
                && view.block(Block(at_u32(view.extra, to_idx(at_u32(view.data, src)) + 2))).contains(&inst);
            if x64_pair_member(view, src, field).is_none() || !(in_its_block || after_its_invoke) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 project of no pair in its block" });
            }
        }
        let flags = Flags(at_u8(view.flags, inst));
        let honoured = match op {
            Op::Load | Op::Store => Flags::VOLATILE.0,
            Op::AtomicLoad | Op::AtomicStore | Op::AtomicRmw | Op::Cmpxchg | Op::Fence => 0xff,
            _ => 0,
        };
        if op.info().flags.meanings_only(flags).0 & !honoured != 0 {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unhonoured x86-64 flag" });
        }
        let ok = matches!(
            op,
            Op::Param
                | Op::Iconst
                | Op::IconstWide
                | Op::Fconst
                | Op::FconstWide
                | Op::Null
                | Op::Uninit
                | Op::Freeze
                | Op::Assume
                | Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Neg
                | Op::And
                | Op::Or
                | Op::Xor
                | Op::Not
                | Op::Shl
                | Op::Lshr
                | Op::Ashr
                | Op::Rotl
                | Op::Rotr
                | Op::Udiv
                | Op::Sdiv
                | Op::Urem
                | Op::Srem
                | Op::Umulhi
                | Op::Smulhi
                | Op::UaddOverflow
                | Op::SaddOverflow
                | Op::UsubOverflow
                | Op::SsubOverflow
                | Op::UmulOverflow
                | Op::SmulOverflow
                | Op::Project
                | Op::Umin
                | Op::Umax
                | Op::Smin
                | Op::Smax
                | Op::Clz
                | Op::Ctz
                | Op::Popcnt
                | Op::Bswap
                | Op::Bitrev
                | Op::Icmp
                | Op::Fcmp
                | Op::Select
                | Op::Zext
                | Op::Sext
                | Op::Trunc
                | Op::Fadd
                | Op::Fsub
                | Op::Fmul
                | Op::Fdiv
                | Op::Fma
                | Op::Fmuladd
                | Op::Sqrt
                | Op::Fneg
                | Op::Fabs
                | Op::Fcopysign
                | Op::Fpext
                | Op::Fptrunc
                | Op::SitoFp
                | Op::UitoFp
                | Op::FptoSi
                | Op::FptoUi
                | Op::FminNum
                | Op::FmaxNum
                | Op::Fminimum
                | Op::Fmaximum
                | Op::Floor
                | Op::Ceil
                | Op::Ftrunc
                | Op::Nearest
                | Op::Fround
                | Op::Frem
                | Op::UaddSat
                | Op::SaddSat
                | Op::UsubSat
                | Op::SsubSat
                | Op::Bitcast
                | Op::SlotAddr
                | Op::SlotLive
                | Op::SlotDead
                | Op::PtrAdd
                | Op::PtrAddr
                | Op::Expose
                | Op::FromExposed
                | Op::PtrWithAddr
                | Op::Load
                | Op::Store
                | Op::Memmove
                | Op::Memcpy
                | Op::Memset
                | Op::Memcmp
                | Op::TlsAddr
                | Op::AtomicLoad
                | Op::AtomicStore
                | Op::AtomicRmw
                | Op::Cmpxchg
                | Op::Fence
                | Op::DataAddr
                | Op::FuncAddr
                | Op::Jump
                | Op::Br
                | Op::Switch
                | Op::Return
                | Op::Trap
                | Op::Unreachable
                | Op::Splat
                | Op::Extract
                | Op::ReduceAdd
                | Op::ReduceAnd
                | Op::ReduceOr
                | Op::ReduceXor
                | Op::ReduceUmax
                | Op::ReduceFadd
                | Op::Call
                | Op::CallIndirect
                | Op::Invoke
                | Op::InvokeIndirect
                | Op::Resume
                | Op::TailCall
                | Op::TailCallIndirect
                | Op::TargetIntrinsic
        );
        if !ok {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: op.name() });
        }
        // A LIR `trap`'s code is the program's; from `0xff00` up the codes are the emitters' own
        // (blaze-code trap.rs), which a program's trap must not be read as.
        if op == Op::Trap && at_u32(view.data, inst) >= blaze_code::trap::DIV_ZERO {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "a trap code from 0xff00 up (the emitters' own codes)" });
        }
        // Without FMA3 a scalar `fma` calls C's `fma`/`fmaf` (rounded once); a vector one has
        // no routine.
        if op == Op::Fma && !has_fma && !ty.is_scalar() {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "a vector x86-64 fma without Machine::FMA" });
        }
        if matches!(op, Op::UaddSat | Op::SaddSat | Op::UsubSat | Op::SsubSat) && ty != Ty::I128 && !(ty.is_scalar() && ty.is_int() && matches!(ty.bits(64), 8 | 16 | 32 | 64)) {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 saturating op on other than an integer of 8 to 64 bits" });
        }
        // `lzcnt`, `tzcnt` and `popcnt` are past the x86-64 base set, each its own CPUID flag
        // (LZCNT, BMI1, POPCNT): on a core without LZCNT `F3 0F BD` runs as `bsr` and gives
        // another answer, silently. Without its flag the emitter scans with `bsr`/`bsf` or
        // counts by SWAR, at most 64 bits ([`X64Counts`]).
        if matches!(op, Op::Clz | Op::Ctz | Op::Popcnt) && !counts.native(op) && ty != Ty::I128 && ty.bits(64) > 64 {
            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "a bit count past 64 bits" });
        }
        if mask_ty.is_some() {
            let mok = if op == Op::Icmp {
                let at = to_idx(at_u32(view.data, inst));
                let a_ty = ty_at(view.tys, to_idx(at_u32(view.extra, at + 1)));
                is_x64_vec_ty(a_ty, has_avx2, has_avx512)
                    .is_some_and(|(vsize, vfp, vw)| !vfp && vw != VecW::W512 && (has_avx2 || vsize < 3))
            } else {
                false
            };
            if !mok {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 vector mask op" });
            }
        }
        if let Some((vsize, vfp, vw)) = vec_ty {
            let vok = if vw == VecW::W512 {
                !vfp && vsize >= 2
                    && matches!(
                        op,
                        Op::Param | Op::Load | Op::Uninit | Op::Freeze | Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor
                            | Op::Splat
                    )
                    && (op != Op::Splat || extract_const_u64(view, to_idx(at_u32(view.data, inst))) == Some(0))
            } else {
                match op {
                    Op::Param | Op::Load | Op::Splat | Op::Uninit | Op::Freeze => true,
                    Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => !vfp,
                    Op::Mul => !vfp && (vsize == 1 || (has_avx2 && vsize == 2)), // pmullw / vpmulld
                    Op::Smin | Op::Smax | Op::Umin | Op::Umax => !vfp && has_avx2 && vsize <= 2,
                    Op::Fadd | Op::Fsub | Op::Fmul => vfp,
                    Op::Fma => vfp && has_fma,
                    Op::Fmuladd => vfp,
                    Op::Select => {
                        let at = to_idx(at_u32(view.data, inst));
                        is_vec_mask_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at)))).is_some()
                    }
                    Op::TargetIntrinsic if vw == VecW::W128 && has_avx2 => {
                        let at = to_idx(at_u32(view.data, inst));
                        let name = view.intrinsic_name(IntrinsicId(at_u32(view.extra, at)));
                        let argc = to_idx(at_u32(view.extra, at + 1));
                        (name == b"blaze.neon.tbl16" && argc == 2 && !vfp && vsize == 0)
                            || ((name == b"blaze.neon.sdot" || name == b"blaze.neon.udot")
                                && argc == 3
                                && !vfp
                                && vsize == 2)
                    }
                    _ => false,
                }
            };
            if !vok {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 vector op" });
            }
        }
        if op == Op::TargetIntrinsic {
            let at = to_idx(at_u32(view.data, inst));
            let name = view.intrinsic_name(IntrinsicId(at_u32(view.extra, at)));
            let argc = to_idx(at_u32(view.extra, at + 1));
            // core's `hint::spin_loop` (stdarch's `_mm_pause`): no operand, no value.
            let tok = if name == b"llvm.x86.sse2.pause" {
                argc == 0 && ty == Ty::NONE
            } else if name == b"blaze.prefetch.r1" && argc == 1 && ty == Ty::NONE {
                let arg_ty = ty_at(view.tys, to_idx(at_u32(view.extra, at + 2)));
                is_supported_x64_scalar(arg_ty) && is_fp_ty(arg_ty).is_none() && arg_ty != Ty::NONE
            } else if has_avx2 && name == b"blaze.neon.tbl16" && argc == 2 {
                is_vec128_ty(ty) == Some((0, false))
                    && is_vec128_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 2)))) == Some((0, false))
                    && is_vec128_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 3)))) == Some((0, false))
            } else if has_avx2 && (name == b"blaze.neon.sdot" || name == b"blaze.neon.udot") && argc == 3 {
                is_vec128_ty(ty) == Some((2, false))
                    && is_vec128_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 2)))) == Some((2, false))
                    && is_vec128_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 3)))) == Some((0, false))
                    && is_vec128_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 4)))) == Some((0, false))
            } else {
                false
            };
            if !tok {
                return Err(TierError::Refused {
                    tier: TIER,
                    inst: Some(u32_of(inst)),
                    what: "unsupported x86-64 target_intrinsic",
                });
            }
        }
        if matches!(op, Op::ReduceAdd | Op::ReduceAnd | Op::ReduceOr | Op::ReduceXor | Op::ReduceUmax | Op::ReduceFadd) {
            let src_v = if op == Op::ReduceFadd {
                to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst)) + 1))
            } else {
                to_idx(at_u32(view.data, inst))
            };
            let Some((vsize, vfp, vw)) = is_x64_vec_ty(ty_at(view.tys, src_v), has_avx2, has_avx512) else {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 reduce" });
            };
            if (op == Op::ReduceFadd) != vfp || (op == Op::ReduceUmax && vsize != 0) || (vw == VecW::W512 && (vfp || vsize < 2)) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "mismatched SSE2 reduce kind" });
            }
        }
        if op == Op::Extract {
            let at = to_idx(at_u32(view.data, inst));
            let vec_v = to_idx(at_u32(view.extra, at));
            let lane = at_u32(view.extra, at + 1);
            let Some((vsize, vfp, vw)) = is_x64_vec_ty(ty_at(view.tys, vec_v), has_avx2, has_avx512) else {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 extract" });
            };
            let total_bytes: u32 = match vw {
                VecW::W128 => 16,
                VecW::W256 => 32,
                VecW::W512 => 64,
            };
            let max_lane = total_bytes >> vsize;
            if lane >= max_lane || (is_fp_ty(ty).is_some() != vfp) || (vw == VecW::W512 && !has_avx2) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 extract lane/type" });
            }
        }
        // The float operations past the four arithmetic ones are lowered for scalars alone.
        if matches!(
            op,
            Op::Sqrt
                | Op::Fneg
                | Op::Fabs
                | Op::Fcopysign
                | Op::Fpext
                | Op::Fptrunc
                | Op::SitoFp
                | Op::UitoFp
                | Op::FptoSi
                | Op::FptoUi
                | Op::FminNum
                | Op::FmaxNum
                | Op::Fminimum
                | Op::Fmaximum
                | Op::Floor
                | Op::Ceil
                | Op::Ftrunc
                | Op::Nearest
                | Op::Fround
                | Op::Frem
        ) {
            let first = match op {
                Op::Fcopysign | Op::FminNum | Op::FmaxNum | Op::Fminimum | Op::Fmaximum | Op::Frem => {
                    at_u32(view.extra, to_idx(at_u32(view.data, inst)))
                }
                _ => at_u32(view.data, inst),
            };
            let a_ty = ty_at(view.tys, to_idx(first));
            if !ty.is_scalar() || !a_ty.is_scalar() || (is_fp_ty(ty).is_none() && is_fp_ty(a_ty).is_none()) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 float operation on other than scalars" });
            }
        }
        if op == Op::Switch {
            let s_ty = ty_at(view.tys, to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst)))));
            if !(s_ty.is_scalar() && s_ty.is_int() && s_ty.bits(64) <= 64) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 switch on other than an integer of at most 64 bits" });
            }
        }
        if matches!(op, Op::AtomicRmw) {
            let at = to_idx(at_u32(view.data, inst));
            let kind = AtomicRmw::from_word(at_u32(view.extra, at));
            if !x64_atomic_ty(ty) || kind.is_none() {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 atomic_rmw" });
            }
        }
        if matches!(op, Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect | Op::TailCall | Op::TailCallIndirect) {
            let at = to_idx(at_u32(view.data, inst));
            let sig_id = SigId(at_u32(view.extra, at + 1));
            check_x64_sig(view, sig_id, Some(u32_of(inst)))?;
            // A variadic callee's arguments past its parameters are of the same types.
            let (_, args_at, argc) = x64_call_args(view, inst);
            if (0..argc).any(|k| !is_x64_value_ty(ty_at(view.tys, to_idx(at_u32(view.extra, args_at + k))))) {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 param type" });
            }
            // A tail call's stacked arguments would go in the caller's own argument area,
            // whose size this function does not know.
            if matches!(op, Op::TailCall | Op::TailCallIndirect) && x64_call_stack_bytes(view, inst) > 0 {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 tail call with stacked arguments" });
            }
            if matches!(op, Op::TailCall | Op::TailCallIndirect) {
                let sig = view.sig(sig_id);
                let func_sig = view.sig(SigId(view.head.sig));
                if sig.rets.len() != func_sig.rets.len()
                    || !sig.rets.iter().zip(func_sig.rets.iter()).all(|(a, b)| a.ty == b.ty && a.kind == b.kind && a.ext == b.ext)
                {
                    return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "x64 tail call return mismatch" });
                }
            }
        }
    }
    Ok(())
}

fn resolve_x64_outside<'a>(
    names: &dyn Names,
    of: Outside,
    space: Space,
    allow_c_name: bool,
    out: &mut Emitted<'a>,
    inst: usize,
) -> Result<u32, TierError> {
    match names.name(of) {
        Some(Named::Symbol(symbol)) => {
            let idx = u32_of(out.targets.len());
            out.targets.push(Target { space, symbol });
            Ok(idx)
        }
        Some(Named::C(name)) => {
            if !allow_c_name {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "C name for non-func/static" });
            }
            let sym = Symbol::of_name(name);
            let start = u32_of(out.text.len());
            out.text.extend_from_slice(name.as_bytes());
            out.names.push((sym, start, u32_of(name.len())));
            let idx = u32_of(out.targets.len());
            out.targets.push(Target { space: Space::Outside, symbol: sym });
            Ok(idx)
        }
        Some(Named::WeakC(name)) => {
            if !allow_c_name {
                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "C name for non-func/static" });
            }
            let sym = Symbol::of_name(name);
            let start = u32_of(out.text.len());
            out.text.extend_from_slice(name.as_bytes());
            out.names.push((sym, start, u32_of(name.len())));
            let idx = u32_of(out.targets.len());
            out.targets.push(Target { space: Space::WeakOutside, symbol: sym });
            Ok(idx)
        }
        None => Err(TierError::NoName { tier: TIER, of }),
    }
}

/// Resolves simultaneous parallel GPR copies over registers & stack spill slots using `R10`/`R11`.
fn emit_parallel_x64_gpr<A: Allocator>(
    buf: &mut Vec<u8, A>,
    moves: &mut Vec<(X64Loc, X64Loc), A>,
    spill_base: i32,
) {
    let mut i = 0;
    while let Some(&(dst, src)) = moves.get(i) {
        if dst == src {
            moves.remove_swap(i);
        } else {
            i += 1;
        }
    }
    let emit_one = |buf: &mut Vec<u8, A>, dst: X64Loc, src: X64Loc| match (dst, src) {
        (X64Loc::Gpr(d), X64Loc::Gpr(s)) => {
            if d != s {
                x64::mov_rr(buf, true, d, s);
            }
        }
        (X64Loc::Gpr(d), X64Loc::GprSpill(s)) => {
            x64::load_disp(buf, 8, d, RSP, spill_off(spill_base, s));
        }
        (X64Loc::GprSpill(d), X64Loc::Gpr(s)) => {
            x64::store_disp(buf, 8, s, RSP, spill_off(spill_base, d));
        }
        (X64Loc::GprSpill(d), X64Loc::GprSpill(s)) => {
            x64::load_disp(buf, 8, R11, RSP, spill_off(spill_base, s));
            x64::store_disp(buf, 8, R11, RSP, spill_off(spill_base, d));
        }
        _ => {}
    };
    while !moves.is_empty() {
        let mut ready = None;
        for (idx, &(dst, _)) in moves.iter().enumerate() {
            if !moves.iter().any(|&(_, s)| s == dst) {
                ready = Some(idx);
                break;
            }
        }
        if let Some(idx) = ready {
            let (dst, src) = moves.remove_swap(idx);
            emit_one(buf, dst, src);
        } else {
            let (dst, src) = moves.remove_swap(0);
            match dst {
                X64Loc::Gpr(d) => x64::mov_rr(buf, true, R10, d),
                X64Loc::GprSpill(s) => x64::load_disp(buf, 8, R10, RSP, spill_off(spill_base, s)),
                _ => {}
            }
            for m in moves.iter_mut() {
                if m.1 == dst {
                    m.1 = X64Loc::Gpr(R10);
                }
            }
            emit_one(buf, dst, src);
        }
    }
}

/// Resolves simultaneous parallel XMM/YMM copies using `XMM14`/`XMM15`.
fn emit_parallel_x64_xmm<A: Allocator>(
    buf: &mut Vec<u8, A>,
    moves: &mut Vec<(X64Loc, X64Loc), A>,
    spill_base: i32,
    use_256: bool,
) {
    let mut i = 0;
    while let Some(&(dst, src)) = moves.get(i) {
        if dst == src {
            moves.remove_swap(i);
        } else {
            i += 1;
        }
    }
    let emit_rr = |buf: &mut Vec<u8, A>, d: XReg, s: XReg| {
        if use_256 {
            x64::vmovdqa_rr(buf, true, d, s);
        } else {
            x64::movdqa_rr(buf, d, s);
        }
    };
    let emit_one = |buf: &mut Vec<u8, A>, dst: X64Loc, src: X64Loc| match (dst, src) {
        (X64Loc::Xmm(d), X64Loc::Xmm(s)) => {
            if d != s {
                emit_rr(buf, d, s);
            }
        }
        (X64Loc::Xmm(d), X64Loc::XmmSpill(s)) => {
            x64::load_fp_disp(buf, true, d, RSP, spill_off(spill_base, s));
        }
        (X64Loc::XmmSpill(d), X64Loc::Xmm(s)) => {
            x64::store_fp_disp(buf, true, s, RSP, spill_off(spill_base, d));
        }
        (X64Loc::XmmSpill(d), X64Loc::XmmSpill(s)) => {
            x64::load_fp_disp(buf, true, XMM15, RSP, spill_off(spill_base, s));
            x64::store_fp_disp(buf, true, XMM15, RSP, spill_off(spill_base, d));
        }
        (X64Loc::Xmm(d), X64Loc::VecSpill(s)) => {
            x64::movdqu_load(buf, d, RSP, spill_off(spill_base, s));
        }
        (X64Loc::VecSpill(d), X64Loc::Xmm(s)) => {
            x64::movdqu_store(buf, s, RSP, spill_off(spill_base, d));
        }
        (X64Loc::VecSpill(d), X64Loc::VecSpill(s)) => {
            x64::movdqu_load(buf, XMM15, RSP, spill_off(spill_base, s));
            x64::movdqu_store(buf, XMM15, RSP, spill_off(spill_base, d));
        }
        (X64Loc::Xmm(d), X64Loc::Vec256Spill(s)) => {
            x64::vmovdqu_load(buf, true, d, RSP, spill_off(spill_base, s));
        }
        (X64Loc::Vec256Spill(d), X64Loc::Xmm(s)) => {
            x64::vmovdqu_store(buf, true, s, RSP, spill_off(spill_base, d));
        }
        (X64Loc::Vec256Spill(d), X64Loc::Vec256Spill(s)) => {
            x64::vmovdqu_load(buf, true, XMM15, RSP, spill_off(spill_base, s));
            x64::vmovdqu_store(buf, true, XMM15, RSP, spill_off(spill_base, d));
        }
        (X64Loc::Xmm(d), X64Loc::Vec512Spill(s)) => {
            x64::avx512_vmovdqu64_load(buf, d, RSP, spill_off(spill_base, s));
        }
        (X64Loc::Vec512Spill(d), X64Loc::Xmm(s)) => {
            x64::avx512_vmovdqu64_store(buf, s, RSP, spill_off(spill_base, d));
        }
        (X64Loc::Vec512Spill(d), X64Loc::Vec512Spill(s)) => {
            x64::avx512_vmovdqu64_load(buf, XMM15, RSP, spill_off(spill_base, s));
            x64::avx512_vmovdqu64_store(buf, XMM15, RSP, spill_off(spill_base, d));
        }
        _ => {}
    };
    while !moves.is_empty() {
        let mut ready = None;
        for (idx, &(dst, _)) in moves.iter().enumerate() {
            if !moves.iter().any(|&(_, s)| s == dst) {
                ready = Some(idx);
                break;
            }
        }
        if let Some(idx) = ready {
            let (dst, src) = moves.remove_swap(idx);
            emit_one(buf, dst, src);
        } else {
            let (dst, src) = moves.remove_swap(0);
            match dst {
                X64Loc::Xmm(d) => emit_rr(buf, XMM14, d),
                X64Loc::XmmSpill(s) => x64::load_fp_disp(buf, true, XMM14, RSP, spill_off(spill_base, s)),
                X64Loc::VecSpill(s) => x64::movdqu_load(buf, XMM14, RSP, spill_off(spill_base, s)),
                X64Loc::Vec256Spill(s) => x64::vmovdqu_load(buf, true, XMM14, RSP, spill_off(spill_base, s)),
                X64Loc::Vec512Spill(s) => x64::avx512_vmovdqu64_load(buf, XMM14, RSP, spill_off(spill_base, s)),
                _ => {}
            }
            for m in moves.iter_mut() {
                if m.1 == dst {
                    m.1 = X64Loc::Xmm(XMM14);
                }
            }
            emit_one(buf, dst, src);
        }
    }
}

/// Emits native System V AMD64 machine code for verified, optimized `view`, its blocks laid
/// out as `profile` says (Fast: reverse postorder; Sota: Ext-TSP).
pub(crate) fn emit_sota_x64<'a>(
    view: View<'_>,
    names: &dyn Names,
    call_mode: CallMode,
    features: u64,
    profile: EmitProfile,
    alloc: Alloc<'a>,
) -> Result<Emitted<'a>, TierError> {
    emit_sota_x64_insts(view, names, call_mode, features, profile, alloc).map(|(emitted, _insts)| emitted)
}

/// [`emit_sota_x64`], also answering the bytes of instructions at the code's start: what
/// follows them is the function's own data rows holding no address (pass/sites.rs
/// `place_rows`, the one home of a record's data rows).
///
/// The record it makes describes itself whole (blaze-code record.rs, unwind.rs):
///
/// - its frame (`Emitted::unwind_frame`, form 2 with the callee-saved registers its prologue
///   pushes) and one unwind row per call a panic may unwind through: `Continue` for a `call`,
///   the landing block's action for an `invoke`, none for a call in cleanup code (a panic
///   there ends the program, as Rust asks), `Continue` always for `resume`'s `_Unwind_Resume`;
///   a landing block takes the exception pointer from `rax`;
/// - a trap row per `unreachable` (its `ud1`'s offset and its ordinal among the function's
///   `unreachable`s in the input's layout order, `site: Some((0, ordinal))`, which the record
///   adapter matches with the build's `TrapSource`s); a LIR `trap` is `ud1` with its code;
/// - its own data rows: a row holding no address after the instructions, reached by a
///   `rip`-relative `lea`; a row holding one in the relro part (a `Pc32` relocation to the
///   relro part), each address a word, each source position a slot.
pub(crate) fn emit_sota_x64_insts<'a>(
    view: View<'_>,
    names: &dyn Names,
    call_mode: CallMode,
    features: u64,
    profile: EmitProfile,
    alloc: Alloc<'a>,
) -> Result<(Emitted<'a>, u32), TierError> {
    let has_bmi2 = features & blaze_tier::Machine::BMI2 != 0;
    let counts = X64Counts::of(features);
    let has_fma = features & blaze_tier::Machine::FMA != 0;
    let has_avx2 = features & blaze_tier::Machine::AVX2 != 0;
    let has_avx512 = features & blaze_tier::Machine::AVX512 != 0;
    // Each phase a span (its time the phase's alone): what a slow emit spent it on.
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: check").entered();
    check_x64_subset(&view, counts, has_fma, has_avx2, has_avx512)?;
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: block order and tail calls").entered();

    // Each `unreachable`'s ordinal among the function's in the input's layout order (what a
    // build's `TrapSource` names), counted before the blocks are reordered below.
    let mut unreach_ord_in: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(view.len(), alloc);
    let mut next_ord = 0u32;
    for i in 0..view.len() {
        if view.op(i) == Op::Unreachable {
            unreach_ord_in.push(next_ord);
            next_ord += 1;
        } else {
            unreach_ord_in.push(u32::MAX);
        }
    }

    // Canonicalize into dominator-respecting RPO order before linear-interval register allocation.
    let rpo_owned = blaze_lir::coldsplit::reorder_blocks_rpo(view, alloc).ok().flatten();
    let view = rpo_owned.as_ref().map_or(view, |r| r.func.view());
    let unreach_ord = |inst: usize| -> u32 {
        let orig = rpo_owned.as_ref().map_or(Some(inst), |r| r.old_inst_of_new.get(inst).copied());
        orig.and_then(|o| unreach_ord_in.get(o).copied()).unwrap_or(u32::MAX)
    };
    // Per block: whether it is cleanup code (pass/unwind.rs's rule, as the AArch64 tiers): a
    // block reached from a `Cleanup` or `Terminate` landing block by ordinary edges (an
    // `invoke`'s normal edge, not its unwind edge). A call there gets no unwind row.
    let mut is_cleanup_block: Vec<bool, Alloc<'a>> = Vec::with_capacity_in(view.blocks(), alloc);
    let mut cleanup_todo: Vec<usize, Alloc<'a>> = Vec::new_in(alloc);
    for b in 0..view.blocks() {
        let is_c = matches!(view.block_kind(Block(u32_of(b))), blaze_lir::BlockKind::Cleanup | blaze_lir::BlockKind::Terminate);
        is_cleanup_block.push(is_c);
        if is_c {
            cleanup_todo.push(b);
        }
    }
    while let Some(cb) = cleanup_todo.pop() {
        let term = view.terminator(Block(u32_of(cb)));
        if matches!(view.op(term), Op::Invoke | Op::InvokeIndirect) {
            let normal = to_idx(at_u32(view.extra, to_idx(at_u32(view.data, term)) + 2));
            if !at_bool(&is_cleanup_block, normal) {
                set_at(&mut is_cleanup_block, normal, true);
                cleanup_todo.push(normal);
            }
        } else {
            regalloc::for_each_edge(&view, term, |target, _, _| {
                let tb = to_idx(target);
                if !at_bool(&is_cleanup_block, tb) {
                    set_at(&mut is_cleanup_block, tb, true);
                    cleanup_todo.push(tb);
                }
            });
        }
    }

    let len = view.len();
    let uses_sdot_ymm = has_avx2
        && (0..len).any(|i| {
            if view.op(i) != Op::TargetIntrinsic {
                return false;
            }
            let at = to_idx(at_u32(view.data, i));
            let name = view.intrinsic_name(IntrinsicId(at_u32(view.extra, at)));
            name == b"blaze.neon.sdot" || name == b"blaze.neon.udot"
        });
    let has_ymm = (has_avx2 && (0..len).any(|i| is_vec256_ty(ty_at(view.tys, i)).is_some()))
        || (has_avx512 && (0..len).any(|i| is_vec512_ty(ty_at(view.tys, i)).is_some()))
        || uses_sdot_ymm;
    let blocks = view.blocks();
    let mut tail_calls = detect_tail_calls(&view, call_mode == CallMode::DirectBl, crate::Os::Linux, alloc);
    // The outgoing argument area at `[rsp + 0..]`: the most any call stacks (16-aligned, so
    // `rsp` is the area's start at the call), and no call that stacks one is made a tail call
    // (the detector reads AAPCS64's eight registers; System V has six).
    let mut out_area = 0u64;
    for inst in 0..len {
        if matches!(view.op(inst), Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect) {
            let bytes = x64_call_stack_bytes(&view, inst);
            if bytes > 0 {
                set_at(&mut tail_calls, inst, false);
            }
            out_area = out_area.max(u64::from(bytes).next_multiple_of(16));
        }
    }
    drop(phase);
    // The blocks' order: Fast's the reverse postorder alone (`O(V + E)`, a first call's
    // latency), Sota's Ext-TSP over static frequencies, as the AArch64 tier picks them.
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: block layout").entered();
    let block_order = match profile {
        EmitProfile::Fast => compute_fast_block_layout(&view, alloc).order,
        EmitProfile::Sota => compute_block_layout(&view, alloc).order,
    };
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: slots, uses and constants").entered();

    // 0. Layout local stack slots at `[rsp + out_area..spill_base]`.
    let mut slot_cursor = out_area;
    let mut slot_at: Vec<i32, Alloc<'a>> = Vec::with_capacity_in(view.slots.len(), alloc);
    for slot in view.slots {
        let align = 1u64 << slot.align.min(12);
        slot_cursor = slot_cursor.next_multiple_of(align);
        let Ok(off) = i32::try_from(slot_cursor) else {
            return Err(TierError::Refused { tier: TIER, inst: None, what: "x86-64 frame overflow" });
        };
        slot_at.push(off);
        slot_cursor += u64::from(slot.size);
    }
    let Ok(spill_base) = i32::try_from(slot_cursor.next_multiple_of(8)) else {
        return Err(TierError::Refused { tier: TIER, inst: None, what: "x86-64 frame overflow" });
    };

    // 1. Precompute block ownership, use counts, constants, and loop depths.
    let mut inst_block: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut use_count: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut const_u64: Vec<Option<u64>, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for i in 0..len {
        inst_block.push(0);
        use_count.push(0);
        const_u64.push(extract_const_u64(&view, i));
    }
    let mut block_depth: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(blocks, alloc);
    let mut is_loop_header: Vec<bool, Alloc<'a>> = Vec::with_capacity_in(blocks, alloc);
    for _ in 0..blocks {
        block_depth.push(0);
        is_loop_header.push(false);
    }
    for b in 0..blocks {
        let b_u32 = u32_of(b);
        for inst in view.block(Block(b_u32)) {
            set_at(&mut inst_block, inst, b_u32);
            regalloc::for_each_use(&view, inst, |v| {
                let vi = to_idx(v);
                if vi < len {
                    inc_sat_u32(&mut use_count, vi);
                }
            });
        }
        let term = view.terminator(Block(b_u32));
        regalloc::for_each_edge(&view, term, |tb, _, _| {
            let tbi = to_idx(tb);
            if tbi <= b {
                set_at(&mut is_loop_header, tbi, true);
                for lb in tbi..=b {
                    inc_sat_u32(&mut block_depth, lb);
                }
            }
        });
    }

    // 2. ISLE-style x86-64 pattern fusion (`lea [a + b*scale]`, SIB `[base + idx*scale]`, `cmp+jcc`, `cmp+cmovcc`).
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: fusion").entered();
    let mut fusion: Vec<X64Fusion, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut skip_emit: Vec<bool, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut slot_folded: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for _ in 0..len {
        fusion.push(X64Fusion::None);
        skip_emit.push(false);
        slot_folded.push(0);
    }
    for inst in 0..len {
        let op = view.op(inst);
        let ty = ty_at(view.tys, inst);
        let bits = if ty == Ty::NONE
            || is_fp_ty(ty).is_some()
            || is_x64_vec_ty(ty, has_avx2, has_avx512).is_some()
            || is_vec_mask_ty(ty).is_some()
        {
            0
        } else {
            ty.bits(64)
        };
        let b = at_u32(&inst_block, inst);
        match op {
            Op::Add if bits == 64 || bits == 32 => {
                let at = to_idx(at_u32(view.data, inst));
                let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                let try_sh = |sh: u32, other: u32| -> Option<(u32, u32, u8, u32)> {
                    let si = to_idx(sh);
                    if at_u32(&use_count, si) == 1 && at_u32(&inst_block, si) == b && view.op(si) == Op::Shl && !at_bool(&skip_emit, si) {
                        let sat = to_idx(at_u32(view.data, si));
                        let sb = at_u32(view.extra, sat);
                        let sk = at_u32(view.extra, sat + 1);
                        if let Some(k) = at_opt(&const_u64, to_idx(sk)).filter(|&k| (1..=3).contains(&k)) {
                            return Some((other, sb, u8_of(k), sk));
                        }
                    }
                    None
                };
                if let Some((a, sb, sc, sk)) = try_sh(rhs, lhs) {
                    set_at(&mut fusion, inst, X64Fusion::LeaAddScale { a, b: sb, scale_log2: sc, imm_inst: sk });
                    set_at(&mut skip_emit, to_idx(rhs), true);
                } else if let Some((a, sb, sc, sk)) = try_sh(lhs, rhs) {
                    set_at(&mut fusion, inst, X64Fusion::LeaAddScale { a, b: sb, scale_log2: sc, imm_inst: sk });
                    set_at(&mut skip_emit, to_idx(lhs), true);
                }
            }
            Op::Load | Op::Store => {
                let at = to_idx(at_u32(view.data, inst));
                let (ptr, off, access_ty) = if op == Op::Load {
                    (at_u32(view.extra, at), at_u32(view.extra, at + 1).cast_signed(), ty)
                } else {
                    let v = at_u32(view.extra, at);
                    (at_u32(view.extra, at + 1), at_u32(view.extra, at + 2).cast_signed(), ty_at(view.tys, to_idx(v)))
                };
                // An `i128` is two 8-byte accesses at `off` and `off + 8`: a displacement, never a
                // scaled index (no SIB scale is 16).
                let bytes = if access_ty == Ty::I128 {
                    16u8
                } else if let Some((_, _, vw)) = is_x64_vec_ty(access_ty, has_avx2, has_avx512) {
                    match vw {
                        VecW::W128 => 16u8,
                        VecW::W256 => 32u8,
                        VecW::W512 => 64u8,
                    }
                } else {
                    mem_bytes_of(access_ty)
                        .ok_or(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x86-64 mem type" })?
                        .0
                };
                let pi = to_idx(ptr);
                let pop = view.op(pi);
                if pop == Op::SlotAddr {
                    if let Some(total) = at_i32(&slot_at, to_idx(at_u32(view.data, pi))).checked_add(off) {
                        set_at(&mut fusion, inst, X64Fusion::MemRspOff { off: total });
                        inc_u32(&mut slot_folded, pi);
                        continue;
                    }
                }
                if at_u32(&use_count, pi) == 1 && at_u32(&inst_block, pi) == b && !at_bool(&skip_emit, pi) {
                    if pop == Op::PtrAdd || (pop == Op::Add && ty_at(view.tys, pi).bits(64) == 64) {
                        if let X64Fusion::LeaAddScale { a: base, b: idx, scale_log2, imm_inst } = at_fusion(&fusion, pi) {
                            if off == 0 && (1u8 << scale_log2) == bytes {
                                set_at(&mut fusion, inst, X64Fusion::MemSib { base, idx, scale_log2, shift_imm: imm_inst });
                                set_at(&mut skip_emit, pi, true);
                                continue;
                            }
                        } else if at_fusion(&fusion, pi) == X64Fusion::None {
                            let pat = to_idx(at_u32(view.data, pi));
                            let (l, r) = (at_u32(view.extra, pat), at_u32(view.extra, pat + 1));
                            if let Some(cv) = at_opt(&const_u64, to_idx(r)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                                if let Some(total) = cv.checked_add(off) {
                                    set_at(&mut fusion, inst, X64Fusion::MemBaseOff { base: l, off: total, imm_inst: r });
                                    set_at(&mut skip_emit, pi, true);
                                    continue;
                                }
                            } else if off == 0 && pop == Op::PtrAdd && bytes <= 8 {
                                let ri = to_idx(r);
                                let want_sc = u8_of(bytes.trailing_zeros());
                                if want_sc > 0 && at_u32(&use_count, ri) == 1 && at_u32(&inst_block, ri) == b && view.op(ri) == Op::Shl && !at_bool(&skip_emit, ri) {
                                    let sat = to_idx(at_u32(view.data, ri));
                                    let idx = at_u32(view.extra, sat);
                                    let sk = at_u32(view.extra, sat + 1);
                                    if at_opt(&const_u64, to_idx(sk)) == Some(u64::from(want_sc)) {
                                        set_at(&mut fusion, inst, X64Fusion::MemSib { base: l, idx, scale_log2: want_sc, shift_imm: sk });
                                        set_at(&mut skip_emit, pi, true);
                                        set_at(&mut skip_emit, ri, true);
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Op::Br => {
                let at = to_idx(at_u32(view.data, inst));
                let cv = to_idx(at_u32(view.extra, at));
                if at_u32(&use_count, cv) == 1 && at_u32(&inst_block, cv) == b && view.op(cv) == Op::Icmp && !at_bool(&skip_emit, cv) {
                    let cat = to_idx(at_u32(view.data, cv));
                    if let Some(cond) = IntCond::from_word(at_u32(view.extra, cat)) {
                        let (a, bv) = (at_u32(view.extra, cat + 1), at_u32(view.extra, cat + 2));
                        let op_ty = ty_at(view.tys, to_idx(a));
                        let bits = op_ty.bits(64);
                        // Fuse `br(icmp(eq/ne, and(x, imm32), 0))` into `test x, imm32; jz/jnz`!
                        let ai = to_idx(a);
                        if (bits == 64 || bits == 32)
                            && matches!(cond, IntCond::Eq | IntCond::Ne)
                            && at_opt(&const_u64, to_idx(bv)) == Some(0)
                            && at_u32(&use_count, ai) == 1
                            && at_u32(&inst_block, ai) == b
                            && view.op(ai) == Op::And
                            && !at_bool(&skip_emit, ai)
                        {
                            let aat = to_idx(at_u32(view.data, ai));
                            let (al, ar) = (at_u32(view.extra, aat), at_u32(view.extra, aat + 1));
                            let mask_pair = if at_opt(&const_u64, to_idx(ar)).is_some_and(|v| i32::try_from(v.cast_signed()).is_ok()) {
                                Some((al, ar))
                            } else if at_opt(&const_u64, to_idx(al)).is_some_and(|v| i32::try_from(v.cast_signed()).is_ok()) {
                                Some((ar, al))
                            } else {
                                None
                            };
                            if let Some((val, mask_imm)) = mask_pair {
                                set_at(
                                    &mut fusion,
                                    inst,
                                    X64Fusion::TestImmBr {
                                        val,
                                        mask_imm,
                                        zero_inst: bv,
                                        w64: bits == 64,
                                        on_nonzero: cond == IntCond::Ne,
                                    },
                                );
                                set_at(&mut skip_emit, cv, true);
                                set_at(&mut skip_emit, ai, true);
                                continue;
                            }
                        }
                        set_at(&mut fusion, inst, X64Fusion::CmpBr { cond, a, b: bv, op_ty });
                        set_at(&mut skip_emit, cv, true);
                    }
                }
            }
            Op::Fadd if has_fma => {
                let fl = Flags(at_u8(view.flags, inst));
                let is_fp_or_vfp = is_fp_ty(ty).is_some() || is_x64_vec_ty(ty, has_avx2, has_avx512).is_some_and(|(_, vfp, _)| vfp);
                if is_fp_or_vfp && (fl.0 & (Flags::CONTRACT.0 | Flags::REASSOC.0) != 0) {
                    let at = to_idx(at_u32(view.data, inst));
                    let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let try_mul = |m: u32, acc: u32| -> Option<(u32, u32, u32)> {
                        let mi = to_idx(m);
                        if at_u32(&use_count, mi) == 1 && at_u32(&inst_block, mi) == b && view.op(mi) == Op::Fmul && !at_bool(&skip_emit, mi) {
                            let mat = to_idx(at_u32(view.data, mi));
                            return Some((at_u32(view.extra, mat), at_u32(view.extra, mat + 1), acc));
                        }
                        None
                    };
                    if let Some((a, mb, acc)) = try_mul(rhs, lhs) {
                        set_at(&mut fusion, inst, X64Fusion::Fma { a, b: mb, acc });
                        set_at(&mut skip_emit, to_idx(rhs), true);
                    } else if let Some((a, mb, acc)) = try_mul(lhs, rhs) {
                        set_at(&mut fusion, inst, X64Fusion::Fma { a, b: mb, acc });
                        set_at(&mut skip_emit, to_idx(lhs), true);
                    }
                }
            }
            Op::Select if is_x64_vec_ty(ty, has_avx2, has_avx512).is_none() => {
                let at = to_idx(at_u32(view.data, inst));
                let cv = to_idx(at_u32(view.extra, at));
                if is_fp_ty(ty).is_none() && at_u32(&use_count, cv) == 1 && at_u32(&inst_block, cv) == b && view.op(cv) == Op::Icmp && !at_bool(&skip_emit, cv) {
                    let cat = to_idx(at_u32(view.data, cv));
                    if let Some(cond) = IntCond::from_word(at_u32(view.extra, cat)) {
                        let (a, bv) = (at_u32(view.extra, cat + 1), at_u32(view.extra, cat + 2));
                        set_at(&mut fusion, inst, X64Fusion::CmpSelect { cond, a, b: bv, op_ty: ty_at(view.tys, to_idx(a)) });
                        set_at(&mut skip_emit, cv, true);
                    }
                }
            }
            // An `i128` constant and a `zext` to `i128` are views, never made: each reader takes
            // their halves where they are (`half_src`: the constant's bits, the source and 0).
            Op::Iconst | Op::IconstWide | Op::Zext if ty == Ty::I128 => set_at(&mut skip_emit, inst, true),
            // `trunc` to `i64` of a made `i128` is its low half, and of `lshr(x, 64)` (its one
            // use) `x`'s high half: views, their location the half's (`HalfOf`).
            Op::Trunc if bits == 64 && ty_at(view.tys, to_idx(at_u32(view.data, inst))) == Ty::I128 => {
                let si = to_idx(at_u32(view.data, inst));
                let made = |v: usize| !matches!(view.op(v), Op::Iconst | Op::IconstWide | Op::Zext);
                let high_of = (view.op(si) == Op::Lshr && at_u32(&use_count, si) == 1 && at_u32(&inst_block, si) == b && !at_bool(&skip_emit, si))
                    .then(|| {
                        let sat = to_idx(at_u32(view.data, si));
                        (to_idx(at_u32(view.extra, sat)), to_idx(at_u32(view.extra, sat + 1)))
                    })
                    .filter(|&(x, k)| made(x) && extract_const_u128(&view, k) == Some(64))
                    .map(|(x, _)| x);
                if let Some(x) = high_of {
                    set_at(&mut fusion, inst, X64Fusion::HalfOf { src: u32_of(x), hi: true });
                    set_at(&mut skip_emit, inst, true);
                    set_at(&mut skip_emit, si, true);
                } else if made(si) {
                    set_at(&mut fusion, inst, X64Fusion::HalfOf { src: u32_of(si), hi: false });
                    set_at(&mut skip_emit, inst, true);
                }
            }
            // `umulhi(a, b)` beside `mul(a, b)` at 64 bits in its block (a 128-bit product's two
            // halves, the mid-end's form of `(a as u128 * b as u128)`): one `mul` makes both,
            // at the first of the two (`MulWide`), the second's location taken there (`MadeBy`).
            // Both used: a dead half (a form's leftover) would take the fusion from a live one.
            Op::Umulhi if bits == 64 && at_u32(&use_count, inst) > 0 => {
                let at = to_idx(at_u32(view.data, inst));
                let (a, bv) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                let range = view.block(Block(b));
                let near = range.start.max(inst.saturating_sub(64))..range.end.min(inst + 64);
                // The high word of an earlier `mul i128` of the same two words zero-extended (the
                // mid-end keeps it for the low word): a view of its high half (`HalfOf`).
                let zext_of = |v: usize| (view.op(v) == Op::Zext && ty_at(view.tys, to_idx(at_u32(view.data, v))) == Ty::I64).then(|| at_u32(view.data, v));
                let product = (near.start..inst).rev().find(|&m| {
                    if view.op(m) != Op::Mul || ty_at(view.tys, m) != Ty::I128 || at_bool(&skip_emit, m) {
                        return false;
                    }
                    let mat = to_idx(at_u32(view.data, m));
                    let (x, y) = (zext_of(to_idx(at_u32(view.extra, mat))), zext_of(to_idx(at_u32(view.extra, mat + 1))));
                    (x, y) == (Some(a), Some(bv)) || (x, y) == (Some(bv), Some(a))
                });
                if let Some(m) = product {
                    set_at(&mut fusion, inst, X64Fusion::HalfOf { src: u32_of(m), hi: true });
                    set_at(&mut skip_emit, inst, true);
                    continue;
                }
                let found = near.into_iter().find(|&m| {
                    if m == inst
                        || view.op(m) != Op::Mul
                        || ty_at(view.tys, m) != Ty::I64
                        || at_u32(&use_count, m) == 0
                        || at_bool(&skip_emit, m)
                        || at_fusion(&fusion, m) != X64Fusion::None
                    {
                        return false;
                    }
                    let mat = to_idx(at_u32(view.data, m));
                    let (ma, mb) = (at_u32(view.extra, mat), at_u32(view.extra, mat + 1));
                    (ma, mb) == (a, bv) || (ma, mb) == (bv, a)
                });
                if let Some(m) = found {
                    let first = inst.min(m);
                    set_at(&mut fusion, first, X64Fusion::MulWide { lo: u32_of(m), hi: u32_of(inst) });
                    set_at(&mut fusion, inst.max(m), X64Fusion::MadeBy { first: u32_of(first) });
                }
            }
            _ => {}
        }
    }
    for inst in 0..len {
        if view.op(inst) == Op::SlotAddr && at_u32(&use_count, inst) > 0 && at_u32(&slot_folded, inst) == at_u32(&use_count, inst) {
            set_at(&mut skip_emit, inst, true);
        }
    }

    // Fold constants consumed exclusively in immediate positions.
    let mut imm_uses: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for _ in 0..len {
        imm_uses.push(0);
    }
    let fits_i32 = |v: u64| i32::try_from(v.cast_signed()).is_ok();
    for inst in 0..len {
        if at_bool(&skip_emit, inst) {
            continue;
        }
        match at_fusion(&fusion, inst) {
            X64Fusion::LeaAddScale { imm_inst, .. } | X64Fusion::MemBaseOff { imm_inst, .. } => {
                inc_u32(&mut imm_uses, to_idx(imm_inst));
            }
            X64Fusion::MemSib { shift_imm, .. } => {
                inc_u32(&mut imm_uses, to_idx(shift_imm));
            }
            X64Fusion::TestImmBr { mask_imm, zero_inst, .. } => {
                inc_u32(&mut imm_uses, to_idx(mask_imm));
                inc_u32(&mut imm_uses, to_idx(zero_inst));
            }
            X64Fusion::CmpBr { b: bv, op_ty, .. } | X64Fusion::CmpSelect { b: bv, op_ty, .. } => {
                if (op_ty.bits(64) == 64 || op_ty.bits(64) == 32) && at_opt(&const_u64, to_idx(bv)).is_some_and(fits_i32) {
                    inc_u32(&mut imm_uses, to_idx(bv));
                }
            }
            X64Fusion::MemRspOff { .. }
            | X64Fusion::Fma { .. }
            | X64Fusion::HalfOf { .. }
            | X64Fusion::MulWide { .. }
            | X64Fusion::MadeBy { .. } => {}
            X64Fusion::None => {
                let op = view.op(inst);
                let ty = ty_at(view.tys, inst);
                let bits = if ty == Ty::NONE || is_fp_ty(ty).is_some() { 0 } else { ty.bits(64) };
                match op {
                    Op::Add | Op::And | Op::Or | Op::Xor | Op::Mul => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (l, r) = (to_idx(at_u32(view.extra, at)), to_idx(at_u32(view.extra, at + 1)));
                        if at_opt(&const_u64, r).is_some_and(fits_i32) {
                            inc_u32(&mut imm_uses, r);
                        } else if at_opt(&const_u64, l).is_some_and(fits_i32) {
                            inc_u32(&mut imm_uses, l);
                        }
                    }
                    Op::Sub | Op::PtrAdd => {
                        let at = to_idx(at_u32(view.data, inst));
                        let r = to_idx(at_u32(view.extra, at + 1));
                        if at_opt(&const_u64, r).is_some_and(fits_i32) {
                            inc_u32(&mut imm_uses, r);
                        }
                    }
                    Op::Shl | Op::Lshr | Op::Ashr | Op::Rotl | Op::Rotr if bits == 64 || bits == 32 => {
                        let at = to_idx(at_u32(view.data, inst));
                        let r = to_idx(at_u32(view.extra, at + 1));
                        if at_opt(&const_u64, r).is_some() {
                            inc_u32(&mut imm_uses, r);
                        }
                    }
                    Op::Udiv if bits == 64 => {
                        let at = to_idx(at_u32(view.data, inst));
                        let r = to_idx(at_u32(view.extra, at + 1));
                        if at_opt(&const_u64, r).and_then(compute_magic_udiv64).is_some() {
                            inc_u32(&mut imm_uses, r);
                        }
                    }
                    Op::Icmp => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (a, bv) = (to_idx(at_u32(view.extra, at + 1)), to_idx(at_u32(view.extra, at + 2)));
                        let ab = ty_at(view.tys, a).bits(64);
                        if (ab == 64 || ab == 32) && at_opt(&const_u64, bv).is_some_and(fits_i32) {
                            inc_u32(&mut imm_uses, bv);
                        }
                    }
                    Op::Memmove | Op::Memcpy => {
                        let at = to_idx(at_u32(view.data, inst));
                        let len_v = to_idx(at_u32(view.extra, at + 2));
                        if x64_bulk_inline(op, Flags(at_u8(view.flags, inst)), at_opt(&const_u64, len_v)).is_some() {
                            inc_u32(&mut imm_uses, len_v);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    for inst in 0..len {
        if at_opt(&const_u64, inst).is_some() && at_u32(&use_count, inst) > 0 && at_u32(&imm_uses, inst) == at_u32(&use_count, inst) {
            set_at(&mut skip_emit, inst, true);
        }
    }

    // 3. Loop-Weighted, Coalescing Chordal-SSA Register Allocation for System V AMD64!
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: uses and calls").entered();
    let mut last_use: Vec<usize, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut has_any_use: Vec<bool, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut use_weight: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut call_pos: Vec<usize, Alloc<'a>> = Vec::new_in(alloc);
    let mut clobber_pos: Vec<usize, Alloc<'a>> = Vec::new_in(alloc);
    for i in 0..len {
        last_use.push(i);
        has_any_use.push(false);
        use_weight.push(0);
    }
    for b in 0..blocks {
        let bw = 1u32 << (at_u32(&block_depth, b).min(4) * 3);
        for inst in view.block(Block(u32_of(b))) {
            let op = view.op(inst);
            // A bulk op not expanded inline is a call to its C routine.
            let bulk_call = x64_bulk_routine(op).is_some() && {
                let len_v = to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst)) + 2));
                x64_bulk_inline(op, Flags(at_u8(view.flags, inst)), at_opt(&const_u64, len_v)).is_none()
            };
            if (matches!(op, Op::Call | Op::CallIndirect) && !at_bool(&tail_calls, inst))
                || matches!(op, Op::Invoke | Op::InvokeIndirect | Op::Resume | Op::TlsAddr | Op::Frem)
                || (op == Op::Fma && !has_fma)
                || bulk_call
            {
                call_pos.push(inst);
            }
            // An `i128` operation computed in fixed registers, and the one `mul` of a 64-bit
            // product's two halves: no integer value lives in a caller-saved register across
            // it. A routine's call is a call.
            if !at_bool(&skip_emit, inst) {
                match x64_wide_kind(&view, inst) {
                    Some(X64Wide::Routine) => call_pos.push(inst),
                    Some(X64Wide::Staged) => clobber_pos.push(inst),
                    _ if matches!(at_fusion(&fusion, inst), X64Fusion::MulWide { .. }) => clobber_pos.push(inst),
                    _ => {}
                }
            }
            if let Some(slot) = use_weight.get_mut(inst) {
                *slot = slot.saturating_add(bw);
            }
            regalloc::for_each_use(&view, inst, |v| {
                let vi = to_idx(v);
                if vi < len {
                    set_at(&mut has_any_use, vi, true);
                    if let Some(slot) = use_weight.get_mut(vi) {
                        *slot = slot.saturating_add(bw);
                    }
                    if inst > at_usize(&last_use, vi) {
                        set_at(&mut last_use, vi, inst);
                    }
                }
            });
        }
    }
    for inst in (0..len).rev() {
        if at_bool(&skip_emit, inst) {
            let end = at_usize(&last_use, inst);
            // A view of another value's half (`HalfOf`) lives in that value's location.
            if let X64Fusion::HalfOf { src, .. } = at_fusion(&fusion, inst)
                && at_bool(&has_any_use, inst)
            {
                let si = to_idx(src);
                set_at(&mut has_any_use, si, true);
                if end > at_usize(&last_use, si) {
                    set_at(&mut last_use, si, end);
                }
            }
            regalloc::for_each_use(&view, inst, |v| {
                let vi = to_idx(v);
                if vi < len && end > at_usize(&last_use, vi) {
                    set_at(&mut last_use, vi, end);
                }
            });
        }
    }
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: back-edge liveness").entered();
    loop {
        let mut changed = false;
        for b in 0..blocks {
            let term = view.terminator(Block(u32_of(b)));
            regalloc::for_each_edge(&view, term, |tb, _, _| {
                let tstart = view.block(Block(tb)).start;
                if tstart <= term {
                    for v in 0..tstart {
                        let lu = at_usize(&last_use, v);
                        if at_bool(&has_any_use, v) && lu >= tstart && lu < term {
                            set_at(&mut last_use, v, term);
                            changed = true;
                        }
                    }
                }
            });
        }
        if !changed {
            break;
        }
        for inst in (0..len).rev() {
            if at_bool(&skip_emit, inst) {
                let end = at_usize(&last_use, inst);
                if let X64Fusion::HalfOf { src, .. } = at_fusion(&fusion, inst)
                    && end > at_usize(&last_use, to_idx(src))
                {
                    set_at(&mut last_use, to_idx(src), end);
                }
                regalloc::for_each_use(&view, inst, |v| {
                    let vi = to_idx(v);
                    if vi < len && end > at_usize(&last_use, vi) {
                        set_at(&mut last_use, vi, end);
                    }
                });
            }
        }
    }

    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: hints").entered();
    // An `sret` parameter (the first, check_x64_sig) goes back in `rax` (psABI 3.2.3,
    // "Returning of Values"), so it lives to the function's end.
    let sret_param = view
        .sig(SigId(view.head.sig))
        .params
        .first()
        .is_some_and(|p| ParamKind::from_byte(p.kind) == Some(ParamKind::Sret))
        .then_some(view.params(Block(0)).start);
    if let Some(p) = sret_param {
        set_at(&mut last_use, p, len);
        set_at(&mut has_any_use, p, true);
    }

    // An `i128`'s low half is where `loc_of` says, its high half where `loc_hi` says; each
    // half is allocated as a 64-bit integer of its own (`ActiveX64::hi`), with its own hint.
    let mut loc_of: Vec<X64Loc, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut loc_hi: Vec<X64Loc, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut hint: Vec<u8, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut hint_hi: Vec<u8, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut phi_partner: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for _ in 0..len {
        loc_of.push(X64Loc::None);
        loc_hi.push(X64Loc::None);
        hint.push(u8::MAX);
        hint_hi.push(u8::MAX);
        phi_partner.push(u32::MAX);
    }

    let entry_params = view.params(Block(0));
    let mut entry_places = SysvArgs::default();
    for p in entry_params.start..entry_params.end {
        match entry_places.next(ty_at(view.tys, p)) {
            X64Arg::Gpr(reg) | X64Arg::Xmm(reg) => set_at(&mut hint, p, reg),
            X64Arg::Gpr2(lo, hi) => {
                set_at(&mut hint, p, lo);
                set_at(&mut hint_hi, p, hi);
            }
            X64Arg::Stack(_) | X64Arg::Stack2(_) => {}
        }
    }
    // The results of an `i128` op staged in `rax:rdx` (and a 64-bit product's halves) want
    // those registers.
    for inst in 0..len {
        let staged = matches!(x64_wide_kind(&view, inst), Some(X64Wide::Staged | X64Wide::Routine)) && ty_at(view.tys, inst) == Ty::I128;
        if staged || (ty_at(view.tys, inst) == Ty::I128 && matches!(view.op(inst), Op::Call | Op::CallIndirect)) {
            set_at(&mut hint, inst, RAX);
            set_at(&mut hint_hi, inst, RDX);
        }
        if let X64Fusion::MulWide { lo, hi } = at_fusion(&fusion, inst) {
            set_at(&mut hint, to_idx(lo), RAX);
            set_at(&mut hint, to_idx(hi), RDX);
        }
    }
    for b in 0..blocks {
        // A landing block's parameter arrives in `rax`.
        if view.block_kind(Block(u32_of(b))).is_landing() {
            let params = view.params(Block(u32_of(b)));
            if params.start < params.end {
                set_at(&mut hint, params.start, RAX);
            }
        }
        let term = view.terminator(Block(u32_of(b)));
        if matches!(view.op(term), Op::Return | Op::TailCall | Op::TailCallIndirect) {
            let at = to_idx(at_u32(view.data, term));
            let retc = to_idx(at_u32(view.extra, at));
            if retc >= 1 {
                let rv0 = to_idx(at_u32(view.extra, at + 1));
                if rv0 < len && at_u8(&hint, rv0) == u8::MAX {
                    set_at(&mut hint, rv0, if is_fp_ty(ty_at(view.tys, rv0)).is_some() { 0 } else { RAX });
                }
                if rv0 < len && ty_at(view.tys, rv0) == Ty::I128 && at_u8(&hint_hi, rv0) == u8::MAX {
                    set_at(&mut hint_hi, rv0, RDX);
                }
            }
            if retc == 2 {
                let rv1 = to_idx(at_u32(view.extra, at + 2));
                if rv1 < len && at_u8(&hint, rv1) == u8::MAX {
                    set_at(&mut hint, rv1, if is_fp_ty(ty_at(view.tys, rv1)).is_some() { 1 } else { RDX });
                }
            }
        } else {
            regalloc::for_each_edge(&view, term, |tb, astart, alen| {
                let tp = view.params(Block(tb));
                for k in 0..alen.min(tp.len()) {
                    let p = tp.start + k;
                    let arg = to_idx(at_u32(view.extra, astart + k));
                    if arg < len && arg > p && at_u32(&phi_partner, arg) == u32::MAX {
                        set_at(&mut phi_partner, arg, u32_of(p));
                    }
                }
            });
        }
    }

    let mut active_gpr: Vec<ActiveX64, Alloc<'a>> = Vec::new_in(alloc);
    let mut active_xmm: Vec<ActiveX64, Alloc<'a>> = Vec::new_in(alloc);
    let mut gpr_used = [false; 16];
    let mut xmm_used = [false; 16];
    let mut used_callee = [false; 16];
    let mut spill_busy: Vec<usize, Alloc<'a>> = Vec::new_in(alloc);
    let mut num_spills = 0u32;

    let alloc_spill = |busy: &mut Vec<usize, Alloc<'a>>, cnt: &mut u32, start: usize, end: usize| -> u32 {
        for (idx, until) in busy.iter_mut().enumerate() {
            if *until < start {
                *until = end;
                return u32_of(idx);
            }
        }
        let s = *cnt;
        *cnt += 1;
        busy.push(end);
        s
    };

    // A pair's `project`s (in its block, check_x64_subset) take their locations at the pair's
    // producer, which writes each member straight there: each is live from the producer on.
    // `pair_first[p]` is producer `p`'s first `project`, `pair_next[j]` the one after `j`; the
    // sweep visits `(position, value)`, a `project` at its producer's position.
    let mut pair_first: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    let mut pair_next: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for _ in 0..len {
        pair_first.push(u32::MAX);
        pair_next.push(u32::MAX);
    }
    for j in (0..len).rev() {
        if let Some(src) = x64_pair_project_src(&view, j) {
            set_at(&mut pair_next, j, at_u32(&pair_first, src));
            set_at(&mut pair_first, src, u32_of(j));
        }
    }
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: allocation sweep").entered();
    let mut sweep: Vec<(usize, usize), Alloc<'a>> = Vec::with_capacity_in(len, alloc);
    for pos in 0..len {
        if x64_pair_project_src(&view, pos).is_some() || matches!(at_fusion(&fusion, pos), X64Fusion::MadeBy { .. }) {
            continue;
        }
        sweep.push((pos, pos));
        // The other half of a 64-bit product made by this one `mul`.
        if let X64Fusion::MulWide { lo, hi } = at_fusion(&fusion, pos) {
            sweep.push((pos, to_idx(if to_idx(lo) == pos { hi } else { lo })));
        }
        let mut j = at_u32(&pair_first, pos);
        while j != u32::MAX {
            sweep.push((pos, to_idx(j)));
            j = at_u32(&pair_next, to_idx(j));
        }
    }
    // Where a value's location starts: its producer's position for a pair's `project`, the
    // `mul`'s for a product's half made by it.
    let def_at = |v: usize| match at_fusion(&fusion, v) {
        X64Fusion::MadeBy { first } => to_idx(first),
        _ => x64_pair_project_src(&view, v).unwrap_or(v),
    };

    for &(pos, inst) in sweep.iter() {
        let mut w = 0;
        while let Some(&a) = active_gpr.get(w) {
            if a.end < pos {
                set_at(&mut gpr_used, to_idx(a.reg), false);
                active_gpr.remove_swap(w);
            } else {
                w += 1;
            }
        }
        let mut w = 0;
        while let Some(&a) = active_xmm.get(w) {
            if a.end < pos {
                set_at(&mut xmm_used, to_idx(a.reg), false);
                active_xmm.remove_swap(w);
            } else {
                w += 1;
            }
        }
        let inst_ty = ty_at(view.tys, inst);
        // A pair has no location of its own: its producer writes each member to its
        // `project`'s (`write_pair`).
        if at_bool(&skip_emit, inst) || inst_ty == Ty::NONE || !at_bool(&has_any_use, inst) || inst_ty.form() == blaze_lir::ty::Form::Compound {
            continue;
        }
        let pp = at_u32(&phi_partner, inst);
        if at_u8(&hint, inst) == u8::MAX && pp != u32::MAX {
            match at_loc(&loc_of, to_idx(pp)) {
                X64Loc::Gpr(r) | X64Loc::Xmm(r) => set_at(&mut hint, inst, r),
                _ => {}
            }
        }
        if at_u8(&hint_hi, inst) == u8::MAX && pp != u32::MAX && let X64Loc::Gpr(r) = at_loc(&loc_hi, to_idx(pp)) {
            set_at(&mut hint_hi, inst, r);
        }
        let end = at_usize(&last_use, inst);
        let crosses_call = call_pos.iter().any(|&c| c > pos && c < end);
        // An integer also stays out of the caller-saved registers across a staged operation.
        let crosses_gpr_clobber = crosses_call || clobber_pos.iter().any(|&c| c > pos && c < end);
        let weight = at_u32(&use_weight, inst);

        let vinfo = is_x64_vec_ty(inst_ty, has_avx2, has_avx512);
        let is_mask = is_vec_mask_ty(inst_ty).is_some();
        let is_vec = vinfo.is_some() || is_mask;
        let vec_w = match vinfo {
            Some((_, _, vw)) => vw,
            None if is_mask && has_ymm && {
                let at = to_idx(at_u32(view.data, inst));
                view.op(inst) == Op::Icmp && is_vec256_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 1)))).is_some()
            } => VecW::W256,
            None => VecW::W128,
        };
        if is_fp_ty(inst_ty).is_some() || is_vec {
            let alloc_vec_spill = |busy: &mut Vec<usize, Alloc<'a>>, cnt: &mut u32, start: usize, end: usize, slots: usize| -> u32 {
                if busy.len() >= slots {
                    for idx in 0..=(busy.len() - slots) {
                        if (0..slots).all(|k| at_usize(busy, idx + k) < start) {
                            for k in 0..slots {
                                set_at(busy, idx + k, end);
                            }
                            return u32_of(idx);
                        }
                    }
                }
                let s = *cnt;
                *cnt += u32_of(slots);
                for _ in 0..slots {
                    busy.push(end);
                }
                s
            };
            let spill_loc = |busy: &mut Vec<usize, Alloc<'a>>, cnt: &mut u32| -> X64Loc {
                if is_vec {
                    match vec_w {
                        VecW::W512 => X64Loc::Vec512Spill(alloc_vec_spill(busy, cnt, pos, end, 8)),
                        VecW::W256 => X64Loc::Vec256Spill(alloc_vec_spill(busy, cnt, pos, end, 4)),
                        VecW::W128 => X64Loc::VecSpill(alloc_vec_spill(busy, cnt, pos, end, 2)),
                    }
                } else {
                    X64Loc::XmmSpill(alloc_spill(busy, cnt, pos, end))
                }
            };
            if crosses_call {
                // SysV ABI has no callee-saved XMM/YMM/ZMM registers: spill cleanly across calls.
                set_at(&mut loc_of, inst, spill_loc(&mut spill_busy, &mut num_spills));
            } else {
                let h = at_u8(&hint, inst);
                let chosen = if h != u8::MAX && !at_bool(&xmm_used, to_idx(h)) && h < 14 {
                    Some(h)
                } else {
                    CALLER_SAVED_XMM.iter().copied().find(|&r| !at_bool(&xmm_used, to_idx(r)))
                };
                if let Some(r) = chosen {
                    set_at(&mut loc_of, inst, X64Loc::Xmm(r));
                    set_at(&mut xmm_used, to_idx(r), true);
                    active_xmm.push(ActiveX64 { end, reg: r, inst, weight, hi: false });
                } else {
                    set_at(&mut loc_of, inst, spill_loc(&mut spill_busy, &mut num_spills));
                }
            }
        } else {
            let is_cs = |r: XReg| matches!(r, RBX | R12 | R13 | R14 | R15);
            // An `i128`'s two halves, each a 64-bit integer of the same range.
            for hi in [false, true].into_iter().take(if inst_ty == Ty::I128 { 2 } else { 1 }) {
                let h = at_u8(if hi { &hint_hi } else { &hint }, inst);
                let chosen = if crosses_gpr_clobber {
                    if h != u8::MAX && is_cs(h) && !at_bool(&gpr_used, to_idx(h)) {
                        Some(h)
                    } else {
                        CALLEE_SAVED_X64.iter().copied().find(|&r| !at_bool(&gpr_used, to_idx(r)))
                    }
                } else if h != u8::MAX && !at_bool(&gpr_used, to_idx(h)) && h != RSP && h != RBP && h != R10 && h != R11 {
                    Some(h)
                } else {
                    CALLER_SAVED_X64
                        .iter()
                        .copied()
                        .chain(CALLEE_SAVED_X64.iter().copied())
                        .find(|&r| !at_bool(&gpr_used, to_idx(r)))
                };
                let place = if hi { &mut loc_hi } else { &mut loc_of };
                if let Some(r) = chosen {
                    set_at(place, inst, X64Loc::Gpr(r));
                    set_at(&mut gpr_used, to_idx(r), true);
                    if is_cs(r) {
                        set_at(&mut used_callee, to_idx(r), true);
                    }
                    active_gpr.push(ActiveX64 { end, reg: r, inst, weight, hi });
                } else {
                    // Loop-weighted Belady eviction: evict a strictly colder active register!
                    let mut victim_best: Option<(usize, u32, usize)> = None;
                    for (idx, a) in active_gpr.iter().enumerate() {
                        if a.weight >= weight || (crosses_gpr_clobber && !is_cs(a.reg)) {
                            continue;
                        }
                        let better = match victim_best {
                            None => true,
                            Some((_, bw, bend)) => a.weight < bw || (a.weight == bw && a.end > bend),
                        };
                        if better {
                            victim_best = Some((idx, a.weight, a.end));
                        }
                    }
                    if let Some((vidx, _, _)) = victim_best {
                        let victim = active_gpr.remove_swap(vidx);
                        let s = alloc_spill(&mut spill_busy, &mut num_spills, def_at(victim.inst), victim.end);
                        set_at(if victim.hi { &mut loc_hi } else { &mut loc_of }, victim.inst, X64Loc::GprSpill(s));
                        set_at(if hi { &mut loc_hi } else { &mut loc_of }, inst, X64Loc::Gpr(victim.reg));
                        if is_cs(victim.reg) {
                            set_at(&mut used_callee, to_idx(victim.reg), true);
                        }
                        active_gpr.push(ActiveX64 { end, reg: victim.reg, inst, weight, hi });
                    } else {
                        let s = alloc_spill(&mut spill_busy, &mut num_spills, pos, end);
                        set_at(place, inst, X64Loc::GprSpill(s));
                    }
                }
            }
        }
    }
    // A half's view takes the half's location, now final.
    for inst in 0..len {
        if let X64Fusion::HalfOf { src, hi } = at_fusion(&fusion, inst) {
            let half = at_loc(if hi { &loc_hi } else { &loc_of }, to_idx(src));
            set_at(&mut loc_of, inst, half);
        }
    }

    // 4. Emit System V AMD64 machine bytes!
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: instructions").entered();
    let mut code: Vec<u8, Alloc<'a>> = Vec::with_capacity_in(len * 6 + 32, alloc);
    let mut patches: Vec<Rel32Patch, Alloc<'a>> = Vec::new_in(alloc);
    let mut block_byte_off: Vec<usize, Alloc<'a>> = Vec::with_capacity_in(blocks, alloc);
    for _ in 0..blocks {
        block_byte_off.push(0);
    }
    let mut out = Emitted::new_in(alloc);

    let mut saved_cs: Vec<XReg, Alloc<'a>> = Vec::with_capacity_in(5, alloc);
    for &r in CALLEE_SAVED_X64 {
        if at_bool(&used_callee, to_idx(r)) {
            saved_cs.push(r);
        }
    }
    let raw_frame = u64::try_from(spill_base).unwrap_or(0) + u64::from(num_spills) * 8;
    let has_calls = !call_pos.is_empty();
    // Stacked parameters are read through `rbp` (`[rbp + 16 + offset]`).
    let needs_frame = has_calls || !saved_cs.is_empty() || raw_frame > 0 || entry_places.stack > 0;
    // SysV ABI: on entry `rsp % 16 == 8`; `push rbp` makes `rsp % 16 == 0`; ensure total pushes + frame_bytes % 16 == 0!
    let cs_odd = saved_cs.len() % 2 == 1;
    let frame_bytes: i32 = if raw_frame == 0 && !cs_odd {
        0
    } else {
        let mut f = raw_frame.next_multiple_of(16);
        if cs_odd {
            f = (raw_frame + 8).next_multiple_of(16).saturating_sub(8);
            if f < raw_frame {
                f += 16;
            }
        }
        i32::try_from(f).map_err(|_| TierError::Refused { tier: TIER, inst: None, what: "x86-64 frame overflow" })?
    };

    if needs_frame {
        x64::push_r64(&mut code, RBP);
        x64::mov_rr(&mut code, true, RBP, RSP);
        for &r in saved_cs.iter() {
            x64::push_r64(&mut code, r);
        }
        if frame_bytes > 0 {
            x64::alu_ri(&mut code, true, 5, RSP, frame_bytes); // sub rsp, frame_bytes
        }
    }

    let emit_epilogue = |buf: &mut Vec<u8, Alloc<'a>>| {
        if has_ymm {
            x64::vzeroupper(buf);
        }
        if needs_frame {
            if frame_bytes > 0 {
                x64::alu_ri(buf, true, 0, RSP, frame_bytes); // add rsp, frame_bytes
            }
            for &r in saved_cs.iter().rev() {
                x64::pop_r64(buf, r);
            }
            x64::pop_r64(buf, RBP);
        }
    };

    // Helpers for loading/storing allocated values.
    let load_gpr = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, scratch: XReg| -> Result<XReg, TierError> {
        match at_loc(&loc_of, to_idx(v)) {
            X64Loc::Gpr(r) => Ok(r),
            X64Loc::GprSpill(s) => {
                x64::load_disp(buf, 8, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            X64Loc::None => {
                let cval = at_opt(&const_u64, to_idx(v)).ok_or(TierError::Refused {
                    tier: TIER,
                    inst: Some(v),
                    what: "unallocated x64 GPR",
                })?;
                x64::mov_imm64(buf, scratch, cval);
                Ok(scratch)
            }
            _ => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "expected x64 GPR" }),
        }
    };
    let load_xmm = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, double: bool, scratch: XReg| -> Result<XReg, TierError> {
        match at_loc(&loc_of, to_idx(v)) {
            X64Loc::Xmm(r) => Ok(r),
            X64Loc::XmmSpill(s) => {
                x64::load_fp_disp(buf, double, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            _ => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "expected x64 XMM" }),
        }
    };
    let dst_gpr = |inst: usize| -> Result<(XReg, Option<u32>), TierError> {
        match at_loc(&loc_of, inst) {
            X64Loc::Gpr(r) => Ok((r, None)),
            X64Loc::GprSpill(s) => Ok((R10, Some(s))),
            X64Loc::None => Ok((R10, None)),
            _ => Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "expected x64 GPR dst" }),
        }
    };
    let dst_xmm = |inst: usize| -> Result<(XReg, Option<u32>), TierError> {
        match at_loc(&loc_of, inst) {
            X64Loc::Xmm(r) => Ok((r, None)),
            X64Loc::XmmSpill(s) => Ok((XMM14, Some(s))),
            X64Loc::None => Ok((XMM14, None)),
            _ => Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "expected x64 XMM dst" }),
        }
    };
    let load_vec = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, scratch: XReg| -> Result<XReg, TierError> {
        match at_loc(&loc_of, to_idx(v)) {
            X64Loc::Xmm(r) => Ok(r),
            X64Loc::VecSpill(s) => {
                x64::movdqu_load(buf, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            X64Loc::Vec256Spill(s) => {
                x64::vmovdqu_load(buf, true, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            X64Loc::Vec512Spill(s) => {
                x64::avx512_vmovdqu64_load(buf, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            _ => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "expected x64 Vec" }),
        }
    };
    let dst_vec = |inst: usize| -> Result<(XReg, Option<(u32, VecW)>), TierError> {
        match at_loc(&loc_of, inst) {
            X64Loc::Xmm(r) => Ok((r, None)),
            X64Loc::VecSpill(s) => Ok((XMM14, Some((s, VecW::W128)))),
            X64Loc::Vec256Spill(s) => Ok((XMM14, Some((s, VecW::W256)))),
            X64Loc::Vec512Spill(s) => Ok((XMM14, Some((s, VecW::W512)))),
            X64Loc::None => Ok((XMM14, None)),
            _ => Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "expected x64 Vec dst" }),
        }
    };
    let store_vec_spill = |buf: &mut Vec<u8, Alloc<'a>>, r: XReg, sp: Option<(u32, VecW)>| {
        if let Some((s, vw)) = sp {
            match vw {
                VecW::W512 => x64::avx512_vmovdqu64_store(buf, r, RSP, spill_off(spill_base, s)),
                VecW::W256 => x64::vmovdqu_store(buf, true, r, RSP, spill_off(spill_base, s)),
                VecW::W128 => x64::movdqu_store(buf, r, RSP, spill_off(spill_base, s)),
            }
        }
    };
    // A pair's members, from where its producer made them (`x64_pair_member`) to its
    // `project`s' locations, taken at the producer (the allocator's `pair_first`). The sources
    // are never destinations, so no cycle needs `r10` (emit_parallel_x64_gpr's).
    let write_pair = |buf: &mut Vec<u8, Alloc<'a>>,
                      gm: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>,
                      xm: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>,
                      producer: usize|
     -> Result<(), TierError> {
        gm.clear();
        xm.clear();
        let mut j = at_u32(&pair_first, producer);
        while j != u32::MAX {
            let ji = to_idx(j);
            let field = to_idx(at_u32(view.extra, to_idx(at_u32(view.data, ji)) + 1));
            let (reg, fp) = x64_pair_member(&view, producer, field).ok_or(TierError::Refused {
                tier: TIER,
                inst: Some(j),
                what: "an x86-64 project of no pair",
            })?;
            match at_loc(&loc_of, ji) {
                X64Loc::None => {}
                dst if fp => xm.push((dst, X64Loc::Xmm(reg))),
                dst => gm.push((dst, X64Loc::Gpr(reg))),
            }
            // An `i128` member's high half: in `rdx` (`x64_pair_member`).
            if ty_at(view.tys, ji) == Ty::I128 && at_loc(&loc_hi, ji) != X64Loc::None {
                gm.push((at_loc(&loc_hi, ji), X64Loc::Gpr(RDX)));
            }
            j = at_u32(&pair_next, ji);
        }
        emit_parallel_x64_gpr(buf, gm, spill_base);
        emit_parallel_x64_xmm(buf, xm, spill_base, has_ymm);
        Ok(())
    };
    let narrow_x64 = |buf: &mut Vec<u8, Alloc<'a>>, r: XReg, bits: u32| {
        match bits {
            1 => x64::alu_ri(buf, false, 4, r, 1), // and r32, 1
            8 => x64::movzx_b(buf, r, r),
            16 => x64::movzx_w(buf, r, r),
            32 => x64::mov_rr(buf, false, r, r),
            _ => {}
        }
    };

    // An `i128`'s halves as sources: a constant's bits and a `zext`'s source and zero (views,
    // never made), else the half's location. A narrow value read as a low half is itself (kept
    // zero-extended), its high half zero.
    let half_src = |v: u32, hi: bool| -> X64Half {
        let vi = to_idx(v);
        let narrow = |n: usize| match at_loc(&loc_of, n) {
            X64Loc::None => X64Half::Imm(at_opt(&const_u64, n).unwrap_or(0)),
            l => X64Half::Loc(l),
        };
        if ty_at(view.tys, vi) != Ty::I128 {
            return if hi { X64Half::Imm(0) } else { narrow(vi) };
        }
        if let Some(c) = extract_const_u128(&view, vi) {
            return X64Half::Imm(if hi { (c >> 64) as u64 } else { c as u64 });
        }
        if view.op(vi) == Op::Zext {
            return if hi { X64Half::Imm(0) } else { narrow(to_idx(at_u32(view.data, vi))) };
        }
        X64Half::Loc(at_loc(if hi { &loc_hi } else { &loc_of }, vi))
    };
    // A half in a register: its own, or loaded into `scratch` (the flags kept: a carry or a
    // comparison read after it stays the one before).
    let half_reg = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, hi: bool, scratch: XReg| -> Result<XReg, TierError> {
        match half_src(v, hi) {
            X64Half::Loc(X64Loc::Gpr(r)) => Ok(r),
            X64Half::Loc(X64Loc::GprSpill(s)) => {
                x64::load_disp(buf, 8, scratch, RSP, spill_off(spill_base, s));
                Ok(scratch)
            }
            X64Half::Imm(c) => {
                x64::mov_imm_keep_flags(buf, scratch, c);
                Ok(scratch)
            }
            X64Half::Loc(_) => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "an x86-64 i128 half with no integer location" }),
        }
    };
    let half_into = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, hi: bool, dst: XReg| -> Result<(), TierError> {
        let r = half_reg(buf, v, hi, dst)?;
        if r != dst {
            x64::mov_rr(buf, true, dst, r);
        }
        Ok(())
    };
    // `src` to `inst`'s low or high half, the flags kept.
    let write_half = |buf: &mut Vec<u8, Alloc<'a>>, inst: usize, hi: bool, src: XReg| match at_loc(if hi { &loc_hi } else { &loc_of }, inst) {
        X64Loc::Gpr(r) if r != src => x64::mov_rr(buf, true, r, src),
        X64Loc::GprSpill(s) => x64::store_disp(buf, 8, src, RSP, spill_off(spill_base, s)),
        _ => {}
    };
    // A staged operation's operands, each `(register, value, high half)`, moved at once into
    // their fixed registers (never `r10`/`r11`, the parallel move's own), constants after.
    let stage = |buf: &mut Vec<u8, Alloc<'a>>, gm: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>, parts: &[(XReg, u32, bool)]| -> Result<(), TierError> {
        gm.clear();
        let mut imms: [(XReg, u64); 8] = [(0, 0); 8];
        let mut n_imm = 0usize;
        for &(reg, v, hi) in parts {
            match half_src(v, hi) {
                X64Half::Loc(l @ (X64Loc::Gpr(_) | X64Loc::GprSpill(_))) => gm.push((X64Loc::Gpr(reg), l)),
                X64Half::Imm(c) => {
                    let slot = imms.get_mut(n_imm).ok_or(TierError::Refused { tier: TIER, inst: Some(v), what: "an x86-64 staged i128 operation of over eight constant halves" })?;
                    *slot = (reg, c);
                    n_imm += 1;
                }
                X64Half::Loc(_) => return Err(TierError::Refused { tier: TIER, inst: Some(v), what: "an x86-64 i128 half with no integer location" }),
            }
        }
        emit_parallel_x64_gpr(buf, gm, spill_base);
        for &(reg, c) in imms.iter().take(n_imm) {
            x64::mov_imm64(buf, reg, c);
        }
        Ok(())
    };
    // A staged operation's `i128` result, in `lo:hi`, to `inst`'s halves at once.
    let unstage = |buf: &mut Vec<u8, Alloc<'a>>, gm: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>, inst: usize, lo: XReg, hi: XReg| {
        gm.clear();
        for (dst, src) in [(at_loc(&loc_of, inst), lo), (at_loc(&loc_hi, inst), hi)] {
            if dst != X64Loc::None {
                gm.push((dst, X64Loc::Gpr(src)));
            }
        }
        emit_parallel_x64_gpr(buf, gm, spill_base);
    };

    // Marshal SysV entry arguments into allocated regs/spills.
    let mut gpr_moves: Vec<(X64Loc, X64Loc), Alloc<'a>> = Vec::with_capacity_in(16, alloc);
    let mut xmm_moves: Vec<(X64Loc, X64Loc), Alloc<'a>> = Vec::with_capacity_in(16, alloc);
    let mut const_writes: Vec<(X64Loc, u64), Alloc<'a>> = Vec::with_capacity_in(8, alloc);
    {
        let mut sysv = SysvArgs::default();
        for p in entry_params.start..entry_params.end {
            let ty = ty_at(view.tys, p);
            let dst = at_loc(&loc_of, p);
            match sysv.next(ty) {
                // Two consecutive integer registers, the low half first.
                X64Arg::Gpr2(lo, hi) => {
                    for (dst, src) in [(dst, lo), (at_loc(&loc_hi, p), hi)] {
                        if dst != X64Loc::None {
                            gpr_moves.push((dst, X64Loc::Gpr(src)));
                        }
                    }
                }
                X64Arg::Xmm(reg) => {
                    if dst != X64Loc::None {
                        xmm_moves.push((dst, X64Loc::Xmm(reg)));
                    }
                }
                X64Arg::Gpr(reg) => {
                    if dst != X64Loc::None {
                        // A narrow integer's bits past its width are the caller's to leave (or
                        // its extension): cleared in the argument register itself, before the
                        // moves, so a parameter that lands in a spill slot is cleared too.
                        if ty.bits(64) < 64 {
                            narrow_x64(&mut code, reg, ty.bits(64));
                        }
                        gpr_moves.push((dst, X64Loc::Gpr(reg)));
                    }
                }
                X64Arg::Stack(_) | X64Arg::Stack2(_) => {}
            }
        }
        emit_parallel_x64_gpr(&mut code, &mut gpr_moves, spill_base);
        emit_parallel_x64_xmm(&mut code, &mut xmm_moves, spill_base, has_ymm);
        // Stacked parameters, after the registers' moves (a stacked one's register may be the
        // source of one): from the caller's argument area, `[rbp + 16 + offset]` (past the saved
        // `rbp` and the return address), each eightbyte read whole and a narrow one cleared past
        // its width.
        let mut sysv = SysvArgs::default();
        for p in entry_params.start..entry_params.end {
            let ty = ty_at(view.tys, p);
            let words = match sysv.next(ty) {
                X64Arg::Stack(off) => [Some((at_loc(&loc_of, p), off)), None],
                X64Arg::Stack2(off) => [Some((at_loc(&loc_of, p), off)), Some((at_loc(&loc_hi, p), off + 8))],
                _ => [None, None],
            };
            for (dst, off) in words.into_iter().flatten() {
                let at = i32::try_from(16 + u64::from(off)).map_err(|_| TierError::Refused { tier: TIER, inst: None, what: "x86-64 frame overflow" })?;
                match (dst, is_fp_ty(ty)) {
                    (X64Loc::None, _) => {}
                    (X64Loc::Xmm(r), Some(double)) => x64::load_fp_disp(&mut code, double, r, RBP, at),
                    (X64Loc::XmmSpill(s), Some(double)) => {
                        x64::load_fp_disp(&mut code, double, XMM14, RBP, at);
                        x64::store_fp_disp(&mut code, double, XMM14, RSP, spill_off(spill_base, s));
                    }
                    (X64Loc::Gpr(r), None) => {
                        x64::load_disp(&mut code, 8, r, RBP, at);
                        if ty.bits(64) < 64 {
                            narrow_x64(&mut code, r, ty.bits(64));
                        }
                    }
                    (X64Loc::GprSpill(s), None) => {
                        x64::load_disp(&mut code, 8, R10, RBP, at);
                        if ty.bits(64) < 64 {
                            narrow_x64(&mut code, R10, ty.bits(64));
                        }
                        x64::store_disp(&mut code, 8, R10, RSP, spill_off(spill_base, s));
                    }
                    _ => return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(p)), what: "an x86-64 stacked parameter's location of another class" }),
                }
            }
        }
    }

    // The flags of comparing `a` with `bv` and the condition code that reads `cond` from them
    // (an `i128` greater-than is its swapped less-than).
    let emit_cmp_x64 = |buf: &mut Vec<u8, Alloc<'a>>, cond: IntCond, a: u32, bv: u32, op_ty: Ty| -> Result<Cc, TierError> {
        if op_ty == Ty::I128 {
            if matches!(cond, IntCond::Eq | IntCond::Ne) {
                // Equal when both halves are: the high halves compared only when the low ones
                // are equal, so `ZF` is the answer either way.
                half_into(buf, a, false, R10)?;
                let rb = half_reg(buf, bv, false, R11)?;
                x64::alu_rr(buf, true, 0x39, R10, rb);
                let decided = x64::jcc_rel32(buf, Cc::Ne);
                half_into(buf, a, true, R10)?;
                let rb = half_reg(buf, bv, true, R11)?;
                x64::alu_rr(buf, true, 0x39, R10, rb);
                let here = buf.len();
                patch_rel32(buf, decided, here);
                return Ok(cc_of(cond));
            }
            // `cmp lo; sbb hi` sets the flags of the 128-bit `x - y` (pass_x64/wide.rs): a
            // less-than is `x < y` as is, a greater-than `y < x`.
            let swap = matches!(cond, IntCond::Ugt | IntCond::Ule | IntCond::Sgt | IntCond::Sle);
            let (x, y) = if swap { (bv, a) } else { (a, bv) };
            half_into(buf, x, false, R10)?;
            let ry = half_reg(buf, y, false, R11)?;
            x64::alu_rr(buf, true, 0x39, R10, ry);
            half_into(buf, x, true, R10)?;
            let ry = half_reg(buf, y, true, R11)?;
            x64::alu_rr(buf, true, 0x19, R10, ry);
            return Ok(match cond {
                IntCond::Ult | IntCond::Ugt => Cc::B,
                IntCond::Uge | IntCond::Ule => Cc::Ae,
                IntCond::Slt | IntCond::Sgt => Cc::L,
                IntCond::Sge | IntCond::Sle | IntCond::Eq | IntCond::Ne => Cc::Ge,
            });
        }
        let bits = op_ty.bits(64);
        let ra = load_gpr(buf, a, R10)?;
        let signed = matches!(cond, IntCond::Slt | IntCond::Sle | IntCond::Sgt | IntCond::Sge);
        if (bits == 64 || bits == 32) && at_opt(&const_u64, to_idx(bv)) == Some(0) && matches!(cond, IntCond::Eq | IntCond::Ne) {
            x64::test_rr(buf, bits == 64, ra, ra);
        } else if (bits == 64 || bits == 32)
            && let Some(imm) = at_opt(&const_u64, to_idx(bv)).and_then(|v| i32::try_from(v.cast_signed()).ok())
        {
            x64::alu_ri(buf, bits == 64, 7, ra, imm); // cmp ra, imm32
        } else if signed && bits < 32 {
            // The operands are kept zero-extended: their signs brought up (an `i1`'s one bit is
            // its sign, so it compares as 0 or -1).
            let rb = load_gpr(buf, bv, R11)?;
            if ra != R10 {
                x64::mov_rr(buf, true, R10, ra);
            }
            if rb != R11 {
                x64::mov_rr(buf, true, R11, rb);
            }
            sext_x64(buf, R10, bits);
            sext_x64(buf, R11, bits);
            x64::alu_rr(buf, true, 0x39, R10, R11);
        } else {
            let rb = load_gpr(buf, bv, R11)?;
            x64::alu_rr(buf, bits != 32, 0x39, ra, rb);
        }
        Ok(cc_of(cond))
    };

    let emit_edge_x64 = |buf: &mut Vec<u8, Alloc<'a>>,
                         gpr_m: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>,
                         xmm_m: &mut Vec<(X64Loc, X64Loc), Alloc<'a>>,
                         cw: &mut Vec<(X64Loc, u64), Alloc<'a>>,
                         tb: u32,
                         astart: usize,
                         alen: usize|
     -> Result<(), TierError> {
        let tp = view.params(Block(tb));
        gpr_m.clear();
        xmm_m.clear();
        cw.clear();
        for k in 0..alen {
            let sv = at_u32(view.extra, astart + k);
            // An `i128` parameter takes each half (a constant's bits written after the moves).
            if ty_at(view.tys, tp.start + k) == Ty::I128 {
                for hi in [false, true] {
                    let dst = at_loc(if hi { &loc_hi } else { &loc_of }, tp.start + k);
                    match (dst, half_src(sv, hi)) {
                        (X64Loc::None, _) => {}
                        (dst, X64Half::Loc(src)) => gpr_m.push((dst, src)),
                        (dst, X64Half::Imm(c)) => cw.push((dst, c)),
                    }
                }
                continue;
            }
            let dst = at_loc(&loc_of, tp.start + k);
            if dst == X64Loc::None {
                continue;
            }
            let src = at_loc(&loc_of, to_idx(sv));
            match dst {
                X64Loc::Gpr(_) | X64Loc::GprSpill(_) => {
                    if src == X64Loc::None {
                        let cval = at_opt(&const_u64, to_idx(sv)).ok_or(TierError::Refused {
                            tier: TIER,
                            inst: Some(sv),
                            what: "missing const edge arg",
                        })?;
                        cw.push((dst, cval));
                    } else {
                        gpr_m.push((dst, src));
                    }
                }
                X64Loc::Xmm(_) | X64Loc::XmmSpill(_) | X64Loc::VecSpill(_) | X64Loc::Vec256Spill(_) | X64Loc::Vec512Spill(_) => xmm_m.push((dst, src)),
                X64Loc::None => {}
            }
        }
        emit_parallel_x64_gpr(buf, gpr_m, spill_base);
        emit_parallel_x64_xmm(buf, xmm_m, spill_base, has_ymm);
        for &(dst, val) in cw.iter() {
            match dst {
                X64Loc::Gpr(r) => x64::mov_imm64(buf, r, val),
                X64Loc::GprSpill(s) => {
                    x64::mov_imm64(buf, R10, val);
                    x64::store_disp(buf, 8, R10, RSP, spill_off(spill_base, s));
                }
                _ => {}
            }
        }
        Ok(())
    };

    // Per call that may unwind: its instruction's offset and length, and an `invoke`'s unwind
    // block (the rows are made once every block is placed).
    let mut call_rows: Vec<(u32, u32, Option<u32>), Alloc<'a>> = Vec::new_in(alloc);
    // The own data rows the code reaches, in the order first reached (pass/sites.rs
    // `place_row`), each row's index there, and each `lea`'s field with the row it reaches.
    let mut placed_rows: Vec<u32, Alloc<'a>> = Vec::new_in(alloc);
    let mut data_index: Vec<u32, Alloc<'a>> = Vec::with_capacity_in(view.datas.len(), alloc);
    data_index.resize(view.datas.len(), blaze_lir::func::NONE);
    let mut data_leas: Vec<(usize, u32), Alloc<'a>> = Vec::new_in(alloc);

    // Emit blocks in hot-first order (cold/trap blocks sunk; loop headers 16B-aligned with optimal NOPs)!
    for (order_idx, &b) in block_order.iter().enumerate() {
        let next_block = block_order.get(order_idx + 1).copied();
        if b != 0 && at_bool(&is_loop_header, b) {
            let rem = code.len() % 16;
            if rem != 0 {
                x64::emit_nops(&mut code, 16 - rem);
            }
        }
        set_at(&mut block_byte_off, b, code.len());
        // A landing block: the unwinder enters it with the exception pointer in `rax` and the
        // callee-saved registers and `rsp` as they were at the call (every value live into it
        // was live across that call, so it is in a callee-saved register or a spill slot).
        if view.block_kind(Block(u32_of(b))).is_landing() {
            let p = view.params(Block(u32_of(b))).start;
            match at_loc(&loc_of, p) {
                X64Loc::Gpr(r) if r != RAX => x64::mov_rr(&mut code, true, r, RAX),
                X64Loc::GprSpill(s) => x64::store_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s)),
                _ => {}
            }
        }
        let range = view.block(Block(u32_of(b)));
        let mut inst = range.start;
        while inst < range.end {
            if at_bool(&skip_emit, inst) {
                inst += 1;
                continue;
            }
            let op = view.op(inst);
            let ty = ty_at(view.tys, inst);
            let fp_ty = is_fp_ty(ty);
            let vec_ty = is_x64_vec_ty(ty, has_avx2, has_avx512);
            let mask_ty = is_vec_mask_ty(ty);
            let bits = if ty == Ty::NONE || fp_ty.is_some() || vec_ty.is_some() || mask_ty.is_some() { 0 } else { ty.bits(64) };
            let loc = at_loc(&loc_of, inst);
            let flags = Flags(at_u8(view.flags, inst));
            // A 64-bit product's two halves by one `mul` (`MulWide`): `rdx:rax = a * b`, `a` in
            // `rax` and `b` read where it is unless that is `rax`; each half to its value.
            match at_fusion(&fusion, inst) {
                X64Fusion::MadeBy { .. } => {
                    inst += 1;
                    continue;
                }
                X64Fusion::MulWide { lo, hi } => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (a, bv) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let in_reg = |v: u32| match half_src(v, false) {
                        X64Half::Loc(X64Loc::Gpr(r)) if r != RAX => Some(r),
                        _ => None,
                    };
                    let (a, bv) = if in_reg(bv).is_none() && in_reg(a).is_some() { (bv, a) } else { (a, bv) };
                    let src = match in_reg(bv) {
                        Some(r) => {
                            stage(&mut code, &mut gpr_moves, &[(RAX, a, false)])?;
                            r
                        }
                        None => {
                            stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RCX, bv, false)])?;
                            RCX
                        }
                    };
                    x64::mul_r64(&mut code, src);
                    gpr_moves.clear();
                    for (v, r) in [(lo, RAX), (hi, RDX)] {
                        let dst = at_loc(&loc_of, to_idx(v));
                        if dst != X64Loc::None {
                            gpr_moves.push((dst, X64Loc::Gpr(r)));
                        }
                    }
                    emit_parallel_x64_gpr(&mut code, &mut gpr_moves, spill_base);
                    inst += 1;
                    continue;
                }
                _ => {}
            }
            let has_side_effect = op.is_terminator()
                || matches!(
                    op,
                    Op::Call
                        | Op::CallIndirect
                        | Op::TargetIntrinsic
                        | Op::Load
                        | Op::Store
                        | Op::Memmove
                        | Op::Memcpy
                        | Op::Memset
                        | Op::UaddOverflow
                        | Op::SaddOverflow
                        | Op::UsubOverflow
                        | Op::SsubOverflow
                        | Op::UmulOverflow
                        | Op::SmulOverflow
                        | Op::Cmpxchg
                        | Op::AtomicLoad
                        | Op::AtomicStore
                        | Op::AtomicRmw
                        | Op::Fence
                        | Op::Trap
                        | Op::Udiv
                        | Op::Sdiv
                        | Op::Urem
                        | Op::Srem
                );
            if !has_side_effect && loc == X64Loc::None && at_loc(&loc_hi, inst) == X64Loc::None {
                inst += 1;
                continue;
            }

            // An `i128` made or read (`x64_wide_kind`): in place in `r10`/`r11`, each half read
            // and written where it is (the flags kept between the halves: `half_reg` and
            // `write_half` move without writing them); or staged into fixed registers, computed
            // there (pass_x64/wide.rs's sequences) and moved out.
            if let Some(wide) = x64_wide_kind(&view, inst) {
                let at = to_idx(at_u32(view.data, inst));
                let refuse = |what: &'static str| TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what };
                let operands = || (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                let unary = at_u32(view.data, inst);
                // A memory access's base register (`r11` when it is not in one) and offsets of
                // the two halves.
                let address = |buf: &mut Vec<u8, Alloc<'a>>, ptr: u32, off: i32| -> Result<(XReg, i32, i32), TierError> {
                    let (base, off) = match at_fusion(&fusion, inst) {
                        X64Fusion::MemRspOff { off } => (RSP, off),
                        X64Fusion::MemBaseOff { base, off, .. } => (load_gpr(buf, base, R11)?, off),
                        _ => (load_gpr(buf, ptr, R11)?, off),
                    };
                    Ok((base, off, off.checked_add(8).ok_or(refuse("an x86-64 i128 access whose high half's offset overflows"))?))
                };
                match op {
                    // Views, made where they are read (`half_src`).
                    Op::Iconst | Op::IconstWide | Op::Zext => {}
                    Op::Uninit => {
                        x64::mov_imm64(&mut code, R10, 0);
                        write_half(&mut code, inst, false, R10);
                        write_half(&mut code, inst, true, R10);
                    }
                    Op::Freeze => {
                        for hi in [false, true] {
                            let r = half_reg(&mut code, unary, hi, R10)?;
                            write_half(&mut code, inst, hi, r);
                        }
                    }
                    Op::Sext => {
                        half_into(&mut code, unary, false, R10)?;
                        sext_x64(&mut code, R10, ty_at(view.tys, to_idx(unary)).bits(64));
                        write_half(&mut code, inst, false, R10);
                        x64::shift_ri(&mut code, true, 7, R10, 63);
                        write_half(&mut code, inst, true, R10);
                    }
                    Op::Not => {
                        for hi in [false, true] {
                            half_into(&mut code, unary, hi, R10)?;
                            x64::not_r(&mut code, true, R10);
                            write_half(&mut code, inst, hi, R10);
                        }
                    }
                    Op::Neg => {
                        half_into(&mut code, unary, false, R10)?;
                        x64::neg_r(&mut code, true, R10);
                        write_half(&mut code, inst, false, R10);
                        half_into(&mut code, unary, true, R10)?;
                        x64::alu_ri(&mut code, true, 2, R10, 0); // adc r10, 0
                        x64::neg_r(&mut code, true, R10);
                        write_half(&mut code, inst, true, R10);
                    }
                    Op::Add | Op::Sub | Op::And | Op::Or | Op::Xor => {
                        let (a, bv) = operands();
                        // The high half's `adc`/`sbb` takes the low half's carry.
                        let (lo_op, hi_op) = match op {
                            Op::Add => (0x01, 0x11),
                            Op::Sub => (0x29, 0x19),
                            Op::And => (0x21, 0x21),
                            Op::Or => (0x09, 0x09),
                            _ => (0x31, 0x31),
                        };
                        for hi in [false, true] {
                            half_into(&mut code, a, hi, R10)?;
                            let rb = half_reg(&mut code, bv, hi, R11)?;
                            x64::alu_rr(&mut code, true, if hi { hi_op } else { lo_op }, R10, rb);
                            write_half(&mut code, inst, hi, R10);
                        }
                    }
                    Op::Shl | Op::Lshr | Op::Ashr if wide == X64Wide::InPlace => {
                        // By a constant (modulo 128): within the pair by `shld`/`shrd`, or a
                        // whole word moved.
                        let (a, kv) = operands();
                        let k = u8::try_from(extract_const_u128(&view, to_idx(kv)).ok_or(refuse("an x86-64 i128 shift by no constant"))? % 128)
                            .map_err(|_| refuse("an x86-64 i128 shift count"))?;
                        let lshr = op == Op::Lshr;
                        match (op, k) {
                            (_, 0) => {
                                for hi in [false, true] {
                                    let r = half_reg(&mut code, a, hi, R10)?;
                                    write_half(&mut code, inst, hi, r);
                                }
                            }
                            (Op::Shl, 1..=63) => {
                                half_into(&mut code, a, true, R10)?;
                                half_into(&mut code, a, false, R11)?;
                                x64::double_shift_ri(&mut code, true, R10, R11, k);
                                write_half(&mut code, inst, true, R10);
                                x64::shift_ri(&mut code, true, 4, R11, k);
                                write_half(&mut code, inst, false, R11);
                            }
                            (Op::Shl, _) => {
                                half_into(&mut code, a, false, R10)?;
                                if k > 64 {
                                    x64::shift_ri(&mut code, true, 4, R10, k - 64);
                                }
                                write_half(&mut code, inst, true, R10);
                                x64::mov_imm64(&mut code, R10, 0);
                                write_half(&mut code, inst, false, R10);
                            }
                            (_, 1..=63) => {
                                half_into(&mut code, a, false, R10)?;
                                half_into(&mut code, a, true, R11)?;
                                x64::double_shift_ri(&mut code, false, R10, R11, k);
                                write_half(&mut code, inst, false, R10);
                                x64::shift_ri(&mut code, true, if lshr { 5 } else { 7 }, R11, k);
                                write_half(&mut code, inst, true, R11);
                            }
                            _ => {
                                half_into(&mut code, a, true, R10)?;
                                x64::mov_rr(&mut code, true, R11, R10);
                                if lshr {
                                    x64::mov_imm64(&mut code, R11, 0);
                                } else {
                                    x64::shift_ri(&mut code, true, 7, R11, 63);
                                }
                                if k > 64 {
                                    x64::shift_ri(&mut code, true, if lshr { 5 } else { 7 }, R10, k - 64);
                                }
                                write_half(&mut code, inst, false, R10);
                                write_half(&mut code, inst, true, R11);
                            }
                        }
                    }
                    Op::Select => {
                        let (c, t, f) = (at_u32(view.extra, at), at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                        let cc = match at_fusion(&fusion, inst) {
                            X64Fusion::CmpSelect { cond, a, b: bv, op_ty } => emit_cmp_x64(&mut code, cond, a, bv, op_ty)?,
                            _ => {
                                let rc = load_gpr(&mut code, c, R10)?;
                                x64::test_rr(&mut code, false, rc, rc);
                                Cc::Ne
                            }
                        };
                        for hi in [false, true] {
                            half_into(&mut code, f, hi, R10)?;
                            let rt = half_reg(&mut code, t, hi, R11)?;
                            x64::cmovcc(&mut code, true, cc, R10, rt);
                            write_half(&mut code, inst, hi, R10);
                        }
                    }
                    Op::Load => {
                        let (base, off, off_hi) = address(&mut code, at_u32(view.extra, at), at_u32(view.extra, at + 1).cast_signed())?;
                        x64::load_disp(&mut code, 8, R10, base, off);
                        write_half(&mut code, inst, false, R10);
                        x64::load_disp(&mut code, 8, R10, base, off_hi);
                        write_half(&mut code, inst, true, R10);
                    }
                    Op::Store => {
                        let val = at_u32(view.extra, at);
                        let (base, off, off_hi) = address(&mut code, at_u32(view.extra, at + 1), at_u32(view.extra, at + 2).cast_signed())?;
                        let r = half_reg(&mut code, val, false, R10)?;
                        x64::store_disp(&mut code, 8, r, base, off);
                        let r = half_reg(&mut code, val, true, R10)?;
                        x64::store_disp(&mut code, 8, r, base, off_hi);
                    }
                    Op::Trunc => {
                        let (rd, sp) = dst_gpr(inst)?;
                        let r = half_reg(&mut code, unary, false, R10)?;
                        if rd != r {
                            x64::mov_rr(&mut code, true, rd, r);
                        }
                        narrow_x64(&mut code, rd, bits);
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                    }
                    Op::Icmp => {
                        let cond = IntCond::from_word(at_u32(view.extra, at)).ok_or(refuse("invalid x86-64 icmp cond"))?;
                        let (rd, sp) = dst_gpr(inst)?;
                        let cc = emit_cmp_x64(&mut code, cond, at_u32(view.extra, at + 1), at_u32(view.extra, at + 2), Ty::I128)?;
                        x64::setcc_zext(&mut code, cc, rd);
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                    }
                    Op::Mul => {
                        // A half known zero (a `zext` or a constant below 2^64) drops its
                        // products: both, one `mul`; one, a `mul` and an `imul`; none, three.
                        let (a, bv) = operands();
                        let narrow = |v: u32| half_src(v, true) == X64Half::Imm(0);
                        let (a, bv) = if narrow(a) && !narrow(bv) { (bv, a) } else { (a, bv) };
                        if narrow(a) {
                            let in_reg = |v: u32| match half_src(v, false) {
                                X64Half::Loc(X64Loc::Gpr(r)) if r != RAX => Some(r),
                                _ => None,
                            };
                            let (a, bv) = if in_reg(bv).is_none() && in_reg(a).is_some() { (bv, a) } else { (a, bv) };
                            let src = match in_reg(bv) {
                                Some(r) => {
                                    stage(&mut code, &mut gpr_moves, &[(RAX, a, false)])?;
                                    r
                                }
                                None => {
                                    stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RCX, bv, false)])?;
                                    RCX
                                }
                            };
                            x64::mul_r64(&mut code, src);
                        } else if narrow(bv) {
                            stage(&mut code, &mut gpr_moves, &[(R8, a, false), (R9, a, true), (RCX, bv, false)])?;
                            x64::mov_rr(&mut code, true, RAX, RCX);
                            x64::mul_r64(&mut code, R8);
                            x64::imul_rr(&mut code, true, R9, RCX);
                            x64::alu_rr(&mut code, true, 0x01, RDX, R9);
                        } else {
                            // a0·b0 whole, plus the low halves of a0·b1 and a1·b0 into the high.
                            stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (R9, a, true), (R8, bv, false), (RCX, bv, true)])?;
                            x64::mov_rr(&mut code, true, RSI, RAX);
                            x64::mul_r64(&mut code, R8);
                            x64::imul_rr(&mut code, true, RSI, RCX);
                            x64::alu_rr(&mut code, true, 0x01, RDX, RSI);
                            x64::imul_rr(&mut code, true, R9, R8);
                            x64::alu_rr(&mut code, true, 0x01, RDX, R9);
                        }
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::Shl | Op::Lshr | Op::Ashr => {
                        // By `cl` modulo 128: its low 6 bits within the pair, bit 6 a whole word.
                        let (a, kv) = operands();
                        stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RDX, a, true), (RCX, kv, false)])?;
                        match op {
                            Op::Shl => {
                                x64::double_shift_cl(&mut code, true, RDX, RAX);
                                x64::shift_cl(&mut code, true, 4, RAX);
                            }
                            Op::Lshr => {
                                x64::double_shift_cl(&mut code, false, RAX, RDX);
                                x64::shift_cl(&mut code, true, 5, RDX);
                            }
                            _ => {
                                x64::double_shift_cl(&mut code, false, RAX, RDX);
                                x64::shift_cl(&mut code, true, 7, RDX);
                            }
                        }
                        x64::test_cl_imm8(&mut code, 64);
                        let done = x64::jcc_rel32(&mut code, Cc::E);
                        match op {
                            Op::Shl => {
                                x64::mov_rr(&mut code, true, RDX, RAX);
                                x64::mov_imm64(&mut code, RAX, 0);
                            }
                            Op::Lshr => {
                                x64::mov_rr(&mut code, true, RAX, RDX);
                                x64::mov_imm64(&mut code, RDX, 0);
                            }
                            _ => {
                                x64::mov_rr(&mut code, true, RAX, RDX);
                                x64::shift_ri(&mut code, true, 7, RDX, 63);
                            }
                        }
                        let here = code.len();
                        patch_rel32(&mut code, done, here);
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::Rotl | Op::Rotr => {
                        // Bit 6 of the count swaps the words; its low 6 bits turn the pair by
                        // two `shld`s (`shrd`s), each filled from the other word as it was.
                        let (a, kv) = operands();
                        stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RDX, a, true), (RCX, kv, false)])?;
                        x64::test_cl_imm8(&mut code, 64);
                        let no_swap = x64::jcc_rel32(&mut code, Cc::E);
                        x64::mov_rr(&mut code, true, R8, RAX);
                        x64::mov_rr(&mut code, true, RAX, RDX);
                        x64::mov_rr(&mut code, true, RDX, R8);
                        let here = code.len();
                        patch_rel32(&mut code, no_swap, here);
                        let left = op == Op::Rotl;
                        x64::mov_rr(&mut code, true, R8, RAX);
                        x64::double_shift_cl(&mut code, left, RAX, RDX);
                        x64::double_shift_cl(&mut code, left, RDX, R8);
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::Umin | Op::Umax | Op::Smin | Op::Smax => {
                        // The flags of `a - b`, then `b` taken where it is the answer.
                        let (a, bv) = operands();
                        stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RDX, a, true), (R8, bv, false), (R9, bv, true)])?;
                        x64::alu_rr(&mut code, true, 0x39, RAX, R8);
                        x64::mov_rr(&mut code, true, RCX, RDX);
                        x64::alu_rr(&mut code, true, 0x19, RCX, R9);
                        let take_b = match op {
                            Op::Umin => Cc::Ae,
                            Op::Umax => Cc::B,
                            Op::Smin => Cc::Ge,
                            _ => Cc::L,
                        };
                        x64::cmovcc(&mut code, true, take_b, RAX, R8);
                        x64::cmovcc(&mut code, true, take_b, RDX, R9);
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::UaddSat | Op::SaddSat | Op::UsubSat | Op::SsubSat => {
                        let (a, bv) = operands();
                        stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RDX, a, true), (R8, bv, false), (R9, bv, true)])?;
                        let add = matches!(op, Op::UaddSat | Op::SaddSat);
                        x64::alu_rr(&mut code, true, if add { 0x01 } else { 0x29 }, RAX, R8);
                        x64::alu_rr(&mut code, true, if add { 0x11 } else { 0x19 }, RDX, R9);
                        if matches!(op, Op::UaddSat | Op::UsubSat) {
                            let ok = x64::jcc_rel32(&mut code, Cc::Ae);
                            let bound = if add { u64::MAX } else { 0 };
                            x64::mov_imm64(&mut code, RAX, bound);
                            x64::mov_imm64(&mut code, RDX, bound);
                            let here = code.len();
                            patch_rel32(&mut code, ok, here);
                        } else {
                            // MAX when the wrapped result reads negative, MIN when positive.
                            let ok = x64::jcc_rel32(&mut code, Cc::No);
                            x64::shift_ri(&mut code, true, 7, RDX, 63);
                            x64::mov_rr(&mut code, true, RAX, RDX);
                            x64::mov_imm64(&mut code, RCX, 1 << 63);
                            x64::alu_rr(&mut code, true, 0x31, RDX, RCX);
                            let here = code.len();
                            patch_rel32(&mut code, ok, here);
                        }
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap | Op::Bitrev => {
                        stage(&mut code, &mut gpr_moves, &[(RSI, unary, false), (RDI, unary, true)])?;
                        match op {
                            Op::Clz | Op::Ctz => {
                                // The count of the word that decides, plus 64 when it is the
                                // second.
                                let (first, second) = if op == Op::Clz { (RDI, RSI) } else { (RSI, RDI) };
                                x64::mov_rr(&mut code, true, RAX, first);
                                x64::test_rr(&mut code, true, RAX, RAX);
                                let in_second = x64::jcc_rel32(&mut code, Cc::E);
                                x64_count64(&mut code, op, RAX, counts);
                                let done = x64::jmp_rel32(&mut code);
                                let here = code.len();
                                patch_rel32(&mut code, in_second, here);
                                x64::mov_rr(&mut code, true, RAX, second);
                                x64_count64(&mut code, op, RAX, counts);
                                x64::alu_ri(&mut code, true, 0, RAX, 64);
                                let here = code.len();
                                patch_rel32(&mut code, done, here);
                                x64::mov_imm64(&mut code, RDX, 0);
                            }
                            Op::Popcnt => {
                                x64::mov_rr(&mut code, true, RAX, RSI);
                                x64_count64(&mut code, op, RAX, counts);
                                x64::mov_rr(&mut code, true, RCX, RAX);
                                x64::mov_rr(&mut code, true, RAX, RDI);
                                x64_count64(&mut code, op, RAX, counts);
                                x64::alu_rr(&mut code, true, 0x01, RAX, RCX);
                                x64::mov_imm64(&mut code, RDX, 0);
                            }
                            _ => {
                                // The words swapped, each reversed.
                                x64::mov_rr(&mut code, true, RAX, RDI);
                                x64::mov_rr(&mut code, true, RDX, RSI);
                                for r in [RAX, RDX] {
                                    x64::bswap(&mut code, true, r);
                                    if op == Op::Bitrev {
                                        x64_bitrev_in_bytes(&mut code, r);
                                    }
                                }
                            }
                        }
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    _ if is_x64_overflow_op(op) => {
                        // The pair: the wrapped value in `rax:rdx`, the flag in `rcx`
                        // (`x64_pair_member`), then to its `project`s.
                        let (a, bv) = operands();
                        match op {
                            Op::UmulOverflow | Op::SmulOverflow => {
                                stage(&mut code, &mut gpr_moves, &[(R8, a, false), (R9, a, true), (RSI, bv, false), (RDI, bv, true)])?;
                                x64::mov_rr(&mut code, true, R10, RSI);
                                x64::mov_rr(&mut code, true, R11, RDI);
                                let signed = op == Op::SmulOverflow;
                                if signed {
                                    // The magnitudes' product, its sign (that of `a ^ b`) kept in
                                    // `rdi` and put back at the end.
                                    x64::mov_rr(&mut code, true, RDI, R9);
                                    x64::alu_rr(&mut code, true, 0x31, RDI, R11);
                                    x64_magnitude(&mut code, R8, R9);
                                    x64_magnitude(&mut code, R10, R11);
                                }
                                x64_umul_wide(&mut code);
                                if signed {
                                    // Past the signed range unless the magnitude is below
                                    // 2^127, or exactly 2^127 with a negative sign.
                                    x64::test_rr(&mut code, true, RDX, RDX);
                                    let below = x64::jcc_rel32(&mut code, Cc::Ge);
                                    x64::test_rr(&mut code, true, RDI, RDI);
                                    let flagged = x64::jcc_rel32(&mut code, Cc::Ge);
                                    x64::test_rr(&mut code, true, RAX, RAX);
                                    let flagged_lo = x64::jcc_rel32(&mut code, Cc::Ne);
                                    x64::mov_imm64(&mut code, R8, 1 << 63);
                                    x64::alu_rr(&mut code, true, 0x39, RDX, R8);
                                    let exact_min = x64::jcc_rel32(&mut code, Cc::E);
                                    let here = code.len();
                                    patch_rel32(&mut code, flagged, here);
                                    patch_rel32(&mut code, flagged_lo, here);
                                    x64::mov_imm64(&mut code, RCX, 1);
                                    let here = code.len();
                                    patch_rel32(&mut code, exact_min, here);
                                    patch_rel32(&mut code, below, here);
                                    x64::test_rr(&mut code, true, RDI, RDI);
                                    let positive = x64::jcc_rel32(&mut code, Cc::Ge);
                                    x64_neg128(&mut code, RAX, RDX);
                                    let here = code.len();
                                    patch_rel32(&mut code, positive, here);
                                }
                            }
                            _ => {
                                stage(&mut code, &mut gpr_moves, &[(RAX, a, false), (RDX, a, true), (R8, bv, false), (R9, bv, true)])?;
                                let add = matches!(op, Op::UaddOverflow | Op::SaddOverflow);
                                x64::alu_rr(&mut code, true, if add { 0x01 } else { 0x29 }, RAX, R8);
                                x64::alu_rr(&mut code, true, if add { 0x11 } else { 0x19 }, RDX, R9);
                                let unsigned = matches!(op, Op::UaddOverflow | Op::UsubOverflow);
                                x64::setcc_zext(&mut code, if unsigned { Cc::B } else { Cc::O }, RCX);
                            }
                        }
                        write_pair(&mut code, &mut gpr_moves, &mut xmm_moves, inst)?;
                    }
                    Op::Udiv | Op::Sdiv | Op::Urem | Op::Srem => {
                        // compiler_builtins' routine (System V: the dividend in `rdi:rsi`, the
                        // divisor in `rdx:rcx`, the result in `rax:rdx`), after the traps LIR
                        // asks: a zero divisor, and `MIN / -1` (`srem` of it is 0, which the
                        // routine gives).
                        let (a, bv) = operands();
                        stage(&mut code, &mut gpr_moves, &[(RDI, a, false), (RSI, a, true), (RDX, bv, false), (RCX, bv, true)])?;
                        x64::mov_rr(&mut code, true, RAX, RDX);
                        x64::alu_rr(&mut code, true, 0x09, RAX, RCX);
                        let nonzero = x64::jcc_rel32(&mut code, Cc::Ne);
                        code.extend_from_slice(&blaze_code::x64::trap(blaze_code::trap::DIV_ZERO));
                        let here = code.len();
                        patch_rel32(&mut code, nonzero, here);
                        if op == Op::Sdiv {
                            // `-1` is both words all ones; `MIN` a low word of 0 and a high of
                            // 1 << 63.
                            x64::mov_rr(&mut code, true, RAX, RDX);
                            x64::alu_rr(&mut code, true, 0x21, RAX, RCX);
                            x64::alu_ri(&mut code, true, 7, RAX, -1);
                            let not_minus_one = x64::jcc_rel32(&mut code, Cc::Ne);
                            x64::mov_imm64(&mut code, RAX, 1 << 63);
                            x64::alu_rr(&mut code, true, 0x31, RAX, RSI);
                            x64::alu_rr(&mut code, true, 0x09, RAX, RDI);
                            let not_min = x64::jcc_rel32(&mut code, Cc::Ne);
                            code.extend_from_slice(&blaze_code::x64::trap(blaze_code::trap::DIV_OVERFLOW));
                            let here = code.len();
                            patch_rel32(&mut code, not_min, here);
                            patch_rel32(&mut code, not_minus_one, here);
                        }
                        let routine = match op {
                            Op::Udiv => crate::Routine::Udivti3,
                            Op::Urem => crate::Routine::Umodti3,
                            Op::Sdiv => crate::Routine::Divti3,
                            _ => crate::Routine::Modti3,
                        };
                        // The routine never unwinds: no row (pass_x64.rs `call_routine`).
                        let _ = call_x64_c_routine(&mut code, &mut out, call_mode, routine.symbol());
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::FptoSi | Op::FptoUi => {
                        // compiler_builtins' `__fix*ti` (the float in `xmm0`, the result in
                        // `rax:rdx`).
                        // `NaN` and every value out of range decided here, as LIR's saturating
                        // conversion says (the system's routines leave them undefined:
                        // pass_x64/float.rs `float_to_wide`).
                        let double = is_fp_ty(ty_at(view.tys, to_idx(unary))).ok_or(refuse(x64_wide_refusal(op)))?;
                        let vs = load_xmm(&mut code, unary, double, XMM14)?;
                        if vs != 0 {
                            x64::movfp_rr(&mut code, double, 0, vs);
                        }
                        let bits = |d: u64, s: u64| if double { d } else { s };
                        let (two_127, two_128) = (bits((1023 + 127) << 52, (127 + 127) << 23), bits((1023 + 128) << 52, 0xff << 23));
                        let (neg_two_127, neg_one) = (bits(1 << 63 | two_127, 1 << 31 | two_127), bits(1 << 63 | 1023 << 52, 1 << 31 | 127 << 23));
                        // When `cc` holds after `ucomis xmm0, bound`: `rax:rdx = lo:hi`, to the end.
                        let mut done = [0usize; 3];
                        let mut n = 0;
                        let mut when = |code: &mut Vec<u8, Alloc<'a>>, bound: Option<u64>, cc: Cc, lo: u64, hi: u64| {
                            match bound {
                                Some(b) => {
                                    x64::mov_imm64(code, RAX, b);
                                    x64::mov_gpr_to_xmm(code, double, 1, RAX);
                                    x64::ucomis(code, double, 0, 1);
                                }
                                None => x64::ucomis(code, double, 0, 0),
                            }
                            let over = x64::jcc_rel32(code, cc.invert());
                            x64::mov_imm64(code, RAX, lo);
                            x64::mov_imm64(code, RDX, hi);
                            done[n] = x64::jmp_rel32(code);
                            n += 1;
                            let here = code.len();
                            patch_rel32(code, over, here);
                        };
                        if op == Op::FptoSi {
                            when(&mut code, None, Cc::P, 0, 0);
                            when(&mut code, Some(two_127), Cc::Ae, u64::MAX, u64::MAX >> 1);
                            when(&mut code, Some(neg_two_127), Cc::B, 0, 1 << 63);
                        } else {
                            // `be` holds when unordered: `NaN` and `x <= -1` are 0.
                            when(&mut code, Some(neg_one), Cc::Be, 0, 0);
                            when(&mut code, Some(two_128), Cc::Ae, u64::MAX, u64::MAX);
                        }
                        let routine = match (op == Op::FptoSi, double) {
                            (true, true) => crate::Routine::Fixdfti,
                            (false, true) => crate::Routine::Fixunsdfti,
                            (true, false) => crate::Routine::Fixsfti,
                            (false, false) => crate::Routine::Fixunssfti,
                        };
                        let _ = call_x64_c_routine(&mut code, &mut out, call_mode, routine.symbol());
                        let here = code.len();
                        for &at in done.iter().take(n) {
                            patch_rel32(&mut code, at, here);
                        }
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    }
                    Op::SitoFp | Op::UitoFp => {
                        // compiler_builtins' `__float*ti*` (the integer in `rdi:rsi`, the float
                        // in `xmm0`).
                        let double = fp_ty.ok_or(refuse(x64_wide_refusal(op)))?;
                        stage(&mut code, &mut gpr_moves, &[(RDI, unary, false), (RSI, unary, true)])?;
                        let routine = match (op == Op::SitoFp, double) {
                            (true, true) => crate::Routine::Floattidf,
                            (false, true) => crate::Routine::Floatuntidf,
                            (true, false) => crate::Routine::Floattisf,
                            (false, false) => crate::Routine::Floatuntisf,
                        };
                        let _ = call_x64_c_routine(&mut code, &mut out, call_mode, routine.symbol());
                        match loc {
                            X64Loc::Xmm(d) if d != 0 => x64::movfp_rr(&mut code, double, d, 0),
                            X64Loc::XmmSpill(s) => x64::store_fp_disp(&mut code, double, 0, RSP, spill_off(spill_base, s)),
                            _ => {}
                        }
                    }
                    _ => return Err(refuse(x64_wide_refusal(op))),
                }
                inst += 1;
                continue;
            }

            // 128-bit SSE2 & 256-bit AVX2 vector lane-mask comparison (`Icmp` -> `<lanes x i1>`).
            if mask_ty.is_some() && op == Op::Icmp {
                let at = to_idx(at_u32(view.data, inst));
                let cond = IntCond::from_word(at_u32(view.extra, at)).ok_or(TierError::Refused {
                    tier: TIER,
                    inst: Some(u32_of(inst)),
                    what: "invalid x86-64 vec icmp cond",
                })?;
                let a_v = at_u32(view.extra, at + 1);
                let b_v = at_u32(view.extra, at + 2);
                let (vsize, _, vw) = is_x64_vec_ty(ty_at(view.tys, to_idx(a_v)), has_avx2, has_avx512).ok_or(
                    TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 mask icmp" },
                )?;
                let l256 = vw == VecW::W256;
                let (vd, sp) = dst_vec(inst)?;
                let mut va = load_vec(&mut code, a_v, XMM14)?;
                let mut vb = load_vec(&mut code, b_v, XMM15)?;
                let unsigned = matches!(cond, IntCond::Ult | IntCond::Ule | IntCond::Ugt | IntCond::Uge);
                if unsigned {
                    // Bias both operands by sign bit (`1 << (elem_bits - 1)`) so signed `pcmpgt` gives exact unsigned order!
                    let sign_bit = 1u64 << ((8u32 << vsize) - 1);
                    x64::mov_imm64(&mut code, R10, sign_bit);
                    if has_avx2 {
                        x64::mov_gpr_to_xmm(&mut code, vsize == 3, XMM14, R10);
                        x64::avx2_vpbroadcast(&mut code, l256, vsize, XMM14, XMM14);
                        if va == XMM14 {
                            // `a_v` was spilled into XMM14: reload into XMM15 first.
                            let va2 = load_vec(&mut code, a_v, XMM15)?;
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, va2, XMM14);
                            let vb2 = load_vec(&mut code, b_v, XMM15)?;
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, XMM15, vb2, XMM14);
                            va = vd;
                            vb = XMM15;
                        } else if vb == XMM14 {
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, va, XMM14);
                            let vb2 = load_vec(&mut code, b_v, XMM15)?;
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, XMM15, vb2, XMM14);
                            va = vd;
                            vb = XMM15;
                        } else {
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, va, XMM14);
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, XMM15, vb, XMM14);
                            va = vd;
                            vb = XMM15;
                        }
                    } else {
                        // Baseline SSE2 sign-bit splat into XMM15 (only `vsize < 3` allowed in check_x64_subset).
                        let mask32 = match vsize {
                            0 => 0x8080_8080u64,
                            1 => 0x8000_8000u64,
                            _ => 0x8000_0000u64,
                        };
                        x64::mov_imm64(&mut code, R10, mask32);
                        x64::mov_gpr_to_xmm(&mut code, false, XMM15, R10);
                        x64::pshufd(&mut code, XMM15, XMM15, 0x00);
                        if va != XMM14 {
                            x64::movdqa_rr(&mut code, XMM14, va);
                        }
                        x64::vec_int_bin(&mut code, 0xef, XMM14, XMM15);
                        if vb != vd {
                            x64::movdqa_rr(&mut code, vd, vb);
                        }
                        x64::vec_int_bin(&mut code, 0xef, vd, XMM15);
                        va = XMM14;
                        vb = vd;
                    }
                }
                let (is_eq, swap, invert) = match cond {
                    IntCond::Eq => (true, false, false),
                    IntCond::Ne => (true, false, true),
                    IntCond::Sgt | IntCond::Ugt => (false, false, false),
                    IntCond::Slt | IntCond::Ult => (false, true, false),
                    IntCond::Sle | IntCond::Ule => (false, false, true), // !(a > b)
                    IntCond::Sge | IntCond::Uge => (false, true, true),  // !(b > a)
                };
                let (lhs, rhs) = if swap { (vb, va) } else { (va, vb) };
                if has_avx2 {
                    if vsize == 3 {
                        x64::avx_vec_int_0f38(&mut code, l256, if is_eq { 0x29 } else { 0x37 }, vd, lhs, rhs);
                    } else {
                        let opc = if is_eq {
                            match vsize {
                                0 => 0x74,
                                1 => 0x75,
                                _ => 0x76,
                            }
                        } else {
                            match vsize {
                                0 => 0x64,
                                1 => 0x65,
                                _ => 0x66,
                            }
                        };
                        x64::avx_vec_int_bin_w(&mut code, l256, opc, vd, lhs, rhs);
                    }
                    if invert {
                        x64::avx_vec_int_bin_w(&mut code, l256, 0x76, XMM15, XMM15, XMM15); // all ones
                        x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, vd, XMM15);
                    }
                } else {
                    let opc = if is_eq {
                        match vsize {
                            0 => 0x74,
                            1 => 0x75,
                            _ => 0x76,
                        }
                    } else {
                        match vsize {
                            0 => 0x64,
                            1 => 0x65,
                            _ => 0x66,
                        }
                    };
                    if vd == rhs && vd != lhs {
                        x64::movdqa_rr(&mut code, XMM15, rhs);
                        x64::movdqa_rr(&mut code, vd, lhs);
                        x64::vec_int_bin(&mut code, opc, vd, XMM15);
                    } else {
                        if vd != lhs {
                            x64::movdqa_rr(&mut code, vd, lhs);
                        }
                        x64::vec_int_bin(&mut code, opc, vd, rhs);
                    }
                    if invert {
                        x64::vec_int_bin(&mut code, 0x76, XMM15, XMM15);
                        x64::vec_int_bin(&mut code, 0xef, vd, XMM15);
                    }
                }
                store_vec_spill(&mut code, vd, sp);
                inst += 1;
                continue;
            }

            // 128-bit SSE2, 256-bit AVX2 (`ymm`), and 512-bit AVX-512 (`zmm`, 256B/iter!) vector fast path!
            if let Some((vsize, vfp, vw)) = vec_ty {
                let l256 = vw == VecW::W256;
                let l512 = vw == VecW::W512;
                match op {
                    Op::Param => {}
                    Op::Uninit => {
                        let (vd, sp) = dst_vec(inst)?;
                        if l512 {
                            x64::avx512_int_bin(&mut code, false, 0xef, vd, vd, vd);
                        } else if has_avx2 {
                            x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, vd, vd);
                        } else {
                            x64::vec_int_bin(&mut code, 0xef, vd, vd);
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Freeze => {
                        let (vd, sp) = dst_vec(inst)?;
                        let vs = load_vec(&mut code, at_u32(view.data, inst), XMM14)?;
                        if vd != vs {
                            if l512 {
                                x64::avx512_int_bin(&mut code, false, 0xeb, vd, vs, vs);
                            } else if has_avx2 {
                                x64::vmovdqa_rr(&mut code, l256, vd, vs);
                            } else {
                                x64::movdqa_rr(&mut code, vd, vs);
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Splat => {
                        let (vd, sp) = dst_vec(inst)?;
                        let src_v = at_u32(view.data, inst);
                        if !vfp && at_opt(&const_u64, to_idx(src_v)) == Some(0) {
                            if l512 {
                                x64::avx512_int_bin(&mut code, false, 0xef, vd, vd, vd);
                            } else if has_avx2 {
                                x64::avx_vec_int_bin_w(&mut code, l256, 0xef, vd, vd, vd);
                            } else {
                                x64::vec_int_bin(&mut code, 0xef, vd, vd);
                            }
                        } else if has_avx2 {
                            if vfp {
                                let vs = load_xmm(&mut code, src_v, vsize == 3, XMM14)?;
                                x64::avx2_vpbroadcast(&mut code, l256, vsize, vd, vs);
                            } else {
                                let rs = load_gpr(&mut code, src_v, R10)?;
                                x64::mov_gpr_to_xmm(&mut code, vsize == 3, vd, rs);
                                x64::avx2_vpbroadcast(&mut code, l256, vsize, vd, vd);
                            }
                        } else if vfp {
                            let vs = load_xmm(&mut code, src_v, vsize == 3, XMM14)?;
                            if vd != vs {
                                x64::movdqa_rr(&mut code, vd, vs);
                            }
                            if vsize == 3 {
                                x64::punpcklqdq(&mut code, vd, vd);
                            } else {
                                x64::pshufd(&mut code, vd, vd, 0x00);
                            }
                        } else {
                            let rs = load_gpr(&mut code, src_v, R10)?;
                            if vsize == 3 {
                                x64::mov_gpr_to_xmm(&mut code, true, vd, rs);
                                x64::punpcklqdq(&mut code, vd, vd);
                            } else if vsize == 2 {
                                x64::mov_gpr_to_xmm(&mut code, false, vd, rs);
                                x64::pshufd(&mut code, vd, vd, 0x00);
                            } else if vsize == 1 {
                                x64::movzx_w(&mut code, R10, rs);
                                x64::mov_rr(&mut code, false, R11, R10);
                                x64::shift_ri(&mut code, false, 4, R11, 16);
                                x64::alu_rr(&mut code, false, 0x09, R10, R11);
                                x64::mov_gpr_to_xmm(&mut code, false, vd, R10);
                                x64::pshufd(&mut code, vd, vd, 0x00);
                            } else {
                                x64::movzx_b(&mut code, R10, rs);
                                x64::imul_rri(&mut code, false, R10, R10, 0x0101_0101i32);
                                x64::mov_gpr_to_xmm(&mut code, false, vd, R10);
                                x64::pshufd(&mut code, vd, vd, 0x00);
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Load => {
                        let (vd, sp) = dst_vec(inst)?;
                        let emit_vld = |buf: &mut Vec<u8, Alloc<'a>>, base: XReg, off: i32| {
                            if l512 {
                                x64::avx512_vmovdqu64_load(buf, vd, base, off);
                            } else if has_avx2 {
                                x64::vmovdqu_load(buf, l256, vd, base, off);
                            } else {
                                x64::movdqu_load(buf, vd, base, off);
                            }
                        };
                        match at_fusion(&fusion, inst) {
                            X64Fusion::MemRspOff { off } => emit_vld(&mut code, RSP, off),
                            X64Fusion::MemBaseOff { base, off, .. } => {
                                let rb = load_gpr(&mut code, base, R11)?;
                                emit_vld(&mut code, rb, off);
                            }
                            _ => {
                                let at = to_idx(at_u32(view.data, inst));
                                let rb = load_gpr(&mut code, at_u32(view.extra, at), R11)?;
                                let off = at_u32(view.extra, at + 1).cast_signed();
                                emit_vld(&mut code, rb, off);
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Add | Op::Sub | Op::Mul | Op::And | Op::Or | Op::Xor => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (vd, sp) = dst_vec(inst)?;
                        let va = load_vec(&mut code, at_u32(view.extra, at), XMM14)?;
                        let vb = load_vec(&mut code, at_u32(view.extra, at + 1), XMM15)?;
                        if op == Op::Mul && vsize == 2 {
                            x64::avx_vec_int_0f38(&mut code, l256, 0x40, vd, va, vb); // vpmulld
                        } else {
                            let opc = match op {
                                Op::Add => match vsize {
                                    0 => 0xfc,
                                    1 => 0xfd,
                                    2 => 0xfe,
                                    _ => 0xd4,
                                },
                                Op::Sub => match vsize {
                                    0 => 0xf8,
                                    1 => 0xf9,
                                    2 => 0xfa,
                                    _ => 0xfb,
                                },
                                Op::Mul => 0xd5, // pmullw
                                Op::And => 0xdb,
                                Op::Or => 0xeb,
                                Op::Xor => 0xef,
                                _ => {
                                    return Err(TierError::Refused {
                                        tier: TIER,
                                        inst: Some(u32_of(inst)),
                                        what: "unsupported x86-64 vector int op",
                                    });
                                }
                            };
                            if l512 {
                                let w64 = matches!(op, Op::Add | Op::Sub) && vsize == 3;
                                x64::avx512_int_bin(&mut code, w64, opc, vd, va, vb);
                            } else if has_avx2 {
                                x64::avx_vec_int_bin_w(&mut code, l256, opc, vd, va, vb);
                            } else if vd == vb && vd != va {
                                x64::movdqa_rr(&mut code, XMM15, vb);
                                x64::movdqa_rr(&mut code, vd, va);
                                x64::vec_int_bin(&mut code, opc, vd, XMM15);
                            } else {
                                if vd != va {
                                    x64::movdqa_rr(&mut code, vd, va);
                                }
                                x64::vec_int_bin(&mut code, opc, vd, vb);
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Smin | Op::Smax | Op::Umin | Op::Umax => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (vd, sp) = dst_vec(inst)?;
                        let va = load_vec(&mut code, at_u32(view.extra, at), XMM14)?;
                        let vb = load_vec(&mut code, at_u32(view.extra, at + 1), XMM15)?;
                        match (op, vsize) {
                            (Op::Smin, 2) => x64::vpminsd(&mut code, l256, vd, va, vb),
                            (Op::Smax, 2) => x64::vpmaxsd(&mut code, l256, vd, va, vb),
                            (Op::Umin, 2) => x64::vpminud(&mut code, l256, vd, va, vb),
                            (Op::Umax, 2) => x64::vpmaxud(&mut code, l256, vd, va, vb),
                            (Op::Smin, 0) => x64::avx_vec_int_0f38(&mut code, l256, 0x38, vd, va, vb),
                            (Op::Smax, 0) => x64::avx_vec_int_0f38(&mut code, l256, 0x3c, vd, va, vb),
                            (Op::Umin, 0) => x64::avx_vec_int_bin_w(&mut code, l256, 0xda, vd, va, vb),
                            (Op::Umax, 0) => x64::avx_vec_int_bin_w(&mut code, l256, 0xde, vd, va, vb),
                            (Op::Smin, 1) => x64::avx_vec_int_bin_w(&mut code, l256, 0xea, vd, va, vb),
                            (Op::Smax, 1) => x64::avx_vec_int_bin_w(&mut code, l256, 0xee, vd, va, vb),
                            (Op::Umin, 1) => x64::avx_vec_int_0f38(&mut code, l256, 0x3a, vd, va, vb),
                            (Op::Umax, 1) => x64::avx_vec_int_0f38(&mut code, l256, 0x3e, vd, va, vb),
                            _ => {
                                return Err(TierError::Refused {
                                    tier: TIER,
                                    inst: Some(u32_of(inst)),
                                    what: "unsupported x86-64 vector min/max width",
                                });
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Select => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (cv, tv, fv) = (at_u32(view.extra, at), at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                        let (vd, sp) = dst_vec(inst)?;
                        let fvi = to_idx(fv);
                        let is_zero_splat = view.op(fvi) == Op::Splat
                            && at_opt(&const_u64, to_idx(at_u32(view.data, fvi))) == Some(0);
                        if is_zero_splat {
                            let vm = load_vec(&mut code, cv, XMM14)?;
                            let vt = load_vec(&mut code, tv, XMM15)?;
                            if has_avx2 {
                                x64::avx_vec_int_bin_w(&mut code, l256, 0xdb, vd, vt, vm); // vpand
                            } else if vd == vm && vd != vt {
                                x64::vec_int_bin(&mut code, 0xdb, vd, vt);
                            } else {
                                if vd != vt {
                                    x64::movdqa_rr(&mut code, vd, vt);
                                }
                                x64::vec_int_bin(&mut code, 0xdb, vd, vm);
                            }
                        } else if has_avx2 {
                            let vm = load_vec(&mut code, cv, XMM14)?;
                            let vt = load_vec(&mut code, tv, XMM15)?;
                            let vf = match at_loc(&loc_of, fvi) {
                                X64Loc::Xmm(r) => r,
                                _ => {
                                    let dst_f = if vd != vm && vd != vt { vd } else { XMM14 };
                                    load_vec(&mut code, fv, dst_f)?
                                }
                            };
                            x64::avx2_vpblendvb(&mut code, l256, vd, vf, vt, vm);
                        } else {
                            let vm = load_vec(&mut code, cv, XMM14)?;
                            let vt = load_vec(&mut code, tv, XMM15)?;
                            let vf = match at_loc(&loc_of, fvi) {
                                X64Loc::Xmm(r) => r,
                                _ => load_vec(&mut code, fv, vd)?,
                            };
                            x64::movdqa_rr(&mut code, XMM14, vm);
                            x64::vec_int_bin(&mut code, 0xdf, XMM14, vf); // pandn XMM14 = (~mask) & vf
                            x64::movdqa_rr(&mut code, XMM15, vt);
                            x64::vec_int_bin(&mut code, 0xdb, XMM15, vm); // pand XMM15 = vt & mask
                            x64::movdqa_rr(&mut code, vd, XMM15);
                            x64::vec_int_bin(&mut code, 0xeb, vd, XMM14); // por
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::Fadd | Op::Fsub | Op::Fmul | Op::Fma | Op::Fmuladd => {
                        let at = to_idx(at_u32(view.data, inst));
                        let (vd, sp) = dst_vec(inst)?;
                        let double = vsize == 3;
                        let fma_ops = match (op, at_fusion(&fusion, inst)) {
                            (Op::Fma | Op::Fmuladd, _) if has_fma => {
                                Some((at_u32(view.extra, at), at_u32(view.extra, at + 1), at_u32(view.extra, at + 2)))
                            }
                            (Op::Fadd, X64Fusion::Fma { a, b, acc }) => Some((a, b, acc)),
                            _ => None,
                        };
                        if let Some((a_v, b_v, c_v)) = fma_ops {
                            let emit_vfmadd231 = |buf: &mut Vec<u8, Alloc<'a>>, dst: XReg, s1: XReg, s2: XReg| {
                                match (l256, double) {
                                    (false, false) => x64::vfmadd231ps_xmm(buf, dst, s1, s2),
                                    (false, true) => x64::vfmadd231pd_xmm(buf, dst, s1, s2),
                                    (true, false) => x64::vfmadd231ps_ymm(buf, dst, s1, s2),
                                    (true, true) => x64::vfmadd231pd_ymm(buf, dst, s1, s2),
                                }
                            };
                            let loc_a = at_loc(&loc_of, to_idx(a_v));
                            let loc_b = at_loc(&loc_of, to_idx(b_v));
                            let loc_c = at_loc(&loc_of, to_idx(c_v));
                            let b_spill = match loc_b {
                                X64Loc::VecSpill(sb) | X64Loc::Vec256Spill(sb) => Some(sb),
                                _ => None,
                            };
                            if let (Some(sb), true) = (b_spill, sp.is_some() && !matches!(loc_a, X64Loc::Xmm(_)) && !matches!(loc_c, X64Loc::Xmm(_))) {
                                let vc = load_vec(&mut code, c_v, XMM14)?;
                                if vc != vd {
                                    x64::vmovdqa_rr(&mut code, l256, vd, vc);
                                }
                                let va = load_vec(&mut code, a_v, XMM15)?;
                                x64::fma3_vfmadd231_mem_w(&mut code, l256, double, true, vd, va, RSP, spill_off(spill_base, sb));
                            } else {
                                let va = load_vec(&mut code, a_v, XMM14)?;
                                let vb = load_vec(&mut code, b_v, XMM15)?;
                                let vc = match loc_c {
                                    X64Loc::Xmm(r) => r,
                                    _ => {
                                        let dst_c = if vd != va && vd != vb { vd } else if va != XMM14 && vb != XMM14 { XMM14 } else { XMM15 };
                                        load_vec(&mut code, c_v, dst_c)?
                                    }
                                };
                                if vd == vc {
                                    emit_vfmadd231(&mut code, vd, va, vb);
                                } else if vd == va {
                                    x64::fma3_vfmadd213_w(&mut code, l256, double, true, vd, vb, vc);
                                } else if vd == vb {
                                    x64::fma3_vfmadd213_w(&mut code, l256, double, true, vd, va, vc);
                                } else {
                                    if has_avx2 {
                                        x64::vmovdqa_rr(&mut code, l256, vd, vc);
                                    } else {
                                        x64::movdqa_rr(&mut code, vd, vc);
                                    }
                                    emit_vfmadd231(&mut code, vd, va, vb);
                                }
                            }
                        } else if op == Op::Fmuladd {
                            let va = load_vec(&mut code, at_u32(view.extra, at), XMM14)?;
                            let vb = load_vec(&mut code, at_u32(view.extra, at + 1), XMM15)?;
                            let c_v = at_u32(view.extra, at + 2);
                            if has_avx2 {
                                x64::avx_vec_fp_bin_w(&mut code, l256, double, 0x59, XMM14, va, vb);
                                let vc = load_vec(&mut code, c_v, XMM15)?;
                                x64::avx_vec_fp_bin_w(&mut code, l256, double, 0x58, vd, XMM14, vc);
                            } else {
                                if va != XMM14 {
                                    x64::movdqa_rr(&mut code, XMM14, va);
                                }
                                x64::vec_fp_bin(&mut code, double, 0x59, XMM14, vb);
                                let vc = load_vec(&mut code, c_v, XMM15)?;
                                x64::vec_fp_bin(&mut code, double, 0x58, XMM14, vc);
                                if vd != XMM14 {
                                    x64::movdqa_rr(&mut code, vd, XMM14);
                                }
                            }
                        } else {
                            let va = load_vec(&mut code, at_u32(view.extra, at), XMM14)?;
                            let vb = load_vec(&mut code, at_u32(view.extra, at + 1), XMM15)?;
                            let opc = match op {
                                Op::Fadd => 0x58u8,
                                Op::Fmul => 0x59,
                                Op::Fsub => 0x5c,
                                _ => {
                                    return Err(TierError::Refused {
                                        tier: TIER,
                                        inst: Some(u32_of(inst)),
                                        what: "unsupported x86-64 vector fp op",
                                    });
                                }
                            };
                            if has_avx2 {
                                x64::avx_vec_fp_bin_w(&mut code, l256, double, opc, vd, va, vb);
                            } else if vd == vb && vd != va {
                                x64::movdqa_rr(&mut code, XMM15, vb);
                                x64::movdqa_rr(&mut code, vd, va);
                                x64::vec_fp_bin(&mut code, double, opc, vd, XMM15);
                            } else {
                                if vd != va {
                                    x64::movdqa_rr(&mut code, vd, va);
                                }
                                x64::vec_fp_bin(&mut code, double, opc, vd, vb);
                            }
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    Op::TargetIntrinsic => {
                        let at = to_idx(at_u32(view.data, inst));
                        let name = view.intrinsic_name(IntrinsicId(at_u32(view.extra, at)));
                        let (vd, sp) = dst_vec(inst)?;
                        if name == b"blaze.neon.tbl16" {
                            let tbl_v = at_u32(view.extra, at + 2);
                            let idx_v = at_u32(view.extra, at + 3);
                            // NEON `tbl16` zeroes any lane with `idx >= 16`; x86 `vpshufb` zeroes when bit 7 is set
                            // (`idx >= 128`) and masks low 4 bits otherwise. Saturating-adding `0x70` (`112`) maps:
                            // - `0..=15`    -> `0x70..=0x7f` (bit 7 = 0, low nibble unchanged -> `tbl[idx]`)
                            // - `16..=127`  -> `0x80..=0xef` (bit 7 = 1 -> `0`)
                            // - `128..=255` -> `0xf0..=0xff` (bit 7 = 1 -> `0`)
                            x64::mov_imm64(&mut code, R10, 0x70);
                            x64::mov_gpr_to_xmm(&mut code, false, XMM15, R10);
                            x64::avx2_vpbroadcast(&mut code, false, 0, XMM15, XMM15);
                            let vi = load_vec(&mut code, idx_v, XMM14)?;
                            x64::avx_vec_int_bin_w(&mut code, false, 0xdc, XMM15, vi, XMM15); // vpaddusb
                            let vt = load_vec(&mut code, tbl_v, XMM14)?;
                            x64::vpshufb_xmm(&mut code, vd, vt, XMM15);
                        } else if name == b"blaze.neon.sdot" || name == b"blaze.neon.udot" {
                            let acc_v = at_u32(view.extra, at + 2);
                            let a_v = at_u32(view.extra, at + 3);
                            let b_v = at_u32(view.extra, at + 4);
                            let signed = name == b"blaze.neon.sdot";
                            let va = load_vec(&mut code, a_v, XMM14)?;
                            if signed {
                                x64::vpmovsxbw_ymm(&mut code, XMM14, va);
                            } else {
                                x64::vpmovzxbw_ymm(&mut code, XMM14, va);
                            }
                            let vb = load_vec(&mut code, b_v, XMM15)?;
                            if signed {
                                x64::vpmovsxbw_ymm(&mut code, XMM15, vb);
                            } else {
                                x64::vpmovzxbw_ymm(&mut code, XMM15, vb);
                            }
                            // Exact 16-bit -> 32-bit pairwise multiply-add (ZERO 16-bit saturation overflow even
                            // for `(-128)*(-128)` in `sdot` or `255*255` in `udot`!), then horizontal pairwise add.
                            x64::vpmaddwd_ymm(&mut code, XMM14, XMM14, XMM15);
                            x64::avx2_vextracti128(&mut code, XMM15, XMM14, 1);
                            x64::vphaddd_xmm(&mut code, XMM14, XMM14, XMM15);
                            let vc = load_vec(&mut code, acc_v, XMM15)?;
                            x64::avx_vec_int_bin_w(&mut code, false, 0xfe, vd, vc, XMM14); // vpaddd
                        } else {
                            return Err(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "unsupported x86-64 vector target_intrinsic",
                            });
                        }
                        store_vec_spill(&mut code, vd, sp);
                    }
                    _ => {
                        return Err(TierError::Refused {
                            tier: TIER,
                            inst: Some(u32_of(inst)),
                            what: "unsupported x86-64 vector op",
                        });
                    }
                }
                inst += 1;
                continue;
            }
            if op == Op::Store {
                let at = to_idx(at_u32(view.data, inst));
                let st_ty = ty_at(view.tys, to_idx(at_u32(view.extra, at)));
                if let Some((_, _, vw)) = is_x64_vec_ty(st_ty, has_avx2, has_avx512) {
                    let vs = load_vec(&mut code, at_u32(view.extra, at), XMM14)?;
                    let emit_vst = |buf: &mut Vec<u8, Alloc<'a>>, base: XReg, off: i32| {
                        match vw {
                            VecW::W512 => x64::avx512_vmovdqu64_store(buf, vs, base, off),
                            VecW::W256 => x64::vmovdqu_store(buf, true, vs, base, off),
                            VecW::W128 => {
                                if has_avx2 {
                                    x64::vmovdqu_store(buf, false, vs, base, off);
                                } else {
                                    x64::movdqu_store(buf, vs, base, off);
                                }
                            }
                        }
                    };
                    match at_fusion(&fusion, inst) {
                        X64Fusion::MemRspOff { off } => emit_vst(&mut code, RSP, off),
                        X64Fusion::MemBaseOff { base, off, .. } => {
                            let rb = load_gpr(&mut code, base, R11)?;
                            emit_vst(&mut code, rb, off);
                        }
                        _ => {
                            let rb = load_gpr(&mut code, at_u32(view.extra, at + 1), R11)?;
                            let off = at_u32(view.extra, at + 2).cast_signed();
                            emit_vst(&mut code, rb, off);
                        }
                    }
                    inst += 1;
                    continue;
                }
            }
            if op == Op::Extract {
                let at = to_idx(at_u32(view.data, inst));
                let vec_v = at_u32(view.extra, at);
                let lane = at_u32(view.extra, at + 1);
                let (vsize, vfp, vw) = is_x64_vec_ty(ty_at(view.tys, to_idx(vec_v)), has_avx2, has_avx512).ok_or(
                    TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 extract" },
                )?;
                let lanes_per_128 = 16u32 >> vsize;
                let chunk128 = lane / lanes_per_128;
                let lane128 = lane % lanes_per_128;
                // Load source vector using `XMM15` so `dst_xmm`'s `XMM14` spill scratch never collides.
                let vs = load_vec(&mut code, vec_v, XMM15)?;
                let src128 = match vw {
                    VecW::W128 => vs,
                    VecW::W256 => {
                        if chunk128 == 0 {
                            vs
                        } else {
                            x64::avx2_vextracti128(&mut code, XMM15, vs, 1);
                            XMM15
                        }
                    }
                    VecW::W512 => {
                        let chunk256 = chunk128 / 2;
                        let sub128 = chunk128 % 2;
                        if chunk256 == 1 {
                            x64::avx512_vextracti64x4(&mut code, XMM15, vs, 1);
                            if sub128 == 1 {
                                x64::avx2_vextracti128(&mut code, XMM15, XMM15, 1);
                            }
                            XMM15
                        } else if sub128 == 1 {
                            x64::avx2_vextracti128(&mut code, XMM15, vs, 1);
                            XMM15
                        } else {
                            vs
                        }
                    }
                };
                if vfp {
                    let double = vsize == 3;
                    let (vd, sp) = dst_xmm(inst)?;
                    if double {
                        if lane128 == 0 {
                            if vd != src128 {
                                x64::movdqa_rr(&mut code, vd, src128);
                            }
                        } else {
                            // `0xEE`: duplicate upper 64 bits (dwords 2,3) into lower 64 bits.
                            x64::pshufd(&mut code, vd, src128, 0xee);
                        }
                    } else if lane128 == 0 {
                        if vd != src128 {
                            x64::movdqa_rr(&mut code, vd, src128);
                        }
                    } else {
                        x64::pshufd(&mut code, vd, src128, u8_of(lane128));
                    }
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                } else {
                    let (rd, sp) = dst_gpr(inst)?;
                    match vsize {
                        3 => {
                            let xmm_src = if lane128 == 0 {
                                src128
                            } else {
                                x64::pshufd(&mut code, XMM14, src128, 0xee);
                                XMM14
                            };
                            x64::mov_xmm_to_gpr(&mut code, true, rd, xmm_src);
                        }
                        2 => {
                            let xmm_src = if lane128 == 0 {
                                src128
                            } else {
                                x64::pshufd(&mut code, XMM14, src128, u8_of(lane128));
                                XMM14
                            };
                            x64::mov_xmm_to_gpr(&mut code, false, rd, xmm_src);
                        }
                        1 => {
                            let dword = lane128 / 2;
                            let xmm_src = if dword == 0 {
                                src128
                            } else {
                                x64::pshufd(&mut code, XMM14, src128, u8_of(dword));
                                XMM14
                            };
                            x64::mov_xmm_to_gpr(&mut code, false, rd, xmm_src);
                            if lane128 % 2 == 1 {
                                x64::shift_ri(&mut code, false, 5, rd, 16);
                            } else {
                                x64::movzx_w(&mut code, rd, rd);
                            }
                        }
                        _ => {
                            let dword = lane128 / 4;
                            let byte_in_dword = lane128 % 4;
                            let xmm_src = if dword == 0 {
                                src128
                            } else {
                                x64::pshufd(&mut code, XMM14, src128, u8_of(dword));
                                XMM14
                            };
                            x64::mov_xmm_to_gpr(&mut code, false, rd, xmm_src);
                            if byte_in_dword > 0 {
                                x64::shift_ri(&mut code, false, 5, rd, u8_of(byte_in_dword * 8));
                            }
                            if byte_in_dword < 3 {
                                x64::movzx_b(&mut code, rd, rd);
                            }
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                inst += 1;
                continue;
            }
            if matches!(op, Op::ReduceAdd | Op::ReduceAnd | Op::ReduceOr | Op::ReduceXor | Op::ReduceUmax | Op::ReduceFadd) {
                if op == Op::ReduceFadd {
                    let at = to_idx(at_u32(view.data, inst));
                    let start_v = at_u32(view.extra, at);
                    let vec_v = at_u32(view.extra, at + 1);
                    let (vsize, _, vw) = is_x64_vec_ty(ty_at(view.tys, to_idx(vec_v)), has_avx2, has_avx512).ok_or(
                        TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 reduce_fadd" },
                    )?;
                    let l256 = vw == VecW::W256;
                    let double = vsize == 3;
                    let (vd, sp) = dst_xmm(inst)?;
                    let vs = load_vec(&mut code, vec_v, XMM14)?;
                    let vstart = load_xmm(&mut code, start_v, double, XMM15)?;
                    if l256 {
                        x64::avx2_vextracti128(&mut code, XMM15, vs, 1);
                        x64::avx_vec_fp_bin_w(&mut code, false, double, 0x58, XMM14, vs, XMM15);
                    } else {
                        x64::movdqa_rr(&mut code, XMM14, vs);
                    }
                    if double {
                        x64::pshufd(&mut code, XMM15, XMM14, 0x4e); // swap high/low 64b
                        x64::fp_bin(&mut code, true, 0x58, XMM14, XMM15);
                    } else {
                        x64::pshufd(&mut code, XMM15, XMM14, 0x4e);
                        x64::vec_fp_bin(&mut code, false, 0x58, XMM14, XMM15);
                        x64::pshufd(&mut code, XMM15, XMM14, 0xb1);
                        x64::fp_bin(&mut code, false, 0x58, XMM14, XMM15);
                    }
                    if vd != vstart {
                        x64::movfp_rr(&mut code, double, vd, vstart);
                    }
                    x64::fp_bin(&mut code, double, 0x58, vd, XMM14);
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                } else {
                    let vec_v = at_u32(view.data, inst);
                    let (vsize, _, vw) = is_x64_vec_ty(ty_at(view.tys, to_idx(vec_v)), has_avx2, has_avx512).ok_or(
                        TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-vector x86-64 reduce" },
                    )?;
                    let (rd, sp) = dst_gpr(inst)?;
                    let vs = load_vec(&mut code, vec_v, XMM14)?;
                    let opc = match op {
                        Op::ReduceAdd => match vsize {
                            0 => 0xfc,
                            1 => 0xfd,
                            2 => 0xfe,
                            _ => 0xd4,
                        },
                        Op::ReduceXor => 0xef,
                        Op::ReduceOr => 0xeb,
                        Op::ReduceAnd => 0xdb,
                        Op::ReduceUmax => 0xde,
                        _ => {
                            return Err(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "unsupported x86-64 reduce op",
                            });
                        }
                    };
                    match vw {
                        VecW::W512 => {
                            // 512b -> 256b -> 128b horizontal AVX-512 reduction!
                            x64::avx512_vextracti64x4(&mut code, XMM15, vs, 1);
                            x64::avx_vec_int_bin_w(&mut code, true, opc, XMM14, vs, XMM15);
                            x64::avx2_vextracti128(&mut code, XMM15, XMM14, 1);
                            x64::avx_vec_int_bin_w(&mut code, false, opc, XMM14, XMM14, XMM15);
                        }
                        VecW::W256 => {
                            x64::avx2_vextracti128(&mut code, XMM15, vs, 1);
                            x64::avx_vec_int_bin_w(&mut code, false, opc, XMM14, vs, XMM15);
                        }
                        VecW::W128 => {
                            x64::movdqa_rr(&mut code, XMM14, vs);
                        }
                    }
                    let elem_bytes = 1u8 << vsize;
                    let mut step = 8u8;
                    while step >= elem_bytes {
                        x64::movdqa_rr(&mut code, XMM15, XMM14);
                        x64::psrldq(&mut code, XMM15, step);
                        x64::vec_int_bin(&mut code, opc, XMM14, XMM15);
                        step >>= 1;
                    }
                    x64::mov_xmm_to_gpr(&mut code, vsize == 3, rd, XMM14);
                    if vsize < 2 {
                        narrow_x64(&mut code, rd, 8 << vsize);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                inst += 1;
                continue;
            }

            match op {
                Op::Param | Op::SlotLive | Op::SlotDead | Op::Assume => {}
                Op::Null | Op::Uninit => {
                    if fp_ty.is_some() {
                        let (vd, sp) = dst_xmm(inst)?;
                        x64::mov_imm64(&mut code, R10, 0);
                        x64::mov_gpr_to_xmm(&mut code, true, vd, R10);
                        if let Some(s) = sp {
                            x64::store_fp_disp(&mut code, true, vd, RSP, spill_off(spill_base, s));
                        }
                    } else {
                        let (rd, sp) = dst_gpr(inst)?;
                        x64::mov_imm64(&mut code, rd, 0);
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                    }
                }
                Op::Iconst | Op::IconstWide => {
                    let (rd, sp) = dst_gpr(inst)?;
                    x64::mov_imm64(&mut code, rd, at_opt(&const_u64, inst).unwrap_or(0));
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Fconst => {
                    let (vd, sp) = dst_xmm(inst)?;
                    x64::mov_imm64(&mut code, R10, u64::from(at_u32(view.data, inst)));
                    x64::mov_gpr_to_xmm(&mut code, false, vd, R10);
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, false, vd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::FconstWide => {
                    let (vd, sp) = dst_xmm(inst)?;
                    let at = to_idx(at_u32(view.data, inst));
                    let fb = u64::from(at_u32(view.extra, at)) | (u64::from(at_u32(view.extra, at + 1)) << 32);
                    x64::mov_imm64(&mut code, R10, fb);
                    x64::mov_gpr_to_xmm(&mut code, true, vd, R10);
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, true, vd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Freeze | Op::PtrAddr | Op::Expose | Op::FromExposed => {
                    if let Some(double) = fp_ty {
                        let (vd, sp) = dst_xmm(inst)?;
                        let vs = load_xmm(&mut code, at_u32(view.data, inst), double, XMM14)?;
                        if vd != vs {
                            x64::movfp_rr(&mut code, double, vd, vs);
                        }
                        if let Some(s) = sp {
                            x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                        }
                    } else {
                        let (rd, sp) = dst_gpr(inst)?;
                        let rs = load_gpr(&mut code, at_u32(view.data, inst), R10)?;
                        if rd != rs {
                            x64::mov_rr(&mut code, true, rd, rs);
                        }
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                    }
                }
                Op::PtrWithAddr => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (rd, sp) = dst_gpr(inst)?;
                    let rs = load_gpr(&mut code, at_u32(view.extra, at + 1), R10)?;
                    if rd != rs {
                        x64::mov_rr(&mut code, true, rd, rs);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::SlotAddr => {
                    let (rd, sp) = dst_gpr(inst)?;
                    x64::lea_base_disp(&mut code, true, rd, RSP, at_i32(&slot_at, to_idx(at_u32(view.data, inst))));
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::PtrAdd => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (ptr, by) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let (rd, sp) = dst_gpr(inst)?;
                    let rp = load_gpr(&mut code, ptr, R10)?;
                    if let Some(imm) = at_opt(&const_u64, to_idx(by)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        x64::lea_base_disp(&mut code, true, rd, rp, imm);
                    } else {
                        let rb = load_gpr(&mut code, by, R11)?;
                        x64::lea_sib(&mut code, true, rd, rp, rb, 0, 0);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Load => {
                    let (bytes, is_fp) = mem_bytes_of(ty).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "unsupported x86-64 load type",
                    })?;
                    let double = bytes == 8;
                    let (dst, sp) = if is_fp { dst_xmm(inst)? } else { dst_gpr(inst)? };
                    match at_fusion(&fusion, inst) {
                        X64Fusion::MemRspOff { off } => {
                            if is_fp {
                                x64::load_fp_disp(&mut code, double, dst, RSP, off);
                            } else {
                                x64::load_disp(&mut code, bytes, dst, RSP, off);
                            }
                        }
                        X64Fusion::MemBaseOff { base, off, .. } => {
                            let rb = load_gpr(&mut code, base, R11)?;
                            if is_fp {
                                x64::load_fp_disp(&mut code, double, dst, rb, off);
                            } else {
                                x64::load_disp(&mut code, bytes, dst, rb, off);
                            }
                        }
                        X64Fusion::MemSib { base, idx, scale_log2, .. } => {
                            let rb = load_gpr(&mut code, base, R10)?;
                            let ri = load_gpr(&mut code, idx, R11)?;
                            if is_fp {
                                x64::lea_sib(&mut code, true, R11, rb, ri, scale_log2, 0);
                                x64::load_fp_disp(&mut code, double, dst, R11, 0);
                            } else {
                                x64::load_sib(&mut code, bytes, dst, rb, ri, scale_log2);
                            }
                        }
                        _ => {
                            let at = to_idx(at_u32(view.data, inst));
                            let rb = load_gpr(&mut code, at_u32(view.extra, at), R11)?;
                            let off = at_u32(view.extra, at + 1).cast_signed();
                            if is_fp {
                                x64::load_fp_disp(&mut code, double, dst, rb, off);
                            } else {
                                x64::load_disp(&mut code, bytes, dst, rb, off);
                            }
                        }
                    }
                    if let Some(s) = sp {
                        if is_fp {
                            x64::store_fp_disp(&mut code, double, dst, RSP, spill_off(spill_base, s));
                        } else {
                            x64::store_disp(&mut code, 8, dst, RSP, spill_off(spill_base, s));
                        }
                    }
                }
                Op::Store => {
                    let at = to_idx(at_u32(view.data, inst));
                    let val = at_u32(view.extra, at);
                    let (bytes, is_fp) = mem_bytes_of(ty_at(view.tys, to_idx(val))).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "unsupported x86-64 store type",
                    })?;
                    let double = bytes == 8;
                    match at_fusion(&fusion, inst) {
                        X64Fusion::MemRspOff { off } => {
                            if is_fp {
                                let rv = load_xmm(&mut code, val, double, XMM14)?;
                                x64::store_fp_disp(&mut code, double, rv, RSP, off);
                            } else {
                                let rv = load_gpr(&mut code, val, R10)?;
                                x64::store_disp(&mut code, bytes, rv, RSP, off);
                            }
                        }
                        X64Fusion::MemBaseOff { base, off, .. } => {
                            let rb = load_gpr(&mut code, base, R11)?;
                            if is_fp {
                                let rv = load_xmm(&mut code, val, double, XMM14)?;
                                x64::store_fp_disp(&mut code, double, rv, rb, off);
                            } else {
                                let rv = load_gpr(&mut code, val, R10)?;
                                x64::store_disp(&mut code, bytes, rv, rb, off);
                            }
                        }
                        X64Fusion::MemSib { base, idx, scale_log2, .. } => {
                            let rb = load_gpr(&mut code, base, R10)?;
                            let ri = load_gpr(&mut code, idx, R11)?;
                            if is_fp {
                                let rv = load_xmm(&mut code, val, double, XMM14)?;
                                x64::lea_sib(&mut code, true, R11, rb, ri, scale_log2, 0);
                                x64::store_fp_disp(&mut code, double, rv, R11, 0);
                            } else if let X64Loc::Gpr(rv) = at_loc(&loc_of, to_idx(val)) {
                                // Single-instruction SIB scaled store: `mov [rb + ri*scale], rv`!
                                x64::store_sib(&mut code, bytes, rv, rb, ri, scale_log2);
                            } else {
                                x64::lea_sib(&mut code, true, R11, rb, ri, scale_log2, 0);
                                let rv = load_gpr(&mut code, val, R10)?;
                                x64::store_disp(&mut code, bytes, rv, R11, 0);
                            }
                        }
                        _ => {
                            let rb = load_gpr(&mut code, at_u32(view.extra, at + 1), R11)?;
                            let off = at_u32(view.extra, at + 2).cast_signed();
                            if is_fp {
                                let rv = load_xmm(&mut code, val, double, XMM14)?;
                                x64::store_fp_disp(&mut code, double, rv, rb, off);
                            } else {
                                let rv = load_gpr(&mut code, val, R10)?;
                                x64::store_disp(&mut code, bytes, rv, rb, off);
                            }
                        }
                    }
                }
                Op::Memmove | Op::Memcpy
                    if x64_bulk_inline(op, flags, at_opt(&const_u64, to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst)) + 2))))
                        .is_some() =>
                {
                    // Overlap-safe inline `memmove` for constant `len <= 32 B`: load ALL source bytes
                    // first (into `XMM14`/`XMM15` or `R11`), then store ALL bytes to `dst` second!
                    let at = to_idx(at_u32(view.data, inst));
                    let dst_v = at_u32(view.extra, at);
                    let src_v = at_u32(view.extra, at + 1);
                    let len_v = at_u32(view.extra, at + 2);
                    let orig_len = x64_bulk_inline(op, flags, at_opt(&const_u64, to_idx(len_v))).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "non-inline x86-64 memmove",
                    })?;
                    match orig_len {
                        0 => {}
                        1 | 2 => {
                            let bytes = u8_of(orig_len);
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_disp(&mut code, bytes, R11, rsrc, 0);
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            x64::store_disp(&mut code, bytes, R11, rdst, 0);
                        }
                        3 => {
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_disp(&mut code, 2, R10, rsrc, 0);
                            x64::load_disp(&mut code, 1, R11, rsrc, 2);
                            x64::mov_gpr_to_xmm(&mut code, false, XMM14, R10);
                            x64::mov_gpr_to_xmm(&mut code, false, XMM15, R11);
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            x64::mov_xmm_to_gpr(&mut code, false, R11, XMM14);
                            x64::store_disp(&mut code, 2, R11, rdst, 0);
                            x64::mov_xmm_to_gpr(&mut code, false, R11, XMM15);
                            x64::store_disp(&mut code, 1, R11, rdst, 2);
                        }
                        4 => {
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_fp_disp(&mut code, false, XMM14, rsrc, 0);
                            x64::store_fp_disp(&mut code, false, XMM14, rdst, 0);
                        }
                        5..=7 => {
                            let tail = i32_of(orig_len - 4);
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_fp_disp(&mut code, false, XMM14, rsrc, 0);
                            x64::load_fp_disp(&mut code, false, XMM15, rsrc, tail);
                            x64::store_fp_disp(&mut code, false, XMM14, rdst, 0);
                            x64::store_fp_disp(&mut code, false, XMM15, rdst, tail);
                        }
                        8 => {
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_fp_disp(&mut code, true, XMM14, rsrc, 0);
                            x64::store_fp_disp(&mut code, true, XMM14, rdst, 0);
                        }
                        9..=15 => {
                            let tail = i32_of(orig_len - 8);
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::load_fp_disp(&mut code, true, XMM14, rsrc, 0);
                            x64::load_fp_disp(&mut code, true, XMM15, rsrc, tail);
                            x64::store_fp_disp(&mut code, true, XMM14, rdst, 0);
                            x64::store_fp_disp(&mut code, true, XMM15, rdst, tail);
                        }
                        16 => {
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::movdqu_load(&mut code, XMM14, rsrc, 0);
                            x64::movdqu_store(&mut code, XMM14, rdst, 0);
                        }
                        17..=23 | 25..=31 => {
                            let tail = i32_of(orig_len - 16);
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::movdqu_load(&mut code, XMM14, rsrc, 0);
                            x64::movdqu_load(&mut code, XMM15, rsrc, tail);
                            x64::movdqu_store(&mut code, XMM14, rdst, 0);
                            x64::movdqu_store(&mut code, XMM15, rdst, tail);
                        }
                        24 => {
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::movdqu_load(&mut code, XMM14, rsrc, 0);
                            x64::load_fp_disp(&mut code, true, XMM15, rsrc, 16);
                            x64::movdqu_store(&mut code, XMM14, rdst, 0);
                            x64::store_fp_disp(&mut code, true, XMM15, rdst, 16);
                        }
                        32 => {
                            let rdst = load_gpr(&mut code, dst_v, R10)?;
                            let rsrc = load_gpr(&mut code, src_v, R11)?;
                            x64::movdqu_load(&mut code, XMM14, rsrc, 0);
                            x64::movdqu_load(&mut code, XMM15, rsrc, 16);
                            x64::movdqu_store(&mut code, XMM14, rdst, 0);
                            x64::movdqu_store(&mut code, XMM15, rdst, 16);
                        }
                        _ => {}
                    }
                }
                Op::UaddOverflow | Op::SaddOverflow | Op::UsubOverflow | Op::SsubOverflow | Op::UmulOverflow | Op::SmulOverflow => {
                    // The pair made in `r10` (the wrapped value, zero-extended past its width)
                    // and `r11` (the flag), then written to its `project`s (`x64_pair_member`).
                    let at = to_idx(at_u32(view.data, inst));
                    let (a_v, b_v) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let w = ty_at(view.tys, to_idx(a_v)).bits(64);
                    let ra = load_gpr(&mut code, a_v, R10)?;
                    if ra != R10 {
                        x64::mov_rr(&mut code, true, R10, ra);
                    }
                    let rb = load_gpr(&mut code, b_v, R11)?;
                    if rb != R11 {
                        x64::mov_rr(&mut code, true, R11, rb);
                    }
                    match op {
                        Op::UaddOverflow | Op::SaddOverflow | Op::UsubOverflow | Op::SsubOverflow => {
                            // At the top of 64 bits a narrower add or sub sets `CF` and `OF`
                            // exactly as at its own width.
                            let s = u8_of(64 - w);
                            if s > 0 {
                                x64::shift_ri(&mut code, true, 4, R10, s);
                                x64::shift_ri(&mut code, true, 4, R11, s);
                            }
                            let add = matches!(op, Op::UaddOverflow | Op::SaddOverflow);
                            x64::alu_rr(&mut code, true, if add { 0x01 } else { 0x29 }, R10, R11);
                            let unsigned = matches!(op, Op::UaddOverflow | Op::UsubOverflow);
                            x64::setcc_zext(&mut code, if unsigned { Cc::B } else { Cc::O }, R11);
                            if s > 0 {
                                x64::shift_ri(&mut code, true, 5, R10, s);
                            }
                        }
                        Op::SmulOverflow if w == 64 => {
                            // Two-operand `imul` sets `OF` when the product does not fit.
                            x64::imul_rr(&mut code, true, R10, R11);
                            x64::setcc_zext(&mut code, Cc::O, R11);
                        }
                        Op::SmulOverflow => {
                            // Sign-extended, the product is exact in 64 bits; it overflowed
                            // when its low `w` bits sign-extend to another number.
                            sext_x64(&mut code, R10, w);
                            sext_x64(&mut code, R11, w);
                            x64::imul_rr(&mut code, true, R10, R11);
                            x64::mov_rr(&mut code, true, R11, R10);
                            if w == 1 {
                                // The product's low bit as an `i1` sign-extends to 0 or -1.
                                x64::alu_ri(&mut code, true, 4, R11, 1);
                            }
                            sext_x64(&mut code, R11, w);
                            x64::alu_rr(&mut code, true, 0x39, R11, R10);
                            x64::setcc_zext(&mut code, Cc::Ne, R11);
                            narrow_x64(&mut code, R10, w);
                        }
                        Op::UmulOverflow if w == 64 => {
                            // `mul` takes `rax` and writes `rdx:rax`, both allocatable: saved
                            // around it (the operands are already in `r10`, `r11`, so no
                            // `rsp`-relative read happens while they are pushed). `CF` is set
                            // when the high half is not zero.
                            x64::push_r64(&mut code, RAX);
                            x64::push_r64(&mut code, RDX);
                            x64::mov_rr(&mut code, true, RAX, R10);
                            x64::mul_r64(&mut code, R11);
                            x64::mov_rr(&mut code, true, R10, RAX);
                            x64::setcc_zext(&mut code, Cc::B, R11);
                            x64::pop_r64(&mut code, RDX);
                            x64::pop_r64(&mut code, RAX);
                        }
                        _ => {
                            // Zero-extended, the product of two `w <= 32`-bit numbers is exact in
                            // 64 bits; it overflowed when any bit at `w` or above is set.
                            x64::imul_rr(&mut code, true, R10, R11);
                            x64::mov_rr(&mut code, true, R11, R10);
                            x64::shift_ri(&mut code, true, 5, R11, u8_of(w));
                            x64::test_rr(&mut code, true, R11, R11);
                            x64::setcc_zext(&mut code, Cc::Ne, R11);
                            narrow_x64(&mut code, R10, w);
                        }
                    }
                    write_pair(&mut code, &mut gpr_moves, &mut xmm_moves, inst)?;
                }
                Op::Project => {
                    // Its producer wrote the member to this location (`write_pair`).
                    if x64_pair_project_src(&view, inst).is_none() {
                        return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 project of no pair" });
                    }
                }
                Op::TlsAddr => {
                    // The thread-local's address as pass_x64/mem.rs finds it (blaze-code tls.rs):
                    // the descriptor's root offset (`shl 1; sar 1` drops its top bit) from
                    // `fs:0` holds the thread's table; an index past the table's length or an
                    // empty slot goes to the getter (`rdi` the descriptor, `rsi` the index,
                    // the address back in `rax`). The getter is a call position, so nothing
                    // live across it sits in the registers this clobbers.
                    let rec = view.reference(RefId(at_u32(view.data, inst)));
                    if RefKind::from_word(rec.kind) != Some(RefKind::Tls) {
                        return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "`tls_addr` of other than a thread-local" });
                    }
                    let desc = resolve_x64_outside(names, Outside::TlsDesc, Space::Static, true, &mut out, inst)?;
                    let index = resolve_x64_outside(names, Outside::Tls(rec.place), Space::Tls, false, &mut out, inst)?;
                    let getter = resolve_x64_outside(names, Outside::TlsGetter, Space::Func, true, &mut out, inst)?;
                    let disp_at = u32_of(x64::mov_rip_got(&mut code, RDI));
                    out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target: desc, addend: -4 });
                    x64::load_disp(&mut code, 8, RCX, RDI, blaze_code::tls::DESC_ROOT);
                    x64::shift_ri(&mut code, true, 4, RCX, 1);
                    x64::shift_ri(&mut code, true, 7, RCX, 1);
                    x64::mov_fs0(&mut code, RDX);
                    x64::alu_rr(&mut code, true, 0x01, RDX, RCX);
                    x64::load_disp(&mut code, 8, RAX, RDX, 0);
                    let disp_at = u32_of(x64::mov_rip_got(&mut code, RSI));
                    out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target: index, addend: -4 });
                    x64::test_rr(&mut code, true, RAX, RAX);
                    let no_table = x64::jcc_rel32(&mut code, Cc::E);
                    x64::load_disp(&mut code, 8, RCX, RAX, blaze_code::tls::TABLE_LEN);
                    x64::alu_rr(&mut code, true, 0x39, RSI, RCX);
                    let too_short = x64::jcc_rel32(&mut code, Cc::Ae);
                    x64::mov_rr(&mut code, true, RCX, RSI);
                    x64::shift_ri(&mut code, true, 4, RCX, 3);
                    x64::alu_rr(&mut code, true, 0x01, RCX, RAX);
                    x64::load_disp(&mut code, 8, RAX, RCX, blaze_code::tls::TABLE_SLOTS);
                    x64::test_rr(&mut code, true, RAX, RAX);
                    let found = x64::jcc_rel32(&mut code, Cc::Ne);
                    let slow = code.len();
                    patch_rel32(&mut code, no_table, slow);
                    patch_rel32(&mut code, too_short, slow);
                    // The getter does not unwind: no row (pass_x64/mem.rs makes none).
                    let _ = call_x64_target(&mut code, &mut out, call_mode, getter);
                    let done = code.len();
                    patch_rel32(&mut code, found, done);
                    match loc {
                        X64Loc::Gpr(d) if d != RAX => x64::mov_rr(&mut code, true, d, RAX),
                        X64Loc::GprSpill(s) => x64::store_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s)),
                        _ => {}
                    }
                }
                Op::Memmove | Op::Memcpy | Op::Memset | Op::Memcmp => {
                    // Past the inline bound: the C routine, `(dst, src | byte, len)` in `rdi`,
                    // `rsi`, `rdx` (psABI 3.2.3). `memset` reads its byte as `unsigned char`, so
                    // the bits above it do not matter.
                    let routine = x64_bulk_routine(op).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "an x86-64 bulk op with no C routine",
                    })?;
                    let at = to_idx(at_u32(view.data, inst));
                    gpr_moves.clear();
                    const_writes.clear();
                    for (k, reg) in [RDI, RSI, RDX].into_iter().enumerate() {
                        let av = to_idx(at_u32(view.extra, at + k));
                        let src = at_loc(&loc_of, av);
                        if src == X64Loc::None {
                            const_writes.push((X64Loc::Gpr(reg), at_opt(&const_u64, av).unwrap_or(0)));
                        } else {
                            gpr_moves.push((X64Loc::Gpr(reg), src));
                        }
                    }
                    emit_parallel_x64_gpr(&mut code, &mut gpr_moves, spill_base);
                    for &(dst, val) in const_writes.iter() {
                        if let X64Loc::Gpr(r) = dst {
                            x64::mov_imm64(&mut code, r, val);
                        }
                    }
                    // The routine never unwinds: no row (pass_x64.rs `call_routine` makes none).
                    let _ = call_x64_c_routine(&mut code, &mut out, call_mode, routine.symbol());
                    // `memcmp`'s C `int` in `eax`: the bits above it are unspecified.
                    match loc {
                        X64Loc::Gpr(d) => {
                            if d != RAX {
                                x64::mov_rr(&mut code, true, d, RAX);
                            }
                            narrow_x64(&mut code, d, bits);
                        }
                        X64Loc::GprSpill(s) => {
                            narrow_x64(&mut code, RAX, bits);
                            x64::store_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s));
                        }
                        _ => {}
                    }
                }
                Op::AtomicLoad => {
                    let (bytes, _) = mem_bytes_of(ty).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "unsupported x86-64 atomic load type",
                    })?;
                    let (rd, sp) = dst_gpr(inst)?;
                    let rp = load_gpr(&mut code, at_u32(view.data, inst), R11)?;
                    // x86-64 TSO: aligned loads are acquire/seq_cst automatically!
                    x64::load_disp(&mut code, bytes, rd, rp, 0);
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::AtomicStore => {
                    let at = to_idx(at_u32(view.data, inst));
                    let val = at_u32(view.extra, at);
                    let ptr = at_u32(view.extra, at + 1);
                    let (bytes, _) = mem_bytes_of(ty_at(view.tys, to_idx(val))).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "unsupported x86-64 atomic store type",
                    })?;
                    let rv = load_gpr(&mut code, val, R10)?;
                    let rp = load_gpr(&mut code, ptr, R11)?;
                    x64::store_disp(&mut code, bytes, rv, rp, 0);
                    if Flags(at_u8(view.flags, inst)).ordering() == Some(Ordering::SeqCst) {
                        x64::mfence(&mut code);
                    }
                }
                Op::AtomicRmw => {
                    let at = to_idx(at_u32(view.data, inst));
                    let kind = AtomicRmw::from_word(at_u32(view.extra, at)).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "invalid x86-64 atomic_rmw kind",
                    })?;
                    let w = ty.bits(64);
                    let bytes = u8_of(w / 8);
                    let rp = load_gpr(&mut code, at_u32(view.extra, at + 1), R11)?;
                    let rv = load_gpr(&mut code, at_u32(view.extra, at + 2), R10)?;
                    let (rd, sp) = dst_gpr(inst)?;
                    match kind {
                        AtomicRmw::Add | AtomicRmw::Sub | AtomicRmw::Xchg => {
                            if rd != rv {
                                x64::mov_rr(&mut code, true, rd, rv);
                            }
                            match kind {
                                AtomicRmw::Add => x64::lock_xadd(&mut code, bytes, rp, rd),
                                AtomicRmw::Sub => {
                                    x64::neg_r(&mut code, true, rd);
                                    x64::lock_xadd(&mut code, bytes, rp, rd);
                                }
                                _ => x64::xchg_mem(&mut code, bytes, rp, rd),
                            }
                            // An 8- or 16-bit exchange writes the low bytes alone (a negated
                            // operand's high bits stay).
                            narrow_x64(&mut code, rd, w);
                        }
                        _ => {
                            // A `lock cmpxchg` loop (Intel SDM Vol. 3A 9.1.2.2): `rax` holds the
                            // value seen, `rdx` the one made; both allocatable, so saved around it.
                            // The operands are in `r10` (operand) and `r11` (address) before the
                            // pushes, so no `rsp`-relative read happens while they are pushed.
                            if rv != R10 {
                                x64::mov_rr(&mut code, true, R10, rv);
                            }
                            if rp != R11 {
                                x64::mov_rr(&mut code, true, R11, rp);
                            }
                            let signed = matches!(kind, AtomicRmw::Max | AtomicRmw::Min);
                            if signed {
                                sext_x64(&mut code, R10, w);
                            }
                            x64::push_r64(&mut code, RAX);
                            x64::push_r64(&mut code, RDX);
                            // A narrow `cmpxchg` writes `al`/`ax` alone on failure: the bits above
                            // stay the zeros this load leaves.
                            x64::load_disp(&mut code, bytes, RAX, R11, 0);
                            let top = code.len();
                            x64::mov_rr(&mut code, true, RDX, RAX);
                            match kind {
                                AtomicRmw::And => x64::alu_rr(&mut code, true, 0x21, RDX, R10),
                                AtomicRmw::Or => x64::alu_rr(&mut code, true, 0x09, RDX, R10),
                                AtomicRmw::Xor => x64::alu_rr(&mut code, true, 0x31, RDX, R10),
                                AtomicRmw::Nand => {
                                    x64::alu_rr(&mut code, true, 0x21, RDX, R10);
                                    x64::not_r(&mut code, true, RDX);
                                }
                                _ => {
                                    if signed {
                                        sext_x64(&mut code, RDX, w);
                                    }
                                    // Keep the seen value unless the operand is past it.
                                    let cc = match kind {
                                        AtomicRmw::Max => Cc::L,
                                        AtomicRmw::Min => Cc::G,
                                        AtomicRmw::Umax => Cc::B,
                                        _ => Cc::A,
                                    };
                                    x64::alu_rr(&mut code, true, 0x39, RDX, R10);
                                    x64::cmovcc(&mut code, true, cc, RDX, R10);
                                }
                            }
                            x64::lock_cmpxchg(&mut code, bytes, R11, RDX);
                            let again = x64::jcc_rel32(&mut code, Cc::Ne);
                            patch_rel32(&mut code, again, top);
                            x64::mov_rr(&mut code, true, R10, RAX);
                            x64::pop_r64(&mut code, RDX);
                            x64::pop_r64(&mut code, RAX);
                            narrow_x64(&mut code, R10, w);
                            if rd != R10 {
                                x64::mov_rr(&mut code, true, rd, R10);
                            }
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Cmpxchg => {
                    // The pair made in `r10` (the value seen) and `r11` (whether it was the
                    // expected one), then written to its `project`s. `lock cmpxchg` compares
                    // with `rax` and never fails spuriously, so a weak exchange is the strong
                    // one; `rax` is allocatable, so saved around it, every operand read first.
                    let at = to_idx(at_u32(view.data, inst));
                    let (p_v, e_v, n_v) = (at_u32(view.extra, at), at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                    let bytes = u8_of(ty_at(view.tys, to_idx(e_v)).bits(64) / 8);
                    let rp = load_gpr(&mut code, p_v, R10)?;
                    if rp != R10 {
                        x64::mov_rr(&mut code, true, R10, rp);
                    }
                    let rn = load_gpr(&mut code, n_v, R11)?;
                    if rn != R11 {
                        x64::mov_rr(&mut code, true, R11, rn);
                    }
                    // The push leaves every register as it was; a spilled expected value is read
                    // 8 bytes further from the moved `rsp`.
                    x64::push_r64(&mut code, RAX);
                    match at_loc(&loc_of, to_idx(e_v)) {
                        X64Loc::Gpr(r) if r != RAX => x64::mov_rr(&mut code, true, RAX, r),
                        X64Loc::Gpr(_) => {}
                        X64Loc::GprSpill(s) => x64::load_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s).wrapping_add(8)),
                        X64Loc::None => x64::mov_imm64(&mut code, RAX, at_opt(&const_u64, to_idx(e_v)).unwrap_or(0)),
                        _ => {
                            return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 cmpxchg operand not in a GPR" });
                        }
                    }
                    x64::lock_cmpxchg(&mut code, bytes, R10, R11);
                    x64::setcc_zext(&mut code, Cc::E, R11);
                    x64::mov_rr(&mut code, true, R10, RAX);
                    x64::pop_r64(&mut code, RAX);
                    narrow_x64(&mut code, R10, u32::from(bytes) * 8);
                    write_pair(&mut code, &mut gpr_moves, &mut xmm_moves, inst)?;
                }
                Op::Fence => {
                    if !Flags(at_u8(view.flags, inst)).contains(Flags::SINGLE_THREAD)
                        && Flags(at_u8(view.flags, inst)).ordering() == Some(Ordering::SeqCst)
                    {
                        x64::mfence(&mut code);
                    }
                }
                Op::DataAddr => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let rec = view.reference(RefId(at_u32(view.data, inst)));
                    match RefKind::from_word(rec.kind) {
                        Some(RefKind::Static) => {
                            let target = resolve_x64_outside(names, Outside::Static(rec.place), Space::Static, true, &mut out, inst)?;
                            let disp_at = u32_of(x64::mov_rip_got(&mut code, rd));
                            out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
                        }
                        Some(RefKind::Vtable) => {
                            let target = resolve_x64_outside(names, Outside::Vtable(rec.place), Space::Vtable, false, &mut out, inst)?;
                            let disp_at = u32_of(x64::mov_rip_got(&mut code, rd));
                            out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
                        }
                        Some(RefKind::Data) => {
                            if to_idx(rec.place) >= view.datas.len() {
                                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "missing x64 data entry" });
                            }
                            // `lea rd, [rip + row]`: the row is placed once, after the code or in
                            // the relro part (pass/sites.rs `place_rows`), and the field filled
                            // when every row is placed.
                            let index = crate::pass::sites::place_row(&mut placed_rows, data_index.as_mut_slice(), rec.place);
                            let disp_at = x64::lea_rip_rel(&mut code, rd);
                            data_leas.push((disp_at, index));
                        }
                        _ => return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "unsupported x64 data_addr" }),
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::FuncAddr => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let rec = view.reference(RefId(at_u32(view.data, inst)));
                    let target = resolve_x64_outside(names, Outside::Func(rec.place), Space::Func, true, &mut out, inst)?;
                    let disp_at = u32_of(x64::mov_rip_got(&mut code, rd));
                    out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Neg | Op::Not => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let rs = load_gpr(&mut code, at_u32(view.data, inst), R10)?;
                    let w64 = bits != 32;
                    if rd != rs {
                        x64::mov_rr(&mut code, w64, rd, rs);
                    }
                    if op == Op::Neg {
                        x64::neg_r(&mut code, w64, rd);
                    } else {
                        x64::not_r(&mut code, w64, rd);
                    }
                    if bits < 32 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Add => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let w64 = bits != 32;
                    if let X64Fusion::LeaAddScale { a, b: sb, scale_log2, .. } = at_fusion(&fusion, inst) {
                        let ra = load_gpr(&mut code, a, R10)?;
                        let rb = load_gpr(&mut code, sb, R11)?;
                        x64::lea_sib(&mut code, w64, rd, ra, rb, scale_log2, 0);
                    } else {
                        let at = to_idx(at_u32(view.data, inst));
                        let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                        if let Some(imm) = at_opt(&const_u64, to_idx(rhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                            let rl = load_gpr(&mut code, lhs, R10)?;
                            if rd == rl {
                                x64::alu_ri(&mut code, w64, 0, rd, imm);
                            } else {
                                x64::lea_base_disp(&mut code, w64, rd, rl, imm);
                            }
                        } else if let Some(imm) = at_opt(&const_u64, to_idx(lhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                            let rr = load_gpr(&mut code, rhs, R10)?;
                            if rd == rr {
                                x64::alu_ri(&mut code, w64, 0, rd, imm);
                            } else {
                                x64::lea_base_disp(&mut code, w64, rd, rr, imm);
                            }
                        } else {
                            let rl = load_gpr(&mut code, lhs, R10)?;
                            let rr = load_gpr(&mut code, rhs, R11)?;
                            if rd != rl && rd != rr {
                                // 3-operand non-destructive `lea rd, [rl + rr]`!
                                x64::lea_sib(&mut code, w64, rd, rl, rr, 0, 0);
                            } else if rd == rl {
                                x64::alu_rr(&mut code, w64, 0x01, rd, rr);
                            } else {
                                x64::alu_rr(&mut code, w64, 0x01, rd, rl);
                            }
                        }
                        if bits < 32 {
                            narrow_x64(&mut code, rd, bits);
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Sub => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let (rd, sp) = dst_gpr(inst)?;
                    let w64 = bits != 32;
                    if let Some(imm) = at_opt(&const_u64, to_idx(rhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        let rl = load_gpr(&mut code, lhs, R10)?;
                        if rd == rl {
                            x64::alu_ri(&mut code, w64, 5, rd, imm);
                        } else if let Some(neg_imm) = imm.checked_neg() {
                            x64::lea_base_disp(&mut code, w64, rd, rl, neg_imm);
                        } else {
                            x64::mov_rr(&mut code, w64, rd, rl);
                            x64::alu_ri(&mut code, w64, 5, rd, imm);
                        }
                    } else {
                        let rl = load_gpr(&mut code, lhs, R10)?;
                        let rr = load_gpr(&mut code, rhs, R11)?;
                        if rd == rr && rd != rl {
                            x64::mov_rr(&mut code, w64, R11, rr);
                            x64::mov_rr(&mut code, w64, rd, rl);
                            x64::alu_rr(&mut code, w64, 0x29, rd, R11);
                        } else {
                            if rd != rl {
                                x64::mov_rr(&mut code, w64, rd, rl);
                            }
                            x64::alu_rr(&mut code, w64, 0x29, rd, rr);
                        }
                    }
                    if bits < 32 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Mul => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let (rd, sp) = dst_gpr(inst)?;
                    let w64 = bits != 32;
                    let imm_pair = if let Some(c) = at_opt(&const_u64, to_idx(rhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        Some((lhs, c))
                    } else if let Some(c) = at_opt(&const_u64, to_idx(lhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        Some((rhs, c))
                    } else {
                        None
                    };
                    if let Some((x, c)) = imm_pair {
                        let rx = load_gpr(&mut code, x, R10)?;
                        // 1-cycle `lea` for `*3`, `*5`, `*9`!
                        match c {
                            3 => x64::lea_sib(&mut code, w64, rd, rx, rx, 1, 0),
                            5 => x64::lea_sib(&mut code, w64, rd, rx, rx, 2, 0),
                            9 => x64::lea_sib(&mut code, w64, rd, rx, rx, 3, 0),
                            _ => x64::imul_rri(&mut code, w64, rd, rx, c),
                        }
                    } else {
                        let rl = load_gpr(&mut code, lhs, R10)?;
                        let rr = load_gpr(&mut code, rhs, R11)?;
                        if rd == rr && rd != rl {
                            x64::imul_rr(&mut code, w64, rd, rl);
                        } else {
                            if rd != rl {
                                x64::mov_rr(&mut code, w64, rd, rl);
                            }
                            x64::imul_rr(&mut code, w64, rd, rr);
                        }
                    }
                    if bits < 32 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::And | Op::Or | Op::Xor => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let (rd, sp) = dst_gpr(inst)?;
                    let w64 = bits != 32;
                    let (rr_op, ri_ext) = match op {
                        Op::And => (0x21u8, 4u8),
                        Op::Or => (0x09, 1),
                        _ => (0x31, 6),
                    };
                    let imm_pair = if let Some(c) = at_opt(&const_u64, to_idx(rhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        Some((lhs, c))
                    } else if let Some(c) = at_opt(&const_u64, to_idx(lhs)).and_then(|v| i32::try_from(v.cast_signed()).ok()) {
                        Some((rhs, c))
                    } else {
                        None
                    };
                    if let Some((x, c)) = imm_pair {
                        let rx = load_gpr(&mut code, x, R10)?;
                        if rd != rx {
                            x64::mov_rr(&mut code, w64, rd, rx);
                        }
                        x64::alu_ri(&mut code, w64, ri_ext, rd, c);
                    } else {
                        let rl = load_gpr(&mut code, lhs, R10)?;
                        let rr = load_gpr(&mut code, rhs, R11)?;
                        if rd == rr && rd != rl {
                            x64::alu_rr(&mut code, w64, rr_op, rd, rl);
                        } else {
                            if rd != rl {
                                x64::mov_rr(&mut code, w64, rd, rl);
                            }
                            x64::alu_rr(&mut code, w64, rr_op, rd, rr);
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Shl | Op::Lshr | Op::Ashr | Op::Rotl | Op::Rotr => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (lhs, rhs) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let (rd, sp) = dst_gpr(inst)?;
                    let mut w64 = bits != 32;
                    let ext = match op {
                        Op::Rotl => 0u8,
                        Op::Rotr => 1,
                        Op::Shl => 4,
                        Op::Lshr => 5,
                        _ => 7,
                    };
                    let mut rl = load_gpr(&mut code, lhs, R10)?;
                    // Below 32 bits the operation is at its own width, on a wider register:
                    // `ashr` shifts in the narrow sign (the value sign-extended first); a rotate
                    // turns the value repeated through 32 bits (its period, 8 or 16, divides 32),
                    // whose low bits are the narrow rotation by any count; an `i1` rotates to
                    // itself. A shift's count is the amount modulo the width (masked below).
                    let narrow_rotate = matches!(op, Op::Rotl | Op::Rotr) && bits < 32;
                    if bits < 32 && op == Op::Ashr {
                        if rl != R10 {
                            x64::mov_rr(&mut code, true, R10, rl);
                        }
                        sext_x64(&mut code, R10, bits);
                        rl = R10;
                    } else if narrow_rotate {
                        match bits {
                            8 => x64::imul_rri(&mut code, false, R10, rl, 0x0101_0101),
                            16 => x64::imul_rri(&mut code, false, R10, rl, 0x0001_0001),
                            _ => {
                                if rl != R10 {
                                    x64::mov_rr(&mut code, true, R10, rl);
                                }
                            }
                        }
                        rl = R10;
                        w64 = false;
                    }
                    let mask_count = bits < 32 && !narrow_rotate;
                    if narrow_rotate && bits == 1 {
                        if rd != rl {
                            x64::mov_rr(&mut code, true, rd, rl);
                        }
                    } else if let Some(k) = at_opt(&const_u64, to_idx(rhs)) {
                        let sh = u8_of(k & u64::from(bits - 1));
                        if rd != rl {
                            x64::mov_rr(&mut code, w64, rd, rl);
                        }
                        if sh > 0 {
                            x64::shift_ri(&mut code, w64, ext, rd, sh);
                        }
                    } else if has_bmi2 && matches!(op, Op::Shl | Op::Lshr | Op::Ashr) && (bits == 64 || bits == 32) {
                        // BMI2 3-operand variable shift (`shlx`/`shrx`/`sarx`) — ZERO `rcx` clobber!
                        let rr = load_gpr(&mut code, rhs, R11)?;
                        let pp = match op {
                            Op::Shl => 1u8,
                            Op::Ashr => 2,
                            _ => 3, // Op::Lshr
                        };
                        x64::bmi2_shiftx(&mut code, w64, pp, rd, rl, rr);
                    } else {
                        // Variable shift uses `CL`: `rcx` saved around it unless it is the
                        // destination, or holds the count and the count is used unmasked.
                        let rr = load_gpr(&mut code, rhs, R11)?;
                        let save_rcx = (rr != RCX || mask_count) && rd != RCX;
                        if save_rcx {
                            x64::push_r64(&mut code, RCX);
                        }
                        if rd == RCX {
                            x64::mov_rr(&mut code, true, R10, rl);
                            x64::mov_rr(&mut code, true, RCX, rr);
                            if mask_count {
                                x64::alu_ri(&mut code, false, 4, RCX, i32_of(bits - 1));
                            }
                            x64::shift_cl(&mut code, w64, ext, R10);
                            x64::mov_rr(&mut code, true, rd, R10);
                        } else {
                            if rd != rl {
                                x64::mov_rr(&mut code, true, rd, rl);
                            }
                            if rr != RCX {
                                x64::mov_rr(&mut code, true, RCX, rr);
                            }
                            if mask_count {
                                x64::alu_ri(&mut code, false, 4, RCX, i32_of(bits - 1));
                            }
                            x64::shift_cl(&mut code, w64, ext, rd);
                        }
                        if save_rcx {
                            x64::pop_r64(&mut code, RCX);
                        }
                    }
                    if bits < 32 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Udiv | Op::Urem | Op::Sdiv | Op::Srem | Op::Umulhi | Op::Smulhi => {
                    let at = to_idx(at_u32(view.data, inst));
                    let ra_v = at_u32(view.extra, at);
                    let rb_v = at_u32(view.extra, at + 1);
                    let (rd, sp) = dst_gpr(inst)?;
                    // Below 64 bits the high half is the exact product (at most 64 bits wide, of
                    // the zero- or sign-extended operands) brought down by the width, not the
                    // high register of a 64-bit `mul`, which is zero.
                    if bits < 64 && matches!(op, Op::Umulhi | Op::Smulhi) {
                        let ra = load_gpr(&mut code, ra_v, R10)?;
                        if ra != R10 {
                            x64::mov_rr(&mut code, true, R10, ra);
                        }
                        let rb = load_gpr(&mut code, rb_v, R11)?;
                        if rb != R11 {
                            x64::mov_rr(&mut code, true, R11, rb);
                        }
                        if op == Op::Smulhi {
                            sext_x64(&mut code, R10, bits);
                            sext_x64(&mut code, R11, bits);
                        }
                        x64::imul_rr(&mut code, true, R10, R11);
                        x64::shift_ri(&mut code, true, if op == Op::Smulhi { 7 } else { 5 }, R10, u8_of(bits));
                        if rd != R10 {
                            x64::mov_rr(&mut code, true, rd, R10);
                        }
                        narrow_x64(&mut code, rd, bits);
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                        inst += 1;
                        continue;
                    }
                    // BMI2 `mulx` fast path for `Umulhi` and Granlund–Montgomery magic `udiv`:
                    // saves ZERO `RAX` and touches ZERO `RFLAGS`!
                    if has_bmi2
                        && bits == 64
                        && (op == Op::Umulhi
                            || (op == Op::Udiv && at_opt(&const_u64, to_idx(rb_v)).and_then(compute_magic_udiv64).is_some()))
                    {
                        let save_rdx = rd != RDX;
                        if save_rdx {
                            x64::push_r64(&mut code, RDX);
                        }
                        let sp_adj = if save_rdx { 8i32 } else { 0i32 };
                        let load_adj_bmi2 = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, scratch: XReg| -> Result<XReg, TierError> {
                            match at_loc(&loc_of, to_idx(v)) {
                                X64Loc::Gpr(r) => Ok(r),
                                X64Loc::GprSpill(s) => {
                                    x64::load_disp(buf, 8, scratch, RSP, spill_off(spill_base.wrapping_add(sp_adj), s));
                                    Ok(scratch)
                                }
                                X64Loc::None => {
                                    x64::mov_imm64(buf, scratch, at_opt(&const_u64, to_idx(v)).unwrap_or(0));
                                    Ok(scratch)
                                }
                                _ => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "expected x64 GPR" }),
                            }
                        };
                        let mut ra = load_adj_bmi2(&mut code, ra_v, R10)?;
                        if op == Op::Umulhi {
                            let rb = load_adj_bmi2(&mut code, rb_v, R11)?;
                            if ra == RDX {
                                x64::bmi2_mulx(&mut code, R10, R11, rb);
                            } else if rb == RDX {
                                x64::bmi2_mulx(&mut code, R10, R11, ra);
                            } else {
                                x64::mov_rr(&mut code, true, RDX, ra);
                                x64::bmi2_mulx(&mut code, R10, R11, rb);
                            }
                        } else {
                            let plan = at_opt(&const_u64, to_idx(rb_v))
                                .and_then(compute_magic_udiv64)
                                .ok_or(TierError::Refused {
                                    tier: TIER,
                                    inst: Some(u32_of(inst)),
                                    what: "missing magic udiv64 plan",
                                })?;
                            if ra == RDX {
                                x64::mov_rr(&mut code, true, R10, RDX);
                                ra = R10;
                            }
                            match plan {
                                MagicUdiv64::CompareGe(d) => {
                                    x64::mov_imm64(&mut code, R11, d);
                                    x64::alu_rr(&mut code, true, 0x39, ra, R11);
                                    x64::setcc_zext(&mut code, Cc::Ae, R10);
                                }
                                MagicUdiv64::MulShift { magic, shift } => {
                                    x64::mov_imm64(&mut code, RDX, magic);
                                    x64::bmi2_mulx(&mut code, R10, R11, ra); // R10 = umulh(magic, ra)
                                    if shift > 0 {
                                        x64::shift_ri(&mut code, true, 5, R10, u8_of(shift));
                                    }
                                }
                                MagicUdiv64::MulAddShift { magic, post_shift } => {
                                    if ra != R10 {
                                        x64::mov_rr(&mut code, true, R10, ra);
                                    }
                                    x64::mov_imm64(&mut code, RDX, magic);
                                    x64::bmi2_mulx(&mut code, RDX, R11, R10); // RDX = q
                                    x64::alu_rr(&mut code, true, 0x29, R10, RDX); // R10 = ra - q
                                    x64::shift_ri(&mut code, true, 5, R10, 1); // >> 1
                                    x64::alu_rr(&mut code, true, 0x01, R10, RDX); // + q
                                    if post_shift > 0 {
                                        x64::shift_ri(&mut code, true, 5, R10, u8_of(post_shift));
                                    }
                                }
                            }
                        }
                        if save_rdx {
                            x64::pop_r64(&mut code, RDX);
                        }
                        if rd != R10 {
                            x64::mov_rr(&mut code, true, rd, R10);
                        }
                        if let Some(s) = sp {
                            x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                        }
                        inst += 1;
                        continue;
                    }
                    // Preserve `RAX` / `RDX` across fixed-register `mul`/`div`/`idiv` instructions!
                    let save_rax = rd != RAX;
                    let save_rdx = rd != RDX;
                    if save_rax {
                        x64::push_r64(&mut code, RAX);
                    }
                    if save_rdx {
                        x64::push_r64(&mut code, RDX);
                    }
                    // Note: stack pointer shifted by `(save_rax + save_rdx) * 8`!
                    let sp_adj = (if save_rax { 8i32 } else { 0i32 }) + (if save_rdx { 8i32 } else { 0i32 });
                    let load_adj = |buf: &mut Vec<u8, Alloc<'a>>, v: u32, scratch: XReg| -> Result<XReg, TierError> {
                        match at_loc(&loc_of, to_idx(v)) {
                            X64Loc::Gpr(r) => Ok(r),
                            X64Loc::GprSpill(s) => {
                                x64::load_disp(buf, 8, scratch, RSP, spill_off(spill_base.wrapping_add(sp_adj), s));
                                Ok(scratch)
                            }
                            X64Loc::None => {
                                x64::mov_imm64(buf, scratch, at_opt(&const_u64, to_idx(v)).unwrap_or(0));
                                Ok(scratch)
                            }
                            _ => Err(TierError::Refused { tier: TIER, inst: Some(v), what: "expected x64 GPR" }),
                        }
                    };
                    let ra = load_adj(&mut code, ra_v, R10)?;
                    if op == Op::Udiv && bits == 64 {
                        if let Some(plan) = at_opt(&const_u64, to_idx(rb_v)).and_then(compute_magic_udiv64) {
                            match plan {
                                MagicUdiv64::CompareGe(d) => {
                                    x64::mov_imm64(&mut code, R11, d);
                                    x64::alu_rr(&mut code, true, 0x39, ra, R11);
                                    x64::setcc_zext(&mut code, Cc::Ae, R10);
                                }
                                MagicUdiv64::MulShift { magic, shift } => {
                                    x64::mov_rr(&mut code, true, RAX, ra);
                                    x64::mov_imm64(&mut code, R11, magic);
                                    x64::mul_r64(&mut code, R11); // RDX = umulh(ra, magic)
                                    if shift > 0 {
                                        x64::shift_ri(&mut code, true, 5, RDX, u8_of(shift));
                                    }
                                    x64::mov_rr(&mut code, true, R10, RDX);
                                }
                                MagicUdiv64::MulAddShift { magic, post_shift } => {
                                    x64::mov_rr(&mut code, true, R10, ra);
                                    x64::mov_rr(&mut code, true, RAX, ra);
                                    x64::mov_imm64(&mut code, R11, magic);
                                    x64::mul_r64(&mut code, R11); // RDX = q
                                    x64::alu_rr(&mut code, true, 0x29, R10, RDX); // R10 = ra - q
                                    x64::shift_ri(&mut code, true, 5, R10, 1); // >> 1
                                    x64::alu_rr(&mut code, true, 0x01, R10, RDX); // + q
                                    if post_shift > 0 {
                                        x64::shift_ri(&mut code, true, 5, R10, u8_of(post_shift));
                                    }
                                }
                            }
                            if save_rdx {
                                x64::pop_r64(&mut code, RDX);
                            }
                            if save_rax {
                                x64::pop_r64(&mut code, RAX);
                            }
                            if rd != R10 {
                                x64::mov_rr(&mut code, true, rd, R10);
                            }
                            if let Some(s) = sp {
                                x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                            }
                            inst += 1;
                            continue;
                        }
                    }
                    let rb = load_adj(&mut code, rb_v, R11)?;
                    x64::mov_rr(&mut code, true, R11, rb);
                    x64::mov_rr(&mut code, true, RAX, ra);
                    match op {
                        Op::Umulhi => {
                            x64::mul_r64(&mut code, R11);
                            x64::mov_rr(&mut code, true, R10, RDX);
                        }
                        Op::Smulhi => {
                            x64::imul_1op_r64(&mut code, R11);
                            x64::mov_rr(&mut code, true, R10, RDX);
                        }
                        Op::Udiv | Op::Urem => {
                            x64::mov_imm64(&mut code, RDX, 0);
                            x64::div_r64(&mut code, R11);
                            x64::mov_rr(&mut code, true, R10, if op == Op::Udiv { RAX } else { RDX });
                        }
                        Op::Sdiv | Op::Srem => {
                            sext_x64(&mut code, RAX, bits);
                            sext_x64(&mut code, R11, bits);
                            if op == Op::Srem {
                                // Any `x % -1` is 0 (LIR's `srem`, as pass_x64/int.rs), where
                                // `idiv` faults on `MIN % -1` at 64 bits: `-1` skips it.
                                x64::alu_ri(&mut code, true, 7, R11, -1);
                                let not_minus_one = x64::jcc_rel32(&mut code, Cc::Ne);
                                x64::mov_imm64(&mut code, R10, 0);
                                let done = x64::jmp_rel32(&mut code);
                                let here = code.len();
                                patch_rel32(&mut code, not_minus_one, here);
                                x64::cqo(&mut code);
                                x64::idiv_r64(&mut code, R11);
                                x64::mov_rr(&mut code, true, R10, RDX);
                                let here = code.len();
                                patch_rel32(&mut code, done, here);
                            } else {
                                x64::cqo(&mut code);
                                x64::idiv_r64(&mut code, R11);
                                x64::mov_rr(&mut code, true, R10, RAX);
                            }
                        }
                        _ => {
                            return Err(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "unsupported x64 div/mulhi op",
                            });
                        }
                    }
                    if save_rdx {
                        x64::pop_r64(&mut code, RDX);
                    }
                    if save_rax {
                        x64::pop_r64(&mut code, RAX);
                    }
                    if rd != R10 {
                        x64::mov_rr(&mut code, true, rd, R10);
                    }
                    if bits < 64 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Umin | Op::Umax | Op::Smin | Op::Smax => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (rd, sp) = dst_gpr(inst)?;
                    let mut rl = load_gpr(&mut code, at_u32(view.extra, at), R10)?;
                    let mut rr = load_gpr(&mut code, at_u32(view.extra, at + 1), R11)?;
                    let cc = match op {
                        Op::Umin => Cc::A,
                        Op::Umax => Cc::B,
                        Op::Smin => Cc::G,
                        _ => Cc::L,
                    };
                    // Below 32 bits a signed order needs the operands sign-extended (they are
                    // kept zero-extended); the one chosen is narrowed back after.
                    let signed_narrow = matches!(op, Op::Smin | Op::Smax) && bits < 32;
                    if signed_narrow {
                        if rl != R10 {
                            x64::mov_rr(&mut code, true, R10, rl);
                        }
                        if rr != R11 {
                            x64::mov_rr(&mut code, true, R11, rr);
                        }
                        sext_x64(&mut code, R10, bits);
                        sext_x64(&mut code, R11, bits);
                        (rl, rr) = (R10, R11);
                    }
                    let w64 = bits != 32;
                    x64::alu_rr(&mut code, w64, 0x39, rl, rr);
                    if rd != rl {
                        x64::mov_rr(&mut code, w64, rd, rl);
                    }
                    x64::cmovcc(&mut code, w64, cc, rd, rr);
                    if signed_narrow {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Clz | Op::Ctz | Op::Popcnt | Op::Bswap | Op::Bitrev => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let rs = load_gpr(&mut code, at_u32(view.data, inst), R10)?;
                    let w64 = bits != 32;
                    match op {
                        // The base set (no LZCNT/BMI1/POPCNT): `bsr`/`bsf` leave the destination
                        // unspecified and set `ZF` for a zero source (Intel SDM Vol. 2A), so the
                        // zero answer comes by `cmovz`. The operand is zero-extended past its
                        // width, so one 64-bit scan serves every width.
                        Op::Clz if !counts.lzcnt => {
                            // clz = (bits - 1) - bsr(x); a zero source scans as -1, giving `bits`.
                            x64::mov_imm64(&mut code, R11, u64::MAX);
                            x64::bit_scan(&mut code, true, rd, rs);
                            x64::cmovcc(&mut code, true, Cc::E, rd, R11);
                            x64::neg_r(&mut code, true, rd);
                            x64::alu_ri(&mut code, true, 0, rd, i32_of(bits - 1));
                        }
                        Op::Ctz if !counts.tzcnt => {
                            x64::mov_imm64(&mut code, R11, u64::from(bits));
                            x64::bit_scan(&mut code, false, rd, rs);
                            x64::cmovcc(&mut code, true, Cc::E, rd, R11);
                        }
                        Op::Popcnt if !counts.popcnt => {
                            if rd != rs {
                                x64::mov_rr(&mut code, true, rd, rs);
                            }
                            x64_popcnt_swar(&mut code, rd);
                        }
                        Op::Clz => {
                            x64::lzcnt(&mut code, w64, rd, rs);
                            if bits < 32 {
                                x64::alu_ri(&mut code, true, 5, rd, i32_of(64 - bits));
                            }
                        }
                        // A zero below 32 bits counts to its width, not the register's: a stop
                        // bit at `bits` (`r11 = x | 1 << bits`) ends the scan there.
                        Op::Ctz if bits < 32 => {
                            x64::mov_rr(&mut code, false, R11, rs);
                            x64::alu_ri(&mut code, false, 1, R11, 1 << bits);
                            x64::tzcnt(&mut code, false, rd, R11);
                        }
                        Op::Ctz => x64::tzcnt(&mut code, w64, rd, rs),
                        Op::Popcnt => x64::popcnt(&mut code, w64, rd, rs),
                        Op::Bswap => {
                            if rd != rs {
                                x64::mov_rr(&mut code, w64, rd, rs);
                            }
                            if bits == 64 || bits == 32 {
                                x64::bswap(&mut code, bits == 64, rd);
                            } else if bits == 16 {
                                // The two bytes reversed at the top of 32 bits, brought down.
                                x64::bswap(&mut code, false, rd);
                                x64::shift_ri(&mut code, false, 5, rd, 16);
                            }
                        }
                        Op::Bitrev => {
                            // The bytes reversed as `bswap` does, then the bits inside each byte
                            // (`x64_bitrev_in_bytes`). The value is zero-extended, and a swap
                            // keeps each byte's bits in that byte, so the 64-bit steps serve
                            // every width; an `i1` is itself.
                            if rd != rs {
                                x64::mov_rr(&mut code, true, rd, rs);
                            }
                            if bits >= 8 {
                                if bits == 64 || bits == 32 {
                                    x64::bswap(&mut code, bits == 64, rd);
                                } else if bits == 16 {
                                    x64::bswap(&mut code, false, rd);
                                    x64::shift_ri(&mut code, false, 5, rd, 16);
                                }
                                x64_bitrev_in_bytes(&mut code, rd);
                            }
                        }
                        _ => {
                            return Err(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "unsupported x64 bitop",
                            });
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Icmp => {
                    let at = to_idx(at_u32(view.data, inst));
                    let cond = IntCond::from_word(at_u32(view.extra, at)).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "invalid x86-64 icmp cond",
                    })?;
                    let (a, bv) = (at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                    let (rd, sp) = dst_gpr(inst)?;
                    let cc = emit_cmp_x64(&mut code, cond, a, bv, ty_at(view.tys, to_idx(a)))?;
                    x64::setcc_zext(&mut code, cc, rd);
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Fcmp => {
                    let at = to_idx(at_u32(view.data, inst));
                    let cond = FloatCond::from_word(at_u32(view.extra, at)).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "invalid x86-64 fcmp cond",
                    })?;
                    let (a, bv) = (at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                    let double = is_fp_ty(ty_at(view.tys, to_idx(a))).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "non-fp x86-64 fcmp",
                    })?;
                    let (rd, sp) = dst_gpr(inst)?;
                    match cond {
                        FloatCond::False => x64::mov_imm64(&mut code, rd, 0),
                        FloatCond::True => x64::mov_imm64(&mut code, rd, 1),
                        _ => {
                            let va = load_xmm(&mut code, a, double, XMM14)?;
                            let vb = load_xmm(&mut code, bv, double, XMM15)?;
                            // `ucomisd`/`ucomiss` sets ZF=PF=CF=1 on NaN; swap operands for `<`/`<=`
                            // so `A` (`CF=0 && ZF=0`) and `Ae` (`CF=0`) automatically reject NaN!
                            match cond {
                                FloatCond::Ogt => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::A, rd);
                                }
                                FloatCond::Oge => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::Ae, rd);
                                }
                                FloatCond::Olt => {
                                    x64::ucomis(&mut code, double, vb, va);
                                    x64::setcc_zext(&mut code, Cc::A, rd);
                                }
                                FloatCond::Ole => {
                                    x64::ucomis(&mut code, double, vb, va);
                                    x64::setcc_zext(&mut code, Cc::Ae, rd);
                                }
                                FloatCond::Oeq => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::E, rd);
                                    x64::setcc_zext(&mut code, Cc::Np, R11);
                                    x64::alu_rr(&mut code, false, 0x21, rd, R11);
                                }
                                FloatCond::One => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::Ne, rd);
                                    x64::setcc_zext(&mut code, Cc::Np, R11);
                                    x64::alu_rr(&mut code, false, 0x21, rd, R11);
                                }
                                FloatCond::Ord => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::Np, rd);
                                }
                                FloatCond::Uno => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::P, rd);
                                }
                                FloatCond::Ueq => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::E, rd);
                                }
                                FloatCond::Une => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::Ne, rd);
                                    x64::setcc_zext(&mut code, Cc::P, R11);
                                    x64::alu_rr(&mut code, false, 0x09, rd, R11);
                                }
                                FloatCond::Ult => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::B, rd);
                                }
                                FloatCond::Ule => {
                                    x64::ucomis(&mut code, double, va, vb);
                                    x64::setcc_zext(&mut code, Cc::Be, rd);
                                }
                                FloatCond::Ugt => {
                                    x64::ucomis(&mut code, double, vb, va);
                                    x64::setcc_zext(&mut code, Cc::B, rd);
                                }
                                FloatCond::Uge => {
                                    x64::ucomis(&mut code, double, vb, va);
                                    x64::setcc_zext(&mut code, Cc::Be, rd);
                                }
                                FloatCond::False | FloatCond::True => {}
                            }
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Select => {
                    let at = to_idx(at_u32(view.data, inst));
                    let (t, f) = (at_u32(view.extra, at + 1), at_u32(view.extra, at + 2));
                    let (rd, sp) = dst_gpr(inst)?;
                    let cc = match at_fusion(&fusion, inst) {
                        X64Fusion::CmpSelect { cond, a, b: bv, op_ty } => emit_cmp_x64(&mut code, cond, a, bv, op_ty)?,
                        _ => {
                            let rc = load_gpr(&mut code, at_u32(view.extra, at), R10)?;
                            x64::test_rr(&mut code, false, rc, rc);
                            Cc::Ne
                        }
                    };
                    let rt = load_gpr(&mut code, t, R10)?;
                    let rf = load_gpr(&mut code, f, R11)?;
                    // `rd = if cc { rt } else { rf }` -> `mov rd, rf; cmovcc rd, rt`!
                    if rd == rt && rd != rf {
                        x64::cmovcc(&mut code, true, cc.invert(), rd, rf);
                    } else {
                        if rd != rf {
                            x64::mov_rr(&mut code, true, rd, rf);
                        }
                        x64::cmovcc(&mut code, true, cc, rd, rt);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Zext | Op::Trunc => {
                    let (rd, sp) = dst_gpr(inst)?;
                    let rs = load_gpr(&mut code, at_u32(view.data, inst), R10)?;
                    if rd != rs {
                        x64::mov_rr(&mut code, true, rd, rs);
                    }
                    narrow_x64(&mut code, rd, bits);
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Sext => {
                    let src_v = at_u32(view.data, inst);
                    let src_bits = ty_at(view.tys, to_idx(src_v)).bits(64);
                    let (rd, sp) = dst_gpr(inst)?;
                    let rs = load_gpr(&mut code, src_v, R10)?;
                    match src_bits {
                        8 => x64::movsx_b(&mut code, rd, rs),
                        16 => x64::movsx_w(&mut code, rd, rs),
                        32 => x64::movsxd(&mut code, rd, rs),
                        _ => {
                            // An `i1`: 0 or all ones (its one bit negated).
                            if rd != rs {
                                x64::mov_rr(&mut code, true, rd, rs);
                            }
                            sext_x64(&mut code, rd, src_bits);
                        }
                    }
                    if bits < 64 {
                        narrow_x64(&mut code, rd, bits);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Sqrt | Op::Fneg | Op::Fabs | Op::Fcopysign | Op::Fpext | Op::Fptrunc | Op::SitoFp | Op::UitoFp => {
                    // Float results (pass_x64/float.rs's sequences, in the scratch registers).
                    let double = fp_ty.ok_or(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-fp x86-64 fp op" })?;
                    let (vd, sp) = dst_xmm(inst)?;
                    let (a_v, b_v) = if op == Op::Fcopysign {
                        let at = to_idx(at_u32(view.data, inst));
                        (at_u32(view.extra, at), Some(at_u32(view.extra, at + 1)))
                    } else {
                        (at_u32(view.data, inst), None)
                    };
                    match op {
                        Op::Sqrt => {
                            let va = load_xmm(&mut code, a_v, double, XMM14)?;
                            x64::fp_bin(&mut code, double, 0x51, vd, va);
                        }
                        Op::Fneg | Op::Fabs | Op::Fcopysign => {
                            // On the bits: the sign flipped, cleared, or the second's taken.
                            let va = load_xmm(&mut code, a_v, double, XMM14)?;
                            x64::mov_xmm_to_gpr(&mut code, double, R10, va);
                            let sign_at = if double { 63 } else { 31 };
                            if op == Op::Fneg {
                                x64::mov_imm64(&mut code, R11, 1u64 << sign_at);
                                x64::alu_rr(&mut code, true, 0x31, R10, R11);
                            } else {
                                // |a|: the sign bit shifted out and back as zero (the bits of an
                                // `f32` are zero-extended past 32).
                                x64::shift_ri(&mut code, true, 4, R10, 64 - sign_at);
                                x64::shift_ri(&mut code, true, 5, R10, 64 - sign_at);
                                if let Some(b_v) = b_v {
                                    let vb = load_xmm(&mut code, b_v, double, XMM15)?;
                                    x64::mov_xmm_to_gpr(&mut code, double, R11, vb);
                                    x64::shift_ri(&mut code, true, 5, R11, sign_at);
                                    x64::shift_ri(&mut code, true, 4, R11, sign_at);
                                    x64::alu_rr(&mut code, true, 0x09, R10, R11);
                                }
                            }
                            x64::mov_gpr_to_xmm(&mut code, double, vd, R10);
                        }
                        Op::Fpext | Op::Fptrunc => {
                            let from = is_fp_ty(ty_at(view.tys, to_idx(a_v))).ok_or(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "an x86-64 fpext/fptrunc of no float",
                            })?;
                            if from == double || double != (op == Op::Fpext) {
                                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "x86-64 fpext/fptrunc not between f32 and f64" });
                            }
                            let va = load_xmm(&mut code, a_v, from, XMM14)?;
                            // `cvtss2sd`/`cvtsd2ss`: the prefix names the source's width.
                            x64::fp_bin(&mut code, from, 0x5a, vd, va);
                        }
                        _ => {
                            let w = ty_at(view.tys, to_idx(a_v)).bits(64);
                            if w > 64 {
                                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 int-to-float past 64 bits" });
                            }
                            let ra = load_gpr(&mut code, a_v, R10)?;
                            if ra != R10 {
                                x64::mov_rr(&mut code, true, R10, ra);
                            }
                            if op == Op::SitoFp {
                                sext_x64(&mut code, R10, w);
                                x64::cvtsi2f(&mut code, double, vd, R10);
                            } else if w < 64 {
                                // Zero-extended below 64 bits: the signed conversion is exact.
                                x64::cvtsi2f(&mut code, double, vd, R10);
                            } else {
                                // Top bit clear: as signed. Set: `(x >> 1) | (x & 1)` (the lost
                                // bit kept for rounding), converted, doubled.
                                x64::test_rr(&mut code, true, R10, R10);
                                let big = x64::jcc_rel32(&mut code, Cc::L);
                                x64::cvtsi2f(&mut code, double, vd, R10);
                                let done = x64::jmp_rel32(&mut code);
                                let here = code.len();
                                patch_rel32(&mut code, big, here);
                                x64::mov_rr(&mut code, true, R11, R10);
                                x64::alu_ri(&mut code, true, 4, R11, 1);
                                x64::shift_ri(&mut code, true, 5, R10, 1);
                                x64::alu_rr(&mut code, true, 0x09, R10, R11);
                                x64::cvtsi2f(&mut code, double, vd, R10);
                                x64::fp_bin(&mut code, double, 0x58, vd, vd);
                                let here = code.len();
                                patch_rel32(&mut code, done, here);
                            }
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Floor | Op::Ceil | Op::Ftrunc | Op::Nearest | Op::Fround => {
                    // pass_x64/float.rs `round` in two GPRs and two XMMs (the base set has no
                    // SSE4.1 `roundsd`): on `|x|` as an `f64` (an `f32` widened exactly), `x`'s
                    // bits kept in `r10` for its sign; `|x| >= 2^52`, an infinity or a NaN is
                    // `x` itself.
                    let double = fp_ty.ok_or(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-fp x86-64 fp op" })?;
                    let a_v = at_u32(view.data, inst);
                    let va = load_xmm(&mut code, a_v, double, XMM14)?;
                    if double {
                        if va != XMM14 {
                            x64::movfp_rr(&mut code, true, XMM14, va);
                        }
                    } else {
                        x64::fp_bin(&mut code, false, 0x5a, XMM14, va);
                    }
                    let land = |code: &mut Vec<u8, Alloc<'a>>, at: usize| {
                        let here = code.len();
                        patch_rel32(code, at, here);
                    };
                    x64::mov_xmm_to_gpr(&mut code, true, R10, XMM14);
                    // The biased exponent of |x|: 1075 is 2^52's.
                    x64::mov_rr(&mut code, true, R11, R10);
                    x64::shift_ri(&mut code, true, 4, R11, 1);
                    x64::shift_ri(&mut code, true, 5, R11, 53);
                    x64::alu_ri(&mut code, true, 7, R11, 1075);
                    let keep = x64::jcc_rel32(&mut code, Cc::Ae);
                    // xmm14 = |x|.
                    x64::mov_rr(&mut code, true, R11, R10);
                    x64::shift_ri(&mut code, true, 4, R11, 1);
                    x64::shift_ri(&mut code, true, 5, R11, 1);
                    x64::mov_gpr_to_xmm(&mut code, true, XMM14, R11);
                    if op == Op::Nearest {
                        // |x| + 2^52 - 2^52 rounds to the nearest, ties to even (the default
                        // rounding mode).
                        x64::mov_imm64(&mut code, R11, (1023 + 52) << 52);
                        x64::mov_gpr_to_xmm(&mut code, true, XMM15, R11);
                        x64::fp_bin(&mut code, true, 0x58, XMM14, XMM15);
                        x64::fp_bin(&mut code, true, 0x5c, XMM14, XMM15);
                        x64::mov_xmm_to_gpr(&mut code, true, R11, XMM14);
                    } else {
                        // t = trunc(|x|) in r11 and xmm15 (exact: below 2^52).
                        x64::cvttsd2si(&mut code, R11, XMM14);
                        x64::cvtsi2f(&mut code, true, XMM15, R11);
                        let mut skips: [usize; 2] = [0; 2];
                        let mut n = 0;
                        match op {
                            Op::Floor | Op::Ceil => {
                                // A step away from zero when |x| is past t and x is on the
                                // mode's side: `floor` a negative, `ceil` a positive.
                                x64::test_rr(&mut code, true, R10, R10);
                                skips[n] = x64::jcc_rel32(&mut code, if op == Op::Floor { Cc::Ge } else { Cc::L });
                                n += 1;
                                x64::ucomis(&mut code, true, XMM15, XMM14);
                                skips[n] = x64::jcc_rel32(&mut code, Cc::Ae);
                                n += 1;
                            }
                            Op::Fround => {
                                // A step away from zero when |x| - t >= 0.5 (exact: both below
                                // 2^52): below 1, that is an exponent of 0.5's, 1022.
                                x64::fp_bin(&mut code, true, 0x5c, XMM14, XMM15);
                                x64::mov_xmm_to_gpr(&mut code, true, R11, XMM14);
                                x64::shift_ri(&mut code, true, 5, R11, 52);
                                x64::alu_ri(&mut code, true, 7, R11, 1022);
                                skips[n] = x64::jcc_rel32(&mut code, Cc::B);
                                n += 1;
                                x64::cvttsd2si(&mut code, R11, XMM15);
                            }
                            _ => {}
                        }
                        if n > 0 {
                            x64::alu_ri(&mut code, true, 0, R11, 1);
                            x64::cvtsi2f(&mut code, true, XMM15, R11);
                            for &at in &skips[..n] {
                                land(&mut code, at);
                            }
                        }
                        x64::mov_xmm_to_gpr(&mut code, true, R11, XMM15);
                    }
                    // x's sign onto the integral magnitude.
                    x64::shift_ri(&mut code, true, 5, R10, 63);
                    x64::shift_ri(&mut code, true, 4, R10, 63);
                    x64::alu_rr(&mut code, true, 0x09, R10, R11);
                    land(&mut code, keep);
                    let (vd, sp) = dst_xmm(inst)?;
                    x64::mov_gpr_to_xmm(&mut code, true, vd, R10);
                    if !double {
                        // Exact: an integral value of an `f32`'s magnitude, or the `f32` itself.
                        x64::fp_bin(&mut code, true, 0x5a, vd, vd);
                    }
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                }
                op @ (Op::Frem | Op::Fma) if op == Op::Frem || !has_fma => {
                    // C's `fmod`/`fmodf`, `fma`/`fmaf` (the base set has no fused multiply-add):
                    // the operands in `xmm0`.., the answer back in `xmm0`; a call position.
                    let double = fp_ty.ok_or(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-fp x86-64 fp op" })?;
                    let routine = match (op, double) {
                        (Op::Frem, true) => crate::Routine::Fmod,
                        (Op::Frem, false) => crate::Routine::Fmodf,
                        (_, true) => crate::Routine::Fma,
                        (_, false) => crate::Routine::Fmaf,
                    };
                    let at = to_idx(at_u32(view.data, inst));
                    xmm_moves.clear();
                    for k in 0..if op == Op::Frem { 2 } else { 3 } {
                        let v = to_idx(at_u32(view.extra, at + k));
                        xmm_moves.push((X64Loc::Xmm(u8_of(k)), at_loc(&loc_of, v)));
                    }
                    emit_parallel_x64_xmm(&mut code, &mut xmm_moves, spill_base, has_ymm);
                    // The routine never unwinds: no row (pass_x64.rs `call_routine` makes none).
                    let _ = call_x64_c_routine(&mut code, &mut out, call_mode, routine.symbol());
                    match loc {
                        X64Loc::Xmm(d) if d != 0 => x64::movfp_rr(&mut code, double, d, 0),
                        X64Loc::XmmSpill(s) => x64::store_fp_disp(&mut code, double, 0, RSP, spill_off(spill_base, s)),
                        _ => {}
                    }
                }
                Op::UaddSat | Op::SaddSat | Op::UsubSat | Op::SsubSat => {
                    // At the top of 64 bits a narrower add or sub carries and overflows exactly
                    // as at its own width; the answer shifted back down is zero-extended.
                    let at = to_idx(at_u32(view.data, inst));
                    let (a_v, b_v) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let ra = load_gpr(&mut code, a_v, R10)?;
                    if ra != R10 {
                        x64::mov_rr(&mut code, true, R10, ra);
                    }
                    let rb = load_gpr(&mut code, b_v, R11)?;
                    if rb != R11 {
                        x64::mov_rr(&mut code, true, R11, rb);
                    }
                    let s = u8_of(64 - bits);
                    if s > 0 {
                        x64::shift_ri(&mut code, true, 4, R10, s);
                        x64::shift_ri(&mut code, true, 4, R11, s);
                    }
                    let add = matches!(op, Op::UaddSat | Op::SaddSat);
                    x64::alu_rr(&mut code, true, if add { 0x01 } else { 0x29 }, R10, R11);
                    match op {
                        Op::UaddSat | Op::UsubSat => {
                            // r11 = all ones on a carry or borrow: the sum's bits all set, the
                            // difference's all cleared.
                            x64::sbb_rr(&mut code, R11, R11);
                            if add {
                                x64::alu_rr(&mut code, true, 0x09, R10, R11);
                            } else {
                                x64::not_r(&mut code, true, R11);
                                x64::alu_rr(&mut code, true, 0x21, R10, R11);
                            }
                        }
                        _ => {
                            // On overflow the result's sign is the true one's opposite: MAX for
                            // a negative result, MIN for a positive one.
                            let fine = x64::jcc_rel32(&mut code, Cc::No);
                            x64::shift_ri(&mut code, true, 7, R10, 63);
                            x64::mov_imm64(&mut code, R11, 1 << 63);
                            x64::alu_rr(&mut code, true, 0x31, R10, R11);
                            let here = code.len();
                            patch_rel32(&mut code, fine, here);
                        }
                    }
                    if s > 0 {
                        x64::shift_ri(&mut code, true, 5, R10, s);
                    }
                    let (rd, sp) = dst_gpr(inst)?;
                    if rd != R10 {
                        x64::mov_rr(&mut code, true, rd, R10);
                    }
                    if let Some(sl) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, sl));
                    }
                }
                Op::FptoSi | Op::FptoUi => {
                    // Saturating (Rust's `as`), NaN 0 (pass_x64/float.rs `to_i64`/`to_u64`): the
                    // float widened to `f64` in `xmm14`, the answer made in `r10`.
                    let a_v = at_u32(view.data, inst);
                    let from = is_fp_ty(ty_at(view.tys, to_idx(a_v))).ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "an x86-64 float-to-int of no float",
                    })?;
                    let w = bits;
                    if !matches!(w, 8 | 16 | 32 | 64) {
                        return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 float-to-int of other than 8, 16, 32 or 64 bits" });
                    }
                    let va = load_xmm(&mut code, a_v, from, XMM14)?;
                    if from {
                        if va != XMM14 {
                            x64::movfp_rr(&mut code, true, XMM14, va);
                        }
                    } else {
                        x64::fp_bin(&mut code, false, 0x5a, XMM14, va);
                    }
                    let land = |code: &mut Vec<u8, Alloc<'a>>, at: usize| {
                        let here = code.len();
                        patch_rel32(code, at, here);
                    };
                    x64::ucomis(&mut code, true, XMM14, XMM14);
                    let nan = x64::jcc_rel32(&mut code, Cc::P);
                    if op == Op::FptoUi && w == 64 {
                        x64::mov_imm64(&mut code, R11, (1023 + 63) << 52);
                        x64::mov_gpr_to_xmm(&mut code, true, XMM15, R11);
                        x64::ucomis(&mut code, true, XMM14, XMM15);
                        let big = x64::jcc_rel32(&mut code, Cc::Ae);
                        // Below 2^63: as signed; a negative answer (x <= -1) is 0.
                        x64::cvttsd2si(&mut code, R10, XMM14);
                        x64::test_rr(&mut code, true, R10, R10);
                        let done_small = x64::jcc_rel32(&mut code, Cc::Ge);
                        let zero_neg = x64::jmp_rel32(&mut code);
                        // 2^63 and up: x - 2^63 converted, its top bit set; at 2^64 and up the
                        // conversion is out of range (`1 << 63`): MAX.
                        land(&mut code, big);
                        x64::fp_bin(&mut code, true, 0x5c, XMM14, XMM15);
                        x64::cvttsd2si(&mut code, R10, XMM14);
                        x64::test_rr(&mut code, true, R10, R10);
                        let past = x64::jcc_rel32(&mut code, Cc::L);
                        x64::mov_imm64(&mut code, R11, 1 << 63);
                        x64::alu_rr(&mut code, true, 0x09, R10, R11);
                        let done_big = x64::jmp_rel32(&mut code);
                        land(&mut code, past);
                        x64::mov_imm64(&mut code, R10, u64::MAX);
                        let done_past = x64::jmp_rel32(&mut code);
                        land(&mut code, nan);
                        land(&mut code, zero_neg);
                        x64::mov_imm64(&mut code, R10, 0);
                        land(&mut code, done_small);
                        land(&mut code, done_big);
                        land(&mut code, done_past);
                    } else {
                        x64::cvttsd2si(&mut code, R10, XMM14);
                        // `1 << 63` is MIN, or out of range: past MAX when x is positive.
                        x64::mov_imm64(&mut code, R11, 1 << 63);
                        x64::alu_rr(&mut code, true, 0x39, R10, R11);
                        let in_range = x64::jcc_rel32(&mut code, Cc::Ne);
                        x64::mov_xmm_to_gpr(&mut code, true, R11, XMM14);
                        x64::test_rr(&mut code, true, R11, R11);
                        let negative = x64::jcc_rel32(&mut code, Cc::L);
                        x64::mov_imm64(&mut code, R10, i64::MAX.cast_unsigned());
                        let done = x64::jmp_rel32(&mut code);
                        land(&mut code, nan);
                        x64::mov_imm64(&mut code, R10, 0);
                        land(&mut code, in_range);
                        land(&mut code, negative);
                        land(&mut code, done);
                        if w < 64 {
                            // Clamped to the narrower type's range.
                            let ones = |n: u32| (1u64 << n) - 1;
                            let (max, min) = if op == Op::FptoSi { (ones(w - 1), !ones(w - 1)) } else { (ones(w), 0) };
                            x64::mov_imm64(&mut code, R11, max);
                            x64::alu_rr(&mut code, true, 0x39, R10, R11);
                            x64::cmovcc(&mut code, true, Cc::G, R10, R11);
                            x64::mov_imm64(&mut code, R11, min);
                            x64::alu_rr(&mut code, true, 0x39, R10, R11);
                            x64::cmovcc(&mut code, true, Cc::L, R10, R11);
                        }
                    }
                    narrow_x64(&mut code, R10, w);
                    let (rd, sp) = dst_gpr(inst)?;
                    if rd != R10 {
                        x64::mov_rr(&mut code, true, rd, R10);
                    }
                    if let Some(s) = sp {
                        x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::FminNum | Op::FmaxNum | Op::Fminimum | Op::Fmaximum => {
                    // pass_x64/float.rs `min_max`: `a` in `xmm14`, `b` in `xmm15`, the answer's
                    // bits made in `r10`.
                    let double = fp_ty.ok_or(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "non-fp x86-64 fp op" })?;
                    let at = to_idx(at_u32(view.data, inst));
                    let (a_v, b_v) = (at_u32(view.extra, at), at_u32(view.extra, at + 1));
                    let va = load_xmm(&mut code, a_v, double, XMM14)?;
                    if va != XMM14 {
                        x64::movfp_rr(&mut code, double, XMM14, va);
                    }
                    let vb = load_xmm(&mut code, b_v, double, XMM15)?;
                    if vb != XMM15 {
                        x64::movfp_rr(&mut code, double, XMM15, vb);
                    }
                    let land = |code: &mut Vec<u8, Alloc<'a>>, at: usize| {
                        let here = code.len();
                        patch_rel32(code, at, here);
                    };
                    let min = matches!(op, Op::FminNum | Op::Fminimum);
                    let (mut take_a, mut take_b): ([usize; 2], [usize; 2]) = ([0; 2], [0; 2]);
                    let (mut na, mut nb) = (0, 0);
                    let mut nan = None;
                    if matches!(op, Op::FminNum | Op::FmaxNum) {
                        // A NaN gives the other (both NaN: the second, a NaN).
                        x64::ucomis(&mut code, double, XMM14, XMM14);
                        take_b[nb] = x64::jcc_rel32(&mut code, Cc::P);
                        nb += 1;
                        x64::ucomis(&mut code, double, XMM15, XMM15);
                        take_a[na] = x64::jcc_rel32(&mut code, Cc::P);
                        na += 1;
                        x64::ucomis(&mut code, double, XMM14, XMM15);
                    } else {
                        x64::ucomis(&mut code, double, XMM14, XMM15);
                        nan = Some(x64::jcc_rel32(&mut code, Cc::P));
                    }
                    // Ordered from here.
                    let differ = x64::jcc_rel32(&mut code, Cc::Ne);
                    // Equal: only `+0.0` and `-0.0` differ in bits.
                    x64::mov_xmm_to_gpr(&mut code, double, R10, XMM14);
                    x64::mov_xmm_to_gpr(&mut code, double, R11, XMM15);
                    x64::alu_rr(&mut code, true, if min { 0x09 } else { 0x21 }, R10, R11);
                    let done_equal = x64::jmp_rel32(&mut code);
                    land(&mut code, differ);
                    // The flags still `ucomis a, b`'s: a minimum takes b when a is above it.
                    take_b[nb] = x64::jcc_rel32(&mut code, if min { Cc::A } else { Cc::B });
                    nb += 1;
                    for &at in &take_a[..na] {
                        land(&mut code, at);
                    }
                    x64::mov_xmm_to_gpr(&mut code, double, R10, XMM14);
                    let done_a = x64::jmp_rel32(&mut code);
                    for &at in &take_b[..nb] {
                        land(&mut code, at);
                    }
                    x64::mov_xmm_to_gpr(&mut code, double, R10, XMM15);
                    let mut done_b = None;
                    if let Some(nan) = nan {
                        done_b = Some(x64::jmp_rel32(&mut code));
                        // A NaN operand: a NaN (the sum of the two is one, quiet).
                        land(&mut code, nan);
                        x64::fp_bin(&mut code, double, 0x58, XMM14, XMM15);
                        x64::mov_xmm_to_gpr(&mut code, double, R10, XMM14);
                    }
                    land(&mut code, done_equal);
                    land(&mut code, done_a);
                    if let Some(at) = done_b {
                        land(&mut code, at);
                    }
                    let (vd, sp) = dst_xmm(inst)?;
                    x64::mov_gpr_to_xmm(&mut code, double, vd, R10);
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Fadd | Op::Fsub | Op::Fmul | Op::Fdiv | Op::Fma | Op::Fmuladd => {
                    let double = fp_ty.ok_or(TierError::Refused {
                        tier: TIER,
                        inst: Some(u32_of(inst)),
                        what: "non-fp x86-64 fp op",
                    })?;
                    let (vd, sp) = dst_xmm(inst)?;
                    let at = to_idx(at_u32(view.data, inst));
                    let fma_ops = match (op, at_fusion(&fusion, inst)) {
                        (Op::Fma | Op::Fmuladd, _) if has_fma => {
                            Some((at_u32(view.extra, at), at_u32(view.extra, at + 1), at_u32(view.extra, at + 2)))
                        }
                        (Op::Fadd, X64Fusion::Fma { a, b, acc }) => Some((a, b, acc)),
                        _ => None,
                    };
                    if let Some((a_v, b_v, c_v)) = fma_ops {
                        let loc_a = at_loc(&loc_of, to_idx(a_v));
                        let loc_b = at_loc(&loc_of, to_idx(b_v));
                        let loc_c = at_loc(&loc_of, to_idx(c_v));
                        if let (X64Loc::XmmSpill(sb), true) = (loc_b, sp.is_some() && !matches!(loc_a, X64Loc::Xmm(_)) && !matches!(loc_c, X64Loc::Xmm(_))) {
                            let vc = load_xmm(&mut code, c_v, double, XMM14)?;
                            if vc != vd {
                                x64::movfp_rr(&mut code, double, vd, vc);
                            }
                            let va = load_xmm(&mut code, a_v, double, XMM15)?;
                            x64::fma3_vfmadd231_mem(&mut code, double, false, vd, va, RSP, spill_off(spill_base, sb));
                        } else {
                            let va = load_xmm(&mut code, a_v, double, XMM14)?;
                            let vb = load_xmm(&mut code, b_v, double, XMM15)?;
                            let vc = match loc_c {
                                X64Loc::Xmm(r) => r,
                                _ => {
                                    let dst_c = if vd != va && vd != vb { vd } else if va != XMM14 && vb != XMM14 { XMM14 } else { XMM15 };
                                    load_xmm(&mut code, c_v, double, dst_c)?
                                }
                            };
                            if vd == vc {
                                x64::fma3_vfmadd231(&mut code, double, false, vd, va, vb);
                            } else if vd == va {
                                x64::fma3_vfmadd213(&mut code, double, false, vd, vb, vc);
                            } else if vd == vb {
                                x64::fma3_vfmadd213(&mut code, double, false, vd, va, vc);
                            } else {
                                x64::movfp_rr(&mut code, double, vd, vc);
                                x64::fma3_vfmadd231(&mut code, double, false, vd, va, vb);
                            }
                        }
                    } else if op == Op::Fmuladd {
                        let va = load_xmm(&mut code, at_u32(view.extra, at), double, XMM14)?;
                        let vb = load_xmm(&mut code, at_u32(view.extra, at + 1), double, XMM15)?;
                        if va != XMM14 {
                            x64::movfp_rr(&mut code, double, XMM14, va);
                        }
                        x64::fp_bin(&mut code, double, 0x59, XMM14, vb);
                        let vc = load_xmm(&mut code, at_u32(view.extra, at + 2), double, XMM15)?;
                        x64::fp_bin(&mut code, double, 0x58, XMM14, vc);
                        if vd != XMM14 {
                            x64::movfp_rr(&mut code, double, vd, XMM14);
                        }
                    } else {
                        let va = load_xmm(&mut code, at_u32(view.extra, at), double, XMM14)?;
                        let vb = load_xmm(&mut code, at_u32(view.extra, at + 1), double, XMM15)?;
                        let opc = match op {
                            Op::Fadd => 0x58u8,
                            Op::Fmul => 0x59,
                            Op::Fsub => 0x5c,
                            _ => 0x5e,
                        };
                        if vd == vb && vd != va {
                            x64::movfp_rr(&mut code, double, XMM15, vb);
                            x64::movfp_rr(&mut code, double, vd, va);
                            x64::fp_bin(&mut code, double, opc, vd, XMM15);
                        } else {
                            if vd != va {
                                x64::movfp_rr(&mut code, double, vd, va);
                            }
                            x64::fp_bin(&mut code, double, opc, vd, vb);
                        }
                    }
                    if let Some(s) = sp {
                        x64::store_fp_disp(&mut code, double, vd, RSP, spill_off(spill_base, s));
                    }
                }
                Op::Bitcast => {
                    let src_v = at_u32(view.data, inst);
                    let src_fp = is_fp_ty(ty_at(view.tys, to_idx(src_v)));
                    match (src_fp, fp_ty) {
                        (Some(d), None) => {
                            let (rd, sp) = dst_gpr(inst)?;
                            let vs = load_xmm(&mut code, src_v, d, XMM14)?;
                            x64::mov_xmm_to_gpr(&mut code, d, rd, vs);
                            if let Some(s) = sp {
                                x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                            }
                        }
                        (None, Some(d)) => {
                            let (vd, sp) = dst_xmm(inst)?;
                            let rs = load_gpr(&mut code, src_v, R10)?;
                            x64::mov_gpr_to_xmm(&mut code, d, vd, rs);
                            if let Some(s) = sp {
                                x64::store_fp_disp(&mut code, d, vd, RSP, spill_off(spill_base, s));
                            }
                        }
                        _ => {
                            let (rd, sp) = dst_gpr(inst)?;
                            let rs = load_gpr(&mut code, src_v, R10)?;
                            if rd != rs {
                                x64::mov_rr(&mut code, true, rd, rs);
                            }
                            if let Some(s) = sp {
                                x64::store_disp(&mut code, 8, rd, RSP, spill_off(spill_base, s));
                            }
                        }
                    }
                }
                Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect | Op::TailCall | Op::TailCallIndirect => {
                    let at = to_idx(at_u32(view.data, inst));
                    let sig_id = SigId(at_u32(view.extra, at + 1));
                    let is_invoke = matches!(op, Op::Invoke | Op::InvokeIndirect);
                    // An `invoke`'s blocks (where it returns to, where it unwinds to) come
                    // before its arguments.
                    let invoke_blocks = is_invoke.then(|| (at_u32(view.extra, at + 2), at_u32(view.extra, at + 3)));
                    let args_at = if is_invoke { at + 5 } else { at + 3 };
                    let argc = to_idx(at_u32(view.extra, args_at - 1));
                    let is_direct = matches!(op, Op::Call | Op::Invoke | Op::TailCall);
                    let is_explicit_tail = matches!(op, Op::TailCall | Op::TailCallIndirect);
                    let is_tail = is_explicit_tail || (!is_invoke && at_bool(&tail_calls, inst));
                    let direct_target = if is_direct {
                        let rec = view.reference(RefId(at_u32(view.extra, at)));
                        Some(resolve_x64_outside(names, Outside::Func(rec.place), Space::Func, true, &mut out, inst)?)
                    } else {
                        None
                    };
                    gpr_moves.clear();
                    xmm_moves.clear();
                    const_writes.clear();
                    if !is_direct {
                        let cv = at_u32(view.extra, at);
                        gpr_moves.push((X64Loc::Gpr(R11), at_loc(&loc_of, to_idx(cv))));
                    }
                    // Where each argument goes (`SysvArgs`, as `check_x64_sig` classed them): an
                    // `i128` in two registers, each half from where it is.
                    let mut sysv = SysvArgs::default();
                    let params = view.sig(sig_id).params;
                    for k in 0..argc {
                        let av = at_u32(view.extra, args_at + k);
                        let avi = to_idx(av);
                        let aty = ty_at(view.tys, avi);
                        let parts = match sysv.next(aty) {
                            X64Arg::Xmm(reg) => {
                                xmm_moves.push((X64Loc::Xmm(reg), at_loc(&loc_of, avi)));
                                continue;
                            }
                            X64Arg::Gpr(reg) => [Some((reg, false)), None],
                            X64Arg::Gpr2(lo, hi) => [Some((lo, false)), Some((hi, true))],
                            // Into the argument area at `[rsp + offset]` now, before the moves
                            // into the argument registers (one of which may hold it): each
                            // eightbyte whole, a narrow `sext` integer extended (what the
                            // callee reads, as in a register).
                            X64Arg::Stack(off) | X64Arg::Stack2(off) => {
                                let sext = params.get(k).is_some_and(|p| p.ext == blaze_lir::func::Ext::Sext as u8) && aty.bits(64) < 64;
                                let words = if aty == Ty::I128 { 2 } else { 1 };
                                for w in 0..words {
                                    let at = i32::try_from(off + 8 * w)
                                        .map_err(|_| TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "x86-64 frame overflow" })?;
                                    if let Some(double) = is_fp_ty(aty) {
                                        let r = load_xmm(&mut code, av, double, XMM14)?;
                                        x64::store_fp_disp(&mut code, double, r, RSP, at);
                                        continue;
                                    }
                                    let r = half_reg(&mut code, av, w == 1, R10)?;
                                    let r = if sext {
                                        if r != R10 {
                                            x64::mov_rr(&mut code, true, R10, r);
                                        }
                                        sext_x64(&mut code, R10, aty.bits(64));
                                        R10
                                    } else {
                                        r
                                    };
                                    x64::store_disp(&mut code, 8, r, RSP, at);
                                }
                                continue;
                            }
                        };
                        for (reg, hi) in parts.into_iter().flatten() {
                            match half_src(av, hi) {
                                X64Half::Imm(c) => const_writes.push((X64Loc::Gpr(reg), c)),
                                X64Half::Loc(src) => gpr_moves.push((X64Loc::Gpr(reg), src)),
                            }
                        }
                    }
                    emit_parallel_x64_gpr(&mut code, &mut gpr_moves, spill_base);
                    emit_parallel_x64_xmm(&mut code, &mut xmm_moves, spill_base, has_ymm);
                    for &(dst, val) in const_writes.iter() {
                        if let X64Loc::Gpr(r) = dst {
                            x64::mov_imm64(&mut code, r, val);
                        }
                    }
                    // A narrow integer argument marked `sext` goes sign-extended (clang's callees
                    // read `signed char` and `short` as extended to 32 bits).
                    let mut places = SysvArgs::default();
                    for k in 0..argc {
                        let pty = ty_at(view.tys, to_idx(at_u32(view.extra, args_at + k)));
                        if let X64Arg::Gpr(reg) = places.next(pty)
                            && pty.bits(64) < 64
                            && params.get(k).is_some_and(|p| p.ext == blaze_lir::func::Ext::Sext as u8)
                        {
                            sext_x64(&mut code, reg, pty.bits(64));
                        }
                    }
                    // A variadic callee reads in `al` how many vector registers hold arguments
                    // (psABI 3.5.7: an upper bound, here exact).
                    if view.sigs.get(sig_id.index()).is_some_and(|s| s.bits & blaze_lir::func::SigRec::VARIADIC != 0) {
                        let vectors = u8::try_from(sysv.fp).map_err(|_| TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "x86-64 vector argument count" })?;
                        x64::mov_al_imm8(&mut code, vectors);
                    }
                    if is_tail {
                        emit_epilogue(&mut code);
                        if let Some(target) = direct_target {
                            match call_mode {
                                CallMode::DirectBl => {
                                    let disp_at = u32_of(x64::jmp_rel32(&mut code));
                                    out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::Pc32, target, addend: -4 });
                                }
                                CallMode::GotSlot => {
                                    let disp_at = u32_of(x64::jmp_rip_got(&mut code));
                                    out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
                                }
                            }
                        } else {
                            x64::jmp_r64(&mut code, R11);
                        }
                        inst += if is_explicit_tail { 1 } else { 2 };
                        continue;
                    }
                    let call_start = code.len();
                    if let Some(target) = direct_target {
                        match call_mode {
                            CallMode::DirectBl => {
                                let disp_at = u32_of(x64::call_rel32(&mut code));
                                out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::Pc32, target, addend: -4 });
                            }
                            CallMode::GotSlot => {
                                let disp_at = u32_of(x64::call_rip_got(&mut code));
                                out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
                            }
                        }
                    } else {
                        x64::call_r64(&mut code, R11);
                    }
                    // The call's unwind row: an `invoke` lands at its unwind block; a `call` in
                    // ordinary code unwinds on to the caller; one in cleanup code has none.
                    let call_len = u32_of(code.len() - call_start);
                    match invoke_blocks {
                        Some((_, unwind_b)) => call_rows.push((u32_of(call_start), call_len, Some(unwind_b))),
                        None if !at_bool(&is_cleanup_block, b) => call_rows.push((u32_of(call_start), call_len, None)),
                        None => {}
                    }
                    if ty == Ty::I128 {
                        unstage(&mut code, &mut gpr_moves, inst, RAX, RDX);
                    } else if loc != X64Loc::None && ty != Ty::NONE {
                        if let Some(double) = fp_ty {
                            match loc {
                                X64Loc::Xmm(d) if d != 0 => x64::movfp_rr(&mut code, double, d, 0),
                                X64Loc::XmmSpill(s) => x64::store_fp_disp(&mut code, double, 0, RSP, spill_off(spill_base, s)),
                                _ => {}
                            }
                        } else {
                            match loc {
                                X64Loc::Gpr(d) => {
                                    if d != RAX {
                                        x64::mov_rr(&mut code, true, d, RAX);
                                    }
                                    if bits < 64 {
                                        narrow_x64(&mut code, d, bits);
                                    }
                                }
                                X64Loc::GprSpill(s) => {
                                    if bits < 64 {
                                        narrow_x64(&mut code, RAX, bits);
                                    }
                                    x64::store_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s));
                                }
                                _ => {}
                            }
                        }
                    }
                    if ty.form() == blaze_lir::ty::Form::Compound {
                        // Two values back (psABI 3.2.3: integers in `rax` then `rdx`, floats in
                        // `xmm0` then `xmm1`), each to its `project`'s location; an integer's bits
                        // past its width are the callee's to leave, so they are cleared first.
                        let mut g = 0;
                        for &m in view.members(ty) {
                            let member = Ty(m);
                            if is_fp_ty(member).is_none() {
                                narrow_x64(&mut code, if g == 0 { RAX } else { RDX }, member.bits(64));
                                g += 1;
                            }
                        }
                        write_pair(&mut code, &mut gpr_moves, &mut xmm_moves, inst)?;
                    }
                    let _ = sig_id;
                    // An `invoke` returns to its normal block (its one predecessor).
                    if let Some((normal_b, _)) = invoke_blocks
                        && next_block != Some(to_idx(normal_b))
                    {
                        let disp_at = x64::jmp_rel32(&mut code);
                        patches.push(Rel32Patch { disp_at, target_block: normal_b });
                    }
                }
                Op::Resume => {
                    // `_Unwind_Resume(exception)`: it never returns. Its row is always
                    // `Continue`, in cleanup code too (the unwinder's second phase goes on).
                    let exc_v = at_u32(view.data, inst);
                    let rs = load_gpr(&mut code, exc_v, RDI)?;
                    if rs != RDI {
                        x64::mov_rr(&mut code, true, RDI, rs);
                    }
                    let (call_start, call_len) =
                        call_x64_c_routine(&mut code, &mut out, call_mode, crate::Routine::UnwindResume.symbol());
                    call_rows.push((call_start, call_len, None));
                    code.extend_from_slice(&blaze_code::x64::trap(blaze_code::trap::UNREACHABLE));
                }
                Op::Switch => {
                    // A compare per case (pass_x64.rs's chain): `je` straight to a case without
                    // arguments; one with arguments is skipped over by `jne` past its moves. The
                    // scrutinee is zero-extended past its width, as each case's value is made.
                    let at = to_idx(at_u32(view.data, inst));
                    let scrutinee = at_u32(view.extra, at);
                    let s_ty = ty_at(view.tys, to_idx(scrutinee));
                    let words = to_idx(s_ty.const_words());
                    let width_mask = if s_ty.bits(64) >= 64 { u64::MAX } else { (1u64 << s_ty.bits(64)) - 1 };
                    let rs = load_gpr(&mut code, scrutinee, R10)?;
                    let default_b = at_u32(view.extra, at + 1);
                    let default_argc = to_idx(at_u32(view.extra, at + 2));
                    let cases_at = at + 3 + default_argc;
                    let ncases = to_idx(at_u32(view.extra, cases_at));
                    let mut k = cases_at + 1;
                    for _ in 0..ncases {
                        let value = (0..words).rev().fold(0u64, |acc, w| (acc << 32) | u64::from(at_u32(view.extra, k + w))) & width_mask;
                        let (case_b, case_argc) = (at_u32(view.extra, k + words), to_idx(at_u32(view.extra, k + words + 1)));
                        match i32::try_from(value) {
                            Ok(imm) => x64::alu_ri(&mut code, true, 7, rs, imm),
                            Err(_) => {
                                x64::mov_imm64(&mut code, R11, value);
                                x64::alu_rr(&mut code, true, 0x39, rs, R11);
                            }
                        }
                        if case_argc == 0 {
                            let d = x64::jcc_rel32(&mut code, Cc::E);
                            patches.push(Rel32Patch { disp_at: d, target_block: case_b });
                        } else {
                            let skip = x64::jcc_rel32(&mut code, Cc::Ne);
                            emit_edge_x64(&mut code, &mut gpr_moves, &mut xmm_moves, &mut const_writes, case_b, k + words + 2, case_argc)?;
                            let d = x64::jmp_rel32(&mut code);
                            patches.push(Rel32Patch { disp_at: d, target_block: case_b });
                            let here = code.len();
                            patch_rel32(&mut code, skip, here);
                        }
                        k += words + 2 + case_argc;
                    }
                    emit_edge_x64(&mut code, &mut gpr_moves, &mut xmm_moves, &mut const_writes, default_b, at + 3, default_argc)?;
                    if next_block != Some(to_idx(default_b)) {
                        let d = x64::jmp_rel32(&mut code);
                        patches.push(Rel32Patch { disp_at: d, target_block: default_b });
                    }
                }
                Op::Jump => {
                    let at = to_idx(at_u32(view.data, inst));
                    let tb = at_u32(view.extra, at);
                    let argc = to_idx(at_u32(view.extra, at + 1));
                    emit_edge_x64(&mut code, &mut gpr_moves, &mut xmm_moves, &mut const_writes, tb, at + 2, argc)?;
                    if next_block != Some(to_idx(tb)) {
                        let disp_at = x64::jmp_rel32(&mut code);
                        patches.push(Rel32Patch { disp_at, target_block: tb });
                    }
                }
                Op::Br => {
                    let at = to_idx(at_u32(view.data, inst));
                    let cv = at_u32(view.extra, at);
                    let then_b = at_u32(view.extra, at + 1);
                    let then_argc = to_idx(at_u32(view.extra, at + 2));
                    let else_at = at + 3 + then_argc;
                    let else_b = at_u32(view.extra, else_at);
                    let else_argc = to_idx(at_u32(view.extra, else_at + 1));
                    let cc = match at_fusion(&fusion, inst) {
                        X64Fusion::CmpBr { cond, a, b: bv, op_ty } => emit_cmp_x64(&mut code, cond, a, bv, op_ty)?,
                        X64Fusion::TestImmBr { val, mask_imm, w64, on_nonzero, .. } => {
                            let rv = load_gpr(&mut code, val, R10)?;
                            let imm = trunc_u32(at_opt(&const_u64, to_idx(mask_imm)).ok_or(TierError::Refused {
                                tier: TIER,
                                inst: Some(u32_of(inst)),
                                what: "missing test imm32 mask",
                            })?);
                            x64::test_ri(&mut code, w64, rv, imm);
                            if on_nonzero { Cc::Ne } else { Cc::E }
                        }
                        _ => {
                            let rc = load_gpr(&mut code, cv, R10)?;
                            x64::test_rr(&mut code, false, rc, rc);
                            Cc::Ne
                        }
                    };
                    if then_argc == 0 && else_argc == 0 {
                        if next_block == Some(to_idx(else_b)) {
                            let d = x64::jcc_rel32(&mut code, cc);
                            patches.push(Rel32Patch { disp_at: d, target_block: then_b });
                        } else if next_block == Some(to_idx(then_b)) {
                            let d = x64::jcc_rel32(&mut code, cc.invert());
                            patches.push(Rel32Patch { disp_at: d, target_block: else_b });
                        } else {
                            let d1 = x64::jcc_rel32(&mut code, cc);
                            patches.push(Rel32Patch { disp_at: d1, target_block: then_b });
                            let d2 = x64::jmp_rel32(&mut code);
                            patches.push(Rel32Patch { disp_at: d2, target_block: else_b });
                        }
                    } else {
                        let skip_then = x64::jcc_rel32(&mut code, cc.invert());
                        emit_edge_x64(&mut code, &mut gpr_moves, &mut xmm_moves, &mut const_writes, then_b, at + 3, then_argc)?;
                        let jmp_t = x64::jmp_rel32(&mut code);
                        patches.push(Rel32Patch { disp_at: jmp_t, target_block: then_b });
                        let else_off = code.len();
                        patch_rel32(&mut code, skip_then, else_off);
                        emit_edge_x64(&mut code, &mut gpr_moves, &mut xmm_moves, &mut const_writes, else_b, else_at + 2, else_argc)?;
                        if next_block != Some(to_idx(else_b)) {
                            let jmp_e = x64::jmp_rel32(&mut code);
                            patches.push(Rel32Patch { disp_at: jmp_e, target_block: else_b });
                        }
                    }
                }
                Op::Return => {
                    let at = to_idx(at_u32(view.data, inst));
                    let retc = to_idx(at_u32(view.extra, at));
                    if retc == 2 {
                        // psABI 3.2.3: integers in `rax` then `rdx`, floats in `xmm0` then `xmm1`.
                        gpr_moves.clear();
                        xmm_moves.clear();
                        const_writes.clear();
                        let (mut g, mut f) = (0u8, 0u8);
                        for ridx in 0..2usize {
                            let rv = at_u32(view.extra, at + 1 + ridx);
                            let rvi = to_idx(rv);
                            let src = at_loc(&loc_of, rvi);
                            if is_fp_ty(ty_at(view.tys, rvi)).is_some() {
                                xmm_moves.push((X64Loc::Xmm(f), src));
                                f += 1;
                                continue;
                            }
                            let dst = X64Loc::Gpr(if g == 0 { RAX } else { RDX });
                            g += 1;
                            if src == X64Loc::None {
                                const_writes.push((dst, at_opt(&const_u64, rvi).unwrap_or(0)));
                            } else {
                                gpr_moves.push((dst, src));
                            }
                        }
                        emit_parallel_x64_gpr(&mut code, &mut gpr_moves, spill_base);
                        emit_parallel_x64_xmm(&mut code, &mut xmm_moves, spill_base, has_ymm);
                        for &(dst, val) in const_writes.iter() {
                            if let X64Loc::Gpr(r) = dst {
                                x64::mov_imm64(&mut code, r, val);
                            }
                        }
                    } else if retc == 1 && ty_at(view.tys, to_idx(at_u32(view.extra, at + 1))) == Ty::I128 {
                        // An `i128` in `rax:rdx` (`check_x64_sig` refuses it beside another).
                        stage(&mut code, &mut gpr_moves, &[(RAX, at_u32(view.extra, at + 1), false), (RDX, at_u32(view.extra, at + 1), true)])?;
                    } else if retc == 1 {
                        let rv = at_u32(view.extra, at + 1);
                        let rvi = to_idx(rv);
                        if let Some(double) = is_fp_ty(ty_at(view.tys, rvi)) {
                            match at_loc(&loc_of, rvi) {
                                X64Loc::Xmm(s) if s != 0 => x64::movfp_rr(&mut code, double, 0, s),
                                X64Loc::XmmSpill(s) => x64::load_fp_disp(&mut code, double, 0, RSP, spill_off(spill_base, s)),
                                _ => {}
                            }
                        } else {
                            match at_loc(&loc_of, rvi) {
                                X64Loc::Gpr(s) if s != RAX => x64::mov_rr(&mut code, true, RAX, s),
                                X64Loc::GprSpill(s) => x64::load_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s)),
                                X64Loc::None => x64::mov_imm64(&mut code, RAX, at_opt(&const_u64, rvi).unwrap_or(0)),
                                _ => {}
                            }
                        }
                    }
                    // A narrow integer return marked `sext` (C's `signed char`, `short`) goes back
                    // sign-extended, as pass_x64.rs returns it; the emitter keeps it zero-extended.
                    let mut g = 0;
                    for ret in view.sig(SigId(view.head.sig)).rets.iter().take(retc) {
                        let rty = Ty(ret.ty);
                        if is_fp_ty(rty).is_some() || rty.bits(64) >= 64 {
                            g += usize::from(rty.bits(64) >= 64);
                            continue;
                        }
                        if ret.ext == blaze_lir::func::Ext::Sext as u8 {
                            sext_x64(&mut code, if g == 0 { RAX } else { RDX }, rty.bits(64));
                        }
                        g += 1;
                    }
                    if retc == 0
                        && let Some(p) = sret_param
                    {
                        match at_loc(&loc_of, p) {
                            X64Loc::Gpr(s) if s != RAX => x64::mov_rr(&mut code, true, RAX, s),
                            X64Loc::GprSpill(s) => x64::load_disp(&mut code, 8, RAX, RSP, spill_off(spill_base, s)),
                            X64Loc::Gpr(_) => {}
                            _ => {
                                return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: "an x86-64 `sret` parameter with no location" });
                            }
                        }
                    }
                    emit_epilogue(&mut code);
                    x64::ret(&mut code);
                }
                Op::TargetIntrinsic => {
                    let at = to_idx(at_u32(view.data, inst));
                    let name = view.intrinsic_name(IntrinsicId(at_u32(view.extra, at)));
                    if name == b"llvm.x86.sse2.pause" {
                        x64::pause(&mut code);
                    } else if name == b"blaze.prefetch.r1" {
                        let ptr_v = at_u32(view.extra, at + 2);
                        let rptr = load_gpr(&mut code, ptr_v, R10)?;
                        x64::prefetcht0(&mut code, rptr, 0);
                    } else {
                        return Err(TierError::Refused {
                            tier: TIER,
                            inst: Some(u32_of(inst)),
                            what: "unsupported x86-64 target_intrinsic",
                        });
                    }
                }
                // `ud1` with its code (blaze-code x64.rs `trap`), so a fault names its reason.
                Op::Trap => code.extend_from_slice(&blaze_code::x64::trap(at_u32(view.data, inst))),
                Op::Unreachable => {
                    let ord = unreach_ord(inst);
                    if ord != u32::MAX {
                        out.traps.push(TrapRow {
                            at: u32_of(code.len()),
                            kind: TrapKind::Intrinsic,
                            site: Some((0, ord)),
                            held: Held::Unknown,
                            subject: None,
                        });
                    }
                    code.extend_from_slice(&blaze_code::x64::trap(blaze_code::trap::UNREACHABLE));
                }
                _ => return Err(TierError::Refused { tier: TIER, inst: Some(u32_of(inst)), what: op.name() }),
            }
            inst += 1;
        }
    }

    // 5. Patch all intra-function rel32 jump displacements.
    drop(phase);
    let phase = blaze_trace::info_span!(target: "blaze", "sota x64 emit: patches, data rows and frame").entered();
    for p in &patches {
        let target_off = at_usize(&block_byte_off, to_idx(p.target_block));
        patch_rel32(&mut code, p.disp_at, target_off);
    }

    // 6. The instructions end here. The own data rows follow (pass/sites.rs `place_rows`, the
    // one home of a record's data rows, shared with the Reference tiers): a row holding no
    // address after the instructions, one holding an address in the relro part with a word
    // per address, a slot per source position.
    let insts = u32_of(code.len());
    let mut form = crate::pass::sites::Form::new_in(alloc);
    form.insts = insts;
    crate::pass::sites::place_rows(view, &mut placed_rows, data_index.as_mut_slice(), &mut code, &mut form)
        .map_err(|error| TierError::Refused { tier: TIER, inst: None, what: data_refusal(error) })?;
    for &(disp_at, index) in data_leas.iter() {
        let row = at_u32(&placed_rows, to_idx(index));
        let row_at = at_u32(&form.data_at, to_idx(index));
        if view.data_relocs_of(blaze_lir::func::DataId(row)).is_empty() {
            // In the code: the distance is known now.
            patch_rel32(&mut code, disp_at, to_idx(row_at));
        } else {
            out.relocs.push(Reloc { at: u32_of(disp_at), in_relro: false, kind: RelocKind::Pc32, target: OWN_RELRO, addend: i64::from(row_at) - 4 });
        }
    }
    for w in form.words.iter() {
        let target = match w.to {
            crate::pass::sites::WordTo::OwnCode => OWN_CODE,
            crate::pass::sites::WordTo::OwnRelro => OWN_RELRO,
            crate::pass::sites::WordTo::Import(to) => x64_word_target(names, to, w.addend, &mut out)?,
        };
        out.words.push(Word { at: w.at, target, addend: w.addend });
    }
    out.position_slots.extend_from_slice(&form.positions);
    out.relro.extend_from_slice(&form.relro);
    out.code_align = form.code_align;
    out.relro_align = form.relro_align;

    // 7. The frame (blaze-code unwind.rs form 2: the prologue pushes `CALLEE_SAVED_X64`'s
    // registers in their order, which is `X64_SAVED_ORDER`'s) and one row per call.
    if needs_frame {
        let mut saved = 0u8;
        for (k, r) in CALLEE_SAVED_X64.iter().enumerate() {
            if saved_cs.contains(r) {
                saved |= 1 << k;
            }
        }
        let frame = blaze_code::unwind::Frame::X64 { saved };
        out.frame = frame.word().map_err(|_| TierError::Refused { tier: TIER, inst: None, what: "x86-64 frame word" })?;
        out.unwind_frame = Some(frame);
    } else if !call_rows.is_empty() {
        return Err(TierError::Refused { tier: TIER, inst: None, what: "an x86-64 call in a function with no frame" });
    }
    for &(start, len, landing) in call_rows.iter() {
        let row = match landing {
            None => blaze_code::unwind::Row { start, len, landing: 0, action: blaze_code::unwind::Action::Continue },
            Some(lb) => {
                let action = match view.block_kind(Block(lb)) {
                    blaze_lir::BlockKind::Cleanup => blaze_code::unwind::Action::Cleanup,
                    blaze_lir::BlockKind::Catch => blaze_code::unwind::Action::Catch,
                    blaze_lir::BlockKind::Terminate => blaze_code::unwind::Action::Terminate,
                    blaze_lir::BlockKind::Normal | blaze_lir::BlockKind::Cold => {
                        return Err(TierError::Refused { tier: TIER, inst: None, what: "an x86-64 invoke unwinding to a block that is not a landing block" });
                    }
                };
                blaze_code::unwind::Row { start, len, landing: u32_of(at_usize(&block_byte_off, to_idx(lb))), action }
            }
        };
        out.unwind.push(row);
        out.pads.push(row.pad());
    }

    out.code = code;
    drop(phase);
    Ok((out, insts))
}

/// The static reason of a data row the record form refuses (pass/sites.rs `place_rows`).
fn data_refusal(error: crate::EmitError) -> &'static str {
    match error {
        crate::EmitError::Data { why, .. } => why,
        crate::EmitError::TooLarge { what } => what,
        _ => "an x86-64 own data row",
    }
}

/// The target of a word of an own data row holding the address of `to` plus `addend`: a
/// function, a static or a vtable by its name (a C name only at addend 0: it is bound by
/// `dlsym` alone).
fn x64_word_target(names: &dyn Names, to: crate::RelocTo, addend: i64, out: &mut Emitted<'_>) -> Result<u32, TierError> {
    let (of, space, c) = match to {
        crate::RelocTo::Func(place) => (Outside::Func(place), Space::Func, true),
        crate::RelocTo::Static(place) => (Outside::Static(place), Space::Static, true),
        crate::RelocTo::Vtable(place) => (Outside::Vtable(place), Space::Vtable, false),
        _ => return Err(TierError::Refused { tier: TIER, inst: None, what: "an x86-64 data word of no function, static or vtable" }),
    };
    if c && addend != 0 && matches!(names.name(of), Some(Named::C(_) | Named::WeakC(_))) {
        return Err(TierError::Refused { tier: TIER, inst: None, what: "a C name plus an addend in a data word" });
    }
    resolve_x64_outside(names, of, space, c, out, 0)
}

/// Sign-extends `r`'s low `bits` (zero past them, as the emitter keeps every narrow integer)
/// through all 64.
fn sext_x64(code: &mut Vec<u8, Alloc<'_>>, r: XReg, bits: u32) {
    match bits {
        1 => x64::neg_r(code, true, r),
        8 => x64::movsx_b(code, r, r),
        16 => x64::movsx_w(code, r, r),
        32 => x64::movsxd(code, r, r),
        _ => {}
    }
}

/// `rd = popcount(rd)` over 64 bits on the base set (no POPCNT): SWAR in `rd` with `r11` alone
/// (Hacker's Delight 5-1), each mask taken as `x & m` from the masked complement so no third
/// register holds a constant: pairs, nibbles, bytes, then the byte sum by multiplication into
/// the top byte.
fn x64_popcnt_swar(code: &mut Vec<u8, Alloc<'_>>, rd: XReg) {
    // x -= (x & 0xaa..) >> 1
    x64::mov_imm64(code, R11, 0xaaaa_aaaa_aaaa_aaaa);
    x64::alu_rr(code, true, 0x21, R11, rd);
    x64::shift_ri(code, true, 5, R11, 1);
    x64::alu_rr(code, true, 0x29, rd, R11);
    // x = (x & 0x33..) + ((x & 0xcc..) >> 2)
    x64::mov_imm64(code, R11, 0xcccc_cccc_cccc_cccc);
    x64::alu_rr(code, true, 0x21, R11, rd);
    x64::alu_rr(code, true, 0x29, rd, R11);
    x64::shift_ri(code, true, 5, R11, 2);
    x64::alu_rr(code, true, 0x01, rd, R11);
    // x = (x + (x >> 4)) & 0x0f..
    x64::mov_rr(code, true, R11, rd);
    x64::shift_ri(code, true, 5, R11, 4);
    x64::alu_rr(code, true, 0x01, rd, R11);
    x64::mov_imm64(code, R11, 0x0f0f_0f0f_0f0f_0f0f);
    x64::alu_rr(code, true, 0x21, rd, R11);
    // (x * 0x01..) >> 56
    x64::mov_imm64(code, R11, 0x0101_0101_0101_0101);
    x64::imul_rr(code, true, rd, R11);
    x64::shift_ri(code, true, 5, rd, 56);
}

/// The bits inside each byte of `rd` reversed, by three swaps (nibbles, pairs, bits; Hacker's
/// Delight 7-1) in `rd` with `r11` alone: for a mask `m` with `m | m << k` all ones,
/// `x' = ((x & !m) >> k) | ((x & m) << k)`, and `x & !m` is `x ^ (x & m)`. With the bytes
/// reversed first (`bswap`), the whole word's bits reversed.
fn x64_bitrev_in_bytes(code: &mut Vec<u8, Alloc<'_>>, rd: XReg) {
    for (k, m) in [(4u8, 0x0f0f_0f0f_0f0f_0f0f_u64), (2, 0x3333_3333_3333_3333), (1, 0x5555_5555_5555_5555)] {
        x64::mov_imm64(code, R11, m);
        x64::alu_rr(code, true, 0x21, R11, rd); // r11 = x & m
        x64::alu_rr(code, true, 0x31, rd, R11); // rd = x & !m
        x64::shift_ri(code, true, 5, rd, k);
        x64::shift_ri(code, true, 4, R11, k);
        x64::alu_rr(code, true, 0x09, rd, R11);
    }
}

/// Which bit counts the machine makes in one instruction, each by its own CPUID flag:
/// `lzcnt` ([`Machine::LZCNT`](blaze_tier::Machine::LZCNT)), `tzcnt`
/// ([`Machine::BMI1`](blaze_tier::Machine::BMI1)), `popcnt`
/// ([`Machine::POPCNT`](blaze_tier::Machine::POPCNT)).
#[derive(Clone, Copy)]
struct X64Counts {
    lzcnt: bool,
    tzcnt: bool,
    popcnt: bool,
}

impl X64Counts {
    fn of(features: u64) -> X64Counts {
        X64Counts {
            lzcnt: features & blaze_tier::Machine::LZCNT != 0,
            tzcnt: features & blaze_tier::Machine::BMI1 != 0,
            popcnt: features & blaze_tier::Machine::POPCNT != 0,
        }
    }

    /// Whether `op` (`Clz`, `Ctz` or `Popcnt`) is one instruction here.
    fn native(self, op: Op) -> bool {
        match op {
            Op::Clz => self.lzcnt,
            Op::Ctz => self.tzcnt,
            Op::Popcnt => self.popcnt,
            _ => false,
        }
    }
}

/// `r`'s 64-bit count in place (`Clz`, `Ctz` or `Popcnt`), `r11` its one scratch: `lzcnt`,
/// `tzcnt` or `popcnt` where `counts` has it, else `bsr`/`bsf` (a zero source sets `ZF` and
/// leaves the destination unspecified, so the zero answer comes by `cmovz`) or SWAR.
fn x64_count64(code: &mut Vec<u8, Alloc<'_>>, op: Op, r: XReg, counts: X64Counts) {
    match op {
        Op::Clz if counts.lzcnt => x64::lzcnt(code, true, r, r),
        Op::Clz => {
            // clz = 63 - bsr(x); a zero source scans as -1, giving 64.
            x64::mov_imm64(code, R11, u64::MAX);
            x64::bit_scan(code, true, r, r);
            x64::cmovcc(code, true, Cc::E, r, R11);
            x64::neg_r(code, true, r);
            x64::alu_ri(code, true, 0, r, 63);
        }
        Op::Ctz if counts.tzcnt => x64::tzcnt(code, true, r, r),
        Op::Ctz => {
            x64::mov_imm64(code, R11, 64);
            x64::bit_scan(code, false, r, r);
            x64::cmovcc(code, true, Cc::E, r, R11);
        }
        _ if counts.popcnt => x64::popcnt(code, true, r, r),
        _ => x64_popcnt_swar(code, r),
    }
}

/// `lo:hi = |lo:hi|` as unsigned (the two's complement negated when the sign is set).
fn x64_magnitude(code: &mut Vec<u8, Alloc<'_>>, lo: XReg, hi: XReg) {
    x64::test_rr(code, true, hi, hi);
    let positive = x64::jcc_rel32(code, Cc::Ge);
    x64_neg128(code, lo, hi);
    let here = code.len();
    patch_rel32(code, positive, here);
}

/// The unsigned 128-bit product of `r8:r9` and `r10:r11` in `rax:rdx`, and in `rcx` whether it
/// overflowed (pass_x64/wide.rs `umul_wide`, the same registers): the bits from 128 up are not
/// all zero, the cross-product test over the halves (`a1·b1`, the high halves of `a0·b1` and
/// `a1·b0`, the middle sum's carries). Keeps `rdi`; `rsi` gathers the overflow.
fn x64_umul_wide(code: &mut Vec<u8, Alloc<'_>>) {
    // a1 != 0 && b1 != 0: a1·b1 is at least 2^128.
    x64::test_rr(code, true, R9, R9);
    x64::setcc_zext(code, Cc::Ne, RAX);
    x64::test_rr(code, true, R11, R11);
    x64::setcc_zext(code, Cc::Ne, RCX);
    x64::alu_rr(code, true, 0x21, RAX, RCX);
    x64::mov_rr(code, true, RSI, RAX);
    // a0·b1: its high half overflows; its low half starts the middle word (`r11`, as b1 is not
    // read again).
    x64::mov_rr(code, true, RAX, R8);
    x64::mul_r64(code, R11);
    x64::alu_rr(code, true, 0x09, RSI, RDX);
    x64::mov_rr(code, true, R11, RAX);
    // a1·b0: the same, its low half's carry out of the middle word an overflow.
    x64::mov_rr(code, true, RAX, R9);
    x64::mul_r64(code, R10);
    x64::alu_rr(code, true, 0x09, RSI, RDX);
    x64::alu_rr(code, true, 0x01, R11, RAX);
    x64::setcc_zext(code, Cc::B, RAX);
    x64::alu_rr(code, true, 0x09, RSI, RAX);
    // a0·b0: the low word, and its high half plus the middle word's carry an overflow.
    x64::mov_rr(code, true, RAX, R8);
    x64::mul_r64(code, R10);
    x64::alu_rr(code, true, 0x01, RDX, R11);
    x64::setcc_zext(code, Cc::B, R9);
    x64::alu_rr(code, true, 0x09, RSI, R9);
    x64::test_rr(code, true, RSI, RSI);
    x64::setcc_zext(code, Cc::Ne, RCX);
}

/// `lo:hi = -(lo:hi)`: `neg lo` sets the borrow (`lo != 0`), `hi = -(hi + borrow)`.
fn x64_neg128(code: &mut Vec<u8, Alloc<'_>>, lo: XReg, hi: XReg) {
    x64::neg_r(code, true, lo);
    x64::alu_ri(code, true, 2, hi, 0); // adc hi, 0
    x64::neg_r(code, true, hi);
}

/// Whether an atomic operation on `ty` is one `lock`ed instruction: an integer of 8, 16, 32 or
/// 64 bits, or a pointer.
fn x64_atomic_ty(ty: Ty) -> bool {
    ty.is_scalar() && (ty.is_int() || ty.elem() == blaze_lir::Scalar::Ptr) && matches!(ty.bits(64), 8 | 16 | 32 | 64)
}

/// Whether `op` is one of the six overflow ops (`{value, flag}` pairs).
fn is_x64_overflow_op(op: Op) -> bool {
    matches!(op, Op::UaddOverflow | Op::SaddOverflow | Op::UsubOverflow | Op::SsubOverflow | Op::UmulOverflow | Op::SmulOverflow)
}

/// Whether `inst`'s compound value is a pair whose producer writes each member to its
/// `project`'s location: an overflow op on 8, 16, 32 or 64 bits, a `cmpxchg`, or a `call` or
/// `invoke` returning two scalars. An `invoke`'s `project`s are in its normal block, whose one
/// predecessor is the invoke's: the members are written before the jump there, and each
/// `project` lives from the invoke on (`def_at`), so no other block's code takes its register
/// between.
fn is_x64_pair(view: &View<'_>, inst: usize) -> bool {
    let op = view.op(inst);
    if is_x64_overflow_op(op) {
        let at = to_idx(at_u32(view.data, inst));
        let a_ty = ty_at(view.tys, to_idx(at_u32(view.extra, at)));
        return a_ty.is_scalar() && a_ty.is_int() && matches!(a_ty.bits(64), 8 | 16 | 32 | 64 | 128);
    }
    if op == Op::Cmpxchg {
        let at = to_idx(at_u32(view.data, inst));
        return x64_atomic_ty(ty_at(view.tys, to_idx(at_u32(view.extra, at + 1))));
    }
    let members = view.members(ty_at(view.tys, inst));
    matches!(op, Op::Call | Op::CallIndirect | Op::Invoke | Op::InvokeIndirect) && members.len() == 2 && members.iter().all(|&m| is_supported_x64_scalar(Ty(m)) && Ty(m) != Ty::NONE)
}

/// The producer of `inst` when `inst` is a `project` of a pair (`is_x64_pair`).
fn x64_pair_project_src(view: &View<'_>, inst: usize) -> Option<usize> {
    if view.op(inst) != Op::Project {
        return None;
    }
    let src = to_idx(at_u32(view.extra, to_idx(at_u32(view.data, inst))));
    (src < inst && is_x64_pair(view, src)).then_some(src)
}

/// The register a pair's member is in when its producer has made it, and whether it is an XMM:
/// an overflow op's or a `cmpxchg`'s value (zero-extended past its width) in `r10` and its flag
/// in `r11`; a two-value call's integer members in `rax` then `rdx`, its float members in
/// `xmm0` then `xmm1` (psABI 3.2.3). The producer moves each to its `project`'s location.
fn x64_pair_member(view: &View<'_>, producer: usize, field: usize) -> Option<(XReg, bool)> {
    if !is_x64_pair(view, producer) {
        return None;
    }
    // An `i128` overflow op's value in `rax:rdx` (`write_pair` takes the high half from `rdx`)
    // and its flag in `rcx`: the staged arm's registers.
    if is_x64_overflow_op(view.op(producer)) && ty_at(view.tys, to_idx(at_u32(view.extra, to_idx(at_u32(view.data, producer))))) == Ty::I128 {
        return match field {
            0 => Some((RAX, false)),
            1 => Some((RCX, false)),
            _ => None,
        };
    }
    if is_x64_overflow_op(view.op(producer)) || view.op(producer) == Op::Cmpxchg {
        return match field {
            0 => Some((R10, false)),
            1 => Some((R11, false)),
            _ => None,
        };
    }
    let (mut g, mut f) = (0u8, 0u8);
    for (k, &m) in view.members(ty_at(view.tys, producer)).iter().enumerate() {
        let fp = is_fp_ty(Ty(m)).is_some();
        if k == field {
            return Some(if fp { (f, true) } else { (if g == 0 { RAX } else { RDX }, false) });
        }
        if fp {
            f += 1;
        } else {
            g += 1;
        }
    }
    None
}

/// The length a bulk op is expanded inline at, or `None` when it is a call to its C routine:
/// a non-volatile `memmove`/`memcpy` of a constant length up to
/// [`SOTA_X64_MEMMOVE_INLINE_MOST`] (all loads before all stores, so overlap is safe).
fn x64_bulk_inline(op: Op, flags: Flags, len: Option<u64>) -> Option<usize> {
    let inline = matches!(op, Op::Memmove | Op::Memcpy) && !flags.contains(Flags::VOLATILE);
    len.filter(|&n| inline && n <= SOTA_X64_MEMMOVE_INLINE_MOST).map(to_idx)
}

/// The C routine a bulk op calls when it is not expanded inline (pass_x64/mem.rs calls the
/// same ones): `(dst, src | byte, len)` in `rdi`, `rsi`, `rdx`; `memcmp`'s `int` in `eax`.
fn x64_bulk_routine(op: Op) -> Option<crate::Routine> {
    match op {
        Op::Memcpy => Some(crate::Routine::Memcpy),
        Op::Memmove => Some(crate::Routine::Memmove),
        Op::Memset => Some(crate::Routine::Memset),
        Op::Memcmp => Some(crate::Routine::Memcmp),
        _ => None,
    }
}

/// A call to a C routine by name: [`call_x64_target`].
fn call_x64_c_routine(code: &mut Vec<u8, Alloc<'_>>, out: &mut Emitted<'_>, call_mode: CallMode, name: &str) -> (u32, u32) {
    let target = resolve_x64_c_routine(name, out);
    call_x64_target(code, out, call_mode, target)
}

/// A call to `target`, direct or through its GOT slot as the record's calls go; returns where
/// the call starts and its length (the call's unwind row).
fn call_x64_target(code: &mut Vec<u8, Alloc<'_>>, out: &mut Emitted<'_>, call_mode: CallMode, target: u32) -> (u32, u32) {
    let call_start = code.len();
    match call_mode {
        CallMode::DirectBl => {
            let disp_at = u32_of(x64::call_rel32(code));
            out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::Pc32, target, addend: -4 });
        }
        CallMode::GotSlot => {
            let disp_at = u32_of(x64::call_rip_got(code));
            out.relocs.push(Reloc { at: disp_at, in_relro: false, kind: RelocKind::GotPc32, target, addend: -4 });
        }
    }
    (u32_of(call_start), u32_of(code.len() - call_start))
}

/// A C runtime routine's target (`_Unwind_Resume`): its name kept for `dlsym`, as
/// [`resolve_x64_outside`] keeps a C name; one target a name.
fn resolve_x64_c_routine(name: &str, out: &mut Emitted<'_>) -> u32 {
    let sym = Symbol::of_name(name);
    if let Some(idx) = out.targets.iter().position(|t| t.symbol == sym && t.space == Space::Outside) {
        return u32_of(idx);
    }
    let start = u32_of(out.text.len());
    out.text.extend_from_slice(name.as_bytes());
    out.names.push((sym, start, u32_of(name.len())));
    let idx = u32_of(out.targets.len());
    out.targets.push(Target { space: Space::Outside, symbol: sym });
    idx
}

#[cfg(test)]
mod tests {
    use blaze_lir::{
        Flags, Op, Scalar, Ty,
        builder::{Builder, Full, MemAttrs, Param, Variadic},
        func::{BlockKind, Conv},
    };
    use blaze_own::Alloc;
    use blaze_tier::{Machine, Named, Names, Outside, RoutinePlaces};

    use super::{CallMode, EmitProfile, emit_sota_x64};

    struct NoNames;

    impl Names for NoNames {
        fn name(&self, _of: Outside) -> Option<Named<'_>> {
            None
        }

        fn routines(&self) -> RoutinePlaces {
            RoutinePlaces::NONE
        }
    }

    fn test_alloc() -> Alloc<'static> {
        blaze_own::testing::heap().alloc()
    }

    fn has_vex3(code: &[u8], map: u8, w: bool, l256: bool, opc: u8) -> bool {
        code.windows(5).any(|win| {
            win[0] == 0xc4
                && (win[1] & 0x1f) == map
                && ((win[2] >> 7) != 0) == w
                && (((win[2] >> 2) & 1) != 0) == l256
                && win[3] == opc
        })
    }

    #[test]
    fn emits_fma3_for_vector_fma_and_mul_add_for_fmuladd_without_fma() {
        let alloc = test_alloc();
        for (elem, lanes, double, l256) in [
            (Scalar::F32, 4u32, false, false),
            (Scalar::F64, 2, true, false),
            (Scalar::F32, 8, false, true),
            (Scalar::F64, 4, true, true),
        ] {
            let vty = Ty::vector(elem, lanes).expect("valid vector fp type");
            let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
            let sig = b.sig(
                Conv::C,
                Variadic::No,
                &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)],
                &[],
            );
            b.set_signature(sig);
            let entry = b.create_block(BlockKind::Normal);
            b.begin(entry);
            let pa = b.param(Ty::PTR);
            let pb = b.param(Ty::PTR);
            let pc = b.param(Ty::PTR);
            let pout = b.param(Ty::PTR);
            let a = b.load(vty, Flags::NONE, pa, 0, MemAttrs::aligned(4));
            let bv = b.load(vty, Flags::NONE, pb, 0, MemAttrs::aligned(4));
            let c = b.load(vty, Flags::NONE, pc, 0, MemAttrs::aligned(4));
            let res = b.ternary(Op::Fma, Flags::NONE, a, bv, c);
            b.store(Flags::NONE, res, pout, 0, MemAttrs::aligned(4));
            b.ret(&[]);
            let func = b.finish_checked().expect("vector Fma LIR builds");

            let emitted = emit_sota_x64(
                func.view(),
                &NoNames,
                CallMode::DirectBl,
                Machine::AVX2 | Machine::FMA,
                EmitProfile::Sota,
                alloc,
            )
            .expect("x86-64 FMA3 emits");
            assert!(
                has_vex3(&emitted.code, 2, double, l256, 0xb8),
                "expected VEX 0F38 0xB8 (vfmadd231) for elem={elem:?} lanes={lanes}, got {:02x?}",
                emitted.code.as_slice()
            );

            // Strict `Op::Fma` without `Machine::FMA` must refuse (single-rounding semantics).
            assert!(
                emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc).is_err(),
                "Op::Fma without Machine::FMA must be refused"
            );
        }

        // `Op::Fmuladd` without `Machine::FMA` lowers to `vmulps` (0x59) + `vaddps` (0x58).
        let v4f32 = Ty::vector(Scalar::F32, 4).expect("v4f32");
        let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
        let sig = b.sig(
            Conv::C,
            Variadic::No,
            &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)],
            &[],
        );
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let pa = b.param(Ty::PTR);
        let pb = b.param(Ty::PTR);
        let pc = b.param(Ty::PTR);
        let pout = b.param(Ty::PTR);
        let a = b.load(v4f32, Flags::NONE, pa, 0, MemAttrs::aligned(4));
        let bv = b.load(v4f32, Flags::NONE, pb, 0, MemAttrs::aligned(4));
        let c = b.load(v4f32, Flags::NONE, pc, 0, MemAttrs::aligned(4));
        let res = b.ternary(Op::Fmuladd, Flags::NONE, a, bv, c);
        b.store(Flags::NONE, res, pout, 0, MemAttrs::aligned(4));
        b.ret(&[]);
        let func = b.finish_checked().expect("vector Fmuladd LIR builds");

        let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc)
            .expect("Op::Fmuladd without Machine::FMA lowers to vmulps + vaddps");
        assert!(has_vex3(&emitted.code, 1, false, false, 0x59), "expected vmulps");
        assert!(has_vex3(&emitted.code, 1, false, false, 0x58), "expected vaddps");
        assert!(!has_vex3(&emitted.code, 2, false, false, 0xb8), "must not emit FMA3 without Machine::FMA");
    }

    #[test]
    fn emits_vpmin_and_vpmax_for_i32_vectors_128_and_256() {
        let alloc = test_alloc();
        for (lanes, l256) in [(4u32, false), (8, true)] {
            let vty = Ty::vector(Scalar::I32, lanes).expect("vNi32");
            for (op, expected_opc) in [
                (Op::Smin, 0x39u8),
                (Op::Smax, 0x3d),
                (Op::Umin, 0x3b),
                (Op::Umax, 0x3f),
            ] {
                let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
                let sig = b.sig(
                    Conv::C,
                    Variadic::No,
                    &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)],
                    &[],
                );
                b.set_signature(sig);
                let entry = b.create_block(BlockKind::Normal);
                b.begin(entry);
                let pa = b.param(Ty::PTR);
                let pb = b.param(Ty::PTR);
                let pout = b.param(Ty::PTR);
                let a = b.load(vty, Flags::NONE, pa, 0, MemAttrs::aligned(4));
                let bv = b.load(vty, Flags::NONE, pb, 0, MemAttrs::aligned(4));
                let r = b.binary(op, Flags::NONE, a, bv);
                b.store(Flags::NONE, r, pout, 0, MemAttrs::aligned(4));
                b.ret(&[]);
                let func = b.finish_checked().expect("vector min/max LIR builds");

                let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc)
                    .expect("vector min/max emits");
                assert!(
                    has_vex3(&emitted.code, 2, false, l256, expected_opc),
                    "expected 0F38 {expected_opc:#04x} for {op:?} lanes={lanes}, got {:02x?}",
                    emitted.code.as_slice()
                );
            }
        }
    }

    #[test]
    fn emits_prefetcht0_for_blaze_prefetch_r1() {
        let alloc = test_alloc();
        let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR)], &[]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let p = b.param(Ty::PTR);
        let pf_sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR)], &[]);
        let pf_id = b.intrinsic("blaze.prefetch.r1", pf_sig);
        b.target_intrinsic(pf_id, &[p]);
        b.ret(&[]);
        let func = b.finish_checked().expect("prefetch LIR builds");

        let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, 0, EmitProfile::Sota, alloc)
            .expect("blaze.prefetch.r1 emits on baseline x86-64");
        assert!(
            emitted.code.windows(2).any(|w| w == [0x0f, 0x18]),
            "expected PREFETCHT0 (0F 18), got {:02x?}",
            emitted.code.as_slice()
        );
        assert_eq!(emitted.code.as_slice(), &[0x0f, 0x18, 0x0f, 0xc3]);
    }

    #[test]
    fn emits_vpshufb_for_blaze_neon_tbl16() {
        let alloc = test_alloc();
        let v16i8 = Ty::vector(Scalar::I8, 16).expect("v16i8");
        let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
        let sig = b.sig(
            Conv::C,
            Variadic::No,
            &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)],
            &[],
        );
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let ptbl = b.param(Ty::PTR);
        let pidx = b.param(Ty::PTR);
        let pout = b.param(Ty::PTR);
        let tbl = b.load(v16i8, Flags::NONE, ptbl, 0, MemAttrs::aligned(4));
        let idx = b.load(v16i8, Flags::NONE, pidx, 0, MemAttrs::aligned(4));
        let tbl_sig = b.sig(
            Conv::C,
            Variadic::No,
            &[Param::of(v16i8), Param::of(v16i8)],
            &[Param::of(v16i8)],
        );
        let tbl_id = b.intrinsic("blaze.neon.tbl16", tbl_sig);
        let res = b.target_intrinsic(tbl_id, &[tbl, idx]);
        b.store(Flags::NONE, res, pout, 0, MemAttrs::aligned(4));
        b.ret(&[]);
        let func = b.finish_checked().expect("tbl16 LIR builds");

        let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc)
            .expect("blaze.neon.tbl16 emits with AVX2");
        assert!(
            has_vex3(&emitted.code, 1, false, false, 0xdc),
            "expected vpaddusb index clamp for NEON tbl16 parity"
        );
        assert!(
            has_vex3(&emitted.code, 2, false, false, 0x00),
            "expected vpshufb (0F38 00), got {:02x?}",
            emitted.code.as_slice()
        );
    }

    #[test]
    fn emits_exact_widening_dotprod_for_blaze_neon_sdot_and_udot() {
        let alloc = test_alloc();
        let v16i8 = Ty::vector(Scalar::I8, 16).expect("v16i8");
        let v4i32 = Ty::vector(Scalar::I32, 4).expect("v4i32");
        for (name, ext_opc) in [("blaze.neon.sdot", 0x20u8), ("blaze.neon.udot", 0x30u8)] {
            let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
            let sig = b.sig(
                Conv::C,
                Variadic::No,
                &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)],
                &[],
            );
            b.set_signature(sig);
            let entry = b.create_block(BlockKind::Normal);
            b.begin(entry);
            let pacc = b.param(Ty::PTR);
            let pa = b.param(Ty::PTR);
            let pb = b.param(Ty::PTR);
            let pout = b.param(Ty::PTR);
            let acc = b.load(v4i32, Flags::NONE, pacc, 0, MemAttrs::aligned(4));
            let a = b.load(v16i8, Flags::NONE, pa, 0, MemAttrs::aligned(4));
            let bv = b.load(v16i8, Flags::NONE, pb, 0, MemAttrs::aligned(4));
            let dot_sig = b.sig(
                Conv::C,
                Variadic::No,
                &[Param::of(v4i32), Param::of(v16i8), Param::of(v16i8)],
                &[Param::of(v4i32)],
            );
            let dot_id = b.intrinsic(name, dot_sig);
            let res = b.target_intrinsic(dot_id, &[acc, a, bv]);
            b.store(Flags::NONE, res, pout, 0, MemAttrs::aligned(4));
            b.ret(&[]);
            let func = b.finish_checked().expect("sdot/udot LIR builds");

            let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc)
                .expect("blaze.neon.sdot/udot emits with AVX2");
            assert!(has_vex3(&emitted.code, 2, false, true, ext_opc), "expected vpmov[sz]xbw ymm for {name}");
            assert!(has_vex3(&emitted.code, 1, false, true, 0xf5), "expected vpmaddwd ymm for {name}");
            assert!(has_vex3(&emitted.code, 3, false, true, 0x39), "expected vextracti128 for {name}");
            assert!(has_vex3(&emitted.code, 2, false, false, 0x02), "expected vphaddd for {name}");
            assert!(has_vex3(&emitted.code, 1, false, false, 0xfe), "expected vpaddd for {name}");
            assert!(
                emitted.code.windows(3).any(|w| w == [0xc5, 0xf8, 0x77]),
                "expected vzeroupper in epilogue for {name}"
            );
        }
    }

    #[test]
    fn emits_sse2_extract_for_float_and_int_vectors() {
        let alloc = test_alloc();

        // Baseline SSE2 (`features = 0`): `<4 x f32>`, `<2 x f64>`, `<4 x i32>`, `<2 x i64>`,
        // `<8 x i16>`, and `<16 x i8>` must all compile cleanly without SSE4.1 or AVX2!
        let cases: &[(Scalar, u32, Ty, &[u32], bool)] = &[
            (Scalar::F32, 4, Ty::F32, &[0, 1, 2, 3], true),
            (Scalar::F64, 2, Ty::F64, &[0, 1], true),
            (Scalar::I32, 4, Ty::I32, &[0, 1, 2, 3], false),
            (Scalar::I64, 2, Ty::I64, &[0, 1], false),
            (Scalar::I16, 8, Ty::I16, &[0, 1, 5, 7], false),
            (Scalar::I8, 16, Ty::I8, &[0, 1, 3, 7, 15], false),
        ];

        for &(scalar, lanes, ret_ty, test_lanes, is_fp) in cases {
            let vty = Ty::vector(scalar, lanes).expect("vector ty");
            for &lane in test_lanes {
                let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
                let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR)], &[Param::of(ret_ty)]);
                b.set_signature(sig);
                let entry = b.create_block(BlockKind::Normal);
                b.begin(entry);
                let p = b.param(Ty::PTR);
                let v = b.load(vty, Flags::NONE, p, 0, MemAttrs::aligned(0));
                let elem = b.extract(v, lane);
                b.ret(&[elem]);
                let func = b.finish_checked().expect("extract LIR builds");

                let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, 0, EmitProfile::Sota, alloc)
                    .expect("baseline SSE2 Op::Extract must emit cleanly");
                assert!(emitted.relocs.is_empty(), "extract must emit zero relocs");
                assert_eq!(emitted.code.last().copied(), Some(0xc3), "extract fn must end in ret");
                if !is_fp {
                    assert!(
                        emitted.code.windows(2).any(|w| w == [0x0f, 0x7e]),
                        "int extract ({scalar:?}x{lanes} lane={lane}) expected movd/movq (0F 7E), got {:02x?}",
                        emitted.code.as_slice()
                    );
                }
                let needs_pshufd = match (scalar, lane) {
                    (Scalar::F32 | Scalar::I32, l) => l > 0,
                    (Scalar::F64 | Scalar::I64, l) => l > 0,
                    (Scalar::I16, l) => l / 2 > 0,
                    (Scalar::I8, l) => l / 4 > 0,
                    _ => false,
                };
                if needs_pshufd {
                    assert!(
                        emitted.code.windows(2).any(|w| w == [0x0f, 0x70]),
                        "extract ({scalar:?}x{lanes} lane={lane}) expected pshufd (0F 70), got {:02x?}",
                        emitted.code.as_slice()
                    );
                }
            }
        }

        // AVX2 256-bit upper-half extract (`<8 x f32>` lane 5, `<4 x f64>` lane 3) uses `vextracti128` + `pshufd`.
        for (scalar, lanes, ret_ty, lane) in [
            (Scalar::F32, 8u32, Ty::F32, 5u32),
            (Scalar::F64, 4, Ty::F64, 3),
        ] {
            let vty = Ty::vector(scalar, lanes).expect("avx2 vec ty");
            let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
            let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR)], &[Param::of(ret_ty)]);
            b.set_signature(sig);
            let entry = b.create_block(BlockKind::Normal);
            b.begin(entry);
            let p = b.param(Ty::PTR);
            let v = b.load(vty, Flags::NONE, p, 0, MemAttrs::aligned(0));
            let elem = b.extract(v, lane);
            b.ret(&[elem]);
            let func = b.finish_checked().expect("avx2 extract LIR builds");

            let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, Machine::AVX2, EmitProfile::Sota, alloc)
                .expect("AVX2 256-bit Op::Extract must emit cleanly");
            assert!(
                has_vex3(&emitted.code, 3, false, true, 0x39),
                "expected vextracti128 for upper-half AVX2 extract ({scalar:?}x{lanes} lane={lane})"
            );
            assert!(
                emitted.code.windows(3).any(|w| w == [0xc5, 0xf8, 0x77]),
                "expected vzeroupper in epilogue for AVX2 extract"
            );
        }
    }

    #[test]
    fn emits_inline_small_const_memmove_on_x86_64() {
        let alloc = test_alloc();
        for &n in &[0usize, 1, 2, 3, 4, 7, 8, 13, 16, 24, 31, 32] {
            let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
            let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR), Param::of(Ty::PTR)], &[]);
            b.set_signature(sig);
            let entry = b.create_block(BlockKind::Normal);
            b.begin(entry);
            let dst = b.param(Ty::PTR);
            let src = b.param(Ty::PTR);
            let len_c = b.iconst(Ty::I64, n as u128);
            b.bulk(Op::Memmove, Flags::NONE, dst, src, len_c, MemAttrs::aligned(0));
            b.ret(&[]);
            let func = b.finish_checked().expect("x64 small memmove LIR builds");

            let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, 0, EmitProfile::Sota, alloc)
                .expect("x64 small const memmove must emit cleanly");
            assert!(emitted.relocs.is_empty(), "n={n}: inline x64 memmove must have zero relocs");
            assert_eq!(emitted.code.last().copied(), Some(0xc3), "n={n}: inline x64 memmove must end in ret");
        }

        // Past the inline sizes (`64 > 32`) the C routine `memmove` is called: one relocation.
        let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR), Param::of(Ty::PTR)], &[]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let dst = b.param(Ty::PTR);
        let src = b.param(Ty::PTR);
        let len_c = b.iconst(Ty::I64, 64);
        b.bulk(Op::Memmove, Flags::NONE, dst, src, len_c, MemAttrs::aligned(0));
        b.ret(&[]);
        let func = b.finish_checked().expect("x64 large memmove LIR builds");
        let emitted = emit_sota_x64(func.view(), &NoNames, CallMode::DirectBl, 0, EmitProfile::Sota, alloc).expect("x64 memmove > 32B calls the routine");
        assert!(!emitted.relocs.is_empty(), "x64 memmove > 32B: a call to the C routine, relocated");
    }

    /// `fn(a: u64, b: u64) -> u64`, `op` applied: `Some(op)` binary on both, `None` the sum.
    fn one_op(op: Option<Op>, alloc: Alloc<'static>) -> blaze_lir::VerifiedFunc<Alloc<'static>> {
        let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64), Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let x = b.param(Ty::I64);
        let y = b.param(Ty::I64);
        let r = match op {
            Some(op) => b.unary(op, Flags::NONE, x),
            None => b.binary(Op::Add, Flags::NONE, x, y),
        };
        b.ret(&[r]);
        b.finish_verified().expect("the test's function is LIR")
    }

    /// The record path follows `Isa::arch`: an x86-64 `Isa` makes an x86-64 record (in its head,
    /// read back). On the base machine the x86-64 Sota emitter makes `clz` with `bsr` and no
    /// `lzcnt` (`f3 0f bd`), and the record path takes it.
    #[test]
    fn the_isa_architecture_picks_the_record() {
        use blaze_code::record::{Arch, CodeView};
        let alloc = test_alloc();
        let x86 = crate::Isa { arch: Arch::X86_64, lse: false, os: crate::Os::Linux };
        let arm = crate::Isa { arch: Arch::Arm64, lse: true, os: crate::Os::Linux };

        let add = one_op(None, alloc);
        let (record, _, _) = crate::emit_sota_record_measured(add.verified(), &NoNames, &RoutinePlaces::NONE, x86, &[], alloc)
            .expect("an x86-64 add emits");
        assert_eq!(record.arch, Arch::X86_64);
        let sealed = record.seal().expect("the x86-64 record seals");
        let mut bytes = blaze_own::AVec::new_in(alloc);
        sealed.encode(&mut bytes);
        assert_eq!(CodeView::read(&bytes).expect("reads back").arch(), Arch::X86_64);

        let clz = one_op(Some(Op::Clz), alloc);
        let base = emit_sota_x64(clz.verified().view(), &NoNames, CallMode::GotSlot, 0, EmitProfile::Sota, alloc).expect("base x86-64 Sota makes `clz`");
        assert!(!base.code.windows(3).any(|w| w == [0xf3, 0x0f, 0xbd]), "base x86-64 Sota has no `lzcnt`");
        assert!(base.code.windows(2).any(|w| w == [0x0f, 0xbd]), "base x86-64 Sota's `clz` is `bsr`");
        let (record, _, _) = crate::emit_sota_record_measured(clz.verified(), &NoNames, &RoutinePlaces::NONE, x86, &[], alloc)
            .expect("clz emits on x86-64");
        assert_eq!(record.arch, Arch::X86_64);
        let (record, _, _) = crate::emit_sota_record_measured(clz.verified(), &NoNames, &RoutinePlaces::NONE, arm, &[], alloc)
            .expect("clz emits on AArch64");
        assert_eq!(record.arch, Arch::Arm64);
    }
}
