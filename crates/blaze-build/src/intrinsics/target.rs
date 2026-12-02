//! Target intrinsics: the closed set of `llvm.*` link names every backend implements
//! (THREADS.md D1; one home for the set, rule 30).
//!
//! The library reaches the processor's barrier and hint instructions through foreign fns of
//! an `"unadjusted"` block named by `link_name`: the pinned library's stdarch
//! `arm_shared/barrier/mod.rs` declares
//!
//! ```text
//! #[cfg_attr(any(target_arch = "aarch64", target_arch = "arm64ec"), link_name = "llvm.aarch64.dmb")]
//! fn dmb(_: i32);
//! ... link_name = "llvm.aarch64.dsb" ... fn dsb(_: i32);
//! ... link_name = "llvm.aarch64.isb" ... fn isb(_: i32);
//! ```
//!
//! and `arm_shared/hints.rs` `link_name = "llvm.aarch64.hint"` `fn hint(_: i32)`; core's
//! `hint::spin_loop` (core/src/hint.rs: "Emits a machine instruction to signal the processor
//! that it is running in a busy-wait spin-loop") is `crate::arch::aarch64::__isb(SY)` on
//! aarch64. Each is `fn(i32 imm)` returning nothing, the immediate a constant (the library
//! passes `arg::SY` and the like). An `llvm.*` name outside [`ALL`] is refused by name
//! ([`UnknownTarget`]), never called as a C function. The builder emits LIR's existing
//! `target_intrinsic` operation with the immediate as its one operand; the emitter encodes it
//! (blaze-emit pass/target.rs) and the reference evaluator gives it no effect (blaze-lir
//! eval/target.rs). It is not a fence: `Op::Fence` stays the atomic fence.

use core::alloc::Allocator;
use core::fmt;

use blaze_lir::builder::{Param, Variadic};
use blaze_lir::func::Conv;
use blaze_lir::{Builder, Full, Op, Ty, Value};

use crate::BuildError;

pub mod crc32;
pub mod float;
#[cfg(test)]
mod float_tests;
pub mod neon;
#[cfg(test)]
mod neon_tests;
pub mod pmull;
pub mod sha2;
#[cfg(test)]
mod sha2_tests;
pub mod sha3;
#[cfg(test)]
mod sha3_tests;
#[cfg(test)]
mod tests;

/// A target intrinsic blaze builds: a barrier or hint, `fn(i32 imm)` returning nothing (the
/// four below), a generic float function, built as its LIR float operation
/// ([`Target::Float`], target/float.rs), a NEON integer function, built as LIR vector
/// operations ([`Target::Neon`], target/neon.rs), or a SHA3 bitwise function, built as LIR
/// vector operations too ([`Target::Sha3`], target/sha3.rs).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// `llvm.<fn>.<shape>` of target/float.rs (`llvm.roundeven.v4f32` and kin): LIR's float
    /// operation lane by lane, no `target_intrinsic` (INTRINSICS.md 3.3: "a generic name with
    /// an LIR op maps to it").
    Float(float::FloatCall),
    /// `llvm.aarch64.neon.<fn>.<shape>` of target/neon.rs (`llvm.aarch64.neon.tbl1.v16i8`,
    /// `llvm.aarch64.neon.ushl.v2i64` and kin): LIR vector operations, no `target_intrinsic`.
    Neon(neon::NeonCall),
    /// `llvm.aarch64.crypto.{eor3,bcax}{u,s}.<shape>`, `llvm.aarch64.crypto.rax1` and
    /// `llvm.aarch64.crypto.xar` of target/sha3.rs: LIR vector operations, no
    /// `target_intrinsic`.
    Sha3(sha3::Sha3Call),
    /// `llvm.aarch64.crypto.sha256{h,h2,su0,su1}` and `llvm.aarch64.crypto.sha512{h,h2,su0,su1}`
    /// of target/sha2.rs: LIR scalar operations on the lanes, no `target_intrinsic`.
    Sha2(sha2::Sha2Fn),
    /// `llvm.aarch64.crc32{b,h,w,x}` and `llvm.aarch64.crc32c{b,h,w,x}` of target/crc32.rs:
    /// branchless LIR scalar operations, no `target_intrinsic`.
    Crc32(crc32::Crc32Fn),
    /// `llvm.aarch64.neon.pmull64` and `llvm.aarch64.neon.pmull.v8i16` of target/pmull.rs:
    /// branchless LIR scalar operations, no `target_intrinsic`.
    Pmull(pmull::PmullFn),
    /// `llvm.aarch64.isb`: instruction synchronization barrier, `isb #imm`.
    Aarch64Isb,
    /// `llvm.aarch64.dmb`: data memory barrier, `dmb #imm`.
    Aarch64Dmb,
    /// `llvm.aarch64.dsb`: data synchronization barrier, `dsb #imm`.
    Aarch64Dsb,
    /// `llvm.aarch64.hint`: a hint instruction, `hint #imm` (`yield` is `hint #1`).
    Aarch64Hint,
    /// `llvm.x86.sse2.pause`: the spin-loop hint `pause` (`F3 90`), `fn()` with no operand and
    /// no result. The pinned library's stdarch `x86/sse2.rs` declares `#[link_name =
    /// "llvm.x86.sse2.pause"] fn pause();` behind `_mm_pause`, which core's `hint::spin_loop`
    /// calls on x86-64; a core without SSE2 runs it as `rep nop`, a `nop`, so it needs no
    /// feature. Built by [`build_pause`], never by [`build`].
    X86Pause,
    /// An x86-64 intrinsic of blaze-lir target_x86.rs (`llvm.x86.rdtsc`, `llvm.x86.xgetbv`,
    /// `llvm.x86.sse42.crc32.64.64`, `llvm.x86.avx2.permd` and kin): a `target_intrinsic` the
    /// x86-64 emitter assembles from the row's instruction text.
    X86(&'static blaze_lir::target_x86::X86Intrinsic),
    /// `llvm.wasm.memory.grow.i64`: WebAssembly `memory64` `memory.grow` `(mem: u32, pages: usize) -> usize`.
    Wasm64MemoryGrow,
    /// `llvm.wasm.memory.size.i64`: WebAssembly `memory64` `memory.size` `(mem: u32) -> usize`.
    Wasm64MemorySize,
}

/// Every barrier and hint of an immediate, `fn(i32 imm)`, in declaration order (the float
/// functions are target/float.rs's `FNS` at its `SHAPES`; the operand-less
/// [`Target::X86Pause`] is not among them).
pub const ALL: [Target; 4] = [Target::Aarch64Isb, Target::Aarch64Dmb, Target::Aarch64Dsb, Target::Aarch64Hint];

/// The most bytes of an unknown name [`UnknownTarget`] keeps.
const KEPT: usize = 64;

/// An `llvm.*` link name that is not a target intrinsic blaze knows. Holds the name's first
/// [`KEPT`] bytes (cut at a character boundary) so the error stays `Copy` and borrows nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UnknownTarget {
    bytes: [u8; KEPT],
    len: u8,
    /// The name was longer than what is kept.
    cut: bool,
}

impl UnknownTarget {
    fn of(name: &str) -> UnknownTarget {
        let mut len = name.len().min(KEPT);
        // A work list of at most four steps: a UTF-8 character is at most four bytes.
        while !name.is_char_boundary(len) {
            len -= 1;
        }
        let mut bytes = [0u8; KEPT];
        bytes[..len].copy_from_slice(&name.as_bytes()[..len]);
        UnknownTarget { bytes, len: len as u8, cut: len < name.len() }
    }

    /// The kept part of the name.
    pub fn name(&self) -> &str {
        // The bytes are a prefix of a `&str` cut at a character boundary (`of`).
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).expect("a prefix cut at a character boundary")
    }
}

impl fmt::Display for UnknownTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let more = if self.cut { "..." } else { "" };
        write!(f, "`{}{more}` is not a target intrinsic blaze knows", self.name())
    }
}

impl core::error::Error for UnknownTarget {}

/// The target intrinsic whose link name is exactly `link_name`.
pub fn named(link_name: &str) -> Result<Target, UnknownTarget> {
    if let Some(call) = float::named(link_name) {
        return Ok(Target::Float(call));
    }
    if let Some(call) = neon::named(link_name) {
        return Ok(Target::Neon(call));
    }
    if let Some(call) = sha3::named(link_name) {
        return Ok(Target::Sha3(call));
    }
    if let Some(f) = sha2::named(link_name) {
        return Ok(Target::Sha2(f));
    }
    if let Some(f) = crc32::named(link_name) {
        return Ok(Target::Crc32(f));
    }
    if let Some(f) = pmull::named(link_name) {
        return Ok(Target::Pmull(f));
    }
    if link_name == "llvm.x86.sse2.pause" {
        return Ok(Target::X86Pause);
    }
    if let Some(x) = blaze_lir::target_x86::named(link_name.as_bytes()) {
        return Ok(Target::X86(x));
    }
    if link_name == "llvm.wasm.memory.grow.i64" {
        return Ok(Target::Wasm64MemoryGrow);
    }
    if link_name == "llvm.wasm.memory.size.i64" {
        return Ok(Target::Wasm64MemorySize);
    }
    ALL.iter().copied().find(|t| t.link_name() == link_name).ok_or_else(|| UnknownTarget::of(link_name))
}

impl Target {
    /// The `link_name` the library declares it by.
    pub fn link_name(self) -> &'static str {
        match self {
            Target::Aarch64Isb => "llvm.aarch64.isb",
            Target::Aarch64Dmb => "llvm.aarch64.dmb",
            Target::Aarch64Dsb => "llvm.aarch64.dsb",
            Target::Aarch64Hint => "llvm.aarch64.hint",
            Target::X86Pause => "llvm.x86.sse2.pause",
            Target::X86(x) => x.name,
            Target::Wasm64MemoryGrow => "llvm.wasm.memory.grow.i64",
            Target::Wasm64MemorySize => "llvm.wasm.memory.size.i64",
            Target::Float(call) => call.link_name(),
            Target::Neon(call) => call.link_name(),
            Target::Sha3(call) => call.link_name(),
            Target::Sha2(f) => f.link_name(),
            Target::Crc32(f) => f.link_name(),
            Target::Pmull(f) => f.link_name(),
        }
    }
}

/// Builds a call of `t` with immediate `imm`: declares the intrinsic once per function (the
/// builder interns it by name and signature) as `fn(i32)` in `Conv::C`, then emits
/// `target_intrinsic`. `imm` must be an `i32` made by `iconst`: every backend encodes the
/// immediate in the instruction, so any other value is refused by name here, before a
/// backend sees it.
pub fn build<A: Allocator + Clone>(b: &mut Builder<A, Full>, t: Target, imm: Value) -> Result<(), BuildError> {
    // A float function is its LIR operation, built by the walk (walk/target_intr.rs), never a
    // `target_intrinsic` of `fn(i32)`.
    match t {
        Target::Float(_) => {
            return Err(BuildError::Target { target: t, expr: None, why: "a generic float function built as a barrier (a build bug)" });
        }
        Target::Neon(_) => {
            return Err(BuildError::Target { target: t, expr: None, why: "a NEON integer function built as a barrier (a build bug)" });
        }
        Target::Sha3(_) => {
            return Err(BuildError::Target { target: t, expr: None, why: "a SHA3 function built as a barrier (a build bug)" });
        }
        Target::Sha2(_) | Target::Crc32(_) | Target::Pmull(_) => {
            return Err(BuildError::Target { target: t, expr: None, why: "a crypto/CRC/PMULL function built as a barrier (a build bug)" });
        }
        Target::Wasm64MemoryGrow | Target::Wasm64MemorySize => {
            return Err(BuildError::Target { target: t, expr: None, why: "a wasm64 memory intrinsic built as a barrier (a build bug)" });
        }
        Target::X86Pause => {
            return Err(BuildError::Target { target: t, expr: None, why: "the operand-less `pause` built with an immediate (a build bug)" });
        }
        Target::X86(_) => {
            return Err(BuildError::Target { target: t, expr: None, why: "an x86-64 intrinsic built as a barrier (a build bug)" });
        }
        Target::Aarch64Isb | Target::Aarch64Dmb | Target::Aarch64Dsb | Target::Aarch64Hint => {}
    }
    // `ty` answers `Ty::NONE` for a value past the function's, so the index below is in range
    // once the type is `i32`.
    if b.ty(imm) != Ty::I32 {
        return Err(BuildError::Target { target: t, expr: None, why: "an immediate that is not an `i32`" });
    }
    if b.func().view().op(imm.index()) != Op::Iconst {
        return Err(BuildError::Target { target: t, expr: None, why: "an immediate that is not a constant" });
    }
    let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I32)], &[]);
    let id = b.intrinsic(t.link_name(), sig);
    b.target_intrinsic(id, &[imm]);
    Ok(())
}

/// The most casts [`x86_imm`] reads through (`IMM8 as u8` is one; a cast of a cast two).
const IMM_CASTS_MOST: usize = 4;

/// The immediate operand of an x86-64 intrinsic from the library's argument `value`: an
/// `iconst`, or a `trunc`, `zext` or `sext` of one to 8 bits or more (stdarch passes a const
/// generic, often cast: `pclmulqdq(a, b, IMM8 as u8)`), each of which keeps its low byte.
/// Answers an `i32` `iconst` of that byte, the `imm8` the instruction encodes (`iconst`'s one
/// data word holds the low 32 bits at every width: `Op::Iconst`'s rule). Anything else is
/// refused: the instruction encodes its immediate.
pub fn x86_imm<A: Allocator + Clone>(b: &mut Builder<A, Full>, value: Value) -> Result<Value, &'static str> {
    let view = b.func().view();
    let mut at = value;
    for _ in 0..=IMM_CASTS_MOST {
        if at.index() >= view.len() {
            break;
        }
        match view.op(at.index()) {
            Op::Iconst => {
                let word = view.data[at.index()];
                return Ok(b.iconst(Ty::I32, u128::from(word & 0xff)));
            }
            Op::Trunc | Op::Zext | Op::Sext if view.ty(at).bits(64) >= 8 => at = view.operands(at.index()).value(),
            _ => break,
        }
    }
    Err("an immediate that is not a constant")
}

/// Builds a call of x86-64 intrinsic `x` (blaze-lir target_x86.rs): `target_intrinsic` of its
/// name on `operands` in the row's order (each `Arg::Int` its value, each `Arg::Vec` an
/// address, each `Arg::Imm` from [`x86_imm`], then a `Ret::Vec`'s destination address).
/// Answers the result (none, the integer, or the pair as a compound). Both builders (the
/// walk's walk/target_intr.rs and blaze-body-build's term.rs) build through it.
pub fn build_x86<A: Allocator + Clone>(b: &mut Builder<A, Full>, x: &'static blaze_lir::target_x86::X86Intrinsic, operands: &[Value]) -> Result<Value, &'static str> {
    use blaze_lir::target_x86::Ret;
    let (tys, count) = x.operands();
    if operands.len() != count {
        return Err("a call with other than its intrinsic's operands");
    }
    if operands.iter().zip(&tys[..count]).any(|(&v, &ty)| b.ty(v) != ty) {
        return Err("an operand not of the type its intrinsic takes");
    }
    let params = tys.map(Param::of);
    let (rets, n_rets) = match x.ret {
        Ret::Int(ty) => ([Param::of(ty), Param::of(ty)], 1),
        Ret::Pair(a, c) => ([Param::of(a), Param::of(c)], 2),
        Ret::None | Ret::Vec(_) => ([Param::of(Ty::I64), Param::of(Ty::I64)], 0),
    };
    let sig = b.sig(Conv::C, Variadic::No, &params[..count], &rets[..n_rets]);
    let id = b.intrinsic(x.name, sig);
    Ok(b.target_intrinsic(id, operands))
}

/// Builds a call of [`Target::X86Pause`]: declares `llvm.x86.sse2.pause` once per function as
/// `fn()` in `Conv::C`, then emits `target_intrinsic` with no operand. The x86-64 emitter
/// encodes it as `pause`; the reference evaluator gives it no effect.
pub fn build_pause<A: Allocator + Clone>(b: &mut Builder<A, Full>) {
    let sig = b.sig(Conv::C, Variadic::No, &[], &[]);
    let id = b.intrinsic(Target::X86Pause.link_name(), sig);
    b.target_intrinsic(id, &[]);
}
