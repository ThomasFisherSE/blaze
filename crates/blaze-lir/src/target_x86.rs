//! The x86-64 target intrinsics blaze builds: the one home of each `llvm.x86.*` link name's
//! operand shapes (which the builder reads, blaze-build intrinsics/target.rs) and of the
//! instructions it is (which the x86-64 emitter assembles, blaze-emit pass_x64/intrinsic.rs).
//!
//! The library reaches these through foreign fns of `extern "llvm-intrinsic"` blocks in the
//! pinned stdarch (`core_arch/src/x86/*.rs`, `x86_64/*.rs`), each the named LLVM intrinsic,
//! which is one instruction (or `rdtsc`'s pair of halves joined). Each row here is that
//! declaration's shape and the instruction as text for blaze's own x86-64 assembler (blaze-emit
//! asm_x64.rs, checked against the shelf clang's bytes), so every encoding is that assembler's.
//!
//! A call is built as LIR `target_intrinsic` of the row's name whose operands are, in order:
//! each [`Arg::Int`] its value, each [`Arg::Vec`] the address of the vector (a `repr(simd)`
//! value is held in memory), each [`Arg::Imm`] an `iconst` (the library passes a const
//! generic); then, for a [`Ret::Vec`], the address the result is written to. The emitter loads
//! the operands that are not immediates into `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9` in order,
//! assembles [`X86Intrinsic::template`] with `{imm}` the immediate's low byte in decimal, and
//! reads [`Ret::Int`] from `rax` and a [`Ret::Pair`] from `rax` and `rdx`. A template may use
//! every caller-saved register; one that writes a `ymm` register ends with `vzeroupper`.
//!
//! A name not here is refused by name (blaze-build `UnknownTarget`), never called as a C
//! function or guessed.

use crate::Ty;

/// An operand of an x86-64 intrinsic, as the library declares it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arg {
    /// An integer (or pointer) of this type, passed as its value.
    Int(Ty),
    /// A vector of this many bytes (16 or 32), passed as its address.
    Vec(u8),
    /// An integer constant the instruction encodes (an `imm8`): any integer type.
    Imm,
}

/// What an x86-64 intrinsic gives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ret {
    None,
    /// An integer of this type, in `rax`.
    Int(Ty),
    /// A two-member tuple (`(u64, i32)` and kin), its members in `rax` and `rdx`.
    Pair(Ty, Ty),
    /// A vector of this many bytes, written to the trailing address operand.
    Vec(u8),
}

/// The instruction of an x86-64 intrinsic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Template {
    /// Intel-syntax text; `{imm}` is the one [`Arg::Imm`]'s low byte.
    Text(&'static str),
    /// `llvm.prefetch.p0(p, rw, locality, cache)`: `prefetchnta`, `prefetcht2`, `prefetcht1`
    /// or `prefetcht0` for locality 0..3 (LLVM's X86 lowering; a write prefetch is the read
    /// one, as LLVM emits without `prefetchw`), nothing for an instruction-cache prefetch
    /// (`cache` 0), as LLVM emits nothing there.
    Prefetch,
}

/// One x86-64 intrinsic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct X86Intrinsic {
    /// The `link_name`.
    pub name: &'static str,
    pub args: &'static [Arg],
    pub ret: Ret,
    pub template: Template,
}

const I8: Arg = Arg::Int(Ty::I8);
const I16: Arg = Arg::Int(Ty::I16);
const I32: Arg = Arg::Int(Ty::I32);
const I64: Arg = Arg::Int(Ty::I64);
const PTR: Arg = Arg::Int(Ty::PTR);
const V16: Arg = Arg::Vec(16);
const V32: Arg = Arg::Vec(32);
const IMM: Arg = Arg::Imm;

const fn row(name: &'static str, args: &'static [Arg], ret: Ret, text: &'static str) -> X86Intrinsic {
    X86Intrinsic { name, args, ret, template: Template::Text(text) }
}

/// A 128-bit operation `op xmm0, xmm1` of two vectors at `rdi` and `rsi`, written to `rdx`.
macro_rules! sse2 {
    ($name:literal, $insn:literal) => {
        row(
            $name,
            &[V16, V16],
            Ret::Vec(16),
            concat!("movdqu xmm0, xmmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\n", $insn, " xmm0, xmm1\nmovdqu xmmword ptr [rdx], xmm0"),
        )
    };
}

/// A 128-bit operation `op xmm0, xmm0` of one vector at `rdi`, written to `rsi`.
macro_rules! sse1 {
    ($name:literal, $insn:literal) => {
        row($name, &[V16], Ret::Vec(16), concat!("movdqu xmm0, xmmword ptr [rdi]\n", $insn, " xmm0, xmm0\nmovdqu xmmword ptr [rsi], xmm0"))
    };
}

/// A 256-bit operation `vop ymm0, ymm0, ymm1` of two vectors at `rdi` and `rsi`, written to `rdx`.
macro_rules! avx2 {
    ($name:literal, $insn:literal) => {
        row(
            $name,
            &[V32, V32],
            Ret::Vec(32),
            concat!(
                "vmovdqu ymm0, ymmword ptr [rdi]\nvmovdqu ymm1, ymmword ptr [rsi]\n",
                $insn,
                " ymm0, ymm0, ymm1\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper"
            ),
        )
    };
}

/// A 256-bit operation `vop ymm0, ymm0` of one vector at `rdi`, written to `rsi`.
macro_rules! avx1 {
    ($name:literal, $insn:literal) => {
        row($name, &[V32], Ret::Vec(32), concat!("vmovdqu ymm0, ymmword ptr [rdi]\n", $insn, " ymm0, ymm0\nvmovdqu ymmword ptr [rsi], ymm0\nvzeroupper"))
    };
}

/// Every x86-64 intrinsic blaze builds.
pub const ALL: &[X86Intrinsic] = &[
    // System: the time-stamp counter, the extended control register, the random generators,
    // the fences, cache control and MXCSR.
    row("llvm.x86.rdtsc", &[], Ret::Int(Ty::I64), "rdtsc\nshl rdx, 32\nor rax, rdx"),
    row("llvm.x86.rdtscp", &[], Ret::Pair(Ty::I64, Ty::I32), "rdtscp\nshl rdx, 32\nor rax, rdx\nmov edx, ecx"),
    row("llvm.x86.xgetbv", &[I32], Ret::Int(Ty::I64), "mov ecx, edi\nxgetbv\nshl rdx, 32\nor rax, rdx"),
    row("llvm.x86.rdrand.16", &[], Ret::Pair(Ty::I16, Ty::I32), "rdrand ax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.rdrand.32", &[], Ret::Pair(Ty::I32, Ty::I32), "rdrand eax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.rdrand.64", &[], Ret::Pair(Ty::I64, Ty::I32), "rdrand rax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.rdseed.16", &[], Ret::Pair(Ty::I16, Ty::I32), "rdseed ax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.rdseed.32", &[], Ret::Pair(Ty::I32, Ty::I32), "rdseed eax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.rdseed.64", &[], Ret::Pair(Ty::I64, Ty::I32), "rdseed rax\nsetc dl\nmovzx edx, dl"),
    row("llvm.x86.sse2.lfence", &[], Ret::None, "lfence"),
    row("llvm.x86.sse2.mfence", &[], Ret::None, "mfence"),
    row("llvm.x86.sse.sfence", &[], Ret::None, "sfence"),
    row("llvm.x86.sse2.clflush", &[PTR], Ret::None, "clflush byte ptr [rdi]"),
    row("llvm.x86.sse.ldmxcsr", &[PTR], Ret::None, "ldmxcsr dword ptr [rdi]"),
    row("llvm.x86.sse.stmxcsr", &[PTR], Ret::None, "stmxcsr dword ptr [rdi]"),
    row("llvm.x86.avx.vzeroupper", &[], Ret::None, "vzeroupper"),
    X86Intrinsic { name: "llvm.prefetch.p0", args: &[PTR, IMM, IMM, IMM], ret: Ret::None, template: Template::Prefetch },
    // Scalar: CRC32C (SSE4.2), BMI1/BMI2, and the carry chains (ADX's intrinsics; `adc` and
    // `sbb` need no feature). A carry-in is any nonzero byte: `add dil, 255` sets CF from it.
    row("llvm.x86.sse42.crc32.32.8", &[I32, I8], Ret::Int(Ty::I32), "mov eax, edi\ncrc32 eax, sil"),
    row("llvm.x86.sse42.crc32.32.16", &[I32, I16], Ret::Int(Ty::I32), "mov eax, edi\ncrc32 eax, si"),
    row("llvm.x86.sse42.crc32.32.32", &[I32, I32], Ret::Int(Ty::I32), "mov eax, edi\ncrc32 eax, esi"),
    row("llvm.x86.sse42.crc32.64.64", &[I64, I64], Ret::Int(Ty::I64), "mov rax, rdi\ncrc32 rax, rsi"),
    row("llvm.x86.bmi.bextr.32", &[I32, I32], Ret::Int(Ty::I32), "bextr eax, edi, esi"),
    row("llvm.x86.bmi.bextr.64", &[I64, I64], Ret::Int(Ty::I64), "bextr rax, rdi, rsi"),
    row("llvm.x86.bmi.bzhi.32", &[I32, I32], Ret::Int(Ty::I32), "bzhi eax, edi, esi"),
    row("llvm.x86.bmi.bzhi.64", &[I64, I64], Ret::Int(Ty::I64), "bzhi rax, rdi, rsi"),
    row("llvm.x86.bmi.pdep.32", &[I32, I32], Ret::Int(Ty::I32), "pdep eax, edi, esi"),
    row("llvm.x86.bmi.pdep.64", &[I64, I64], Ret::Int(Ty::I64), "pdep rax, rdi, rsi"),
    row("llvm.x86.bmi.pext.32", &[I32, I32], Ret::Int(Ty::I32), "pext eax, edi, esi"),
    row("llvm.x86.bmi.pext.64", &[I64, I64], Ret::Int(Ty::I64), "pext rax, rdi, rsi"),
    row("llvm.x86.addcarry.32", &[I8, I32, I32], Ret::Pair(Ty::I8, Ty::I32), "add dil, 255\nmov eax, esi\nadc eax, edx\nmov edx, eax\nsetc al\nmovzx eax, al"),
    row("llvm.x86.addcarry.64", &[I8, I64, I64], Ret::Pair(Ty::I8, Ty::I64), "add dil, 255\nmov rax, rsi\nadc rax, rdx\nmov rdx, rax\nsetc al\nmovzx eax, al"),
    row("llvm.x86.subborrow.32", &[I8, I32, I32], Ret::Pair(Ty::I8, Ty::I32), "add dil, 255\nmov eax, esi\nsbb eax, edx\nmov edx, eax\nsetc al\nmovzx eax, al"),
    row("llvm.x86.subborrow.64", &[I8, I64, I64], Ret::Pair(Ty::I8, Ty::I64), "add dil, 255\nmov rax, rsi\nsbb rax, rdx\nmov rdx, rax\nsetc al\nmovzx eax, al"),
    // Crypto: PCLMULQDQ, AES-NI, SHA.
    row(
        "llvm.x86.pclmulqdq",
        &[V16, V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\npclmulqdq xmm0, xmm1, {imm}\nmovdqu xmmword ptr [rdx], xmm0",
    ),
    // VPCLMULQDQ on two 128-bit lanes (`_mm256_clmulepi64_epi128`, crc32fast's AVX2 fold).
    row(
        "llvm.x86.pclmulqdq.256",
        &[V32, V32, IMM],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nvmovdqu ymm1, ymmword ptr [rsi]\nvpclmulqdq ymm0, ymm0, ymm1, {imm}\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper",
    ),
    sse2!("llvm.x86.aesni.aesenc", "aesenc"),
    sse2!("llvm.x86.aesni.aesenclast", "aesenclast"),
    sse2!("llvm.x86.aesni.aesdec", "aesdec"),
    sse2!("llvm.x86.aesni.aesdeclast", "aesdeclast"),
    sse1!("llvm.x86.aesni.aesimc", "aesimc"),
    row(
        "llvm.x86.aesni.aeskeygenassist",
        &[V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\naeskeygenassist xmm0, xmm0, {imm}\nmovdqu xmmword ptr [rsi], xmm0",
    ),
    sse2!("llvm.x86.sha1msg1", "sha1msg1"),
    sse2!("llvm.x86.sha1msg2", "sha1msg2"),
    sse2!("llvm.x86.sha1nexte", "sha1nexte"),
    sse2!("llvm.x86.sha256msg1", "sha256msg1"),
    sse2!("llvm.x86.sha256msg2", "sha256msg2"),
    row(
        "llvm.x86.sha1rnds4",
        &[V16, V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\nsha1rnds4 xmm0, xmm1, {imm}\nmovdqu xmmword ptr [rdx], xmm0",
    ),
    row(
        "llvm.x86.sha256rnds2",
        &[V16, V16, V16],
        Ret::Vec(16),
        "movdqu xmm1, xmmword ptr [rdi]\nmovdqu xmm2, xmmword ptr [rsi]\nmovdqu xmm0, xmmword ptr [rdx]\nsha256rnds2 xmm1, xmm2, xmm0\nmovdqu xmmword ptr [rcx], xmm1",
    ),
    // SSE..SSE4.1 vector operations with no generic `simd_*` form, by the survey's reference
    // counts.
    row(
        "llvm.x86.sse.cmp.ps",
        &[V16, V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\ncmpps xmm0, xmm1, {imm}\nmovdqu xmmword ptr [rdx], xmm0",
    ),
    sse2!("llvm.x86.sse.max.ps", "maxps"),
    sse2!("llvm.x86.sse.min.ps", "minps"),
    sse2!("llvm.x86.ssse3.pshuf.b.128", "pshufb"),
    sse2!("llvm.x86.sse2.pmadd.wd", "pmaddwd"),
    sse1!("llvm.x86.sse2.cvtps2dq", "cvtps2dq"),
    sse2!("llvm.x86.sse2.pmulhu.w", "pmulhuw"),
    sse2!("llvm.x86.ssse3.pmul.hr.sw.128", "pmulhrsw"),
    sse1!("llvm.x86.sse2.cvttps2dq", "cvttps2dq"),
    sse2!("llvm.x86.sse2.psad.bw", "psadbw"),
    sse2!("llvm.x86.ssse3.pmadd.ub.sw.128", "pmaddubsw"),
    sse2!("llvm.x86.sse2.packuswb.128", "packuswb"),
    sse2!("llvm.x86.sse2.psll.d", "pslld"),
    sse2!("llvm.x86.sse2.psrl.d", "psrld"),
    sse1!("llvm.x86.sse.rcp.ps", "rcpps"),
    sse1!("llvm.x86.sse.rsqrt.ps", "rsqrtps"),
    row(
        "llvm.x86.sse41.round.ps",
        &[V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\nroundps xmm0, xmm0, {imm}\nmovdqu xmmword ptr [rsi], xmm0",
    ),
    row(
        "llvm.x86.vcvtps2ph.128",
        &[V16, IMM],
        Ret::Vec(16),
        "movdqu xmm0, xmmword ptr [rdi]\nvcvtps2ph xmm0, xmm0, {imm}\nmovdqu xmmword ptr [rsi], xmm0",
    ),
    // AVX/AVX2 256-bit operations with no generic form. `vpermd`'s indices are its second
    // source: `permd(a, idx)` is `vpermd dst, idx, a`.
    row(
        "llvm.x86.avx2.permd",
        &[V32, V32],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nvmovdqu ymm1, ymmword ptr [rsi]\nvpermd ymm0, ymm1, ymm0\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper",
    ),
    avx2!("llvm.x86.avx2.pmadd.wd", "vpmaddwd"),
    row(
        "llvm.x86.avx.cmp.ps.256",
        &[V32, V32, IMM],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nvmovdqu ymm1, ymmword ptr [rsi]\nvcmpps ymm0, ymm0, ymm1, {imm}\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper",
    ),
    avx2!("llvm.x86.avx.max.ps.256", "vmaxps"),
    avx2!("llvm.x86.avx.min.ps.256", "vminps"),
    avx2!("llvm.x86.avx2.pshuf.b", "vpshufb"),
    avx1!("llvm.x86.avx.cvt.ps2dq.256", "vcvtps2dq"),
    avx1!("llvm.x86.avx.cvtt.ps2dq.256", "vcvttps2dq"),
    avx2!("llvm.x86.avx2.pmulhu.w", "vpmulhuw"),
    avx2!("llvm.x86.avx2.pmul.hr.sw", "vpmulhrsw"),
    avx2!("llvm.x86.avx2.psllv.d.256", "vpsllvd"),
    avx2!("llvm.x86.avx2.psrlv.d.256", "vpsrlvd"),
    avx2!("llvm.x86.avx2.psrlv.q.256", "vpsrlvq"),
    avx2!("llvm.x86.avx2.psad.bw", "vpsadbw"),
    avx2!("llvm.x86.avx2.pmadd.ub.sw", "vpmaddubsw"),
    avx1!("llvm.x86.avx.rcp.ps.256", "vrcpps"),
    avx1!("llvm.x86.avx.rsqrt.ps.256", "vrsqrtps"),
    row(
        "llvm.x86.avx.round.ps.256",
        &[V32, IMM],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nvroundps ymm0, ymm0, {imm}\nvmovdqu ymmword ptr [rsi], ymm0\nvzeroupper",
    ),
    row(
        "llvm.x86.avx2.psll.d",
        &[V32, V16],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\nvpslld ymm0, ymm0, xmm1\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper",
    ),
    row(
        "llvm.x86.avx2.psrl.d",
        &[V32, V16],
        Ret::Vec(32),
        "vmovdqu ymm0, ymmword ptr [rdi]\nmovdqu xmm1, xmmword ptr [rsi]\nvpsrld ymm0, ymm0, xmm1\nvmovdqu ymmword ptr [rdx], ymm0\nvzeroupper",
    ),
    row(
        "llvm.x86.vcvtps2ph.256",
        &[V32, IMM],
        Ret::Vec(16),
        "vmovdqu ymm0, ymmword ptr [rdi]\nvcvtps2ph xmm0, ymm0, {imm}\nmovdqu xmmword ptr [rsi], xmm0\nvzeroupper",
    ),
];

/// The x86-64 intrinsic whose link name is exactly `name`.
pub fn named(name: &[u8]) -> Option<&'static X86Intrinsic> {
    ALL.iter().find(|it| it.name.as_bytes() == name)
}

impl X86Intrinsic {
    /// The LIR operand types of a call, in order (vectors and the result's destination as
    /// addresses, an immediate as `i32`), and how many there are.
    pub fn operands(&self) -> ([Ty; 6], usize) {
        let mut tys = [Ty::NONE; 6];
        let mut n = 0;
        for a in self.args {
            tys[n] = match a {
                Arg::Int(ty) => *ty,
                Arg::Vec(_) => Ty::PTR,
                Arg::Imm => Ty::I32,
            };
            n += 1;
        }
        if let Ret::Vec(_) = self.ret {
            tys[n] = Ty::PTR;
            n += 1;
        }
        (tys, n)
    }
}
