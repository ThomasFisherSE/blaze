//! x86-64 intrinsics (blaze-lir target_x86.rs, pass_x64/intrinsic.rs) RUN on this host: each
//! row's `target_intrinsic` emitted by the Reference tier, placed and called. The scalar rows
//! are compared with a portable model written from the Intel SDM's operation sections (CRC32's
//! reflected Castagnoli division, PDEP/PEXT/BEXTR/BZHI's bit loops, ADC/SBB, PCLMULQDQ's
//! carry-less product); the vector rows with the same function of the host's `core::arch`
//! (stdarch's wrapper of the same LLVM intrinsic), on generated inputs; the system rows by
//! what can be observed (`xgetbv(0)` equals the host's, `stmxcsr` the host's MXCSR, the
//! counter counts up, the generators answer). Control: with pass_x64.rs's `target_intrinsic`
//! refusing every name but `pause` (as before this), every test here fails at its first emit.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use core::arch::x86_64::*;
use std::alloc::Global;

use blaze_lir::builder::{MemAttrs, Param, Variadic};
use blaze_lir::func::{Conv, Func};
use blaze_lir::target_x86::{ALL, Arg, Ret, Template, X86Intrinsic, named};
use blaze_lir::{Flags, Op, Ty};

use crate::pass_x64_run_tests::{X64, code_for, placed};
use crate::tests::one;

/// `row` as a function of its operands that are not immediates (`imms` fills those), plus a
/// trailing out pointer for a pair (its members zero-extended to words 0 and 1); an integer
/// result returned, else 0.
fn caller(row: &X86Intrinsic, imms: &[u8]) -> Func<Global> {
    let (tys, count) = row.operands();
    let is_imm = |k: usize| row.args.get(k) == Some(&Arg::Imm);
    let mut params: Vec<Ty> = (0..count).filter(|&k| !is_imm(k)).map(|k| tys[k]).collect();
    if let Ret::Pair(..) = row.ret {
        params.push(Ty::PTR);
    }
    let ret = match row.ret {
        Ret::Int(ty) => ty,
        _ => Ty::I64,
    };
    one(&params, ret, |b, p| {
        let sig_params: Vec<Param> = tys[..count].iter().map(|&t| Param::of(t)).collect();
        let rets: Vec<Param> = match row.ret {
            Ret::Int(ty) => vec![Param::of(ty)],
            Ret::Pair(x, y) => vec![Param::of(x), Param::of(y)],
            Ret::None | Ret::Vec(_) => vec![],
        };
        let sig = b.sig(Conv::C, Variadic::No, &sig_params, &rets);
        let id = b.intrinsic(row.name, sig);
        let (mut pi, mut ii) = (0, 0);
        let mut ops = Vec::new();
        for k in 0..count {
            if is_imm(k) {
                ops.push(b.iconst(Ty::I32, u128::from(imms[ii])));
                ii += 1;
            } else {
                ops.push(p[pi]);
                pi += 1;
            }
        }
        let r = b.target_intrinsic(id, &ops);
        match row.ret {
            Ret::Int(_) => r,
            Ret::Pair(x, y) => {
                let out = p[p.len() - 1];
                for (k, ty) in [x, y].into_iter().enumerate() {
                    let m = b.project(r, k as u32);
                    let w = if ty == Ty::I64 { m } else { b.convert(Op::Zext, Flags::NONE, Ty::I64, m) };
                    b.store(Flags::NONE, w, out, 8 * k as i32, MemAttrs::aligned(3));
                }
                b.iconst(Ty::I64, 0)
            }
            Ret::None | Ret::Vec(_) => b.iconst(Ty::I64, 0),
        }
    })
}

type Six = extern "C" fn(u64, u64, u64, u64, u64, u64) -> u64;

/// `row` with `imms`, placed; `call` gets the function (extra arguments are ignored).
fn with<R>(name: &str, imms: &[u8], call: impl FnOnce(Six) -> R) -> R {
    let row = named(name.as_bytes()).unwrap_or_else(|| panic!("{name} is a row"));
    let exec = placed(&caller(row, imms));
    // SAFETY: an emitted System V function of at most six integer parameters returning one
    // integer in rax, mapped while `exec` lives; a function of fewer ignores the rest. Each
    // pointer the tests pass is to memory of the size the row reads or writes.
    let f: Six = unsafe { exec.as_fn() };
    call(f)
}

/// A deterministic stream of words (xorshift64*).
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        for chunk in out.chunks_mut(8) {
            let w = self.next().to_le_bytes();
            chunk.copy_from_slice(&w[..chunk.len()]);
        }
        out
    }

    /// Lanes of `f32`s in -1000..1000 with a few specials, as bytes.
    fn floats<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        for chunk in out.chunks_mut(4) {
            let r = self.next();
            let f = match r % 16 {
                0 => f32::NAN,
                1 => -0.0,
                2 => f32::INFINITY,
                3 => 2.5,
                _ => ((r >> 8) % 2_000_000) as f32 / 1000.0 - 1000.0,
            };
            chunk.copy_from_slice(&f.to_le_bytes());
        }
        out
    }
}

const CASES: usize = 64;

/// Every row assembles: each `target_intrinsic` emits (the immediates 0; a prefetch's a data
/// prefetch of locality 3).
#[test]
fn every_row_emits() {
    for row in ALL {
        let imms: &[u8] = if row.template == Template::Prefetch { &[0, 3, 1] } else { &[0, 0, 0] };
        code_for(&caller(row, imms), X64).unwrap_or_else(|e| panic!("{}: {e:?}", row.name));
    }
    println!("x86_intrinsic::rows: all {} rows emit", ALL.len());
}

// --- Scalar rows against portable models. ---

/// CRC32 (SDM "CRC32"): bit-reflected CRC-32C (polynomial 0x11EDC6F41, reflected 0x82F63B78)
/// of `bytes` bytes of `data`, the accumulator neither inverted in nor out.
fn crc32c(mut crc: u32, data: u64, bytes: u32) -> u32 {
    for k in 0..bytes {
        crc ^= (data >> (8 * k)) as u32 & 0xff;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0x82f6_3b78 & (crc & 1).wrapping_neg());
        }
    }
    crc
}

#[test]
fn crc32_agrees_with_the_model() {
    let mut g = Gen(0x1234_5678);
    for (name, bytes) in [("llvm.x86.sse42.crc32.32.8", 1), ("llvm.x86.sse42.crc32.32.16", 2), ("llvm.x86.sse42.crc32.32.32", 4), ("llvm.x86.sse42.crc32.64.64", 8)] {
        with(name, &[], |f| {
            for _ in 0..CASES {
                let (crc, data) = (g.next() as u32, g.next());
                let mask = if bytes == 8 { u64::MAX } else { (1u64 << (8 * bytes)) - 1 };
                let got = f(u64::from(crc), data & mask, 0, 0, 0, 0);
                assert_eq!(got, u64::from(crc32c(crc, data, bytes)), "{name}({crc:#x}, {data:#x})");
            }
        });
    }
    println!("x86_intrinsic::crc32: 4 widths x {CASES} cases equal the model");
}

/// PDEP/PEXT/BEXTR/BZHI as the SDM's operation sections define them, at `bits` bits.
fn pdep(src: u64, mask: u64, bits: u32) -> u64 {
    let (mut out, mut k) = (0u64, 0);
    for i in 0..bits {
        if mask >> i & 1 == 1 {
            out |= (src >> k & 1) << i;
            k += 1;
        }
    }
    out
}

fn pext(src: u64, mask: u64, bits: u32) -> u64 {
    let (mut out, mut k) = (0u64, 0);
    for i in 0..bits {
        if mask >> i & 1 == 1 {
            out |= (src >> i & 1) << k;
            k += 1;
        }
    }
    out
}

fn bextr(src: u64, control: u64, bits: u32) -> u64 {
    let (start, len) = (control & 0xff, control >> 8 & 0xff);
    (0..bits as u64).filter(|&i| i < len && start + i < u64::from(bits)).fold(0, |out, i| out | (src >> (start + i) & 1) << i)
}

fn bzhi(src: u64, index: u64, bits: u32) -> u64 {
    let n = index & 0xff;
    if n >= u64::from(bits) { src } else { src & ((1u64 << n) - 1) }
}

#[test]
fn bit_manipulation_agrees_with_the_model() {
    let mut g = Gen(0xfeed);
    for bits in [32u32, 64] {
        let narrow = |x: u64| if bits == 32 { x & 0xffff_ffff } else { x };
        let models: [(&str, fn(u64, u64, u32) -> u64); 4] = [("bmi.pdep", pdep), ("bmi.pext", pext), ("bmi.bextr", bextr), ("bmi.bzhi", bzhi)];
        for (stem, model) in models {
            let name = format!("llvm.x86.{stem}.{bits}");
            with(&name, &[], |f| {
                for case in 0..CASES {
                    let a = narrow(g.next());
                    // A BEXTR control and a BZHI index in and past range.
                    let b = match (stem, case % 2) {
                        ("bmi.bextr", _) => narrow(g.next() % 80 | (g.next() % 80) << 8),
                        ("bmi.bzhi", 0) => g.next() % 80,
                        _ => narrow(g.next()),
                    };
                    assert_eq!(f(a, b, 0, 0, 0, 0), model(a, b, bits), "{name}({a:#x}, {b:#x})");
                }
            });
        }
    }
    println!("x86_intrinsic::bmi: pdep pext bextr bzhi at 32 and 64 bits x {CASES} cases equal the model");
}

#[test]
fn carry_chains_agree_with_the_model() {
    let mut g = Gen(7);
    for (name, bits, sub) in [
        ("llvm.x86.addcarry.32", 32u32, false),
        ("llvm.x86.addcarry.64", 64, false),
        ("llvm.x86.subborrow.32", 32, true),
        ("llvm.x86.subborrow.64", 64, true),
    ] {
        with(name, &[], |f| {
            for case in 0..CASES {
                let mask = if bits == 64 { u128::from(u64::MAX) } else { 0xffff_ffff };
                let (a, b) = (u128::from(g.next()) & mask, u128::from(g.next()) & mask);
                // A carry-in of any nonzero byte is 1.
                let c = [0u8, 1, 0x80, 0xff][case % 4];
                let cin = u128::from(c != 0);
                let (value, carry) = if sub {
                    let need = b + cin;
                    ((a.wrapping_sub(need)) & mask, a < need)
                } else {
                    let sum = a + b + cin;
                    (sum & mask, sum > mask)
                };
                let mut out = [0u64; 2];
                f(u64::from(c), a as u64, b as u64, out.as_mut_ptr() as u64, 0, 0);
                assert_eq!((out[0], u128::from(out[1])), (u64::from(carry), value), "{name}({c}, {a:#x}, {b:#x})");
            }
        });
    }
    println!("x86_intrinsic::carry: addcarry/subborrow 32 and 64 x {CASES} cases equal the model");
}

/// PCLMULQDQ: the carry-less product of the quadwords `imm` bit 0 and bit 4 select.
#[test]
fn pclmulqdq_agrees_with_the_model() {
    let clmul = |a: u64, b: u64| (0..64).filter(|i| b >> i & 1 == 1).fold(0u128, |acc, i| acc ^ (u128::from(a) << i));
    let mut g = Gen(99);
    for imm in [0x00u8, 0x01, 0x10, 0x11] {
        with("llvm.x86.pclmulqdq", &[imm], |f| {
            for _ in 0..CASES {
                let (a, b): ([u64; 2], [u64; 2]) = ([g.next(), g.next()], [g.next(), g.next()]);
                let mut out = [0u64; 2];
                f(a.as_ptr() as u64, b.as_ptr() as u64, out.as_mut_ptr() as u64, 0, 0, 0);
                let want = clmul(a[usize::from(imm & 1)], b[usize::from(imm >> 4 & 1)]);
                assert_eq!(u128::from(out[0]) | u128::from(out[1]) << 64, want, "imm {imm:#x}");
            }
        });
    }
    println!("x86_intrinsic::pclmulqdq: 4 selectors x {CASES} cases equal the model");
    // VPCLMULQDQ (`llvm.x86.pclmulqdq.256`): the same selection in each 128-bit lane.
    assert!(std::arch::is_x86_feature_detected!("vpclmulqdq") && std::arch::is_x86_feature_detected!("avx2"));
    for imm in [0x00u8, 0x01, 0x10, 0x11] {
        with("llvm.x86.pclmulqdq.256", &[imm], |f| {
            for _ in 0..CASES {
                let a: [u64; 4] = [g.next(), g.next(), g.next(), g.next()];
                let b: [u64; 4] = [g.next(), g.next(), g.next(), g.next()];
                let mut out = [0u64; 4];
                f(a.as_ptr() as u64, b.as_ptr() as u64, out.as_mut_ptr() as u64, 0, 0, 0);
                for lane in 0..2 {
                    let want = clmul(a[2 * lane + usize::from(imm & 1)], b[2 * lane + usize::from(imm >> 4 & 1)]);
                    let got = u128::from(out[2 * lane]) | u128::from(out[2 * lane + 1]) << 64;
                    assert_eq!(got, want, "imm {imm:#x} lane {lane}");
                }
            }
        });
    }
    println!("x86_intrinsic::pclmulqdq.256: 4 selectors x 2 lanes x {CASES} cases equal the model");
}

// --- System rows. ---

#[test]
fn system_rows_answer_as_the_host() {
    // SAFETY: `xgetbv` with ecx 0 on a host whose OSXSAVE is set (checked).
    assert!(std::arch::is_x86_feature_detected!("xsave"));
    let host = unsafe { _xgetbv(0) };
    let xcr0 = with("llvm.x86.xgetbv", &[], |f| f(0, 0, 0, 0, 0, 0));
    assert_eq!(xcr0, host, "XCR0");

    let (t0, t1) = with("llvm.x86.rdtsc", &[], |f| (f(0, 0, 0, 0, 0, 0), f(0, 0, 0, 0, 0, 0)));
    assert!(t0 != 0 && t1 >= t0, "rdtsc {t0} {t1}");
    let mut out = [0u64; 2];
    with("llvm.x86.rdtscp", &[], |f| f(out.as_mut_ptr() as u64, 0, 0, 0, 0, 0));
    assert!(out[0] >= t1 && out[1] <= u64::from(u32::MAX), "rdtscp {out:?}");

    for name in ["llvm.x86.rdrand.16", "llvm.x86.rdrand.32", "llvm.x86.rdrand.64", "llvm.x86.rdseed.16", "llvm.x86.rdseed.32", "llvm.x86.rdseed.64"] {
        let bits: u32 = name.rsplit('.').next().unwrap().parse().unwrap();
        let values: Vec<u64> = with(name, &[], |f| {
            let mut got = Vec::new();
            // A generator may answer "not ready" (CF=0, the value 0); the SDM bounds retries
            // of RDRAND at 10.
            for _ in 0..64 {
                let mut out = [0u64; 2];
                f(out.as_mut_ptr() as u64, 0, 0, 0, 0, 0);
                assert!(out[1] <= 1, "{name}: the flag is 0 or 1");
                assert!(bits == 64 || out[0] >> bits == 0, "{name}: the value fits {bits} bits");
                if out[1] == 1 {
                    got.push(out[0]);
                }
            }
            got
        });
        assert!(values.len() >= 32, "{name}: {} of 64 answered", values.len());
        let distinct: std::collections::BTreeSet<u64> = values.iter().copied().collect();
        assert!(distinct.len() > values.len() / 2, "{name}: random values");
    }

    let mut csr = 0u32;
    with("llvm.x86.sse.stmxcsr", &[], |f| f(&raw mut csr as u64, 0, 0, 0, 0, 0));
    #[allow(deprecated)]
    // SAFETY: reading MXCSR.
    let host_csr = unsafe { _mm_getcsr() };
    assert_eq!(csr, host_csr, "MXCSR");
    with("llvm.x86.sse.ldmxcsr", &[], |f| f(&raw const csr as u64, 0, 0, 0, 0, 0));

    let line = [0u8; 64];
    for name in ["llvm.x86.sse2.lfence", "llvm.x86.sse2.mfence", "llvm.x86.sse.sfence", "llvm.x86.sse2.clflush", "llvm.x86.avx.vzeroupper"] {
        with(name, &[], |f| f(line.as_ptr() as u64, 0, 0, 0, 0, 0));
    }
    for locality in 0..4 {
        with("llvm.prefetch.p0", &[0, locality, 1], |f| f(line.as_ptr() as u64, 0, 0, 0, 0, 0));
    }
    println!("x86_intrinsic::system: xgetbv(0) = {xcr0:#x}, rdtsc counts, 6 generators answer, MXCSR {csr:#x}, fences and prefetches run");
}

// --- Vector rows against the host's `core::arch`. ---

/// `name` (`arity` vector operands of `N` bytes, an `N`-byte result) on generated cases
/// against `host`: the operands' addresses, then the result's (`rdi`, `rsi`, then `rsi` or
/// `rdx`).
fn vectors<const N: usize>(name: &str, imm: u8, floats: bool, arity: usize, host: impl Fn([u8; N], [u8; N]) -> [u8; N]) {
    shifts::<N>(name, imm, floats, arity, Count::Any, host);
}

/// What the second operand of a shift holds: any bytes (most counts past the lane's width,
/// which clear it), or counts below 40 (bits 0 to 39 shifted, and a few past 32) in its low
/// quadword (`psll`/`psrl`) or in each lane of 32 or 64 bits (`psllv`/`psrlv`).
#[derive(Clone, Copy)]
enum Count {
    Any,
    Low64,
    Lanes32,
    Lanes64,
}

fn shifts<const N: usize>(name: &str, imm: u8, floats: bool, arity: usize, count: Count, host: impl Fn([u8; N], [u8; N]) -> [u8; N]) {
    let mut g = Gen(0xabcd ^ u64::from(imm) ^ N as u64);
    with(name, &[imm], |f| {
        for _ in 0..CASES {
            let (a, mut b): ([u8; N], [u8; N]) = if floats { (g.floats(), g.floats()) } else { (g.bytes(), g.bytes()) };
            let lane = match count {
                Count::Any => 0,
                Count::Low64 => {
                    b = [0; N];
                    N
                }
                Count::Lanes32 => 4,
                Count::Lanes64 => 8,
            };
            if lane != 0 {
                for chunk in b.chunks_mut(lane.min(8)).take(if lane == N { 1 } else { N }) {
                    chunk.fill(0);
                    chunk[0] = (g.next() % 40) as u8;
                }
            }
            let mut out = [0u8; N];
            let (pa, pb, po) = (a.as_ptr() as u64, b.as_ptr() as u64, out.as_mut_ptr() as u64);
            match arity {
                1 => f(pa, po, 0, 0, 0, 0),
                _ => f(pa, pb, po, 0, 0, 0),
            };
            assert_eq!(out, host(a, b), "{name} imm {imm}: {a:02x?} {b:02x?}");
        }
    });
}

/// 16 bytes of any bits as a `__m128i` and back.
fn m128(a: [u8; 16]) -> __m128i {
    // SAFETY: both are 16 bytes of any bits.
    unsafe { core::mem::transmute(a) }
}

fn b128(a: __m128i) -> [u8; 16] {
    // SAFETY: both are 16 bytes of any bits.
    unsafe { core::mem::transmute(a) }
}

fn m256(a: [u8; 32]) -> __m256i {
    // SAFETY: both are 32 bytes of any bits.
    unsafe { core::mem::transmute(a) }
}

fn b256(a: __m256i) -> [u8; 32] {
    // SAFETY: both are 32 bytes of any bits.
    unsafe { core::mem::transmute(a) }
}

fn vec2_16(name: &str, imm: u8, floats: bool, host: impl Fn(__m128i, __m128i) -> __m128i) {
    vectors::<16>(name, imm, floats, 2, |a, b| b128(host(m128(a), m128(b))));
}

fn vec1_16(name: &str, imm: u8, floats: bool, host: impl Fn(__m128i) -> __m128i) {
    vectors::<16>(name, imm, floats, 1, |a, _| b128(host(m128(a))));
}

fn vec2_32(name: &str, imm: u8, floats: bool, host: impl Fn(__m256i, __m256i) -> __m256i) {
    vectors::<32>(name, imm, floats, 2, |a, b| b256(host(m256(a), m256(b))));
}

fn vec1_32(name: &str, imm: u8, floats: bool, host: impl Fn(__m256i) -> __m256i) {
    vectors::<32>(name, imm, floats, 1, |a, _| b256(host(m256(a))));
}

/// SSE..SSE4.1, AES-NI and SHA rows against the host. Every function called is of a feature
/// this host has (checked first).
#[test]
fn sse_rows_agree_with_the_host() {
    assert!(std::arch::is_x86_feature_detected!("ssse3"));
    assert!(std::arch::is_x86_feature_detected!("sse4.1"));
    assert!(std::arch::is_x86_feature_detected!("aes"));
    assert!(std::arch::is_x86_feature_detected!("sha"));
    assert!(std::arch::is_x86_feature_detected!("f16c"));
    // SAFETY (every block below): the host has each feature, checked above.
    unsafe {
        let ps = |a: __m128i| _mm_castsi128_ps(a);
        let si = |a: __m128| _mm_castps_si128(a);
        for imm in 0..8u8 {
            let host = move |a: __m128i, b: __m128i| {
                let (a, b) = (ps(a), ps(b));
                si(match imm {
                    0 => _mm_cmpeq_ps(a, b),
                    1 => _mm_cmplt_ps(a, b),
                    2 => _mm_cmple_ps(a, b),
                    3 => _mm_cmpunord_ps(a, b),
                    4 => _mm_cmpneq_ps(a, b),
                    5 => _mm_cmpnlt_ps(a, b),
                    6 => _mm_cmpnle_ps(a, b),
                    _ => _mm_cmpord_ps(a, b),
                })
            };
            vec2_16("llvm.x86.sse.cmp.ps", imm, true, host);
        }
        vec2_16("llvm.x86.sse.max.ps", 0, true, |a, b| si(_mm_max_ps(ps(a), ps(b))));
        vec2_16("llvm.x86.sse.min.ps", 0, true, |a, b| si(_mm_min_ps(ps(a), ps(b))));
        vec2_16("llvm.x86.ssse3.pshuf.b.128", 0, false, |a, b| _mm_shuffle_epi8(a, b));
        vec2_16("llvm.x86.sse2.pmadd.wd", 0, false, |a, b| _mm_madd_epi16(a, b));
        vec1_16("llvm.x86.sse2.cvtps2dq", 0, true, |a| _mm_cvtps_epi32(ps(a)));
        vec1_16("llvm.x86.sse2.cvttps2dq", 0, true, |a| _mm_cvttps_epi32(ps(a)));
        vec2_16("llvm.x86.sse2.pmulhu.w", 0, false, |a, b| _mm_mulhi_epu16(a, b));
        vec2_16("llvm.x86.ssse3.pmul.hr.sw.128", 0, false, |a, b| _mm_mulhrs_epi16(a, b));
        vec2_16("llvm.x86.sse2.psad.bw", 0, false, |a, b| _mm_sad_epu8(a, b));
        vec2_16("llvm.x86.ssse3.pmadd.ub.sw.128", 0, false, |a, b| _mm_maddubs_epi16(a, b));
        vec2_16("llvm.x86.sse2.packuswb.128", 0, false, |a, b| _mm_packus_epi16(a, b));
        // A count past 31 clears every lane: both small and large counts.
        shifts::<16>("llvm.x86.sse2.psll.d", 0, false, 2, Count::Low64, |a, b| b128(_mm_sll_epi32(m128(a), m128(b))));
        shifts::<16>("llvm.x86.sse2.psrl.d", 0, false, 2, Count::Low64, |a, b| b128(_mm_srl_epi32(m128(a), m128(b))));
        vec2_16("llvm.x86.sse2.psll.d", 0, false, |a, b| _mm_sll_epi32(a, b));
        vec2_16("llvm.x86.sse2.psrl.d", 0, false, |a, b| _mm_srl_epi32(a, b));
        vec1_16("llvm.x86.sse.rcp.ps", 0, true, |a| si(_mm_rcp_ps(ps(a))));
        vec1_16("llvm.x86.sse.rsqrt.ps", 0, true, |a| si(_mm_rsqrt_ps(ps(a))));
        vec1_16("llvm.x86.sse41.round.ps", 0, true, |a| si(_mm_round_ps::<0>(ps(a))));
        vec1_16("llvm.x86.sse41.round.ps", 9, true, |a| si(_mm_round_ps::<9>(ps(a))));
        vec1_16("llvm.x86.vcvtps2ph.128", 0, true, |a| _mm_cvtps_ph::<0>(ps(a)));
        vec2_16("llvm.x86.aesni.aesenc", 0, false, |a, b| _mm_aesenc_si128(a, b));
        vec2_16("llvm.x86.aesni.aesenclast", 0, false, |a, b| _mm_aesenclast_si128(a, b));
        vec2_16("llvm.x86.aesni.aesdec", 0, false, |a, b| _mm_aesdec_si128(a, b));
        vec2_16("llvm.x86.aesni.aesdeclast", 0, false, |a, b| _mm_aesdeclast_si128(a, b));
        vec1_16("llvm.x86.aesni.aesimc", 0, false, |a| _mm_aesimc_si128(a));
        vec1_16("llvm.x86.aesni.aeskeygenassist", 0x1b, false, |a| _mm_aeskeygenassist_si128::<0x1b>(a));
        vec2_16("llvm.x86.sha1msg1", 0, false, |a, b| _mm_sha1msg1_epu32(a, b));
        vec2_16("llvm.x86.sha1msg2", 0, false, |a, b| _mm_sha1msg2_epu32(a, b));
        vec2_16("llvm.x86.sha1nexte", 0, false, |a, b| _mm_sha1nexte_epu32(a, b));
        vec2_16("llvm.x86.sha256msg1", 0, false, |a, b| _mm_sha256msg1_epu32(a, b));
        vec2_16("llvm.x86.sha256msg2", 0, false, |a, b| _mm_sha256msg2_epu32(a, b));
        vec2_16("llvm.x86.sha1rnds4", 2, false, |a, b| _mm_sha1rnds4_epu32::<2>(a, b));
    }
    // sha256rnds2 takes a third vector (`xmm0`, the round constants plus message).
    let mut g = Gen(3);
    with("llvm.x86.sha256rnds2", &[], |f| {
        for _ in 0..CASES {
            let (a, b, k): ([u8; 16], [u8; 16], [u8; 16]) = (g.bytes(), g.bytes(), g.bytes());
            let mut out = [0u8; 16];
            f(a.as_ptr() as u64, b.as_ptr() as u64, k.as_ptr() as u64, out.as_mut_ptr() as u64, 0, 0);
            // SAFETY: the host has SHA (checked above); 16 bytes of any bits.
            let want = b128(unsafe { _mm_sha256rnds2_epu32(m128(a), m128(b), m128(k)) });
            assert_eq!(out, want);
        }
    });
    println!("x86_intrinsic::sse: cmpps x8, 17 SSE rows, 6 AES rows, 7 SHA rows x {CASES} cases equal the host's");
}

/// AVX/AVX2 rows against the host.
#[test]
fn avx2_rows_agree_with_the_host() {
    assert!(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c"));
    // SAFETY (every block below): the host has AVX2 and F16C, checked above.
    unsafe {
        let ps = |a: __m256i| _mm256_castsi256_ps(a);
        let si = |a: __m256| _mm256_castps_si256(a);
        // `permd(a, idx)` is `_mm256_permutevar8x32_epi32(a, idx)`.
        vec2_32("llvm.x86.avx2.permd", 0, false, |a, b| _mm256_permutevar8x32_epi32(a, b));
        vec2_32("llvm.x86.avx2.pmadd.wd", 0, false, |a, b| _mm256_madd_epi16(a, b));
        vec2_32("llvm.x86.avx.cmp.ps.256", 1, true, |a, b| si(_mm256_cmp_ps::<1>(ps(a), ps(b))));
        vec2_32("llvm.x86.avx.cmp.ps.256", 0x1e, true, |a, b| si(_mm256_cmp_ps::<0x1e>(ps(a), ps(b))));
        vec2_32("llvm.x86.avx.max.ps.256", 0, true, |a, b| si(_mm256_max_ps(ps(a), ps(b))));
        vec2_32("llvm.x86.avx.min.ps.256", 0, true, |a, b| si(_mm256_min_ps(ps(a), ps(b))));
        vec2_32("llvm.x86.avx2.pshuf.b", 0, false, |a, b| _mm256_shuffle_epi8(a, b));
        vec1_32("llvm.x86.avx.cvt.ps2dq.256", 0, true, |a| _mm256_cvtps_epi32(ps(a)));
        vec1_32("llvm.x86.avx.cvtt.ps2dq.256", 0, true, |a| _mm256_cvttps_epi32(ps(a)));
        vec2_32("llvm.x86.avx2.pmulhu.w", 0, false, |a, b| _mm256_mulhi_epu16(a, b));
        vec2_32("llvm.x86.avx2.pmul.hr.sw", 0, false, |a, b| _mm256_mulhrs_epi16(a, b));
        shifts::<32>("llvm.x86.avx2.psllv.d.256", 0, false, 2, Count::Lanes32, |a, b| b256(_mm256_sllv_epi32(m256(a), m256(b))));
        shifts::<32>("llvm.x86.avx2.psrlv.d.256", 0, false, 2, Count::Lanes32, |a, b| b256(_mm256_srlv_epi32(m256(a), m256(b))));
        shifts::<32>("llvm.x86.avx2.psrlv.q.256", 0, false, 2, Count::Lanes64, |a, b| b256(_mm256_srlv_epi64(m256(a), m256(b))));
        vec2_32("llvm.x86.avx2.psrlv.q.256", 0, false, |a, b| _mm256_srlv_epi64(a, b));
        vec2_32("llvm.x86.avx2.psad.bw", 0, false, |a, b| _mm256_sad_epu8(a, b));
        vec2_32("llvm.x86.avx2.pmadd.ub.sw", 0, false, |a, b| _mm256_maddubs_epi16(a, b));
        vec1_32("llvm.x86.avx.rcp.ps.256", 0, true, |a| si(_mm256_rcp_ps(ps(a))));
        vec1_32("llvm.x86.avx.rsqrt.ps.256", 0, true, |a| si(_mm256_rsqrt_ps(ps(a))));
        vec1_32("llvm.x86.avx.round.ps.256", 1, true, |a| si(_mm256_round_ps::<1>(ps(a))));
        shifts::<32>("llvm.x86.avx2.psll.d", 0, false, 2, Count::Low64, |a, b| b256(_mm256_sll_epi32(m256(a), _mm256_castsi256_si128(m256(b)))));
        shifts::<32>("llvm.x86.avx2.psrl.d", 0, false, 2, Count::Low64, |a, b| b256(_mm256_srl_epi32(m256(a), _mm256_castsi256_si128(m256(b)))));
        // A 32-byte operand, a 16-byte result: the result's 16 bytes, then zeros (`out` is
        // 32 bytes; the row writes 16).
        vec1_32("llvm.x86.vcvtps2ph.256", 0, true, |a| _mm256_zextsi128_si256(_mm256_cvtps_ph::<0>(ps(a))));
    }
    println!("x86_intrinsic::avx2: 22 AVX/AVX2/F16C rows x {CASES} cases equal the host's");
}
