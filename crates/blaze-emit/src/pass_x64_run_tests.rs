//! The x86-64 Reference tier (pass_x64.rs) RUN on this host: each function emitted as an x86-64
//! code record, sealed, read back and placed by blaze-code's own placer (`place::place`, its
//! x86-64 site completion), its routines' words this test binary's own `fmod`, `__udivti3` and
//! kin, then called and compared with LIR's evaluator (`blaze_lir::eval`) on the same
//! arguments, or with the value Rust's own operation gives.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::alloc::Global;

use blaze_code::image::ImageError;
use blaze_code::place::{self, At, Words};
use blaze_code::record::{CodeView, Symbol, Target};
use blaze_inproc::exec::Executable;
use blaze_lir::{
    Block, Flags, FloatCond, IntCond, Op, Ty, Value,
    eval::{self, Outcome, Val},
    func::Func,
};
use blaze_own::{AVec, Alloc};

use crate::record::{Named, Names, Outside, emit_record_up_to};
use crate::routines::RoutinePlaces;
use crate::tests::{FUEL, edges, mask, one};
use crate::{Arch, BULK_INLINE_MOST, Isa, Os};

pub(crate) const X64: Isa = Isa { arch: Arch::X86_64, lse: false, os: Os::Linux };

unsafe extern "C" {
    /// The unwinder's resume (libgcc_s, which Rust's std links): a landing block's last call.
    fn _Unwind_Resume(exception: *mut u8) -> !;
    fn fmod(a: f64, b: f64) -> f64;
    fn fmodf(a: f32, b: f32) -> f32;
    fn fma(a: f64, b: f64, c: f64) -> f64;
    fn fmaf(a: f32, b: f32, c: f32) -> f32;
    fn memcpy(d: *mut u8, s: *const u8, n: usize) -> *mut u8;
    fn memmove(d: *mut u8, s: *const u8, n: usize) -> *mut u8;
    fn memset(d: *mut u8, c: i32, n: usize) -> *mut u8;
    fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32;
    fn __udivti3(a: u128, b: u128) -> u128;
    fn __umodti3(a: u128, b: u128) -> u128;
    fn __divti3(a: i128, b: i128) -> i128;
    fn __modti3(a: i128, b: i128) -> i128;
    fn __floattidf(a: i128) -> f64;
    fn __floatuntidf(a: u128) -> f64;
    fn __fixdfti(a: f64) -> i128;
    fn __fixunsdfti(a: f64) -> u128;
    fn __floattisf(a: i128) -> f32;
    fn __floatuntisf(a: u128) -> f32;
    fn __fixsfti(a: f32) -> i128;
    fn __fixunssfti(a: f32) -> u128;
    fn snprintf(buf: *mut u8, len: usize, format: *const u8, ...) -> i32;
}

/// Two integers back, in `rax` then `rdx` (psABI 3.2.3).
#[repr(C)]
pub(crate) struct TwoInts(pub u64, pub u64);

/// Two floats back, in `xmm0` then `xmm1`.
#[repr(C)]
pub(crate) struct TwoFloats(pub f64, pub f64);

/// An integer and a float back, in `rax` and `xmm0`.
#[repr(C)]
pub(crate) struct IntFloat(pub u64, pub f64);

/// A test callee of two values, by C name in [`routines`]; garbage above the low byte of its
/// first, which a caller reading an `i8` must clear.
pub(crate) extern "C" fn blaze_test_two_ints(a: u64, b: u64) -> TwoInts {
    TwoInts((a ^ b) | 0x5a5a_5a5a_5a5a_5a00, a.wrapping_sub(b))
}

/// A test callee of two floats.
pub(crate) extern "C" fn blaze_test_two_floats(a: u64, b: u64) -> TwoFloats {
    TwoFloats(f64::from_bits(b), f64::from_bits(a.rotate_left(9)))
}

/// A test callee of an integer and a float.
pub(crate) extern "C" fn blaze_test_int_float(a: u64, b: u64) -> IntFloat {
    IntFloat(a.wrapping_mul(b), f64::from_bits(a ^ 0x0123_4567_89ab_cdef))
}

/// A test callee that hands back its argument register whole: what a caller left above an
/// argument's width.
pub(crate) extern "C" fn blaze_test_whole(a: u64) -> u64 {
    a
}

/// A test callee of `(c: i64, b: i128, a: i64) -> i128` as System V passes it (`b` in rsi:rdx,
/// the return in rax:rdx), each word of each argument in its answer.
pub(crate) extern "C" fn blaze_test_wide(c: u64, b_lo: u64, b_hi: u64, a: u64) -> TwoInts {
    let b = u128::from(b_lo) | u128::from(b_hi) << 64;
    let r = b.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u128::from(c) << 70 ^ u128::from(a.rotate_left(5));
    TwoInts(r as u64, (r >> 64) as u64)
}

/// A test callee of more arguments than System V's registers hold: six integers, an `i128`
/// (stacked whole, at offset 0, as two words), a narrow integer marked `sext` (its eightbyte
/// read, its low 32 bits what the callee may assume), an integer, and nine `f64`s (the ninth
/// stacked). Each word folded in by rotate-and-xor.
#[allow(clippy::too_many_arguments)]
pub(crate) extern "C" fn blaze_test_many(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    lo: u64,
    hi: u64,
    narrow: u64,
    a6: u64,
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    f4: f64,
    f5: f64,
    f6: f64,
    f7: f64,
    f8: f64,
) -> u64 {
    let words = [a0, a1, a2, a3, a4, a5, lo, hi, u64::from(narrow as u32), a6];
    let floats = [f0, f1, f2, f3, f4, f5, f6, f7, f8];
    words.into_iter().chain(floats.map(f64::to_bits)).fold(0u64, |acc, w| acc.rotate_left(7) ^ w)
}

/// The routines a test function may call, by C name, with their addresses.
fn routines() -> [(&'static str, u64); 28] {
    [
        ("_Unwind_Resume", _Unwind_Resume as usize as u64),
        ("blaze_test_many", blaze_test_many as usize as u64),
        ("snprintf", snprintf as usize as u64),
        ("blaze_test_whole", blaze_test_whole as usize as u64),
        ("blaze_test_wide", blaze_test_wide as usize as u64),
        ("__floattisf", __floattisf as usize as u64),
        ("__floatuntisf", __floatuntisf as usize as u64),
        ("__fixsfti", __fixsfti as usize as u64),
        ("__fixunssfti", __fixunssfti as usize as u64),
        ("blaze_test_two_ints", blaze_test_two_ints as usize as u64),
        ("blaze_test_two_floats", blaze_test_two_floats as usize as u64),
        ("blaze_test_int_float", blaze_test_int_float as usize as u64),
        ("fmod", fmod as usize as u64),
        ("fmodf", fmodf as usize as u64),
        ("fma", fma as usize as u64),
        ("fmaf", fmaf as usize as u64),
        ("memcpy", memcpy as usize as u64),
        ("memmove", memmove as usize as u64),
        ("memset", memset as usize as u64),
        ("memcmp", memcmp as usize as u64),
        ("__udivti3", __udivti3 as usize as u64),
        ("__umodti3", __umodti3 as usize as u64),
        ("__divti3", __divti3 as usize as u64),
        ("__modti3", __modti3 as usize as u64),
        ("__floattidf", __floattidf as usize as u64),
        ("__floatuntidf", __floatuntidf as usize as u64),
        ("__fixdfti", __fixdfti as usize as u64),
        ("__fixunsdfti", __fixunsdfti as usize as u64),
    ]
}

pub(crate) struct NoNames;

impl Names for NoNames {
    fn name(&self, _of: Outside) -> Option<Named<'_>> {
        None
    }

    fn routines(&self) -> RoutinePlaces {
        RoutinePlaces::NONE
    }
}

/// The routines' words, at `base` in the order of [`routines`].
struct Table {
    base: u64,
}

impl Words for Table {
    fn word(&mut self, target: Target, _call: bool) -> Result<u64, ImageError> {
        let at = routines().iter().position(|&(name, _)| Symbol::of_name(name) == target.symbol);
        Ok(self.base + 8 * at.unwrap_or_else(|| panic!("a site of {target:?}, which names no routine of the test")) as u64)
    }

    fn value(&mut self, target: Target) -> Result<u64, ImageError> {
        panic!("a relro word of {target:?}: the test functions hold no outside address in data")
    }
}

/// `func` emitted for x86-64, sealed, read back and placed at the addresses it runs at.
pub(crate) fn placed(func: &Func<Global>) -> Executable {
    let alloc = Alloc::global();
    let view = func.view();
    let verified = blaze_lir::verify(view).expect("the test's function is LIR");
    let (record, _, _) = emit_record_up_to(verified, &NoNames, &RoutinePlaces::NONE, X64, BULK_INLINE_MOST, alloc)
        .unwrap_or_else(|why| panic!("{why}\n{}", blaze_lir::print(view)));
    placed_record(record)
}

/// An x86-64 `record` (of any tier) sealed, read back and placed at the addresses it runs at,
/// each site of a C name completed through the test's routine table ([`routines`]).
pub(crate) fn placed_record(record: blaze_code::record::CodeRecord<'_>) -> Executable {
    let alloc = Alloc::global();
    assert_eq!(record.arch, Arch::X86_64);
    let sealed = record.seal().expect("the x86-64 record seals");
    let mut bytes = AVec::new_in(alloc);
    sealed.encode(&mut bytes);
    let code_view = CodeView::read(&bytes).expect("the record reads back");
    let (code_len, relro_len) = (code_view.code().len(), code_view.relro().len());
    let words_at = relro_len.next_multiple_of(8);
    let table = routines();
    Executable::written(code_len, words_at + 8 * table.len(), |code, data| {
        for (k, &(_, address)) in table.iter().enumerate() {
            data[words_at + 8 * k..words_at + 8 * k + 8].copy_from_slice(&address.to_le_bytes());
        }
        let at = At { code: code.as_ptr() as u64, relro: data.as_ptr() as u64 };
        let mut words = Table { base: data.as_ptr() as u64 + words_at as u64 };
        place::place(&code_view, Symbol::of_name("x86_64_run_test"), at, &mut words, &mut code[..code_len], &mut data[..relro_len])
            .unwrap_or_else(|why| panic!("{why}"));
    })
    .expect("the code maps")
}

/// The evaluator's one return on `args`, or `None` where it traps or calls the run undefined.
pub(crate) fn reference(func: &Func<Global>, args: &[u128]) -> Option<u128> {
    let vals: Vec<Val> = args.iter().map(|&it| Val::Int(it)).collect();
    match eval::run_in(func.view(), &vals, FUEL, Global).expect("the evaluator runs it") {
        Outcome::Returned(values) => match values.first() {
            Some(Val::Int(it)) => Some(*it),
            other => panic!("a return the tests do not compare: {other:?}"),
        },
        Outcome::Trapped(_) | Outcome::Undefined { .. } | Outcome::OutOfFuel => None,
    }
}

/// `func` (at most four integer parameters of at most 64 bits, one such return) agrees with the
/// evaluator on `args`, with garbage in the arguments' bits above their widths.
fn agrees(func: &Func<Global>, args: &[u128]) {
    let Some(want) = reference(func, args) else { return };
    let view = func.view();
    let exec = placed(func);
    // SAFETY: an emitted System V function of at most four integer parameters (rdi, rsi, rdx,
    // rcx; one of fewer ignores the rest) returning one integer in rax, mapped while `exec`
    // lives.
    let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { exec.as_fn() };
    let ret_bits = Ty(view.sig(blaze_lir::func::SigId(view.head.sig)).rets[0].ty).bits(64);
    for garbage in [0, u64::MAX, 0x5a5a_a5a5_0f0f_f0f0] {
        let mut machine = [0u64; 4];
        for (at, (inst, &arg)) in view.params(Block(0)).zip(args).enumerate() {
            let bits = view.ty(Value(inst as u32)).bits(64);
            machine[at] = arg as u64 | (garbage & !mask(bits));
        }
        let got = f(machine[0], machine[1], machine[2], machine[3]) & mask(ret_bits);
        assert_eq!(u128::from(got), want, "args {args:x?} (garbage {garbage:#x})\n{}", blaze_lir::print(view));
    }
}

const INT_WIDTHS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];

/// Every binary integer operation at every width, on each width's edges, against the
/// evaluator (a division by zero and `MIN / -1` trap there, and are skipped).
#[test]
fn integer_operations_agree_with_the_evaluator() {
    let ops = [
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::And,
        Op::Or,
        Op::Xor,
        Op::Shl,
        Op::Lshr,
        Op::Ashr,
        Op::Rotl,
        Op::Rotr,
        Op::Udiv,
        Op::Sdiv,
        Op::Urem,
        Op::Srem,
        Op::Umulhi,
        Op::Smulhi,
        Op::UaddSat,
        Op::SaddSat,
        Op::UsubSat,
        Op::SsubSat,
        Op::Umin,
        Op::Umax,
        Op::Smin,
        Op::Smax,
    ];
    for ty in INT_WIDTHS {
        let values = edges(ty.bits(64));
        for op in ops {
            let func = one(&[ty, ty], ty, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
            for &a in &values {
                for &c in &values {
                    agrees(&func, &[a, c]);
                }
            }
        }
    }
}

/// The unary operations and the comparisons, at every width.
#[test]
fn unary_operations_and_comparisons_agree_with_the_evaluator() {
    for ty in INT_WIDTHS {
        let values = edges(ty.bits(64));
        for op in [Op::Neg, Op::Not, Op::Clz, Op::Ctz, Op::Popcnt, Op::Bswap, Op::Bitrev] {
            let func = one(&[ty], ty, |b, v| b.unary(op, Flags::NONE, v[0]));
            for &a in &values {
                agrees(&func, &[a]);
            }
        }
        for cond in IntCond::ALL {
            let func = one(&[ty, ty], Ty::I1, |b, v| b.icmp(cond, v[0], v[1]));
            for &a in &values {
                for &c in &values {
                    agrees(&func, &[a, c]);
                }
            }
        }
    }
}

/// The overflow operations' flag and result, at every width.
#[test]
fn overflow_operations_agree_with_the_evaluator() {
    let ops = [Op::UaddOverflow, Op::SaddOverflow, Op::UsubOverflow, Op::SsubOverflow, Op::UmulOverflow, Op::SmulOverflow];
    for ty in INT_WIDTHS {
        let values = edges(ty.bits(64));
        for op in ops {
            for k in 0..2 {
                let ret = if k == 0 { ty } else { Ty::I1 };
                let func = one(&[ty, ty], ret, |b, v| {
                    let pair = b.overflow(op, v[0], v[1]);
                    b.project(pair, k)
                });
                for &a in &values {
                    for &c in &values {
                        agrees(&func, &[a, c]);
                    }
                }
            }
        }
    }
}

/// `i128` operations through the `u128` C ABI (two registers each way), against Rust's own.
#[test]
fn wide_integers_agree_with_rust() {
    let values: [u128; 9] = [0, 1, 2, 7, u128::MAX, u128::MAX >> 1, 1 << 127, 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, 1 << 64];
    type Wide = extern "C" fn(u128, u128) -> u128;
    let cases: [(Op, fn(u128, u128) -> Option<u128>); 15] = [
        (Op::Add, |a, b| Some(a.wrapping_add(b))),
        (Op::Sub, |a, b| Some(a.wrapping_sub(b))),
        (Op::Mul, |a, b| Some(a.wrapping_mul(b))),
        (Op::And, |a, b| Some(a & b)),
        (Op::Or, |a, b| Some(a | b)),
        (Op::Xor, |a, b| Some(a ^ b)),
        (Op::Shl, |a, b| Some(a << (b % 128))),
        (Op::Lshr, |a, b| Some(a >> (b % 128))),
        (Op::Ashr, |a, b| Some(((a as i128) >> (b % 128)) as u128)),
        (Op::Udiv, |a, b| a.checked_div(b)),
        (Op::Urem, |a, b| a.checked_rem(b)),
        (Op::Sdiv, |a, b| (a as i128).checked_div(b as i128).map(|it| it as u128)),
        (Op::Srem, |a, b| if b == 0 { None } else { Some((a as i128).wrapping_rem(b as i128) as u128) }),
        (Op::UaddSat, |a, b| Some(a.saturating_add(b))),
        (Op::SsubSat, |a, b| Some((a as i128).saturating_sub(b as i128) as u128)),
    ];
    for (op, rust) in cases {
        let func = one(&[Ty::I128, Ty::I128], Ty::I128, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
        let exec = placed(&func);
        // SAFETY: an emitted System V function of two `u128`s (rdi:rsi, rdx:rcx) returning one
        // (rax:rdx), mapped while `exec` lives.
        let f: Wide = unsafe { exec.as_fn() };
        for a in values {
            for b in values {
                if let Some(want) = rust(a, b) {
                    assert_eq!(f(a, b), want, "{op:?} {a:#x} {b:#x}");
                }
            }
        }
    }
    for (op, signed) in [(Op::UmulOverflow, false), (Op::SmulOverflow, true)] {
        let func = one(&[Ty::I128, Ty::I128], Ty::I1, |b, v| {
            let pair = b.overflow(op, v[0], v[1]);
            b.project(pair, 1)
        });
        let exec = placed(&func);
        // SAFETY: as above, returning an `i1` in rax.
        let f: extern "C" fn(u128, u128) -> u64 = unsafe { exec.as_fn() };
        for a in values {
            for b in values {
                let want = match signed {
                    false => a.checked_mul(b).is_none(),
                    true => (a as i128).checked_mul(b as i128).is_none(),
                };
                assert_eq!(f(a, b) & 1, u64::from(want), "{op:?} {a:#x} {b:#x}");
            }
        }
    }
}

fn f64s() -> [f64; 14] {
    [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1e300, -7.25, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 4503599627370497.0]
}

/// IEEE 754-2019 `minimum`: a NaN operand gives NaN, and -0 is below +0 (`f64::minimum`'s
/// meaning, which the pinned toolchain keeps behind `float_minimum_maximum`).
pub(crate) fn minimum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

/// IEEE 754-2019 `maximum`: a NaN operand gives NaN, and +0 is above -0.
pub(crate) fn maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == b {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

/// Float arithmetic, the roundings and the min/max pairs at `f64`, against Rust's own, and
/// each at `f32` too.
#[test]
fn floats_agree_with_rust() {
    let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
    let binary: [(Op, fn(f64, f64) -> f64); 9] = [
        (Op::Fadd, |a, b| a + b),
        (Op::Fsub, |a, b| a - b),
        (Op::Fmul, |a, b| a * b),
        (Op::Fdiv, |a, b| a / b),
        (Op::Frem, |a, b| a % b),
        (Op::FminNum, f64::min),
        (Op::FmaxNum, f64::max),
        (Op::Fminimum, minimum),
        (Op::Fcopysign, f64::copysign),
    ];
    for (op, rust) in binary {
        let func = one(&[Ty::F64, Ty::F64], Ty::F64, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
        let exec = placed(&func);
        // SAFETY: an emitted System V function of two `f64`s (xmm0, xmm1) returning one (xmm0).
        let f: extern "C" fn(f64, f64) -> f64 = unsafe { exec.as_fn() };
        for a in f64s() {
            for b in f64s() {
                let (got, want) = (f(a, b), rust(a, b));
                // `fmin_num` of +0 and -0 may answer either (IEEE 754-2008 minNum); this tier
                // answers the one below, as Arm's FMINNM.
                let zeros = a == 0.0 && b == 0.0 && matches!(op, Op::FminNum | Op::FmaxNum);
                assert!(zeros || same(got, want), "{op:?} {a} {b}: {got} want {want}");
            }
        }
    }
    let unary: [(Op, fn(f64) -> f64); 8] = [
        (Op::Fneg, |a| -a),
        (Op::Fabs, f64::abs),
        (Op::Sqrt, f64::sqrt),
        (Op::Floor, f64::floor),
        (Op::Ceil, f64::ceil),
        (Op::Ftrunc, f64::trunc),
        (Op::Nearest, f64::round_ties_even),
        (Op::Fround, f64::round),
    ];
    for (op, rust) in unary {
        for double in [true, false] {
            let ty = if double { Ty::F64 } else { Ty::F32 };
            let func = one(&[ty], ty, |b, v| b.unary(op, Flags::NONE, v[0]));
            let exec = placed(&func);
            for a in f64s() {
                let (got, want) = match double {
                    true => {
                        // SAFETY: an emitted System V function of an `f64` returning one.
                        let f: extern "C" fn(f64) -> f64 = unsafe { exec.as_fn() };
                        (f(a), rust(a))
                    }
                    false => {
                        // SAFETY: as above, of `f32`s.
                        let f: extern "C" fn(f32) -> f32 = unsafe { exec.as_fn() };
                        (f64::from(f(a as f32)), f64::from(rust(f64::from(a as f32)) as f32))
                    }
                };
                assert!(same(got, want), "{op:?} {ty:?} {a}: {got} want {want}");
            }
        }
    }
    let func = one(&[Ty::F64, Ty::F64, Ty::F64], Ty::F64, |b, v| b.ternary(Op::Fma, Flags::NONE, v[0], v[1], v[2]));
    let exec = placed(&func);
    // SAFETY: an emitted System V function of three `f64`s returning one.
    let f: extern "C" fn(f64, f64, f64) -> f64 = unsafe { exec.as_fn() };
    let (a, b, c) = (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0);
    assert_eq!(f(a, b, c), a.mul_add(b, c), "fma rounds once");
}

/// Every float condition, NaN and the zeros among the operands, against the evaluator.
#[test]
fn float_comparisons_agree_with_the_evaluator() {
    for cond in FloatCond::ALL {
        let func = one(&[Ty::F64, Ty::F64], Ty::I1, |b, v| b.fcmp(cond, v[0], v[1]));
        let exec = placed(&func);
        // SAFETY: an emitted System V function of two `f64`s returning an `i1` in rax.
        let f: extern "C" fn(f64, f64) -> u64 = unsafe { exec.as_fn() };
        for a in f64s() {
            for b in f64s() {
                let want = reference(&func, &[u128::from(a.to_bits()), u128::from(b.to_bits())]).expect("a comparison returns");
                assert_eq!(u128::from(f(a, b)), want, "{cond:?} {a} {b}");
            }
        }
    }
}

/// The conversions between floats and integers saturate as Rust's casts (`as`).
#[test]
fn conversions_agree_with_rust_casts() {
    let to_int: [(Op, Ty, fn(f64) -> u64); 6] = [
        (Op::FptoSi, Ty::I64, |a| a as i64 as u64),
        (Op::FptoUi, Ty::I64, |a| a as u64),
        (Op::FptoSi, Ty::I32, |a| a as i32 as u32 as u64),
        (Op::FptoUi, Ty::I32, |a| u64::from(a as u32)),
        (Op::FptoSi, Ty::I8, |a| a as i8 as u8 as u64),
        (Op::FptoUi, Ty::I16, |a| u64::from(a as u16)),
    ];
    let wide = [1e19, -1e19, 9.3e18, 1.8446744073709552e19, 3e38, -3e38];
    for (op, ty, rust) in to_int {
        let func = one(&[Ty::F64], ty, |b, v| b.convert(op, Flags::NONE, ty, v[0]));
        let exec = placed(&func);
        // SAFETY: an emitted System V function of an `f64` returning an integer in rax.
        let f: extern "C" fn(f64) -> u64 = unsafe { exec.as_fn() };
        for a in f64s().into_iter().chain(wide) {
            assert_eq!(f(a) & mask(ty.bits(64)), rust(a), "{op:?} {ty:?} {a}");
        }
    }
    for (op, signed) in [(Op::FptoSi, true), (Op::FptoUi, false)] {
        let func = one(&[Ty::F64], Ty::I128, |b, v| b.convert(op, Flags::NONE, Ty::I128, v[0]));
        let exec = placed(&func);
        // SAFETY: an emitted System V function of an `f64` returning a `u128` (rax:rdx).
        let f: extern "C" fn(f64) -> u128 = unsafe { exec.as_fn() };
        for a in f64s().into_iter().chain(wide).chain([1e40, -1e40]) {
            let want = if signed { a as i128 as u128 } else { a as u128 };
            assert_eq!(f(a), want, "{op:?} i128 {a}");
        }
    }
    let ints: [u64; 7] = [0, 1, u64::MAX, 1 << 63, (1 << 63) + 1025, 0x8000_0000_0000_0401, 12345];
    for (op, double) in [(Op::UitoFp, true), (Op::SitoFp, true), (Op::UitoFp, false), (Op::SitoFp, false)] {
        let to = if double { Ty::F64 } else { Ty::F32 };
        let func = one(&[Ty::I64], to, |b, v| b.convert(op, Flags::NONE, to, v[0]));
        let exec = placed(&func);
        for a in ints {
            let (got, want) = match double {
                true => {
                    // SAFETY: an emitted System V function of an integer returning an `f64`.
                    let f: extern "C" fn(u64) -> f64 = unsafe { exec.as_fn() };
                    (f(a).to_bits(), if op == Op::UitoFp { (a as f64).to_bits() } else { (a as i64 as f64).to_bits() })
                }
                false => {
                    // SAFETY: as above, returning an `f32`.
                    let f: extern "C" fn(u64) -> f32 = unsafe { exec.as_fn() };
                    let want = if op == Op::UitoFp { a as f32 } else { a as i64 as f32 };
                    (u64::from(f(a).to_bits()), u64::from(want.to_bits()))
                }
            };
            assert_eq!(got, want, "{op:?} {to:?} {a:#x}");
        }
    }
}

/// Two calls of the system's routines in one function (`memcpy`, then a load of what it
/// copied): the import sites complete through blaze-code's placer, and the outgoing frame keeps
/// `rsp` aligned for them.
#[test]
fn routines_are_called_through_their_words() {
    let func = crate::tests::bulk(Op::Memcpy, Some(100));
    let exec = placed(&func);
    // SAFETY: an emitted System V function `f(dst, src) -> i64` that copies 100 bytes.
    let f: extern "C" fn(*mut u8, *const u8) -> u64 = unsafe { exec.as_fn() };
    let src: Vec<u8> = (0..100).collect();
    let mut dst = vec![0u8; 100];
    f(dst.as_mut_ptr(), src.as_ptr());
    assert_eq!(dst, src);
}

/// `f(a) = { <name>(<imm>); a }`: `llvm.x86.sse2.pause` takes no operand, an aarch64 barrier
/// its immediate.
fn hinting(name: &str, imm: Option<u64>) -> Func<Global> {
    one(&[Ty::I64], Ty::I64, |b, v| {
        let params: &[blaze_lir::builder::Param] = match imm {
            Some(_) => &[blaze_lir::builder::Param::of(Ty::I32)],
            None => &[],
        };
        let sig = b.sig(blaze_lir::func::Conv::C, blaze_lir::builder::Variadic::No, params, &[]);
        let id = b.intrinsic(name, sig);
        match imm {
            Some(imm) => {
                let imm = b.iconst(Ty::I32, u128::from(imm));
                b.target_intrinsic(id, &[imm]);
            }
            None => {
                b.target_intrinsic(id, &[]);
            }
        }
        v[0]
    })
}

/// The code `func` emits for `isa`, or the emitter's refusal.
pub(crate) fn code_for(func: &Func<Global>, isa: Isa) -> Result<Vec<u8>, crate::record::RecordEmitError> {
    let alloc = Alloc::global();
    let verified = blaze_lir::verify(func.view()).expect("the test's function is LIR");
    let (record, _, _) = emit_record_up_to(verified, &NoNames, &RoutinePlaces::NONE, isa, BULK_INLINE_MOST, alloc)?;
    let sealed = record.seal().expect("the record seals");
    let mut bytes = AVec::new_in(alloc);
    sealed.encode(&mut bytes);
    Ok(CodeView::read(&bytes).expect("the record reads back").code().to_vec())
}

/// core's `hint::spin_loop` on x86-64 is stdarch's `_mm_pause`, `llvm.x86.sse2.pause`: the
/// x86-64 Reference tier emits it as `pause` (`F3 90`) and the function runs and agrees with
/// the evaluator, which gives it no effect. Each architecture refuses the other's hint by
/// name. Control: with pass_x64's `Op::TargetIntrinsic` arm refusing every name (as before
/// it), `code_for` here is `Err` and the first `expect` fails.
#[test]
fn spin_loop_pause_runs_and_other_architectures_hints_are_refused() {
    let pause = hinting("llvm.x86.sse2.pause", None);
    let code = code_for(&pause, X64).expect("x86-64 lowers `pause`");
    assert!(code.windows(2).any(|w| w == [0xf3, 0x90]), "no `pause` in {code:02x?}");
    for a in [0, 7, u64::MAX] {
        agrees(&pause, &[u128::from(a)]);
    }
    let arm64 = Isa { arch: Arch::Arm64, lse: true, os: Os::Linux };
    let refused = code_for(&pause, arm64).expect_err("aarch64 has no `pause`");
    assert!(
        matches!(
            refused,
            crate::record::RecordEmitError::Emit(crate::EmitError::Unsupported {
                op: Op::TargetIntrinsic,
                why: "a target intrinsic blaze has no aarch64 encoding for",
                ..
            })
        ),
        "{refused:?}"
    );
    let isb = hinting("llvm.aarch64.isb", Some(15));
    let refused = code_for(&isb, X64).expect_err("x86-64 has no `isb`");
    assert!(
        matches!(
            refused,
            crate::record::RecordEmitError::Emit(crate::EmitError::Unsupported { op: Op::TargetIntrinsic, why, .. })
                if why.starts_with("a target intrinsic blaze has no x86-64 encoding for")
        ),
        "{refused:?}"
    );
    println!("pause at {:?} of {} bytes", code.windows(2).position(|w| w == [0xf3, 0x90]), code.len());
}
