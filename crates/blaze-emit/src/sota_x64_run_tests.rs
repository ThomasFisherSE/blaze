//! The x86-64 Sota tier RUN on this host, against LIR's evaluator, beside the x86-64 Reference
//! tier (pass_x64_run_tests.rs): each function made into an x86-64 code record by the Sota tier
//! alone (`emit_sota_x64_record`) at both profiles, `fast` (the JIT's first code: the function
//! as built) and `hot` (release export's: the mid-end, its loop and late passes), sealed, read
//! back, placed by blaze-code's placer and called.
//!
//! The refinement: wherever the Sota tier makes a record, the code returns what the evaluator
//! returns (and so what the Reference tier's code returns, which pass_x64_run_tests.rs and the
//! random programs here hold to the same evaluator). A function the Sota tier refuses is counted
//! by its reason and printed, never compared; a test that compared nothing fails.
//!
//! The controls: an `xor` emitted as `or` (`the_oracle_catches_an_xor_emitted_as_or`) and a
//! random program's code returning one more than it computed
//! (`random_programs_catch_a_return_one_more`), each caught by the same comparison.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::alloc::Global;
use std::cell::RefCell;
use std::collections::BTreeMap;

use blaze_code::record::CodeRecord;
use blaze_inproc::exec::Executable;
use blaze_lir::{
    AtomicRmw, Block, Flags, FloatCond, IntCond, Op, Ty, Value,
    builder::{Builder, Full, MemAttrs, Param, Variadic},
    eval::{self, Outcome, Val},
    func::{BlockKind, Conv, Func, RefKind, SlotKind},
};
use blaze_own::Alloc;
use blaze_sim::{Broke, Config, Tape};

use crate::pass_x64_run_tests::{IntFloat, NoNames, TwoFloats, placed_record, reference};
use crate::record::{Named, Names, Outside};
use crate::routines::RoutinePlaces;
use crate::sota::SotaRecordAbiOpts;
use crate::tests::{FUEL, WIDTHS, edges, mask, one, random};
use crate::{Arch, Machine, emit_sota_x64_record};

/// The base x86-64 machine (SSE2, no feature bit): what the JIT and the export emit for.
const BASE: Machine = Machine { arch: Arch::X86_64, os: blaze_tier::Os::Linux, features: 0 };

/// The Sota tier's two profiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Profile {
    Fast,
    Hot,
}

const PROFILES: [Profile; 2] = [Profile::Fast, Profile::Hot];

/// What a test compared and what the tier refused, by reason.
#[derive(Default)]
struct Tally {
    compared: usize,
    refused: BTreeMap<(String, &'static str), usize>,
}

impl Tally {
    fn refuse(&mut self, profile: Profile, why: String) {
        let name = match profile {
            Profile::Fast => "fast",
            Profile::Hot => "hot",
        };
        *self.refused.entry((why, name)).or_default() += 1;
    }

    /// Prints the counts and fails a run that compared nothing (a vacuous pass).
    fn report(&self, test: &str) {
        println!("{test}: {} functions compared", self.compared);
        for ((why, profile), n) in &self.refused {
            println!("{test}: refused at {profile}: {n} x {why}");
        }
        assert!(self.compared > 0, "{test} compared no function");
    }
}

/// `func`'s Sota record at `profile`, or the tier's refusal as words.
fn sota_record(func: &Func<Global>, profile: Profile) -> Result<CodeRecord<'static>, String> {
    let alloc = Alloc::global();
    let verified = blaze_lir::verify(func.view()).expect("the test's function is LIR");
    let opts = match profile {
        Profile::Fast => SotaRecordAbiOpts::for_machine_fast(BASE),
        Profile::Hot => SotaRecordAbiOpts::for_machine(BASE),
    };
    emit_sota_x64_record(verified, &NoNames, &RoutinePlaces::NONE, opts, &[], alloc).map(|(record, ..)| record).map_err(|why| {
        let text = why.to_string();
        // The class without the instruction's number.
        match text.find("instruction ") {
            Some(at) => format!("{}{}", &text[..at], text[at..].split_once(':').map_or("", |(_, rest)| rest)),
            None => text,
        }
    })
}

/// `exec`'s answer on `args` (at most four integer parameters of at most 64 bits, one integer
/// return), with `garbage` in the arguments' bits above their widths, masked to the return.
fn call(exec: &Executable, func: &Func<Global>, args: &[u128], garbage: u64) -> u128 {
    let view = func.view();
    // SAFETY: an emitted System V function of at most four integer parameters (rdi, rsi, rdx,
    // rcx; one of fewer ignores the rest) returning one integer in rax, mapped while `exec`
    // lives.
    let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { exec.as_fn() };
    let ret_bits = Ty(view.sig(blaze_lir::func::SigId(view.head.sig)).rets[0].ty).bits(64);
    let mut machine = [0u64; 4];
    for (at, (inst, &arg)) in view.params(Block(0)).zip(args).enumerate() {
        let bits = view.ty(Value(inst as u32)).bits(64);
        machine[at] = arg as u64 | (garbage & !mask(bits));
    }
    u128::from(f(machine[0], machine[1], machine[2], machine[3]) & mask(ret_bits))
}

/// Whether `exec` agrees with the evaluator on every one of `cases`, under three garbages.
fn agrees_on(exec: &Executable, func: &Func<Global>, cases: &[Vec<u128>]) -> Result<(), String> {
    for args in cases {
        let Some(want) = reference(func, args) else { continue };
        for garbage in [0, u64::MAX, 0x5a5a_a5a5_0f0f_f0f0] {
            let got = call(exec, func, args, garbage);
            if got != want {
                return Err(format!("args {args:x?} (garbage {garbage:#x}): got {got:#x}, the evaluator {want:#x}\n{}", blaze_lir::print(func.view())));
            }
        }
    }
    Ok(())
}

/// `func` at each profile: compared on `cases` where the tier makes it, counted where it refuses.
fn check_each(func: &Func<Global>, cases: &[Vec<u128>], tally: &mut Tally) {
    for profile in PROFILES {
        match sota_record(func, profile) {
            Ok(record) => {
                let exec = placed_record(record);
                agrees_on(&exec, func, cases).unwrap_or_else(|why| panic!("{profile:?}: {why}"));
                tally.compared += 1;
            }
            Err(why) => tally.refuse(profile, why),
        }
    }
}

fn pairs(values: &[u128]) -> Vec<Vec<u128>> {
    values.iter().flat_map(|&a| values.iter().map(move |&b| vec![a, b])).collect()
}

const INT_WIDTHS: [Ty; 4] = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];

/// Every binary integer operation at every width (tests.rs `WIDTHS`, `i1` too: its one bit is
/// its sign, which a signed operation of a value kept zero-extended must bring up), on each
/// width's edges (pass_x64_run_tests.rs's list), at both profiles.
#[test]
fn sota_integer_operations_agree_with_the_evaluator() {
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
    let mut tally = Tally::default();
    for ty in WIDTHS {
        let cases = pairs(&edges(ty.bits(64)));
        for op in ops {
            let func = one(&[ty, ty], ty, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
            check_each(&func, &cases, &mut tally);
        }
    }
    tally.report("sota integer operations");
}

/// The unary operations, the comparisons, `select` and the overflow pairs, at every width, `i1`
/// too (`bswap` only at whole bytes).
#[test]
fn sota_unary_comparisons_and_overflow_agree_with_the_evaluator() {
    let mut tally = Tally::default();
    for ty in WIDTHS {
        let values = edges(ty.bits(64));
        let singles: Vec<Vec<u128>> = values.iter().map(|&a| vec![a]).collect();
        let unary = [Op::Neg, Op::Not, Op::Clz, Op::Ctz, Op::Popcnt, Op::Bswap, Op::Bitrev];
        for op in unary.into_iter().filter(|&op| op != Op::Bswap || ty.bits(64) % 8 == 0) {
            let func = one(&[ty], ty, |b, v| b.unary(op, Flags::NONE, v[0]));
            check_each(&func, &singles, &mut tally);
        }
        let cases = pairs(&values);
        for cond in IntCond::ALL {
            let func = one(&[ty, ty], Ty::I1, |b, v| b.icmp(cond, v[0], v[1]));
            check_each(&func, &cases, &mut tally);
            let func = one(&[ty, ty], ty, |b, v| {
                let c = b.icmp(cond, v[0], v[1]);
                b.select(Flags::NONE, c, v[0], v[1])
            });
            check_each(&func, &cases, &mut tally);
        }
        for op in [Op::UaddOverflow, Op::SaddOverflow, Op::UsubOverflow, Op::SsubOverflow, Op::UmulOverflow, Op::SmulOverflow] {
            for k in 0..2 {
                let ret = if k == 0 { ty } else { Ty::I1 };
                let func = one(&[ty, ty], ret, |b, v| {
                    let pair = b.overflow(op, v[0], v[1]);
                    b.project(pair, k)
                });
                check_each(&func, &cases, &mut tally);
            }
        }
    }
    tally.report("sota unary, comparisons and overflow");
}

fn f64s() -> [f64; 14] {
    [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1e300, -7.25, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 4503599627370497.0]
}

/// `memset`, `memcpy` and `memmove` (an overlapping one), inline at a constant length up to 32
/// bytes and the C routine past it or at a run-time length, then `memcmp` at a constant and a
/// run-time length, over two 128-byte stack slots filled from the arguments: the slot's words
/// and the comparisons' signs folded into the return, at both profiles.
#[test]
fn sota_bulk_memory_agrees_with_the_evaluator() {
    let mut tally = Tally::default();
    let edges64 = edges(64);
    let cases: Vec<Vec<u128>> =
        edges64.iter().flat_map(|&a| edges64.iter().map(move |&n| vec![a, (a.wrapping_mul(3) ^ 0x5a) & u128::from(u64::MAX), n])).collect();
    let none = MemAttrs::aligned(0);
    for op in [Op::Memset, Op::Memcpy, Op::Memmove] {
        for len in [None, Some(0u64), Some(7), Some(16), Some(31), Some(32), Some(40)] {
            let func = one(&[Ty::I64, Ty::I64, Ty::I64], Ty::I64, |b, v| {
                let (a, c) = (b.slot(128, 3, SlotKind::Temp), b.slot(128, 3, SlotKind::Temp));
                let (pa, pc) = (b.slot_addr(a), b.slot_addr(c));
                for k in 0..16u32 {
                    let kv = b.iconst(Ty::I64, 0x0101_0101_0101_0101 * u128::from(k + 1));
                    let wa = b.binary(Op::Mul, Flags::NONE, v[0], kv);
                    b.store(Flags::NONE, wa, pa, 8 * k as i32, none);
                    let wc = b.binary(Op::Xor, Flags::NONE, v[1], kv);
                    b.store(Flags::NONE, wc, pc, 8 * k as i32, none);
                }
                let n = match len {
                    Some(n) => b.iconst(Ty::I64, u128::from(n)),
                    None => {
                        let most = b.iconst(Ty::I64, 63);
                        b.binary(Op::And, Flags::NONE, v[2], most)
                    }
                };
                match op {
                    Op::Memset => {
                        let byte = b.convert(Op::Trunc, Flags::NONE, Ty::I8, v[2]);
                        b.bulk(op, Flags::NONE, pc, byte, n, none);
                    }
                    Op::Memmove => {
                        let three = b.iconst(Ty::I64, 3);
                        let past = b.ptr_add(Flags::NONE, pc, three);
                        b.bulk(op, Flags::NONE, past, pc, n, none);
                    }
                    _ => b.bulk(op, Flags::NONE, pc, pa, n, none),
                }
                let mut acc = b.iconst(Ty::I64, 0);
                for k in 0..16u32 {
                    let w = b.load(Ty::I64, Flags::NONE, pc, 8 * k as i32, none);
                    let five = b.iconst(Ty::I64, 5);
                    acc = b.binary(Op::Rotl, Flags::NONE, acc, five);
                    acc = b.binary(Op::Xor, Flags::NONE, acc, w);
                }
                // The signs alone: C's `memcmp` returns any negative or positive `int`.
                let all = b.iconst(Ty::I64, 128);
                let at_run = {
                    let eight = b.iconst(Ty::I64, 8);
                    let shifted = b.binary(Op::Lshr, Flags::NONE, v[2], eight);
                    let most = b.iconst(Ty::I64, 127);
                    b.binary(Op::And, Flags::NONE, shifted, most)
                };
                let zero = b.iconst(Ty::I32, 0);
                for (k, len) in [all, at_run].into_iter().enumerate() {
                    let r = b.memcmp(pa, pc, len, none);
                    let (gt, lt) = (b.icmp(IntCond::Sgt, r, zero), b.icmp(IntCond::Slt, r, zero));
                    let (gt, lt) = (b.convert(Op::Zext, Flags::NONE, Ty::I64, gt), b.convert(Op::Zext, Flags::NONE, Ty::I64, lt));
                    let (gs, ls) = (b.iconst(Ty::I64, 60 + 2 * k as u128), b.iconst(Ty::I64, 61 + 2 * k as u128));
                    let (gt, lt) = (b.binary(Op::Shl, Flags::NONE, gt, gs), b.binary(Op::Shl, Flags::NONE, lt, ls));
                    acc = b.binary(Op::Xor, Flags::NONE, acc, gt);
                    acc = b.binary(Op::Xor, Flags::NONE, acc, lt);
                }
                acc
            });
            check_each(&func, &cases, &mut tally);
        }
    }
    tally.report("sota bulk memory");
}

/// Every `atomic_rmw` kind and `cmpxchg` (one expecting the value there, one expecting another)
/// at every width, on a stack slot holding the first argument: the value seen and the value
/// left folded into the return, against the evaluator, at both profiles.
#[test]
fn sota_atomics_agree_with_the_evaluator() {
    let mut tally = Tally::default();
    let seq = Flags::NONE.with_ordering(blaze_lir::Ordering::SeqCst);
    for ty in INT_WIDTHS {
        let cases = pairs(&edges(ty.bits(64)));
        let attrs = MemAttrs::aligned(ty.bits(64).trailing_zeros() as u8 - 3);
        // `f(a, b)`: `*slot = a; seen = op(slot, b); left = *slot`, `seen ^ rotl(left, 17)`.
        let fold = |b: &mut Builder<Global, Full>, seen: Value, left: Value| {
            let turn = b.iconst(Ty::I64, 17);
            let left = b.binary(Op::Rotl, Flags::NONE, left, turn);
            b.binary(Op::Xor, Flags::NONE, seen, left)
        };
        let wide = |b: &mut Builder<Global, Full>, v: Value| if ty == Ty::I64 { v } else { b.convert(Op::Zext, Flags::NONE, Ty::I64, v) };
        for kind in AtomicRmw::ALL {
            let func = one(&[ty, ty], Ty::I64, |b, v| {
                let slot = b.slot(8, 3, SlotKind::Temp);
                let at = b.slot_addr(slot);
                b.store(Flags::NONE, v[0], at, 0, attrs);
                let seen = b.atomic_rmw(kind, seq, at, v[1], attrs);
                let left = b.load(ty, Flags::NONE, at, 0, attrs);
                let (seen, left) = (wide(b, seen), wide(b, left));
                fold(b, seen, left)
            });
            check_each(&func, &cases, &mut tally);
        }
        for expect_there in [true, false] {
            let func = one(&[ty, ty], Ty::I64, |b, v| {
                let slot = b.slot(8, 3, SlotKind::Temp);
                let at = b.slot_addr(slot);
                b.store(Flags::NONE, v[0], at, 0, attrs);
                let expected = if expect_there { v[0] } else { b.binary(Op::Xor, Flags::NONE, v[0], v[1]) };
                let pair = b.cmpxchg(seq.with_failure(blaze_lir::Ordering::SeqCst), at, expected, v[1], attrs);
                let (seen, ok) = (b.project(pair, 0), b.project(pair, 1));
                let left = b.load(ty, Flags::NONE, at, 0, attrs);
                let (seen, left) = (wide(b, seen), wide(b, left));
                let folded = fold(b, seen, left);
                let ok = b.convert(Op::Zext, Flags::NONE, Ty::I64, ok);
                let top = b.iconst(Ty::I64, 63);
                let ok = b.binary(Op::Shl, Flags::NONE, ok, top);
                b.binary(Op::Xor, Flags::NONE, folded, ok)
            });
            check_each(&func, &cases, &mut tally);
        }
    }
    tally.report("sota atomics");
}

/// A `switch` with small and large case values (past `i32`'s immediate at 64 bits), one case
/// passing an argument, at 8, 32 and 64 bits, against the evaluator, at both profiles.
#[test]
fn sota_switches_agree_with_the_evaluator() {
    let mut tally = Tally::default();
    for ty in [Ty::I8, Ty::I32, Ty::I64] {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(ty), Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let blocks: Vec<Block> = (0..5).map(|_| b.create_block(BlockKind::Normal)).collect();
        b.begin(blocks[0]);
        let (x, y) = (b.param(ty), b.param(Ty::I64));
        let big = match ty.bits(64) {
            8 => 200,
            32 => 0xdead_beef,
            _ => 0x1234_5678_9abc_def0,
        };
        let cases = [(0u128, (blocks[1], &[][..])), (5, (blocks[2], &[][..])), (big, (blocks[3], &[y][..]))];
        b.switch(x, (blocks[4], &[]), &cases);
        for (at, value) in [(1usize, 10u128), (2, 20)] {
            b.begin(blocks[at]);
            let value = b.iconst(Ty::I64, value);
            b.ret(&[value]);
        }
        b.begin(blocks[3]);
        let got = b.param(Ty::I64);
        let one_ = b.iconst(Ty::I64, 1);
        let out = b.binary(Op::Add, Flags::NONE, got, one_);
        b.ret(&[out]);
        b.begin(blocks[4]);
        let value = b.iconst(Ty::I64, 40);
        b.ret(&[value]);
        let func = b.finish_checked().expect("builds");
        let cases: Vec<Vec<u128>> = [0u128, 5, big, 1, 6, 4096, u128::from(mask(ty.bits(64)))]
            .into_iter()
            .map(|x| vec![x & u128::from(mask(ty.bits(64))), 0x77])
            .collect();
        check_each(&func, &cases, &mut tally);
    }
    tally.report("sota switches");
}

/// `func`'s Sota record at `profile` (its calls named by [`Callees`]), placed; a refusal fails
/// the test (for the forms the tier must make).
fn sota_exec(func: &Func<Global>, profile: Profile) -> Executable {
    let verified = blaze_lir::verify(func.view()).expect("the test's function is LIR");
    let opts = match profile {
        Profile::Fast => SotaRecordAbiOpts::for_machine_fast(BASE),
        Profile::Hot => SotaRecordAbiOpts::for_machine(BASE),
    };
    let (record, ..) = emit_sota_x64_record(verified, &Callees, &RoutinePlaces::NONE, opts, &[], Alloc::global())
        .unwrap_or_else(|why| panic!("{profile:?}: refused: {why}\n{}", blaze_lir::print(func.view())));
    placed_record(record)
}

/// Float negation, magnitude, square root, sign copy, the min/max pairs, the widening and
/// narrowing and the conversions to and from integers (saturating, as Rust's `as`), at `f64` and
/// `f32`, against Rust's own (any NaN for a NaN), at both profiles, never refused.
#[test]
fn sota_float_operations_agree_with_rust() {
    let same = |a: f64, b: f64| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits();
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
    let binary: [(Op, fn(f64, f64) -> f64); 6] = [
        (Op::Frem, |a, b| a % b),
        (Op::FminNum, f64::min),
        (Op::FmaxNum, f64::max),
        (Op::Fminimum, crate::pass_x64_run_tests::minimum),
        (Op::Fmaximum, crate::pass_x64_run_tests::maximum),
        (Op::Fcopysign, f64::copysign),
    ];
    let wide = [1e19, -1e19, 9.3e18, 1.8446744073709552e19, 3e38, -3e38, 300.0, -300.0, 65535.5, -129.0, 0.49999999999999994, -3.5, 4503599627370495.5];
    let to_int: [(Op, Ty, fn(f64) -> u64); 8] = [
        (Op::FptoSi, Ty::I64, |a| a as i64 as u64),
        (Op::FptoUi, Ty::I64, |a| a as u64),
        (Op::FptoSi, Ty::I32, |a| a as i32 as u32 as u64),
        (Op::FptoUi, Ty::I32, |a| u64::from(a as u32)),
        (Op::FptoSi, Ty::I16, |a| a as i16 as u16 as u64),
        (Op::FptoUi, Ty::I16, |a| u64::from(a as u16)),
        (Op::FptoSi, Ty::I8, |a| a as i8 as u8 as u64),
        (Op::FptoUi, Ty::I8, |a| u64::from(a as u8)),
    ];
    let ints: Vec<u64> = edges(64).into_iter().map(|it| it as u64).chain([1 << 53, (1 << 53) + 1, (1 << 63) + 1025]).collect();
    for profile in PROFILES {
        for double in [true, false] {
            let fty = if double { Ty::F64 } else { Ty::F32 };
            // An `f32`'s answer, through `f64` both ways.
            let narrow = |a: f64| if double { a } else { f64::from(a as f32) };
            for (op, rust) in unary {
                let exec = sota_exec(&one(&[fty], fty, |b, v| b.unary(op, Flags::NONE, v[0])), profile);
                // SAFETY: an emitted System V function of one float (xmm0) returning one, of the
                // width `double` names (only that one is called), mapped while `exec` lives.
                let (f, g): (extern "C" fn(f64) -> f64, extern "C" fn(f32) -> f32) = unsafe { (exec.as_fn(), exec.as_fn()) };
                for a in f64s().into_iter().chain(wide).map(narrow) {
                    let got = if double { f(a) } else { f64::from(g(a as f32)) };
                    assert!(same(got, narrow(rust(a))), "{profile:?} {op:?} {fty:?} {a}: {got}");
                }
            }
            for (op, rust) in binary {
                let exec = sota_exec(&one(&[fty, fty], fty, |b, v| b.binary(op, Flags::NONE, v[0], v[1])), profile);
                // SAFETY: an emitted System V function of two floats returning one, of the
                // width `double` names (only that one is called), mapped while `exec` lives.
                let (f, g): (extern "C" fn(f64, f64) -> f64, extern "C" fn(f32, f32) -> f32) = unsafe { (exec.as_fn(), exec.as_fn()) };
                for a in f64s().map(narrow) {
                    for c in f64s().map(narrow) {
                        let got = if double { f(a, c) } else { f64::from(g(a as f32, c as f32)) };
                        // `fmin_num` of +0 and -0 may answer either (IEEE 754-2008 minNum).
                        let zeros = a == 0.0 && c == 0.0 && matches!(op, Op::FminNum | Op::FmaxNum);
                        assert!(zeros || same(got, narrow(rust(a, c))), "{profile:?} {op:?} {fty:?} {a} {c}: {got}");
                    }
                }
            }
            for (op, ty, rust) in to_int {
                let exec = sota_exec(&one(&[fty], ty, |b, v| b.convert(op, Flags::NONE, ty, v[0])), profile);
                // SAFETY: an emitted System V function of one float returning an integer in
                // `rax`, of the width `double` names (only that one is called), mapped while
                // `exec` lives.
                let (f, g): (extern "C" fn(f64) -> u64, extern "C" fn(f32) -> u64) = unsafe { (exec.as_fn(), exec.as_fn()) };
                for a in f64s().into_iter().chain(wide).map(narrow) {
                    let got = if double { f(a) } else { g(a as f32) };
                    assert_eq!(got & mask(ty.bits(64)), rust(a), "{profile:?} {op:?} {fty:?} -> {ty:?} {a}");
                }
            }
            for (op, ity) in [(Op::SitoFp, Ty::I64), (Op::UitoFp, Ty::I64), (Op::SitoFp, Ty::I32), (Op::UitoFp, Ty::I32), (Op::SitoFp, Ty::I8), (Op::UitoFp, Ty::I16)] {
                let exec = sota_exec(&one(&[ity], fty, |b, v| b.convert(op, Flags::NONE, fty, v[0])), profile);
                // SAFETY: an emitted System V function of one integer (garbage above its width)
                // returning one float of the width `double` names (only that one is called),
                // mapped while `exec` lives.
                let (f, g): (extern "C" fn(u64) -> f64, extern "C" fn(u64) -> f32) = unsafe { (exec.as_fn(), exec.as_fn()) };
                for &a in &ints {
                    let a = a & mask(ity.bits(64));
                    let signed = (a << (64 - ity.bits(64))).cast_signed() >> (64 - ity.bits(64));
                    let want = match (op == Op::SitoFp, double) {
                        (true, true) => signed as f64,
                        (false, true) => a as f64,
                        (true, false) => f64::from(signed as f32),
                        (false, false) => f64::from(a as f32),
                    };
                    let arg = a | (0x5a5a_5a5a_5a5a_5a5a & !mask(ity.bits(64)));
                    let got = if double { f(arg) } else { f64::from(g(arg)) };
                    assert!(same(got, want), "{profile:?} {op:?} {ity:?} -> {fty:?} {a:#x}: {got} want {want}");
                }
            }
        }
        // `fma` rounds once (C's `fma` on the base set).
        let fma = sota_exec(&one(&[Ty::F64, Ty::F64, Ty::F64], Ty::F64, |b, v| b.ternary(Op::Fma, Flags::NONE, v[0], v[1], v[2])), profile);
        // SAFETY: an emitted System V function of three `f64`s returning one, mapped while `fma`
        // lives.
        let f: extern "C" fn(f64, f64, f64) -> f64 = unsafe { fma.as_fn() };
        let (a, b, c) = (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0);
        assert_eq!(f(a, b, c).to_bits(), a.mul_add(b, c).to_bits(), "{profile:?}: fma rounds once");
        // Widening and narrowing between the two.
        let ext = sota_exec(&one(&[Ty::F32], Ty::F64, |b, v| b.convert(Op::Fpext, Flags::NONE, Ty::F64, v[0])), profile);
        let trunc = sota_exec(&one(&[Ty::F64], Ty::F32, |b, v| b.convert(Op::Fptrunc, Flags::NONE, Ty::F32, v[0])), profile);
        // SAFETY: emitted System V functions of one float returning the other width, mapped
        // while `ext` and `trunc` live.
        let (e, t): (extern "C" fn(f32) -> f64, extern "C" fn(f64) -> f32) = unsafe { (ext.as_fn(), trunc.as_fn()) };
        for a in f64s().into_iter().chain(wide) {
            assert!(same(e(a as f32), f64::from(a as f32)), "{profile:?} fpext {a}");
            assert!(same(f64::from(t(a)), f64::from(a as f32)), "{profile:?} fptrunc {a}");
        }
    }
}

/// The test callees by place: `Outside::Func(k)` is the `k`th of pass_x64_run_tests.rs's.
struct Callees;

const CALLEES: [&str; 4] = ["blaze_test_two_ints", "blaze_test_two_floats", "blaze_test_int_float", "blaze_test_whole"];

/// The C convention's edges: an `sret` function hands its pointer back in `rax`; a narrow
/// return or argument marked `sext` goes sign-extended through the register (what clang's code
/// reads); a narrow parameter's garbage is cleared even where the parameter is spilled. Each at
/// both profiles, never refused, against what Rust computes.
#[test]
fn sota_sret_and_sign_extension_are_the_psabis() {
    let make = sota_exec;
    let sext = |ty: Ty| Param { ext: blaze_lir::func::Ext::Sext, ..Param::of(ty) };
    // `f(out: sret, a)`: `*out = a + 1`, nothing returned (the pointer, in `rax`).
    let sret = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let out = Param { kind: blaze_lir::func::ParamKind::Sret, ..Param::of(Ty::PTR) };
        let sig = b.sig(Conv::C, Variadic::No, &[out, Param::of(Ty::I64)], &[]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let (p, a) = (b.param(Ty::PTR), b.param(Ty::I64));
        let one = b.iconst(Ty::I64, 1);
        let sum = b.binary(Op::Add, Flags::NONE, a, one);
        b.store(Flags::NONE, sum, p, 0, MemAttrs::aligned(3));
        b.ret(&[]);
        b.finish_checked().expect("builds")
    };
    // `f(a) -> i8 sext`: `a` truncated.
    let narrow_ret = one(&[Ty::I64], sext(Ty::I8), |b, v| b.convert(Op::Trunc, Flags::NONE, Ty::I8, v[0]));
    // `f(a) -> i64`: `whole(a as i16 sext)`, what the callee sees of the argument register.
    let narrow_arg = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let a = b.param(Ty::I64);
        let short = b.convert(Op::Trunc, Flags::NONE, Ty::I16, a);
        let callee = b.reference(RefKind::Func, 3);
        let csig = b.sig(Conv::C, Variadic::No, &[sext(Ty::I16)], &[Param::of(Ty::I64)]);
        let whole = b.call(Flags::NONE, callee, csig, &[short]);
        b.ret(&[whole]);
        b.finish_checked().expect("builds")
    };
    // `f(a: i8, .. ) -> i64`: eight narrow parameters live across a call (spilled or in
    // callee-saved registers), summed after it.
    let spilled = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let params = [Param::of(Ty::I8), Param::of(Ty::I16), Param::of(Ty::I32), Param::of(Ty::I8), Param::of(Ty::I16), Param::of(Ty::I32)];
        let sig = b.sig(Conv::C, Variadic::No, &params, &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let values: Vec<Value> = params.iter().map(|p| b.param(p.ty)).collect();
        let callee = b.reference(RefKind::Func, 3);
        let csig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        let zero = b.iconst(Ty::I64, 0);
        let mut acc = b.call(Flags::NONE, callee, csig, &[zero]);
        for v in values {
            let wide = b.convert(Op::Zext, Flags::NONE, Ty::I64, v);
            acc = b.binary(Op::Add, Flags::NONE, acc, wide);
        }
        b.ret(&[acc]);
        b.finish_checked().expect("builds")
    };
    let garbage = 0xa5a5_a5a5_a5a5_a5a5u64;
    for profile in PROFILES {
        let (e_sret, e_ret, e_arg, e_spilled) = (make(&sret, profile), make(&narrow_ret, profile), make(&narrow_arg, profile), make(&spilled, profile));
        // SAFETY: each an emitted System V function of the given integer parameters returning
        // one integer (or the `sret` pointer) in `rax`, mapped while it lives.
        let (f_sret, f_ret, f_arg, f_spilled): (
            extern "C" fn(*mut u64, u64) -> *mut u64,
            extern "C" fn(u64) -> u64,
            extern "C" fn(u64) -> u64,
            extern "C" fn(u64, u64, u64, u64, u64, u64) -> u64,
        ) = unsafe { (e_sret.as_fn(), e_ret.as_fn(), e_arg.as_fn(), e_spilled.as_fn()) };
        for a in edges(64).into_iter().map(|it| it as u64) {
            let mut out = 0u64;
            let back = f_sret(&mut out, a);
            assert_eq!((back, out), (&raw mut out, a.wrapping_add(1)), "{profile:?}: sret of {a:#x}");
            assert_eq!(f_ret(a), i64::from(a as i8) as u64, "{profile:?}: i8 sext return of {a:#x}");
            assert_eq!(f_arg(a), i64::from(a as i16) as u64, "{profile:?}: i16 sext argument of {a:#x}");
            let args = [a as u8 as u64, a as u16 as u64, a as u32 as u64, !a as u8 as u64, !a as u16 as u64, !a as u32 as u64];
            let want = args.iter().fold(0u64, |acc, &it| acc.wrapping_add(it));
            let with = |k: usize, bits: u32| args[k] | (garbage & !mask(bits));
            assert_eq!(
                f_spilled(with(0, 8), with(1, 16), with(2, 32), with(3, 8), with(4, 16), with(5, 32)),
                want,
                "{profile:?}: narrow parameters of {a:#x} with garbage"
            );
        }
    }
}

impl Names for Callees {
    fn name(&self, of: Outside) -> Option<Named<'_>> {
        match of {
            Outside::Func(place) => CALLEES.get(place as usize).map(|&name| Named::C(name)),
            _ => None,
        }
    }

    fn routines(&self) -> RoutinePlaces {
        RoutinePlaces::NONE
    }
}

/// Two-value returns and calls (psABI 3.2.3: integers in `rax` then `rdx`, floats in `xmm0`
/// then `xmm1`), which the evaluator cannot run (it calls no C): each function's record is made
/// at both profiles, never refused, and its answer is the one Rust computes.
#[test]
fn sota_two_value_returns_and_calls_are_the_psabis() {
    let make = sota_exec;
    let new = |rets: &[Ty]| {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let ret_params: Vec<Param> = rets.iter().map(|&ty| Param::of(ty)).collect();
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64), Param::of(Ty::I64)], &ret_params);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let (x, y) = (b.param(Ty::I64), b.param(Ty::I64));
        (b, x, y)
    };
    let cases: Vec<(u64, u64)> = edges(64).iter().flat_map(|&a| edges(64).into_iter().map(move |b| (a as u64, b as u64))).collect();

    // Returns: `(i64, f64)`, `(f64, f64)` and `(f64, i64)` from the arguments.
    let int_float = {
        let (mut b, x, y) = new(&[Ty::I64, Ty::F64]);
        let sum = b.binary(Op::Add, Flags::NONE, x, y);
        let float = b.convert(Op::Bitcast, Flags::NONE, Ty::F64, y);
        b.ret(&[sum, float]);
        b.finish_checked().expect("builds")
    };
    let two_floats = {
        let (mut b, x, y) = new(&[Ty::F64, Ty::F64]);
        let (fx, fy) = (b.convert(Op::Bitcast, Flags::NONE, Ty::F64, x), b.convert(Op::Bitcast, Flags::NONE, Ty::F64, y));
        b.ret(&[fy, fx]);
        b.finish_checked().expect("builds")
    };
    let float_int = {
        let (mut b, x, y) = new(&[Ty::F64, Ty::I64]);
        let fx = b.convert(Op::Bitcast, Flags::NONE, Ty::F64, x);
        let diff = b.binary(Op::Sub, Flags::NONE, x, y);
        b.ret(&[fx, diff]);
        b.finish_checked().expect("builds")
    };
    // Calls: each callee's pair projected, the first callee's first value read as an `i8`.
    let calls = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let args = [Param::of(Ty::I64), Param::of(Ty::I64)];
        let sig = b.sig(Conv::C, Variadic::No, &args, &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let (x, y) = (b.param(Ty::I64), b.param(Ty::I64));
        let mut acc = b.iconst(Ty::I64, 0);
        for (place, rets) in [[Ty::I8, Ty::I64], [Ty::F64, Ty::F64], [Ty::I64, Ty::F64]].into_iter().enumerate() {
            let callee = b.reference(RefKind::Func, place as u32);
            let csig = b.sig(Conv::C, Variadic::No, &args, &[Param::of(rets[0]), Param::of(rets[1])]);
            let pair = b.call(Flags::NONE, callee, csig, &[x, y]);
            for (k, ty) in rets.into_iter().enumerate() {
                let member = b.project(pair, k as u32);
                let bits = if ty == Ty::F64 {
                    b.convert(Op::Bitcast, Flags::NONE, Ty::I64, member)
                } else if ty == Ty::I8 {
                    b.convert(Op::Zext, Flags::NONE, Ty::I64, member)
                } else {
                    member
                };
                let turn = b.iconst(Ty::I64, 7);
                acc = b.binary(Op::Rotl, Flags::NONE, acc, turn);
                acc = b.binary(Op::Xor, Flags::NONE, acc, bits);
            }
        }
        b.ret(&[acc]);
        b.finish_checked().expect("builds")
    };
    let calls_want = |a: u64, b: u64| {
        let two = crate::pass_x64_run_tests::blaze_test_two_ints(a, b);
        let floats = crate::pass_x64_run_tests::blaze_test_two_floats(a, b);
        let mixed = crate::pass_x64_run_tests::blaze_test_int_float(a, b);
        [two.0 & 0xff, two.1, floats.0.to_bits(), floats.1.to_bits(), mixed.0, mixed.1.to_bits()]
            .into_iter()
            .fold(0u64, |acc, bits| acc.rotate_left(7) ^ bits)
    };

    for profile in PROFILES {
        let (e_int_float, e_two_floats, e_float_int, e_calls) =
            (make(&int_float, profile), make(&two_floats, profile), make(&float_int, profile), make(&calls, profile));
        // SAFETY: each an emitted System V function of two integer parameters whose return is
        // the `repr(C)` pair of the same classes (one eightbyte each), mapped while it lives.
        let (f_int_float, f_two_floats, f_float_int, f_calls): (
            extern "C" fn(u64, u64) -> IntFloat,
            extern "C" fn(u64, u64) -> TwoFloats,
            extern "C" fn(u64, u64) -> FloatInt,
            extern "C" fn(u64, u64) -> u64,
        ) = unsafe { (e_int_float.as_fn(), e_two_floats.as_fn(), e_float_int.as_fn(), e_calls.as_fn()) };
        for &(a, b) in &cases {
            let got = f_int_float(a, b);
            assert_eq!((got.0, got.1.to_bits()), (a.wrapping_add(b), b), "{profile:?}: (i64, f64) of {a:#x}, {b:#x}");
            let got = f_two_floats(a, b);
            assert_eq!((got.0.to_bits(), got.1.to_bits()), (b, a), "{profile:?}: (f64, f64) of {a:#x}, {b:#x}");
            let got = f_float_int(a, b);
            assert_eq!((got.0.to_bits(), got.1), (a, a.wrapping_sub(b)), "{profile:?}: (f64, i64) of {a:#x}, {b:#x}");
            assert_eq!(f_calls(a, b), calls_want(a, b), "{profile:?}: the calls of {a:#x}, {b:#x}");
        }
    }
}

/// A float then an integer back, in `xmm0` and `rax`.
#[repr(C)]
struct FloatInt(f64, u64);

/// Float arithmetic and comparisons at `f64` and `f32`, against the evaluator (a float's bits in
/// and out through the integer registers: `bitcast` at both ends).
#[test]
fn sota_floats_agree_with_the_evaluator() {
    let mut tally = Tally::default();
    for (fty, ity) in [(Ty::F64, Ty::I64), (Ty::F32, Ty::I32)] {
        let bits: Vec<u128> = f64s()
            .iter()
            .map(|&a| match fty == Ty::F64 {
                true => u128::from(a.to_bits()),
                false => u128::from((a as f32).to_bits()),
            })
            .collect();
        let cases = pairs(&bits);
        for op in [Op::Fadd, Op::Fsub, Op::Fmul, Op::Fdiv] {
            let func = one(&[ity, ity], ity, |b, v| {
                let x = b.convert(Op::Bitcast, Flags::NONE, fty, v[0]);
                let y = b.convert(Op::Bitcast, Flags::NONE, fty, v[1]);
                let r = b.binary(op, Flags::NONE, x, y);
                b.convert(Op::Bitcast, Flags::NONE, ity, r)
            });
            check_each(&func, &cases, &mut tally);
        }
        for cond in FloatCond::ALL {
            let func = one(&[ity, ity], Ty::I1, |b, v| {
                let x = b.convert(Op::Bitcast, Flags::NONE, fty, v[0]);
                let y = b.convert(Op::Bitcast, Flags::NONE, fty, v[1]);
                b.fcmp(cond, x, y)
            });
            check_each(&func, &cases, &mut tally);
        }
    }
    tally.report("sota floats");
}

/// An `xor`'s code in `record` made an `or` (`48 31 /r` to `48 09 /r`): the planted bug.
fn xor_as_or(record: &mut CodeRecord<'_>) -> bool {
    let code = record.code.as_mut_slice();
    for at in 0..code.len().saturating_sub(2) {
        if matches!(code[at], 0x48 | 0x49 | 0x4c | 0x4d) && code[at + 1] == 0x31 && code[at + 2] >= 0xc0 {
            code[at + 1] = 0x09;
            return true;
        }
    }
    false
}

/// The control: an `xor` of two `i64`s emitted as `or` differs from the evaluator on (1, 1),
/// and the same comparison passes the code as emitted.
#[test]
fn the_oracle_catches_an_xor_emitted_as_or() {
    let func = one(&[Ty::I64, Ty::I64], Ty::I64, |b, v| b.binary(Op::Xor, Flags::NONE, v[0], v[1]));
    let cases = vec![vec![1, 1], vec![0x1234, 0xff]];
    for profile in PROFILES {
        let clean = sota_record(&func, profile).expect("the Sota tier makes an xor");
        agrees_on(&placed_record(clean), &func, &cases).expect("the clean code agrees");
        let mut planted = sota_record(&func, profile).expect("the Sota tier makes an xor");
        assert!(xor_as_or(&mut planted), "{profile:?}: the code holds an `xor r64, r64`");
        let caught = agrees_on(&placed_record(planted), &func, &cases).expect_err("the planted `or` is caught");
        assert!(caught.contains("the evaluator 0x0"), "{caught}");
    }
    println!("sota control: an xor emitted as or is caught at both profiles");
}

thread_local! {
    /// The random programs' tally, per test thread.
    static PROGRAMS: RefCell<Tally> = RefCell::new(Tally::default());
}

/// Whether the code is the tier's own or carries the planted bug.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plant {
    Clean,
    /// The code's return made one more than computed: `inc rax` before each `ret` (`c3`)
    /// that ends the instructions (a planted bug the oracle must catch).
    ReturnPlusOne,
}

/// A random program (tests.rs `random::program`, the tier harness's generator) at both Sota
/// profiles against the evaluator, with garbage above the arguments' widths.
fn sota_program_agrees(tape: &Tape, plant: Plant) -> Result<(), Broke> {
    let (func, args) = random::program(tape).map_err(|why| Broke::Harness(format!("a generated program does not build: {why:?}")))?;
    let view = func.view();
    blaze_lir::verify(view).map_err(|why| Broke::Harness(format!("a generated program does not verify: {why}")))?;
    let want = match eval::run_in(view, &args, FUEL, Global).map_err(|why| Broke::Harness(format!("the evaluator refused a generated program: {why}")))? {
        Outcome::Returned(values) => match values.first() {
            Some(Val::Int(it)) => *it,
            other => return Err(Broke::Harness(format!("a return of other than an integer: {other:?}"))),
        },
        Outcome::Trapped(_) | Outcome::Undefined { .. } | Outcome::OutOfFuel => return Ok(()),
    };
    let ints: Vec<u128> = args
        .iter()
        .map(|a| match a {
            Val::Int(it) => Ok(*it),
            other => Err(Broke::Harness(format!("an argument of other than an integer: {other:?}"))),
        })
        .collect::<Result<_, _>>()?;
    let garbage = tape.next_u64("garbage above the arguments' widths");
    for profile in PROFILES {
        let mut record = match sota_record(&func, profile) {
            Ok(record) => record,
            Err(why) => {
                PROGRAMS.with(|t| t.borrow_mut().refuse(profile, why));
                continue;
            }
        };
        if plant == Plant::ReturnPlusOne && !plus_one_at_return(&mut record) {
            continue;
        }
        tape.reached("a Sota record ran");
        let exec = placed_record(record);
        let got = call(&exec, &func, &ints, garbage) & u128::from(u64::MAX);
        PROGRAMS.with(|t| t.borrow_mut().compared += 1);
        if got != want {
            return Err(Broke::Oracle(format!(
                "at {profile:?} the code returned {got:#x}, the evaluator {want:#x}, on {args:x?}\n{}{}",
                blaze_lir::print(view),
                if profile == Profile::Hot { hot_form_answer(view, &args) } else { String::new() }
            )));
        }
    }
    Ok(())
}

/// Which layer a `hot` disagreement is in: the mid-end's form of `view` (the hot profile's
/// first form) and the evaluator's answer on it. An answer that differs from the evaluator's on
/// `view` is the mid-end's; one that agrees leaves the emitter's.
fn hot_form_answer(view: blaze_lir::View<'_>, args: &[Val]) -> String {
    let superopt = Some(blaze_lir::superopt::SuperoptOpts::apple_silicon());
    match crate::sota::optimize_sota_midend(view, BASE, 3, true, superopt, Alloc::global()) {
        Ok(form) => {
            let answer = eval::run_in(form.view(), args, FUEL, Global);
            format!("the mid-end's form, on which the evaluator answers {answer:x?}:\n{}", blaze_lir::print(form.view()))
        }
        Err(why) => format!("the mid-end refused: {why}"),
    }
}

/// The plant: `inc rax` (`48 ff c0`) put before the code's one `ret` (`c3`), its last byte. Only
/// a record with one `c3` byte, at its end, and no site, word, pad or trap row (so no offset
/// moves and no other instruction's bytes are taken for a `ret`). Answers whether it planted.
fn plus_one_at_return(record: &mut CodeRecord<'_>) -> bool {
    if !record.sites.is_empty() || !record.words.is_empty() || !record.relro.is_empty() || !record.pads.is_empty() || !record.traps.is_empty() {
        return false;
    }
    let code = record.code.as_slice();
    if code.last() != Some(&0xc3) || code.iter().filter(|&&b| b == 0xc3).count() != 1 {
        return false;
    }
    let mut copy: Vec<u8> = code[..code.len() - 1].to_vec();
    copy.extend_from_slice(&[0x48, 0xff, 0xc0, 0xc3]);
    record.code.clear();
    record.code.extend_from_slice(&copy);
    true
}

#[test]
fn sota_random_programs_agree_with_the_evaluator() {
    blaze_sim::check(Config::cases(1000), |tape| sota_program_agrees(tape, Plant::Clean));
    PROGRAMS.with(|t| t.borrow().report("sota random programs"));
}

/// The control of the random programs: a return one more than computed is caught.
#[test]
fn random_programs_catch_a_return_one_more() {
    blaze_sim::control(Config::cases(400), Plant::Clean, Plant::ReturnPlusOne, "the code returned", sota_program_agrees);
}
