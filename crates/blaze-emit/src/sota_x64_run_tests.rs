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

/// `func`'s Sota record at `profile` on the [`BASE`] machine, or the tier's refusal as words.
fn sota_record(func: &Func<Global>, profile: Profile) -> Result<CodeRecord<'static>, String> {
    sota_record_on(func, profile, BASE)
}

/// [`sota_record`] on `machine`.
fn sota_record_on(func: &Func<Global>, profile: Profile, machine: Machine) -> Result<CodeRecord<'static>, String> {
    let alloc = Alloc::global();
    let verified = blaze_lir::verify(func.view()).expect("the test's function is LIR");
    let opts = match profile {
        Profile::Fast => SotaRecordAbiOpts::for_machine_fast(machine),
        Profile::Hot => SotaRecordAbiOpts::for_machine(machine),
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

/// Two integer words back, in `rax` then `rdx` (psABI 3.2.3: an `i128`'s low and high words).
#[repr(C)]
struct Words(u64, u64);

/// `exec`'s answer on `args` (integer parameters filling at most the six integer registers, an
/// `i128` two of them in a row; one integer return, an `i128` in `rax:rdx`), with `garbage` in
/// the arguments' bits above their widths, masked to the return.
fn call(exec: &Executable, func: &Func<Global>, args: &[u128], garbage: u64) -> u128 {
    let view = func.view();
    // SAFETY: an emitted System V function of integer parameters in at most rdi, rsi, rdx, rcx,
    // r8 and r9 (one of fewer ignores the rest) returning one integer in rax (and rdx, its high
    // word, for an `i128`; `Words` is that class), mapped while `exec` lives.
    let f: extern "C" fn(u64, u64, u64, u64, u64, u64) -> Words = unsafe { exec.as_fn() };
    let ret_bits = Ty(view.sig(blaze_lir::func::SigId(view.head.sig)).rets[0].ty).bits(64);
    let mut machine = [0u64; 6];
    let mut at = 0;
    for (inst, &arg) in view.params(Block(0)).zip(args) {
        let bits = view.ty(Value(inst as u32)).bits(64);
        if bits == 128 {
            assert!(at + 2 <= machine.len(), "an i128 argument past the integer registers");
            machine[at] = arg as u64;
            machine[at + 1] = (arg >> 64) as u64;
            at += 2;
        } else {
            assert!(at < machine.len(), "an argument past the integer registers");
            machine[at] = arg as u64 | (garbage & !mask(bits));
            at += 1;
        }
    }
    let Words(lo, hi) = f(machine[0], machine[1], machine[2], machine[3], machine[4], machine[5]);
    match ret_bits {
        128 => u128::from(lo) | u128::from(hi) << 64,
        bits => u128::from(lo & mask(bits)),
    }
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
    check_each_on(func, cases, tally, BASE);
}

/// [`check_each`] on `machine`.
fn check_each_on(func: &Func<Global>, cases: &[Vec<u128>], tally: &mut Tally, machine: Machine) {
    for profile in PROFILES {
        match sota_record_on(func, profile, machine) {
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

/// `clz`, `ctz` and `popcnt` at every width and `i128`, on machines with each count's own bit
/// alone and all three (`Machine::LZCNT`, `BMI1`, `POPCNT`), against the evaluator at both
/// profiles; and the count is its one instruction where its bit is on (`lzcnt` `F3 0F BD`,
/// `tzcnt` `F3 0F BC`, `popcnt` `F3 0F B8`), none where it is off. The host must have all
/// three (every x86-64-v2 core has POPCNT; LZCNT and BMI1 came with Haswell and Piledriver).
#[test]
fn sota_bit_counts_take_each_counts_own_bit() {
    assert!(
        std::is_x86_feature_detected!("lzcnt") && std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("popcnt"),
        "this test runs the counts' own instructions: the host lacks LZCNT, BMI1 or POPCNT"
    );
    let all = Machine::LZCNT | Machine::BMI1 | Machine::POPCNT;
    let has = |code: &[u8], op: u8| code.windows(4).any(|w| w[0] == 0xf3 && (w[1] & 0xf0 == 0x40 && w[2] == 0x0f && w[3] == op || w[1] == 0x0f && w[2] == op));
    let mut tally = Tally::default();
    for features in [0, Machine::LZCNT, Machine::BMI1, Machine::POPCNT, Machine::BMI2, all] {
        let machine = Machine { features, ..BASE };
        for ty in WIDTHS.into_iter().chain([Ty::I128]) {
            let values = if ty == Ty::I128 { wide_edges() } else { edges(ty.bits(64)) };
            let singles: Vec<Vec<u128>> = values.iter().map(|&a| vec![a]).collect();
            for (op, bit, byte) in [(Op::Clz, Machine::LZCNT, 0xbd), (Op::Ctz, Machine::BMI1, 0xbc), (Op::Popcnt, Machine::POPCNT, 0xb8)] {
                let func = one(&[ty], ty, |b, v| b.unary(op, Flags::NONE, v[0]));
                check_each_on(&func, &singles, &mut tally, machine);
                for profile in PROFILES {
                    let Ok(record) = sota_record_on(&func, profile, machine) else { continue };
                    let want = features & bit != 0;
                    // A narrow count the mid-end may fold away; from 32 bits it is made.
                    if want && ty.bits(64) < 32 {
                        continue;
                    }
                    assert_eq!(has(&record.code, byte), want, "{op:?} {ty} at {profile:?} on {features:#x}: its instruction {}", if want { "missing" } else { "made without its bit" });
                }
            }
        }
    }
    tally.report("sota bit counts by their own bits");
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

const CALLEES: [&str; 7] =
    ["blaze_test_two_ints", "blaze_test_two_floats", "blaze_test_int_float", "blaze_test_whole", "blaze_test_wide", "blaze_test_many", "snprintf"];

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

/// An `invoke` of a two-value callee (Rust's call with a landing pad of a function returning a
/// pair, `Option<&str>` say): its members, projected in its normal block, are the callee's, at
/// both profiles, never refused. The landing block resumes (`_Unwind_Resume`); no callee here
/// unwinds.
#[test]
fn sota_invoked_pairs_reach_the_normal_block() {
    let invokes = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let args = [Param::of(Ty::I64), Param::of(Ty::I64)];
        let sig = b.sig(Conv::C, Variadic::No, &args, &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        let normal = b.create_block(BlockKind::Normal);
        let pad = b.create_block(BlockKind::Cleanup);
        b.begin(entry);
        let (x, y) = (b.param(Ty::I64), b.param(Ty::I64));
        let callee = b.reference(RefKind::Func, 2);
        let csig = b.sig(Conv::C, Variadic::No, &args, &[Param::of(Ty::I64), Param::of(Ty::F64)]);
        let pair = b.invoke(Flags::NONE, callee, csig, &[x, y], normal, pad);
        b.begin(normal);
        let int = b.project(pair, 0);
        let float = b.project(pair, 1);
        let bits = b.convert(Op::Bitcast, Flags::NONE, Ty::I64, float);
        let turn = b.iconst(Ty::I64, 7);
        let turned = b.binary(Op::Rotl, Flags::NONE, int, turn);
        let out = b.binary(Op::Xor, Flags::NONE, turned, bits);
        b.ret(&[out]);
        b.begin(pad);
        let exception = b.param(Ty::PTR);
        b.resume(exception);
        b.finish_checked().expect("builds")
    };
    let cases: Vec<(u64, u64)> = edges(64).iter().flat_map(|&a| edges(64).into_iter().map(move |b| (a as u64, b as u64))).collect();
    for profile in PROFILES {
        let exec = sota_exec(&invokes, profile);
        // SAFETY: an emitted System V function of two integer parameters returning one, mapped
        // while `exec` lives.
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { exec.as_fn() };
        for &(a, b) in &cases {
            let mixed = crate::pass_x64_run_tests::blaze_test_int_float(a, b);
            assert_eq!(f(a, b), mixed.0.rotate_left(7) ^ mixed.1.to_bits(), "{profile:?}: the invoke of {a:#x}, {b:#x}");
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
    sota_shaped_program_agrees(tape, plant, None)
}

/// A random program of the generator widened to `i128` and more operations (`random::WIDE`),
/// as [`sota_program_agrees`].
fn sota_wide_program_agrees(tape: &Tape, plant: Plant) -> Result<(), Broke> {
    sota_shaped_program_agrees(tape, plant, Some(&random::WIDE))
}

fn sota_shaped_program_agrees(tape: &Tape, plant: Plant, shape: Option<&'static random::Shape>) -> Result<(), Broke> {
    let made = match shape {
        Some(shape) => random::program_with(tape, shape),
        None => random::program(tape),
    };
    let (func, args) = made.map_err(|why| Broke::Harness(format!("a generated program does not build: {why:?}")))?;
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
        let hex: String = record.code.as_slice().iter().map(|b| format!("{b:02x}")).collect();
        let exec = placed_record(record);
        let got = call(&exec, &func, &ints, garbage) & u128::from(u64::MAX);
        PROGRAMS.with(|t| t.borrow_mut().compared += 1);
        if got != want {
            return Err(Broke::Oracle(format!(
                "at {profile:?} the code returned {got:#x}, the evaluator {want:#x}, on {args:x?}\ncode: {hex}\n{}{}",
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

/// The random programs widened to `i128`, the rotates, minima and maxima, saturating
/// operations, bit counts and overflow pairs (`random::WIDE`). Its tally is its own test
/// thread's.
#[test]
fn sota_wide_random_programs_agree_with_the_evaluator() {
    blaze_sim::check_kept(Config::cases(1000), blaze_sim::sim_kept!(), |tape| sota_wide_program_agrees(tape, Plant::Clean));
    PROGRAMS.with(|t| t.borrow().report("sota wide random programs"));
}

/// The control of the wide random programs: a return one more than computed is caught.
#[test]
fn wide_random_programs_catch_a_return_one_more() {
    blaze_sim::control(Config::cases(400), Plant::Clean, Plant::ReturnPlusOne, "the code returned", sota_wide_program_agrees);
}

/// `i128`'s edges: the ends of each word and of the whole, carries across the words, each
/// shift's edge counts (0, 63, 64, 127, and 128 and past, taken modulo 128), and mixed words.
fn wide_edges() -> Vec<u128> {
    let mut out: Vec<u128> = vec![
        0,
        1,
        2,
        3,
        63,
        64,
        65,
        100,
        127,
        128,
        200,
        u128::from(u64::MAX),
        1 << 64,
        (1 << 64) + 1,
        u128::from(u64::MAX) << 64,
        1 << 63,
        i128::MAX as u128,
        i128::MIN as u128,
        (i128::MIN + 1) as u128,
        u128::MAX,
        u128::MAX - 1,
        (-2i128) as u128,
        (-64i128) as u128,
        0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        0x5a5a_5a5a_5a5a_5a5a_a5a5_a5a5_a5a5_a5a5,
        0x8000_0000_0000_0000_0000_0000_0000_0001,
    ];
    out.sort();
    out.dedup();
    out
}

/// Rust's own answer of a binary `op` at `i128`, `None` where LIR traps (a zero divisor, `MIN /
/// -1`); each shift and rotate by its count modulo 128, as LIR's.
fn rust_wide_binary(op: Op, a: u128, b: u128) -> Option<u128> {
    let (sa, sb) = (a as i128, b as i128);
    let k = (b % 128) as u32;
    Some(match op {
        Op::Add => a.wrapping_add(b),
        Op::Sub => a.wrapping_sub(b),
        Op::Mul => a.wrapping_mul(b),
        Op::And => a & b,
        Op::Or => a | b,
        Op::Xor => a ^ b,
        Op::Shl => a << k,
        Op::Lshr => a >> k,
        Op::Ashr => (sa >> k) as u128,
        Op::Rotl => a.rotate_left(k),
        Op::Rotr => a.rotate_right(k),
        Op::Udiv => a.checked_div(b)?,
        Op::Urem => a.checked_rem(b)?,
        Op::Sdiv => sa.checked_div(sb)? as u128,
        Op::Srem if sb == 0 => return None,
        Op::Srem => sa.wrapping_rem(sb) as u128,
        Op::Umin => a.min(b),
        Op::Umax => a.max(b),
        Op::Smin => sa.min(sb) as u128,
        Op::Smax => sa.max(sb) as u128,
        Op::UaddSat => a.saturating_add(b),
        Op::SaddSat => sa.saturating_add(sb) as u128,
        Op::UsubSat => a.saturating_sub(b),
        Op::SsubSat => sa.saturating_sub(sb) as u128,
        _ => panic!("no Rust answer for {op:?}"),
    })
}

/// `func` at each profile, never refused, against `want` (Rust's own answer, `None` where LIR
/// traps) on every case; the evaluator is held to the same answer first.
fn check_wide(func: &Func<Global>, cases: &[Vec<u128>], want: impl Fn(&[u128]) -> Option<u128>, tally: &mut Tally) {
    for args in cases {
        assert_eq!(reference(func, args), want(args), "the evaluator against Rust on {args:x?}\n{}", blaze_lir::print(func.view()));
    }
    for profile in PROFILES {
        let record = sota_record(func, profile).unwrap_or_else(|why| panic!("{profile:?}: refused: {why}\n{}", blaze_lir::print(func.view())));
        let exec = placed_record(record);
        for args in cases {
            let Some(want) = want(args) else { continue };
            for garbage in [0, u64::MAX, 0x5a5a_a5a5_0f0f_f0f0] {
                let got = call(&exec, func, args, garbage);
                assert_eq!(got, want, "{profile:?}: args {args:x?} (garbage {garbage:#x})\n{}", blaze_lir::print(func.view()));
            }
        }
        tally.compared += 1;
    }
}

/// Every binary integer operation at `i128` against Rust's own `i128`/`u128` on the edges, at
/// both profiles, never refused: in place (`add`/`adc`, the logic ops, shifts by a constant),
/// staged (`mul`, shifts and rotates by a register, minima and maxima, saturation) and by
/// compiler_builtins' routine (the divisions, after LIR's traps).
#[test]
fn sota_i128_binary_operations_agree_with_rust() {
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
        Op::Umin,
        Op::Umax,
        Op::Smin,
        Op::Smax,
        Op::UaddSat,
        Op::SaddSat,
        Op::UsubSat,
        Op::SsubSat,
    ];
    let values = wide_edges();
    let cases = pairs(&values);
    let mut tally = Tally::default();
    for op in ops {
        let func = one(&[Ty::I128, Ty::I128], Ty::I128, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
        check_wide(&func, &cases, |a| rust_wide_binary(op, a[0], a[1]), &mut tally);
        // By each constant (the in-place shifts; a narrow constant's zero high word for `mul`).
        for &k in &values {
            let func = one(&[Ty::I128], Ty::I128, |b, v| {
                let c = b.iconst(Ty::I128, k);
                b.binary(op, Flags::NONE, v[0], c)
            });
            let singles: Vec<Vec<u128>> = values.iter().map(|&a| vec![a]).collect();
            check_wide(&func, &singles, |a| rust_wide_binary(op, a[0], k), &mut tally);
        }
    }
    // A product of two zero-extended words (one `mul`), and of one (`mul` and `imul`).
    for (wide_a, wide_b) in [(false, false), (true, false), (false, true)] {
        let ty = |wide: bool| if wide { Ty::I128 } else { Ty::I64 };
        let func = one(&[ty(wide_a), ty(wide_b)], Ty::I128, |b, v| {
            let x = if wide_a { v[0] } else { b.convert(Op::Zext, Flags::NONE, Ty::I128, v[0]) };
            let y = if wide_b { v[1] } else { b.convert(Op::Zext, Flags::NONE, Ty::I128, v[1]) };
            b.binary(Op::Mul, Flags::NONE, x, y)
        });
        let narrow = |v: u128, wide: bool| if wide { v } else { v & u128::from(u64::MAX) };
        let cases: Vec<Vec<u128>> = pairs(&values).into_iter().map(|c| vec![narrow(c[0], wide_a), narrow(c[1], wide_b)]).collect();
        check_wide(&func, &cases, |a| Some(a[0].wrapping_mul(a[1])), &mut tally);
    }
    tally.report("sota i128 binary operations");
}

/// The unary operations, every comparison, `select`, the overflow pairs and the conversions
/// at `i128`, against Rust's own, at both profiles, never refused.
#[test]
fn sota_i128_unary_comparisons_overflow_and_conversions_agree_with_rust() {
    let values = wide_edges();
    let singles: Vec<Vec<u128>> = values.iter().map(|&a| vec![a]).collect();
    let cases = pairs(&values);
    let mut tally = Tally::default();
    for op in [Op::Neg, Op::Not, Op::Clz, Op::Ctz, Op::Popcnt, Op::Bswap, Op::Bitrev, Op::Freeze] {
        let func = one(&[Ty::I128], Ty::I128, |b, v| b.unary(op, Flags::NONE, v[0]));
        let want = move |a: &[u128]| {
            let a = a[0];
            Some(match op {
                Op::Neg => a.wrapping_neg(),
                Op::Not => !a,
                Op::Clz => u128::from(a.leading_zeros()),
                Op::Ctz => u128::from(a.trailing_zeros()),
                Op::Popcnt => u128::from(a.count_ones()),
                Op::Bswap => a.swap_bytes(),
                Op::Bitrev => a.reverse_bits(),
                _ => a,
            })
        };
        check_wide(&func, &singles, want, &mut tally);
    }
    for cond in IntCond::ALL {
        let holds = move |a: u128, b: u128| {
            let (sa, sb) = (a as i128, b as i128);
            match cond {
                IntCond::Eq => a == b,
                IntCond::Ne => a != b,
                IntCond::Ult => a < b,
                IntCond::Ule => a <= b,
                IntCond::Ugt => a > b,
                IntCond::Uge => a >= b,
                IntCond::Slt => sa < sb,
                IntCond::Sle => sa <= sb,
                IntCond::Sgt => sa > sb,
                IntCond::Sge => sa >= sb,
            }
        };
        let func = one(&[Ty::I128, Ty::I128], Ty::I1, |b, v| b.icmp(cond, v[0], v[1]));
        check_wide(&func, &cases, |a| Some(u128::from(holds(a[0], a[1]))), &mut tally);
        let func = one(&[Ty::I128, Ty::I128], Ty::I128, |b, v| {
            let c = b.icmp(cond, v[0], v[1]);
            b.select(Flags::NONE, c, v[0], v[1])
        });
        check_wide(&func, &cases, |a| Some(if holds(a[0], a[1]) { a[0] } else { a[1] }), &mut tally);
    }
    for op in [Op::UaddOverflow, Op::SaddOverflow, Op::UsubOverflow, Op::SsubOverflow, Op::UmulOverflow, Op::SmulOverflow] {
        let answer = move |a: u128, b: u128| {
            let (sa, sb) = (a as i128, b as i128);
            let signed = |(value, flag): (i128, bool)| (value as u128, flag);
            match op {
                Op::UaddOverflow => a.overflowing_add(b),
                Op::UsubOverflow => a.overflowing_sub(b),
                Op::UmulOverflow => a.overflowing_mul(b),
                Op::SaddOverflow => signed(sa.overflowing_add(sb)),
                Op::SsubOverflow => signed(sa.overflowing_sub(sb)),
                _ => signed(sa.overflowing_mul(sb)),
            }
        };
        for k in 0..2u32 {
            let ret = if k == 0 { Ty::I128 } else { Ty::I1 };
            let func = one(&[Ty::I128, Ty::I128], ret, |b, v| {
                let pair = b.overflow(op, v[0], v[1]);
                b.project(pair, k)
            });
            check_wide(
                &func,
                &cases,
                |a| {
                    let (value, flag) = answer(a[0], a[1]);
                    Some(if k == 0 { value } else { u128::from(flag) })
                },
                &mut tally,
            );
        }
    }
    // To and from each narrower width; the high word read as a view (`trunc(lshr(x, 64))`).
    for narrow in [Ty::I1, Ty::I8, Ty::I32, Ty::I64] {
        let bits = narrow.bits(64);
        let m = u128::from(mask(bits));
        let narrows: Vec<Vec<u128>> = values.iter().map(|&a| vec![a & m]).collect();
        let sign = move |a: u128| if bits < 128 && a >> (bits - 1) & 1 == 1 { a | !m } else { a };
        let func = one(&[narrow], Ty::I128, |b, v| b.convert(Op::Zext, Flags::NONE, Ty::I128, v[0]));
        check_wide(&func, &narrows, |a| Some(a[0]), &mut tally);
        let func = one(&[narrow], Ty::I128, |b, v| b.convert(Op::Sext, Flags::NONE, Ty::I128, v[0]));
        check_wide(&func, &narrows, |a| Some(sign(a[0])), &mut tally);
        let func = one(&[Ty::I128], narrow, |b, v| b.convert(Op::Trunc, Flags::NONE, narrow, v[0]));
        check_wide(&func, &singles, |a| Some(a[0] & m), &mut tally);
    }
    let func = one(&[Ty::I128], Ty::I64, |b, v| {
        let k = b.iconst(Ty::I128, 64);
        let high = b.binary(Op::Lshr, Flags::NONE, v[0], k);
        b.convert(Op::Trunc, Flags::NONE, Ty::I64, high)
    });
    check_wide(&func, &singles, |a| Some(a[0] >> 64), &mut tally);
    tally.report("sota i128 unary, comparisons, overflow and conversions");
}

/// Float to `i128` and back, at `f64` and `f32`, against Rust's `as` (saturating, `NaN` to 0):
/// compiler_builtins' `__fix*ti`/`__float*ti*` after the out-of-range values decided inline.
#[test]
fn sota_i128_float_conversions_agree_with_rust() {
    let floats = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        -1.0,
        -1.5,
        1.5,
        1e18,
        -1e18,
        1.8446744073709552e19,
        3.0e38,
        -3.0e38,
        1.7014118346046923e38,
        -1.7014118346046923e38,
        3.402823669209385e38,
        1e300,
        -1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for profile in PROFILES {
        for fty in [Ty::F64, Ty::F32] {
            let double = fty == Ty::F64;
            for op in [Op::FptoSi, Op::FptoUi] {
                let func = one(&[fty], Ty::I128, |b, v| b.convert(op, Flags::NONE, Ty::I128, v[0]));
                let exec = sota_exec(&func, profile);
                for &x in &floats {
                    let (got, want) = if double {
                        // SAFETY: an emitted System V function of one `f64` (xmm0) returning an
                        // `i128` in rax:rdx, mapped while `exec` lives.
                        let f: extern "C" fn(f64) -> Words = unsafe { exec.as_fn() };
                        (f(x), if op == Op::FptoSi { x as i128 as u128 } else { x as u128 })
                    } else {
                        // SAFETY: as above, of one `f32`.
                        let f: extern "C" fn(f32) -> Words = unsafe { exec.as_fn() };
                        let x = x as f32;
                        (f(x), if op == Op::FptoSi { x as i128 as u128 } else { x as u128 })
                    };
                    let got = u128::from(got.0) | u128::from(got.1) << 64;
                    assert_eq!(got, want, "{profile:?}: {op:?} {fty:?} of {x:e}");
                }
            }
            for op in [Op::SitoFp, Op::UitoFp] {
                let func = one(&[Ty::I128], fty, |b, v| b.convert(op, Flags::NONE, fty, v[0]));
                let exec = sota_exec(&func, profile);
                for a in wide_edges() {
                    let (lo, hi) = (a as u64, (a >> 64) as u64);
                    let (got, want) = if double {
                        // SAFETY: an emitted System V function of one `i128` (rdi:rsi) returning
                        // an `f64` in xmm0, mapped while `exec` lives.
                        let f: extern "C" fn(u64, u64) -> f64 = unsafe { exec.as_fn() };
                        (f(lo, hi).to_bits(), if op == Op::SitoFp { (a as i128 as f64).to_bits() } else { (a as f64).to_bits() })
                    } else {
                        // SAFETY: as above, returning an `f32`.
                        let f: extern "C" fn(u64, u64) -> f32 = unsafe { exec.as_fn() };
                        let got = u64::from(f(lo, hi).to_bits());
                        (got, u64::from(if op == Op::SitoFp { (a as i128 as f32).to_bits() } else { (a as f32).to_bits() }))
                    };
                    assert_eq!(got, want, "{profile:?}: {op:?} {fty:?} of {a:#x}");
                }
            }
        }
    }
}

/// System V's `i128` passing: in two integer registers in a row (here after one, so not
/// aligned to a pair), back in `rax:rdx`, and into and out of a call (`blaze_test_wide`), with
/// values live across it. At both profiles, never refused, against Rust.
#[test]
fn sota_i128_parameters_calls_and_returns_are_the_psabis() {
    // `f(a: i64, b: i128, c: i64, d: i128) -> i128 = wide(c, b, a) + d`: `b` in rsi:rdx, `d` in
    // r8:r9; the callee's `i128` argument in rsi:rdx, `a`, `d` live across the call.
    let func = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let params = [Param::of(Ty::I64), Param::of(Ty::I128), Param::of(Ty::I64), Param::of(Ty::I128)];
        let sig = b.sig(Conv::C, Variadic::No, &params, &[Param::of(Ty::I128)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let v: Vec<Value> = params.iter().map(|p| b.param(p.ty)).collect();
        let callee = b.reference(RefKind::Func, 4);
        let csig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64), Param::of(Ty::I128), Param::of(Ty::I64)], &[Param::of(Ty::I128)]);
        let back = b.call(Flags::NONE, callee, csig, &[v[2], v[1], v[0]]);
        let sum = b.binary(Op::Add, Flags::NONE, back, v[3]);
        let wide_a = b.convert(Op::Zext, Flags::NONE, Ty::I128, v[0]);
        let out = b.binary(Op::Xor, Flags::NONE, sum, wide_a);
        b.ret(&[out]);
        b.finish_checked().expect("builds")
    };
    let values = wide_edges();
    for profile in PROFILES {
        let exec = sota_exec(&func, profile);
        // SAFETY: an emitted System V function of an `i64`, an `i128`, an `i64` and an `i128`
        // (rdi, rsi:rdx, rcx, r8:r9) returning an `i128` in rax:rdx, mapped while it lives.
        let f: extern "C" fn(u64, u64, u64, u64, u64, u64) -> Words = unsafe { exec.as_fn() };
        for &x in &values {
            for &y in &values {
                let (a, c) = (x as u64, (y >> 32) as u64);
                let (bw, d) = (y, x.rotate_left(17));
                let Words(lo, hi) = f(a, bw as u64, (bw >> 64) as u64, c, d as u64, (d >> 64) as u64);
                let got = u128::from(lo) | u128::from(hi) << 64;
                let back = crate::pass_x64_run_tests::blaze_test_wide(c, bw as u64, (bw >> 64) as u64, a);
                let want = (u128::from(back.0) | u128::from(back.1) << 64).wrapping_add(d) ^ u128::from(a);
                assert_eq!(got, want, "{profile:?}: of {a:#x}, {bw:#x}, {c:#x}, {d:#x}");
            }
        }
    }
}

/// `blaze_test_many`'s parameters (pass_x64_run_tests.rs): six `i64`s, an `i128`, an `i8`
/// marked `sext`, an `i64` and nine `f64`s; past System V's registers from the `i128` on.
fn many_params() -> Vec<Param> {
    let mut params = vec![Param::of(Ty::I64); 6];
    params.push(Param::of(Ty::I128));
    params.push(Param { ext: blaze_lir::func::Ext::Sext, ..Param::of(Ty::I8) });
    params.push(Param::of(Ty::I64));
    params.extend([Param::of(Ty::F64); 9]);
    params
}

/// The type of a function of [`many_params`] as Rust calls it: the `i128` as its two words
/// (stacked at offset 0, 16-aligned, as two `u64`s are), the `i8` as its whole eightbyte.
type Many = extern "C" fn(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, f64, f64, f64, f64, f64, f64, f64, f64, f64) -> u64;

/// Stacked parameters and arguments (psABI 3.2.3): a function of more parameters than System
/// V's registers hold reads the rest from its caller's argument area (an `i128` whole at a
/// 16-aligned offset, a narrow one cleared past its width, the ninth `f64`); a function calling
/// one stores them in its own (a narrow `sext` one extended), with values live across the call.
/// Each at both profiles, never refused, against Rust's own function of the same signature.
#[test]
fn sota_stacked_parameters_and_arguments_are_the_psabis() {
    // The callee: `blaze_test_many`'s fold, made by the tier.
    let callee = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let params = many_params();
        let sig = b.sig(Conv::C, Variadic::No, &params, &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let v: Vec<Value> = params.iter().map(|p| b.param(p.ty)).collect();
        let mut words: Vec<Value> = v[..6].to_vec();
        words.push(b.convert(Op::Trunc, Flags::NONE, Ty::I64, v[6]));
        let k = b.iconst(Ty::I128, 64);
        let high = b.binary(Op::Lshr, Flags::NONE, v[6], k);
        words.push(b.convert(Op::Trunc, Flags::NONE, Ty::I64, high));
        let int = b.convert(Op::Sext, Flags::NONE, Ty::I32, v[7]);
        words.push(b.convert(Op::Zext, Flags::NONE, Ty::I64, int));
        words.push(v[8]);
        for &f in &v[9..] {
            words.push(b.convert(Op::Bitcast, Flags::NONE, Ty::I64, f));
        }
        let mut acc = b.iconst(Ty::I64, 0);
        for w in words {
            let turn = b.iconst(Ty::I64, 7);
            acc = b.binary(Op::Rotl, Flags::NONE, acc, turn);
            acc = b.binary(Op::Xor, Flags::NONE, acc, w);
        }
        b.ret(&[acc]);
        b.finish_checked().expect("builds")
    };
    // The caller: `f(a, b) = blaze_test_many(..from a and b..) ^ a ^ b`.
    let caller = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64), Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let (x, y) = (b.param(Ty::I64), b.param(Ty::I64));
        let mut args = Vec::new();
        for k in 0..6u128 {
            let c = b.iconst(Ty::I64, k * 0x0101_0101_0101_0101);
            args.push(b.binary(if k % 2 == 0 { Op::Xor } else { Op::Add }, Flags::NONE, if k < 3 { x } else { y }, c));
        }
        let (wx, wy) = (b.convert(Op::Zext, Flags::NONE, Ty::I128, x), b.convert(Op::Zext, Flags::NONE, Ty::I128, y));
        let k = b.iconst(Ty::I128, 64);
        let high = b.binary(Op::Shl, Flags::NONE, wy, k);
        args.push(b.binary(Op::Or, Flags::NONE, wx, high));
        args.push(b.convert(Op::Trunc, Flags::NONE, Ty::I8, x));
        args.push(b.binary(Op::Sub, Flags::NONE, y, x));
        for k in 0..9u128 {
            let c = b.iconst(Ty::I64, k * 0x1111_1111_1111_1111);
            let w = b.binary(Op::Xor, Flags::NONE, x, c);
            args.push(b.convert(Op::Bitcast, Flags::NONE, Ty::F64, w));
        }
        let callee = b.reference(RefKind::Func, 5);
        let csig = b.sig(Conv::C, Variadic::No, &many_params(), &[Param::of(Ty::I64)]);
        let back = b.call(Flags::NONE, callee, csig, &args);
        let back = b.binary(Op::Xor, Flags::NONE, back, x);
        let back = b.binary(Op::Xor, Flags::NONE, back, y);
        b.ret(&[back]);
        b.finish_checked().expect("builds")
    };
    let many = crate::pass_x64_run_tests::blaze_test_many;
    let float = |x: u64, k: u64| f64::from_bits(x ^ k.wrapping_mul(0x1111_1111_1111_1111));
    let values: Vec<u64> = edges(64).into_iter().map(|it| it as u64).chain([0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3280]).collect();
    for profile in PROFILES {
        let (e_callee, e_caller) = (sota_exec(&callee, profile), sota_exec(&caller, profile));
        // SAFETY: `e_callee` an emitted System V function of `many_params` (`Many` its words as
        // Rust passes them), `e_caller` of two integers returning one, mapped while they live.
        let (f_callee, f_caller): (Many, extern "C" fn(u64, u64) -> u64) = unsafe { (e_callee.as_fn(), e_caller.as_fn()) };
        for &x in &values {
            for &y in &values {
                let narrow = x | 0xa5a5_a5a5_a5a5_a500;
                let sext = u64::from(x as i8 as i32 as u32);
                let fs: Vec<f64> = (0..9).map(|k| float(y, k)).collect();
                let got = f_callee(x, y, !x, x ^ y, 1, 2, y, x, narrow, x.wrapping_add(y), fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], fs[7], fs[8]);
                let want = many(x, y, !x, x ^ y, 1, 2, y, x, sext, x.wrapping_add(y), fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], fs[7], fs[8]);
                assert_eq!(got, want, "{profile:?}: stacked parameters of {x:#x}, {y:#x}");
                let words: Vec<u64> = (0..6u64)
                    .map(|k| {
                        let (v, c) = (if k < 3 { x } else { y }, k.wrapping_mul(0x0101_0101_0101_0101));
                        if k % 2 == 0 { v ^ c } else { v.wrapping_add(c) }
                    })
                    .collect();
                let fs: Vec<f64> = (0..9).map(|k| float(x, k)).collect();
                let want = many(words[0], words[1], words[2], words[3], words[4], words[5], x, y, sext, y.wrapping_sub(x), fs[0], fs[1], fs[2], fs[3], fs[4], fs[5], fs[6], fs[7], fs[8])
                    ^ x
                    ^ y;
                assert_eq!(f_caller(x, y), want, "{profile:?}: stacked arguments of {x:#x}, {y:#x}");
            }
        }
    }
}

/// A variadic C call (psABI 3.5.7): `snprintf(buf, 32, "%.3f|%ld", x, n)` reads its `double`
/// from `xmm0` only when `al` says a vector register holds one. At both profiles, never
/// refused, against Rust's formatting of the same.
#[test]
fn sota_variadic_calls_say_their_vector_registers() {
    let func = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64), Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let (x, n) = (b.param(Ty::I64), b.param(Ty::I64));
        let (format_slot, buf_slot) = (b.slot(16, 3, SlotKind::Temp), b.slot(32, 3, SlotKind::Temp));
        let (format, buf) = (b.slot_addr(format_slot), b.slot_addr(buf_slot));
        let mut text = [0u8; 16];
        text[..9].copy_from_slice(b"%.3f|%ld\0");
        for (k, word) in text.chunks(8).enumerate() {
            let w = b.iconst(Ty::I64, u128::from(u64::from_le_bytes(word.try_into().expect("8 bytes"))));
            b.store(Flags::NONE, w, format, 8 * k as i32, MemAttrs::aligned(3));
        }
        let zero = b.iconst(Ty::I64, 0);
        for k in 0..4 {
            b.store(Flags::NONE, zero, buf, 8 * k, MemAttrs::aligned(3));
        }
        let len = b.iconst(Ty::I64, 32);
        let float = b.convert(Op::Bitcast, Flags::NONE, Ty::F64, x);
        let callee = b.reference(RefKind::Func, 6);
        let csig = b.sig(Conv::C, Variadic::Yes, &[Param::of(Ty::PTR), Param::of(Ty::I64), Param::of(Ty::PTR)], &[Param::of(Ty::I32)]);
        b.call(Flags::NONE, callee, csig, &[buf, len, format, float, n]);
        let first = b.load(Ty::I64, Flags::NONE, buf, 0, MemAttrs::aligned(3));
        b.ret(&[first]);
        b.finish_checked().expect("builds")
    };
    for profile in PROFILES {
        let exec = sota_exec(&func, profile);
        // SAFETY: an emitted System V function of two integers returning one, mapped while
        // `exec` lives.
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { exec.as_fn() };
        for (x, n) in [(3.14159f64, 7i64), (-2.71828, -12), (100.0, 0), (0.0627, 123_456)] {
            let mut text = format!("{x:.3}|{n}").into_bytes();
            text.resize(8, 0);
            let want = u64::from_le_bytes(text[..8].try_into().expect("8 bytes"));
            assert_eq!(f(x.to_bits(), n as u64), want, "{profile:?}: snprintf of {x}, {n}");
        }
    }
}

/// core's `hint::spin_loop` (`llvm.x86.sse2.pause`) is `pause` (`F3 90`), at both profiles.
#[test]
fn sota_spin_loop_hint_is_pause() {
    let func = {
        let mut b = Builder::<Global, Full>::new_in(64, Global);
        let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I64)], &[Param::of(Ty::I64)]);
        b.set_signature(sig);
        let void = b.sig(Conv::C, Variadic::No, &[], &[]);
        let pause = b.intrinsic("llvm.x86.sse2.pause", void);
        let entry = b.create_block(BlockKind::Normal);
        b.begin(entry);
        let x = b.param(Ty::I64);
        b.target_intrinsic(pause, &[]);
        let one = b.iconst(Ty::I64, 1);
        let r = b.binary(Op::Add, Flags::NONE, x, one);
        b.ret(&[r]);
        b.finish_checked().expect("builds")
    };
    for profile in PROFILES {
        let record = sota_record(&func, profile).unwrap_or_else(|why| panic!("{profile:?}: refused: {why}"));
        assert!(record.code.as_slice().windows(2).any(|w| w == [0xf3, 0x90]), "{profile:?}: no `pause` in the code");
        let exec = placed_record(record);
        assert_eq!(call(&exec, &func, &[41], 0), 42, "{profile:?}");
    }
}

/// The `i128` divisions LIR traps: by zero (each of the four) and `sdiv MIN / -1`.
const WIDE_TRAPS: [(&str, Op, u128, u128); 5] = [
    ("udiv by zero", Op::Udiv, 7, 0),
    ("urem by zero", Op::Urem, 7, 0),
    ("sdiv by zero", Op::Sdiv, 7, 0),
    ("srem by zero", Op::Srem, i128::MIN as u128, 0),
    ("sdiv MIN by -1", Op::Sdiv, i128::MIN as u128, u128::MAX),
];
const WIDE_TRAP_CHILD: &str = "BLAZE_SOTA_I128_TRAP_CHILD";

/// Each trapping `i128` division stops its process on its trap (`ud1`, SIGILL) at both
/// profiles, where the evaluator traps too: each run in a child of this test binary.
#[test]
fn sota_i128_divisions_trap_as_lir_says() {
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let func_of = |op: Op| one(&[Ty::I128, Ty::I128], Ty::I128, |b, v| b.binary(op, Flags::NONE, v[0], v[1]));
    if let Ok(which) = std::env::var(WIDE_TRAP_CHILD) {
        let (name, profile) = which.split_once('@').expect("the child's case");
        let &(_, op, a, b) = WIDE_TRAPS.iter().find(|t| t.0 == name).expect("a known case");
        let profile = if profile == "Fast" { Profile::Fast } else { Profile::Hot };
        let func = func_of(op);
        let exec = placed_record(sota_record(&func, profile).expect("the Sota tier makes it"));
        call(&exec, &func, &[a, b], 0);
        panic!("{which} returned instead of trapping");
    }
    let exe = std::env::current_exe().expect("the test binary's path");
    for (name, op, a, b) in WIDE_TRAPS {
        let func = func_of(op);
        let reference = eval::run_in(func.view(), &[Val::Int(a), Val::Int(b)], FUEL, Global).expect("the evaluator runs it");
        assert!(matches!(reference, Outcome::Trapped(_)), "{name}: the evaluator says {reference:?}");
        for profile in PROFILES {
            let mut child = Command::new(&exe)
                .args(["--exact", "sota_x64_run_tests::sota_i128_divisions_trap_as_lir_says", "--test-threads=1"])
                .env(WIDE_TRAP_CHILD, format!("{name}@{profile:?}"))
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("the child starts");
            let deadline = Instant::now() + Duration::from_secs(60);
            let status = loop {
                if let Some(status) = child.try_wait().expect("the child is waited on") {
                    break status;
                }
                if Instant::now() > deadline {
                    let _ = child.kill();
                    panic!("{name} at {profile:?}: the child ran past its deadline");
                }
                std::thread::sleep(Duration::from_millis(10));
            };
            assert_eq!(status.signal(), Some(4), "{name} at {profile:?}: the child ended {status:?}, not by SIGILL");
        }
    }
}

/// An `adc`'s code in `record` made an `add` (`REX.W 11 /r` to `REX.W 01 /r`): the planted bug.
fn adc_as_add(record: &mut CodeRecord<'_>) -> bool {
    let code = record.code.as_mut_slice();
    for at in 0..code.len().saturating_sub(2) {
        if matches!(code[at], 0x48 | 0x49 | 0x4c | 0x4d) && code[at + 1] == 0x11 && code[at + 2] >= 0xc0 {
            code[at + 1] = 0x01;
            return true;
        }
    }
    false
}

/// The control of the `i128` checks: an `i128` `add` whose high word's `adc` is planted an
/// `add` loses the carry of `u64::MAX + 1`, which the same comparison catches.
#[test]
fn the_oracle_catches_an_i128_carry_dropped() {
    let func = one(&[Ty::I128, Ty::I128], Ty::I128, |b, v| b.binary(Op::Add, Flags::NONE, v[0], v[1]));
    let cases = vec![vec![u128::from(u64::MAX), 1], vec![5, 7]];
    for profile in PROFILES {
        let clean = sota_record(&func, profile).expect("the Sota tier makes an i128 add");
        agrees_on(&placed_record(clean), &func, &cases).expect("the clean code agrees");
        let mut planted = sota_record(&func, profile).expect("the Sota tier makes an i128 add");
        assert!(adc_as_add(&mut planted), "{profile:?}: the code holds an `adc r64, r64`");
        let caught = agrees_on(&placed_record(planted), &func, &cases).expect_err("the planted `add` is caught");
        assert!(caught.contains("the evaluator 0x10000000000000000"), "{caught}");
    }
    println!("sota control: an i128 add's carry dropped is caught at both profiles");
}

/// foldhash's and ahash's folded multiply, `(a as u128 * b as u128)` and the xor of its words:
/// one `mul` at each profile (`Fast`: the zero-extended operands' one product and the words as
/// views; `Hot`: the mid-end's `mul` and `umulhi` fused, `MulWide`), no call, no `imul`. The
/// code is printed for a disassembler.
#[test]
fn sota_folded_multiply_is_one_mul() {
    let func = one(&[Ty::I64, Ty::I64], Ty::I64, |b, v| {
        let (x, y) = (b.convert(Op::Zext, Flags::NONE, Ty::I128, v[0]), b.convert(Op::Zext, Flags::NONE, Ty::I128, v[1]));
        let full = b.binary(Op::Mul, Flags::NONE, x, y);
        let low = b.convert(Op::Trunc, Flags::NONE, Ty::I64, full);
        let k = b.iconst(Ty::I128, 64);
        let shifted = b.binary(Op::Lshr, Flags::NONE, full, k);
        let high = b.convert(Op::Trunc, Flags::NONE, Ty::I64, shifted);
        b.binary(Op::Xor, Flags::NONE, low, high)
    });
    let values: Vec<u128> = edges(64).into_iter().chain([0x9E37_79B9_7F4A_7C15, 0x243F_6A88_85A3_08D3]).collect();
    let cases = pairs(&values);
    for profile in PROFILES {
        let record = sota_record(&func, profile).expect("the Sota tier makes the folded multiply");
        let code = record.code.as_slice().to_vec();
        let hex: String = code.iter().map(|b| format!("{b:02x}")).collect();
        println!("folded multiply at {profile:?}: {} bytes: {hex}", code.len());
        assert!(record.sites.is_empty(), "{profile:?}: the folded multiply calls nothing");
        // `REX.W F7 /4` (`mul r64`), and no `REX.W 0F AF` (`imul r64, r/m64`).
        let muls = code.windows(3).filter(|w| matches!(w[0], 0x48 | 0x49) && w[1] == 0xf7 && w[2] & 0xf8 == 0xe0).count();
        let imuls = code.windows(3).filter(|w| w[0] & 0xf0 == 0x40 && w[1] == 0x0f && w[2] == 0xaf).count();
        assert_eq!((muls, imuls), (1, 0), "{profile:?}: one `mul` and no `imul` in {hex}\n{}", hot_form_answer(func.view(), &[Val::Int(1), Val::Int(2)]));
        let exec = placed_record(record);
        let want = |a: &[u128]| {
            let p = a[0] * a[1];
            Some((p as u64 ^ (p >> 64) as u64) as u128)
        };
        for args in &cases {
            assert_eq!(Some(call(&exec, &func, args, 0)), want(args), "{profile:?}: of {args:x?}");
        }
    }
}
