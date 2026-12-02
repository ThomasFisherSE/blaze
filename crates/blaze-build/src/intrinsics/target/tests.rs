//! The target intrinsics' set and their build (THREADS.md D1). The names are the pinned
//! library's: stdarch `arm_shared/barrier/mod.rs` `link_name = "llvm.aarch64.dmb"`,
//! `"llvm.aarch64.dsb"`, `"llvm.aarch64.isb"`, and `arm_shared/hints.rs`
//! `link_name = "llvm.aarch64.hint"`, each `fn(_: i32)`.
//!
//! `an_unknown_llvm_name_is_refused_by_name` prints "refused: `llvm.aarch64.neon.tbl1` is not a
//! target intrinsic blaze knows"; `a_barrier_builds_and_the_evaluator_gives_it_no_effect`
//! prints "isb #15 built, evaluated: Returned([Int(7)])".

use std::alloc::Global;

use blaze_lir::builder::{Param, Variadic};
use blaze_lir::eval::{Outcome, Val, run_in};
use blaze_lir::func::{BlockKind, Conv};
use blaze_lir::{Builder, Flags, Full, Op, Ty};

use super::{ALL, Target, build, build_pause, named};
use crate::BuildError;

/// "`<name>` is not a target intrinsic blaze knows" (D1): an `llvm.*` name outside the set is
/// refused, never taken as a C function. Without `named`'s exact match this name would
/// either be accepted or refused with another text.
#[test]
fn an_unknown_llvm_name_is_refused_by_name() {
    let error = named("llvm.aarch64.neon.tbl1").expect_err("not a target intrinsic blaze knows");
    let text = error.to_string();
    assert_eq!(text, "`llvm.aarch64.neon.tbl1` is not a target intrinsic blaze knows");
    println!("refused: {text}");
    // A name longer than what the error keeps is cut, and says so.
    let long = "llvm.aarch64.".to_string() + &"x".repeat(100);
    let cut = named(&long).expect_err("not a target intrinsic").to_string();
    assert!(cut.ends_with("...` is not a target intrinsic blaze knows"), "{cut}");
}

/// Every member is found by its own link name and no other.
#[test]
fn every_target_is_named_by_its_link_name() {
    for t in ALL {
        assert_eq!(named(t.link_name()), Ok(t));
    }
    // The match is exact: a prefix or a different case is not the name.
    assert!(named("llvm.aarch64.is").is_err());
    assert!(named("LLVM.aarch64.isb").is_err());
}

/// `f() = { isb #15; 7 }`: the function holds one `target_intrinsic` naming
/// `llvm.aarch64.isb` with the constant 15, and blaze-lir's reference evaluator runs it with no
/// effect (a barrier has no meaning in its single-threaded machine), returning 7. Without the
/// evaluator's arm the run is `EvalError::Unsupported` and the test fails.
#[test]
fn a_barrier_builds_and_the_evaluator_gives_it_no_effect() {
    let mut b = Builder::<Global, Full>::new_in(64, Global);
    let sig = b.sig(Conv::C, Variadic::No, &[], &[Param::of(Ty::I64)]);
    b.set_signature(sig);
    let entry = b.create_block(BlockKind::Normal);
    b.begin(entry);
    let imm = b.iconst(Ty::I32, 15);
    build(&mut b, Target::Aarch64Isb, imm).expect("a constant immediate builds");
    // Declared once per function: a second call names the same row.
    build(&mut b, Target::Aarch64Isb, imm).expect("a constant immediate builds");
    let seven = b.iconst(Ty::I64, 7);
    b.ret(&[seven]);
    let func = b.finish_checked().expect("a hand-built function builds");
    let view = func.view();
    assert_eq!(view.intrinsics.len(), 1, "one declaration of `llvm.aarch64.isb`");
    let calls: Vec<usize> = (0..view.ops.len()).filter(|&i| view.op(i) == Op::TargetIntrinsic).collect();
    assert_eq!(calls.len(), 2);
    let mut o = view.operands(calls[0]);
    assert_eq!(view.intrinsic_name(o.intrinsic()), b"llvm.aarch64.isb");
    let args = o.values();
    assert_eq!(args.len(), 1);
    assert_eq!(view.op(args.get(0).index()), Op::Iconst);
    let outcome = run_in(view, &[], 100, Global).expect("the evaluator models a target intrinsic");
    assert!(matches!(&outcome, Outcome::Returned(values) if values[..] == [Val::Int(7)]), "{outcome:?}");
    println!("isb #15 built, evaluated: {outcome:?}");
}

/// `f() = { pause; 7 }`: stdarch `x86/sse2.rs`'s `#[link_name = "llvm.x86.sse2.pause"] fn
/// pause();` (core's `hint::spin_loop` on x86-64) is named, builds as one operand-less
/// `target_intrinsic` of `fn()`, and the evaluator gives it no effect. Without the `named` arm
/// the name is refused as one blaze does not know, as it was ("`pause` is a target intrinsic
/// (`llvm.x86.sse2.pause`) outside the set the builder builds").
#[test]
fn x86_pause_is_named_builds_with_no_operand_and_has_no_effect() {
    assert_eq!(named("llvm.x86.sse2.pause"), Ok(Target::X86Pause));
    assert_eq!(Target::X86Pause.link_name(), "llvm.x86.sse2.pause");
    let mut b = Builder::<Global, Full>::new_in(64, Global);
    let sig = b.sig(Conv::C, Variadic::No, &[], &[Param::of(Ty::I64)]);
    b.set_signature(sig);
    let entry = b.create_block(BlockKind::Normal);
    b.begin(entry);
    build_pause(&mut b);
    // `build` takes an immediate, which `pause` has none of.
    let imm = b.iconst(Ty::I32, 0);
    let error = build(&mut b, Target::X86Pause, imm).expect_err("`pause` takes no immediate");
    assert!(matches!(error, BuildError::Target { target: Target::X86Pause, .. }), "{error}");
    let seven = b.iconst(Ty::I64, 7);
    b.ret(&[seven]);
    let func = b.finish_checked().expect("a hand-built function builds");
    let view = func.view();
    let calls: Vec<usize> = (0..view.ops.len()).filter(|&i| view.op(i) == Op::TargetIntrinsic).collect();
    assert_eq!(calls.len(), 1);
    let mut o = view.operands(calls[0]);
    assert_eq!(view.intrinsic_name(o.intrinsic()), b"llvm.x86.sse2.pause");
    assert_eq!(o.values().len(), 0);
    let outcome = run_in(view, &[], 100, Global).expect("the evaluator models `pause`");
    assert!(matches!(&outcome, Outcome::Returned(values) if values[..] == [Val::Int(7)]), "{outcome:?}");
}

/// An immediate that is not a constant is refused by name at build time: every backend
/// encodes it in the instruction.
#[test]
fn an_immediate_that_is_not_a_constant_is_refused() {
    let mut b = Builder::<Global, Full>::new_in(64, Global);
    let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::I32)], &[]);
    b.set_signature(sig);
    let entry = b.create_block(BlockKind::Normal);
    b.begin(entry);
    let p = b.param(Ty::I32);
    let error = build(&mut b, Target::Aarch64Dmb, p).expect_err("a parameter is not a constant");
    assert!(
        matches!(error, BuildError::Target { target: Target::Aarch64Dmb, expr: None, why: "an immediate that is not a constant" }),
        "{error}"
    );
    let wide = b.iconst(Ty::I64, 15);
    let error = build(&mut b, Target::Aarch64Dmb, wide).expect_err("an `i64` is not the signature's `i32`");
    assert!(matches!(error, BuildError::Target { why: "an immediate that is not an `i32`", .. }), "{error}");
}

/// stdarch's x86-64 intrinsics (`#[link_name = "llvm.x86.rdtsc"] fn rdtsc() -> u64;`,
/// `"llvm.x86.pclmulqdq"`, `"llvm.prefetch.p0"`, every row of blaze-lir target_x86.rs) are
/// named, and a call builds as one `target_intrinsic` of the row's name and operand types, an
/// immediate as an `i32` of the constant's low byte. An immediate that is not a constant, or an
/// operand of another type, is refused by name. Without the `named` arm each name is refused
/// as one blaze does not know, as it was.
#[test]
fn x86_intrinsics_are_named_and_build_their_rows() {
    for row in blaze_lir::target_x86::ALL {
        assert_eq!(named(row.name), Ok(Target::X86(row)), "{}", row.name);
        assert_eq!(Target::X86(row).link_name(), row.name);
    }
    let Ok(Target::X86(clmul)) = named("llvm.x86.pclmulqdq") else { panic!("pclmulqdq is a row") };
    let mut b = Builder::<Global, Full>::new_in(64, Global);
    let sig = b.sig(Conv::C, Variadic::No, &[Param::of(Ty::PTR), Param::of(Ty::PTR), Param::of(Ty::PTR)], &[]);
    b.set_signature(sig);
    let entry = b.create_block(BlockKind::Normal);
    b.begin(entry);
    let (x, y, out) = (b.param(Ty::PTR), b.param(Ty::PTR), b.param(Ty::PTR));
    // `_mm_clmulepi64_si128::<0x111>` passes `IMM8 as u8`, a `trunc` of the constant: the
    // instruction takes 0x11.
    let wide = b.iconst(Ty::I32, 0x111);
    let imm = b.convert(Op::Trunc, Flags::NONE, Ty::I8, wide);
    let imm = super::x86_imm(&mut b, imm).expect("a constant immediate through its cast");
    let sixty_four = b.iconst(Ty::I64, 0x2_0011);
    assert!(super::x86_imm(&mut b, sixty_four).is_ok(), "an `i64` constant");
    super::build_x86(&mut b, clmul, &[x, y, imm, out]).expect("pclmulqdq builds");
    // `_mm_prefetch::<3>` passes `(STRATEGY >> 2) & 1`, `STRATEGY & 3` and 1: folded to the
    // instruction's 0, 3 and 1.
    let Ok(Target::X86(prefetch)) = named("llvm.prefetch.p0") else { panic!("prefetch is a row") };
    let (strategy, two, one) = (b.iconst(Ty::I32, 3), b.iconst(Ty::I32, 2), b.iconst(Ty::I32, 1));
    let shifted = b.binary(Op::Ashr, Flags::NONE, strategy, two);
    let rw = b.binary(Op::And, Flags::NONE, shifted, one);
    let three = b.iconst(Ty::I32, 3);
    let locality = b.binary(Op::And, Flags::NONE, strategy, three);
    let rw = super::x86_imm(&mut b, rw).expect("a constant expression");
    let locality = super::x86_imm(&mut b, locality).expect("a constant expression");
    let cache = super::x86_imm(&mut b, one).expect("a constant");
    super::build_x86(&mut b, prefetch, &[x, rw, locality, cache]).expect("prefetch builds");
    assert_eq!(super::x86_imm(&mut b, x), Err("an immediate that is not a constant"));
    assert_eq!(super::build_x86(&mut b, clmul, &[x, y, x, out]), Err("an operand not of the type its intrinsic takes"));
    assert_eq!(super::build_x86(&mut b, clmul, &[x, y, imm]), Err("a call with other than its intrinsic's operands"));
    b.ret(&[]);
    let func = b.finish_checked().expect("a hand-built function builds");
    let view = func.view();
    let calls: Vec<usize> = (0..view.ops.len()).filter(|&i| view.op(i) == Op::TargetIntrinsic).collect();
    assert_eq!(calls.len(), 2);
    let mut o = view.operands(calls[0]);
    assert_eq!(view.intrinsic_name(o.intrinsic()), b"llvm.x86.pclmulqdq");
    let args: Vec<_> = o.values().iter().collect();
    assert_eq!(args.len(), 4);
    assert_eq!((view.op(args[2].index()), view.data[args[2].index()]), (Op::Iconst, 0x11));
    let mut o = view.operands(calls[1]);
    assert_eq!(view.intrinsic_name(o.intrinsic()), b"llvm.prefetch.p0");
    let imms: Vec<_> = o.values().iter().skip(1).map(|v| (view.op(v.index()), view.data[v.index()])).collect();
    assert_eq!(imms, [(Op::Iconst, 0), (Op::Iconst, 3), (Op::Iconst, 1)]);
    println!("{} x86-64 rows named; pclmulqdq built with imm 0x11", blaze_lir::target_x86::ALL.len());
}
