//! x86-64 `asm!` blocks (pass_x64/asm.rs, asm_x64.rs) RUN on this host: each block emitted by
//! the Reference tier, placed and called, against what the host's own instruction gives
//! through Rust (`core::arch`'s `__cpuid_count`, `f64::sqrt`, the atomics) or an expression of
//! the instruction's definition in the Intel SDM (`bt`'s carry, `paddd`'s lane sums).
//! Control: before pass_x64.rs lowered `Op::Asm`, every test here fails at its first emit.

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]

use std::alloc::Global;

use blaze_lir::{
    Flags, Op, Ty, Value,
    builder::{AsmOperand, AsmPiece, MemAttrs, RegKind},
    func::{AsmOperandKind, AsmRec, Func},
};

use crate::pass_x64_run_tests::{X64, code_for, placed};
use crate::tests::one;

const fn class(kind: AsmOperandKind, class: &'static str) -> AsmOperand<'static> {
    AsmOperand { kind, reg: class, reg_kind: RegKind::Class, aux: 0 }
}

const fn explicit(kind: AsmOperandKind, reg: &'static str) -> AsmOperand<'static> {
    AsmOperand { kind, reg, reg_kind: RegKind::Reg, aux: 0 }
}

const fn op(index: u32, modifier: Option<char>) -> AsmPiece<'static> {
    AsmPiece::Operand { index, modifier }
}

/// `f(params) = asm(template, operands)` under `options`, the block's inputs the parameters
/// in order and its one output of type `ret`.
fn block(params: &[Ty], ret: Ty, template: &[AsmPiece<'_>], operands: &[AsmOperand<'_>], options: u32) -> Func<Global> {
    one(params, ret, |b, p: &[Value]| {
        let id = b.asm_block(template, operands, options, "");
        b.asm(id, ret, p)
    })
}

/// `f(a, b) -> u64` of `func`, placed, called on each case.
fn calls2(func: &Func<Global>, cases: &[(u64, u64)]) -> Vec<u64> {
    let exec = placed(func);
    // SAFETY: an emitted System V function of at most two integer parameters (rdi, rsi; one of
    // fewer ignores the other) returning one integer in rax, mapped while `exec` lives.
    let f: extern "C" fn(u64, u64) -> u64 = unsafe { exec.as_fn() };
    cases.iter().map(|&(a, b)| f(a, b)).collect()
}

/// rust-lang/stdarch's `__cpuid_count` (and the cpuid crates of the survey) as written:
/// `rbx` is LLVM's base register, so the block saves it to a class register around `cpuid`.
/// Four outputs: the 64-byte asm cell (pass/frame.rs `CellClass::W64`). Every leaf the host
/// has up to 0xd, against the host's own `cpuid` through `core::arch`.
#[test]
fn cpuid_with_the_rbx_swap_agrees_with_the_host() {
    let f = one(&[Ty::I32, Ty::I32, Ty::PTR], Ty::I64, |b, v| {
        let id = b.asm_block(
            &[AsmPiece::Text("mov "), op(3, Some('r')), AsmPiece::Text(", rbx\ncpuid\nxchg "), op(3, Some('r')), AsmPiece::Text(", rbx")],
            &[
                explicit(AsmOperandKind::InOut, "eax"),
                explicit(AsmOperandKind::InOut, "ecx"),
                explicit(AsmOperandKind::LateOut, "edx"),
                class(AsmOperandKind::Out, "reg"),
            ],
            AsmRec::NOMEM | AsmRec::NOSTACK | AsmRec::PRESERVES_FLAGS,
            "",
        );
        let four = b.compound(&[Ty::I32, Ty::I32, Ty::I32, Ty::I64]);
        let regs = b.asm(id, four, &v[..2]);
        let (eax, ecx, edx, rbx) = (b.project(regs, 0), b.project(regs, 1), b.project(regs, 2), b.project(regs, 3));
        let ebx = b.convert(Op::Trunc, Flags::NONE, Ty::I32, rbx);
        for (k, word) in [eax, ebx, ecx, edx].into_iter().enumerate() {
            b.store(Flags::NONE, word, v[2], 4 * k as i32, MemAttrs::aligned(2));
        }
        b.iconst(Ty::I64, 0)
    });
    let exec = placed(&f);
    // SAFETY: the emitted `f(leaf: u32, sub: u32, out: *mut [u32; 4]) -> u64`, System V,
    // mapped while `exec` lives; it writes 16 bytes at `out`.
    let call: extern "C" fn(u32, u32, *mut [u32; 4]) -> u64 = unsafe { exec.as_fn() };
    let top = core::arch::x86_64::__cpuid_count(0, 0).eax.min(0xd);
    let mut leaves = 0;
    for leaf in (0..=top).chain([0x8000_0000, 0x8000_0001]) {
        for sub in [0, 1] {
            // A leaf past the top gives the top leaf's values on both sides.
            let host = core::arch::x86_64::__cpuid_count(leaf, sub);
            let mut out = [0u32; 4];
            call(leaf, sub, &mut out);
            // Leaf 1's ebx[31:24] is the initial APIC id of the core the thread ran on, which
            // may differ between the two runs; leaf 0xb's edx is the x2APIC id.
            let mask = |k: usize| match (leaf, k) {
                (1, 1) => 0x00ff_ffff,
                (0xb | 0x1f, 3) => 0,
                _ => u32::MAX,
            };
            let want = [host.eax, host.ebx, host.ecx, host.edx];
            for k in 0..4 {
                assert_eq!(out[k] & mask(k), want[k] & mask(k), "cpuid({leaf:#x}, {sub}) register {k}: blaze {out:08x?} host {want:08x?}");
            }
            leaves += 1;
        }
    }
    println!("asm_x64::cpuid: {leaves} (leaf, subleaf) pairs equal the host's");
}

/// portable-atomic's `lock xadd`: a memory operand through a class register, an `inout`.
#[test]
fn lock_xadd_adds_and_returns_the_old_value() {
    let f = block(
        &[Ty::PTR, Ty::I64],
        Ty::I64,
        &[AsmPiece::Text("lock xadd qword ptr ["), op(0, None), AsmPiece::Text("], "), op(1, None)],
        &[class(AsmOperandKind::In, "reg"), class(AsmOperandKind::InOut, "reg")],
        AsmRec::NOSTACK,
    );
    let exec = placed(&f);
    // SAFETY: the emitted `f(p: *mut u64, v: u64) -> u64`, System V, mapped while `exec` lives;
    // it reads and writes 8 bytes at `p`.
    let call: extern "C" fn(*mut u64, u64) -> u64 = unsafe { exec.as_fn() };
    for (start, add) in [(0u64, 1u64), (41, 1), (u64::MAX, 2), (0x8000_0000, 0x8000_0000)] {
        let mut cell = start;
        let old = call(&mut cell, add);
        assert_eq!((old, cell), (start, start.wrapping_add(add)));
    }
    println!("asm_x64::xadd: 4 cases");
}

/// Local labels both ways: a forward skip past a loop for 0, a backward `jnz` loop summing
/// `n + (n-1) + .. + 1`.
#[test]
fn local_labels_run_both_ways() {
    let f = block(
        &[Ty::I64],
        Ty::I64,
        &[
            AsmPiece::Text("xor "),
            op(1, None),
            AsmPiece::Text(", "),
            op(1, None),
            AsmPiece::Text("\ntest "),
            op(0, None),
            AsmPiece::Text(", "),
            op(0, None),
            AsmPiece::Text("\njz 3f\n2:\nadd "),
            op(1, None),
            AsmPiece::Text(", "),
            op(0, None),
            AsmPiece::Text("\ndec "),
            op(0, None),
            AsmPiece::Text("\njnz 2b\n3:"),
        ],
        &[class(AsmOperandKind::In, "reg"), class(AsmOperandKind::Out, "reg")],
        AsmRec::NOMEM | AsmRec::NOSTACK,
    );
    let cases = [(0, 0), (1, 0), (10, 0), (1000, 0)];
    let got = calls2(&f, &cases);
    for (&(n, _), got) in cases.iter().zip(&got) {
        assert_eq!(*got, n * (n + 1) / 2, "sum to {n}");
    }
    println!("asm_x64::labels: sums {got:?}");
}

/// libm's `sqrtsd` (an `xmm_reg` `inout` of an `f64`) against the host's square root.
#[test]
fn sqrtsd_agrees_with_the_hosts_square_root() {
    let f = block(
        &[Ty::F64],
        Ty::F64,
        &[AsmPiece::Text("sqrtsd "), op(0, None), AsmPiece::Text(", "), op(0, None)],
        &[class(AsmOperandKind::InOut, "xmm_reg")],
        AsmRec::NOMEM | AsmRec::NOSTACK | AsmRec::PURE | AsmRec::PRESERVES_FLAGS,
    );
    let exec = placed(&f);
    // SAFETY: the emitted `f(x: f64) -> f64`, System V, mapped while `exec` lives.
    let call: extern "C" fn(f64) -> f64 = unsafe { exec.as_fn() };
    for x in [0.0, -0.0, 1.0, 2.0, 1e300, 5e-324, f64::INFINITY, -1.0, f64::NAN] {
        assert_eq!(call(x).to_bits(), x.sqrt().to_bits(), "sqrt({x})");
    }
    println!("asm_x64::sqrtsd: 9 cases, NaN and -1 included");
}

/// A 16-byte `xmm_reg` operand (a `<4 x i32>` is legalized to `i128`): `paddd` over two
/// vectors read from memory, the sum written back.
#[test]
fn paddd_adds_four_lanes() {
    let f = one(&[Ty::PTR, Ty::PTR], Ty::I64, |b, v| {
        let x = b.load(Ty::I128, Flags::NONE, v[0], 0, MemAttrs::aligned(0));
        let y = b.load(Ty::I128, Flags::NONE, v[1], 0, MemAttrs::aligned(0));
        let id = b.asm_block(
            &[AsmPiece::Text("paddd "), op(0, None), AsmPiece::Text(", "), op(1, None)],
            &[class(AsmOperandKind::InOut, "xmm_reg"), class(AsmOperandKind::In, "xmm_reg")],
            AsmRec::NOMEM | AsmRec::NOSTACK | AsmRec::PURE,
            "",
        );
        let sum = b.asm(id, Ty::I128, &[x, y]);
        b.store(Flags::NONE, sum, v[0], 0, MemAttrs::aligned(0));
        b.iconst(Ty::I64, 0)
    });
    let exec = placed(&f);
    // SAFETY: the emitted `f(a: *mut [u32; 4], b: *const [u32; 4]) -> u64`, System V, mapped
    // while `exec` lives; it reads 16 bytes at each and writes 16 at `a`.
    let call: extern "C" fn(*mut [u32; 4], *const [u32; 4]) -> u64 = unsafe { exec.as_fn() };
    let mut a = [1, u32::MAX, 0x8000_0000, 7];
    let b = [2, 1, 0x8000_0000, 0x1234_5678];
    let want: Vec<u32> = a.iter().zip(&b).map(|(x, y)| x.wrapping_add(*y)).collect();
    call(&mut a, &b);
    assert_eq!(a.as_slice(), want.as_slice());
    println!("asm_x64::paddd: {a:08x?}");
}

/// core's AT&T-syntax `bt` (`options(att_syntax)`): source operand first, `%` on each
/// register, and a `reg_byte` output of `setc`. Bit `i mod 64` of `v`, as the SDM's `BT`
/// defines the carry for a register base.
#[test]
fn att_bt_reads_the_bit() {
    let f = block(
        &[Ty::I64, Ty::I64],
        Ty::I8,
        &[AsmPiece::Text("btq "), op(1, None), AsmPiece::Text(", "), op(0, None), AsmPiece::Text("\nsetc "), op(2, None)],
        &[class(AsmOperandKind::In, "reg"), class(AsmOperandKind::In, "reg"), class(AsmOperandKind::LateOut, "reg_byte")],
        AsmRec::NOMEM | AsmRec::NOSTACK | AsmRec::PURE | AsmRec::ATT_SYNTAX,
    );
    let cases = [(0b1010, 1), (0b1010, 2), (1 << 63, 63), (1 << 63, 127), (u64::MAX, 0), (0, 5)];
    let got = calls2(&f, &cases);
    for (&(v, i), got) in cases.iter().zip(&got) {
        assert_eq!(*got & 0xff, (v >> (i % 64)) & 1, "bt {v:#x}, {i}");
    }
    println!("asm_x64::att: bt over {} cases", cases.len());
}

/// rustc's register modifiers: `e` the 32-bit name (a write zero-extends), `x` 16, `l` the
/// low byte and `h` (`reg_abcd`) the high byte.
#[test]
fn modifiers_name_each_width() {
    let width = |modifier: char, dst_class: &'static str| {
        block(
            &[Ty::I64],
            Ty::I64,
            &[AsmPiece::Text("xor "), op(0, Some('e')), AsmPiece::Text(", "), op(0, Some('e')), AsmPiece::Text("\nmov "), op(0, Some(modifier)), AsmPiece::Text(", "), op(1, Some(modifier))],
            &[class(AsmOperandKind::Out, dst_class), class(AsmOperandKind::In, dst_class)],
            AsmRec::NOMEM | AsmRec::NOSTACK,
        )
    };
    let x = 0x1122_3344_5566_7788u64;
    let cases = [(x, 0)];
    for (m, class, want) in [('r', "reg", x), ('e', "reg", x & 0xffff_ffff), ('x', "reg", x & 0xffff), ('l', "reg", x & 0xff), ('h', "reg_abcd", x & 0xff00)] {
        let got = calls2(&width(m, class), &cases)[0];
        // `mov ah, bh`: the high byte lands in bits 8..16 of the cleared output.
        assert_eq!(got, want, "modifier `{m}`");
    }
    println!("asm_x64::modifiers: r e x l h");
}

/// `rdtsc` into explicit `eax`/`edx` outputs, combined in the template: two calls, the
/// counter nonzero and not going back (one thread, the invariant TSC of this host).
#[test]
fn rdtsc_counts_up() {
    let f = one(&[], Ty::I64, |b, _| {
        let id = b.asm_block(
            &[AsmPiece::Text("rdtsc\nshl rdx, 32\nor rax, rdx")],
            &[explicit(AsmOperandKind::Out, "rax"), explicit(AsmOperandKind::LateOut, "rdx")],
            AsmRec::NOMEM | AsmRec::NOSTACK,
            "",
        );
        let pair = b.compound(&[Ty::I64, Ty::I64]);
        let both = b.asm(id, pair, &[]);
        b.project(both, 0)
    });
    let got = calls2(&f, &[(0, 0), (0, 0)]);
    assert!(got[0] != 0 && got[1] >= got[0], "{got:?}");
    println!("asm_x64::rdtsc: {} then {}", got[0], got[1]);
}

/// What the Reference tier cannot hold is refused by name, before any byte is wrong.
#[test]
fn refusals_name_the_operand_or_the_line() {
    let refused = |func: Func<Global>| code_for(&func, X64).expect_err("refused");
    let why_of = |e: crate::record::RecordEmitError| std::format!("{e:?}");
    let rbx = block(&[Ty::I64], Ty::I64, &[AsmPiece::Text("nop")], &[explicit(AsmOperandKind::InOut, "rbx")], 0);
    assert!(why_of(refused(rbx)).contains("`rbx` as an `asm!` operand"));
    let ymm = block(&[Ty::I64], Ty::I64, &[AsmPiece::Text("nop")], &[class(AsmOperandKind::InOut, "ymm_reg")], 0);
    assert!(why_of(refused(ymm)).contains("`ymm_reg`"));
    let frob = block(&[Ty::I64], Ty::I64, &[AsmPiece::Text("nop\nfrob "), op(0, None)], &[class(AsmOperandKind::InOut, "reg")], 0);
    let e = refused(frob);
    assert!(
        matches!(e, crate::record::RecordEmitError::Emit(crate::EmitError::Asm { line: 2, why: "a mnemonic the x86-64 assembler has not", .. })),
        "{e:?}"
    );
    println!("asm_x64::refusals: rbx, ymm_reg, an unknown mnemonic at line 2");
}
