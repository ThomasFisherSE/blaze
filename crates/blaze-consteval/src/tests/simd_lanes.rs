//! The lane intrinsics of the pinned core (library/core/src/intrinsics/simd/mod.rs, each a
//! `const fn` there) that a constant reaches through `core::simd` and core_arch's `const`
//! x86-64 and AArch64 intrinsics: `simd_extract`/`simd_insert`, the lane-wise `simd_add`,
//! `simd_sub`, `simd_mul`, `simd_and`, `simd_or`, `simd_xor`, the lane-wise comparisons into
//! a mask vector and `simd_bitmask`. A vector here is an array `[T; N]`, read as a
//! `repr(simd)` vector's one array field is.
//!
//! Control: with their arms taken out of machine.rs `intrinsic` (each falls to
//! `other => unsupported(..)`), every constant here is refused with
//! `Unsupported { what: "simd_<name>" }`.

use blaze_build::intrinsics::simd::SimdOp;

use super::{eval_int, refusal, world};
use crate::fixture::World;
use crate::{Intrinsic, Refusal};

fn simd_world() -> World {
    let mut w = world();
    let (p0, p1) = (w.fx.param(0), w.fx.param(1));
    let u32_ = w.ty("u32");
    w.intrinsic("simd_extract", 2, &[p0, u32_], p1, Intrinsic::Simd(SimdOp::Extract));
    w.intrinsic("simd_insert", 2, &[p0, u32_, p1], p0, Intrinsic::Simd(SimdOp::Insert));
    for (name, op) in [
        ("simd_add", SimdOp::Add),
        ("simd_sub", SimdOp::Sub),
        ("simd_mul", SimdOp::Mul),
        ("simd_and", SimdOp::And),
        ("simd_or", SimdOp::Or),
        ("simd_xor", SimdOp::Xor),
    ] {
        w.intrinsic(name, 1, &[p0, p0], p0, Intrinsic::Simd(op));
    }
    for (name, op) in [
        ("simd_eq", SimdOp::Eq),
        ("simd_ne", SimdOp::Ne),
        ("simd_lt", SimdOp::Lt),
        ("simd_le", SimdOp::Le),
        ("simd_gt", SimdOp::Gt),
        ("simd_ge", SimdOp::Ge),
    ] {
        w.intrinsic(name, 2, &[p0, p0], p1, Intrinsic::Simd(op));
    }
    w.intrinsic("simd_bitmask", 2, &[p0], p1, Intrinsic::Simd(SimdOp::Bitmask));
    w
}

/// Lane `i` read and written; an index past the lanes refused as out of bounds.
/// Prints `test tests::simd_lanes::extract_and_insert_a_lane ... ok`.
#[test]
fn extract_and_insert_a_lane() {
    let mut w = simd_world();
    w.konst("EXTRACT", "u32", "simd_extract::<[u32; 4], u32>([1, 2, 3, 4], 2)");
    w.konst("INSERT", "u32", "transmute::<[u8; 4], u32>(simd_insert::<[u8; 4], u8>([1, 2, 3, 4], 1, 9))");
    w.konst("PAST", "u32", "simd_extract::<[u32; 4], u32>([1, 2, 3, 4], 4)");
    w.build();
    assert_eq!(eval_int(&mut w, "EXTRACT"), Ok(3));
    assert_eq!(eval_int(&mut w, "INSERT"), Ok(0x0403_0901));
    assert_eq!(refusal(&mut w, "PAST"), std::format!("{:?}", Refusal::IndexOutOfBounds { index: 4, len: 4 }));
}

/// Each lane's operation alone: an integer lane wraps within its width, a float lane is IEEE.
/// Prints `test tests::simd_lanes::lane_wise_arithmetic_and_bits ... ok`.
#[test]
fn lane_wise_arithmetic_and_bits() {
    let mut w = simd_world();
    w.konst("ADD", "u32", "transmute::<[u8; 4], u32>(simd_add::<[u8; 4]>([255, 1, 2, 3], [1, 1, 1, 1]))");
    w.konst("SUB", "u32", "transmute::<[i8; 4], u32>(simd_sub::<[i8; 4]>([0, 0, 0, 0], [1, 2, 3, 4]))");
    w.konst("MUL", "u32", "transmute::<[u16; 2], u32>(simd_mul::<[u16; 2]>([300, 2], [300, 3]))");
    w.konst("AND", "u64", "transmute::<[u32; 2], u64>(simd_and::<[u32; 2]>([0xff00_ff00, 0x1234_5678], [0x0ff0_0ff0, 0xffff_0000]))");
    w.konst("OR", "u64", "transmute::<[u32; 2], u64>(simd_or::<[u32; 2]>([0xff00_0000, 1], [0x00ff_0000, 2]))");
    w.konst("XOR", "u64", "transmute::<[u32; 2], u64>(simd_xor::<[u32; 2]>([0xffff_ffff, 5], [0x0f0f_0f0f, 5]))");
    w.konst("FADD", "u64", "transmute::<[f32; 2], u64>(simd_add::<[f32; 2]>([1.5, 2.0], [0.25, -2.0]))");
    w.build();
    assert_eq!(eval_int(&mut w, "ADD"), Ok(0x0403_0200), "255 + 1 wraps to 0 in its lane alone");
    assert_eq!(eval_int(&mut w, "SUB"), Ok(0xfcfd_feff), "0 - k is -k in each `i8` lane");
    assert_eq!(eval_int(&mut w, "MUL"), Ok(0x0006_5f90), "300 * 300 wraps to 0x5f90 in a `u16` lane");
    assert_eq!(eval_int(&mut w, "AND"), Ok(0x1234_0000_0f00_0f00));
    assert_eq!(eval_int(&mut w, "OR"), Ok(0x0000_0003_ffff_0000));
    assert_eq!(eval_int(&mut w, "XOR"), Ok(0x0000_0000_f0f0_f0f0));
    assert_eq!(eval_int(&mut w, "FADD"), Ok(u128::from(1.75f32.to_bits())), "1.5 + 0.25 and 2.0 + -2.0 (positive zero)");
}

/// A comparison's mask lane is all ones where it holds; an integer lane compares by its sign;
/// `simd_bitmask` packs a mask, lane 0 the lowest bit, and refuses a lane neither 0 nor -1.
/// Prints `test tests::simd_lanes::comparisons_make_masks_and_bitmasks_pack_them ... ok`.
#[test]
fn comparisons_make_masks_and_bitmasks_pack_them() {
    let mut w = simd_world();
    w.konst("EQ", "u32", "transmute::<[i8; 4], u32>(simd_eq::<[u8; 4], [i8; 4]>([1, 2, 3, 4], [1, 0, 3, 0]))");
    w.konst("LT_SIGNED", "u32", "transmute::<[i8; 4], u32>(simd_lt::<[i8; 4], [i8; 4]>([-1, 1, 0, 5], [0, 0, 0, 5]))");
    w.konst("LT_UNSIGNED", "u32", "transmute::<[i8; 4], u32>(simd_lt::<[u8; 4], [i8; 4]>([255, 1, 0, 5], [0, 2, 0, 5]))");
    w.konst("GE_FLOAT", "u64", "transmute::<[i32; 2], u64>(simd_ge::<[f32; 2], [i32; 2]>([1.0, -1.0], [1.0, 0.0]))");
    w.konst("BITMASK", "u8", "simd_bitmask::<[i8; 4], u8>([-1, 0, -1, -1])");
    w.konst("BITMASK_OF_EQ", "u8", "simd_bitmask::<[i8; 4], u8>(simd_eq::<[u8; 4], [i8; 4]>([1, 2, 3, 4], [1, 0, 3, 4]))");
    w.konst("NOT_A_MASK", "u8", "simd_bitmask::<[i8; 4], u8>([-1, 3, 0, 0])");
    w.build();
    assert_eq!(eval_int(&mut w, "EQ"), Ok(0x00ff_00ff));
    assert_eq!(eval_int(&mut w, "LT_SIGNED"), Ok(0x0000_00ff), "-1 < 0 as `i8`");
    assert_eq!(eval_int(&mut w, "LT_UNSIGNED"), Ok(0x0000_ff00), "255 < 0 is false as `u8`; 1 < 2 holds");
    assert_eq!(eval_int(&mut w, "GE_FLOAT"), Ok(0x0000_0000_ffff_ffff), "1.0 >= 1.0, and -1.0 >= 0.0 is false");
    assert_eq!(eval_int(&mut w, "BITMASK"), Ok(0b1101));
    assert_eq!(eval_int(&mut w, "BITMASK_OF_EQ"), Ok(0b1101));
    assert_eq!(refusal(&mut w, "NOT_A_MASK"), std::format!("{:?}", Refusal::InvalidMask { lane: 1 }));
}
