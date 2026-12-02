//! `simd_splat` in constants. The pinned core, library/core/src/intrinsics/simd.rs: "Creates a
//! vector where every lane has the provided value." core_arch's `Simd::ZERO` is that splat in
//! a constant, and x86-64's `_mm_movemask_epi8` reads it, which hashbrown's SSE2 group calls
//! from every `HashMap`: an x86-64 build of a program using one stopped at "`_mm_movemask_epi8`
//! reads `..Simd<T, N>>::ZERO`: simd_splat is not evaluated yet".
//!
//! Control: with the `SimdOp::Splat` arm taken out of machine.rs `intrinsic` (it falls to
//! `other => unsupported(..)`), each constant here is refused with
//! `Unsupported { what: "simd_splat" }`.

use blaze_build::intrinsics::simd::SimdOp;

use super::{eval_int, world};
use crate::Intrinsic;

/// A 16-byte vector of `u8` lanes, of `u32` lanes and of `i8` lanes, each read back whole as
/// a `u128`: every lane holds the value, a negative one sign-extended to its lane alone.
/// Prints `test tests::simd_splat::simd_splat_fills_every_lane ... ok`.
#[test]
fn simd_splat_fills_every_lane() {
    let mut w = world();
    let (p0, p1) = (w.fx.param(0), w.fx.param(1));
    w.intrinsic("simd_splat", 2, &[p1], p0, Intrinsic::Simd(SimdOp::Splat));
    w.konst("BYTES", "u128", "transmute::<[u8; 16], u128>(simd_splat::<[u8; 16], u8>(0x5a))");
    w.konst("WORDS", "u128", "transmute::<[u32; 4], u128>(simd_splat::<[u32; 4], u32>(0x0102_0304))");
    w.konst("NEG", "u128", "transmute::<[i8; 16], u128>(simd_splat::<[i8; 16], i8>(-1))");
    w.konst("ZERO", "u128", "transmute::<[u8; 16], u128>(simd_splat::<[u8; 16], u8>(0))");
    w.build();
    assert_eq!(eval_int(&mut w, "BYTES"), Ok(u128::from_le_bytes([0x5a; 16])), "every `u8` lane");
    assert_eq!(eval_int(&mut w, "WORDS"), Ok(0x0102_0304_0102_0304_0102_0304_0102_0304), "every `u32` lane");
    assert_eq!(eval_int(&mut w, "NEG"), Ok(u128::MAX), "`-1` in every `i8` lane");
    assert_eq!(eval_int(&mut w, "ZERO"), Ok(0), "`Simd::ZERO`'s splat");
}
