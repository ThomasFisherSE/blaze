//! `#[target_feature(enable = "..")]` to a fn's LIR `features` (program.rs
//! `target_features_of`): the LLVM names of the listed features and of everything they imply,
//! each once (blaze-tier's table, rustc's implications). Before, the attribute was read only as
//! a flag (front2 fn_attrs.rs `TARGET_FEATURE`) and every fn's `features` stayed empty, so the
//! inliner saw every body as built for the target's base.

use super::target_features_of;
use blaze_tier::Arch;

fn entries(s: &str) -> Vec<&str> {
    s.split(',').filter(|e| !e.is_empty()).collect()
}

/// `avx2` implies `avx`, which implies `sse4.2` and the rest of the SSE line (rustc's x86
/// table): each comes once, `+`-marked.
///
/// Prints: `test front2::program::target_features_tests::avx2_brings_what_it_implies ... ok`
#[test]
fn avx2_brings_what_it_implies() {
    let got = target_features_of(Some(Arch::X86_64), ["(enable = \"avx2\")"]).expect("avx2 is a feature");
    let got = entries(&got);
    for want in ["+avx2", "+avx", "+sse4.2", "+sse4.1", "+ssse3", "+sse3", "+sse2", "+sse"] {
        assert!(got.contains(&want), "{want} in {got:?}");
    }
    assert!(!got.contains(&"+fma"), "nothing it does not imply: {got:?}");
    let mut once = got.clone();
    once.sort();
    once.dedup();
    assert_eq!(once.len(), got.len(), "each entry once: {got:?}");
}

/// Two lists in one attribute, and two attributes, union (the Reference: each `enable` adds).
///
/// Prints: `test front2::program::target_features_tests::lists_and_attributes_union ... ok`
#[test]
fn lists_and_attributes_union() {
    let one = target_features_of(Some(Arch::X86_64), ["(enable = \"bmi1,bmi2\", enable = \"lzcnt\")"]).expect("known features");
    let two = target_features_of(Some(Arch::X86_64), ["(enable = \"bmi1\")", "(enable = \"bmi2,lzcnt\")"]).expect("known features");
    for want in ["+bmi", "+bmi2", "+lzcnt"] {
        assert!(entries(&one).contains(&want), "{want} in {one}");
    }
    assert_eq!(one, two, "the same set, however it is written");
}

/// What rustc refuses is refused by name: an unknown feature, another key, a value that is
/// no string.
///
/// Prints: `test front2::program::target_features_tests::what_rustc_refuses_is_refused ... ok`
#[test]
fn what_rustc_refuses_is_refused() {
    assert!(target_features_of(Some(Arch::X86_64), ["(enable = \"avx9\")"]).is_err());
    assert!(target_features_of(Some(Arch::X86_64), ["(disable = \"avx2\")"]).is_err());
    assert!(target_features_of(Some(Arch::X86_64), ["(enable = avx2)"]).is_err());
}
