//! Calls of a fn under `#[rustc_legacy_const_generics(i, ..)]`, whose listed arguments are its
//! const generics (stdarch's `_mm_shuffle_ps(a, b, 0b01_00_10_10)` is
//! `_mm_shuffle_ps::<0b01_00_10_10>(a, b)`): the borrow check relates each VALUE argument to its
//! input. The check decides which arguments are const generics once
//! (`Checked::const_generic_args`); blaze-flow-lower passes only the others
//! (`Checked::value_args`). Before, the flow lowering passed every written argument and the call
//! was refused (`OneRule { why: Malformed { why: ValueArgs } }`: three values for two inputs),
//! so the body's borrows were not checked and the body was never run.
//!
//! The class, each rustc accepts (clean):
//! - the listed argument written as a literal (`literal`), a constant item (`const_item`), a
//!   constant expression (`const_expr`), a block (`block`), a `const fn` call
//!   (`const_fn_call`), a negated literal (`negative`) and the caller's own const parameter
//!   (`caller_param`);
//! - two listed positions between the values (`two_listed`), and position 0 (`first_listed`);
//! - the callee through a path (`by_path`), a `use` alias (`by_alias`) and a re-export
//!   (`by_reexport`); written with `::<..>` (`turbofish`: the rule does not apply);
//! - a closure argument after a listed one (`closure_after`): its parameter's regions are the
//!   fn pointer's at the argument's VALUE position (lib.rs `closure_param_callee_sig`).
//!
//! The pairing: `#[rustc_legacy_const_generics(1)] fn keep<const N: i32>(n: u64, s: &'static
//! u64)`: `keep(1, 2, &local)` passes a local's borrow as `&'static` (rustc E0597, a finding),
//! `keep(1, 2, &STATIC)` is clean. A lowering that took out the wrong argument would relate
//! `2` to `s` and find nothing.
//!
//! Refused as rustc refuses them (types not clean): too few arguments (`too_few`: the rule does
//! not apply, so `N` is never inferred), a local in the listed position (`local_listed`: E0435
//! in rustc), and the turbofish form with the const passed again (`turbofish_and_listed`:
//! E0061).
//!
//! The listed fns take no references of their own: rustc refuses any generic parameter but a
//! const one on such a fn, an elided lifetime included.
//!
//! CONTROL (fails without the fix): every clean case and both `keep` cases printed `refused
//! Some(Lower(Refusal { form: OneRule { .., why: Malformed { .., why: ValueArgs } }, .. }))`.
//! Needs the installed toolchain under `$HOME/.blaze/v2/toolchain`.

#![feature(allocator_api)]

use blaze_ladder::crates::{DirShelf, Inputs, Toolchain, UserCrate};
use blaze_ladder::front2::borrows::BorrowVerdict;
use blaze_ladder::front2::project::{BodyRef, ProjectWorld};
use blaze_ladder::refusal::SourceFile;
use blaze_mem::{Root, RootOpts};

const EDITION: &str = "2024";

const MAIN: &str = "#![feature(rustc_attrs)]
#![allow(internal_features)]

fn main() {}

mod m {
    /// `_mm_shuffle_ps`'s shape: the const after the values.
    #[rustc_legacy_const_generics(2)]
    pub fn shuf<const N: i32>(a: u64, b: u64) -> u64 {
        (a << (N as u64 & 7)) ^ b
    }

    /// Two listed positions between the values.
    #[rustc_legacy_const_generics(1, 3)]
    pub fn pair<const A: i32, const B: i32>(a: u64, b: u64) -> u64 {
        a * (A as u64) + b * (B as u64)
    }

    /// The const first.
    #[rustc_legacy_const_generics(0)]
    pub fn first<const N: i32>(a: u64) -> u64 {
        a + N as u64
    }

    /// A fn pointer after the const.
    #[rustc_legacy_const_generics(1)]
    pub fn apply<const N: i32>(x: u64, f: fn(&u64) -> u64) -> u64 {
        f(&x) + N as u64
    }

    /// A `'static` borrow after the const.
    #[rustc_legacy_const_generics(1)]
    pub fn keep<const N: i32>(n: u64, s: &'static u64) -> u64 {
        n + *s + N as u64
    }
}

mod re {
    pub use super::m::shuf;
}

use m::shuf as sh;
use m::{apply, first, keep, pair, shuf};

const K: i32 = 3;
static STATIC: u64 = 9;

fn literal(a: u64, b: u64) -> u64 {
    shuf(a, b, 0b01_00_10_10)
}

fn const_item(a: u64, b: u64) -> u64 {
    shuf(a, b, K)
}

fn const_expr(a: u64, b: u64) -> u64 {
    shuf(a, b, K + 1)
}

fn block(a: u64, b: u64) -> u64 {
    shuf(a, b, { 2 * 2 })
}

const fn two() -> i32 {
    1 + 1
}

fn const_fn_call(a: u64, b: u64) -> u64 {
    shuf(a, b, two())
}

fn negative(a: u64, b: u64) -> u64 {
    shuf(a, b, -1)
}

fn caller_param<const M: i32>(a: u64, b: u64) -> u64 {
    shuf(a, b, M)
}

fn two_listed(a: u64, b: u64) -> u64 {
    pair(a, 1, b, 2)
}

fn first_listed(a: u64) -> u64 {
    first(7, a)
}

fn by_path(a: u64, b: u64) -> u64 {
    m::shuf(a, b, 1)
}

fn by_alias(a: u64, b: u64) -> u64 {
    sh(a, b, 1)
}

fn by_reexport(a: u64, b: u64) -> u64 {
    re::shuf(a, b, 1)
}

fn turbofish(a: u64, b: u64) -> u64 {
    shuf::<1>(a, b)
}

fn closure_after(x: u64) -> u64 {
    apply(x, 2, |v| *v + 1)
}

fn keep_static() -> u64 {
    keep(1, 2, &STATIC)
}

fn keep_local() -> u64 {
    let local = 5u64;
    keep(1, 2, &local)
}

fn too_few(a: u64, b: u64) -> u64 {
    shuf(a, b)
}

fn local_listed(a: u64, b: u64) -> u64 {
    let k = 3;
    shuf(a, b, k)
}

fn turbofish_and_listed(a: u64, b: u64) -> u64 {
    shuf::<1>(a, b, 1)
}
";

fn shown(item: &str, v: &BorrowVerdict<'_>) -> String {
    let found: Vec<String> = v.findings.iter().map(|d| format!("{} at {:?}", d.code, item.get(d.start as usize..d.end as usize).unwrap_or("<out of range>"))).collect();
    format!("{found:?} refused {:?}", v.refused)
}

/// The test's heap: one root, made here and kept for the process.
fn root() -> &'static Root {
    let root = Root::new(RootOpts::TEST_ARENA).unwrap_or_else(|e| panic!("the test's root: {e}"));
    Root::leak(root).unwrap_or_else(|e| panic!("the test's root, kept for the process: {e}"))
}

#[test]
fn legacy_const_generic_calls_pass_only_their_values() {
    let root = root();
    let home = std::env::var("HOME").expect("HOME is set");
    let shelf = format!("{home}/.blaze/v2/toolchain");
    let tc = Toolchain::open(&mut DirShelf::new(shelf.clone())).unwrap_or_else(|e| panic!("the toolchain at {shelf}: {e}"));
    let files = [("/lcg/src/main.rs".to_string(), MAIN.to_string())];
    let edition = edition::PackageEdition::of_manifest(EDITION).expect("a known edition");
    let user = UserCrate { name: "lcg", dir: "/lcg/", root: "/lcg/src/main.rs", files: &files, edition, panic: blaze_build::Panic::Unwind };
    let inputs = Inputs::new(&user, &tc).unwrap_or_else(|e| panic!("the crates: {e}"));
    let crates = inputs.crates();
    let names = inputs.resolve(&crates, blaze_own::testing::bump()).unwrap_or_else(|e| panic!("resolve_crates: {e}"));

    let sources = [SourceFile { path: "src/main.rs", text: MAIN }];
    let frame = blaze_mem::Frame::new(blaze_mem::tag::Tag::Infer).expect("the command's frame");
    let mut world = ProjectWorld::new(&names, &frame, &sources, root.alloc()).unwrap_or_else(|e| panic!("front2: {e}"));
    let bodies = world.bodies(root.alloc());
    let name_of = |b: &BodyRef<'_>| -> String {
        match b {
            BodyRef::Free(k) => names.item_text(*k).and_then(|t| t.name).unwrap_or("?").to_string(),
            BodyRef::Member { name, .. } => name.to_string(),
        }
    };
    let find = |n: &str| bodies.iter().find(|(b, _)| name_of(b) == n).map(|(b, _)| *b).unwrap_or_else(|| panic!("`{n}` listed"));
    let text_of = |b: BodyRef<'_>| {
        let k = match b {
            BodyRef::Free(k) => k,
            BodyRef::Member { container, .. } => container,
        };
        names.item_text(k).expect("the body's item text").text
    };
    // One body checked: (types clean, has a finding, refused, the line).
    let mut check = |n: &str| -> (bool, bool, bool, String) {
        let b = find(n);
        let (types, v) = world.check_borrows(b, root.alloc());
        let line = format!("types clean {}: {}", types.is_clean(), shown(text_of(b), &v));
        println!("borrows {n}: {line}");
        (types.is_clean(), !v.findings.is_empty(), v.refused.is_some(), line)
    };

    // Every case first, then the verdict: one run shows each case's state.
    let mut bad = Vec::new();
    let mut ran = 0;
    let clean = [
        "literal",
        "const_item",
        "const_expr",
        "block",
        "const_fn_call",
        "negative",
        "caller_param",
        "two_listed",
        "first_listed",
        "by_path",
        "by_alias",
        "by_reexport",
        "turbofish",
        "closure_after",
        "keep_static",
    ];
    for n in clean {
        let (types, found, refused, line) = check(n);
        if !(types && !found && !refused) {
            bad.push(format!("{n}: rustc accepts it: {line}"));
        }
        ran += 1;
    }
    let (types, found, refused, line) = check("keep_local");
    if !(types && found && !refused) {
        bad.push(format!("keep_local: `&local` is no `&'static u64` (rustc E0597), so a finding: {line}"));
    }
    ran += 1;
    for n in ["too_few", "local_listed", "turbofish_and_listed"] {
        let (types, _, _, line) = check(n);
        if types {
            bad.push(format!("{n}: rustc refuses it: {line}"));
        }
        ran += 1;
    }
    assert!(bad.is_empty(), "cases not as rustc has them: {bad:#?}");
    assert_eq!(ran, 19, "every case ran");
}
