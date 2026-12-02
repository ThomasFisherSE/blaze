//! A call of a `#[rustc_legacy_const_generics]` fn, TYPE- AND BORROW-CHECKED as a workspace body.
//!
//! The rule (rustc, compiler/rustc_ast_lowering/src/expr.rs `lower_legacy_const_generics`): the
//! argument at each listed position becomes the fn's next own const generic argument, so
//! `shr(256, 8)` is `shr::<8>(256)`: the call has ONE value argument. stdarch writes its
//! immediates this way (`_mm_srli_epi64(a, 40)`, `_mm_shuffle_epi32(a, 27)`).
//!
//! - `by_literal`: `shr(256, 8)`. Was refused by the borrow check's lowering: the call rule
//!   counted both written arguments against the callee's one input (`Malformed { why: ValueArgs
//!   }`).
//! - `by_const_fn_call`: `shr(256, eight())`, an anonymous constant calling a `const fn`: the
//!   same refusal.
//! - `by_const_item`: `shr(256, EIGHT)`, a constant item: typeck asked the item's value of a
//!   world that gives no constant's value, so the body never checked clean (a gap on the
//!   constant's body record).
//! - `by_const_generic`: `shr::<8>(256)`, the explicit form: the control, clean before the fix.
//!
//! Every body must type-check clean and be borrow-checked (not refused) with no finding.
//! Needs the installed toolchain under `$HOME/.blaze/v2/toolchain`.

#![feature(allocator_api)]

use blaze_ladder::crates::{DirShelf, Inputs, Toolchain, UserCrate};
use blaze_ladder::front2::borrows::BorrowVerdict;
use blaze_ladder::front2::project::{BodyRef, ProjectWorld};
use blaze_ladder::refusal::SourceFile;

const EDITION: &str = "blaze-2026.11";

const MAIN: &str = "#![feature(rustc_attrs)]
#![allow(internal_features)]

fn main() {}

const EIGHT: u32 = 8;

const fn eight() -> u32 {
    4 + 4
}

#[rustc_legacy_const_generics(1)]
fn shr<const N: u32>(a: u32) -> u32 {
    a >> N
}

fn by_literal() -> u32 {
    shr(256, 8)
}

fn by_const_fn_call() -> u32 {
    shr(256, eight())
}

fn by_const_item() -> u32 {
    shr(256, EIGHT)
}

fn by_const_generic() -> u32 {
    shr::<8>(256)
}
";

fn shown(item: &str, v: &BorrowVerdict<'_>) -> String {
    let found: Vec<String> = v.findings.iter().map(|d| format!("{} at {:?}", d.code, item.get(d.start as usize..d.end as usize).unwrap_or("<out of range>"))).collect();
    format!("{found:?} refused {:?}", v.refused)
}

#[test]
fn legacy_const_generic_calls_are_type_and_borrow_checked() {
    let heap = blaze_own::testing::heap();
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
    let mut world = ProjectWorld::new(&names, &frame, &sources, heap.alloc()).unwrap_or_else(|e| panic!("front2: {e}"));
    let bodies = world.bodies(heap.alloc());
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

    // Every row first, then the verdict: one run shows each shape's state.
    let mut bad = Vec::new();
    for name in ["by_const_generic", "by_literal", "by_const_fn_call", "by_const_item"] {
        let b = find(name);
        let (types, v) = world.check_borrows(b, heap.alloc());
        let line = format!("{name}: types clean {} borrows {}", types.is_clean(), shown(text_of(b), &v));
        println!("LEGACY CONST CALL {line}");
        if !types.is_clean() {
            bad.push(format!("{line} types {types:?}"));
        } else if v.refused.is_some() || !v.findings.is_empty() {
            bad.push(line);
        }
    }
    assert!(bad.is_empty(), "a legacy const generic call not checked clean: {bad:#?}");
}
