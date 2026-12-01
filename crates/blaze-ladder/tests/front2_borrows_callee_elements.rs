//! A call through an element of a builtin array or slice of fn pointers (`passes[side](tick)`),
//! or through the item `enumerate` yields (`for (index, change) in cases.iter().enumerate() {
//! change(&mut t) }`), whose elements are fn items or non-capturing closures bound by a `let`
//! with a written type: blaze-flow-lower lib.rs `call_through_fndef_local` enforces the call
//! contract of every element (the runtime target is one of them). Before, both forms were
//! refused (`CalleeValueUnknown`: the body's borrows not checked).
//!
//! - `indexed`, `indexed_in_closure`, `enumerated`, `element_local` (`let f = passes[i]` of an
//!   array without a written type), `got` (`passes.get(i).unwrap()`): rustc accepts each: clean.
//! - `indexed_static`: the element needs `&'static mut S` of a local: rustc E0597; a finding.
//! - `indexed_conflict`: `&mut s` while `&s` is live: rustc E0502; a finding.
//! - `rewritten`: a `mut` array whose element is written in place (`fs[0] = ident`) is not
//!   traced to its initializer's elements (which return `'static`); rustc E0515. Refused or a
//!   finding, never clean.
//!
//! CONTROL (fail without the fix): each clean case was `refused Some(Lower(Refusal { form:
//! CalleeValueUnknown, .. }))`.
//!
//! Needs the installed toolchain under `$HOME/.blaze/v2/toolchain`.

#![feature(allocator_api)]

use blaze_ladder::crates::{DirShelf, Inputs, Toolchain, UserCrate};
use blaze_ladder::front2::borrows::BorrowVerdict;
use blaze_ladder::front2::project::{BodyRef, ProjectWorld};
use blaze_ladder::refusal::SourceFile;
use blaze_mem::{Root, RootOpts};

const EDITION: &str = "2024";

const MAIN: &str = "fn main() {}

pub struct S {
    n: u32,
}

fn bump(s: &mut S) {
    s.n += 1;
}

fn reset(s: &mut S) {
    s.n = 0;
}

fn keep(s: &'static mut S) {
    let _ = s;
}

fn stat(_: &u8) -> &'static u8 {
    &7
}

fn ident(x: &u8) -> &u8 {
    x
}

fn indexed(i: usize) -> u32 {
    let passes: [fn(&mut S); 2] = [bump, reset];
    let mut s = S { n: 0 };
    passes[i](&mut s);
    s.n
}

fn indexed_in_closure(i: usize) -> u32 {
    let passes: [fn(&mut S); 2] = [bump, reset];
    let mut s = S { n: 0 };
    let run = |t: &mut S| passes[i](t);
    run(&mut s);
    s.n
}

fn enumerated() -> u32 {
    let cases: &[fn(&mut S)] = &[|s| s.n = 1, |s| s.n += 2];
    let mut total = 0;
    for (index, change) in cases.iter().enumerate() {
        let mut s = S { n: 0 };
        change(&mut s);
        total += s.n + index as u32;
    }
    total
}

fn element_local(i: usize) -> u32 {
    let passes = [bump as fn(&mut S), reset];
    let mut s = S { n: 0 };
    let f = passes[i];
    f(&mut s);
    s.n
}

fn got(i: usize) -> u32 {
    let passes: [fn(&mut S); 2] = [bump, reset];
    let mut s = S { n: 0 };
    passes.get(i).unwrap()(&mut s);
    s.n
}

fn indexed_static(i: usize) {
    let fs: [fn(&'static mut S); 1] = [keep];
    let mut s = S { n: 0 };
    fs[i](&mut s);
}

fn indexed_conflict(i: usize) -> u32 {
    let passes: [fn(&mut S); 2] = [bump, reset];
    let mut s = S { n: 0 };
    let r = &s;
    passes[i](&mut s);
    r.n
}

fn rewritten() -> &'static u8 {
    let mut fs: [fn(&u8) -> &u8; 1] = [stat];
    fs[0] = ident;
    let x = 1u8;
    fs[0](&x)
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
fn calls_through_array_elements_and_enumerate_items() {
    let root = root();
    let home = std::env::var("HOME").expect("HOME is set");
    let shelf = format!("{home}/.blaze/v2/toolchain");
    let tc = Toolchain::open(&mut DirShelf::new(shelf.clone())).unwrap_or_else(|e| panic!("the toolchain at {shelf}: {e}"));
    let files = [("/celt/src/main.rs".to_string(), MAIN.to_string())];
    let edition = edition::PackageEdition::of_manifest(EDITION).expect("a known edition");
    let user = UserCrate { name: "celt", dir: "/celt/", root: "/celt/src/main.rs", files: &files, edition, panic: blaze_build::Panic::Unwind };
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
    // One body checked: (has a finding, refused, the line).
    let mut check = |n: &str| -> (bool, bool, String) {
        let b = find(n);
        let (types, v) = world.check_borrows(b, root.alloc());
        let line = shown(text_of(b), &v);
        println!("borrows {n}: {line}");
        assert!(types.is_clean(), "{n}'s types: {types:?}");
        (!v.findings.is_empty(), v.refused.is_some(), line)
    };

    let mut ran = 0;
    for n in ["indexed", "indexed_in_closure", "enumerated", "element_local", "got"] {
        let (found, refused, line) = check(n);
        assert!(!found && !refused, "{n}: rustc accepts it: {line}");
        ran += 1;
    }
    for n in ["indexed_static", "indexed_conflict"] {
        let (found, refused, line) = check(n);
        assert!(found && !refused, "{n}: rustc refuses it, so a finding: {line}");
        ran += 1;
    }
    let (found, refused, line) = check("rewritten");
    assert!(found || refused, "rewritten: rustc refuses it, never clean: {line}");
    ran += 1;
    assert_eq!(ran, 8, "every case ran");
}
