//! A closure's outlives components are its captures' types (rustc `compute_components`: a
//! closure's are its upvar types), each walked by its own type: a captured trait object
//! `Box<dyn FnMut(&View) + Send>` outlives `'static` iff its object lifetime does (`dyn Tr +
//! 'o: 'r` iff `'o: 'r`). The slot its predicate's `for<'a>` binds is not a component.
//!
//! The gap (blaze-borrow relate.rs `components_loop`): `closure: 'static` asked EVERY own slot
//! of the closure value to outlive `'static`, the captured trait object's bound slot too. When
//! the closure's body passes the capture to a callee whose `dyn for<'a> FnMut(&'a View)` is
//! skolemized to the canonical `dyn_placeholder` (relate.rs `hr_dyn_origin`), that slot equals
//! a rigid placeholder (a requirement `External::DynPlaceholder` on the owner), and the owner's
//! `'static` demand on it was "a lifetime must outlive another and the signature does not say
//! so", which rustc does not give (`thread::spawn(move || run(transport, observe))` shapes).
//!
//! - `passes_on`, `passes_on_ref`, `passes_on_spawned_shape`: rustc accepts each: clean.
//! - `passes_on_async`: the same in an `async move` block, whose walk now exports the canonical
//!   placeholders as a closure's does (closure.rs `push_maker_externals`): clean. Before, it was
//!   refused (`NestedOutlives`, "[capture -> hidden]").
//! - `short_object<'a>`, `short_object_async<'a>`: the captured object's lifetime is `'a`, not
//!   `'static`: rustc E0521; a finding.
//! - `borrowed_capture`: a non-`move` closure holds `&o`, whose reference must be `'static`:
//!   rustc E0597/E0373; a finding (a by-reference capture's own slot is still a component).
//! - `local_ref`: a captured `&x` of a local: rustc E0597; a finding.
//!
//! CONTROL (fail without the fix): before it, `passes_on`, `passes_on_ref` and
//! `passes_on_spawned_shape` each had the finding "a lifetime must outlive another and the
//! signature does not say so" (the same tree's `blaze check` over these bodies).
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

pub struct View;

fn need_static<T: 'static>(t: T) {
    let _ = t;
}

fn take_box(b: Box<dyn FnMut(&View) + Send>) {
    let _ = b;
}

fn take_ref(b: &Box<dyn Fn(&View) + Send>) {
    let _ = b;
}

fn take_any<'a>(b: Box<dyn FnMut(&View) + Send + 'a>) {
    let _ = b;
}

pub trait Transport: Send + 'static {
    fn pump(&mut self);
}

fn run<T: Transport>(mut t: T, observe: Option<Box<dyn FnMut(&View) + Send>>) {
    t.pump();
    let _ = observe;
}

fn passes_on(o: Box<dyn FnMut(&View) + Send>) {
    need_static(move || take_box(o));
}

fn passes_on_ref(o: Box<dyn Fn(&View) + Send>) {
    need_static(move || take_ref(&o));
}

fn passes_on_spawned_shape(transport: impl Transport, observe: Option<Box<dyn FnMut(&View) + Send>>) {
    need_static(move || run(transport, observe));
}

fn passes_on_async(o: Box<dyn FnMut(&View) + Send>) {
    need_static(async move { take_box(o) });
}

fn short_object<'a>(o: Box<dyn FnMut(&View) + Send + 'a>) {
    need_static(move || take_any(o));
}

fn short_object_async<'a>(o: Box<dyn FnMut(&View) + Send + 'a>) {
    need_static(async move { take_any(o) });
}

fn borrowed_capture(o: Box<dyn Fn(&View) + Send>) {
    need_static(|| take_ref(&o));
}

fn local_ref() {
    let x = 1u8;
    let r = &x;
    need_static(move || {
        let _held = r;
    });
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
fn a_closures_outlives_components_are_its_captures_types() {
    let root = root();
    let home = std::env::var("HOME").expect("HOME is set");
    let shelf = format!("{home}/.blaze/v2/toolchain");
    let tc = Toolchain::open(&mut DirShelf::new(shelf.clone())).unwrap_or_else(|e| panic!("the toolchain at {shelf}: {e}"));
    let files = [("/capc/src/main.rs".to_string(), MAIN.to_string())];
    let edition = edition::PackageEdition::of_manifest(EDITION).expect("a known edition");
    let user = UserCrate { name: "capc", dir: "/capc/", root: "/capc/src/main.rs", files: &files, edition, panic: blaze_build::Panic::Unwind };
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
    for n in ["passes_on", "passes_on_ref", "passes_on_spawned_shape", "passes_on_async"] {
        let (found, refused, line) = check(n);
        assert!(!found && !refused, "{n}: rustc accepts it: {line}");
        ran += 1;
    }
    for n in ["short_object", "short_object_async", "borrowed_capture", "local_ref"] {
        let (found, refused, line) = check(n);
        assert!(found && !refused, "{n}: rustc refuses it, so a finding: {line}");
        ran += 1;
    }
    assert_eq!(ran, 8, "every case ran");
}
