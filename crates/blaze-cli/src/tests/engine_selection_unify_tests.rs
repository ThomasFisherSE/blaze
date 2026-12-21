//! FEATURES UNIFY OVER THE SELECTION, AND A PROGRAM'S CHECK TAKES NO DEV-DEPENDENCY, as cargo's
//! resolver 2 does (graph.rs `Graph::new`: the graph's roots are the selected members;
//! engine_check.rs `CheckScope::tests`). `cargo check -p a` never takes a feature only `b`
//! turns on, and `cargo run -p a` never takes one only `a`'s dev-dependencies turn on. Before,
//! every member was a root and dev-dependencies always counted, so a scoped check stood clean
//! (and its program built) on features cargo leaves off; and a scoped check certified on the
//! whole workspace's clean answer. A child of main.rs's tests, over engine_check_tests.rs's
//! helpers.

use super::engine_check_tests::{engine_from, engine_opts, opts};
use super::*;

const WORKSPACE: &str = "[workspace]\nmembers = [\"shared\", \"a\", \"b\"]\nresolver = \"2\"\n";
const SHARED_MANIFEST: &str = "[package]\nname = \"shared\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\nb_side = []\ndevfeat = []\n";
const SHARED_LIB: &str = "pub fn base() -> u8 {\n    1\n}\n\n#[cfg(feature = \"b_side\")]\npub fn b_only() -> u8 {\n    2\n}\n\n#[cfg(feature = \"devfeat\")]\npub fn dev_only() -> u8 {\n    3\n}\n";
/// `a` turns on no feature of `shared` itself; its tests turn on `devfeat`.
const A_MANIFEST: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nshared = { path = \"../shared\" }\n\n[dev-dependencies]\nshared = { path = \"../shared\", features = [\"devfeat\"] }\n";
/// `b` turns on `b_side`.
const B_MANIFEST: &str = "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\nshared = { path = \"../shared\", features = [\"b_side\"] }\n";
const B_LIB: &str = "pub fn g() -> u8 {\n    shared::b_only()\n}\n";

/// The workspace, `a`'s program calling `call` of `shared`.
fn tree(io: &Io, call: &str) {
    write(io, "Cargo.toml", WORKSPACE);
    write(io, "shared/Cargo.toml", SHARED_MANIFEST);
    write(io, "shared/src/lib.rs", SHARED_LIB);
    write(io, "a/Cargo.toml", A_MANIFEST);
    write(io, "a/src/main.rs", &format!("fn main() {{\n    let _ = shared::base() + shared::{call}();\n}}\n"));
    write(io, "b/Cargo.toml", B_MANIFEST);
    write(io, "b/src/lib.rs", B_LIB);
}

fn scoped(io: &Io, scope: crate::engine_check::CheckScope<'static>) -> (std::vec::Vec<(std::string::String, std::string::String)>, engine_check::Checked) {
    let mut asked = opts(io, 2, false);
    asked.scope = scope;
    engine_opts(io, asked)
}

const ONLY_A: crate::engine_check::CheckScope<'static> = crate::engine_check::CheckScope::Test { packages: &["a"], bin: None, bin_roots: &[] };

/// `a` calls `shared::b_only`, which only `b` turns on: the whole workspace is clean, `-p a` is
/// not (cargo: `cargo check --workspace` passes, `cargo check -p a` is E0425), whatever order
/// they run in and whatever answer is stored. CONTROL: before, `-p a` stood clean, and after a
/// clean whole check it certified on that answer.
#[test]
fn a_feature_only_an_unselected_member_turns_on_is_off() {
    let io = Io::simulated(SimWorld::new(17, Limits::USUAL));
    tree(&io, "b_only");
    let (whole_ids, _) = engine_from(&io, 2, false);
    assert!(whole_ids.is_empty(), "the whole workspace: `b` turns `b_side` on: {whole_ids:?}");
    let (only_a, after_whole) = scoped(&io, ONLY_A);
    println!("-p a after the whole check: {only_a:?}, certified {}", after_whole.certified);
    assert!(!only_a.is_empty(), "`-p a` alone leaves `b_side` off: `shared::b_only` is not there");
    assert!(!after_whole.certified, "no scoped check certifies on the whole answer");
    let (again, again_checked) = scoped(&io, ONLY_A);
    assert_eq!(again, only_a, "`-p a` again says the same");
    assert!(again_checked.certified, "and stands on its own answer");
    let (whole_again, whole_checked) = engine_from(&io, 2, false);
    assert!(whole_again.is_empty() && whole_checked.certified, "the whole answer is untouched: {whole_again:?}");
}

/// `a`'s program calls `shared::dev_only`, which only `a`'s dev-dependency turns on: a check of
/// `a`'s tests is clean (blaze checks every target, as `cargo check -p a --all-targets`), its
/// program's check (`run`, `build`: `CheckScope::Bin`) is not (`cargo run -p a` is E0425).
/// CONTROL: before, the graph always took dev-dependencies, and the program's check stood clean.
#[test]
fn a_programs_check_takes_no_dev_dependency() {
    let io = Io::simulated(SimWorld::new(19, Limits::USUAL));
    tree(&io, "dev_only");
    let (tests_ids, _) = scoped(&io, ONLY_A);
    assert!(tests_ids.is_empty(), "`a`'s tests take `devfeat`: {tests_ids:?}");
    let (program_ids, _) = scoped(&io, crate::engine_check::CheckScope::Bin { package: "a", root: "a/src/main.rs" });
    println!("the program's check: {program_ids:?}");
    assert!(!program_ids.is_empty(), "the program's check leaves `devfeat` off: `shared::dev_only` is not there");
}

const FLIP_WORKSPACE: &str = "[workspace]\nmembers = [\"a\", \"b\"]\nresolver = \"2\"\n";
const FLIP_A_MANIFEST: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[features]\nextra = []\n";
const FLIP_A_LIB: &str = "pub fn one() -> u32 {\n    1\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn always() {\n        assert_eq!(super::one(), 1);\n    }\n\n    #[cfg(feature = \"extra\")]\n    #[test]\n    fn only_with_extra() {\n        assert_eq!(super::one(), 1);\n    }\n}\n";
/// `b` turns on `a`'s `extra` through a dev-dependency: only a selection holding `b` has it.
const FLIP_B_MANIFEST: &str = "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dev-dependencies]\na = { path = \"../a\", features = [\"extra\"] }\n";

/// `blaze test -p a` again over its own stored answer selects `a` alone, as its first run did
/// (engine_check.rs `try_test_selection_from_stored`). The scoped answer's graph has the
/// selection for its roots, so its crate list holds `a` and not `b`; counting the members there
/// took `-p a` for every member and ran the whole workspace's check, `b`'s dev-dependency
/// turning `extra` on: `blaze test -p a -- --list` listed 1 test on its first run and 2 on every
/// later one, and on a two-member selection of a large workspace no rerun reused the first's
/// answer. CONTROL: the whole answer, whose graph's roots are every member, still makes a
/// selection of every member the whole check.
#[test]
fn a_scoped_test_reruns_with_its_own_selection() {
    let io = Io::simulated(SimWorld::new(23, Limits::USUAL));
    write(&io, "Cargo.toml", FLIP_WORKSPACE);
    write(&io, "a/Cargo.toml", FLIP_A_MANIFEST);
    write(&io, "a/src/lib.rs", FLIP_A_LIB);
    write(&io, "b/Cargo.toml", FLIP_B_MANIFEST);
    write(&io, "b/src/lib.rs", "pub fn two() -> u32 {\n    2\n}\n");
    // The manifests' stamps settled before the checks sweep them (the warm path reads only a
    // settled stamp: engine_check.rs `manifest_stamp_matches`).
    io.with_sim(|sim| sim.advance(core::time::Duration::from_secs(10))).expect("a simulated world");
    let _ = scoped(&io, ONLY_A);
    let _ = engine_from(&io, 2, false);
    let selected = |packages: &'static [&'static str]| -> std::string::String {
        let cx = io.cx(BUDGET, TASK_FRAME).expect("a root context");
        let frame = cx.frame();
        let opts = opts(&io, 2, false);
        let root = io.need_fs().expect("files").open_dir(&cx, &Path::new("ws").expect("a path")).expect("open");
        let err = io.need_err().expect("err");
        let phases = Phases::new(io.need_clock().expect("a clock"));
        let fs = io.need_fs().expect("files");
        let host = io.need_host().expect("host");
        let mut rng = io.need_rng().expect("rng");
        let opened = crate::store::open_for_command(&cx, &fs, &host, &mut rng, opts.place.home, opts.place.max_store_bytes, &root, opts.place.checkout, phases.clock(), &err, opts.heap).expect("the store opens");
        let select = crate::run_package::Select { test_packages: packages, ..crate::run_package::Select::NONE };
        let fast = crate::run_package::FastTestSelection::NeedsMembers;
        let picked = crate::engine_check::try_test_selection_from_stored(&cx, &root, &opened, opts.place.checkout, select, &fast, opts.features, phases.clock(), opts.heap, frame).expect("the stored answers read");
        let said = match picked {
            None => std::string::String::from("none: the layout's selection"),
            Some((crate::engine_check::CheckScope::Whole, _)) => std::string::String::from("whole"),
            Some((crate::engine_check::CheckScope::Test { packages, .. }, _)) => format!("test {packages:?}"),
            Some((crate::engine_check::CheckScope::Bin { package, .. }, _)) => format!("bin {package}"),
        };
        crate::store::after_answer_printed(&cx, opened.lent, &opened.home, false, phases.clock(), &err).expect("after the answer");
        said
    };
    assert_eq!(selected(&["a"]), "test [\"a\"]", "`-p a` again is `-p a`, from its own answer");
    assert_eq!(selected(&["a", "b"]), "whole", "control: every member, from the whole answer, is the whole check");
}
