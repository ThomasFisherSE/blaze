//! A CHECK THAT READ A FILE BETWEEN TWO SAVES IS NEVER THAT FILE'S ANSWER (blaze-engine engine.rs
//! invariant 13; engine_check.rs `owe_moved`). The request's sweep takes each checkout file's
//! bytes once; its outline and lint tasks verify their own reads against them (work.rs
//! `verified_text`, engine_lints.rs `lint_file_in`), but the names, heads and bodies read the
//! checkout again through the command's texts (body_types.rs `SyncLazyTrees::read_checkout`)
//! and file the outline's cells as what they read. A save landing between the sweep and those
//! reads (an editor's, another command's edit of the same checkout) made results of the new
//! bytes filed on the old bytes' cells: when the file was back at the old bytes, the next
//! command stood on them. Seen as a checkout whose every `build --release` failed "its types
//! were not checked whole" after a first one met "its file's text could not be read through
//! its crate's records", and as heads that "hold no such cell".
//!
//! The save is planted at the command's first read of the file through its texts
//! (body_types.rs `edit_under_fault`): after the sweep and the outline, before the names. A
//! child of main.rs's tests, over its helpers.

use super::*;

const WORKSPACE: &str = "[workspace]\nmembers = [\"a\", \"b\"]\nresolver = \"2\"\n";
const A_MANIFEST: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n";
const B_MANIFEST: &str = "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\na = { path = \"../a\" }\n";
const A_PATH: &str = "a/src/lib.rs";
/// The texts `a`'s file is saved as: each moves `a`'s names, heads and bodies, and what `b`
/// finds of it (the second has no `first`: `b`'s call of it is an error; the third's body is
/// ill-typed).
const A_LIBS: [&str; 3] = [
    "pub struct Bag {\n    pub items: Vec<u32>,\n}\n\npub fn first(bag: &Bag) -> Option<u32> {\n    bag.items.first().copied()\n}\n",
    "pub struct Bag {\n    pub items: Vec<u32>,\n}\n\npub fn head(bag: &Bag) -> Option<u32> {\n    bag.items.first().copied()\n}\n",
    "pub struct Bag {\n    pub items: Vec<u32>,\n}\n\npub fn first(bag: &Bag) -> Option<u32> {\n    bag.items.len()\n}\n",
];
const B_LIB: &str = "pub fn named(n: u32) -> String {\n    let bag = a::Bag { items: vec![n] };\n    match a::first(&bag) {\n        Some(x) => x.to_string(),\n        None => String::new(),\n    }\n}\n";

fn tree(io: &Io, a_lib: &str) {
    write(io, "Cargo.toml", WORKSPACE);
    write(io, "a/Cargo.toml", A_MANIFEST);
    write(io, A_PATH, a_lib);
    write(io, "b/Cargo.toml", B_MANIFEST);
    write(io, "b/src/lib.rs", B_LIB);
}

/// What a check said that two homes must agree on: its status, errors, every finding's words
/// (notes too) and its finding lines.
type Seen = (Option<u8>, u32, std::vec::Vec<std::string::String>, std::vec::Vec<std::string::String>);

fn said(io: &Io) -> (Checked, Seen) {
    let before = stdout(io).len();
    let checked = check(io);
    let out = stdout(io);
    let mut lines: std::vec::Vec<std::string::String> = out[before..].lines().filter(|line| line.contains("error[") || line.contains("warning[") || line.contains("not checked")).map(std::string::String::from).collect();
    lines.sort_unstable();
    let seen = (checked.status, checked.errors, checked.words.clone(), lines);
    (checked, seen)
}

/// The words of a check's panic (the helper's `the check answers: {error:?}`).
fn panic_words(payload: &(dyn core::any::Any + Send)) -> &str {
    payload.downcast_ref::<std::string::String>().map(std::string::String::as_str).or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or("")
}

/// The invariant: whatever checks read `a`'s file between two saves before it, every calm check
/// prints what a fresh home's check of the same bytes prints.
fn moved_runs_answer_as_a_fresh_home(tape: &blaze_sim::Tape) -> Result<(), blaze_sim::Broke> {
    let fresh: std::vec::Vec<Seen> = A_LIBS
        .iter()
        .map(|a_lib| {
            let io = Io::simulated(SimWorld::new(3, Limits::USUAL));
            tree(&io, a_lib);
            said(&io).1
        })
        .collect();
    let io = Io::simulated(SimWorld::new(tape.next_u64("sim seed"), Limits::USUAL));
    let mut now = usize::try_from(tape.range(0..A_LIBS.len() as u64, "the first text of a's file")).unwrap_or(0);
    tree(&io, A_LIBS[now]);
    // The texts a check that moved swept: a calm check of one is where a standing result of
    // the moved check would show.
    let mut swept_by_moved: std::vec::Vec<usize> = std::vec::Vec::new();
    for step in 0..tape.range(2..8, "checks") {
        if tape.coin("a saved before the check") {
            now = usize::try_from(tape.range(0..A_LIBS.len() as u64, "a's saved text")).unwrap_or(0);
            write(&io, A_PATH, A_LIBS[now]);
        }
        let under = tape.coin("a saved while the check runs").then(|| usize::try_from(tape.range(0..A_LIBS.len() as u64, "the text saved under it")).unwrap_or(0)).filter(|&to| to != now);
        if let Some(to) = under {
            crate::body_types::edit_under_fault::set(A_PATH, A_LIBS[to]);
        }
        let applied = crate::body_types::edit_under_fault::applied();
        let ran = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| said(&io)));
        crate::body_types::edit_under_fault::clear();
        let moved_to = under.filter(|_| crate::body_types::edit_under_fault::applied() > applied);
        if let Some(to) = moved_to {
            // A stage stopped by what it read of the moved file (a module the plan did not hand
            // the names) stops the command naming the file (engine_check.rs `drive`): the
            // helper's panic carries its `Changed`. Any other stop is the test's failure.
            if let Err(stopped) = ran {
                if !panic_words(&*stopped).contains("Changed") {
                    std::panic::resume_unwind(stopped);
                }
                tape.reached("a check stopped naming its moved file");
            }
            tape.reached("a check whose file moved under it");
            swept_by_moved.push(now);
            now = to;
            continue;
        }
        let (home, seen) = match ran {
            Ok(said) => said,
            Err(stopped) => std::panic::resume_unwind(stopped),
        };
        if swept_by_moved.contains(&now) {
            tape.reached("a calm check of the bytes a moved check swept");
        }
        if seen != fresh[now] {
            return Err(blaze_sim::Broke::Oracle(format!("step {step}: a calm check of text {now} differs from a fresh home's: home {seen:?}, fresh {:?}\n{}", fresh[now], home.profile)));
        }
    }
    Ok(())
}

const REACHES: &[&str] = &["a check whose file moved under it", "a calm check of the bytes a moved check swept"];

/// The invariant: a check that read a file between two saves is owed, never a fact: after any
/// sequence of checks, some with `a`'s file saved under them, every calm check answers as a
/// fresh home does for the same bytes.
#[test]
fn a_check_between_two_saves_is_never_the_files_answer() {
    crate::engine_check::moved_plant::set(false);
    blaze_sim::check(blaze_sim::Config::cases(16).must_reach(REACHES), moved_runs_answer_as_a_fresh_home);
}

/// The control (rule 23): with a phase that read a moved file filed standing again
/// (engine_check.rs `moved_plant`), the oracle above finds a case.
#[test]
fn the_oracle_catches_a_moved_check_filed_standing() {
    crate::engine_check::moved_plant::set(true);
    let verdict = blaze_sim::search(blaze_sim::Config::cases(16), moved_runs_answer_as_a_fresh_home);
    crate::engine_check::moved_plant::set(false);
    crate::body_types::edit_under_fault::clear();
    assert!(
        matches!(&verdict, blaze_sim::Verdict::Failed(failed) if failed.failure.origin == blaze_sim::Origin::Oracle),
        "the planted bug went unseen: {verdict:?}"
    );
}
