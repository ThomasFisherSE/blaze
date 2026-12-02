//! A RESULT THE MACHINE STOPPED IS NEVER A CERTIFICATE (blaze-engine engine.rs invariants 7 and
//! 13; engine_tasks.rs `owe_failed`). A task the machine or the home stopped (a pack folder not
//! opened because the second driver over the home could not start: `io_uring_setup` failing
//! with ENOMEM on a fragmented host) is right for that request only: its row is owed, entered
//! again by the next request, and no certificate stands on an answer that holds it. Before, the
//! heads, lints and names stages said "owed" with an empty read list, which the engine files as
//! a fact of the task's key: every later run with the same ask stood on the stopped answer and
//! printed its "not checked" notes again, forever.
//!
//! The fault is planted where the home's packs answer (body_types.rs `pack_home_fault`, and each
//! text a job reads through job_texts.rs `Packs`): the simulation's home shares the checkout's
//! one driver, so no second driver can fail to start here. It refuses from a check's first read
//! or part way into it, after the reads its names took: a member's code then meets no text of a
//! dependency, the shape of the answer that stood on a checkout's first `build --release`
//! (bodies "not checked" for a core head that "could not be written (NoText)", `println!`'s
//! path "dependency source not read"). A child of main.rs's tests, over its helpers.

use super::*;

const WORKSPACE: &str = "[workspace]\nmembers = [\"a\", \"b\"]\nresolver = \"2\"\n";
const A_MANIFEST: &str = "[package]\nname = \"a\"\nversion = \"0.1.0\"\nedition = \"2024\"\n";
const B_MANIFEST: &str = "[package]\nname = \"b\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[dependencies]\na = { path = \"../a\" }\n";
/// Bodies whose types are std's (`Vec`, `Option`, `String`), so their heads and bodies read the
/// std pack of the shelf.
const A_LIB: &str = "pub struct Bag {\n    pub items: Vec<u32>,\n}\n\npub fn first(bag: &Bag) -> Option<u32> {\n    bag.items.first().copied()\n}\n";
const B_LIB: &str = "pub fn named(n: u32) -> String {\n    let bag = a::Bag { items: vec![n] };\n    match a::first(&bag) {\n        Some(x) => x.to_string(),\n        None => String::new(),\n    }\n}\n";

fn tree(io: &Io) {
    write(io, "Cargo.toml", WORKSPACE);
    write(io, "a/Cargo.toml", A_MANIFEST);
    write(io, "a/src/lib.rs", A_LIB);
    write(io, "b/Cargo.toml", B_MANIFEST);
    write(io, "b/src/lib.rs", B_LIB);
}

/// What a check said that two homes must agree on: its status, errors, every finding's words
/// (notes too) and its finding lines.
fn said(io: &Io) -> (Checked, (Option<u8>, u32, std::vec::Vec<std::string::String>, std::vec::Vec<std::string::String>)) {
    let before = stdout(io).len();
    let checked = check(io);
    let out = stdout(io);
    let mut lines: std::vec::Vec<std::string::String> = out[before..].lines().filter(|line| line.contains("error[") || line.contains("warning[") || line.contains("not checked")).map(std::string::String::from).collect();
    lines.sort_unstable();
    let seen = (checked.status, checked.errors, checked.words.clone(), lines);
    (checked, seen)
}

/// The invariant: whatever runs the machine stopped part way before it, every calm check of an
/// unchanged tree prints what a fresh home's calm check prints, and a calm check right after a
/// stopped one never stands on a certificate (the stopped answer holds owed tasks).
fn stopped_runs_answer_as_a_fresh_home(tape: &blaze_sim::Tape) -> Result<(), blaze_sim::Broke> {
    let fresh_io = Io::simulated(SimWorld::new(3, Limits::USUAL));
    tree(&fresh_io);
    let first = crate::body_types::pack_home_fault::reads();
    let (_, fresh) = said(&fresh_io);
    // A whole check's reads of the home: the fault refuses from any of them on.
    let whole = u64::from(crate::body_types::pack_home_fault::reads() - first);
    let io = Io::simulated(SimWorld::new(tape.next_u64("sim seed"), Limits::USUAL));
    tree(&io);
    let mut stopped_last = false;
    for step in 0..tape.range(2..7, "checks") {
        let fault = tape.coin("the home's packs refused");
        // From the check's first read, or part way: after the reads its names took, with its
        // bodies still to read a dependency's text.
        let answered = if fault { u32::try_from(tape.range(0..whole.max(1), "reads the home answers before it refuses")).unwrap_or(u32::MAX) } else { 0 };
        crate::body_types::pack_home_fault::set_after(fault, answered);
        let before = crate::body_types::pack_home_fault::refused();
        let (home, seen) = said(&io);
        crate::body_types::pack_home_fault::set(false);
        let stopped = crate::body_types::pack_home_fault::refused() > before;
        if stopped {
            tape.reached("a check the machine stopped");
        }
        // The shape of the stored answer that stood on a checkout whose first `build --release`
        // met a refused pack: a member's code that met no text of a dependency (there a head
        // "could not be written (NoText)" and `println!`'s "dependency source not read"; here
        // `b`'s `vec!`, std's, not in its scope).
        if fault && seen.2.iter().any(|words| words.contains("NoText") || words.contains("dependency source not read") || words.starts_with("`vec`")) {
            tape.reached("a member's code that met no dependency's text");
        }
        if fault {
            stopped_last = stopped;
            continue;
        }
        if stopped_last {
            tape.reached("a calm check after a stopped one");
            if home.stood() {
                return Err(blaze_sim::Broke::Oracle(format!("step {step}: a calm check stood on the certificate of an answer the machine stopped: {seen:?}\n{}", home.profile)));
            }
        }
        if seen != fresh {
            return Err(blaze_sim::Broke::Oracle(format!("step {step}: a calm check differs from a fresh home's: home {seen:?}, fresh {fresh:?}\n{}", home.profile)));
        }
        stopped_last = false;
    }
    Ok(())
}

const REACHES: &[&str] = &["a check the machine stopped", "a member's code that met no dependency's text", "a calm check after a stopped one"];

/// The invariant: a result the machine stopped is owed, never a certificate: after any
/// sequence of checks, some stopped part way by a refused pack folder, every calm check of the
/// unchanged tree answers as a fresh home does, and the first calm one after a stopped one stands
/// on no certificate.
#[test]
fn a_stopped_check_is_never_a_certificate() {
    crate::engine_tasks::owed_plant::set(false);
    blaze_sim::check(blaze_sim::Config::cases(24).must_reach(REACHES), stopped_runs_answer_as_a_fresh_home);
}

/// The control (rule 23): with owed results filed as facts again (engine_tasks.rs
/// `owed_plant`), the oracle above finds a case.
#[test]
fn the_oracle_catches_owed_filed_standing() {
    crate::engine_tasks::owed_plant::set(true);
    let verdict = blaze_sim::search(blaze_sim::Config::cases(24), stopped_runs_answer_as_a_fresh_home);
    crate::engine_tasks::owed_plant::set(false);
    crate::body_types::pack_home_fault::set(false);
    assert!(
        matches!(&verdict, blaze_sim::Verdict::Failed(failed) if failed.failure.origin == blaze_sim::Origin::Oracle),
        "the planted bug went unseen: {verdict:?}"
    );
}
