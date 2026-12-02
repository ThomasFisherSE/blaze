//! The user's home as a second tree (`Fs::home`): natively a driver over the home, wherever it
//! is relative to the start folder; in the simulation a folder beneath its one root. A home
//! that is not absolute, has `.` or `..` in it, or has a file where the folder should be, is a
//! typed `HomeError` naming the home.

use std::{collections::BTreeMap, sync::Arc};

use blaze_sim::{Config, Tape};

use super::{check, control, path, root, write_synced};
use crate::{
    Plant,
    cx::Cx,
    fs::{FsKind, HomeWhy},
    io::{Io, Limits, NativeWorld, SimWorld},
};

/// A home outside the start folder, natively: a file written through the home's folder lands
/// at `<home>/.blaze/<name>` on the real disk, and nothing under the start folder.
#[test]
fn a_native_home_outside_the_start_folder_is_written() {
    let base = std::env::temp_dir().join(std::format!("bstd-home-{}", std::process::id()));
    let (start, home) = (base.join("proj"), base.join("home"));
    std::fs::create_dir_all(&start).expect("the start folder is made");
    std::fs::create_dir_all(&home).expect("the home is made");
    let io = Io::native(NativeWorld {
        root: &start,
        threads: 1,
        env: crate::env::Vars::given(Vec::new()),
        args: crate::args::ArgList::given(Vec::new()),
        host_name: Arc::from(""),
        seed: Some(7),
        above: 0,
        limits: Limits::USUAL,
    })
    .expect("a native world");
    let cx = root(&io);
    let fs = io.need_fs().expect("fs");
    let home_text = home.to_str().expect("a UTF-8 temporary path");
    let dir = fs.home(&cx, home_text, &path(".blaze")).expect("the home's folder");
    write_synced(&cx, &dir, &path("v2/shared/x"), b"made").expect("a file in the home's folder");
    assert_eq!(std::fs::read(home.join(".blaze/v2/shared/x")).expect("the file is on the disk"), b"made");
    assert!(!start.join(".blaze").exists(), "nothing was written under the start folder");

    // A file where the folder should be: refused, naming the home.
    std::fs::write(home.join("plain"), b"").expect("a plain file");
    let refused = fs.home(&cx, home_text, &path("plain")).expect_err("a file is not a folder");
    assert_eq!(refused.home, home_text);
    assert!(matches!(refused.why, HomeWhy::Fs(ref error) if error.kind == FsKind::NotADirectory), "{refused}");
    assert!(std::format!("{refused}").contains(home_text), "{refused}");

    let relative = fs.home(&cx, "home/x", &path(".blaze")).expect_err("a relative home");
    assert_eq!(relative.why, HomeWhy::NotAbsolute);
    let dotted = fs.home(&cx, "/tmp/../etc", &path(".blaze")).expect_err("a dotted home");
    assert_eq!(dotted.why, HomeWhy::Dotted);
    drop(dir);
    std::fs::remove_dir_all(&base).expect("the test's folder is removed");
}

/// In the simulation the home is a folder beneath its root, apart from the project's folder;
/// a file in the way is the same typed refusal.
#[test]
fn a_simulated_home_is_a_folder_beneath_the_root() {
    let io = Io::simulated(SimWorld::new(11, Limits::USUAL));
    let cx = root(&io);
    let fs = io.need_fs().expect("fs");
    let dir = fs.home(&cx, "/home/sim", &path(".blaze")).expect("the home's folder");
    write_synced(&cx, &dir, &path("v2/x"), b"made").expect("a file in the home's folder");
    let seen = fs.root().stat(&cx, &path("home/sim/.blaze/v2/x")).expect("a stat");
    assert!(seen.is_some_and(|meta| meta.len == 4), "the file is at home/sim/.blaze/v2/x: {seen:?}");
    write_synced(&cx, &fs.root(), &path("home/other/.blaze"), b"in the way").expect("a file in the way");
    let refused = fs.home(&cx, "/home/other", &path(".blaze")).expect_err("a file is not a folder");
    assert!(matches!(refused.why, HomeWhy::Fs(ref error) if error.kind == FsKind::NotADirectory), "{refused}");
}

/// A command's steps, each opening a second tree as it goes (`Fs::home`, the way the
/// proc-macro runner, the store and the SDK records do mid-run), any opening refused as a
/// native driver is refused for memory.
#[derive(Debug)]
struct Steps {
    seed: u64,
    /// Bit `n`: the `n`th opening is refused ([`SimWorld::refused_trees`]).
    refused: u64,
    /// Each step: the home it opens (of two), and the record it publishes there, if any.
    steps: Vec<(usize, Option<(u8, u8)>)>,
}

const HOMES: [&str; 2] = ["/home/a", "/home/b"];

fn steps(tape: &Tape) -> Steps {
    let seed = tape.next_u64("sim seed");
    let refused = tape.next_u64("refused openings") & tape.next_u64("refused openings, thinned");
    let steps = tape.vec(1..=12, "steps", |tape| {
        let home = tape.int_in(0..=1u64, "home") as usize;
        let record = (tape.int_in(0..=3u64, "publishes") > 0)
            .then(|| (tape.int_in(0..=3u64, "record") as u8, tape.int_in(1..=200u64, "bytes") as u8));
        (home, record)
    });
    Steps { seed, refused, steps }
}

/// What the files beneath the homes hold: `home/<h>/.blaze/r<n>` each published record.
fn on_disk(io: &Io, cx: &Cx) -> Result<BTreeMap<(usize, u8), Vec<u8>>, String> {
    let fs = io.need_fs().map_err(|e| format!("harness: {e}"))?;
    let mut found = BTreeMap::new();
    for (home, at) in HOMES.iter().enumerate() {
        for record in 0..4u8 {
            let name = std::format!("{}/.blaze/r{record}", &at[1..]);
            let mut into = cx.bytes();
            match fs.root().read_all(cx, &path(&name), &mut into) {
                Ok(_) => {
                    found.insert((home, record), into.as_slice().to_vec());
                }
                Err(error) if error.kind == FsKind::NotFound => {}
                Err(error) => return Err(std::format!("reading {name}: {error}")),
            }
        }
    }
    Ok(found)
}

fn run_steps(plan: &Steps, plant: Plant) -> Result<(), String> {
    let mut world = SimWorld::new(plan.seed, Limits::USUAL);
    world.refused_trees = plan.refused;
    let io = Io::planted(world, plant);
    let cx = root(&io);
    let fs = io.need_fs().map_err(|e| format!("harness: {e}"))?;
    let mut model: BTreeMap<(usize, u8), Vec<u8>> = BTreeMap::new();
    for (at, &(home, record)) in plan.steps.iter().enumerate() {
        let refused = at < 64 && plan.refused >> at & 1 == 1;
        match (fs.home(&cx, HOMES[home], &path(".blaze")), refused) {
            (Ok(dir), false) => {
                if let Some((record, len)) = record {
                    let bytes = vec![record ^ len; usize::from(len)];
                    write_synced(&cx, &dir, &path(&std::format!("r{record}")), &bytes)
                        .map_err(|e| std::format!("step {at}: publishing r{record}: {e}"))?;
                    model.insert((home, record), bytes);
                }
            }
            (Err(error), true) => {
                let said = std::format!("{error}");
                if !matches!(error.why, HomeWhy::Open(_)) || !said.contains(HOMES[home]) || !said.contains("ENOMEM") {
                    return Err(std::format!("step {at}: a refused opening of {} said {said:?}", HOMES[home]));
                }
            }
            (Ok(_), true) => return Err(std::format!("step {at}: the opening of {} was refused and handed a folder", HOMES[home])),
            (Err(error), false) => return Err(std::format!("step {at}: the opening of {} failed unrefused: {error}", HOMES[home])),
        }
    }
    let found = on_disk(&io, &cx)?;
    if found != model {
        return Err(std::format!("the homes hold {:?}, and the steps that were not refused published {:?}", found.keys(), model.keys()));
    }
    Ok(())
}

/// The invariant: a second tree whose driver is refused, at any step of a command, is a typed
/// `HomeError::Open` naming the home and the driver's cause, never a folder handed out and
/// never a panic; what the steps before and after it published is there whole, and nothing of
/// a refused step is.
#[test]
fn a_refused_second_tree_is_a_typed_error_at_any_step() {
    blaze_sim::check(Config::cases(200), |tape| check(steps(tape), run_steps));
}

#[test]
fn the_oracle_catches_a_refused_tree_taken_anyway() {
    control(Plant::TreeRefusalIgnored, steps, run_steps);
}
