//! Cleanup that never blocks, on the deterministic simulation (rules 43 and 64): a
//! [`Liveness::Reached`] store driven by many short processes, as the command's store is. Each
//! command opens, names its checkout's records under its root (putting what its view lacks,
//! reusing the rest by key, an older version of a record now and then), writes one cleanup slice
//! with no lock ([`Plain::fold_slice`]), lets go of its lease and commits once; three run at a
//! time. One command commits records and dies holding its lease. The clock moves a minute a wave.
//! Beside the commands, a history may run `blaze gc` in each wave: a process of its own whose
//! slices each flip alone, back to back.
//!
//! The oracle:
//! - every record an unexpired root of the head names reads back with its own bytes (the model
//!   `value(n)`), after every twentieth wave, after the run, and after a cut at every completion
//!   of a wave that folds (the processes dying alone, and a power cut);
//! - no lock wait finds cleanup holding the flip lock (counted at every `Contended`: 0);
//! - a live lease keeps its holder's records; a lease whose holder died is gone once
//!   [`LEASE_NS`] passed, and its records are swept;
//! - a root past its life is gone;
//! - no commit is refused: one whose roots name a record a slice swept under it carries the
//!   record forward (the reach point: records carried > 0), however many of `blaze gc`'s slices
//!   land under it;
//! - after 1,000 commands, the store's segment bytes are at most twice the live bytes, plus each
//!   segment's header and footer and the last command's own segment.
//!
//! The controls plant one bug each and show the oracle fails: a reach that skips a root
//! (`Plant::ReachSkipsRoot`), a slice's segments unlinked while the generation on disk names
//! them (`Plant::UnlinkEarly`), a lease that never expires (`Plant::LeaseNeverExpires`),
//! cleanup flipping under the lock on its own (`Plant::SliceFlipsAlone`), a commit that
//! flips without carrying what was swept under it (`Plant::CarrySkipped`); beside `blaze gc`,
//! a slice that lands under a root or a lease set since its plan, a commit that looks again only
//! when a root is gone (not re-keyed), an aborted slice's copy removed at once, and a carried
//! pointer row named as the newest; and a store left with broken roots that stops on them.

use std::{
    alloc::Global,
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use blaze_core::{
    Completion, Done, Driver, Effect, FileName, Tag as EffectTag,
    sim::{Faults, Sim},
    wait::Deadline,
};
use blaze_ids::ContentId;
use blaze_keyed::{
    kind::{Namespace, ReservedTag, Tag},
    store::{ENTRY, FOOTER, HEADER, StoreError},
};
use blaze_mem::Frame;

use super::{
    core::{Batch, GRACE_NS, LEASE_NS, Liveness, Plain, PlainConfig, Plant, Probe, ROOT_LIFE_NS, TAGS},
    format::aligned,
    test_root,
};
use crate::Key;

/// A tag no store owns: the test's own listing.
const OWN: u64 = 1 << 60;
const TAG: Tag = Tag(1);
/// Records a checkout's answer names.
const SLOTS: u32 = 20;
/// Programs [`Job::AnswerThenRun`] runs, each by two checkouts (`c % 2`).
const PROGRAMS: usize = 2;
/// The root every run of `program` re-keys, whatever checkout runs it, as `blaze run`'s
/// verified cache root is one name for one program.
fn run_root(program: usize) -> String {
    format!("run-{program}")
}
/// The pointer every run of `program` names under its root, pointed at the run's first
/// record when the newest value its view holds is another, as `blaze run`'s code pointers are.
fn pointer(program: usize) -> Key {
    Key(ContentId::of("plain cleanup test pointer", &[program as u8]))
}
/// The target `store`'s newest row of the pointer `name` holds, as a pointer is read
/// ([`Plain::find_newest`]; [`Plain::get`] probes rows largest first, not newest first). The
/// store is whole, so no probe asks for a map.
fn pointed(store: &mut Store<'_>, name: &Key, now: u64) -> Option<Vec<u8>> {
    let mut effects = Vec::new_in(Global);
    match store.find_newest(Namespace::LOCAL, name, now, &mut effects) {
        Ok(Probe::Hit(found)) => Some(store.got(found).bytes.to_vec()),
        _ => None,
    }
}
/// Records a run's root names.
const RUN_SLOTS: u32 = 6;
const CHECKOUTS: u64 = 4;
const MINUTE: Duration = Duration::from_secs(60);

fn dir() -> FileName {
    FileName::new("plain").expect("a name")
}

fn cfg(n: u64, boot: u64, root: &Frame) -> PlainConfig<&Frame> {
    let mut writes = Vec::new_in(root);
    writes.push(Namespace::LOCAL);
    let mut reads = Vec::new_in(root);
    reads.push(Namespace::LOCAL);
    PlainConfig {
        dir: dir(),
        tags: (n + 1) * TAGS,
        cap_bytes: u64::MAX,
        boot,
        nonce: 5000 + n,
        // A power cut is part of the claim, so a commit syncs (as root_commit_tests.rs).
        durable: true,
        machine: Vec::new_in(root),
        writes,
        reads,
        liveness: Liveness::Reached,
        lock_step: crate::plain::LockStep::Backoff,
    }
}

fn key(n: u32) -> Key {
    Key(ContentId::of("plain cleanup test key", &n.to_le_bytes()))
}

/// Record `n`'s one value: 40 to 440 bytes.
fn value(n: u32) -> Vec<u8> {
    (0..40 + (n as usize * 37) % 400).map(|i| (n as usize).wrapping_mul(17).wrapping_add(i) as u8).collect()
}

/// The record of checkout `c`'s slot `slot` at `version`.
fn record(c: u64, slot: u32, version: u32) -> u32 {
    c as u32 * 100_000 + slot * 1_000 + version
}

/// splitmix64: the history's choices, from its seed.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

/// One command.
enum Job {
    /// A checkout's: names `records` under `root` for `life_ns`, putting what its view lacks;
    /// with `fold`, one slice before its commit.
    Answer { root: String, records: Vec<u32>, life_ns: u64, fold: bool },
    /// `blaze run`'s: first commits `scratch`, records no root names (a build's work, kept by
    /// the lease that commit writes, back-dated to the generation the process opened at, and by
    /// nothing else), with no root set; then, on the view that commit left it, names `records`
    /// under `root`, and `run` and the program's [`pointer`] under the root every run of
    /// `program` re-keys ([`run_root`]), putting what that view lacks and pointing the pointer
    /// at `run`'s first record unless its view's newest value is that, with `fold` one slice,
    /// and commits again letting go of its lease.
    AnswerThenRun { root: String, program: usize, scratch: Vec<u32>, records: Vec<u32>, run: Vec<u32>, fold: bool },
    /// Commits `records` (taking a lease) and dies before any answer.
    Dies { records: Vec<u32> },
    /// `blaze gc`: a process of its own that runs up to `slices` compaction slices back to
    /// back, each flipped alone ([`Plain::compact`], as crates/blaze-cli gc.rs's loop asks
    /// them), going on past an aborted one; it ends early only when a slice finds nothing to do.
    Gc { slices: u32 },
}

enum Step {
    Opening,
    /// [`Job::AnswerThenRun`]'s first commit (its scratch records, no root) in flight.
    Answering,
    Folding,
    Committing,
    /// `blaze gc`'s slice in flight.
    Compacting,
    Done,
}

/// A process's store, its tables in the history's frame.
type Store<'f> = Plain<&'f Frame>;

struct Proc<'f> {
    store: Store<'f>,
    effects: Vec<Effect>,
    job: Job,
    step: Step,
    /// A pointer row this process's next commit writes: `(program, target)`, in `batch`.
    pointing: Option<(usize, Key)>,
    batch: Option<Batch>,
}

struct World<'f> {
    /// The frame every process's store keeps its tables in, made by the test (or per cut).
    root: &'f Frame,
    sim: Sim,
    boot: u64,
    next: u64,
    plant: Plant,
    /// The model: every key a command named, to its record number.
    model: BTreeMap<Key, u32>,
    /// Lock waits that found cleanup holding the flip lock.
    waits_on_cleanup: u32,
    /// Slices a flip applied.
    slices: u32,
    /// Commits refused as [`StoreError::SweptUnder`]: none, however many slices land under one
    /// commit (a planted run's count).
    swept_under: u32,
    /// Records commits carried forward, a slice having swept their segment under the commit
    /// (`Plain::carried`): the reach point of the carry.
    carried: u64,
    /// Slices `blaze gc` flipped that replaced segments, and those it found aborted.
    gc_slices: u32,
    gc_aborted: u32,
    /// Roots a flip dropped because they named a record or index no segment held
    /// (`Plain::take_unrooted`): each is a root that named something absent.
    unrooted: u32,
    /// Every other refusal or break, by what it was.
    errors: Vec<String>,
    /// Completions seen: where a cut is.
    seen: u64,
    /// The nonce of the command that died holding its lease.
    dead: Option<u64>,
    /// Each program's pointings that landed: `(generation, target)`. While the program's run
    /// root lives, its pointer reads the target of the newest.
    pointings: [Vec<(u64, Key)>; PROGRAMS],
}

impl<'f> World<'f> {
    fn new(seed: u64, plant: Plant, root: &'f Frame) -> World<'f> {
        World {
            root,
            sim: Sim::new(seed, Faults::default()),
            boot: 1,
            next: 0,
            plant,
            model: BTreeMap::new(),
            waits_on_cleanup: 0,
            slices: 0,
            swept_under: 0,
            carried: 0,
            gc_slices: 0,
            gc_aborted: 0,
            unrooted: 0,
            errors: Vec::new_in(Global),
            seen: 0,
            dead: None,
            pointings: [Vec::new_in(Global), Vec::new_in(Global)],
        }
    }

    fn process(&mut self, plant: Plant) -> (Store<'f>, Vec<Effect>, u64) {
        let n = self.next;
        self.next += 1;
        let mut store = Plain::planted(cfg(n, self.boot, self.root), self.root, plant);
        let mut effects = Vec::new_in(Global);
        store.open_whole(&mut effects);
        (store, effects, 5000 + n)
    }
}

fn commit(w: &mut World<'_>, p: &mut Proc<'_>) {
    let now = w.sim.wall_ns();
    let batches: Vec<&Batch> = p.batch.iter().collect();
    match p.store.commit(&batches, now, &mut p.effects) {
        Ok(()) => p.step = Step::Committing,
        Err(why) => {
            w.errors.push(format!("a commit was refused at once: {why}"));
            p.step = Step::Done;
        }
    }
}

/// `p`'s next step, its store ready.
fn next_step(w: &mut World<'_>, p: &mut Proc<'_>) {
    if let Some(why) = p.store.broken() {
        w.errors.push(format!("a command's store broke: {why}"));
        p.step = Step::Done;
        return;
    }
    match p.step {
        Step::Opening => {
            p.store.handed();
            match &p.job {
                Job::Answer { root, records, life_ns, fold } => {
                    let (root, records, life_ns, fold) = (root.clone(), records.clone(), *life_ns, *fold);
                    if name_under(w, p, records, &root, life_ns) {
                        fold_or_commit(w, p, fold);
                    }
                }
                Job::AnswerThenRun { scratch, .. } => {
                    // The lease kept: this commit writes it, and the run's commit lets it go.
                    let scratch = scratch.clone();
                    put_missing(w, p, scratch);
                    commit(w, p);
                    if matches!(p.step, Step::Committing) {
                        p.step = Step::Answering;
                    }
                }
                Job::Dies { records } => {
                    // Its records committed under its lease, never rooted.
                    let records = records.clone();
                    put_missing(w, p, records);
                    commit(w, p);
                }
                Job::Gc { .. } => gc_slice(w, p),
            }
        }
        Step::Answering => {
            if !took_commit(w, p) {
                w.carried += p.store.carried();
                p.step = Step::Done;
                return;
            }
            let Job::AnswerThenRun { root, program, records, run, fold, .. } = &p.job else { unreachable!("only a run commits first") };
            let (root, program, records, run, fold) = (root.clone(), *program, records.clone(), run.clone(), *fold);
            if !name_under(w, p, records, &root, ROOT_LIFE_NS) {
                return;
            }
            let target = key(run[0]);
            let mut named = put_missing(w, p, run);
            // Pointed again only when the newest value this view holds is another; else the
            // row it holds is reused.
            let now = w.sim.wall_ns();
            if pointed(&mut p.store, &pointer(program), now) != Some(target.0.0.to_vec()) {
                let mut batch = Batch::new(Namespace::LOCAL);
                batch.put(pointer(program), ReservedTag::Pointer.tag(), &target.0.0).expect("a pointer laid");
                p.batch = Some(batch);
                p.pointing = Some((program, target));
            }
            named.push(pointer(program));
            if let Err(why) = p.store.root_for(&run_root(program), &named, ROOT_LIFE_NS) {
                w.errors.push(format!("a root was refused: {why}"));
                p.step = Step::Done;
                return;
            }
            fold_or_commit(w, p, fold);
        }
        Step::Folding => {
            p.store.release_lease();
            commit(w, p);
        }
        Step::Committing => {
            took_commit(w, p);
            w.carried += p.store.carried();
            p.step = Step::Done;
        }
        Step::Compacting => {
            let Some(sliced) = p.store.take_sliced() else {
                w.errors.push("a gc slice ended with no outcome".to_owned());
                p.step = Step::Done;
                return;
            };
            if sliced.aborted {
                w.gc_aborted += 1;
            } else if sliced.segments > 0 {
                w.gc_slices += 1;
            }
            let idle = !sliced.aborted && sliced.segments == 0 && sliced.evicted_roots == 0 && sliced.removed == 0 && sliced.orphans == 0;
            if idle {
                p.step = Step::Done;
                return;
            }
            gc_slice(w, p);
        }
        Step::Done => {}
    }
}

/// Puts what `p`'s view lacks of `records` (the model learns each key): the rest is reused by
/// key, as a command reuses what the store holds. Their keys.
fn put_missing<'f>(w: &mut World<'f>, p: &mut Proc<'_>, records: Vec<u32>) -> Vec<Key, &'f Frame> {
    let mut named = Vec::new_in(w.root);
    for n in records {
        let k = key(n);
        w.model.insert(k, n);
        if p.store.get(&k).is_none() {
            p.store.put(k, Namespace::LOCAL, TAG, &value(n)).expect("a put");
        }
        named.push(k);
    }
    named
}

/// [`put_missing`], then `records` named under `root` for `life_ns`. Whether the root was
/// taken (else the refusal is an error and `p` is done).
fn name_under(w: &mut World<'_>, p: &mut Proc<'_>, records: Vec<u32>, root: &str, life_ns: u64) -> bool {
    let named = put_missing(w, p, records);
    if let Err(why) = p.store.root_for(root, &named, life_ns) {
        w.errors.push(format!("a root was refused: {why}"));
        p.step = Step::Done;
        return false;
    }
    true
}

/// With `fold`, one cleanup slice and then (at [`Step::Folding`]) the commit; else the commit
/// now. The commit lets go of the lease.
fn fold_or_commit(w: &mut World<'_>, p: &mut Proc<'_>, fold: bool) {
    if fold {
        match p.store.fold_slice(&mut p.effects) {
            Ok(_) => p.step = Step::Folding,
            Err(why) => {
                w.errors.push(format!("a slice was refused: {why}"));
                p.step = Step::Done;
            }
        }
        return;
    }
    p.store.release_lease();
    commit(w, p);
}

/// The outcome of `p`'s commit counted: refused as swept under, any other failure an error,
/// a slice it flipped. Whether it landed. (What the process carried is counted when it is done:
/// [`Plain::carried`] counts all its commits.)
fn took_commit(w: &mut World<'_>, p: &mut Proc<'_>) -> bool {
    let landed = match p.store.take_committed() {
        Some(Ok(committed)) => {
            if let Some((program, target)) = p.pointing.take() {
                w.pointings[program].push((committed.generation, target));
            }
            true
        }
        Some(Err(StoreError::SweptUnder { .. })) => {
            w.swept_under += 1;
            false
        }
        Some(Err(why)) => {
            w.errors.push(format!("a commit failed: {why}"));
            false
        }
        None => {
            w.errors.push("a commit ended with no outcome".to_owned());
            false
        }
    };
    if let Some(slice) = p.store.take_sliced()
        && slice.segments > 0
        && !slice.aborted
    {
        w.slices += 1;
    }
    landed
}

/// `blaze gc`'s next slice, while it has any left.
fn gc_slice(w: &mut World<'_>, p: &mut Proc<'_>) {
    let Job::Gc { slices } = &mut p.job else { unreachable!("only gc compacts") };
    if *slices == 0 {
        p.step = Step::Done;
        return;
    }
    *slices -= 1;
    if p.store.compact(&mut p.effects) {
        p.step = Step::Compacting;
    } else {
        w.errors.push(format!("gc could not start a slice while {}", p.store.what()));
        p.step = Step::Done;
    }
}

/// `jobs` run at once, each a process of its own, until each is done; or, at completion `cut`
/// (counted over the whole history), every process dies there. Whether the cut came.
fn wave(w: &mut World<'_>, jobs: Vec<Job>, cut: Option<u64>) -> bool {
    let mut procs: Vec<Proc<'_>, &Frame> = Vec::new_in(w.root);
    for job in jobs {
        let (store, effects, nonce) = w.process(w.plant);
        if matches!(job, Job::Dies { .. }) {
            w.dead = Some(nonce);
        }
        procs.push(Proc { store, effects, job, step: Step::Opening, pointing: None, batch: None });
    }
    let mut done: Vec<Completion> = Vec::new_in(Global);
    for _ in 0..10_000_000u32 {
        // A step may end with nothing asked (a commit with nothing left to write ends at once,
        // as one does after a `SliceFlipsAlone` slice flipped its root and lease): the process
        // is ready again, and the next round steps it. A stall is a round that stepped no one
        // with nothing in flight.
        let mut stepped = false;
        for p in procs.iter_mut() {
            if p.store.ready() && p.effects.is_empty() && !matches!(p.step, Step::Done) {
                next_step(w, p);
                stepped = true;
            }
            if p.store.broken().is_some() && !matches!(p.step, Step::Done) {
                next_step(w, p);
                stepped = true;
            }
            w.unrooted += p.store.take_unrooted().len() as u32;
            w.sim.submit(&mut p.effects);
        }
        if procs.iter().all(|p| matches!(p.step, Step::Done)) {
            drain(&mut w.sim);
            return false;
        }
        if w.sim.in_flight() == 0 {
            if stepped {
                continue;
            }
            panic!("a wave stalled: a process neither done nor asking anything");
        }
        w.sim.poll(&mut done, Deadline::after(w.sim.now(), Duration::from_secs(1)));
        let wall = w.sim.wall_ns();
        for completion in done.drain(..) {
            if cut == Some(w.seen) {
                return true;
            }
            w.seen += 1;
            if matches!(completion.done, Done::Contended) && procs.iter().any(|q| q.store.cleanup_holds_lock()) {
                w.waits_on_cleanup += 1;
            }
            let p = procs.iter_mut().find(|it| it.store.owns(completion.tag)).expect("a store asked for it");
            p.store.complete(completion, wall, &mut p.effects);
        }
    }
    panic!("a wave did not end in ten million polls");
}

/// What is still in flight, landed and let go of: the processes that asked are gone.
fn drain(sim: &mut Sim) {
    let mut done: Vec<Completion> = Vec::new_in(Global);
    for _ in 0..100_000u32 {
        if sim.in_flight() == 0 {
            return;
        }
        sim.poll(&mut done, Deadline::after(sim.now(), Duration::from_secs(1)));
        done.clear();
    }
    panic!("the simulation did not drain");
}

/// A reader opened on the head as it is now (no plant: the reader is the oracle's).
fn reader<'f>(w: &mut World<'f>) -> Result<Store<'f>, String> {
    let (mut store, mut effects, _) = w.process(Plant::None);
    let mut done: Vec<Completion> = Vec::new_in(Global);
    for _ in 0..1_000_000u32 {
        w.sim.submit(&mut effects);
        if w.sim.in_flight() == 0 {
            break;
        }
        w.sim.poll(&mut done, Deadline::after(w.sim.now(), Duration::from_secs(1)));
        let wall = w.sim.wall_ns();
        for completion in done.drain(..) {
            store.complete(completion, wall, &mut effects);
        }
    }
    if let Some(why) = store.broken() {
        return Err(format!("the reader's open broke: {why}"));
    }
    store.handed();
    Ok(store)
}

/// Every key an unexpired root names, the roots' own records too, each once.
fn rooted(w: &World<'_>, r: &Store<'_>) ->Result<BTreeSet<Key>, String> {
    let now = w.sim.wall_ns();
    let mut out = BTreeSet::new();
    for (name, root, expires_ns) in r.roots_expiring() {
        if expires_ns <= now {
            continue;
        }
        out.insert(root);
        let Some(got) = r.get(&root) else { return Err(format!("the root {name}'s record is gone")) };
        for k in got.bytes.chunks_exact(32) {
            out.insert(Key(ContentId(k.try_into().expect("32 bytes"))));
        }
    }
    Ok(out)
}

/// The oracle's first claim: what does not read back of what an unexpired root names.
fn unreadable(w: &mut World<'_>) -> Vec<String> {
    let mut r = match reader(w) {
        Ok(r) => r,
        Err(why) => return vec![why],
    };
    let keys = match rooted(w, &r) {
        Ok(keys) => keys,
        Err(why) => return vec![why],
    };
    let mut out = Vec::new_in(Global);
    for k in keys {
        let Some(&n) = w.model.get(&k) else { continue };
        if r.get(&k).map(|it| it.bytes.to_vec()) != Some(value(n)) {
            out.push(format!("record {n}, named by an unexpired root, does not read back"));
        }
    }
    // Each program's pointer, while its run root lives (set once, never past its life in a
    // history, so the pointer's newest row is never swept): it reads the target of the newest
    // landed commit that pointed it. A carried row of an older value never reads as newer
    // than a row the head held.
    let now = w.sim.wall_ns();
    let roots = r.roots_expiring();
    for program in 0..PROGRAMS {
        let Some(&(_, want)) = w.pointings[program].iter().max_by_key(|(generation, _)| *generation) else { continue };
        if !roots.iter().any(|(name, _, expires_ns)| *name == run_root(program) && *expires_ns > now) {
            continue;
        }
        if pointed(&mut r, &pointer(program), now) != Some(want.0.0.to_vec()) {
            out.push(format!("the pointer of program {program} does not read the target the newest landed commit that pointed it set"));
        }
    }
    out
}

/// The live bytes (each rooted record's aligned payload and index entry) and the segments'
/// bytes on disk, with their count. A root whose record, or a record it names, does not read
/// is the oracle's finding (a planted run's), returned, not a panic.
fn bytes(w: &mut World<'_>) ->Result<(u64, u64, u64), String> {
    let r = reader(w)?;
    let mut live = 0u64;
    for k in rooted(w, &r)? {
        let Some(got) = r.get(&k) else { return Err(format!("a rooted record {:?} does not read", k.0)) };
        live += aligned(got.bytes.len() as u64) + ENTRY as u64;
    }
    drop(r);
    let mut effects = vec![Effect::List { dir: dir().into(), tag: EffectTag(OWN) }];
    let mut done: Vec<Completion> = Vec::new_in(Global);
    while done.is_empty() {
        w.sim.submit(&mut effects);
        w.sim.poll(&mut done, Deadline::after(w.sim.now(), Duration::from_secs(1)));
    }
    let Some(Completion { done: Done::Listed(listed), .. }) = done.pop() else { panic!("a listing") };
    let segments: Vec<u64> = listed.into_iter().filter(|(name, meta)| !meta.dir && name.as_str().contains("/seg-")).map(|(name, _)| w.sim.contents(&name).len() as u64).collect();
    Ok((live, segments.iter().sum(), segments.len() as u64))
}

/// What a history showed.
struct Outcome {
    problems: Vec<String>,
    waits_on_cleanup: u32,
    slices: u32,
    swept_under: u32,
    carried: u64,
    /// `blaze gc`'s slices that replaced segments, and those aborted.
    gc_slices: u32,
    gc_aborted: u32,
    /// Roots dropped as naming something absent.
    unrooted: u32,
    errors: Vec<String>,
    /// The dead holder's lease, still named after it expired.
    dead_lease_left: bool,
    /// Of the dead holder's records: read back while its lease lived, and after it expired.
    dead_kept: (usize, usize),
    short_root_left: bool,
    /// Live bytes, segment bytes, segments.
    disk: (u64, u64, u64),
}

impl Outcome {
    fn caught(&self) -> bool {
        !self.problems.is_empty() || !self.errors.is_empty() || self.unrooted > 0
    }
}

/// The dead command's records.
fn dead_records() -> Vec<u32> {
    (9_000_000..9_000_012).collect()
}

/// The version each checkout's records are at, and each run program's; the commands made.
struct Checkouts {
    versions: [[u32; SLOTS as usize]; CHECKOUTS as usize],
    /// Each program's run records, each program run by two checkouts (`c % 2`).
    runs: [[u32; RUN_SLOTS as usize]; PROGRAMS],
    ran: u32,
}

impl Checkouts {
    fn new() -> Checkouts {
        Checkouts { versions: [[0; SLOTS as usize]; CHECKOUTS as usize], runs: [[0; RUN_SLOTS as usize]; PROGRAMS], ran: 0 }
    }

    /// `n` commands of random checkouts, each changing two of its records (now and then back
    /// to an older version: a record reused by key, perhaps dead) and folding a slice. With
    /// `beside_gc`, a third first switch their checkout back two versions of every record, as a
    /// branch switched back does (records reused by key from many older segments, most dead in
    /// the commands' view: the most a slice can sweep under a commit), and half are runs
    /// ([`Job::AnswerThenRun`]): a run's records change now and then and go back now and then
    /// (a record gone back to is dead in the run's view unless a slice has not swept it yet),
    /// and its program's pointer with its first record; two checkouts run each program, so runs
    /// of one program meet in a wave, one pointing while another reuses the row it read.
    fn commands(&mut self, rng: &mut Rng, n: u32, beside_gc: bool) -> Vec<Job> {
        let mut jobs = Vec::new_in(Global);
        for _ in 0..n {
            let c = rng.below(CHECKOUTS);
            let versions = &mut self.versions[c as usize];
            if beside_gc && rng.below(3) == 0 {
                for v in versions.iter_mut() {
                    *v = v.saturating_sub(2);
                }
            }
            for _ in 0..2 {
                let v = &mut versions[rng.below(u64::from(SLOTS)) as usize];
                if *v > 0 && rng.below(4) == 0 { *v -= 1 } else { *v += 1 }
            }
            let records = (0..SLOTS).map(|slot| record(c, slot, versions[slot as usize])).collect();
            if beside_gc && rng.below(2) == 0 {
                let program = (c % 2) as usize;
                let run = &mut self.runs[program];
                match rng.below(8) {
                    0 | 1 => run[rng.below(u64::from(RUN_SLOTS)) as usize] += 1,
                    2 => {
                        let slot = rng.below(u64::from(RUN_SLOTS)) as usize;
                        run[slot] = run[slot].saturating_sub(1);
                    }
                    _ => {}
                }
                let run = (0..RUN_SLOTS).map(|slot| record(program as u64 + 10, slot, run[slot as usize])).collect();
                // Its own: no other command puts them.
                let scratch = (0..4).map(|i| 7_000_000 + self.ran * 4 + i).collect();
                jobs.push(Job::AnswerThenRun { root: format!("checkout-{c}"), program, scratch, records, run, fold: true });
            } else {
                jobs.push(Job::Answer { root: format!("checkout-{c}"), records, life_ns: ROOT_LIFE_NS, fold: true });
            }
            self.ran += 1;
        }
        jobs
    }
}

/// `commands` commands of checkouts ([`Checkouts::commands`]), `per_wave` at a time. With
/// `gc`, each wave also runs `blaze gc` (a process of up to that many slices, each flipped
/// alone), and the commands are as beside it.
fn history(seed: u64, plant: Plant, commands: u32, per_wave: u32, gc: Option<u32>, root: &Frame) -> Outcome {
    let mut w = World::new(seed, plant, root);
    let mut rng = Rng(seed);
    let mut checkouts = Checkouts::new();
    let mut problems = Vec::new_in(Global);
    let short =(8_000_000..8_000_010).collect();
    wave(&mut w, vec![Job::Answer { root: "short".to_owned(), records: short, life_ns: 30 * 60 * 1_000_000_000, fold: false }], None);
    let mut dead_kept = (0, 0);
    let mut waves = 0u32;
    while checkouts.ran < commands {
        let mut jobs = checkouts.commands(&mut rng, per_wave, gc.is_some());
        if waves == 5 {
            jobs.push(Job::Dies { records: dead_records() });
        }
        if let Some(slices) = gc {
            jobs.push(Job::Gc { slices });
        }
        wave(&mut w, jobs, None);
        waves += 1;
        w.sim.advance(MINUTE);
        if waves % 20 == 0 {
            problems.extend(unreadable(&mut w));
        }
        if waves == 30 {
            // 25 minutes after the death: only its lease keeps its records. A reader that cannot
            // open is the oracle's finding (a planted run's), as in `unreadable`.
            match reader(&mut w) {
                Ok(r) => dead_kept.0 = dead_records().into_iter().filter(|n| r.get(&key(*n)).map(|it| it.bytes.to_vec()) == Some(value(*n))).count(),
                Err(why) => problems.push(why),
            }
        }
    }
    problems.extend(unreadable(&mut w));
    // Past every lease, then slices with no new records, then past the grace, and one commit
    // whose flip unlinks what they retired.
    w.sim.advance(Duration::from_nanos(LEASE_NS));
    for i in 0..6 {
        wave(&mut w, vec![Job::Answer { root: format!("final-{i}"), records: Vec::new_in(Global), life_ns: ROOT_LIFE_NS, fold: true }], None);
        w.sim.advance(Duration::from_secs(1));
    }
    w.sim.advance(Duration::from_nanos(GRACE_NS) + Duration::from_secs(1));
    wave(&mut w, vec![Job::Answer { root: "unlink".to_owned(), records: Vec::new_in(Global), life_ns: ROOT_LIFE_NS, fold: false }], None);
    problems.extend(unreadable(&mut w));
    let dead = w.dead.expect("a command died holding its lease");
    let (dead_lease_left, short_root_left) = match reader(&mut w) {
        Ok(r) => {
            dead_kept.1 = dead_records().into_iter().filter(|n| r.get(&key(*n)).is_some()).count();
            (r.leases().iter().any(|(holder, _)| *holder == dead), r.roots_expiring().iter().any(|(name, _, _)| name == "short"))
        }
        Err(why) => {
            problems.push(why);
            (false, false)
        }
    };
    let disk = match bytes(&mut w) {
        Ok(disk) => disk,
        Err(why) => {
            problems.push(why);
            (0, 0, 0)
        }
    };
    Outcome {
        problems,
        waits_on_cleanup: w.waits_on_cleanup,
        slices: w.slices,
        swept_under: w.swept_under,
        carried: w.carried,
        gc_slices: w.gc_slices,
        gc_aborted: w.gc_aborted,
        unrooted: w.unrooted,
        errors: w.errors,
        dead_lease_left,
        dead_kept,
        short_root_left,
        disk,
    }
}

/// The invariant: concurrent commands folding cleanup slices without a lock keep every record reached by an unexpired root, never wait on cleanup, expire dead holders' leases, and keep segment bytes bounded.
/// Prints `cleanup: 1000 commands, 3 at a time: S slices folded into commits, 0 waits on
/// cleanup, C records carried forward under a slice, 0 refused; segments B bytes for L live (ratio X, N segments); every
/// rooted record read back; the dead holder's lease and records gone; the short root gone`.
#[test]
fn a_thousand_commands_keep_what_roots_reach_wait_on_no_cleanup_and_hold_twice_the_live_bytes() {
    let root = test_root();
    let out = history(1, Plant::None, 1000, 3, None, &root);
    assert!(out.errors.is_empty(), "{:?}", out.errors);
    assert!(out.problems.is_empty(), "{:?}", out.problems);
    assert_eq!(out.waits_on_cleanup, 0, "a command waited on cleanup for the flip lock");
    assert!(out.slices > 10, "only {} slices landed: the sweep was not exercised", out.slices);
    // No commit after its answer is refused: one that met a slice under it carried forward.
    assert_eq!(out.swept_under, 0, "a commit was refused as swept under");
    assert!(out.carried > 0, "no commit carried a record forward: the race of a slice landing under a commit was not reached");
    assert_eq!(out.dead_kept.0, dead_records().len(), "a live lease's records were swept");
    assert!(!out.dead_lease_left, "the dead holder's lease outlived LEASE_NS");
    assert_eq!(out.dead_kept.1, 0, "the dead holder's records were not swept after its lease expired");
    assert!(!out.short_root_left, "a root past its life is still named");
    let (live, on_disk, segments) = out.disk;
    // Each segment's header and footer, and the last command's own segment (one root record).
    let slack = segments * (HEADER + FOOTER) as u64 + 4096;
    assert!(on_disk <= 2 * live + slack, "segments hold {on_disk} bytes for {live} live ({segments} segments): past twice the live bytes");
    println!(
        "cleanup: 1000 commands, 3 at a time: {} slices folded into commits, 0 waits on cleanup, {} records carried forward under a slice, 0 refused; segments {on_disk} bytes for {live} live (ratio {:.2}, {segments} segments); every rooted record read back; the dead holder's lease and records gone; the short root gone",
        out.slices,
        out.carried,
        on_disk as f64 / live.max(1) as f64
    );
}

/// The four controls, each on a shorter history. Prints one `cleanup, planted X: caught (...)`
/// line each.
#[test]
fn the_oracle_catches_a_skipped_root_a_lease_that_never_expires_and_cleanup_under_the_lock() {
    let root = test_root();
    // Over seeds until one shows it: whether a slice sweeps the skipped root's records before
    // a check depends on the history.
    let out = (2..7).map(|seed| history(seed, Plant::ReachSkipsRoot, 240, 3, None, &root)).find(Outcome::caught);
    let out = out.expect("the planted reach that skips a root went unseen in seeds 2 to 6");
    println!("cleanup, planted ReachSkipsRoot: caught ({} unreadable, {} errors)", out.problems.len(), out.errors.len());
    let out = history(3, Plant::LeaseNeverExpires, 240, 3, None, &root);
    assert!(out.dead_lease_left || out.dead_kept.1 > 0, "the planted lease that never expires went unseen");
    println!("cleanup, planted LeaseNeverExpires: caught (the dead holder's lease left: {}, its records left: {})", out.dead_lease_left, out.dead_kept.1);
    let out = history(4, Plant::SliceFlipsAlone, 240, 4, None, &root);
    assert!(out.waits_on_cleanup > 0, "the planted cleanup flip under the lock went unseen");
    println!("cleanup, planted SliceFlipsAlone: caught ({} waits on cleanup)", out.waits_on_cleanup);
}

/// A commit that meets a slice under it carries the swept records forward, and the control
/// that flips without carrying them is caught: the root names a record no live segment holds.
/// Prints `cleanup: N records carried over M commands, every rooted record read back`, then
/// `cleanup, planted CarrySkipped: caught (U unreadable)`.
#[test]
fn a_commit_a_slice_lands_under_carries_its_records_forward_and_a_skipped_carry_is_caught() {
    let root = test_root();
    let out = history(5, Plant::None, 600, 4, None, &root);
    assert!(out.errors.is_empty(), "{:?}", out.errors);
    assert!(out.problems.is_empty(), "{:?}", out.problems);
    assert_eq!(out.swept_under, 0, "a commit was refused as swept under with three other slices at most");
    assert!(out.carried > 0, "no commit carried a record forward: the race was not reached");
    println!("cleanup: {} records carried over 600 commands, 4 at a time, every rooted record read back", out.carried);
    let out = history(5, Plant::CarrySkipped, 600, 4, None, &root);
    assert!(out.caught(), "the planted commit that skips its carry went unseen");
    println!("cleanup, planted CarrySkipped: caught ({} unreadable, {} errors)", out.problems.len(), out.errors.len());
}

/// The histories run beside `blaze gc`, each its own seed (`BLAZE_SIM_SEEDS` does not reach
/// this hand-rolled history yet: widen the range to search longer).
const GC_SEEDS: core::ops::Range<u64> = 6..18;

/// The invariant: a command and `blaze gc` running at once both end well. `blaze gc` runs
/// slice after slice, each flipped alone, so any number of them can land between a command's
/// read of a record and the flip that roots it; the command's commit carries what they swept
/// forward, round after round, and is never refused for it, and every record an unexpired
/// root names reads back. Prints `cleanup beside gc (seed S): N commands, G gc slices (A
/// aborted), C records carried forward, 0 refused; every rooted record read back`.
#[test]
fn commands_beside_blaze_gc_are_never_refused_for_its_slices_and_keep_what_roots_reach() {
    for seed in GC_SEEDS {
        let root = test_root();
        let out = history(seed, Plant::None, 300, 4, Some(64), &root);
        assert!(out.errors.is_empty(), "seed {seed}: {:?}", out.errors);
        assert!(out.problems.is_empty(), "seed {seed}: {:?}", out.problems);
        assert!(out.gc_slices > 20, "seed {seed}: only {} gc slices replaced segments: gc was not exercised", out.gc_slices);
        assert!(out.carried > 0, "seed {seed}: no commit carried a record forward: no gc slice landed under a commit");
        assert_eq!(out.swept_under, 0, "seed {seed}: a commit was refused as swept under by gc's slices");
        assert_eq!(out.unrooted, 0, "seed {seed}: a root named something absent (dropped as broken)");
        println!(
            "cleanup beside gc (seed {seed}): 300 commands, {} gc slices ({} aborted), {} records carried forward, 0 refused; every rooted record read back",
            out.gc_slices, out.gc_aborted, out.carried
        );
    }
}

/// The controls beside `blaze gc`: a slice that lands though another
/// process set or re-keyed a root since its plan (`Plant::SliceIgnoresNewRoots`), one that
/// lands though a run's first commit wrote its lease since (`Plant::SliceIgnoresNewLeases`),
/// and a commit that looks again for what its roots reuse only when a root of its view is gone,
/// not re-keyed (`Plant::RekeyedRootIgnored`), each leave an unexpired root naming a record
/// that does not read; a commit that names its carried pointer row as the newest
/// (`Plant::CarriedPointerNewest`) leaves a pointer reading an older value than the newest
/// landed pointing. Each race is rare in a history, so each control searches
/// [`CONTROL_SEEDS`] and stops at the first seed that catches it (that seed replays it).
/// Prints `cleanup beside gc, planted X: caught at seed S (U unreadable, R roots dropped as
/// broken)` for each. (An aborted slice's copy removed at once is caught at
/// [`COPY_RACE_SEEDS`].)
#[test]
fn the_oracle_catches_slices_under_new_roots_or_leases_a_rekeyed_root_ignored_and_a_newest_carried_pointer_beside_blaze_gc() {
    let mut uncaught = Vec::new_in(Global);
    for plant in [Plant::SliceIgnoresNewRoots, Plant::SliceIgnoresNewLeases, Plant::RekeyedRootIgnored, Plant::CarriedPointerNewest] {
        let caught = CONTROL_SEEDS.map(|seed| (seed, history(seed, plant, 300, 4, Some(64), &test_root()))).find(|(_, out)| !out.problems.is_empty() || out.unrooted > 0);
        match caught {
            Some((seed, out)) => println!(
                "cleanup beside gc, planted {plant:?}: caught at seed {seed} ({} unreadable, {} roots dropped as broken)",
                out.problems.len(),
                out.unrooted
            ),
            None => uncaught.push(plant),
        }
    }
    assert!(uncaught.is_empty(), "planted beside gc and unseen in seeds {CONTROL_SEEDS:?}: {uncaught:?}");
}

/// The seeds a control searches for the first history that shows its planted bug: wider than
/// [`GC_SEEDS`], as a planted race lands in few histories.
const CONTROL_SEEDS: core::ops::Range<u64> = 6..70;

/// Histories beside `blaze gc` in which a slice aborts after another process's slice over the
/// same segments wrote the same copy under the same name, and that process names it after the
/// aborted one's unlock: found by searching seeds 70..470 under `Plant::AbortedCopyRemoved`
/// (the first three it caught), each replayed here. The race needs two processes' plans to
/// agree byte for byte and their flips to fall either side of the abort, so it lands in few
/// histories (seed 8 of an earlier version of this history found it first).
const COPY_RACE_SEEDS: [u64; 3] = [118, 300, 410];

/// The invariant: a slice that aborts never removes its copy, whose name is its bytes': another
/// process may have written the same bytes under it and name them after this one's unlock. Its
/// copy is retired under the lock (unlinked a grace period on, once no generation names it) or
/// left for a later listing, so every record a root names reads back. The control: a slice
/// that removes its aborted copy at once (`Plant::AbortedCopyRemoved`) unlinks the segment the
/// other process named, and the next open finds it gone ("is 0 bytes ... changed outside
/// blaze"). Prints `cleanup, aborted copy kept (seed S): every rooted record read back; planted
/// AbortedCopyRemoved: caught (...)` for each of [`COPY_RACE_SEEDS`].
#[test]
fn an_aborted_slice_keeps_the_copy_another_slice_named_and_its_removal_is_caught() {
    for seed in COPY_RACE_SEEDS {
        let healthy = history(seed, Plant::None, 300, 4, Some(64), &test_root());
        assert!(healthy.errors.is_empty(), "seed {seed}: {:?}", healthy.errors);
        assert!(healthy.problems.is_empty(), "seed {seed}: {:?}", healthy.problems);
        let planted = history(seed, Plant::AbortedCopyRemoved, 300, 4, Some(64), &test_root());
        assert!(!planted.problems.is_empty(), "seed {seed}: the planted slice that removes its aborted copy went unseen");
        println!(
            "cleanup, aborted copy kept (seed {seed}): every rooted record read back; planted AbortedCopyRemoved: caught ({})",
            planted.problems[0]
        );
    }
}

/// What [`broken_then`] showed: after the broken phase, what did not read back and the errors;
/// after the phase under test, the same, and the roots its flips dropped as broken.
struct Healed {
    broken_unreadable: usize,
    unreadable: Vec<String>,
    errors: Vec<String>,
    unrooted: u32,
}

/// Sixty waves of four commands as beside `blaze gc` ([`Checkouts::commands`]) and `blaze gc`
/// under `Plant::BreaksRootsUnhealed` (slices that land under roots and leases set since their
/// plan, and nothing dropping a root found broken), which leaves roots naming records no
/// segment holds; then sixty more under `then`, checked after.
fn broken_then(seed: u64, then: Plant, root: &Frame) -> Healed {
    let mut w = World::new(seed, Plant::BreaksRootsUnhealed, root);
    let mut rng = Rng(seed);
    let mut checkouts = Checkouts::new();
    let mut broken_unreadable = 0;
    for phase in 0..2 {
        if phase == 1 {
            broken_unreadable = unreadable(&mut w).len();
            w.plant = then;
            w.errors.clear();
            w.unrooted = 0;
        }
        for _ in 0..60 {
            let mut jobs = checkouts.commands(&mut rng, 4, true);
            jobs.push(Job::Gc { slices: 64 });
            wave(&mut w, jobs, None);
            w.sim.advance(MINUTE);
        }
    }
    let unreadable = unreadable(&mut w);
    Healed { broken_unreadable, unreadable, errors: w.errors, unrooted: w.unrooted }
}

/// The invariant: a store left with roots that name records no segment holds (by the bugs the
/// controls above plant) is not stuck: the next healthy processes' reach walks find each such
/// root and their flips drop it, so no command or cleanup stops on it, and afterwards every
/// unexpired root names only what reads back. The control: a store that stops on such a root
/// (`Plant::HoledRootStops`, as before) keeps it. Prints `cleanup, broken roots healed (seed
/// S): U unreadable after the broken phase, R roots dropped, 0 unreadable after`, then
/// `cleanup, planted HoledRootStops: caught (...)`.
#[test]
fn roots_left_naming_swept_records_are_dropped_so_nothing_stops_on_them() {
    let (mut reached, mut dropped) = (false, 0);
    for seed in GC_SEEDS {
        let root = test_root();
        let out = broken_then(seed, Plant::None, &root);
        if out.broken_unreadable == 0 {
            continue;
        }
        reached = true;
        assert!(out.errors.is_empty(), "seed {seed}: a healthy process failed on the broken store: {:?}", out.errors);
        assert!(out.unreadable.is_empty(), "seed {seed}: roots still name absent records: {:?}", out.unreadable);
        // A broken root is either dropped by a flip or set anew (its checkout's next command
        // roots records it puts again) before any walk finds it: either way none is left.
        dropped += out.unrooted;
        println!(
            "cleanup, broken roots healed (seed {seed}): {} unreadable after the broken phase, {} roots dropped, 0 unreadable after",
            out.broken_unreadable, out.unrooted
        );
    }
    assert!(reached, "no seed left a broken root: the planted phase did not break anything");
    assert!(dropped > 0, "no broken root was dropped in any seed: the drop was not reached");
    let caught = CONTROL_SEEDS
        .map(|seed| (seed, broken_then(seed, Plant::HoledRootStops, &test_root())))
        .find(|(_, out)| out.broken_unreadable > 0 && (!out.unreadable.is_empty() || !out.errors.is_empty()));
    let Some((seed, out)) = caught else {
        panic!("the planted store that stops on a broken root went unseen in seeds {CONTROL_SEEDS:?}");
    };
    println!(
        "cleanup, planted HoledRootStops: caught at seed {seed} ({} unreadable, {} errors)",
        out.unreadable.len(),
        out.errors.len()
    );
}

/// Twelve commands of two checkouts that each change half their records, then a wave of two
/// folding commands cut at completion `at` (`None`: not cut).
fn cut_history(plant: Plant, at: Option<u64>, power: bool, root: &Frame) -> (Vec<String>, bool) {
    let mut w = World::new(17, plant, root);
    let mut rng = Rng(17);
    let mut versions = [[0u32; SLOTS as usize]; 2];
    let jobs_of = |rng: &mut Rng, versions: &mut [[u32; SLOTS as usize]; 2], fold: bool| -> Vec<Job> {
        let mut jobs = Vec::new_in(Global);
        for c in 0..2u64 {
            for slot in 0..SLOTS as usize {
                if rng.below(2) == 0 {
                    versions[c as usize][slot] += 1;
                }
            }
            let records = (0..SLOTS).map(|slot| record(c, slot, versions[c as usize][slot as usize])).collect();
            jobs.push(Job::Answer { root: format!("checkout-{c}"), records, life_ns: ROOT_LIFE_NS, fold });
        }
        jobs
    };
    for _ in 0..6 {
        let jobs = jobs_of(&mut rng, &mut versions, false);
        wave(&mut w, jobs, None);
        w.sim.advance(MINUTE);
    }
    let jobs = jobs_of(&mut rng, &mut versions, true);
    let at = at.map(|it| w.seen + it);
    let cut = wave(&mut w, jobs, at);
    drain(&mut w.sim);
    if power {
        w.sim.crash();
        w.boot += 1;
    } else {
        w.sim.processes_died();
    }
    let mut problems = unreadable(&mut w);
    problems.extend(w.errors.iter().cloned());
    (problems, cut)
}

/// Every cut of a wave whose commands fold slices: the processes dying alone, and a power cut.
/// How many recoveries broke the oracle, of how many cuts. Each cut is a run of its own, its
/// processes' stores in a frame of that run, given back before the next.
fn torn(plant: Plant) -> (u32, u32) {
    let (mut bad, mut cuts) = (0, 0);
    for power in [false, true] {
        for at in 0..2_000u64 {
            let root = test_root();
            let (problems, cut) = cut_history(plant, Some(at), power, &root);
            if !problems.is_empty() {
                bad += 1;
            }
            cuts += 1;
            if !cut {
                break;
            }
        }
    }
    (bad, cuts)
}

/// Prints `cleanup: N cuts of a folding wave (process death and power cut); every rooted record
/// read back`, then `cleanup, planted UnlinkEarly: caught (N recoveries ...)`.
#[test]
fn every_cut_of_a_folded_slice_keeps_what_roots_reach_and_an_early_unlink_is_caught() {
    let root = test_root();
    let (problems, _) = cut_history(Plant::None, None, false, &root);
    assert!(problems.is_empty(), "the uncut history: {problems:?}");
    let (bad, cuts) = torn(Plant::None);
    assert_eq!(bad, 0, "a recovery after a cut lost a record an unexpired root names");
    assert!(cuts > 20, "the wave was cut at too few points ({cuts})");
    println!("cleanup: {cuts} cuts of a folding wave (process death and power cut); every rooted record read back");
    let (bad, _) = torn(Plant::UnlinkEarly);
    assert!(bad > 0, "the planted unlink before the flip went unseen");
    println!("cleanup, planted UnlinkEarly: caught ({bad} recoveries lost a rooted record)");
}
