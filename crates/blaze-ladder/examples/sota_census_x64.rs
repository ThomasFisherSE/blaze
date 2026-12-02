//! THE x86-64 SOTA TIER'S CENSUS of one program, without placing or running any code: every
//! body the program's `main` reaches, built to LIR exactly as `blaze run`'s record walk builds it
//! for x86-64 Linux (run.rs `census_records_new`, the record walk over the survey front, so a
//! fn the front end leaves out or an instance refused is listed and the walk goes on; over
//! code_records.rs `RecordRun::census`), then
//! handed to the x86-64 Reference emitter (`blaze_emit::emit_record_measured`) and to the x86-64
//! Sota tier alone (`blaze_emit::emit_sota_x64_record`) at both of its profiles: `fast` (the
//! JIT's first code, `emit_sota_record_measured`) and `hot` (release export's, the mid-end run).
//!
//! `cargo run --release -p blaze-ladder --example sota_census_x64 -- <program folder> <package> <edition> <shelf>`
//!
//! - `<program folder>`: holds `src/main.rs` (every `src/*.rs` is read);
//! - `<package>`, `<edition>`: as its `Cargo.toml` writes them;
//! - `<shelf>`: the toolchain's shelf (`<HOME>/.blaze/v2/toolchain`), or `-` for none.
//!
//! What it prints (sorted; the times are this run's):
//!
//! 1. `TOTALS`: bodies reached and built; per tier and profile, emitted and refused;
//! 2. per Sota profile, `REFUSALS`: each reason exactly as the tier names it (the refused LIR op
//!    or the form), the bodies whose LAST form's refusal it is (`emit_sota_x64_record` tries
//!    each form in turn), three example functions;
//! 3. `CODE`: instruction bytes of each tier over the bodies all of them emitted;
//! 4. `TIME`: nanoseconds of emission per body, per tier and profile, over those bodies (this
//!    process's monotonic clock; a JIT's compile latency is the fast profile's).
//!
//! A tier that panics on a body counts it under `panic: <message>` (rule 20). A walk that stops
//! prints `WALK STOPPED: <error>` after the tables and exits 1. A failure of the census itself
//! exits 2, named.

#![feature(allocator_api)]

use std::alloc::Global;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

use blaze_code::record::Symbol;
use blaze_emit::{Isa, Machine, Os, RecordEmitError, RoutinePlaces, SotaRecordAbiOpts, emit_record_measured, emit_sota_x64_record};
use blaze_ladder::code_records::{Builder, Callee, InstanceNames, LirSeen, MemoryStore, RecordRun, SeenInstance, Settings};
use blaze_ladder::refusal::SourceFile;
use blaze_ladder::run::{NewFront, RunError, SurveyCounts, census_records_new};
use blaze_lir::VerifiedFunc;
use blaze_tier::TierError;

/// Why the census itself stopped (exit 2).
enum CensusError {
    Usage,
    /// A source file or the folder did not read.
    Read { path: String, error: std::io::Error },
}

impl fmt::Display for CensusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CensusError::Usage => f.write_str("usage: sota_census_x64 <program folder> <package> <edition> <shelf or ->"),
            CensusError::Read { path, error } => write!(f, "{path}: {error}"),
        }
    }
}

/// A function reference of a body, owned.
enum Owned {
    Symbol(Symbol),
    C(Box<str>),
}

/// One body the walk built, kept for the census.
struct Body {
    function: Box<str>,
    /// The walk's function with the walk's proof (D163): copied, not checked again.
    func: VerifiedFunc<Global>,
    funcs: Vec<Owned, Global>,
    statics: Vec<blaze_typeck::ItemKey, Global>,
    vtables: Vec<Symbol, Global>,
    tls: Vec<blaze_typeck::ItemKey, Global>,
}

impl Body {
    /// Its function references as [`InstanceNames`] borrows them.
    fn callees(&self) -> Vec<Callee<'_>, Global> {
        let mut out = Vec::with_capacity_in(self.funcs.len(), Global);
        out.extend(self.funcs.iter().map(|c| match c {
            Owned::Symbol(s) => Callee::Symbol(*s),
            Owned::C(name) => Callee::C(name),
        }));
        out
    }
}

/// The census's [`LirSeen`]: every body, in the walk's order.
struct Collect {
    bodies: Vec<Body, Global>,
}

impl LirSeen for Collect {
    fn seen(&mut self, instance: SeenInstance<'_>) {
        let SeenInstance { function, func, names, .. } = instance;
        let mut funcs = Vec::with_capacity_in(names.funcs.len(), Global);
        funcs.extend(names.funcs.iter().map(|c| match *c {
            Callee::Symbol(s) => Owned::Symbol(s),
            Callee::C(name) => Owned::C(Box::from(name)),
        }));
        let mut statics = Vec::with_capacity_in(names.statics.len(), Global);
        statics.extend_from_slice(names.statics);
        let mut vtables = Vec::with_capacity_in(names.vtables.len(), Global);
        vtables.extend_from_slice(names.vtables);
        let mut tls = Vec::with_capacity_in(names.tls.len(), Global);
        tls.extend_from_slice(names.tls);
        self.bodies.push(Body { function: Box::from(function), func: func.to_verified_in(Global), funcs, statics, vtables, tls });
    }
}

/// One class of a table: the bodies it is the refusal of, and their functions by name.
#[derive(Default)]
struct Class {
    bodies: usize,
    examples: BTreeSet<Box<str>>,
}

#[derive(Default)]
struct Classes(BTreeMap<String, Class>);

impl Classes {
    fn add(&mut self, class: String, function: &str) {
        let c = self.0.entry(class).or_default();
        c.bodies += 1;
        c.examples.insert(Box::from(function));
    }

    fn total(&self) -> usize {
        self.0.values().map(|c| c.bodies).sum()
    }

    /// Most bodies first, then by name.
    fn print(&self, out: &mut String, title: &str) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "{title}: {} bodies in {} classes", self.total(), self.0.len());
        let mut rows: Vec<(&String, &Class), Global> = Vec::with_capacity_in(self.0.len(), Global);
        rows.extend(self.0.iter());
        rows.sort_by(|a, b| b.1.bodies.cmp(&a.1.bodies).then(a.0.cmp(b.0)));
        let _ = writeln!(out, "| reason | bodies | examples |");
        let _ = writeln!(out, "|---|---|---|");
        for (class, c) in rows {
            let examples: Vec<&str> = c.examples.iter().take(3).map(|e| &**e).collect();
            let _ = writeln!(out, "| {class} | {} | {} |", c.bodies, examples.join("; "));
        }
        let _ = writeln!(out);
    }
}

/// `text` with every run of decimal digits written `N`, so a class holds no instance's number.
fn numbers_out(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_digits = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            if !in_digits {
                out.push('N');
            }
            in_digits = true;
        } else {
            out.push(ch);
            in_digits = false;
        }
    }
    out
}

/// A record emitter's refusal as its class: a tier's reason exactly as it names it, without
/// the instruction number.
fn class(error: &RecordEmitError) -> String {
    match *error {
        RecordEmitError::Refused { refusal: TierError::Refused { what, .. }, .. } => what.to_string(),
        RecordEmitError::Refused { refusal: TierError::NoName { of, .. }, .. } | RecordEmitError::NoSymbol { of } => {
            let shown = format!("{of:?}");
            format!("no name for a reference of kind {}", &shown[..shown.find(['(', ' ', '{']).unwrap_or(shown.len())])
        }
        _ => numbers_out(&error.to_string()),
    }
}

/// A panic's message, as its class.
fn panic_class(payload: &(dyn std::any::Any + Send)) -> String {
    let said = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned());
    format!("panic: {}", numbers_out(said.as_deref().unwrap_or("(no message)")))
}

/// One emitter's results over every body: per body, its instruction bytes and nanoseconds, or
/// its refusal's class.
struct Column {
    name: &'static str,
    made: Vec<Option<(u64, u64)>, Global>,
    refused: Classes,
}

impl Column {
    fn emitted(&self) -> usize {
        self.made.iter().filter(|m| m.is_some()).count()
    }
}

fn census(heap: &'static blaze_own::Heap) -> Result<i32, CensusError> {
    let args: Vec<String> = std::env::args().collect();
    let [_, folder, package, edition, shelf] = args.as_slice() else {
        return Err(CensusError::Usage);
    };
    let alloc = heap.alloc();
    let read = |path: &std::path::Path, error| CensusError::Read { path: path.display().to_string(), error };
    let src = std::path::Path::new(folder).join("src");
    let mut sources: Vec<(String, String), Global> = Vec::new_in(Global);
    for entry in std::fs::read_dir(&src).map_err(|e| read(src.as_path(), e))? {
        let path = entry.map_err(|e| read(src.as_path(), e))?.path();
        if path.extension().is_some_and(|x| x == "rs") {
            let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
            let text = std::fs::read_to_string(&path).map_err(|e| read(path.as_path(), e))?;
            sources.push((format!("src/{name}"), text));
        }
    }
    sources.sort();
    let files: Vec<SourceFile<'_>> = sources.iter().map(|(path, text)| SourceFile { path, text }).collect();
    let shelf = (shelf != "-").then_some(shelf.as_str());
    // `blaze run`'s walk for x86-64 Linux: the dev profile's overflow checks, the unwind
    // strategy, the pinned toolchain.
    let overflow = blaze_build::OverflowChecks::On;
    let new = NewFront { package, edition, shelf, overflow };
    let isa = Isa { arch: blaze_emit::Arch::X86_64, lse: false, os: Os::Linux };
    let builder = Builder {
        isa,
        tier: blaze_ladder::code_records::TierName::Reference,
        settings: Settings::baseline(overflow, blaze_build::Panic::Unwind),
        toolchain: blaze_toolchain::PINNED,
        producer: blaze_ids::producer::Producers::for_tests(b"sota census x64").get::<blaze_ids::producer::CodeBuilder>(),
        edition: edition::PackageEdition::of_manifest(edition).expect("the package's edition is one blaze knows"),
    };
    let mut store = MemoryStore::new_in(alloc);
    let mut collect = Collect { bodies: Vec::new_in(Global) };
    // The survey walk: a reached fn the front end does not check is left out and each refused
    // instance filed by class, the walk going on (a run builds a body when it is called, so it
    // never meets most of them).
    let mut left_out = Vec::new_in(Global);
    let mut walk_refused: Vec<(Box<str>, Box<str>), Global> = Vec::new_in(Global);
    let (walked, reached) = {
        let mut run = RecordRun::census(&mut store, builder, &mut collect).expect("the builder names the emitting tier");
        let walked: Result<SurveyCounts, RunError> = census_records_new(&files, "src/main.rs", new, &mut run, &mut left_out, &mut walk_refused, alloc);
        (walked, run.met.len())
    };
    let mut walk_classes = Classes::default();
    for (function, why) in left_out.iter() {
        walk_classes.add(format!("left out: {}", why.group()), function);
    }
    for (function, class) in walk_refused.iter() {
        walk_classes.add(format!("refused: {class}"), function);
    }
    let bodies = collect.bodies;
    // From here a tier's panic is one body's class (rule 20), not a message per body.
    std::panic::set_hook(Box::new(|_| {}));
    // The base x86-64 machine (SSE2, no feature bit): what the JIT and the export emit for
    // (code_records.rs `export_machine`, sota/mod.rs `emit_sota_record_measured`).
    let machine = Machine { arch: blaze_emit::Arch::X86_64, os: blaze_tier::Os::Linux, features: 0 };
    let mut columns = [
        Column { name: "reference", made: Vec::new_in(Global), refused: Classes::default() },
        Column { name: "sota fast", made: Vec::new_in(Global), refused: Classes::default() },
        Column { name: "sota hot", made: Vec::new_in(Global), refused: Classes::default() },
    ];
    for body in bodies.iter() {
        let callees = body.callees();
        let names = InstanceNames { funcs: &callees, statics: &body.statics, c_statics: &[], vtables: &body.vtables, tls: &body.tls };
        for (k, column) in columns.iter_mut().enumerate() {
            let from = Instant::now();
            let made = catch_unwind(AssertUnwindSafe(|| match k {
                0 => emit_record_measured(body.func.verified(), &names, &RoutinePlaces::NONE, isa, &[], alloc).map(|(_, insts, _)| u64::from(insts)),
                1 => emit_sota_x64_record(body.func.verified(), &names, &RoutinePlaces::NONE, SotaRecordAbiOpts::for_machine_fast(machine), &[], alloc)
                    .map(|(_, insts, _, _)| u64::from(insts)),
                _ => emit_sota_x64_record(body.func.verified(), &names, &RoutinePlaces::NONE, SotaRecordAbiOpts::for_machine(machine), &[], alloc)
                    .map(|(_, insts, _, _)| u64::from(insts)),
            }));
            let ns = from.elapsed().as_nanos() as u64;
            match made {
                Ok(Ok(insts)) => column.made.push(Some((insts, ns))),
                Ok(Err(error)) => {
                    column.refused.add(class(&error), &body.function);
                    column.made.push(None);
                }
                Err(payload) => {
                    column.refused.add(panic_class(&*payload), &body.function);
                    column.made.push(None);
                }
            }
        }
    }
    let mut out = String::new();
    {
        use std::fmt::Write as _;
        let _ = writeln!(out, "# x86-64 Sota census: {package} ({edition}), base x86-64 Linux (SSE2)\n");
        let _ = write!(out, "TOTALS: reached {reached}; LIR built {}", bodies.len());
        for c in columns.iter() {
            let _ = write!(out, "; {} emitted {}, refused {}", c.name, c.emitted(), c.refused.total());
        }
        let _ = writeln!(out, "\n");
        walk_classes.print(&mut out, "THE WALK'S LEFT OUT AND REFUSED (never built, so in no column)");
        for c in columns.iter() {
            c.refused.print(&mut out, &format!("{} REFUSALS", c.name.to_uppercase()));
        }
        // Over the bodies every column emitted: bytes and time.
        let all: Vec<usize> = (0..bodies.len()).filter(|&i| columns.iter().all(|c| c.made[i].is_some())).collect();
        let _ = writeln!(out, "CODE AND TIME over the {} bodies every column emitted:", all.len());
        let _ = writeln!(out, "| column | instruction bytes | emit ns total | emit ns per body (mean) | emit ns per body (max) |");
        let _ = writeln!(out, "|---|---|---|---|---|");
        for c in columns.iter() {
            let bytes: u64 = all.iter().map(|&i| c.made[i].map_or(0, |m| m.0)).sum();
            let ns: u64 = all.iter().map(|&i| c.made[i].map_or(0, |m| m.1)).sum();
            let most: u64 = all.iter().map(|&i| c.made[i].map_or(0, |m| m.1)).max().unwrap_or(0);
            let mean = if all.is_empty() { 0 } else { ns / all.len() as u64 };
            let _ = writeln!(out, "| {} | {bytes} | {ns} | {mean} | {most} |", c.name);
        }
        let _ = writeln!(out);
        // The slowest bodies of each column (a slow one is traced before anything else).
        for c in columns.iter() {
            let mut slow: Vec<(u64, usize)> = all.iter().filter_map(|&i| c.made[i].map(|m| (m.1, i))).collect();
            slow.sort_unstable_by(|a, b| b.cmp(a));
            let named: Vec<String> = slow.iter().take(3).map(|&(ns, i)| format!("{} ({} ns, {} LIR insts)", bodies[i].function, ns, bodies[i].func.verified().view().len())).collect();
            let _ = writeln!(out, "SLOWEST {}: {}", c.name, named.join("; "));
        }
        let _ = writeln!(out);
    }
    let code = match walked {
        Ok(_) => 0,
        Err(error) => {
            use std::fmt::Write as _;
            let _ = writeln!(out, "WALK STOPPED: {error}");
            1
        }
    };
    print!("{out}");
    Ok(code)
}

fn main() {
    // The program's top: the process's heap, handed down.
    let heap = blaze_own::Heap::process();
    match census(heap) {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("sota_census_x64: {error}");
            std::process::exit(2);
        }
    }
}
