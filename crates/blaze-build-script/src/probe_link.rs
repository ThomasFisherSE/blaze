//! A build script's link probe, decided (rule 1: never by running rustc or a linker): a
//! try-compile whose output is linked, so whether it succeeds is the compile's verdict and then
//! the link's. Scripts ask it to learn whether a system library defines a name: libudev-sys
//! 0.1.4's `check_func` writes `extern "C" { fn udev_hwdb_new(); } fn main() { unsafe {
//! udev_hwdb_new(); } }` to `OUT_DIR` and runs `rustc <file> --out-dir <OUT_DIR> -l udev`,
//! reading only the exit status. Sans-IO: the probe's text in, the files a linker would read
//! through [`LinkFiles`], a verdict out.
//!
//! The probe shapes of a try-compile and who decides each (the class this module covers is the
//! last two rows; probe_ask.rs reads the line):
//!
//! | shape | decided by |
//! |---|---|
//! | `--version`, `-vV` | probe.rs: the pinned nightly's text |
//! | `--print ..` | refused by name (the target's rows are the toolchain record's) |
//! | a crate of inner attributes, not linked (autocfg's empty crate, `#![no_std]`, rustix's `#![feature]`) | probe_ask `decide`, from the text and the toolchain's listings |
//! | a crate with items, not linked (autocfg's expressions, thiserror's, anyhow's, proc-macro2's probes) | a pinned table row (pinned.rs), else refused naming its key |
//! | a linked `bin` of inner attributes and no `main` | probe_ask `decide`: E0601 |
//! | a linked `bin` of nullary foreign calls ([`foreign_calls`]), with `-l`/`-L` | the compile from the text, then [`link`] |
//! | anything else that links (parameters, `#[link]`, statics, `-C`, `-Z`) | refused by name ([`Open`]) |
//!
//! A C compiler's compile-and-link probe (`cc -o x x.c -lfoo`) is not a probe of this table: it
//! is a C request (c_tasks.rs), deferred in `check`.
//!
//! What the compile decides ([`foreign_calls`]): after the inner attributes probe_ask reads,
//! `extern "C"` (or `extern`, `extern "system"`; `unsafe extern` in every edition, bare `extern`
//! before 2024) blocks of nullary declarations `fn name();` (optionally `pub`, optionally `-> ()`),
//! and one `fn main() { .. }` whose statements are `unsafe { name(); .. }` blocks of calls to
//! declared names. Such a crate compiles; the names called are the program's undefined
//! references (a declared name never called is not referenced).
//!
//! What the link decides ([`link`]), as GNU ld and lld link an executable on Linux:
//! - `-l [KIND=]NAME` (rustc's `-l`; KIND `dylib`, the default, or `static`; a modifier or a
//!   `:rename` is [`Open::Library`]): each folder in turn is searched for `lib<NAME>.so` then
//!   `lib<NAME>.a` (`static`: `lib<NAME>.a` alone); a library found nowhere fails the link
//!   (`cannot find -l<NAME>`);
//! - the folders: each `-L [KIND=]PATH` (`native`, `all` or none; `crate` and `dependency`
//!   folders hold crates, which no foreign name is in), then the target's default folders as the
//!   pinned C toolchain's driver (clang's `Linux` toolchain) searches them: the GCC installation
//!   (the highest version under `/usr/lib/gcc/<triple>/` or `/usr/lib64/gcc/<triple>/` holding
//!   `crtbegin.o`), `/lib/<multiarch>`, `/lib64`, `/usr/lib/<multiarch>`, `/usr/lib64`, `/lib`,
//!   `/usr/lib` ([`default_folders`]);
//! - a file found that is an ELF file for another machine is skipped and the search goes on (ld's
//!   "skipping incompatible"); a file neither ELF nor an archive is a linker script
//!   (blaze-native `ld_script`), whose inputs are linked in its place (an absolute path as named,
//!   a bare file name searched for through the folders, `-l<name>` as a library);
//! - a name is defined by a shared library's default-version exports (blaze-native `elf_dyn`) or
//!   an archive's symbol index (`ar::symbol_index`); every called name must be defined by a
//!   library of the line: the probe's own, then std's for `*-linux-gnu` ([`STD_LIBRARIES`]); a
//!   name none defines fails the link (`undefined reference`). A shared library's `DT_NEEDED`
//!   libraries define nothing for the program (`--no-copy-dt-needed-entries`, both linkers'
//!   default), so they are not read.
//!
//! What it reads describes the machine whose folders [`LinkFiles`] serves, so its answer is
//! never the deterministic sandbox's: the runtime decides whether a probe may read them, and
//! refuses it by name otherwise. A probe that calls nothing and names no library links whatever
//! the folders hold, and is decided without a read.

#![blaze::sans_io]

use blaze_native::{ar, elf_dyn, ld_script};
use blaze_own::{AString, AVec, Alloc, String, Vec};

use crate::probe_ask::{Compile, skip_trivia};

/// The identity of what this module decides, held in probe_ask's `DECIDER`.
pub const DECIDER: &str = "blaze v2 link probe 1: nullary foreign calls; -l/-L over clang's Linux folders, GNU ld's search, std's libraries";

/// The libraries std links on `*-linux-gnu` without `crt-static`, after the program's own: the
/// libc crate std builds on (`src/unix/mod.rs`, linux and gnu: `util`, `rt`, `pthread`, `m`,
/// `dl`, `c`) and library/unwind (`gcc_s`).
pub const STD_LIBRARIES: [&str; 7] = ["util", "rt", "pthread", "m", "dl", "c", "gcc_s"];

/// The most foreign names a probe may call, and the most libraries it may name (rule 18).
pub const MOST_CALLS: usize = 64;
pub const MOST_LIBRARIES: usize = 16;
/// How deep linker scripts may name one another.
const MOST_SCRIPT_DEPTH: u32 = 4;

/// How a library is linked.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum LibraryKind {
    /// `dylib` (rustc's default): `lib<name>.so`, then `lib<name>.a`, in each folder.
    Dylib,
    /// `static`: `lib<name>.a` alone.
    Static,
}

impl LibraryKind {
    pub fn word(self) -> &'static str {
        match self {
            LibraryKind::Dylib => "dylib",
            LibraryKind::Static => "static",
        }
    }
}

/// One `-l`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Library<'s> {
    pub kind: LibraryKind,
    pub name: &'s str,
}

/// A link probe's question, besides the compile: the libraries and folders its line names, and
/// the foreign names its program calls.
#[derive(Debug)]
pub struct LinkProbe<'a, 's> {
    /// Each `-l`, in order.
    pub libraries: AVec<'a, Library<'s>>,
    /// Each `-L` folder a linker searches, in order.
    pub folders: AVec<'a, &'s str>,
    /// The names the program calls, sorted, each once.
    pub calls: AVec<'a, &'s str>,
}

/// Why a probe that links is not one this module decides (refused by name, never guessed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Open {
    /// The snippet is not the foreign-call crate (module docs) at this byte.
    Snippet { at: usize },
    /// A bare `extern` block under edition 2024, where it must be `unsafe extern`: rustc's
    /// error, not modeled.
    Edition2024 { at: usize },
    /// More than [`MOST_CALLS`] names, or [`MOST_LIBRARIES`] libraries.
    TooMany,
    /// A `-l` whose kind is not `dylib` or `static`, or that has a modifier or a rename.
    Library,
    /// A `-L` that is not an absolute folder of kind `native`, `all` or none.
    Folder,
}

impl core::fmt::Display for Open {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Open::Snippet { at } => write!(f, "a linked probe whose snippet is not nullary `extern \"C\"` declarations called from `fn main` (byte {at})"),
            Open::Edition2024 { at } => write!(f, "a bare `extern` block under edition 2024 (byte {at})"),
            Open::TooMany => write!(f, "a link probe calling more than {MOST_CALLS} names or naming more than {MOST_LIBRARIES} libraries"),
            Open::Library => f.write_str("a `-l` other than `[dylib=|static=]<name>`"),
            Open::Folder => f.write_str("a `-L` other than an absolute `[native=|all=]<folder>`"),
        }
    }
}

/// The crate types whose output a linker makes.
const LINKED: &[&str] = &["bin", "cdylib", "dylib", "proc-macro"];

/// Whether a try-compile's output is linked: the `link` output (no `--emit`, or `link`) of a
/// crate type a linker makes (none given is `bin`).
pub fn links(compile: &Compile<'_, '_>) -> bool {
    let types: &[&str] = if compile.crate_types.is_empty() { &["bin"] } else { &compile.crate_types };
    compile.emits.has("link") && types.iter().any(|kind| LINKED.contains(kind))
}

/// Names, at most [`MOST_CALLS`], held without an allocator.
#[derive(Clone, Copy)]
pub struct Names<'t> {
    names: [&'t str; MOST_CALLS],
    count: usize,
}

impl<'t> Names<'t> {
    const NONE: Names<'static> = Names { names: [""; MOST_CALLS], count: 0 };

    pub fn as_slice(&self) -> &[&'t str] {
        &self.names[..self.count]
    }

    fn contains(&self, name: &str) -> bool {
        self.as_slice().contains(&name)
    }

    fn push(&mut self, name: &'t str) -> Result<(), Open> {
        let slot = self.names.get_mut(self.count).ok_or(Open::TooMany)?;
        *slot = name;
        self.count += 1;
        Ok(())
    }
}

/// The names a probe's snippet calls, its inner attributes read first as probe_ask reads them:
/// what [`question`] takes, for a probe probe_ask answered [`crate::probe_ask::Verdict::Links`].
pub fn calls_of<'t>(compile: &Compile<'_, '_>, snippet: &'t [u8]) -> Result<Names<'t>, Open> {
    let text = core::str::from_utf8(snippet).map_err(|_| Open::Snippet { at: 0 })?;
    let (_, from) = crate::probe_ask::inner_prefix(text).map_err(|_| Open::Snippet { at: 0 })?;
    foreign_calls(text, from, compile.edition)
}

/// The foreign-call crate (module docs) read from byte `from` of `text`, where its inner
/// attributes end: the names its `main` calls, sorted, each once. `edition` is the line's.
pub fn foreign_calls<'t>(text: &'t str, from: usize, edition: Option<&str>) -> Result<Names<'t>, Open> {
    let mut p = Parser { text, at: from };
    let mut declared = Names::NONE;
    let mut calls = Names::NONE;
    let mut main = false;
    loop {
        p.trivia()?;
        if p.at == text.len() {
            break;
        }
        let start = p.at;
        let unsafe_block = p.word("unsafe");
        if p.word("extern") {
            if !unsafe_block && edition == Some("2024") {
                return Err(Open::Edition2024 { at: start });
            }
            p.trivia()?;
            if let Some(abi) = p.string()? {
                if !matches!(abi, "C" | "system") {
                    return Err(Open::Snippet { at: start });
                }
            }
            p.punct("{")?;
            loop {
                p.trivia()?;
                if p.take("}") {
                    break;
                }
                p.word("pub");
                p.keyword("fn")?;
                let name = p.ident()?;
                p.punct("(")?;
                p.punct(")")?;
                p.unit_return()?;
                p.punct(";")?;
                if name == "main" || declared.contains(name) {
                    return Err(Open::Snippet { at: p.at });
                }
                declared.push(name)?;
            }
            continue;
        }
        if unsafe_block {
            return Err(Open::Snippet { at: start });
        }
        p.keyword("fn")?;
        if main || p.ident()? != "main" {
            return Err(Open::Snippet { at: start });
        }
        main = true;
        p.punct("(")?;
        p.punct(")")?;
        p.unit_return()?;
        p.punct("{")?;
        loop {
            p.trivia()?;
            if p.take("}") {
                break;
            }
            // A call outside `unsafe` is rustc's E0133, not modeled.
            p.keyword("unsafe")?;
            p.punct("{")?;
            loop {
                p.trivia()?;
                if p.take("}") {
                    break;
                }
                let at = p.at;
                let name = p.ident()?;
                p.punct("(")?;
                p.punct(")")?;
                p.trivia()?;
                if !p.take(";") && !p.text[p.at..].starts_with('}') {
                    return Err(Open::Snippet { at: p.at });
                }
                if !declared.contains(name) {
                    return Err(Open::Snippet { at });
                }
                if !calls.contains(name) {
                    calls.push(name)?;
                }
            }
        }
    }
    if !main {
        return Err(Open::Snippet { at: text.len() });
    }
    calls.names[..calls.count].sort_unstable();
    Ok(calls)
}

/// The words of a Rust keyword list a name may not be (strict keywords of every edition).
const KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
    "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while",
];

/// A reader of the foreign-call crate's few tokens over whitespace and comments.
struct Parser<'t> {
    text: &'t str,
    at: usize,
}

impl<'t> Parser<'t> {
    fn trivia(&mut self) -> Result<(), Open> {
        self.at = skip_trivia(self.text.as_bytes(), self.at).map_err(|_| Open::Snippet { at: self.at })?;
        Ok(())
    }

    /// The identifier at the cursor, after trivia, without taking it.
    fn peek_ident(&mut self) -> Result<Option<&'t str>, Open> {
        self.trivia()?;
        let bytes = self.text.as_bytes();
        let mut end = self.at;
        while end < bytes.len() && (bytes[end] == b'_' || bytes[end].is_ascii_alphanumeric()) {
            end += 1;
        }
        let word = &self.text[self.at..end];
        Ok((!word.is_empty() && !word.as_bytes()[0].is_ascii_digit()).then_some(word))
    }

    /// Takes the word `word` when it is next.
    fn word(&mut self, word: &str) -> bool {
        match self.peek_ident() {
            Ok(Some(next)) if next == word => {
                self.at += word.len();
                true
            }
            _ => false,
        }
    }

    fn keyword(&mut self, word: &str) -> Result<(), Open> {
        if self.word(word) { Ok(()) } else { Err(Open::Snippet { at: self.at }) }
    }

    /// A name: an identifier that is no keyword (a raw identifier is not read).
    fn ident(&mut self) -> Result<&'t str, Open> {
        let Some(name) = self.peek_ident()? else { return Err(Open::Snippet { at: self.at }) };
        if KEYWORDS.contains(&name) || self.text[self.at + name.len()..].starts_with('#') {
            return Err(Open::Snippet { at: self.at });
        }
        self.at += name.len();
        Ok(name)
    }

    /// Takes `punct` when it is next (after trivia).
    fn take(&mut self, punct: &str) -> bool {
        if self.trivia().is_err() {
            return false;
        }
        if self.text[self.at..].starts_with(punct) {
            self.at += punct.len();
            true
        } else {
            false
        }
    }

    fn punct(&mut self, punct: &str) -> Result<(), Open> {
        if self.take(punct) { Ok(()) } else { Err(Open::Snippet { at: self.at }) }
    }

    /// An optional `-> ()`.
    fn unit_return(&mut self) -> Result<(), Open> {
        if self.take("->") {
            self.punct("(")?;
            self.punct(")")?;
        }
        Ok(())
    }

    /// A plain string literal (no escape) at the cursor, taken; `None` when none is there.
    fn string(&mut self) -> Result<Option<&'t str>, Open> {
        self.trivia()?;
        let rest = &self.text[self.at..];
        let Some(body) = rest.strip_prefix('"') else { return Ok(None) };
        let end = body.find(['"', '\\']).ok_or(Open::Snippet { at: self.at })?;
        if body.as_bytes()[end] == b'\\' {
            return Err(Open::Snippet { at: self.at });
        }
        self.at += end + 2;
        Ok(Some(&body[..end]))
    }
}

/// The link question of a linked try-compile whose program calls `calls` ([`foreign_calls`]):
/// its `-l` and `-L` read from the line.
pub fn question<'a, 's>(compile: &Compile<'_, 's>, calls: &Names<'s>, alloc: Alloc<'a>) -> Result<LinkProbe<'a, 's>, Open> {
    let mut libraries: AVec<'a, Library<'s>> = Vec::new_in(alloc);
    let mut folders: AVec<'a, &'s str> = Vec::new_in(alloc);
    let mut called: AVec<'a, &'s str> = Vec::new_in(alloc);
    called.extend_from_slice(calls.as_slice());
    let calls = called;
    for &(letter, value) in compile.flags.iter() {
        match letter {
            b'l' => {
                let (kind, name) = match value.split_once('=') {
                    Some(("dylib", name)) => (LibraryKind::Dylib, name),
                    Some(("static", name)) => (LibraryKind::Static, name),
                    Some(_) => return Err(Open::Library),
                    None => (LibraryKind::Dylib, value),
                };
                if name.is_empty() || name.contains([':', '/', '\n']) {
                    return Err(Open::Library);
                }
                if libraries.len() == MOST_LIBRARIES {
                    return Err(Open::TooMany);
                }
                libraries.push(Library { kind, name });
            }
            b'L' => {
                let folder = match value.split_once('=') {
                    Some(("native" | "all", folder)) => folder,
                    Some(("crate" | "dependency", _)) => continue,
                    Some(_) => return Err(Open::Folder),
                    None => value,
                };
                if !folder.starts_with('/') || folder.contains('\n') {
                    return Err(Open::Folder);
                }
                if folders.len() == MOST_LIBRARIES {
                    return Err(Open::TooMany);
                }
                folders.push(folder.trim_end_matches('/'));
            }
            _ => {}
        }
    }
    Ok(LinkProbe { libraries, folders, calls })
}

/// The files a link reads, served by the driver: the machine whose libraries answer.
pub trait LinkFiles {
    /// The bytes of the file at `path` (absolute, plain), `Ok(None)` when no file is there.
    fn read<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, AString<'a>>;
    /// The names in the folder at `path`, `Ok(None)` when no folder is there.
    fn list<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, AString<'a>>>, AString<'a>>;
}

/// Why a link fails, as the linker says it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Failure<'a> {
    /// `-l<name>` found in no folder, or a script's input not there.
    NotFound { what: AString<'a> },
    /// A called name no library of the line defines.
    Undefined { name: AString<'a> },
}

impl Failure<'_> {
    /// The failed link's words on rustc's stderr (its first error and the linker's note).
    pub fn stderr<'b>(&self, alloc: Alloc<'b>) -> AString<'b> {
        let mut out = String::from_str_in("error: linking with `cc` failed: exit status: 1\n  |\n  = note: ", alloc);
        match self {
            Failure::NotFound { what } => {
                out.push_str("ld: cannot find ");
                out.push_str(what);
                out.push_str(": No such file or directory\n");
            }
            Failure::Undefined { name } => {
                out.push_str("ld: undefined reference to `");
                out.push_str(name);
                out.push_str("'\n");
            }
        }
        out.push_str("\nerror: aborting due to 1 previous error\n");
        out
    }
}

/// Why a link cannot be decided (refused by name, never guessed).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Unknown<'a> {
    /// The target is not a `*-linux-gnu` target of a machine blaze reads.
    Target,
    /// The driver could not read a file or folder (not an absence).
    Fault(AString<'a>),
    /// A file found is neither a shared library, an archive nor a linker script this reads.
    Unreadable { path: AString<'a>, why: AString<'a> },
    /// An archive of members without a symbol index: GNU ld refuses it, lld reads its members.
    NoIndex { path: AString<'a> },
    /// One of std's libraries is found in no folder: the link line of every program is not
    /// known here.
    StdLibrary { name: &'static str },
    /// Linker scripts naming one another deeper than this reads.
    Depth { path: AString<'a> },
}

impl core::fmt::Display for Unknown<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Unknown::Target => f.write_str("a link probe for a target other than *-linux-gnu on x86_64 or aarch64"),
            Unknown::Fault(why) => write!(f, "reading a library: {why}"),
            Unknown::Unreadable { path, why } => write!(f, "{path}: {why}"),
            Unknown::NoIndex { path } => write!(f, "{path}: an archive without a symbol index (GNU ld refuses it; lld reads its members)"),
            Unknown::StdLibrary { name } => write!(f, "std's library `-l{name}` is in none of the folders searched"),
            Unknown::Depth { path } => write!(f, "{path}: linker scripts nested more than {MOST_SCRIPT_DEPTH} deep"),
        }
    }
}

/// The target's machine and multiarch folder name, for the `*-linux-gnu` targets read.
fn target_of(target: &str) -> Option<(u16, &'static str)> {
    if !target.ends_with("-linux-gnu") {
        return None;
    }
    match target.split('-').next()? {
        "x86_64" => Some((elf_dyn::EM_X86_64, "x86_64-linux-gnu")),
        "aarch64" => Some((elf_dyn::EM_AARCH64, "aarch64-linux-gnu")),
        _ => None,
    }
}

/// The GCC triples clang's driver looks for an installation under (`Gcc.cpp`, `X86_64Triples`
/// and `AArch64Triples`).
fn gcc_triples(machine: u16) -> &'static [&'static str] {
    match machine {
        elf_dyn::EM_X86_64 => &["x86_64-linux-gnu", "x86_64-unknown-linux-gnu", "x86_64-pc-linux-gnu", "x86_64-redhat-linux6E", "x86_64-redhat-linux", "x86_64-suse-linux", "x86_64-manbo-linux-gnu", "x86_64-slackware-linux", "x86_64-unknown-linux"],
        _ => &["aarch64-none-linux-gnu", "aarch64-linux-gnu", "aarch64-redhat-linux", "aarch64-suse-linux"],
    }
}

/// A GCC version folder's name as numbers (`15.3.0`, `16`); `None` when not one.
fn version(name: &str) -> Option<[u32; 4]> {
    let mut out = [0u32; 4];
    for (at, part) in name.split('.').enumerate() {
        *out.get_mut(at)? = part.parse().ok()?;
    }
    Some(out)
}

/// The target's default folders (module docs), each once, in order.
pub fn default_folders<'a>(target: &str, files: &mut dyn LinkFiles, alloc: Alloc<'a>) -> Result<AVec<'a, AString<'a>>, Unknown<'a>> {
    let (machine, multiarch) = target_of(target).ok_or(Unknown::Target)?;
    let mut folders: AVec<'a, AString<'a>> = Vec::new_in(alloc.clone());
    let mut best: Option<([u32; 4], AString<'a>)> = None;
    for root in ["/usr/lib/gcc", "/usr/lib64/gcc"] {
        for triple in gcc_triples(machine) {
            let base = blaze_own::format_in!(alloc.clone(), "{root}/{triple}");
            let Some(names) = files.list(&base, alloc.clone()).map_err(Unknown::Fault)? else { continue };
            for name in names.iter() {
                let Some(v) = version(name) else { continue };
                if best.as_ref().is_some_and(|(have, _)| *have >= v) {
                    continue;
                }
                let folder = blaze_own::format_in!(alloc.clone(), "{}/{}", base.as_str(), name.as_str());
                let crt = blaze_own::format_in!(alloc.clone(), "{}/crtbegin.o", folder.as_str());
                if files.read(&crt, alloc.clone()).map_err(Unknown::Fault)?.is_some() {
                    best = Some((v, folder));
                }
            }
        }
    }
    if let Some((_, gcc)) = best {
        folders.push(gcc);
    }
    for folder in [blaze_own::format_in!(alloc.clone(), "/lib/{multiarch}"), String::from_str_in("/lib64", alloc.clone()), blaze_own::format_in!(alloc.clone(), "/usr/lib/{multiarch}"), String::from_str_in("/usr/lib64", alloc.clone()), String::from_str_in("/lib", alloc.clone()), String::from_str_in("/usr/lib", alloc.clone())] {
        if !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    Ok(folders)
}

/// A link's verdict.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Linked<'a> {
    Yes,
    No(Failure<'a>),
}

/// One link in progress: the folders, and which called names a library of the line defines.
struct Line<'p, 'a, 's> {
    probe: &'p LinkProbe<'a, 's>,
    machine: u16,
    folders: AVec<'a, AString<'a>>,
    defined: AVec<'a, bool>,
    alloc: Alloc<'a>,
}

/// What a file, or a search for one, came to.
enum Loaded<'a> {
    /// Nothing there, or an ELF file for another machine (ld skips an incompatible one): the
    /// search goes on.
    Absent,
    /// Linked: its names marked.
    Linked,
    /// The link fails here (a linker script's input that is not there).
    Failed(Failure<'a>),
}

impl<'a> Line<'_, 'a, '_> {
    /// `-l<name>` of `kind`: the first fitting file of the first folder that has one; ld's
    /// "cannot find" when none does.
    fn library(&mut self, files: &mut dyn LinkFiles, kind: LibraryKind, name: &str, depth: u32) -> Result<Loaded<'a>, Unknown<'a>> {
        let alloc = self.alloc;
        let names = match kind {
            LibraryKind::Dylib => [Some(blaze_own::format_in!(alloc, "lib{name}.so")), Some(blaze_own::format_in!(alloc, "lib{name}.a"))],
            LibraryKind::Static => [Some(blaze_own::format_in!(alloc, "lib{name}.a")), None],
        };
        for at in 0..self.folders.len() {
            for file in names.iter().flatten() {
                let path = blaze_own::format_in!(alloc, "{}/{}", self.folders[at].as_str(), file.as_str());
                match self.load(files, &path, depth)? {
                    Loaded::Absent => {}
                    found => return Ok(found),
                }
            }
        }
        Ok(Loaded::Failed(Failure::NotFound { what: blaze_own::format_in!(alloc, "-l{name}") }))
    }

    /// A linker script's bare file name, searched for through the folders as named; ld's
    /// "cannot find" when no folder has it.
    fn file(&mut self, files: &mut dyn LinkFiles, name: &str, depth: u32) -> Result<Loaded<'a>, Unknown<'a>> {
        let alloc = self.alloc;
        for at in 0..self.folders.len() {
            let path = blaze_own::format_in!(alloc, "{}/{name}", self.folders[at].as_str());
            match self.load(files, &path, depth)? {
                Loaded::Absent => {}
                found => return Ok(found),
            }
        }
        Ok(Loaded::Failed(Failure::NotFound { what: String::from_str_in(name, alloc) }))
    }

    /// The file at `path` linked (module docs): a shared library's or an archive's names that
    /// the program calls are marked; a linker script's inputs are linked in its place.
    fn load(&mut self, files: &mut dyn LinkFiles, path: &str, depth: u32) -> Result<Loaded<'a>, Unknown<'a>> {
        let alloc = self.alloc;
        let Some(bytes) = files.read(path, alloc).map_err(Unknown::Fault)? else { return Ok(Loaded::Absent) };
        let unreadable = |why: core::fmt::Arguments<'_>| Unknown::Unreadable { path: String::from_str_in(path, alloc), why: blaze_own::format_in!(alloc, "{why}") };
        if elf_dyn::is_elf(&bytes) {
            // Another class or machine is incompatible: skipped.
            if bytes.get(4) != Some(&2) || bytes.get(18..20) != Some(&self.machine.to_le_bytes()[..]) {
                return Ok(Loaded::Absent);
            }
            let library = elf_dyn::read(&bytes, alloc).map_err(|why| unreadable(format_args!("not a shared library a link reads: {why:?}")))?;
            for (at, name) in self.probe.calls.iter().enumerate() {
                self.defined[at] |= library.defines(name.as_bytes());
            }
            return Ok(Loaded::Linked);
        }
        if bytes.starts_with(b"!<arch>\n") {
            let index = ar::symbol_index(&bytes, alloc).map_err(|why| unreadable(format_args!("an archive a link reads: {why:?}")))?;
            if matches!(index, ar::Index::Missing) {
                return Err(Unknown::NoIndex { path: String::from_str_in(path, alloc) });
            }
            for (at, name) in self.probe.calls.iter().enumerate() {
                self.defined[at] |= index.defines(name.as_bytes());
            }
            return Ok(Loaded::Linked);
        }
        if depth == MOST_SCRIPT_DEPTH {
            return Err(Unknown::Depth { path: String::from_str_in(path, alloc) });
        }
        let entries = ld_script::read(&bytes, alloc).map_err(|why| unreadable(format_args!("neither a shared library, an archive nor a linker script this reads: {why}")))?;
        for entry in entries.iter() {
            let found = match entry.input {
                ld_script::ScriptInput::Path(input) => match self.load(files, input, depth + 1)? {
                    Loaded::Absent => Loaded::Failed(Failure::NotFound { what: String::from_str_in(input, alloc) }),
                    found => found,
                },
                ld_script::ScriptInput::Name(name) => self.file(files, name, depth + 1)?,
                ld_script::ScriptInput::Library(name) => self.library(files, LibraryKind::Dylib, name, depth + 1)?,
            };
            // An input of a script that is not there fails the link, as one on the command
            // line does: the search does not go on past the script.
            if let Loaded::Failed(failure) = found {
                return Ok(Loaded::Failed(failure));
            }
        }
        Ok(Loaded::Linked)
    }
}

/// The link of `probe` for `target` over the files `files` serves (module docs).
pub fn link<'a>(probe: &LinkProbe<'a, '_>, target: &str, files: &mut dyn LinkFiles, alloc: Alloc<'a>) -> Result<Linked<'a>, Unknown<'a>> {
    let (machine, _) = target_of(target).ok_or(Unknown::Target)?;
    if probe.calls.is_empty() && probe.libraries.is_empty() {
        return Ok(Linked::Yes);
    }
    let mut folders: AVec<'a, AString<'a>> = Vec::new_in(alloc.clone());
    for folder in probe.folders.iter() {
        folders.push(String::from_str_in(folder, alloc.clone()));
    }
    for folder in default_folders(target, files, alloc.clone())? {
        if !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    let mut defined: AVec<'a, bool> = Vec::new_in(alloc.clone());
    defined.resize(probe.calls.len(), false);
    let mut line = Line { probe, machine, folders, defined, alloc };
    for library in probe.libraries.iter() {
        if let Loaded::Failed(failure) = line.library(files, library.kind, library.name, 0)? {
            return Ok(Linked::No(failure));
        }
    }
    for name in STD_LIBRARIES {
        if let Loaded::Failed(_) = line.library(files, LibraryKind::Dylib, name, 0)? {
            return Err(Unknown::StdLibrary { name });
        }
    }
    match line.defined.iter().position(|defined| !defined) {
        Some(at) => Ok(Linked::No(Failure::Undefined { name: String::from_str_in(probe.calls[at], alloc) })),
        None => Ok(Linked::Yes),
    }
}

/// The question as a read's subject: `head`, the target, the libraries (`<kind>=<name>`), the
/// folders and the calls, each list after its count, one item per line. The whole question: what
/// the answer depends on besides the files the folders hold, which a later command reads again.
pub fn subject<'a>(head: &str, target: &str, probe: &LinkProbe<'_, '_>, alloc: Alloc<'a>) -> AString<'a> {
    use core::fmt::Write as _;
    let mut out = String::from_str_in(head, alloc);
    let _ = write!(out, "\n{target}\n{}", probe.libraries.len());
    for library in probe.libraries.iter() {
        let _ = write!(out, "\n{}={}", library.kind.word(), library.name);
    }
    let _ = write!(out, "\n{}", probe.folders.len());
    for folder in probe.folders.iter() {
        let _ = write!(out, "\n{folder}");
    }
    let _ = write!(out, "\n{}", probe.calls.len());
    for call in probe.calls.iter() {
        let _ = write!(out, "\n{call}");
    }
    out
}

/// A [`subject`] of `head` read back: its target and question; `None` when it is not one.
pub fn parse_subject<'a, 's>(head: &str, subject: &'s str, alloc: Alloc<'a>) -> Option<(&'s str, LinkProbe<'a, 's>)> {
    let mut lines = subject.split('\n');
    if lines.next()? != head {
        return None;
    }
    let target = lines.next()?;
    let mut libraries = Vec::new_in(alloc.clone());
    for _ in 0..lines.next()?.parse::<usize>().ok()?.min(MOST_LIBRARIES + 1) {
        let (kind, name) = lines.next()?.split_once('=')?;
        let kind = match kind {
            "dylib" => LibraryKind::Dylib,
            "static" => LibraryKind::Static,
            _ => return None,
        };
        libraries.push(Library { kind, name });
    }
    let mut folders = Vec::new_in(alloc.clone());
    for _ in 0..lines.next()?.parse::<usize>().ok()?.min(MOST_LIBRARIES + 1) {
        folders.push(lines.next()?);
    }
    let mut calls = Vec::new_in(alloc);
    for _ in 0..lines.next()?.parse::<usize>().ok()?.min(MOST_CALLS + 1) {
        calls.push(lines.next()?);
    }
    if lines.next().is_some() {
        return None;
    }
    Some((target, LinkProbe { libraries, folders, calls }))
}
