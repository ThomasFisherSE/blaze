//! probe_link.rs: a link probe read from its line and snippet, and its link decided over a
//! machine's folders served by a fake (an x86-64 glibc layout as Arch installs it, libraries
//! built byte by byte). Each expectation is what GNU ld does with the same files.

use std::collections::BTreeMap;

use blaze_own::{AString, AVec, Alloc, String, Vec};

use crate::probe::{Row, Table};
use crate::probe_ask::{self, Ask, Compile, Open as AskOpen, Verdict, classify, ships_key};
use crate::probe_link::{self, Failure, LibraryKind, LinkFiles, LinkProbe, Linked, Open, Unknown, foreign_calls, link, question};

const TARGET: &str = "x86_64-unknown-linux-gnu";
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

/// libudev-sys 0.1.4 build.rs `check_func("udev_hwdb_new")`, byte for byte.
const LIBUDEV_PROBE: &str = "extern \"C\" {\n    fn udev_hwdb_new();\n}\n\nfn main() {\n    unsafe {\n        udev_hwdb_new();\n    }\n}\n";
const LIBUDEV_ARGS: &[&str] = &["/out/check_udev_hwdb_new.rs", "--out-dir", "/out", "-l", "udev"];

/// An ELF64 LSB `ET_DYN` for `machine` whose `.dynsym` defines `names` (global functions in
/// section 2, the default version: no `.gnu.version`).
fn shared(machine: u16, names: &[&str]) -> std::vec::Vec<u8> {
    let mut dynstr = vec![0u8];
    let mut dynsym = vec![0u8; 24];
    for name in names {
        let at = dynstr.len() as u32;
        dynstr.extend_from_slice(name.as_bytes());
        dynstr.push(0);
        dynsym.extend_from_slice(&at.to_le_bytes());
        dynsym.push(0x12);
        dynsym.push(0);
        dynsym.extend_from_slice(&2u16.to_le_bytes());
        dynsym.extend_from_slice(&[0u8; 16]);
    }
    let dynstr_at = 64usize;
    let dynsym_at = (dynstr_at + dynstr.len()).div_ceil(8) * 8;
    let shoff = (dynsym_at + dynsym.len()).div_ceil(8) * 8;
    let mut out = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&(shoff as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for half in [64u16, 0, 0, 64, 3, 0] {
        out.extend_from_slice(&half.to_le_bytes());
    }
    out.extend_from_slice(&dynstr);
    out.resize(dynsym_at, 0);
    out.extend_from_slice(&dynsym);
    out.resize(shoff, 0);
    out.extend_from_slice(&[0u8; 64]);
    for (kind, offset, size, link, entsize) in [(3u32, dynstr_at, dynstr.len(), 0u32, 0u64), (11, dynsym_at, dynsym.len(), 1, 24)] {
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        out.extend_from_slice(&(size as u64).to_le_bytes());
        out.extend_from_slice(&link.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
        out.extend_from_slice(&entsize.to_le_bytes());
    }
    out
}

/// A GNU archive whose index lists `names` (one member).
fn archive(names: &[&str]) -> std::vec::Vec<u8> {
    let mut index = (names.len() as u32).to_be_bytes().to_vec();
    for _ in names {
        index.extend_from_slice(&0u32.to_be_bytes());
    }
    for name in names {
        index.extend_from_slice(name.as_bytes());
        index.push(0);
    }
    let mut out = b"!<arch>\n".to_vec();
    out.extend_from_slice(format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "/", 0, 0, 0, 644, index.len()).as_bytes());
    out.extend_from_slice(&index);
    if index.len() % 2 == 1 {
        out.push(b'\n');
    }
    out.extend_from_slice(format!("{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n", "a.o/", 0, 0, 0, 644, 2).as_bytes());
    out.extend_from_slice(b"..");
    out
}

/// The machine's files, by absolute path; a folder is every path under it.
struct Machine {
    files: BTreeMap<std::string::String, std::vec::Vec<u8>>,
    reads: std::vec::Vec<std::string::String>,
}

impl Machine {
    /// x86-64 glibc as Arch installs it, GCC 15.3.0 and 16 (16 the newer), and `libudev`
    /// defining `udev_hwdb_new` (with `libudev` `None`, no libudev at all).
    fn arch(libudev: Option<&[&str]>) -> Machine {
        let mut files = BTreeMap::new();
        let mut put = |path: &str, bytes: std::vec::Vec<u8>| {
            files.insert(path.to_owned(), bytes);
        };
        put("/usr/lib/libc.so", b"/* GNU ld script */\nOUTPUT_FORMAT(elf64-x86-64)\nGROUP ( /usr/lib/libc.so.6 /usr/lib/libc_nonshared.a  AS_NEEDED ( /usr/lib/ld-linux-x86-64.so.2 ) )\n".to_vec());
        put("/usr/lib/libc.so.6", shared(EM_X86_64, &["getrandom", "printf"]));
        put("/usr/lib/libc_nonshared.a", archive(&["atexit"]));
        put("/usr/lib/ld-linux-x86-64.so.2", shared(EM_X86_64, &["_dl_find_object"]));
        put("/usr/lib/libm.so", b"/* GNU ld script */\nOUTPUT_FORMAT(elf64-x86-64)\nGROUP ( /usr/lib/libm.so.6  AS_NEEDED ( /usr/lib/libmvec.so.1 ) )\n".to_vec());
        put("/usr/lib/libm.so.6", shared(EM_X86_64, &["cos"]));
        put("/usr/lib/libmvec.so.1", shared(EM_X86_64, &["_ZGVbN2v_cos"]));
        for empty in ["util", "rt", "pthread", "dl"] {
            put(&format!("/usr/lib/lib{empty}.a"), b"!<arch>\n".to_vec());
        }
        put("/usr/lib/libgcc_s.so.1", shared(EM_X86_64, &["_Unwind_Backtrace"]));
        put("/usr/lib/gcc/x86_64-pc-linux-gnu/15.3.0/crtbegin.o", b"x".to_vec());
        put("/usr/lib/gcc/x86_64-pc-linux-gnu/16/crtbegin.o", b"x".to_vec());
        put("/usr/lib/gcc/x86_64-pc-linux-gnu/16/libgcc_s.so", b"/* GNU ld script */\nGROUP ( libgcc_s.so.1 -lgcc )\n".to_vec());
        put("/usr/lib/gcc/x86_64-pc-linux-gnu/16/libgcc.a", archive(&["__divti3"]));
        if let Some(names) = libudev {
            put("/usr/lib/libudev.so", shared(EM_X86_64, names));
        }
        Machine { files, reads: std::vec::Vec::new() }
    }

    fn put(&mut self, path: &str, bytes: std::vec::Vec<u8>) {
        self.files.insert(path.to_owned(), bytes);
    }
}

impl LinkFiles for Machine {
    fn read<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, AString<'a>> {
        self.reads.push(path.to_owned());
        Ok(self.files.get(path).map(|bytes| {
            let mut out = Vec::new_in(alloc);
            out.extend_from_slice(bytes);
            out
        }))
    }

    fn list<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, AString<'a>>>, AString<'a>> {
        let prefix = format!("{path}/");
        let mut names: AVec<'a, AString<'a>> = Vec::new_in(alloc);
        for key in self.files.keys().filter_map(|key| key.strip_prefix(&prefix)) {
            let name = key.split('/').next().unwrap_or(key);
            if !names.iter().any(|have| have.as_str() == name) {
                names.push(String::from_str_in(name, alloc));
            }
        }
        Ok((!names.is_empty()).then_some(names))
    }
}

fn compile<'a, 's>(args: &[&'s str], alloc: Alloc<'a>) -> Compile<'a, 's> {
    match classify(args, alloc) {
        Ok(Ask::Compile(compile)) => compile,
        other => panic!("not a try-compile: {other:?}"),
    }
}

/// The libudev probe's link question.
fn libudev_question<'a>(alloc: Alloc<'a>) -> LinkProbe<'a, 'static> {
    let compile = compile(LIBUDEV_ARGS, alloc);
    let calls = foreign_calls(LIBUDEV_PROBE, 0, compile.edition).unwrap_or_else(|open| panic!("{open}"));
    question(&compile, &calls, alloc).unwrap_or_else(|open| panic!("{open}"))
}

/// libudev-sys's probe is a linked `bin` of one foreign call: compiled when the toolchain ships
/// std for the target (else the sysroot is what is unknown), its question `-l udev` and the one
/// name; the link over Arch's folders succeeds, fails `undefined reference` when the library
/// lacks the name, fails `cannot find -ludev` when there is no library, and skips a library of
/// another machine. A name libc defines links with no `-l`; a name nothing defines does not.
#[test]
fn a_link_probe_is_decided_by_the_libraries_on_its_line() {
    let alloc = blaze_own::testing::heap().alloc();
    let compile = compile(LIBUDEV_ARGS, alloc);
    let rows = [Row { key: ships_key(TARGET, "std"), accepted: true }];
    let answered = probe_ask::answer(&compile, TARGET, LIBUDEV_PROBE.as_bytes(), &Table { rows: &rows });
    assert_eq!(answered.verdict, Verdict::Links);
    let none = probe_ask::answer(&compile, TARGET, LIBUDEV_PROBE.as_bytes(), &Table { rows: &[] });
    assert_eq!(none.verdict, Verdict::Unanswered(AskOpen::Sysroot(probe_ask::Needs::Std)));

    let probe = libudev_question(alloc);
    assert_eq!((&probe.libraries[..], &probe.folders[..], &probe.calls[..]), (&[probe_link::Library { kind: LibraryKind::Dylib, name: "udev" }][..], &[][..], &["udev_hwdb_new"][..]));

    let mut arch = Machine::arch(Some(&["udev_new", "udev_hwdb_new"]));
    assert_eq!(link(&probe, TARGET, &mut arch, alloc), Ok(Linked::Yes));
    assert!(arch.reads.iter().any(|read| read == "/usr/lib/gcc/x86_64-pc-linux-gnu/16/libgcc_s.so"), "the newest GCC's folder is searched: {:?}", arch.reads);

    let mut old = Machine::arch(Some(&["udev_new"]));
    let Ok(Linked::No(failure)) = link(&probe, TARGET, &mut old, alloc) else { panic!("an older libudev links") };
    assert_eq!(failure, Failure::Undefined { name: String::from_str_in("udev_hwdb_new", alloc) });
    assert!(failure.stderr(alloc).contains("undefined reference to `udev_hwdb_new'"));

    let mut bare = Machine::arch(None);
    assert_eq!(link(&probe, TARGET, &mut bare, alloc), Ok(Linked::No(Failure::NotFound { what: String::from_str_in("-ludev", alloc) })));

    let mut multilib = Machine::arch(Some(&["udev_hwdb_new"]));
    multilib.put("/lib64/libudev.so", shared(EM_AARCH64, &["udev_hwdb_new"]));
    assert_eq!(link(&probe, TARGET, &mut multilib, alloc), Ok(Linked::Yes), "an aarch64 libudev first in the search is skipped");

    fn libc_only<'a>(snippet: &'static str, alloc: Alloc<'a>) -> Result<Linked<'a>, Unknown<'a>> {
        let compile = self::compile(&["-", "-o", "/out/x"], alloc);
        let calls = foreign_calls(snippet, 0, None).unwrap_or_else(|open| panic!("{open}"));
        let probe = question(&compile, &calls, alloc).unwrap_or_else(|open| panic!("{open}"));
        link(&probe, TARGET, &mut Machine::arch(None), alloc)
    }
    assert_eq!(libc_only("extern \"C\" { fn getrandom(); fn atexit(); } fn main() { unsafe { getrandom(); atexit() } }", alloc), Ok(Linked::Yes));
    assert_eq!(libc_only("extern \"C\" { fn nowhere(); } fn main() { unsafe { nowhere(); } }", alloc), Ok(Linked::No(Failure::Undefined { name: String::from_str_in("nowhere", alloc) })));

    // A probe that calls nothing and names no library links, reading nothing.
    let mut untouched = Machine::arch(None);
    let empty = LinkProbe { libraries: Vec::new_in(alloc), folders: Vec::new_in(alloc), calls: Vec::new_in(alloc) };
    assert_eq!(link(&empty, TARGET, &mut untouched, alloc), Ok(Linked::Yes));
    assert!(untouched.reads.is_empty());
    assert_eq!(link(&probe, "x86_64-apple-darwin", &mut Machine::arch(None), alloc), Err(Unknown::Target));
}

/// The snippets and lines a link probe is read from, and the ones refused by name: only the
/// called names are references; a call outside `unsafe`, a parameter, an attribute, another ABI
/// or a bare `extern` under 2024 is not modeled; a crate that is not linked, or a `-l` with a
/// modifier, is not this decider's.
#[test]
fn the_snippets_and_lines_a_link_probe_reads() {
    let alloc = blaze_own::testing::heap().alloc();
    let two = foreign_calls("// probe\nextern { pub fn b(); fn a() -> (); }\nunsafe extern \"C\" { fn unused(); }\nfn main() -> () { unsafe { b(); a() } unsafe { b(); } }", 9, None).expect("read");
    assert_eq!(two.as_slice(), &["a", "b"]);
    for (snippet, edition) in [
        ("extern \"C\" { fn f(); } fn main() { f(); }", None),
        ("extern \"C\" { fn f(x: i32); } fn main() { unsafe { f(1); } }", None),
        ("#[link(name = \"z\")] extern \"C\" { fn f(); } fn main() { unsafe { f(); } }", None),
        ("extern \"Rust\" { fn f(); } fn main() { unsafe { f(); } }", None),
        ("extern \"C\" { fn f(); } fn main() { unsafe { g(); } }", None),
        ("extern \"C\" { fn f(); }", None),
        ("extern \"C\" { static X: i32; } fn main() {}", None),
    ] {
        assert!(matches!(foreign_calls(snippet, 0, edition), Err(Open::Snippet { .. })), "{snippet}");
    }
    assert!(matches!(foreign_calls("extern \"C\" { fn f(); } fn main() {}", 0, Some("2024")), Err(Open::Edition2024 { at: 0 })));
    assert!(foreign_calls("unsafe extern \"C\" { fn f(); } fn main() { unsafe { f(); } }", 0, Some("2024")).is_ok());

    let table = |compile: &Compile<'_, '_>, snippet: &str| probe_ask::answer(compile, TARGET, snippet.as_bytes(), &Table { rows: &[Row { key: ships_key(TARGET, "std"), accepted: true }] }).verdict;
    let metadata = compile(&["--emit=metadata", "-l", "udev", "/out/x.rs"], alloc);
    assert_eq!(table(&metadata, LIBUDEV_PROBE), Verdict::Unanswered(AskOpen::Flag), "a `-l` on a line that does not link");
    let lib = compile(&["--crate-type=lib", "/out/x.rs"], alloc);
    assert!(matches!(table(&lib, LIBUDEV_PROBE), Verdict::Unanswered(AskOpen::Items { .. })), "items not linked are the table's");
    let params = compile(LIBUDEV_ARGS, alloc);
    assert!(matches!(table(&params, "extern \"C\" { fn f(x: u8); } fn main() {}"), Verdict::Unanswered(AskOpen::Link(Open::Snippet { .. }))));
    let feature = compile(LIBUDEV_ARGS, alloc);
    assert!(matches!(table(&feature, "#![feature(never_type)]\nfn main() {}"), Verdict::Unanswered(AskOpen::Attribute { .. })));
    // A bin of inner attributes alone is still E0601, before any link.
    assert!(matches!(table(&params, "#![allow(unused)]\n"), Verdict::Rejected(probe_ask::Rejection::NoMain)));

    let names = foreign_calls(LIBUDEV_PROBE, 0, None).expect("read");
    let line = compile(&["-lstatic=ssl", "-L", "native=/opt/ssl/lib/", "-L", "dependency=/out/deps", "/out/x.rs"], alloc);
    let probe = question(&line, &names, alloc).expect("read");
    assert_eq!((probe.libraries[0].kind, probe.libraries[0].name, &probe.folders[..]), (LibraryKind::Static, "ssl", &["/opt/ssl/lib"][..]));
    for refused in [&["-l", "static:+whole-archive=z", "/x.rs"][..], &["-l", "z:renamed", "/x.rs"], &["-l", "framework=Z", "/x.rs"]] {
        assert_eq!(question(&compile(refused, alloc), &names, alloc).err(), Some(Open::Library), "{refused:?}");
    }
    assert_eq!(question(&compile(&["-L", "lib", "/x.rs"], alloc), &names, alloc).err(), Some(Open::Folder));
}

/// A `static` library is searched for as `lib<name>.a` alone, and found where a `.so` of the
/// same name stands first; a `-L` folder is searched before the defaults.
#[test]
fn static_libraries_and_search_folders() {
    let alloc = blaze_own::testing::heap().alloc();
    let names = foreign_calls(LIBUDEV_PROBE, 0, None).expect("read");
    let mut machine = Machine::arch(Some(&["udev_new"]));
    machine.put("/opt/udev/libudev.a", archive(&["udev_hwdb_new"]));
    let line = compile(&["-l", "static=udev", "-L", "/opt/udev", "/x.rs"], alloc);
    let probe = question(&line, &names, alloc).expect("read");
    assert_eq!(link(&probe, TARGET, &mut machine, alloc), Ok(Linked::Yes));
    let dylib = compile(&["-l", "udev", "/x.rs"], alloc);
    let probe = question(&dylib, &names, alloc).expect("read");
    assert!(matches!(link(&probe, TARGET, &mut machine, alloc), Ok(Linked::No(Failure::Undefined { .. }))), "without the -L, /usr/lib's .so is the one found");
}

/// The read's subject holds the whole question and reads back to it.
#[test]
fn a_link_subject_round_trips() {
    let alloc = blaze_own::testing::heap().alloc();
    let probe = libudev_question(alloc);
    let subject = probe_link::subject("ld-host", TARGET, &probe, alloc);
    assert_eq!(subject.as_str(), "ld-host\nx86_64-unknown-linux-gnu\n1\ndylib=udev\n0\n1\nudev_hwdb_new");
    let (target, back) = probe_link::parse_subject("ld-host", subject.as_str(), alloc).expect("a subject");
    assert_eq!((target, &back.libraries[..], &back.folders[..], &back.calls[..]), (TARGET, &probe.libraries[..], &probe.folders[..], &probe.calls[..]));
    assert!(probe_link::parse_subject("pkg-config-host", subject.as_str(), alloc).is_none());
    assert!(probe_link::parse_subject("ld-host", "ld-host\nx\n1\nweird=udev\n0\n0", alloc).is_none());
}
