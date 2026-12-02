//! The readers of what a link line names besides objects: a shared library (`elf_dyn`), a
//! linker script that stands for one (`ld_script`), and an archive's symbol index
//! (`ar::symbol_index`), against bytes built here field by field (tests/support/obj.rs). Each
//! expectation is what the format's own specification says the bytes mean.

#[path = "support/obj.rs"]
mod obj;

use blaze_native::ar::{self, ArError, Index};
use blaze_native::elf_dyn::{self, EM_X86_64};
use blaze_native::ld_script::{self, Entry, ScriptError, ScriptInput};
use blaze_native::object::ReadError;
use blaze_own::Alloc;
use obj::{Ar, ElfSection, elf};

const SHT_STRTAB: u32 = 3;
const SHT_DYNAMIC: u32 = 6;
const SHT_PROGBITS: u32 = 1;
const SHT_DYNSYM: u32 = 11;
const SHT_GNU_VERSYM: u32 = 0x6fff_ffff;

/// One `Elf64_Sym`.
fn sym(out: &mut obj::Bytes, name: u32, info: u8, other: u8, shndx: u16) {
    out.extend_from_slice(&name.to_le_bytes());
    out.push(info);
    out.push(other);
    out.extend_from_slice(&shndx.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
}

/// A string table of `names` (after the empty name 0), and each name's offset.
fn strtab(names: &[&str]) -> (obj::Bytes, std::vec::Vec<u32>) {
    let mut table = obj::bytes();
    table.push(0);
    let mut at = std::vec::Vec::new();
    for name in names {
        at.push(table.len() as u32);
        table.extend_from_slice(name.as_bytes());
        table.push(0);
    }
    (table, at)
}

/// An x86-64 `ET_DYN` with `.dynstr` (1), `.dynsym` (2), `.gnu.version` (3), `.dynamic` (4),
/// `.text` (5).
fn shared_library() -> obj::Bytes {
    let names = ["libudev.so.1", "libc.so.6", "udev_hwdb_new", "udev_new", "memcpy", "hidden_fn", "local_v", "puts", "udev_unique"];
    let (dynstr, at) = strtab(&names);
    // st_info: binding << 4 | type (FUNC 2); STB_GLOBAL 1, STB_WEAK 2, STB_GNU_UNIQUE 10.
    let mut dynsym = obj::bytes();
    sym(&mut dynsym, 0, 0, 0, 0);
    sym(&mut dynsym, at[2], 0x12, 0, 5); // udev_hwdb_new: global, default version
    sym(&mut dynsym, at[3], 0x22, 0, 5); // udev_new: weak
    sym(&mut dynsym, at[4], 0x12, 0, 5); // memcpy: a hidden (non-default) version
    sym(&mut dynsym, at[5], 0x12, 2, 5); // hidden_fn: STV_HIDDEN
    sym(&mut dynsym, at[6], 0x12, 0, 5); // local_v: VER_NDX_LOCAL
    sym(&mut dynsym, at[7], 0x12, 0, 0); // puts: undefined (needed from libc)
    sym(&mut dynsym, at[8], 0xa1, 0, 5); // udev_unique: STB_GNU_UNIQUE object
    let mut versym = obj::bytes();
    for version in [0u16, 2, 2, 0x8003, 2, 0, 1, 2] {
        versym.extend_from_slice(&version.to_le_bytes());
    }
    let mut dynamic = obj::bytes();
    for (tag, value) in [(14u64, u64::from(at[0])), (1, u64::from(at[1])), (0, 0)] {
        dynamic.extend_from_slice(&tag.to_le_bytes());
        dynamic.extend_from_slice(&value.to_le_bytes());
    }
    let text = [0xc3u8];
    fn section<'t>(name: &'t [u8], kind: u32, bytes: &'t [u8], link: u32, entsize: u64) -> ElfSection<'t> {
        ElfSection { name, kind, flags: 2, align: 8, bytes, link, info: 1, entsize }
    }
    let mut file = elf(&[
        section(b".dynstr", SHT_STRTAB, &dynstr, 0, 0),
        section(b".dynsym", SHT_DYNSYM, &dynsym, 1, 24),
        section(b".gnu.version", SHT_GNU_VERSYM, &versym, 2, 2),
        section(b".dynamic", SHT_DYNAMIC, &dynamic, 1, 16),
        section(b".text", SHT_PROGBITS, &text, 0, 0),
    ]);
    file[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    file[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    file
}

/// gABI "Dynamic Section" (`DT_SONAME` 14, `DT_NEEDED` 1, `DT_NULL` 0 ends the array) and
/// "Symbol Table"; LSB "Symbol Versioning" (`VER_NDX_LOCAL` 0, `VERSYM_HIDDEN` 0x8000). Expected:
/// the soname and the one needed library; defined: the global, the weak and the GNU-unique
/// names, and not the non-default version, the hidden one, the local one or the undefined one.
#[test]
fn a_shared_library_defines_its_default_versions() {
    let alloc = Alloc::global();
    let file = shared_library();
    let library = elf_dyn::read(&file, alloc).unwrap_or_else(|e| panic!("the shared library reads: {e:?}"));
    assert_eq!(library.machine, EM_X86_64);
    assert_eq!(library.soname, Some(&b"libudev.so.1"[..]));
    assert_eq!(&library.needed[..], &[&b"libc.so.6"[..]][..]);
    assert_eq!(&library.defined[..], &[&b"udev_hwdb_new"[..], &b"udev_new"[..], &b"udev_unique"[..]][..]);
    assert!(library.defines(b"udev_hwdb_new"));
    for absent in [&b"memcpy"[..], b"hidden_fn", b"local_v", b"puts", b"udev_hwdb_neww"] {
        assert!(!library.defines(absent), "{}", String::from_utf8_lossy(absent));
    }
    assert_eq!(elf_dyn::machine_of_arch("x86_64"), Some(EM_X86_64));
    assert_eq!(elf_dyn::machine_of_arch("riscv64gc"), None);
}

/// A relocatable object is not a shared library: refused naming `e_type`.
#[test]
fn a_relocatable_object_is_not_a_shared_library() {
    let alloc = Alloc::global();
    let mut file = shared_library();
    file[16..18].copy_from_slice(&1u16.to_le_bytes());
    let refused = elf_dyn::read(&file, alloc).err().expect("ET_REL is refused");
    assert!(matches!(refused, ReadError::Unsupported { value: 1, at: 16, .. }), "{refused:?}");
    assert!(!elf_dyn::is_elf(b"/* GNU ld script */"));
}

/// glibc's `libc.so` on x86-64 Linux, as its package installs it, and GCC's `libgcc_s.so`; GNU
/// ld's manual: `GROUP`, `AS_NEEDED`, `OUTPUT_FORMAT`, `INPUT`, `-l<name>`, a bare file name.
/// Expected: the inputs in order, the loader as needed; `SEARCH_DIR` and a relative path with a
/// folder refused by name.
#[test]
fn glibc_libc_so_names_its_inputs() {
    let alloc = Alloc::global();
    let libc = b"/* GNU ld script\n   Use the shared library, but some functions are only in\n   the static library, so try that secondarily.  */\nOUTPUT_FORMAT(elf64-x86-64)\nGROUP ( /usr/lib/libc.so.6 /usr/lib/libc_nonshared.a  AS_NEEDED ( /usr/lib/ld-linux-x86-64.so.2 ) )\n";
    let entries = ld_script::read(libc, alloc).unwrap_or_else(|e| panic!("libc.so reads: {e}"));
    assert_eq!(
        &entries[..],
        &[
            Entry { input: ScriptInput::Path("/usr/lib/libc.so.6"), as_needed: false },
            Entry { input: ScriptInput::Path("/usr/lib/libc_nonshared.a"), as_needed: false },
            Entry { input: ScriptInput::Path("/usr/lib/ld-linux-x86-64.so.2"), as_needed: true },
        ][..]
    );
    let input = ld_script::read(b"INPUT(-lncursesw, /lib/libtinfo.so.6)", alloc).expect("an INPUT script");
    assert_eq!(input[0].input, ScriptInput::Library("ncursesw"));
    assert_eq!(input[1].input, ScriptInput::Path("/lib/libtinfo.so.6"));
    let gcc_s = ld_script::read(b"/* GNU ld script */\nGROUP ( libgcc_s.so.1 -lgcc )\n", alloc).expect("GCC's libgcc_s.so");
    assert_eq!((gcc_s[0].input, gcc_s[1].input), (ScriptInput::Name("libgcc_s.so.1"), ScriptInput::Library("gcc")));
    assert_eq!(ld_script::read(b"SEARCH_DIR(/opt/lib) INPUT(-lz)", alloc).err(), Some(ScriptError::Command { at: 0 }));
    assert_eq!(ld_script::read(b"GROUP ( lib/libc.so.6 )", alloc).err(), Some(ScriptError::Name { at: 8 }));
    assert_eq!(ld_script::read(b"OUTPUT_FORMAT(elf64-x86-64)", alloc).err(), Some(ScriptError::Empty));
    assert_eq!(ld_script::read(b"GROUP ( /usr/lib/libc.so.6 ", alloc).err(), Some(ScriptError::Unbalanced { at: 6 }));
}

/// ar(5)'s System V symbol table as GNU `ar` writes it (member `/`: a 32-bit big-endian count,
/// that many member offsets, then the NUL-ended names). Expected: the names listed; an archive
/// of the global header alone is empty; members without an index are what ld refuses.
#[test]
fn an_archive_index_lists_what_a_linker_pulls() {
    let alloc = Alloc::global();
    let mut indexed = Ar::start();
    let mut index = std::vec::Vec::new();
    index.extend_from_slice(&2u32.to_be_bytes());
    index.extend_from_slice(&[0, 0, 0, 0x60, 0, 0, 0, 0x60]);
    index.extend_from_slice(b"atexit\0__libc_csu_init\0");
    indexed.member(b"/", &index);
    indexed.member(b"atexit.o/", b"\x7fELF");
    let listed = ar::symbol_index(&indexed.bytes, alloc).expect("the index reads");
    assert!(matches!(&listed, Index::Listed(names) if names.len() == 2));
    assert!(listed.defines(b"atexit") && listed.defines(b"__libc_csu_init") && !listed.defines(b"exit"));
    assert!(matches!(ar::symbol_index(b"!<arch>\n", alloc), Ok(Index::Empty)));
    let mut bare = Ar::start();
    bare.member(b"a.o/", b"x");
    assert!(matches!(ar::symbol_index(&bare.bytes, alloc), Ok(Index::Missing)));
    let mut short = Ar::start();
    short.member(b"/", &9u32.to_be_bytes());
    assert!(matches!(ar::symbol_index(&short.bytes, alloc), Err(ArError::Header { .. })));
}

/// `ld -l<N>` on Linux for a name outside glibc's table (GNU ld "Options", `-l`; gABI
/// `DT_SONAME`): the name is searched as the file `lib<N>.so`, and the library is linked by the
/// soname that file states, never one made from the name. A file of another machine is skipped
/// (ld's "skipping incompatible"); a linker script in its place names the one file to read; a
/// shared library without `DT_SONAME` is linked by its file's name (lld `SharedFile::soName`).
/// TWINS: a script of two inputs or of a `-l` is refused, as is a file of neither form; a name
/// that is no one file's is refused before any search.
#[test]
fn a_library_outside_glibcs_table_is_linked_by_its_soname() {
    use blaze_native::Platform;
    use blaze_native::libraries::{Library, LibraryError, LibraryKind, SharedError, SharedRead, Source, source};
    let alloc = Alloc::global();
    let udev = Library { kind: LibraryKind::Dylib, name: "udev" };
    let Ok(Source::Shared(at)) = source(Platform::LinuxX86_64, udev) else { panic!("`udev` is not read from its shared library") };
    assert_eq!(std::format!("{}", at.file()), "libudev.so");
    assert_eq!(at.library(), udev);
    let file = shared_library();
    match at.read(b"libudev.so", &file, alloc) {
        Ok(SharedRead::Linked(linked)) => assert_eq!((linked.install(), linked.library(), linked.platform()), ("libudev.so.1", udev, Platform::LinuxX86_64)),
        other => panic!("the soname was not read: {other:?}"),
    }
    let Ok(Source::Shared(on_arm)) = source(Platform::LinuxArm64, udev) else { panic!("`udev` on arm64") };
    assert!(matches!(on_arm.read(b"libudev.so", &file, alloc), Ok(SharedRead::OtherMachine { machine: EM_X86_64 })));
    // No `DT_SONAME`: the tag of the first dynamic entry made `DT_NEEDED` (1).
    let mut unnamed = shared_library();
    let dynamic = unnamed.windows(8).position(|w| w == 14u64.to_le_bytes()).expect("the DT_SONAME entry");
    unnamed[dynamic..dynamic + 8].copy_from_slice(&1u64.to_le_bytes());
    match at.read(b"libudev.so", &unnamed, alloc) {
        Ok(SharedRead::Linked(linked)) => assert_eq!(linked.install(), "libudev.so"),
        other => panic!("a library without a soname is not linked by its file's name: {other:?}"),
    }
    let script = b"/* GNU ld script */\nGROUP ( /lib/x86_64-linux-gnu/libudev.so.1 AS_NEEDED ( /lib/libx.so.2 ) )\n";
    assert_eq!(at.read(b"libudev.so", script, alloc), Ok(SharedRead::Names(ScriptInput::Path("/lib/x86_64-linux-gnu/libudev.so.1"))));
    assert_eq!(at.read(b"libudev.so", b"INPUT(libudev.so.1)", alloc), Ok(SharedRead::Names(ScriptInput::Name("libudev.so.1"))));
    assert!(matches!(at.read(b"libudev.so", b"INPUT(liba.so.1 libb.so.1)", alloc), Err(SharedError::ScriptInputs { inputs: 2 })));
    assert!(matches!(at.read(b"libudev.so", b"INPUT(-lfoo)", alloc), Err(SharedError::ScriptInputs { inputs: 1 })));
    assert!(matches!(at.read(b"libudev.so", b"\x00\x01binary", alloc), Err(SharedError::Script(_))));
    let bad = Library { kind: LibraryKind::Dylib, name: "../x" };
    assert_eq!(source(Platform::LinuxX86_64, bad), Err(LibraryError::Name { kind: LibraryKind::Dylib, name: "../x" }));
}
