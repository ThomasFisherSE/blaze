//! An x86-64 native image holding C code (what a build script's `cc` compiles) runs both ways a
//! program loads it: merged into an exported executable (`build --release`) and as the shared
//! object the launcher opens (`run`, `test`). The C here is hand-assembled x86-64, given as the
//! values the ELF reader makes of a `clang -fPIC -c` object (System V AMD64 psABI relocations):
//!
//! - `c_ctor`, the object's `.init_array` entry, stores 5 into `counter` through a relaxed
//!   `mov counter@GOTPCREL(%rip)` (`R_X86_64_REX_GOTPCRELX`, B.2: `lea`);
//! - `c_entry` reads the thread-local `tv` (7) by the general-dynamic model (`R_X86_64_TLSGD`
//!   and `call __tls_get_addr@PLT`: a `tls_index` pair, `DTPMOD64` and `DTPOFF64`), adds
//!   `counter` (5), calls the Rust function `rust_triple(3)` (9) through `R_X86_64_PLT32` (a
//!   stub through its word), and `strlen("hello")` (5) of libc the same way, reaching the
//!   string by `R_X86_64_PC32`: 26.
//!
//! The executable's `main` (an x86-64 record) calls `c_entry` and `exit`s with its answer, so
//! the run ends 26 only when every one of those was applied as the psABI says; the shared object
//! is opened by `dlopen`, its word filled with the test's own `rust_triple` and its initializers
//! run (the launcher's steps, blaze-launch-rt native_lib.rs), and `c_entry` answers 26.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

use blaze_code::record::{Arch, CodeRecord, CodeView, Site, SiteKind, Symbol};
use blaze_code::x64;
use blaze_export::{CExport, Entry, Function, Panic, Platform, ProgramIn, Tier, check, export, native_so};
use blaze_native::image::{Image, Region};
use blaze_native::layout::{Layout, lay};
use blaze_native::object::{Bind, Def, Object, Reloc, RelocKind, RelocTo, Section, SectionKind, Symbol as CSymbol};
use blaze_native::resolve::{Input, InputKind, Origin, Plan, Pulled, Resolution};
use blaze_own::{AVec, Alloc, Vec};

const ORIGIN: Origin<'static> = Origin { package: "c@0.1.0", file: "libc_part.a" };

fn a() -> Alloc<'static> {
    Alloc::global()
}

/// The C object's code: `c_ctor` at 0, `c_entry` at 16 (see the module's doc).
const CODE: [u8; 74] = [
    0x48, 0x8B, 0x05, 0, 0, 0, 0, // 0: mov counter@GOTPCREL(%rip), %rax
    0xC7, 0x00, 0x05, 0, 0, 0, // 7: movl $5, (%rax)
    0xC3, // 13: ret
    0xCC, 0xCC, // 14
    0x53, // 16 c_entry: push %rbx
    0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, // 17: data16 lea tv@tlsgd(%rip), %rdi
    0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0, // 25: call __tls_get_addr@PLT
    0x8B, 0x18, // 33: mov (%rax), %ebx
    0x48, 0x8B, 0x05, 0, 0, 0, 0, // 35: mov counter@GOTPCREL(%rip), %rax
    0x03, 0x18, // 42: add (%rax), %ebx
    0xBF, 0x03, 0, 0, 0, // 44: mov $3, %edi
    0xE8, 0, 0, 0, 0, // 49: call rust_triple@PLT
    0x01, 0xC3, // 54: add %eax, %ebx
    0x48, 0x8D, 0x3D, 0, 0, 0, 0, // 56: lea msg(%rip), %rdi
    0xE8, 0, 0, 0, 0, // 63: call strlen@PLT
    0x01, 0xC3, // 68: add %eax, %ebx
    0x89, 0xD8, // 70: mov %ebx, %eax
    0x5B, // 72: pop %rbx
    0xC3, // 73: ret
];

fn section(name: &'static [u8], kind: SectionKind, align_log2: u8, bytes: &'static [u8], relocs: core::ops::Range<u32>) -> Section<'static> {
    Section { segment: b"", name, kind, align_log2, bytes, size: bytes.len() as u64, relocs }
}

fn csym(name: &'static [u8], def: Def, bind: Bind) -> CSymbol<'static> {
    CSymbol { name, def, bind, hidden: false }
}

/// The C object as the reader gives it, resolved as `resolve::plan` resolves it, and laid.
fn c_image() -> Image<'static> {
    let r = |section, offset, kind, symbol, addend| Reloc { section, offset, kind, to: RelocTo::Symbol(symbol), addend };
    let relax = RelocKind::GotPcRel32 { relax: true };
    let sections = [
        section(b".text", SectionKind::Code, 4, &CODE, 0..7),
        section(b".rodata.str1.1", SectionKind::ReadOnly, 0, b"hello\0", 7..7),
        section(b".data.counter", SectionKind::Data, 2, &[0; 4], 7..7),
        section(b".tdata.tv", SectionKind::ThreadData, 2, &[7, 0, 0, 0], 7..7),
        section(b".init_array", SectionKind::InitPointers, 3, &[0; 8], 7..8),
    ];
    let symbols = [
        csym(b"c_ctor", Def::In { section: 0, offset: 0 }, Bind::Local),
        csym(b"c_entry", Def::In { section: 0, offset: 16 }, Bind::Global),
        csym(b"counter", Def::In { section: 2, offset: 0 }, Bind::Global),
        csym(b"tv", Def::In { section: 3, offset: 0 }, Bind::Global),
        csym(b"__tls_get_addr", Def::Undefined, Bind::Global),
        csym(b"rust_triple", Def::Undefined, Bind::Global),
        csym(b"strlen", Def::Undefined, Bind::Global),
        csym(b"msg", Def::In { section: 1, offset: 0 }, Bind::Local),
    ];
    let relocs = [
        r(0, 3, relax, 2, -4),
        r(0, 21, RelocKind::TlsGd32, 3, -4),
        r(0, 29, RelocKind::Branch32, 4, -4),
        r(0, 38, relax, 2, -4),
        r(0, 50, RelocKind::Branch32, 5, -4),
        r(0, 59, RelocKind::Rel32, 7, -4),
        r(0, 64, RelocKind::Branch32, 6, -4),
        r(4, 0, RelocKind::Abs64, 0, 0),
    ];
    let object = Object {
        sections: Vec::from_array_in(sections, a()),
        symbols: Vec::from_array_in(symbols, a()),
        relocs: Vec::from_array_in(relocs, a()),
        unwind: Vec::new_in(a()),
        groups: Vec::new_in(a()),
    };
    let names: [(&'static [u8], Resolution); 6] = [
        (b"__tls_get_addr", Resolution::Import { index: 0, weak: false }),
        (b"c_entry", Resolution::Defined { object: 0, symbol: 1 }),
        (b"counter", Resolution::Defined { object: 0, symbol: 2 }),
        (b"rust_triple", Resolution::Rust { word: 0 }),
        (b"strlen", Resolution::Import { index: 1, weak: false }),
        (b"tv", Resolution::Defined { object: 0, symbol: 3 }),
    ];
    let plan = Plan {
        objects: Vec::from_array_in([Pulled { input: 0, member: 0, name: b"c_part.o", object }], a()),
        names: Vec::from_array_in(names, a()),
        words: Vec::from_array_in([&b"rust_triple"[..]], a()),
        imports: Vec::from_array_in([&b"__tls_get_addr"[..], &b"strlen"[..]], a()),
        dropped: Vec::new_in(a()),
        libraries: Vec::new_in(a()),
    };
    let inputs = [Input { from: ORIGIN, bytes: &[], kind: InputKind::Archive { whole: false } }];
    lay(&plan, &inputs, Layout::LINUX_X86_64, a()).unwrap_or_else(|e| panic!("the x86-64 C object is laid: {e:?}"))
}

/// `call qword [rip + disp32]`, a `RipCall` site's instruction.
const CALL: [u8; 6] = [0xFF, 0x15, 0, 0, 0, 0];

fn rec(code: &[&[u8]], calls: &[(u32, &str)]) -> AVec<'static, u8> {
    let mut r = CodeRecord::for_arch(Arch::X86_64, a());
    for bytes in code {
        r.code.extend_from_slice(bytes);
    }
    for &(at, name) in calls {
        let target = r.outside(name);
        r.sites.push(Site { at: at + 2, kind: SiteKind::RipCall, target, addend: 0 });
    }
    let mut out = Vec::new_in(a());
    r.seal().unwrap().encode(&mut out);
    out
}

fn run(file: &[u8], name: &str) -> Option<i32> {
    let path = std::env::temp_dir().join(format!("blaze-export-{name}-{}", std::process::id()));
    std::fs::write(&path, file).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut child = std::process::Command::new(&path).spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            child.kill().unwrap();
            panic!("the exported program at {} did not exit within 20 s: a hang is a bug", path.display());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    std::fs::remove_file(&path).unwrap();
    status.code()
}

/// Prints `an_exported_program_runs_x86_64_c: exit 26`.
#[test]
fn an_exported_program_runs_x86_64_c() {
    let image = c_image();
    // main: push rbp; mov rbp, rsp; call c_entry; mov edi, eax; call exit.
    let main = rec(&[&[0x55, 0x48, 0x89, 0xE5], &CALL, &[0x89, 0xC7], &CALL, &x64::trap(1)], &[(4, "c_entry"), (12, "exit")]);
    // rust_triple: lea eax, [rdi + rdi*2]; ret.
    let triple = rec(&[&[0x8D, 0x04, 0x7F, 0xC3]], &[]);
    let functions = [
        Function { symbol: Symbol::of_name("main"), record: CodeView::read(&main).unwrap(), tier: Tier::Fast },
        Function { symbol: Symbol::of_name("rust_triple"), record: CodeView::read(&triple).unwrap(), tier: Tier::Fast },
    ];
    let exports = [CExport { name: b"rust_triple", symbol: Symbol::of_name("rust_triple") }];
    let program = ProgramIn {
        name: "x86-64-native",
        functions: &functions,
        data: &[],
        entry: Entry::CMain { main: Symbol::of_name("main") },
        panic: Panic::Abort,
        personality: None,
        tls: None,
        profile: None,
        natives: Some(&image),
        exports: &exports,
        symbol_names: &[],
    };
    let mut file = Vec::new_in(a());
    export(&program, Platform::LinuxX86_64, &mut file, a()).unwrap_or_else(|e| panic!("the export: {e}"));
    check::elf(&file[..]).unwrap();
    let code = run(&file[..], "x86-64-native");
    assert_eq!(code, Some(26), "7 (tv) + 5 (counter, by the constructor) + 9 (rust_triple(3)) + 5 (strlen)");
    println!("an_exported_program_runs_x86_64_c: exit 26");
}

extern "C" fn rust_triple(x: i32) -> i32 {
    x * 3
}

unsafe extern "C" {
    fn dlopen(filename: *const core::ffi::c_char, flags: core::ffi::c_int) -> *mut core::ffi::c_void;
    fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    fn dlerror() -> *const core::ffi::c_char;
}

/// The run path's shared object: opened `RTLD_NOW | RTLD_LOCAL` (every import, the
/// `R_X86_64_DTPMOD64`/`DTPOFF64` pair and the GOT bound at once), its word filled and its
/// initializers run as the launcher does, then `c_entry` called through `dlsym`. Prints
/// `an_x86_64_c_shared_object_loads_and_runs: c_entry 26`.
#[test]
fn an_x86_64_c_shared_object_loads_and_runs() {
    let image = c_image();
    let mut so = Vec::new_in(a());
    native_so::write(&image, "blaze-x86-64-native-test", &mut so, a()).unwrap_or_else(|e| panic!("the shared object: {e:?}"));
    let path = std::env::temp_dir().join(format!("blaze-x86-64-native-{}.so", std::process::id()));
    std::fs::write(&path, &so[..]).unwrap();
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    const RTLD_NOW: core::ffi::c_int = 2;
    // SAFETY: `cpath` is a live NUL-terminated path; the file is the shared object just written.
    let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
    std::fs::remove_file(&path).unwrap();
    if handle.is_null() {
        // SAFETY: after a failed `dlopen`, `dlerror` returns a NUL-terminated message.
        let said = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        panic!("dlopen refused the x86-64 image: {said:?}");
    }
    // SAFETY: `handle` is live and the names are NUL-terminated.
    let descriptor = unsafe { dlsym(handle, c"__blaze_native_v1".as_ptr()) } as u64;
    let entry = unsafe { dlsym(handle, c"c_entry".as_ptr()) };
    assert!(descriptor != 0 && !entry.is_null(), "the image exports its descriptor and c_entry");
    // The image's base: the descriptor's address less its image address.
    let base = descriptor - image.descriptor_at;
    let words = image.region(Region::Words).unwrap().at;
    let inits = image.region(Region::Inits).unwrap();
    // SAFETY: word 0's cell is in the image's writable data (Region::Words), 8-aligned; the init
    // cells hold the rebased addresses of the image's initializers, each an `extern "C" fn()`.
    unsafe {
        ((base + words) as *mut u64).write(rust_triple as usize as u64);
        for k in 0..inits.len / 8 {
            let f: extern "C" fn() = core::mem::transmute(((base + inits.at + 8 * k) as *const u64).read() as usize);
            f();
        }
    }
    // SAFETY: `c_entry` is the image's `extern "C" fn() -> i32` (the module's doc).
    let c_entry: extern "C" fn() -> i32 = unsafe { core::mem::transmute(entry) };
    assert_eq!(c_entry(), 26, "7 (tv) + 5 (counter) + 9 (rust_triple(3)) + 5 (strlen)");
    println!("an_x86_64_c_shared_object_loads_and_runs: c_entry 26");
}
