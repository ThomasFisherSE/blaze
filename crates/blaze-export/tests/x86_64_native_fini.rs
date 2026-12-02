//! A C object's term functions (`.fini_array`, what `__attribute__((destructor))` compiles to)
//! run when the program ends, both ways a program loads the image: the loader runs the
//! executable's `DT_FINI_ARRAY` when `exit` is called (`build --release`), and the shared
//! object's when it is unloaded (`run`, `test`; gABI "Initialization and Termination
//! Functions"). The C is hand-assembled x86-64, given as the values the ELF reader makes of a
//! `clang -fPIC -c` object:
//!
//! - `f_note` at 0: `jmp rust_note@PLT` (`R_X86_64_PLT32` to a Rust word);
//! - `f_exit` at 8: `mov $77, %edi; jmp _exit@PLT`, which ends the process with 77 whatever
//!   status `exit` was given.
//!
//! Each case lays the object with one of them as its `.fini_array` entry; the CONTROL lays it
//! with none, and the same program then ends as `main` asked.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use blaze_code::record::{Arch, CodeRecord, CodeView, Site, SiteKind, Symbol};
use blaze_code::x64;
use blaze_export::{CExport, Entry, Function, Panic, Platform, ProgramIn, Tier, check, export, native_so};
use blaze_native::image::{Image, Region};
use blaze_native::layout::{Layout, lay};
use blaze_native::object::{Bind, Def, Object, Reloc, RelocKind, RelocTo, Section, SectionKind, Symbol as CSymbol};
use blaze_native::resolve::{Input, InputKind, Origin, Plan, Pulled, Resolution};
use blaze_own::{AVec, Alloc, Vec};

const ORIGIN: Origin<'static> = Origin { package: "c@0.1.0", file: "libc_fini.a" };

fn a() -> Alloc<'static> {
    Alloc::global()
}

/// The C object's code: `f_note` at 0, `f_exit` at 8 (see the module's doc).
const CODE: [u8; 18] = [
    0xE9, 0, 0, 0, 0, // 0 f_note: jmp rust_note@PLT
    0xCC, 0xCC, 0xCC, // 5
    0xBF, 0x4D, 0, 0, 0, // 8 f_exit: mov $77, %edi
    0xE9, 0, 0, 0, 0, // 13: jmp _exit@PLT
];

/// Which function the object's `.fini_array` names, if any.
#[derive(Clone, Copy)]
enum Fini {
    None,
    Note,
    Exit,
}

/// The C object as the reader gives it, resolved as `resolve::plan` resolves it, and laid.
fn c_image(fini: Fini) -> Image<'static> {
    let r = |section, offset, kind, symbol, addend| Reloc { section, offset, kind, to: RelocTo::Symbol(symbol), addend };
    let mut sections = std::vec![Section { segment: b"", name: b".text", kind: SectionKind::Code, align_log2: 4, bytes: &CODE, size: CODE.len() as u64, relocs: 0..2 }];
    let mut relocs = std::vec![r(0, 1, RelocKind::Branch32, 2, -4), r(0, 14, RelocKind::Branch32, 3, -4)];
    let named = match fini {
        Fini::None => None,
        Fini::Note => Some(0),
        Fini::Exit => Some(1),
    };
    if let Some(symbol) = named {
        sections.push(Section { segment: b"", name: b".fini_array", kind: SectionKind::TermPointers, align_log2: 3, bytes: &[0; 8], size: 8, relocs: 2..3 });
        relocs.push(r(1, 0, RelocKind::Abs64, symbol, 0));
    }
    let symbols = [
        CSymbol { name: b"f_note", def: Def::In { section: 0, offset: 0 }, bind: Bind::Local, hidden: false },
        CSymbol { name: b"f_exit", def: Def::In { section: 0, offset: 8 }, bind: Bind::Local, hidden: false },
        CSymbol { name: b"rust_note", def: Def::Undefined, bind: Bind::Global, hidden: false },
        CSymbol { name: b"_exit", def: Def::Undefined, bind: Bind::Global, hidden: false },
    ];
    let mut object = Object {
        sections: Vec::new_in(a()),
        symbols: Vec::from_array_in(symbols, a()),
        relocs: Vec::new_in(a()),
        unwind: Vec::new_in(a()),
        groups: Vec::new_in(a()),
    };
    object.sections.extend(sections);
    object.relocs.extend(relocs);
    let names: [(&'static [u8], Resolution); 2] = [(b"_exit", Resolution::Import { index: 0, weak: false }), (b"rust_note", Resolution::Rust { word: 0 })];
    let plan = Plan {
        objects: Vec::from_array_in([Pulled { input: 0, member: 0, name: b"fini.o", object }], a()),
        names: Vec::from_array_in(names, a()),
        words: Vec::from_array_in([&b"rust_note"[..]], a()),
        imports: Vec::from_array_in([&b"_exit"[..]], a()),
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

/// The exported program whose `main` calls `exit(26)`, over `image`; its exit status.
fn exported(image: &Image<'_>, name: &str) -> Option<i32> {
    // main: push rbp; mov rbp, rsp; mov edi, 26; call exit.
    let main = rec(&[&[0x55, 0x48, 0x89, 0xE5], &[0xBF, 26, 0, 0, 0], &CALL, &x64::trap(1)], &[(9, "exit")]);
    // rust_note: ret (the word the image names; the executable only links it).
    let note = rec(&[&[0xC3]], &[]);
    let functions = [
        Function { symbol: Symbol::of_name("main"), record: CodeView::read(&main).unwrap(), tier: Tier::Fast },
        Function { symbol: Symbol::of_name("rust_note"), record: CodeView::read(&note).unwrap(), tier: Tier::Fast },
    ];
    let exports = [CExport { name: b"rust_note", symbol: Symbol::of_name("rust_note") }];
    let program = ProgramIn {
        name,
        functions: &functions,
        data: &[],
        entry: Entry::CMain { main: Symbol::of_name("main") },
        panic: Panic::Abort,
        personality: None,
        tls: None,
        profile: None,
        natives: Some(image),
        exports: &exports,
        symbol_names: &[],
    };
    let mut file = Vec::new_in(a());
    export(&program, Platform::LinuxX86_64, &mut file, a()).unwrap_or_else(|e| panic!("the export: {e}"));
    let facts = check::elf(&file[..]).unwrap();
    let finis = image.region(Region::Finis).map_or(0, |r| r.len);
    assert_eq!(facts.fini_array.map(|(_, size)| size), (finis > 0).then_some(finis), "DT_FINI_ARRAY covers the image's Finis");
    run(&file[..], name)
}

/// `exit(26)` runs the executable's `DT_FINI_ARRAY`, whose one entry ends the process with 77.
/// CONTROL: the same program over the object without its `.fini_array` ends 26. Prints
/// `an_exported_programs_term_functions_run_at_exit: 77, without them 26`.
#[test]
fn an_exported_programs_term_functions_run_at_exit() {
    assert_eq!(exported(&c_image(Fini::Exit), "x86-64-fini"), Some(77), "the term function did not run at exit");
    assert_eq!(exported(&c_image(Fini::None), "x86-64-no-fini"), Some(26), "control: no term function, main's status");
    println!("an_exported_programs_term_functions_run_at_exit: 77, without them 26");
}

/// How many times the image's term function reached Rust.
static NOTED: AtomicU32 = AtomicU32::new(0);

extern "C" fn rust_note() {
    NOTED.fetch_add(1, Ordering::SeqCst);
}

unsafe extern "C" {
    fn dlopen(filename: *const core::ffi::c_char, flags: core::ffi::c_int) -> *mut core::ffi::c_void;
    fn dlsym(handle: *mut core::ffi::c_void, symbol: *const core::ffi::c_char) -> *mut core::ffi::c_void;
    fn dlclose(handle: *mut core::ffi::c_void) -> core::ffi::c_int;
    fn dlerror() -> *const core::ffi::c_char;
}

/// Opens the shared object of `fini`'s image `RTLD_NOW`, fills its word with [`rust_note`] as
/// the launcher does, and closes it; how many times the term function noted.
fn loaded_and_closed(fini: Fini, name: &str) -> u32 {
    let image = c_image(fini);
    let mut so = Vec::new_in(a());
    native_so::write(&image, name, &mut so, a()).unwrap_or_else(|e| panic!("the shared object: {e:?}"));
    let path = std::env::temp_dir().join(format!("{name}-{}.so", std::process::id()));
    std::fs::write(&path, &so[..]).unwrap();
    let cpath = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
    const RTLD_NOW: core::ffi::c_int = 2;
    let before = NOTED.load(Ordering::SeqCst);
    // SAFETY: `cpath` is a live NUL-terminated path; the file is the shared object just written.
    let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW) };
    std::fs::remove_file(&path).unwrap();
    if handle.is_null() {
        // SAFETY: after a failed `dlopen`, `dlerror` returns a NUL-terminated message.
        let said = unsafe { std::ffi::CStr::from_ptr(dlerror()) };
        panic!("dlopen refused the x86-64 image: {said:?}");
    }
    // SAFETY: `handle` is live and the name is NUL-terminated.
    let descriptor = unsafe { dlsym(handle, c"__blaze_native_v1".as_ptr()) } as u64;
    assert!(descriptor != 0, "the image exports its descriptor");
    let base = descriptor - image.descriptor_at;
    let words = image.region(Region::Words).unwrap().at;
    // SAFETY: word 0's cell is in the image's writable data (Region::Words), 8-aligned; nothing
    // in the image runs before it is filled (it has no initializers, and the term function runs
    // only at `dlclose` below). `dlclose` unloads it (no other handle, nothing marks it
    // NODELETE), running its `DT_FINI_ARRAY` first.
    unsafe {
        ((base + words) as *mut u64).write(rust_note as usize as u64);
        assert_eq!(dlclose(handle), 0, "dlclose refused the image");
    }
    NOTED.load(Ordering::SeqCst) - before
}

/// Unloading the shared object runs its `DT_FINI_ARRAY`: the term function reaches Rust once.
/// CONTROL: the image without a `.fini_array` notes nothing. Prints
/// `an_x86_64_c_shared_objects_term_functions_run_at_unload: noted 1, without them 0`.
#[test]
fn an_x86_64_c_shared_objects_term_functions_run_at_unload() {
    assert_eq!(loaded_and_closed(Fini::Note, "blaze-x86-64-fini"), 1, "the term function did not run at dlclose");
    assert_eq!(loaded_and_closed(Fini::None, "blaze-x86-64-no-fini"), 0, "control: no term function, nothing noted");
    println!("an_x86_64_c_shared_objects_term_functions_run_at_unload: noted 1, without them 0");
}
