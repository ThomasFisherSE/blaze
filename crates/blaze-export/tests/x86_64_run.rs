//! An exported x86-64 Linux file starts, calls and unwinds on this machine: glibc's
//! `__libc_start_main` runs the exported `_start`'s C main, `main` calls `thrower` through a
//! completed `call` site, `thrower` raises through libgcc_s's `_Unwind_RaiseException`, the
//! unwinder walks out of `thrower` and into `main` by their FDEs (`.eh_frame`, found through
//! `PT_GNU_EH_FRAME`), calls the personality routine the CIE names with the LSDA `main`'s FDE
//! names, and the routine lands at the landing that LSDA's one call site gives: `main` then
//! calls `exit(42)` through its import word. A wrong site completion, a wrong FDE, a wrong
//! personality pointer or a wrong LSDA pointer ends the run another way (an abort from the
//! unwinder, a `SIGSEGV`, or the trap's `SIGILL`).
//!
//! The personality is the hand-written routine of blaze-export's `eh_out_run` test in x86-64
//! (Itanium C++ ABI "Level II", 2.5.2; System V: the context, its fifth argument, in `r8`): in
//! the search phase it answers `_URC_HANDLER_FOUND` (6); in the cleanup phase it reads the
//! first call site's landing pad (the LSDA's offset 12), adds `_Unwind_GetRegionStart`, sets
//! the IP there and answers `_URC_INSTALL_CONTEXT` (7).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::os::unix::fs::PermissionsExt;
use std::time::{Duration, Instant};

use blaze_code::record::{Arch, CodeRecord, CodeView, Site, SiteKind, Space, Symbol, Target};
use blaze_code::unwind::{self, Action, Frame, Row};
use blaze_code::x64;
use blaze_export::{Entry, Function, Panic, Platform, ProgramIn, Tier, check, export};
use blaze_native::Platform as NativePlatform;
use blaze_native::image::Image;
use blaze_native::layout::{Layout, lay};
use blaze_native::libraries::{Library, LibraryKind, Linked, Source, source};
use blaze_native::resolve::{Wanted, plan};
use blaze_own::{AVec, Alloc, Vec};

/// `push rbp; mov rbp, rsp`: the prologue `Frame::X64` describes.
const ENTER: [u8; 4] = [0x55, 0x48, 0x89, 0xE5];
/// `call qword [rip + disp32]` with the field zero: a `RipCall` site's instruction.
const CALL: [u8; 6] = [0xFF, 0x15, 0, 0, 0, 0];

fn sym(name: &str) -> Symbol {
    Symbol::of_name(name)
}

/// A record of `code` whose `RipCall` sites are the call instructions at `calls` (the byte of
/// each `FF 15`), each to a function of the program or, by name, outside it.
fn rec(code: &[&[u8]], calls: &[(u32, Result<Symbol, &str>)], frame: Option<Frame>, rows: &[Row]) -> AVec<'static, u8> {
    let alloc = Alloc::global();
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    for bytes in code {
        r.code.extend_from_slice(bytes);
    }
    for &(at, callee) in calls {
        assert_eq!(r.code[at as usize..at as usize + 2], CALL[..2], "byte {at} starts a call through memory");
        let target = match callee {
            Ok(symbol) => r.target(Target { space: Space::Func, symbol }),
            Err(name) => r.outside(name),
        };
        r.sites.push(Site { at: at + 2, kind: SiteKind::RipCall, target, addend: 0 });
    }
    if let Some(frame) = frame {
        unwind::fill(&mut r, frame, rows).unwrap();
    }
    let mut out = Vec::new_in(alloc);
    r.seal().unwrap().encode(&mut out);
    out
}

fn records() -> [AVec<'static, u8>; 3] {
    // main: call thrower (row: cleanup, landing 17); the normal path exits 1, the landing 42.
    let main = rec(
        &[
            &ENTER,                         // 0
            &CALL,                          // 4: thrower
            &[0xBF, 0x01, 0, 0, 0],         // 10: mov edi, 1
            &[0xEB, 0x05],                  // 15: jmp 22
            &[0xBF, 0x2A, 0, 0, 0],         // 17: mov edi, 42 (the landing)
            &CALL,                          // 22: exit
            &x64::trap(1),                  // 28
        ],
        &[(4, Ok(sym("thrower"))), (22, Err("exit"))],
        Some(Frame::X64_PLAIN),
        &[Row { start: 4, len: 6, landing: 17, action: Action::Cleanup }],
    );
    // thrower: a zeroed 32-byte _Unwind_Exception on the (16-aligned) stack, raised; the trap
    // if it returns.
    let thrower = rec(
        &[
            &ENTER,                               // 0
            &[0x48, 0x83, 0xEC, 0x20],            // 4: sub rsp, 32
            &[0x0F, 0x57, 0xC0],                  // 8: xorps xmm0, xmm0
            &[0x0F, 0x29, 0x04, 0x24],            // 11: movaps [rsp], xmm0
            &[0x0F, 0x29, 0x44, 0x24, 0x10],      // 15: movaps [rsp + 16], xmm0
            &[0x48, 0x89, 0xE7],                  // 20: mov rdi, rsp
            &CALL,                                // 23: _Unwind_RaiseException
            &x64::trap(2),                        // 29
        ],
        &[(23, Err("_Unwind_RaiseException"))],
        Some(Frame::X64_PLAIN),
        &[],
    );
    let personality = rec(
        &[
            &[0x40, 0xF6, 0xC6, 0x01],       // 0: test sil, 1 (_UA_SEARCH_PHASE)
            &[0x75, 0x3A],                   // 4: jne 64
            &[0x53],                         // 6: push rbx
            &[0x41, 0x54],                   // 7: push r12
            &[0x48, 0x83, 0xEC, 0x08],       // 9: sub rsp, 8 (16-aligned at the calls)
            &[0x4C, 0x89, 0xC3],             // 13: mov rbx, r8 (the context)
            &[0x4C, 0x89, 0xC7],             // 16: mov rdi, r8
            &CALL,                           // 19: _Unwind_GetLanguageSpecificData
            &[0x44, 0x8B, 0x60, 0x0C],       // 25: mov r12d, [rax + 12] (cs_lpad)
            &[0x48, 0x89, 0xDF],             // 29: mov rdi, rbx
            &CALL,                           // 32: _Unwind_GetRegionStart
            &[0x49, 0x8D, 0x34, 0x04],       // 38: lea rsi, [r12 + rax]
            &[0x48, 0x89, 0xDF],             // 42: mov rdi, rbx
            &CALL,                           // 45: _Unwind_SetIP
            &[0xB8, 0x07, 0, 0, 0],          // 51: mov eax, 7 (_URC_INSTALL_CONTEXT)
            &[0x48, 0x83, 0xC4, 0x08],       // 56: add rsp, 8
            &[0x41, 0x5C],                   // 60: pop r12
            &[0x5B],                         // 62: pop rbx
            &[0xC3],                         // 63: ret
            &[0xB8, 0x06, 0, 0, 0],          // 64: mov eax, 6 (_URC_HANDLER_FOUND)
            &[0xC3],                         // 69: ret
        ],
        &[(19, Err("_Unwind_GetLanguageSpecificData")), (32, Err("_Unwind_GetRegionStart")), (45, Err("_Unwind_SetIP"))],
        None,
        &[],
    );
    [main, thrower, personality]
}

/// The native image a Rust program's `unwind` crate asks for on Linux (`#[link(name =
/// "gcc_s")]`): libgcc_s's soname alone, planned and laid by blaze-native for x86-64 with no
/// object, so the file's `DT_NEEDED` names the library `_Unwind_RaiseException` lives in.
fn unwinder_image<'a>(libraries: &'a [Linked<'a>]) -> Image<'a> {
    let alloc = Alloc::global();
    let planned = plan(NativePlatform::LinuxX86_64, &[], Wanted { roots: &[], rust: &[], libraries }, blaze_hash::FixedState, alloc)
        .unwrap_or_else(|e| panic!("the plan of libraries alone: {e:?}"));
    lay(&planned, &[], Layout::LINUX_X86_64, alloc).unwrap_or_else(|e| panic!("the layout of libraries alone: {e:?}"))
}

/// `gcc_s` as Linux resolves it: libgcc_s.so.1.
fn gcc_s() -> Linked<'static> {
    match source(NativePlatform::LinuxX86_64, Library { kind: LibraryKind::Dylib, name: "gcc_s" }) {
        Ok(Source::Linked(linked)) => linked,
        other => panic!("`gcc_s` is libgcc_s.so.1 on Linux: {other:?}"),
    }
}

fn run_exported(file: &[u8], name: &str) -> Option<i32> {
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

/// Prints `x86_64_run: the exported program unwound from thrower into main's landing and exited 42`.
#[test]
fn an_exported_x86_64_program_calls_unwinds_and_exits_42() {
    let records = records();
    let names = ["main", "thrower", "personality"];
    let functions: [Function<'_>; 3] = [0, 1, 2].map(|k| Function { symbol: sym(names[k]), record: CodeView::read(&records[k]).unwrap(), tier: Tier::Fast });
    let libraries = [gcc_s()];
    let unwinder = unwinder_image(&libraries);
    let program = ProgramIn {
        name: "x86-64-run",
        functions: &functions,
        data: &[],
        entry: Entry::CMain { main: sym("main") },
        panic: Panic::Unwind,
        personality: Some(sym("personality")),
        tls: None,
        profile: None,
        natives: Some(&unwinder),
        exports: &[],
        symbol_names: &[],
    };
    let mut file = Vec::new_in(Alloc::global());
    export(&program, Platform::LinuxX86_64, &mut file, Alloc::global()).unwrap();
    let facts = check::elf(&file[..]).unwrap();
    assert_eq!(facts.needed, 3, "DT_NEEDED: libc.so.6, libm.so.6 and the image's libgcc_s.so.1");
    let code = run_exported(&file[..], "x86-64-run");
    assert_eq!(code, Some(42), "the exported program ended with {code:?}, not by main's landing");
    println!("x86_64_run: the exported program unwound from thrower into main's landing and exited 42");
}

/// An AArch64 record in an x86-64 file is refused by name, never laid out as x86-64 code.
#[test]
fn an_arm64_record_is_refused_in_an_x86_64_file() {
    let alloc = Alloc::global();
    let mut r = CodeRecord::new_in(alloc);
    r.code.extend_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
    let mut bytes = Vec::new_in(alloc);
    r.seal().unwrap().encode(&mut bytes);
    let functions = [Function { symbol: sym("main"), record: CodeView::read(&bytes).unwrap(), tier: Tier::Fast }];
    let program = ProgramIn {
        name: "x86-64-arch",
        functions: &functions,
        data: &[],
        entry: Entry::CMain { main: sym("main") },
        panic: Panic::Abort,
        personality: None,
        tls: None,
        profile: None,
        natives: None,
        exports: &[],
        symbol_names: &[],
    };
    let mut file = Vec::new_in(alloc);
    let refused = export(&program, Platform::LinuxX86_64, &mut file, alloc).unwrap_err();
    let said = format!("{refused}");
    assert!(said.contains("holds aarch64 code, and the file is x86_64's"), "the refusal names both architectures: {said}");
}
