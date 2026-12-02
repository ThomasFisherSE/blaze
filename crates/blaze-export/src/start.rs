//! The start of an exported file: what the platform's loader calls, made as code records of the
//! same form as every function's, so the layout places and completes them like any other.
//!
//! - macOS: dyld calls `LC_MAIN`'s entry as `int main(int argc, char **argv, char **envp, char
//!   **apple)` and passes what it returns to `exit` (`<mach-o/loader.h>`, `entry_point_command`).
//!   A `CMain` program's `main` is that entry itself; the other forms get a wrapper.
//! - Linux: the kernel and `ld-linux-aarch64.so.1` jump to `e_entry` with `sp` at `argc` and the
//!   loader's finalizer in `x0` (the AArch64 ELF ABI's process start). `_start` hands glibc's
//!   `__libc_start_main(main, argc, argv, init, fini, rtld_fini, stack_end)` the C-style main:
//!   `main` itself for `CMain`, else the same wrapper as macOS's. Its order of arguments is
//!   glibc's sysdeps/aarch64/start.S's (to verify by the Linux run test).
//! - Linux on x86-64: the same, with `rsp` at `argc` and the finalizer in `rdx` (System V
//!   AMD64 psABI 3.4.1), the start glibc's sysdeps/x86_64/start.S's instruction for
//!   instruction ([`x64::START`]).
//!
//! The wrapper for `RustMain` calls `main` and returns 0; for `LangStart` it calls
//! `lang_start(main, argc, argv, sigpipe)` and returns its value. `sigpipe` is 0, the library's
//! `sigpipe::DEFAULT` (to verify against the pinned library's library/std/src/rt.rs and
//! sys/pal/unix: the value the compiler passes when no `#[unix_sigpipe]` is written).

use blaze_code::record::{Arch, CodeRecord, CodeView, Site, SiteKind, Space, Symbol, Target};
use blaze_ids::Hasher;
use blaze_own::{AVec, Alloc, Vec};

use crate::error::ExportError;
use crate::input::{Entry, Platform, TlsRuntime};

const START_DOMAIN: &str = "blaze-export start 1";

const STP_FP_LR: u32 = 0xA9BF_7BFD; // stp x29, x30, [sp, #-16]!
const STP_FP_LR_32: u32 = 0xA9BE_7BFD; // stp x29, x30, [sp, #-32]!
const STP_FP_LR_48: u32 = 0xA9BD_7BFD; // stp x29, x30, [sp, #-48]!
const MOV_FP_SP: u32 = 0x9100_03FD; // mov x29, sp
const LDP_FP_LR: u32 = 0xA8C1_7BFD; // ldp x29, x30, [sp], #16
const LDP_FP_LR_32: u32 = 0xA8C2_7BFD; // ldp x29, x30, [sp], #32
const LDP_FP_LR_48: u32 = 0xA8C3_7BFD; // ldp x29, x30, [sp], #48
const STP_X0_X1_SP_16: u32 = 0xA901_07E0; // stp x0, x1, [sp, #16]
const STP_X2_X3_SP_32: u32 = 0xA902_0FE2; // stp x2, x3, [sp, #32]
const LDP_X0_X1_SP_16: u32 = 0xA941_07E0; // ldp x0, x1, [sp, #16]
const LDP_X1_X2_SP_16: u32 = 0xA941_0BE1; // ldp x1, x2, [sp, #16]
const LDP_X2_X3_SP_32: u32 = 0xA942_0FE2; // ldp x2, x3, [sp, #32]
const RET: u32 = 0xD65F_03C0;
const MOV_W0_0: u32 = 0x5280_0000; // mov w0, #0
const MOV_W3_0: u32 = 0x5280_0003; // mov w3, #0
const MOV_X2_X1: u32 = 0xAA01_03E2; // mov x2, x1
const SXTW_X1_W0: u32 = 0x9340_7C01; // sxtw x1, w0 (sign-extend C `int argc` to `isize`)
const SXTW_X1_W1: u32 = 0x9340_7C21; // sxtw x1, w1 (sign-extend C `int argc` to `isize`)
const ADRP_X0: u32 = 0x9000_0000; // adrp x0, _
const LDR_X0: u32 = 0xF940_0000; // ldr x0, [x0, _]
const ADRP_X1: u32 = 0x9000_0001; // adrp x1, _
const LDR_X1: u32 = 0xF940_0021; // ldr x1, [x1, _]
const LDR_X1_X0: u32 = 0xF940_0001; // ldr x1, [x0]
const LSL_X1_3: u32 = 0xD37D_F021; // lsl x1, x1, #3 (ubfm x1, x1, #61, #60)
const STR_X1_X0_8: u32 = 0xF900_0401; // str x1, [x0, #8]
const CBZ_W0_8: u32 = 0x3400_0040; // cbz w0, +8
const BRK_KEY_CREATE_FAILED: u32 = 0xD420_0000 | (blaze_code::trap::KEY_CREATE_FAILED << 5);
const ADRP_X16: u32 = 0x9000_0010; // adrp x16, _
const LDR_X16: u32 = 0xF940_0210; // ldr x16, [x16, _]
const BLR_X16: u32 = 0xD63F_0200; // blr x16
const MOV_X29_0: u32 = 0xD280_001D; // mov x29, #0
const MOV_X30_0: u32 = 0xD280_001E; // mov x30, #0
const MOV_X5_X0: u32 = 0xAA00_03E5; // mov x5, x0 (the loader's finalizer)
const LDR_X1_SP: u32 = 0xF940_03E1; // ldr x1, [sp] (argc)
const ADD_X2_SP_8: u32 = 0x9100_23E2; // add x2, sp, #8 (argv)
const MOV_X6_SP: u32 = 0x9100_03E6; // mov x6, sp (stack_end)
const MOV_X3_0: u32 = 0xD280_0003; // mov x3, #0 (init: none)
const MOV_X4_0: u32 = 0xD280_0004; // mov x4, #0 (fini: none)
const BRK_0: u32 = 0xD420_0000; // brk #0: `__libc_start_main` never returns

/// The start's records, encoded, and the one the loader enters.
pub struct Start<'a> {
    /// Each made record's symbol and encoded bytes, read with [`CodeView::read`].
    pub records: AVec<'a, (Symbol, AVec<'a, u8>)>,
    /// What the file's entry is: a made record's symbol, or the program's `main` itself.
    pub entry: Symbol,
    /// On macOS, when the program uses Rust thread-locals, the `__mod_init_func` initializer
    /// symbol (`tls_init`) that creates the pthread key and writes `DESC.root` before `main` and
    /// before any native static constructors. `None` when there is no TLS or on Linux (where the
    /// start wrapper calls `tls_init` directly).
    pub tls_init: Option<Symbol>,
}

impl<'a> Start<'a> {
    /// The made records as functions to place, read in place.
    pub fn views(&self) -> impl Iterator<Item = (Symbol, CodeView<'_>)> {
        self.records.iter().map(|(symbol, bytes)| match CodeView::read(bytes) {
            Ok(view) => (*symbol, view),
            Err(_) => unreachable!("a start record was sealed and encoded by `start` just now"),
        })
    }
}

/// The symbol of a made start record: its own domain, so no program symbol can equal it.
pub fn start_symbol(what: &str) -> Symbol {
    Symbol(Hasher::new(START_DOMAIN).update(what.as_bytes()).finish().0)
}

fn func(symbol: Symbol) -> Target {
    Target { space: Space::Func, symbol }
}

/// AArch64 code of `insts` with sites `(at, kind, target)` and a call of the C name `outside`,
/// sealed and encoded.
fn made<'a>(insts: &[u32], sites: &[(u32, SiteKind, Target)], outside: Option<(u32, &str)>, alloc: Alloc<'a>) -> Result<AVec<'a, u8>, ExportError> {
    let mut code: AVec<'_, u8> = Vec::with_capacity_in(4 * insts.len(), alloc);
    for &inst in insts {
        code.extend_from_slice(&inst.to_le_bytes());
    }
    made_of(Arch::Arm64, &code, sites, outside.map(|(at, name)| (at, SiteKind::Call, name)), alloc)
}

/// `arch`'s code `code` with sites `(at, kind, target)` and one of the C name `outside`,
/// sealed and encoded.
fn made_of<'a>(
    arch: Arch,
    code: &[u8],
    sites: &[(u32, SiteKind, Target)],
    outside: Option<(u32, SiteKind, &str)>,
    alloc: Alloc<'a>,
) -> Result<AVec<'a, u8>, ExportError> {
    let mut r = CodeRecord::for_arch(arch, alloc);
    r.code.extend_from_slice(code);
    for &(at, kind, target) in sites {
        let index = r.target(target);
        r.sites.push(Site { at, kind, target: index, addend: 0 });
    }
    if let Some((at, kind, name)) = outside {
        let index = r.outside(name);
        r.sites.push(Site { at, kind, target: index, addend: 0 });
    }
    let sealed = r.seal().map_err(ExportError::StartRecord)?;
    let mut out = Vec::new_in(alloc);
    sealed.encode(&mut out);
    Ok(out)
}

/// The x86-64 start records' instructions (System V AMD64 psABI 3.4.1, "Initial Stack and
/// Register State"; glibc sysdeps/x86_64/start.S), each with the offsets of its sites' `disp32`
/// fields. `push rbp; mov rbp, rsp` heads every record that calls, so `rsp` is 16-aligned at
/// its calls; none describes a frame (as the AArch64 records do not).
mod x64 {
    /// `push rbp; mov rbp, rsp`.
    pub(super) const ENTER: [u8; 4] = [0x55, 0x48, 0x89, 0xE5];
    /// `pop rbp; ret`.
    pub(super) const LEAVE: [u8; 2] = [0x5D, 0xC3];
    /// `call qword [rip + disp32]` with its field zero: a `RipCall` site's instruction.
    pub(super) const CALL: [u8; 6] = [0xFF, 0x15, 0, 0, 0, 0];
    /// `mov rdi, [rip + disp32]`, `mov rsi, [rip + disp32]`: `RipLoad` sites' instructions.
    pub(super) const LOAD_RDI: [u8; 7] = [0x48, 0x8B, 0x3D, 0, 0, 0, 0];
    pub(super) const LOAD_RSI: [u8; 7] = [0x48, 0x8B, 0x35, 0, 0, 0, 0];
    /// `mov rdx, rsi; movsxd rsi, edi`: `argv` to the third argument, C's `int argc` extended to
    /// `isize` in the second.
    pub(super) const ARGV_ARGC: [u8; 6] = [0x48, 0x89, 0xF2, 0x48, 0x63, 0xF7];
    /// `xor ecx, ecx`: `sigpipe` 0; `xor eax, eax`: `main`'s 0.
    pub(super) const ZERO_ECX: [u8; 2] = [0x31, 0xC9];
    pub(super) const ZERO_EAX: [u8; 2] = [0x31, 0xC0];
    /// `test eax, eax; je +7` (over a 7-byte trap).
    pub(super) const UNLESS_ZERO: [u8; 4] = [0x85, 0xC0, 0x74, 0x07];
    /// The process start, before `main`'s load: `xor ebp, ebp` (the outermost frame); `mov r9,
    /// rdx` (the loader's finalizer: `rtld_fini`); `pop rsi` (`argc`); `mov rdx, rsp` (`argv`);
    /// `and rsp, -16; push rax; push rsp` (`stack_end`, the seventh argument, with `rsp`
    /// 16-aligned at the call); `xor r8d, r8d` (`fini`); `xor ecx, ecx` (`init`).
    pub(super) const START: [u8; 20] =
        [0x31, 0xED, 0x49, 0x89, 0xD1, 0x5E, 0x48, 0x89, 0xE2, 0x48, 0x83, 0xE4, 0xF0, 0x50, 0x54, 0x45, 0x31, 0xC0, 0x31, 0xC9];
}

/// x86-64 code assembled from pieces, each site's field offset taken where its piece goes.
struct X64Code<'a> {
    code: AVec<'a, u8>,
}

impl<'a> X64Code<'a> {
    fn new_in(alloc: Alloc<'a>) -> X64Code<'a> {
        X64Code { code: Vec::with_capacity_in(64, alloc) }
    }

    fn put(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    /// Puts a site's instruction (its field last, four bytes): the field's offset.
    fn site(&mut self, bytes: &[u8]) -> u32 {
        self.put(bytes);
        (self.code.len() - 4) as u32
    }
}

fn static_target(symbol: Symbol) -> Target {
    Target { space: Space::Static, symbol }
}

/// The thread-local startup initializer: calls `pthread_key_create(&DESC.key, ender)`, traps on
/// failure (`KEY_CREATE_FAILED`), and on macOS writes `DESC.root = DESC.key * 8` (on Linux,
/// `DESC.root` is statically initialized to the `PT_TLS` root offset with `ROOT_OWN` set).
fn tls_init_record<'a>(tls: TlsRuntime, platform: Platform, alloc: Alloc<'a>) -> Result<AVec<'a, u8>, ExportError> {
    let desc = static_target(tls.descriptor);
    let ender = func(tls.ender);
    match platform {
        Platform::MacosArm64 => {
            let code = [
                STP_FP_LR,             // 0
                MOV_FP_SP,             // 4
                ADRP_X0,               // 8: &DESC
                LDR_X0,                // 12
                ADRP_X1,               // 16: &ender
                LDR_X1,                // 20
                ADRP_X16,              // 24: pthread_key_create
                LDR_X16,               // 28
                BLR_X16,               // 32
                CBZ_W0_8,              // 36
                BRK_KEY_CREATE_FAILED, // 40
                ADRP_X0,               // 44: &DESC
                LDR_X0,                // 48
                LDR_X1_X0,             // 52: x1 = DESC.key
                LSL_X1_3,              // 56: x1 = key * 8
                STR_X1_X0_8,           // 60: DESC.root = key * 8
                LDP_FP_LR,             // 64
                RET,                   // 68
            ];
            let sites = [(8, SiteKind::Load, desc), (16, SiteKind::Load, ender), (44, SiteKind::Load, desc)];
            made(&code, &sites, Some((24, "pthread_key_create")), alloc)
        }
        Platform::LinuxArm64 => {
            let code = [
                STP_FP_LR,             // 0
                MOV_FP_SP,             // 4
                ADRP_X0,               // 8: &DESC
                LDR_X0,                // 12
                ADRP_X1,               // 16: &ender
                LDR_X1,                // 20
                ADRP_X16,              // 24: pthread_key_create
                LDR_X16,               // 28
                BLR_X16,               // 32
                CBZ_W0_8,              // 36
                BRK_KEY_CREATE_FAILED, // 40
                LDP_FP_LR,             // 44
                RET,                   // 48
            ];
            let sites = [(8, SiteKind::Load, desc), (16, SiteKind::Load, ender)];
            made(&code, &sites, Some((24, "pthread_key_create")), alloc)
        }
        Platform::LinuxX86_64 => {
            // pthread_key_create(&DESC.key, ender); a nonzero answer traps.
            let mut c = X64Code::new_in(alloc);
            c.put(&x64::ENTER);
            let desc_at = c.site(&x64::LOAD_RDI);
            let ender_at = c.site(&x64::LOAD_RSI);
            let create_at = c.site(&x64::CALL);
            c.put(&x64::UNLESS_ZERO);
            c.put(&blaze_code::x64::trap(blaze_code::trap::KEY_CREATE_FAILED));
            c.put(&x64::LEAVE);
            let sites = [(desc_at, SiteKind::RipLoad, desc), (ender_at, SiteKind::RipLoad, ender)];
            made_of(Arch::X86_64, &c.code, &sites, Some((create_at, SiteKind::RipCall, "pthread_key_create")), alloc)
        }
        Platform::Wasm64 => Err(ExportError::Wasm64RequiresWasmProgram),
    }
}

/// [`wrapper`] in x86-64's instructions: the same forms, System V's registers (`argc` in `edi`,
/// `argv` in `rsi`; `lang_start(main, argc, argv, sigpipe)` in `rdi`, `rsi`, `rdx`, `ecx`). The
/// `init` call keeps the C arguments on the stack across it, an even count of pushes.
fn x64_wrapper<'a>(entry: Entry, init: Option<Symbol>, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, ExportError> {
    let mut c = X64Code::new_in(alloc);
    let mut sites: AVec<'_, (u32, SiteKind, Target)> = Vec::with_capacity_in(3, alloc);
    c.put(&x64::ENTER);
    match (entry, init) {
        (Entry::CMain { .. }, None) => return Ok(None),
        (Entry::Hosted { start }, _) => return Err(ExportError::Hosted { start }),
        (Entry::CMain { main }, Some(init)) => {
            // push rdi; push rsi; push rdx; push rcx; the call; and back.
            c.put(&[0x57, 0x56, 0x52, 0x51]);
            sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(init)));
            c.put(&[0x59, 0x5A, 0x5E, 0x5F]);
            sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(main)));
        }
        (Entry::RustMain { main }, init) => {
            if let Some(init) = init {
                sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(init)));
            }
            sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(main)));
            c.put(&x64::ZERO_EAX);
        }
        (Entry::LangStart { lang_start, main }, init) => {
            if let Some(init) = init {
                // push rdi; push rsi; the call; pop rsi; pop rdi.
                c.put(&[0x57, 0x56]);
                sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(init)));
                c.put(&[0x5E, 0x5F]);
            }
            c.put(&x64::ARGV_ARGC);
            sites.push((c.site(&x64::LOAD_RDI), SiteKind::RipLoad, func(main)));
            c.put(&x64::ZERO_ECX);
            sites.push((c.site(&x64::CALL), SiteKind::RipCall, func(lang_start)));
        }
    }
    c.put(&x64::LEAVE);
    made_of(Arch::X86_64, &c.code, &sites, None, alloc).map(Some)
}

/// The wrapper with dyld's (and `__libc_start_main`'s) C main signature, for the forms that need
/// one; `None` for `CMain` with no `init` call, whose `main` is that already.
fn wrapper<'a>(entry: Entry, init: Option<Symbol>, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, ExportError> {
    match (entry, init) {
        (Entry::CMain { .. }, None) => Ok(None),
        (Entry::CMain { main }, Some(init)) => {
            let code = [
                STP_FP_LR_48,    // 0
                MOV_FP_SP,       // 4
                STP_X0_X1_SP_16, // 8
                STP_X2_X3_SP_32, // 12
                ADRP_X16,        // 16: init
                LDR_X16,         // 20
                BLR_X16,         // 24
                LDP_X0_X1_SP_16, // 28
                LDP_X2_X3_SP_32, // 32
                ADRP_X16,        // 36: main
                LDR_X16,         // 40
                BLR_X16,         // 44
                LDP_FP_LR_48,    // 48
                RET,             // 52
            ];
            let sites = [(16, SiteKind::Call, func(init)), (36, SiteKind::Call, func(main))];
            made(&code, &sites, None, alloc).map(Some)
        }
        (Entry::Hosted { start }, _) => Err(ExportError::Hosted { start }),
        (Entry::RustMain { main }, None) => {
            let code = [STP_FP_LR, MOV_FP_SP, ADRP_X16, LDR_X16, BLR_X16, MOV_W0_0, LDP_FP_LR, RET];
            made(&code, &[(8, SiteKind::Call, func(main))], None, alloc).map(Some)
        }
        (Entry::RustMain { main }, Some(init)) => {
            let code = [
                STP_FP_LR, // 0
                MOV_FP_SP, // 4
                ADRP_X16,  // 8: init
                LDR_X16,   // 12
                BLR_X16,   // 16
                ADRP_X16,  // 20: main
                LDR_X16,   // 24
                BLR_X16,   // 28
                MOV_W0_0,  // 32
                LDP_FP_LR, // 36
                RET,       // 40
            ];
            let sites = [(8, SiteKind::Call, func(init)), (20, SiteKind::Call, func(main))];
            made(&code, &sites, None, alloc).map(Some)
        }
        (Entry::LangStart { lang_start, main }, None) => {
            let code = [
                STP_FP_LR, MOV_FP_SP, MOV_X2_X1, SXTW_X1_W0, ADRP_X0, LDR_X0, MOV_W3_0, ADRP_X16, LDR_X16, BLR_X16, LDP_FP_LR, RET,
            ];
            let sites = [(16, SiteKind::Load, func(main)), (28, SiteKind::Call, func(lang_start))];
            made(&code, &sites, None, alloc).map(Some)
        }
        (Entry::LangStart { lang_start, main }, Some(init)) => {
            let code = [
                STP_FP_LR_32,    // 0
                MOV_FP_SP,       // 4
                STP_X0_X1_SP_16, // 8
                ADRP_X16,        // 12: init
                LDR_X16,         // 16
                BLR_X16,         // 20
                LDP_X1_X2_SP_16, // 24: x1 = argc (w1 valid), x2 = argv
                SXTW_X1_W1,      // 28: sign-extend C `int argc` to `isize`
                ADRP_X0,         // 32: main
                LDR_X0,          // 36
                MOV_W3_0,        // 40: sigpipe = 0
                ADRP_X16,        // 44: lang_start
                LDR_X16,         // 48
                BLR_X16,         // 52
                LDP_FP_LR_32,    // 56
                RET,             // 60
            ];
            let sites = [(12, SiteKind::Call, func(init)), (32, SiteKind::Load, func(main)), (44, SiteKind::Call, func(lang_start))];
            made(&code, &sites, None, alloc).map(Some)
        }
    }
}

/// The program's `main`, by entry form.
pub fn main_of(entry: Entry) -> Symbol {
    match entry {
        Entry::RustMain { main } | Entry::CMain { main } | Entry::LangStart { main, .. } => main,
        Entry::Hosted { start } => start,
    }
}

/// The start records `entry` needs on `platform`.
pub fn start<'a>(entry: Entry, tls: Option<TlsRuntime>, platform: Platform, alloc: Alloc<'a>) -> Result<Start<'a>, ExportError> {
    let mut records: AVec<'a, (Symbol, AVec<'a, u8>)> = Vec::new_in(alloc);
    let mut tls_init_mod = None;
    let mut wrapper_init = None;
    if let Some(tls) = tls {
        let init_sym = start_symbol("tls_init");
        records.push((init_sym, tls_init_record(tls, platform, alloc)?));
        match platform {
            Platform::MacosArm64 => tls_init_mod = Some(init_sym),
            Platform::LinuxArm64 | Platform::LinuxX86_64 => wrapper_init = Some(init_sym),
            Platform::Wasm64 => return Err(ExportError::Wasm64RequiresWasmProgram),
        }
    }
    let wrapper_symbol = start_symbol("wrapper");
    let wrapped = match platform {
        Platform::LinuxX86_64 => x64_wrapper(entry, wrapper_init, alloc)?,
        Platform::MacosArm64 | Platform::LinuxArm64 | Platform::Wasm64 => wrapper(entry, wrapper_init, alloc)?,
    };
    let c_main = match wrapped {
        Some(bytes) => {
            records.push((wrapper_symbol, bytes));
            wrapper_symbol
        }
        None => main_of(entry),
    };
    let entry = match platform {
        Platform::MacosArm64 => c_main,
        Platform::LinuxArm64 => {
            let code = [
                MOV_X29_0, MOV_X30_0, MOV_X5_X0, LDR_X1_SP, ADD_X2_SP_8, MOV_X6_SP, ADRP_X0, LDR_X0, MOV_X3_0, MOV_X4_0, ADRP_X16,
                LDR_X16, BLR_X16, BRK_0,
            ];
            let bytes = made(&code, &[(24, SiteKind::Load, func(c_main))], Some((40, "__libc_start_main")), alloc)?;
            let symbol = start_symbol("_start");
            records.push((symbol, bytes));
            symbol
        }
        Platform::LinuxX86_64 => {
            // __libc_start_main(main, argc, argv, init, fini, rtld_fini, stack_end), which
            // never returns: a trap after it.
            let mut c = X64Code::new_in(alloc);
            c.put(&x64::START);
            let main_at = c.site(&x64::LOAD_RDI);
            let call_at = c.site(&x64::CALL);
            c.put(&blaze_code::x64::trap(0));
            let sites = [(main_at, SiteKind::RipLoad, func(c_main))];
            let bytes = made_of(Arch::X86_64, &c.code, &sites, Some((call_at, SiteKind::RipCall, "__libc_start_main")), alloc)?;
            let symbol = start_symbol("_start");
            records.push((symbol, bytes));
            symbol
        }
        Platform::Wasm64 => return Err(ExportError::Wasm64RequiresWasmProgram),
    };
    Ok(Start { records, entry, tls_init: tls_init_mod })
}
