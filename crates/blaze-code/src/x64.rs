//! The x86-64 instructions a layout completes at a site, and x86-64's trap instruction, in one
//! home (as [`crate::a64`] is AArch64's): the segment's [`crate::image::lay_out`], [`crate::place`]
//! and blaze-export's whole-program layout complete every x86-64 site through these.
//!
//! An x86-64 site is the rip-relative `disp32` field of one instruction that the field ends. In
//! 64-bit mode ModRM `mod = 00, rm = 101` addresses `[rip + disp32]`, `rip` being the address of
//! the next instruction (Intel SDM Vol. 2A 2.2.1.6, "RIP-Relative Addressing"), so the site's
//! `at` is the field's first byte and its displacement counts from `at + 4`. x86-64 has no
//! `adrp` pair: one field reaches plus or minus 2 GiB, and a site whose target is past it is
//! refused by name, never relaxed. The bytes before the field are the instruction's HEAD, which
//! the site's kind fixes and every completion checks before it writes:
//!
//! | kind | instruction | head |
//! |---|---|---|
//! | `RipLoad` | `mov r64, [rip + disp32]`: REX.W 8B /r | `48`/`4C`, `8B`, ModRM `00 rrr 101` |
//! | `RipRelro` | `lea r64, [rip + disp32]`: REX.W 8D /r | `48`/`4C`, `8D`, ModRM `00 rrr 101` |
//! | `RipCall` | `call qword [rip + disp32]`: FF /2 | `FF 15` |
//! | `RipJump` | `jmp qword [rip + disp32]`: FF /4 | `FF 25` |
//!
//! REX.R (`4C`) names `r8`..`r15`; REX.X and REX.B are not consulted by this addressing form and
//! are kept 0 (one encoding of each instruction, so equal code is equal bytes, rule 25).
//!
//! A site reaches its target one of two ways ([`through_word`], [`direct`]):
//!
//! - through a WORD (an import word, a slot word, a GOT entry) holding the target: the field
//!   reaches the word, and the instruction loads it, calls through it or jumps through it;
//! - DIRECTLY, when the layout knows the target's own address: the instruction is rewritten in
//!   place to reach the target itself, keeping its end (so the field still counts from the same
//!   byte) as the System V x86-64 psABI's linker relaxations of `R_X86_64_GOTPCRELX` do (psABI
//!   B.2, "Optimize GOTPCRELX Relocations"): the `mov` becomes `lea` of the same register
//!   (`8B` to `8D`), the `call` becomes `addr32 call rel32` (`67 E8`), the `jmp` becomes `jmp
//!   rel32` after a one-byte `nop` (`90 E9`). A `RipRelro` site is always direct: its target
//!   is the record's own relro byte.
//!
//! THE TRAP. AArch64's `brk #imm16` carries its code in the instruction ([`crate::trap`]); the
//! x86-64 form that does is `ud1 eax, dword [rax + disp32]` (`0F B9 /r`, ModRM `mod = 10, reg =
//! 000, rm = 000`, the code in `disp32`): an undefined-opcode fault (`#UD`, the kernel's
//! `SIGILL`) whose operand no processor reads, so the code is read back from the instruction the
//! program stopped on ([`trap_code`]). `ud2` carries nothing, and `int3` is the debugger's.

use crate::image::ImageError;
use crate::record::{SiteKind, Symbol};

/// The bytes of a `mov`/`lea` site's instruction before its field: REX.W, the opcode, ModRM.
pub const MOV_HEAD: u32 = 3;
/// The bytes of a `call`/`jmp` site's instruction before its field: `FF` and ModRM.
pub const BRANCH_HEAD: u32 = 2;

/// REX.W, and REX.W with REX.R (a register `r8`..`r15` in ModRM.reg).
const REX_W: u8 = 0x48;
const REX_WR: u8 = 0x4C;
/// `mov r64, r/m64`.
pub const MOV: u8 = 0x8B;
/// `lea r64, m`.
pub const LEA: u8 = 0x8D;
/// The group-5 opcode (`call`/`jmp` through memory).
const GROUP5: u8 = 0xFF;
/// ModRM `mod = 00, reg = /2 (call), rm = 101 ([rip + disp32])`.
const MODRM_CALL_RIP: u8 = 0x15;
/// ModRM `mod = 00, reg = /4 (jmp), rm = 101`.
const MODRM_JMP_RIP: u8 = 0x25;
/// ModRM's `mod` and `rm` for `[rip + disp32]`, under the mask [`MODRM_RIP_MASK`].
const MODRM_RIP: u8 = 0x05;
const MODRM_RIP_MASK: u8 = 0xC7;
/// `addr32` (the address-size prefix): `67 E8 rel32` is one 6-byte `call rel32`.
const ADDR32: u8 = 0x67;
/// `call rel32`.
const CALL_REL32: u8 = 0xE8;
/// `jmp rel32`.
const JMP_REL32: u8 = 0xE9;
/// `nop`.
const NOP: u8 = 0x90;

/// What [`rel32`] says when the target is past the field's reach.
pub const REL32_REACH: &str = "a rip-relative disp32 (2 GiB)";

/// The trap instruction's bytes before its code: `ud1 eax, dword [rax + disp32]`.
pub const TRAP_HEAD: [u8; 3] = [0x0F, 0xB9, 0x80];
/// The trap instruction's length: its head and the 32-bit code.
pub const TRAP_LEN: u64 = 7;

/// The trap instruction carrying `code` (the module's doc says the form).
pub const fn trap(code: u32) -> [u8; TRAP_LEN as usize] {
    let c = code.to_le_bytes();
    [TRAP_HEAD[0], TRAP_HEAD[1], TRAP_HEAD[2], c[0], c[1], c[2], c[3]]
}

/// The code of the trap instruction at `at` of `code`, when the bytes there are one.
pub fn trap_code(code: &[u8], at: usize) -> Option<u32> {
    let bytes = code.get(at..)?.first_chunk::<{ TRAP_LEN as usize }>()?;
    (bytes[..3] == TRAP_HEAD).then(|| u32::from_le_bytes([bytes[3], bytes[4], bytes[5], bytes[6]]))
}

/// Whether the bytes before the field at `at` of `code` are the head `kind` says (an AArch64
/// kind never is): what every completion checks, and a record's check before placement
/// (blaze-emit record_check.rs `no_address_word`).
pub fn head_is(code: &[u8], at: u64, kind: SiteKind) -> bool {
    let Ok(at) = usize::try_from(at) else { return false };
    let Some(start) = at.checked_sub(kind.head() as usize) else { return false };
    let Some(head) = code.get(start..at) else { return false };
    match kind {
        SiteKind::RipLoad | SiteKind::RipRelro => {
            let opcode = if kind == SiteKind::RipLoad { MOV } else { LEA };
            matches!(head[0], REX_W | REX_WR) && head[1] == opcode && head[2] & MODRM_RIP_MASK == MODRM_RIP
        }
        SiteKind::RipCall => head == [GROUP5, MODRM_CALL_RIP],
        SiteKind::RipJump => head == [GROUP5, MODRM_JMP_RIP],
        SiteKind::Load | SiteKind::Call | SiteKind::Relro => false,
    }
}

/// What an x86-64 site's instruction is, for the refusal that names it.
const fn want(kind: SiteKind) -> &'static str {
    match kind {
        SiteKind::RipLoad => "mov r64, [rip + disp32]",
        SiteKind::RipRelro => "lea r64, [rip + disp32]",
        SiteKind::RipCall => "call qword [rip + disp32]",
        SiteKind::RipJump => "jmp qword [rip + disp32]",
        SiteKind::Load | SiteKind::Call | SiteKind::Relro => "an x86-64 site (the record's kind is AArch64's)",
    }
}

/// The site's instruction at field offset `at` of `code`, refused unless its head is the one
/// `kind` says (an AArch64 kind is refused too: it is never an x86-64 site).
pub fn expect(code: &[u8], at: u64, kind: SiteKind, symbol: Symbol) -> Result<(), ImageError> {
    match head_is(code, at, kind) {
        true => Ok(()),
        false => Err(ImageError::NotInstruction { symbol, at, want: want(kind) }),
    }
}

/// The `disp32` of a field whose first byte is at address `field`, reaching `to` (it counts
/// from the field's end), or the refusal naming `symbol` when `to` is past 2 GiB either way.
pub fn rel32(field: u64, to: u64, symbol: Symbol) -> Result<u32, ImageError> {
    let delta = i128::from(to) - (i128::from(field) + 4);
    match i32::try_from(delta) {
        Ok(d) => Ok(d.cast_unsigned()),
        Err(_) => Err(ImageError::OutOfReach { symbol, at: field, what: REL32_REACH }),
    }
}

fn write_field(code: &mut [u8], x: u64, value: u32) {
    let x = x as usize;
    code[x..x + 4].copy_from_slice(&value.to_le_bytes());
}

/// Completes the non-relro site of `kind` whose field is at offset `x` of `code` and at address
/// `field` in the run, to load, call or jump through the 8-byte word at address `word`. The
/// caller checked the field lies inside `code`.
pub fn through_word(code: &mut [u8], x: u64, field: u64, kind: SiteKind, word: u64, symbol: Symbol) -> Result<(), ImageError> {
    if kind.is_relro() {
        return Err(ImageError::NotInstruction { symbol, at: x, want: "a site through a word (a relro site reaches its own part)" });
    }
    expect(code, x, kind, symbol)?;
    write_field(code, x, rel32(field, word, symbol)?);
    Ok(())
}

/// Completes the site of `kind` whose field is at offset `x` of `code` and at address `field`
/// in the run, to reach `to` itself: a relro site's `lea` and a load's address (the `mov`
/// rewritten to `lea`), a call or a jump made direct (the module's doc says the bytes).
pub fn direct(code: &mut [u8], x: u64, field: u64, kind: SiteKind, to: u64, symbol: Symbol) -> Result<(), ImageError> {
    expect(code, x, kind, symbol)?;
    let disp = rel32(field, to, symbol)?;
    let at = x as usize;
    match kind {
        SiteKind::RipLoad => code[at - 2] = LEA,
        SiteKind::RipRelro => {}
        SiteKind::RipCall => code[at - 2..at].copy_from_slice(&[ADDR32, CALL_REL32]),
        SiteKind::RipJump => code[at - 2..at].copy_from_slice(&[NOP, JMP_REL32]),
        SiteKind::Load | SiteKind::Call | SiteKind::Relro => unreachable!("`expect` refused an AArch64 kind"),
    }
    write_field(code, x, disp);
    Ok(())
}
