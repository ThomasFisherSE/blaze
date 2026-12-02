//! x86-64 records: the architecture byte, the rip-relative sites placed alone and in a
//! segment, their direct forms, and the `ud1` trap. Each test prints the line its doc comment
//! names.

use blaze_own::{AVec, Alloc, Vec};

use crate::image::{ImageError, Kind, Member, lay_out};
use crate::place::{At, PlaceError, Words, place};
use crate::record::{
    Arch, CodeRecord, CodeView, DecodeError, NO_TARGET, RecordError, Site, SiteKind, Space, Symbol, Target, TrapKind, TrapRow, Held,
};
use crate::x64::{TRAP_LEN, trap, trap_code};

/// `call qword [rip + 0]`.
const CALL: [u8; 6] = [0xFF, 0x15, 0, 0, 0, 0];
/// `jmp qword [rip + 0]`.
const JMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
/// `mov r9, [rip + 0]` (REX.WR: r9 is 8 + 1).
const MOV_R9: [u8; 7] = [0x4C, 0x8B, 0x0D, 0, 0, 0, 0];
/// `lea rax, [rip + 0]`.
const LEA_RAX: [u8; 7] = [0x48, 0x8D, 0x05, 0, 0, 0, 0];
const RET: u8 = 0xC3;

/// The run's words in these tests: slot words at `TABLE`, thunk words after them, the code 1 GiB
/// on (inside `disp32`'s 2 GiB).
const TABLE: u64 = 0x1_0000_0000;
const THUNK_WORDS: u64 = TABLE + 0x1_0000;
const CODE: u64 = TABLE + 0x4000_0000;

fn func(name: &str) -> Target {
    Target { space: Space::Func, symbol: Symbol::of_name(name) }
}

struct Table {
    /// Past `disp32`'s reach: 4 GiB on.
    far: bool,
}

impl Words for Table {
    fn word(&mut self, target: Target, call: bool) -> Result<u64, ImageError> {
        let index = match target {
            t if t == func("f") => 0,
            t if t == func("g") => 1,
            _ => return Err(ImageError::Unbound { target }),
        };
        let base = match (self.far, call) {
            (true, _) => TABLE + (4 << 30),
            (false, true) => TABLE,
            (false, false) => THUNK_WORDS,
        };
        Ok(base + 8 * index)
    }

    fn value(&mut self, _: Target) -> Result<u64, ImageError> {
        unreachable!("the test's record has no relro word naming a target")
    }
}

/// `call [rip + f]` (field at 2), `mov r9, [rip + g]` (field at 9), `lea rax, [rip + relro 8]`
/// (field at 16), `jmp [rip + f]` (field at 22), `ret`, then a trap; 16 bytes of relro.
fn record(alloc: Alloc<'static>) -> AVec<'static, u8> {
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    for bytes in [&CALL[..], &MOV_R9, &LEA_RAX, &JMP, &[RET]] {
        r.code.extend_from_slice(bytes);
    }
    r.code.extend_from_slice(&trap(crate::trap::UNREACHABLE));
    r.relro.extend_from_slice(&[0; 16]);
    let f = r.target(func("f"));
    let g = r.target(func("g"));
    r.sites.push(Site { at: 2, kind: SiteKind::RipCall, target: f, addend: 0 });
    r.sites.push(Site { at: 9, kind: SiteKind::RipLoad, target: g, addend: 0 });
    r.sites.push(Site { at: 16, kind: SiteKind::RipRelro, target: NO_TARGET, addend: 8 });
    r.sites.push(Site { at: 22, kind: SiteKind::RipJump, target: f, addend: 0 });
    r.traps.push(TrapRow { at: 27, kind: TrapKind::BodyEnd, site: None, held: Held::Reg(15), subject: None });
    let mut out = Vec::new_in(alloc);
    r.seal().unwrap().encode(&mut out);
    out
}

fn disp(code: &[u8], field: usize) -> i64 {
    i64::from(i32::from_le_bytes([code[field], code[field + 1], code[field + 2], code[field + 3]]))
}

/// Where the field at `field` of code placed at `base` reaches.
fn reached(code: &[u8], base: u64, field: usize) -> u64 {
    (base as i64 + field as i64 + 4 + disp(code, field)) as u64
}

/// Prints `x64: the head's byte 14 reads back as x86-64, an AArch64 record's stays 0`.
#[test]
fn the_architecture_is_in_the_head() {
    let alloc = blaze_own::testing::heap().alloc();
    let bytes = record(alloc);
    assert_eq!(bytes[14], Arch::X86_64 as u8);
    let view = CodeView::read(&bytes).unwrap();
    assert_eq!(view.arch(), Arch::X86_64);
    assert_eq!(view.site(0).kind, SiteKind::RipCall);
    let mut arm = Vec::new_in(alloc);
    CodeRecord::new_in(alloc).seal().unwrap().encode(&mut arm);
    assert_eq!(arm[14], 0, "an AArch64 record's bytes are what they were before the field");
    assert_eq!(CodeView::read(&arm).unwrap().arch(), Arch::Arm64);
    let mut unknown = arm.clone();
    unknown[14] = 2;
    assert_eq!(CodeView::read(&unknown).err(), Some(DecodeError::Arch { byte: 2 }));
    println!("x64: the head's byte 14 reads back as x86-64, an AArch64 record's stays 0");
}

/// Prints `x64: an AArch64 site in an x86-64 record is refused at the seal and at the read`.
#[test]
fn a_site_of_the_other_architecture_is_refused() {
    let alloc = blaze_own::testing::heap().alloc();
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    r.code.extend_from_slice(&[0; 12]);
    let f = r.target(func("f"));
    r.sites.push(Site { at: 0, kind: SiteKind::Call, target: f, addend: 0 });
    assert_eq!(r.seal().err(), Some(RecordError::SiteArch { at: 0, kind: SiteKind::Call, arch: Arch::X86_64 }));
    let mut r = CodeRecord::new_in(alloc);
    r.code.extend_from_slice(&CALL);
    let f = r.target(func("f"));
    r.sites.push(Site { at: 2, kind: SiteKind::RipCall, target: f, addend: 0 });
    assert_eq!(r.seal().err(), Some(RecordError::SiteArch { at: 2, kind: SiteKind::RipCall, arch: Arch::Arm64 }));
    // The read refuses it too: flip a sealed x86-64 record's byte to AArch64's.
    let mut bytes = record(alloc);
    bytes[14] = Arch::Arm64 as u8;
    assert!(matches!(CodeView::read(&bytes), Err(DecodeError::SiteArch { row: 0, kind: SiteKind::RipCall, arch: Arch::Arm64 })));
    // A field with no room for its instruction's head before it.
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    r.code.extend_from_slice(&LEA_RAX);
    r.relro.extend_from_slice(&[0; 8]);
    r.sites.push(Site { at: 2, kind: SiteKind::RipRelro, target: NO_TARGET, addend: 0 });
    assert_eq!(r.seal().err(), Some(RecordError::SiteMisaligned { at: 2 }));
    println!("x64: an AArch64 site in an x86-64 record is refused at the seal and at the read");
}

/// Prints `x64: call and jmp reach f's slot word, mov g's thunk word, lea its relro byte 8`.
#[test]
fn a_placed_record_reaches_the_run_words() {
    let alloc = blaze_own::testing::heap().alloc();
    let bytes = record(alloc);
    let view = CodeView::read(&bytes).unwrap();
    let at = At { code: CODE + 0x40, relro: CODE + 0x8000 };
    let mut code = [0u8; 34];
    let mut relro = [0u8; 16];
    place(&view, Symbol::of_name("h"), at, &mut Table { far: false }, &mut code, &mut relro).unwrap();
    assert_eq!(reached(&code, at.code, 2), TABLE, "the call goes through f's slot word");
    assert_eq!(reached(&code, at.code, 9), THUNK_WORDS + 8, "the load reads g's thunk word, never a slot");
    assert_eq!(reached(&code, at.code, 16), at.relro + 8, "the lea reaches its relro byte");
    assert_eq!(reached(&code, at.code, 22), TABLE, "the tail call goes through f's slot word");
    assert_eq!(&code[..2], &CALL[..2], "the call's head stands");
    assert_eq!(&code[6..9], &MOV_R9[..3], "the mov's head stands");
    assert_eq!(trap_code(&code, 27), Some(crate::trap::UNREACHABLE));
    println!("x64: call and jmp reach f's slot word, mov g's thunk word, lea its relro byte 8");
}

/// Prints `x64: a word 4 GiB away is refused by name, and so is a field whose head is not its kind's`.
#[test]
fn out_of_reach_and_wrong_heads_are_refused() {
    let alloc = blaze_own::testing::heap().alloc();
    let bytes = record(alloc);
    let view = CodeView::read(&bytes).unwrap();
    let at = At { code: CODE, relro: CODE + 0x8000 };
    let (mut code, mut relro) = ([0u8; 34], [0u8; 16]);
    let h = Symbol::of_name("h");
    let error = place(&view, h, at, &mut Table { far: true }, &mut code, &mut relro).unwrap_err();
    // The refusal names the field's address, as an `adrp`'s names the instruction's.
    assert!(matches!(error, PlaceError::Site(ImageError::OutOfReach { symbol, at: field, .. }) if symbol == h && field == CODE + 2), "{error:?}");
    // The call's bytes changed to a `jmp`'s: the site is not the instruction it says.
    let mut changed = bytes.clone();
    let code_start = 64;
    changed[code_start + 1] = 0x25;
    let view = CodeView::read(&changed).unwrap();
    let error = place(&view, h, at, &mut Table { far: false }, &mut code, &mut relro).unwrap_err();
    assert!(matches!(error, PlaceError::Site(ImageError::NotInstruction { at: 2, .. })), "{error:?}");
    println!("x64: a word 4 GiB away is refused by name, and so is a field whose head is not its kind's");
}

/// Prints `x64: in a bundle, a call of a member is addr32 call rel32, a load of one lea, a jump nop; jmp rel32`.
#[test]
fn a_bundle_reaches_its_own_functions_directly() {
    let alloc = blaze_own::testing::heap().alloc();
    let h = record(alloc);
    // `f` and `g` placed in the same bundle: one `ret` each.
    let mut leaf = CodeRecord::for_arch(Arch::X86_64, alloc);
    leaf.code.push(RET);
    let mut leaf_bytes = Vec::new_in(alloc);
    leaf.seal().unwrap().encode(&mut leaf_bytes);
    let members = [
        Member { symbol: Symbol::of_name("h"), record: CodeView::read(&h).unwrap() },
        Member { symbol: func("f").symbol, record: CodeView::read(&leaf_bytes).unwrap() },
        Member { symbol: func("g").symbol, record: CodeView::read(&leaf_bytes).unwrap() },
    ];
    let segment = lay_out(&members, Kind::Bundle, 4096, alloc).unwrap();
    let home = |s: Symbol| segment.homes.iter().find(|&&(h, _)| h == s).unwrap().1;
    let f = home(func("f").symbol);
    let code = segment.code.as_slice();
    assert_eq!(&code[..2], &[0x67, 0xE8], "addr32 call rel32");
    assert_eq!(reached(code, 0, 2), f);
    assert_eq!(&code[6..9], &[0x4C, 0x8D, 0x0D], "lea r9: the register stands");
    assert_eq!(reached(code, 0, 9), home(func("g").symbol), "g and f fold to one home");
    assert_eq!(reached(code, 0, 16), segment.relro_at + 8);
    assert_eq!(&code[20..22], &[0x90, 0xE9], "nop; jmp rel32");
    assert_eq!(reached(code, 0, 22), f);
    assert!(segment.imports.is_empty(), "nothing goes through a word");
    // The same members as a delta go through the import table.
    let segment = lay_out(&members, Kind::Delta, 4096, alloc).unwrap();
    let code = segment.code.as_slice();
    assert_eq!(&code[..2], &CALL[..2]);
    assert_eq!(segment.imports.len(), 2);
    assert_eq!(reached(code, 0, 2), segment.imports_at + 8 * segment.imports.binary_search(&func("f")).unwrap() as u64);
    println!("x64: in a bundle, a call of a member is addr32 call rel32, a load of one lea, a jump nop; jmp rel32");
}

/// Prints `x64: the trap after a call names it; a held r15 seals, r16 is refused`.
#[test]
fn traps_read_back_with_their_code() {
    let alloc = blaze_own::testing::heap().alloc();
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    r.code.extend_from_slice(&CALL);
    r.code.extend_from_slice(&trap(crate::trap::DIV_ZERO));
    let f = r.target(func("f"));
    r.sites.push(Site { at: 2, kind: SiteKind::RipCall, target: f, addend: 0 });
    let mut bytes = Vec::new_in(alloc);
    r.seal().unwrap().encode(&mut bytes);
    let view = CodeView::read(&bytes).unwrap();
    let found = crate::trap::at(&view, 6).unwrap();
    assert_eq!(found.reason, crate::trap::Reason::DivZero);
    assert_eq!(found.after_call, Some(func("f").symbol), "the call returns to the trap");
    assert!(crate::trap::at(&view, 5).is_none(), "inside the call's field is no trap");
    assert_eq!(TRAP_LEN, 7);
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    r.code.extend_from_slice(&trap(0));
    r.traps.push(TrapRow { at: 0, kind: TrapKind::BodyEnd, site: None, held: Held::Reg(16), subject: None });
    assert_eq!(r.seal().err(), Some(RecordError::HeldReg { at: 0, reg: 16, arch: Arch::X86_64 }));
    let mut r = CodeRecord::for_arch(Arch::X86_64, alloc);
    r.code.extend_from_slice(&trap(0)[..6]);
    r.traps.push(TrapRow { at: 0, kind: TrapKind::BodyEnd, site: None, held: Held::Unknown, subject: None });
    assert_eq!(r.seal().err(), Some(RecordError::TrapOutside { at: 0, code: 6 }));
    println!("x64: the trap after a call names it; a held r15 seals, r16 is refused");
}
