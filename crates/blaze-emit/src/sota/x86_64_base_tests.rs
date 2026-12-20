//! The x86-64 Sota emitter's code against the instruction set it may use.
//!
//! An exported x86-64 binary runs on the target's base, x86-64-v1 (`fxsr, sse, sse2, x87`,
//! blaze-tier features.rs `base`, as rustc's `x86_64-unknown-linux-gnu`); a function's own
//! `#[target_feature]` set widens it for that function alone (`Machine::for_fn`).
//!
//! - [`decode`] is a length decoder of x86-64 machine code that names the extension each
//!   instruction needs, written from the Intel SDM Vol. 2 opcode maps and sharing no code
//!   with the encoders. `the_decoder_reads_every_encoder_function` checks it against every
//!   encoder function of enc_x64.rs (the encoder's own table of what it emits), and fails
//!   when an encoder function is added without a row here.
//! - `base_code_is_within_x86_64_v1`: the emitter's code for a corpus of functions on the
//!   base machine (`features: 0`, what export_machine gives), straight and through the
//!   record path export takes, holds base instructions alone.
//! - `each_machine_bit_stays_within_its_features`: under each `Machine` bit alone, the code
//!   holds only what the bit's row of `blaze_tier::features::MACHINE_BITS_X86_64` (and what
//!   those imply) allows, the rule by which a function's own set turns bits on.
//! - `a_functions_own_features_reach_the_emitter`: a function whose set has the whole row
//!   gets the row's instructions on the base machine; one with part of it does not.

use blaze_lir::builder::{Builder, Full, Param, Variadic};
use blaze_lir::func::{BlockKind, Conv};
use blaze_lir::{Flags, Op, Scalar, Ty, Value, VerifiedFunc};
use blaze_own::{Alloc, Vec};
use blaze_tier::{Arch, Machine, Named, Names, Outside, RoutinePlaces, features};

use super::enc_x64::{self as x64, Cc};
use super::{CallMode, EmitProfile};
use super::x86_64::emit_sota_x64_insts;

/// The extension an instruction needs; [`Ext::Base`] for x86-64-v1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ext {
    Base,
    Sse3,
    Ssse3,
    Sse41,
    Sse42,
    Crc32,
    Popcnt,
    Lzcnt,
    Bmi1,
    Bmi2,
    Adx,
    Movbe,
    Cx16,
    Aes,
    Sha,
    Pclmul,
    Avx,
    Avx2,
    Fma,
    Avx512,
}

impl Ext {
    /// The LLVM feature name (blaze-tier's table) the instruction needs; none for the base.
    fn llvm(self) -> Option<&'static str> {
        Some(match self {
            Ext::Base => return None,
            Ext::Sse3 => "sse3",
            Ext::Ssse3 => "ssse3",
            Ext::Sse41 => "sse4.1",
            Ext::Sse42 => "sse4.2",
            Ext::Crc32 => "crc32",
            Ext::Popcnt => "popcnt",
            Ext::Lzcnt => "lzcnt",
            Ext::Bmi1 => "bmi",
            Ext::Bmi2 => "bmi2",
            Ext::Adx => "adx",
            Ext::Movbe => "movbe",
            Ext::Cx16 => "cx16",
            Ext::Aes => "aes",
            Ext::Sha => "sha",
            Ext::Pclmul => "pclmul",
            Ext::Avx => "avx",
            Ext::Avx2 => "avx2",
            Ext::Fma => "fma",
            Ext::Avx512 => "avx512f",
        })
    }
}

/// One instruction: its offset, length and extension.
#[derive(Clone, Copy, Debug)]
struct Insn {
    at: usize,
    len: usize,
    ext: Ext,
}

struct Reader<'c> {
    code: &'c [u8],
    at: usize,
    i: usize,
}

impl Reader<'_> {
    fn byte(&mut self) -> Result<u8, String> {
        let b = self.code.get(self.i).copied().ok_or_else(|| format!("the instruction at {} runs past the code's {} bytes", self.at, self.code.len()))?;
        self.i += 1;
        Ok(b)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        for _ in 0..n {
            self.byte()?;
        }
        Ok(())
    }

    /// A ModRM byte and what it brings (SIB, displacement); answers its `reg` field.
    fn modrm(&mut self) -> Result<u8, String> {
        let m = self.byte()?;
        let (md, reg, rm) = (m >> 6, (m >> 3) & 7, m & 7);
        if md != 3 && rm == 4 {
            let sib = self.byte()?;
            if md == 0 && sib & 7 == 5 {
                self.skip(4)?;
            }
        }
        match md {
            0 if rm == 5 => self.skip(4)?,
            1 => self.skip(1)?,
            2 => self.skip(4)?,
            _ => {}
        }
        Ok(reg)
    }
}

/// Every instruction of `code`, which must end at an instruction's end. An opcode this
/// decoder does not know is refused by offset and byte: extend the decoder, never skip.
fn decode(code: &[u8]) -> Result<std::vec::Vec<Insn>, String> {
    let mut out = std::vec::Vec::new();
    let mut at = 0;
    while at < code.len() {
        let (len, ext) = decode_one(code, at)?;
        out.push(Insn { at, len, ext });
        at += len;
    }
    Ok(out)
}

fn decode_one(code: &[u8], at: usize) -> Result<(usize, Ext), String> {
    let mut r = Reader { code, at, i: at };
    let (mut p66, mut pf2, mut pf3) = (false, false, false);
    let mut op = r.byte()?;
    loop {
        match op {
            0x66 => p66 = true,
            0xf2 => pf2 = true,
            0xf3 => pf3 = true,
            0xf0 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 => {}
            _ => break,
        }
        op = r.byte()?;
    }
    let ext = match op {
        0xc4 | 0xc5 => vex(&mut r, op)?,
        0x62 => evex(&mut r)?,
        _ => {
            let rex = if op & 0xf0 == 0x40 {
                let rex = op;
                op = r.byte()?;
                rex
            } else {
                0
            };
            let w = rex & 8 != 0;
            if op == 0x0f {
                two_byte(&mut r, p66, pf2, pf3, w)?
            } else {
                one_byte(&mut r, op, w, if p66 { 2 } else { 4 })?;
                Ext::Base
            }
        }
    };
    Ok((r.i - at, ext))
}

/// The one-byte opcode map (SDM Vol. 2 Table A-2): every instruction there is base.
fn one_byte(r: &mut Reader<'_>, op: u8, w: bool, imm_z: usize) -> Result<(), String> {
    let at = r.at;
    match op {
        0x00..=0x3f if op & 7 <= 3 => {
            r.modrm()?;
        }
        0x00..=0x3f if op & 7 == 4 => r.skip(1)?,
        0x00..=0x3f if op & 7 == 5 => r.skip(imm_z)?,
        0x50..=0x5f | 0x90..=0x99 | 0x9c | 0x9d | 0xa4 | 0xa5 | 0xaa | 0xab | 0xc3 | 0xc9 | 0xcc | 0xf4 | 0xf5 | 0xf8..=0xfd => {}
        0x63 | 0x84..=0x8f | 0xd0..=0xd3 | 0xfe | 0xff => {
            r.modrm()?;
        }
        0x68 | 0xa9 => r.skip(imm_z)?,
        0x69 | 0x81 | 0xc7 => {
            r.modrm()?;
            r.skip(imm_z)?;
        }
        0x6a | 0x70..=0x7f | 0xa8 | 0xb0..=0xb7 | 0xeb => r.skip(1)?,
        0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => {
            r.modrm()?;
            r.skip(1)?;
        }
        0xb8..=0xbf => r.skip(if w { 8 } else { imm_z })?,
        0xc2 => r.skip(2)?,
        0xe8 | 0xe9 => r.skip(4)?,
        0xf6 => {
            if r.modrm()? <= 1 {
                r.skip(1)?;
            }
        }
        0xf7 => {
            if r.modrm()? <= 1 {
                r.skip(imm_z)?;
            }
        }
        _ => return Err(format!("no one-byte x86-64 instruction this decoder knows at {at}: {op:#04x}")),
    }
    Ok(())
}

/// The `0F` maps (SDM Vol. 2 Tables A-3, A-4, A-5): what is past x86-64-v1 by its row.
fn two_byte(r: &mut Reader<'_>, p66: bool, pf2: bool, pf3: bool, w: bool) -> Result<Ext, String> {
    let at = r.at;
    let op = r.byte()?;
    Ok(match op {
        0x38 => {
            let op3 = r.byte()?;
            r.modrm()?;
            match op3 {
                0xf0 | 0xf1 if pf2 => Ext::Crc32,
                0xf0 | 0xf1 => Ext::Movbe,
                0xf6 if p66 || pf3 => Ext::Adx,
                0x00..=0x0b | 0x1c..=0x1e => Ext::Ssse3,
                0x37 => Ext::Sse42,
                0xc8..=0xcd => Ext::Sha,
                0xdb..=0xdf => Ext::Aes,
                0x10 | 0x14 | 0x15 | 0x17 | 0x20..=0x25 | 0x28..=0x2b | 0x30..=0x35 | 0x38..=0x41 => Ext::Sse41,
                _ => return Err(format!("no `0F 38` instruction this decoder knows at {at}: {op3:#04x}")),
            }
        }
        0x3a => {
            let op3 = r.byte()?;
            r.modrm()?;
            r.skip(1)?;
            match op3 {
                0x0f => Ext::Ssse3,
                0x60..=0x63 => Ext::Sse42,
                0x44 => Ext::Pclmul,
                0xcc => Ext::Sha,
                0xdf => Ext::Aes,
                0x08..=0x0e | 0x14..=0x17 | 0x20..=0x22 | 0x40..=0x42 => Ext::Sse41,
                _ => return Err(format!("no `0F 3A` instruction this decoder knows at {at}: {op3:#04x}")),
            }
        }
        0x05 | 0x0b | 0x31 | 0xa2 | 0xc8..=0xcf => Ext::Base,
        0x80..=0x8f => {
            r.skip(4)?;
            Ext::Base
        }
        0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6 => {
            r.modrm()?;
            r.skip(1)?;
            Ext::Base
        }
        0xb8 if pf3 => {
            r.modrm()?;
            Ext::Popcnt
        }
        0xbc if pf3 => {
            r.modrm()?;
            Ext::Bmi1
        }
        0xbd if pf3 => {
            r.modrm()?;
            Ext::Lzcnt
        }
        0xc7 => {
            let reg = r.modrm()?;
            if reg == 1 && w { Ext::Cx16 } else { Ext::Base }
        }
        0x7c | 0x7d | 0xd0 if p66 || pf2 => {
            r.modrm()?;
            Ext::Sse3
        }
        0xf0 if pf2 => {
            r.modrm()?;
            Ext::Sse3
        }
        0x12 if pf2 || pf3 => {
            r.modrm()?;
            Ext::Sse3
        }
        0x16 if pf3 => {
            r.modrm()?;
            Ext::Sse3
        }
        0x10..=0x1f
        | 0x28..=0x2f
        | 0x40..=0x6f
        | 0x74..=0x76
        | 0x7e
        | 0x7f
        | 0x90..=0x9f
        | 0xa3
        | 0xa5
        | 0xab
        | 0xad
        | 0xae
        | 0xaf
        | 0xb0
        | 0xb1
        | 0xb3
        | 0xb6
        | 0xb7
        | 0xb9
        | 0xbb..=0xbf
        | 0xc0
        | 0xc1
        | 0xc3
        | 0xd1..=0xff => {
            r.modrm()?;
            Ext::Base
        }
        _ => return Err(format!("no `0F` instruction this decoder knows at {at}: {op:#04x}")),
    })
}

/// A VEX instruction (`C4`/`C5`): BMI1/BMI2 and FMA by their rows, AVX2 where only AVX2 has
/// the form (a 256-bit integer operation, a broadcast, a lane permute), AVX otherwise.
fn vex(r: &mut Reader<'_>, lead: u8) -> Result<Ext, String> {
    let at = r.at;
    let (map, l256, pp) = if lead == 0xc5 {
        let b1 = r.byte()?;
        (1, b1 & 4 != 0, b1 & 3)
    } else {
        let b1 = r.byte()?;
        let b2 = r.byte()?;
        (b1 & 0x1f, b2 & 4 != 0, b2 & 3)
    };
    let op = r.byte()?;
    if !(map == 1 && op == 0x77) {
        r.modrm()?;
    }
    if map == 3 || (map == 1 && matches!(op, 0x70..=0x73 | 0xc2 | 0xc4..=0xc6)) {
        r.skip(1)?;
    }
    let moves = matches!(op, 0x6e | 0x6f | 0x7e | 0x7f | 0x77 | 0xe6 | 0xe7 | 0xf0);
    Ok(match (map, op) {
        (2, 0xf2 | 0xf3) => Ext::Bmi1,
        (2, 0xf7) if pp == 0 => Ext::Bmi1,
        (2, 0xf5..=0xf7) | (3, 0xf0) => Ext::Bmi2,
        (2, 0x96..=0x9f | 0xa6..=0xaf | 0xb6..=0xbf) => Ext::Fma,
        (2, 0x16 | 0x36 | 0x45..=0x47 | 0x58 | 0x59 | 0x5a | 0x78 | 0x79 | 0x8c | 0x8e) | (3, 0x00..=0x02 | 0x38 | 0x39 | 0x46) => Ext::Avx2,
        (1, 0x60..=0x76 | 0xd1..=0xfe) | (2, _) | (3, 0x0e | 0x0f | 0x42 | 0x4c) if l256 && !moves => Ext::Avx2,
        (1..=3, _) => Ext::Avx,
        _ => return Err(format!("a VEX instruction of map {map} at {at}")),
    })
}

/// An EVEX instruction (`62`): AVX-512.
fn evex(r: &mut Reader<'_>) -> Result<Ext, String> {
    let p0 = r.byte()?;
    r.skip(2)?;
    let map = p0 & 7;
    let op = r.byte()?;
    r.modrm()?;
    if map == 3 || (map == 1 && matches!(op, 0x70..=0x73 | 0xc2 | 0xc6)) {
        r.skip(1)?;
    }
    Ok(Ext::Avx512)
}

type Buf = Vec<u8, Alloc<'static>>;

fn test_alloc() -> Alloc<'static> {
    blaze_own::testing::heap().alloc()
}

/// Every encoder function, called, and the one extension its instructions need beyond the
/// base (`Base`: none). A function of several forms is called in each the emitter uses.
fn encoder_rows() -> std::vec::Vec<(&'static str, Ext, std::boxed::Box<dyn Fn(&mut Buf)>)> {
    use x64::{R12, R13, RAX, RBP, RCX, RDX, RSP};
    type Row = (&'static str, Ext, std::boxed::Box<dyn Fn(&mut Buf)>);
    fn row(name: &'static str, ext: Ext, f: impl Fn(&mut Buf) + 'static) -> Row {
        (name, ext, std::boxed::Box::new(f))
    }
    const DISPS: [i32; 3] = [0, 8, 1024];
    const BASES: [u8; 4] = [RAX, RSP, RBP, R13];
    let mut rows: std::vec::Vec<Row> = std::vec::Vec::new();
    let b = Ext::Base;
    rows.push(row("push_r64", b, |v| x64::push_r64(v, R12)));
    rows.push(row("pop_r64", b, |v| x64::pop_r64(v, R12)));
    rows.push(row("mov_rr", b, |v| {
        x64::mov_rr(v, true, R12, RCX);
        x64::mov_rr(v, false, RAX, R13);
    }));
    rows.push(row("mov_imm64", b, |v| {
        for val in [0, 7, 0xffff_ffff, u64::MAX, 0x1234_5678_9abc_def0] {
            x64::mov_imm64(v, R12, val);
        }
    }));
    rows.push(row("lea_base_disp", b, |v| {
        for base in BASES {
            for disp in DISPS {
                x64::lea_base_disp(v, true, RCX, base, disp);
            }
        }
    }));
    rows.push(row("lea_sib", b, |v| {
        for base in BASES {
            x64::lea_sib(v, true, RCX, base, R12, 3, 16);
            x64::lea_sib(v, false, RCX, base, RDX, 0, 0);
        }
    }));
    rows.push(row("alu_rr", b, |v| {
        for op in [0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39, 0x85] {
            x64::alu_rr(v, true, op, R12, RCX);
            x64::alu_rr(v, false, op, RAX, R13);
        }
    }));
    rows.push(row("alu_ri", b, |v| {
        for ext in 0..8 {
            for imm in [1, -1, 1000, i32::MIN] {
                x64::alu_ri(v, true, ext, R12, imm);
            }
        }
    }));
    rows.push(row("test_rr", b, |v| x64::test_rr(v, true, R12, RCX)));
    rows.push(row("test_ri", b, |v| {
        x64::test_ri(v, true, R12, 1);
        x64::test_ri(v, false, RAX, 0x8000_0000);
    }));
    rows.push(row("neg_r", b, |v| x64::neg_r(v, true, R12)));
    rows.push(row("not_r", b, |v| x64::not_r(v, false, R12)));
    rows.push(row("imul_rr", b, |v| x64::imul_rr(v, true, R12, RCX)));
    rows.push(row("imul_rri", b, |v| {
        x64::imul_rri(v, true, R12, RCX, 3);
        x64::imul_rri(v, false, R12, RCX, 100_000);
    }));
    rows.push(row("mul_r64", b, |v| x64::mul_r64(v, R12)));
    rows.push(row("imul_1op_r64", b, |v| x64::imul_1op_r64(v, R12)));
    rows.push(row("div_r64", b, |v| x64::div_r64(v, R12)));
    rows.push(row("idiv_r64", b, |v| x64::idiv_r64(v, R12)));
    rows.push(row("cqo", b, |v| x64::cqo(v)));
    rows.push(row("shift_ri", b, |v| {
        for ext in [0, 1, 4, 5, 7] {
            for imm in [1, 5, 63] {
                x64::shift_ri(v, true, ext, R12, imm);
            }
        }
    }));
    rows.push(row("shift_cl", b, |v| {
        for ext in [0, 1, 4, 5, 7] {
            x64::shift_cl(v, true, ext, R12);
        }
    }));
    rows.push(row("cmovcc", b, |v| x64::cmovcc(v, true, Cc::L, R12, RCX)));
    rows.push(row("setcc_zext", b, |v| x64::setcc_zext(v, Cc::A, R12)));
    rows.push(row("movzx_b", b, |v| x64::movzx_b(v, R12, x64::RSI)));
    rows.push(row("movzx_w", b, |v| x64::movzx_w(v, R12, RCX)));
    rows.push(row("movsx_b", b, |v| x64::movsx_b(v, R12, x64::RDI)));
    rows.push(row("movsx_w", b, |v| x64::movsx_w(v, R12, RCX)));
    rows.push(row("movsxd", b, |v| x64::movsxd(v, R12, RCX)));
    rows.push(row("double_shift_ri", b, |v| {
        x64::double_shift_ri(v, true, R12, RCX, 17);
        x64::double_shift_ri(v, false, RAX, R13, 63);
    }));
    rows.push(row("mov_imm_keep_flags", b, |v| {
        for val in [0, 1, u64::MAX] {
            x64::mov_imm_keep_flags(v, R12, val);
            x64::mov_imm_keep_flags(v, RAX, val);
        }
    }));
    rows.push(row("test_cl_imm8", b, |v| x64::test_cl_imm8(v, 64)));
    rows.push(row("pause", b, |v| x64::pause(v)));
    rows.push(row("bswap", b, |v| {
        x64::bswap(v, true, R12);
        x64::bswap(v, false, RCX);
    }));
    rows.push(row("popcnt", Ext::Popcnt, |v| x64::popcnt(v, true, R12, RCX)));
    rows.push(row("lzcnt", Ext::Lzcnt, |v| x64::lzcnt(v, true, R12, RCX)));
    rows.push(row("tzcnt", Ext::Bmi1, |v| x64::tzcnt(v, false, R12, RCX)));
    rows.push(row("load_disp", b, |v| {
        for bytes in [1, 2, 4, 8] {
            for base in BASES {
                for disp in DISPS {
                    x64::load_disp(v, bytes, x64::RSI, base, disp);
                }
            }
        }
    }));
    rows.push(row("store_disp", b, |v| {
        for bytes in [1, 2, 4, 8] {
            for base in BASES {
                for disp in DISPS {
                    x64::store_disp(v, bytes, x64::RSI, base, disp);
                }
            }
        }
    }));
    rows.push(row("load_sib", b, |v| {
        for bytes in [1, 2, 4, 8] {
            for base in BASES {
                x64::load_sib(v, bytes, R12, base, RCX, 2);
            }
        }
    }));
    rows.push(row("store_sib", b, |v| {
        for bytes in [1, 2, 4, 8] {
            for base in BASES {
                x64::store_sib(v, bytes, x64::RDI, base, R12, 3);
            }
        }
    }));
    rows.push(row("mfence", b, |v| x64::mfence(v)));
    rows.push(row("movfp_rr", b, |v| {
        x64::movfp_rr(v, true, 9, 1);
        x64::movfp_rr(v, false, 1, 14);
    }));
    rows.push(row("load_fp_disp", b, |v| {
        for base in BASES {
            x64::load_fp_disp(v, true, 9, base, 24);
            x64::load_fp_disp(v, false, 1, base, 0);
        }
    }));
    rows.push(row("store_fp_disp", b, |v| {
        for base in BASES {
            x64::store_fp_disp(v, true, 9, base, 24);
            x64::store_fp_disp(v, false, 1, base, 0);
        }
    }));
    rows.push(row("fp_bin", b, |v| {
        for op in [0x51, 0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f] {
            x64::fp_bin(v, true, op, 9, 1);
            x64::fp_bin(v, false, op, 1, 14);
        }
    }));
    rows.push(row("ucomis", b, |v| {
        x64::ucomis(v, true, 9, 1);
        x64::ucomis(v, false, 1, 14);
    }));
    rows.push(row("mov_gpr_to_xmm", b, |v| x64::mov_gpr_to_xmm(v, true, 9, R12)));
    rows.push(row("mov_xmm_to_gpr", b, |v| x64::mov_xmm_to_gpr(v, false, R12, 9)));
    rows.push(row("jmp_rel32", b, |v| {
        x64::jmp_rel32(v);
    }));
    rows.push(row("jcc_rel32", b, |v| {
        x64::jcc_rel32(v, Cc::Ne);
    }));
    rows.push(row("call_rel32", b, |v| {
        x64::call_rel32(v);
    }));
    rows.push(row("call_rip_got", b, |v| {
        x64::call_rip_got(v);
    }));
    rows.push(row("jmp_rip_got", b, |v| {
        x64::jmp_rip_got(v);
    }));
    rows.push(row("mov_rip_got", b, |v| {
        x64::mov_rip_got(v, R12);
    }));
    rows.push(row("lea_rip_rel", b, |v| {
        x64::lea_rip_rel(v, R12);
    }));
    rows.push(row("call_r64", b, |v| x64::call_r64(v, R12)));
    rows.push(row("jmp_r64", b, |v| x64::jmp_r64(v, R12)));
    rows.push(row("ret", b, |v| x64::ret(v)));
    rows.push(row("ud2", b, |v| x64::ud2(v)));
    rows.push(row("emit_nops", b, |v| {
        for n in 1..=8 {
            x64::emit_nops(v, n);
        }
    }));
    rows.push(row("movdqu_load", b, |v| {
        for base in BASES {
            x64::movdqu_load(v, 9, base, 16);
        }
    }));
    rows.push(row("movdqu_store", b, |v| {
        for base in BASES {
            x64::movdqu_store(v, 9, base, 0);
        }
    }));
    rows.push(row("movdqa_rr", b, |v| x64::movdqa_rr(v, 9, 1)));
    rows.push(row("vec_int_bin", b, |v| {
        for opc in (0x60..=0x6d).chain(0x74..=0x76).chain(0xd1..=0xfe) {
            if !matches!(opc, 0xd6 | 0xd7 | 0xe6 | 0xe7 | 0xf0 | 0xf7) {
                x64::vec_int_bin(v, opc, 9, 1);
            }
        }
    }));
    rows.push(row("vec_fp_bin", b, |v| {
        for opc in [0x51, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f] {
            x64::vec_fp_bin(v, true, opc, 9, 1);
            x64::vec_fp_bin(v, false, opc, 1, 14);
        }
    }));
    rows.push(row("pshufd", b, |v| x64::pshufd(v, 9, 1, 0x1b)));
    rows.push(row("punpcklqdq", b, |v| x64::punpcklqdq(v, 9, 1)));
    rows.push(row("psrldq", b, |v| x64::psrldq(v, 9, 8)));
    rows.push(row("bmi2_mulx", Ext::Bmi2, |v| x64::bmi2_mulx(v, R12, RCX, R13)));
    rows.push(row("bmi2_shiftx", Ext::Bmi2, |v| {
        for pp in 1..=3 {
            x64::bmi2_shiftx(v, true, pp, R12, RCX, R13);
        }
    }));
    rows.push(row("fma3_vfmadd213", Ext::Fma, |v| {
        x64::fma3_vfmadd213(v, true, false, 9, 1, 14);
        x64::fma3_vfmadd213(v, false, true, 9, 1, 14);
    }));
    rows.push(row("fma3_vfmadd213_w", Ext::Fma, |v| x64::fma3_vfmadd213_w(v, true, true, true, 9, 1, 14)));
    rows.push(row("fma3_vfmadd231", Ext::Fma, |v| x64::fma3_vfmadd231(v, true, false, 9, 1, 14)));
    rows.push(row("fma3_vfmadd231_w", Ext::Fma, |v| x64::fma3_vfmadd231_w(v, true, false, true, 9, 1, 14)));
    rows.push(row("fma3_vfmadd231_mem", Ext::Fma, |v| x64::fma3_vfmadd231_mem(v, true, false, 9, 1, RSP, 32)));
    rows.push(row("fma3_vfmadd231_mem_w", Ext::Fma, |v| x64::fma3_vfmadd231_mem_w(v, true, true, true, 9, 1, R13, 0)));
    rows.push(row("avx_vec_int_bin_w", Ext::Avx, |v| {
        for opc in [0xd4, 0xfe, 0xef, 0xdb, 0xeb, 0x76, 0xfa, 0xfb] {
            x64::avx_vec_int_bin_w(v, false, opc, 9, 1, 14);
        }
    }));
    rows.push(row("avx_vec_int_bin_w", Ext::Avx2, |v| x64::avx_vec_int_bin_w(v, true, 0xfe, 9, 1, 14)));
    rows.push(row("avx_vec_int_0f38", Ext::Avx, |v| {
        for opc in [0x29, 0x37, 0x40, 0x38, 0x3c, 0x3a, 0x3e] {
            x64::avx_vec_int_0f38(v, false, opc, 9, 1, 14);
        }
    }));
    rows.push(row("avx_vec_int_0f38", Ext::Avx2, |v| x64::avx_vec_int_0f38(v, true, 0x40, 9, 1, 14)));
    rows.push(row("avx_vec_fp_bin_w", Ext::Avx, |v| {
        for opc in [0x58, 0x59, 0x5c, 0x5e] {
            x64::avx_vec_fp_bin_w(v, true, true, opc, 9, 1, 14);
            x64::avx_vec_fp_bin_w(v, false, false, opc, 9, 1, 14);
        }
    }));
    rows.push(row("vmovdqu_load", Ext::Avx, |v| {
        x64::vmovdqu_load(v, true, 9, RSP, 32);
        x64::vmovdqu_load(v, false, 9, R13, 0);
    }));
    rows.push(row("vmovdqu_store", Ext::Avx, |v| x64::vmovdqu_store(v, true, 9, RSP, 32)));
    rows.push(row("vmovdqa_rr", Ext::Avx, |v| x64::vmovdqa_rr(v, true, 9, 1)));
    rows.push(row("avx2_vpbroadcast", Ext::Avx2, |v| {
        for vsize in 0..4 {
            x64::avx2_vpbroadcast(v, false, vsize, 9, 1);
            x64::avx2_vpbroadcast(v, true, vsize, 9, 1);
        }
    }));
    rows.push(row("avx2_vextracti128", Ext::Avx2, |v| x64::avx2_vextracti128(v, 9, 1, 1)));
    rows.push(row("avx2_vpblendvb", Ext::Avx2, |v| x64::avx2_vpblendvb(v, true, 9, 1, 14, 2)));
    rows.push(row("avx2_vpblendvb", Ext::Avx, |v| x64::avx2_vpblendvb(v, false, 9, 1, 14, 2)));
    rows.push(row("vzeroupper", Ext::Avx, |v| x64::vzeroupper(v)));
    rows.push(row("adc_rr", b, |v| x64::adc_rr(v, R12, RCX)));
    rows.push(row("sbb_rr", b, |v| x64::sbb_rr(v, R12, RCX)));
    rows.push(row("adcx_rr", Ext::Adx, |v| x64::adcx_rr(v, R12, RCX)));
    rows.push(row("adox_rr", Ext::Adx, |v| x64::adox_rr(v, R12, RCX)));
    rows.push(row("mulx_r64", Ext::Bmi2, |v| x64::mulx_r64(v, R12, RCX, R13)));
    rows.push(row("pshufb_xmm", Ext::Ssse3, |v| x64::pshufb_xmm(v, 9, 1)));
    rows.push(row("avx2_vpshufb", Ext::Avx2, |v| x64::avx2_vpshufb(v, true, 9, 1, 14)));
    rows.push(row("avx2_vpshufb", Ext::Avx, |v| x64::avx2_vpshufb(v, false, 9, 1, 14)));
    rows.push(row("prefetcht0", b, |v| {
        for base in BASES {
            x64::prefetcht0(v, base, 64);
        }
    }));
    rows.push(row("vpshufb_xmm", Ext::Avx, |v| x64::vpshufb_xmm(v, 9, 1, 14)));
    rows.push(row("vpshufb_ymm", Ext::Avx2, |v| x64::vpshufb_ymm(v, 9, 1, 14)));
    rows.push(row("vfmadd231ps_xmm", Ext::Fma, |v| x64::vfmadd231ps_xmm(v, 9, 1, 14)));
    rows.push(row("vfmadd231pd_xmm", Ext::Fma, |v| x64::vfmadd231pd_xmm(v, 9, 1, 14)));
    rows.push(row("vfmadd231ps_ymm", Ext::Fma, |v| x64::vfmadd231ps_ymm(v, 9, 1, 14)));
    rows.push(row("vfmadd231pd_ymm", Ext::Fma, |v| x64::vfmadd231pd_ymm(v, 9, 1, 14)));
    rows.push(row("vpminsd", Ext::Avx2, |v| x64::vpminsd(v, true, 9, 1, 14)));
    rows.push(row("vpminsd", Ext::Avx, |v| x64::vpminsd(v, false, 9, 1, 14)));
    rows.push(row("vpmaxsd", Ext::Avx2, |v| x64::vpmaxsd(v, true, 9, 1, 14)));
    rows.push(row("vpminud", Ext::Avx2, |v| x64::vpminud(v, true, 9, 1, 14)));
    rows.push(row("vpmaxud", Ext::Avx, |v| x64::vpmaxud(v, false, 9, 1, 14)));
    rows.push(row("vpmaddubsw_xmm", Ext::Avx, |v| x64::vpmaddubsw_xmm(v, 9, 1, 14)));
    rows.push(row("vpmaddwd_xmm", Ext::Avx, |v| x64::vpmaddwd_xmm(v, 9, 1, 14)));
    rows.push(row("vpmaddwd_ymm", Ext::Avx2, |v| x64::vpmaddwd_ymm(v, 9, 1, 14)));
    rows.push(row("vpsignb_xmm", Ext::Avx, |v| x64::vpsignb_xmm(v, 9, 1, 14)));
    rows.push(row("vpabsb_xmm", Ext::Avx, |v| x64::vpabsb_xmm(v, 9, 1)));
    rows.push(row("vpmovsxbw_ymm", Ext::Avx2, |v| x64::vpmovsxbw_ymm(v, 9, 1)));
    rows.push(row("vpmovzxbw_ymm", Ext::Avx2, |v| x64::vpmovzxbw_ymm(v, 9, 1)));
    rows.push(row("vphaddd_xmm", Ext::Avx, |v| x64::vphaddd_xmm(v, 9, 1, 14)));
    rows.push(row("avx512_vmovdqu64_load", Ext::Avx512, |v| {
        for disp in [0, 64, 100, 128 * 64] {
            x64::avx512_vmovdqu64_load(v, 9, RSP, disp);
            x64::avx512_vmovdqu64_load(v, 1, R13, disp);
        }
    }));
    rows.push(row("avx512_vmovdqu64_store", Ext::Avx512, |v| {
        for disp in [0, 64, 100] {
            x64::avx512_vmovdqu64_store(v, 9, RSP, disp);
        }
    }));
    rows.push(row("avx512_int_bin", Ext::Avx512, |v| {
        x64::avx512_int_bin(v, true, 0xd4, 9, 1, 14);
        x64::avx512_int_bin(v, false, 0xfe, 9, 1, 14);
    }));
    rows.push(row("avx512_vextracti64x4", Ext::Avx512, |v| x64::avx512_vextracti64x4(v, 9, 1, 1)));
    rows.push(row("cvtsi2f", b, |v| {
        x64::cvtsi2f(v, true, 9, R12);
        x64::cvtsi2f(v, false, 1, RAX);
    }));
    rows.push(row("cvttsd2si", b, |v| x64::cvttsd2si(v, R12, 9)));
    rows.push(row("bit_scan", b, |v| {
        x64::bit_scan(v, true, R12, RCX);
        x64::bit_scan(v, false, RCX, R13);
    }));
    rows.push(row("lock_cmpxchg", b, |v| {
        for bytes in [1, 2, 4, 8] {
            x64::lock_cmpxchg(v, bytes, x64::RDI, x64::RSI);
        }
    }));
    rows.push(row("lock_xadd", b, |v| {
        for bytes in [1, 2, 4, 8] {
            x64::lock_xadd(v, bytes, R13, RCX);
        }
    }));
    rows.push(row("xchg_mem", b, |v| {
        for bytes in [1, 2, 4, 8] {
            x64::xchg_mem(v, bytes, RSP, RCX);
        }
    }));
    rows.push(row("mov_fs0", b, |v| x64::mov_fs0(v, R12)));
    rows.push(row("rep_movsb", b, |v| x64::rep_movsb(v)));
    rows.push(row("double_shift_cl", b, |v| {
        x64::double_shift_cl(v, true, R12, RCX);
        x64::double_shift_cl(v, false, RCX, R13);
    }));
    rows.push(row("shift_cl_sized", b, |v| {
        for bytes in [1, 2, 4, 8] {
            x64::shift_cl_sized(v, bytes, 4, x64::RSI);
        }
    }));
    rows.push(row("mov_al_imm8", b, |v| x64::mov_al_imm8(v, 0x7f)));
    rows
}

/// Encoder functions that write part of an instruction, called only by those above.
const PARTS: [&str; 1] = ["emit_evex512"];

/// Each encoder function's instructions decode whole, to the extension its row names (none
/// beyond the base for a base row). And every `pub(crate)` encoder function of enc_x64.rs has
/// a row, so an encoder function added later fails here until its extension is written down.
///
/// Prints: `test sota::x86_64_base_tests::the_decoder_reads_every_encoder_function ... ok`
#[test]
fn the_decoder_reads_every_encoder_function() {
    let alloc = test_alloc();
    let rows = encoder_rows();
    for (name, want, emit) in &rows {
        let mut buf: Buf = Vec::new_in(alloc);
        emit(&mut buf);
        let insns = decode(&buf).unwrap_or_else(|e| panic!("{name}: {e} in {:02x?}", buf.as_slice()));
        for insn in &insns {
            let ok = match want {
                Ext::Base => insn.ext == Ext::Base,
                want => insn.ext == *want || insn.ext == Ext::Base,
            };
            assert!(ok, "{name}: {:02x?} at {} is {:?}, not {want:?}", &buf[insn.at..insn.at + insn.len], insn.at, insn.ext);
        }
        if *want != Ext::Base {
            assert!(insns.iter().any(|i| i.ext == *want), "{name}: no {want:?} instruction in {:02x?}", buf.as_slice());
        }
    }

    let source = include_str!("enc_x64.rs");
    let mut written: std::vec::Vec<&str> = source
        .lines()
        .filter_map(|line| line.strip_prefix("pub(crate) fn "))
        .filter_map(|rest| rest.split_once("<A: Allocator>(").map(|(name, _)| name))
        .collect();
    written.sort_unstable();
    let mut rowed: std::vec::Vec<&str> = rows.iter().map(|(name, _, _)| *name).chain(PARTS).collect();
    rowed.sort_unstable();
    rowed.dedup();
    assert_eq!(written, rowed, "every encoder function of enc_x64.rs has a row here");
}

/// A function's shape in the corpus.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Un(Op, Ty),
    Bin(Op, Ty),
    Tri(Op, Ty),
    Conv(Op, Ty, Ty),
}

fn vector(elem: Scalar, lanes: u32) -> Ty {
    Ty::vector(elem, lanes).expect("a vector type")
}

/// Integer and float operations of each width the emitter takes, scalar and 128-/256-bit
/// vectors, and the conversions.
fn corpus() -> std::vec::Vec<Shape> {
    const INT_UN: [Op; 7] = [Op::Neg, Op::Not, Op::Clz, Op::Ctz, Op::Popcnt, Op::Bswap, Op::Bitrev];
    const INT_BIN: [Op; 25] = [
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Udiv,
        Op::Sdiv,
        Op::Urem,
        Op::Srem,
        Op::And,
        Op::Or,
        Op::Xor,
        Op::Shl,
        Op::Lshr,
        Op::Ashr,
        Op::Rotl,
        Op::Rotr,
        Op::Umulhi,
        Op::Smulhi,
        Op::UaddSat,
        Op::SaddSat,
        Op::UsubSat,
        Op::SsubSat,
        Op::Umin,
        Op::Umax,
        Op::Smin,
        Op::Smax,
    ];
    const FP_UN: [Op; 8] = [Op::Fneg, Op::Fabs, Op::Sqrt, Op::Floor, Op::Ceil, Op::Ftrunc, Op::Nearest, Op::Fround];
    const FP_BIN: [Op; 9] = [Op::Fadd, Op::Fsub, Op::Fmul, Op::Fdiv, Op::FminNum, Op::FmaxNum, Op::Fminimum, Op::Fmaximum, Op::Fcopysign];
    const FP_TRI: [Op; 2] = [Op::Fma, Op::Fmuladd];
    let mut out = std::vec::Vec::new();
    for ty in [Ty::I8, Ty::I16, Ty::I32, Ty::I64] {
        // `bswap` of one byte is no LIR (LLVM's rule: a whole number of byte pairs).
        out.extend(INT_UN.into_iter().filter(|&op| !(op == Op::Bswap && ty == Ty::I8)).map(|op| Shape::Un(op, ty)));
        out.extend(INT_BIN.map(|op| Shape::Bin(op, ty)));
    }
    for ty in [vector(Scalar::I8, 16), vector(Scalar::I16, 8), vector(Scalar::I32, 4), vector(Scalar::I64, 2), vector(Scalar::I32, 8)] {
        out.extend(INT_BIN.map(|op| Shape::Bin(op, ty)));
    }
    for ty in [Ty::F32, Ty::F64, vector(Scalar::F32, 4), vector(Scalar::F64, 2), vector(Scalar::F32, 8), vector(Scalar::F64, 4)] {
        out.extend(FP_UN.map(|op| Shape::Un(op, ty)));
        out.extend(FP_BIN.map(|op| Shape::Bin(op, ty)));
        out.extend(FP_TRI.map(|op| Shape::Tri(op, ty)));
    }
    out.extend([
        Shape::Conv(Op::SitoFp, Ty::I64, Ty::F64),
        Shape::Conv(Op::SitoFp, Ty::I32, Ty::F32),
        Shape::Conv(Op::UitoFp, Ty::I64, Ty::F64),
        Shape::Conv(Op::UitoFp, Ty::I32, Ty::F32),
        Shape::Conv(Op::FptoSi, Ty::F64, Ty::I64),
        Shape::Conv(Op::FptoSi, Ty::F32, Ty::I32),
        Shape::Conv(Op::FptoUi, Ty::F64, Ty::I64),
        Shape::Conv(Op::FptoUi, Ty::F32, Ty::I32),
        Shape::Conv(Op::Fpext, Ty::F32, Ty::F64),
        Shape::Conv(Op::Fptrunc, Ty::F64, Ty::F32),
        Shape::Conv(Op::Zext, Ty::I32, Ty::I64),
        Shape::Conv(Op::Sext, Ty::I8, Ty::I64),
        Shape::Conv(Op::Trunc, Ty::I64, Ty::I16),
    ]);
    out
}

/// `shape` as `fn(params..) -> result`, built for `features` (LIR's `features` form).
fn build(shape: Shape, features: &str, alloc: Alloc<'static>) -> VerifiedFunc<Alloc<'static>> {
    let (from, to, n) = match shape {
        Shape::Un(_, ty) => (ty, ty, 1),
        Shape::Bin(_, ty) => (ty, ty, 2),
        Shape::Tri(_, ty) => (ty, ty, 3),
        Shape::Conv(_, from, to) => (from, to, 1),
    };
    let mut b = Builder::<Alloc<'static>, Full>::new_in(64, alloc);
    let params: std::vec::Vec<Param> = (0..n).map(|_| Param::of(from)).collect();
    let sig = b.sig(Conv::C, Variadic::No, &params, &[Param::of(to)]);
    b.set_signature(sig);
    b.set_features(features);
    let entry = b.create_block(BlockKind::Normal);
    b.begin(entry);
    let v: std::vec::Vec<Value> = (0..n).map(|_| b.param(from)).collect();
    let r = match shape {
        Shape::Un(op, _) => b.unary(op, Flags::NONE, v[0]),
        Shape::Bin(op, _) => b.binary(op, Flags::NONE, v[0], v[1]),
        Shape::Tri(op, _) => b.ternary(op, Flags::NONE, v[0], v[1], v[2]),
        Shape::Conv(op, _, to) => b.convert(op, Flags::NONE, to, v[0]),
    };
    b.ret(&[r]);
    b.finish_verified().unwrap_or_else(|e| panic!("{shape:?} is LIR: {e:?}"))
}

struct NoNames;

impl Names for NoNames {
    fn name(&self, _of: Outside) -> Option<Named<'_>> {
        None
    }

    fn routines(&self) -> RoutinePlaces {
        RoutinePlaces::NONE
    }
}

/// The instructions of `code[..insts]` past what `allowed` (LLVM names) holds, each with its
/// bytes; `Err` when the code does not decode.
fn past(code: &[u8], insts: u32, allowed: &[&str]) -> Result<std::vec::Vec<String>, String> {
    let insts = usize::try_from(insts).expect("a code length");
    let code = code.get(..insts).ok_or_else(|| format!("{insts} instruction bytes of {}", code.len()))?;
    Ok(decode(code)?
        .into_iter()
        .filter(|i| i.ext.llvm().is_some_and(|name| !allowed.contains(&name)))
        .map(|i| format!("{:?} {:02x?} at {}", i.ext, &code[i.at..i.at + i.len], i.at))
        .collect())
}

/// The corpus through the emitter with `features` (a `Machine` bit set): what each function
/// holds past `allowed`, and how many functions the emitter took.
fn sweep(features: u64, allowed: &[&str]) -> (std::vec::Vec<String>, usize) {
    let alloc = test_alloc();
    let mut found = std::vec::Vec::new();
    let mut emitted = 0;
    for shape in corpus() {
        let func = build(shape, "", alloc);
        let Ok((out, insts)) = emit_sota_x64_insts(func.verified().view(), &NoNames, CallMode::GotSlot, features, EmitProfile::Sota, alloc) else {
            continue; // refused by name: no code, nothing past the base
        };
        emitted += 1;
        match past(&out.code, insts, allowed) {
            Ok(bad) => found.extend(bad.into_iter().map(|b| format!("{shape:?}: {b}"))),
            Err(e) => found.push(format!("{shape:?}: {e}")),
        }
    }
    (found, emitted)
}

/// The base machine's LLVM names (x86-64-v1 on Linux).
fn base_names() -> std::vec::Vec<&'static str> {
    features::base(Arch::X86_64, blaze_tier::Os::Linux).llvm_names().collect()
}

/// On the base machine the emitter's code for the whole corpus holds base instructions
/// alone: straight from the emitter, and through the record path export takes
/// (`emit_sota_record_measured` with an x86-64 `Isa`, its `features: 0`).
///
/// Prints: `test sota::x86_64_base_tests::base_code_is_within_x86_64_v1 ... ok`
#[test]
fn base_code_is_within_x86_64_v1() {
    let base = base_names();
    let (found, emitted) = sweep(0, &base);
    assert!(emitted >= 50, "the corpus reaches the emitter: {emitted} functions emitted");
    assert!(found.is_empty(), "past x86-64-v1 on the base machine:\n{}", found.join("\n"));

    let alloc = test_alloc();
    let isa = crate::Isa { arch: blaze_code::record::Arch::X86_64, lse: false, os: crate::Os::Linux };
    let mut found = std::vec::Vec::new();
    let mut recorded = 0;
    for shape in corpus() {
        let func = build(shape, "", alloc);
        let Ok((record, insts, _)) = crate::emit_sota_record_measured(func.verified(), &NoNames, &RoutinePlaces::NONE, isa, &[], alloc) else {
            continue;
        };
        recorded += 1;
        match past(&record.code, insts, &base) {
            Ok(bad) => found.extend(bad.into_iter().map(|b| format!("{shape:?}: {b}"))),
            Err(e) => found.push(format!("{shape:?}: {e}")),
        }
    }
    assert!(recorded >= 50, "the corpus reaches the record path: {recorded} records");
    assert!(found.is_empty(), "past x86-64-v1 through the record path:\n{}", found.join("\n"));
}

/// The check sees what it looks for: `clz` under `BMI2` is `lzcnt`, which the base refuses
/// (the planted case: a base emitter that made `lzcnt` would fail as this does).
///
/// Prints: `test sota::x86_64_base_tests::the_check_sees_lzcnt_under_bmi2 ... ok`
#[test]
fn the_check_sees_lzcnt_under_bmi2() {
    let alloc = test_alloc();
    let func = build(Shape::Un(Op::Clz, Ty::I64), "", alloc);
    let (out, insts) = emit_sota_x64_insts(func.verified().view(), &NoNames, CallMode::GotSlot, Machine::BMI2, EmitProfile::Sota, alloc).expect("clz emits under BMI2");
    let bad = past(&out.code, insts, &base_names()).expect("the code decodes");
    assert!(bad.iter().any(|b| b.starts_with("Lzcnt")), "lzcnt past the base: {bad:?}");
}

/// Under each `Machine` bit alone, the code holds only the base and what the bit's row of
/// `MACHINE_BITS_X86_64` brings (with what those features imply): the row is what a
/// function's own `#[target_feature]` set must hold for `Machine::for_fn` to turn the bit on.
///
/// Prints: `test sota::x86_64_base_tests::each_machine_bit_stays_within_its_features ... ok`
#[test]
fn each_machine_bit_stays_within_its_features() {
    let mut found = std::vec::Vec::new();
    for &(bit, rust) in features::MACHINE_BITS_X86_64 {
        let set = features::parse(Arch::X86_64, &rust.join(",")).expect("the row names x86-64 features");
        let mut allowed = base_names();
        allowed.extend(set.llvm_names());
        let (bad, emitted) = sweep(bit, &allowed);
        assert!(emitted >= 50, "{rust:?}: {emitted} functions emitted");
        found.extend(bad.into_iter().map(|b| format!("{rust:?}: {b}")));
    }
    assert!(found.is_empty(), "past a bit's features:\n{}", found.join("\n"));
}

/// A function whose own set holds `BMI2`'s whole row gets `lzcnt` for `clz` on the base
/// machine, through the record path (`Machine::for_fn`); one whose set holds `bmi2` alone
/// does not (rustc lets it run where `lzcnt` is not).
///
/// Prints: `test sota::x86_64_base_tests::a_functions_own_features_reach_the_emitter ... ok`
#[test]
fn a_functions_own_features_reach_the_emitter() {
    let alloc = test_alloc();
    let isa = crate::Isa { arch: blaze_code::record::Arch::X86_64, lse: false, os: crate::Os::Linux };
    let clz = |features: &str| {
        let func = build(Shape::Un(Op::Clz, Ty::I64), features, alloc);
        let (record, insts, _) =
            crate::emit_sota_record_measured(func.verified(), &NoNames, &RoutinePlaces::NONE, isa, &[], alloc).expect("clz emits on x86-64");
        past(&record.code, insts, &base_names()).expect("the code decodes")
    };
    let whole = clz("+bmi,+bmi2,+lzcnt,+popcnt");
    assert!(whole.iter().any(|b| b.starts_with("Lzcnt")), "the row's features reach the emitter: {whole:?}");
    let part = clz("+bmi2");
    assert!(part.is_empty(), "bmi2 alone keeps the base: {part:?}");
}
