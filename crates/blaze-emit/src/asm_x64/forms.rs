//! One statement of an x86-64 `asm!` template to its machine bytes: the operands read as LLVM's
//! X86AsmParser reads them (Intel syntax, `noprefix`; or AT&T's), then the first form of the
//! mnemonic whose operand kinds the statement has, encoded by the one encoder here (legacy
//! prefixes, REX, the opcode map, ModRM/SIB/displacement, the immediates; or the VEX prefix).
//!
//! Every encoding is the Intel SDM's (Vol. 2, chapter 2 "Instruction Format", and each
//! instruction's opcode table) and is checked against the bytes the pinned shelf clang
//! assembles for the same text (asm_x64/tests.rs, the oracle rows). Where the SDM leaves a
//! choice (the `mov r64, imm` forms, `xchg` with the accumulator, the short accumulator
//! immediates, two-byte VEX), the first form here is the one LLVM chooses, so the bytes are
//! LLVM's.
//!
//! The set is what the x86-64 `asm!` sites of the target workload and the pinned library hold
//! (the survey in pass_x64/asm.rs), widened to each instruction's family: general-purpose
//! arithmetic, logic, shifts, bit tests and scans, moves and extensions, the atomics with their
//! prefixes (`cmpxchg`, `cmpxchg16b`, `xadd`, `xchg`), branches to local labels, the system and
//! hint instructions (`cpuid`, `rdtsc`, `rdtscp`, `xgetbv`, `rdrand`, `rdseed`, the fences,
//! `pause`, `syscall`, prefetches), CRC32 and BMI1/BMI2, and SSE through SSE4.2, AES-NI,
//! PCLMULQDQ, SHA, AVX/AVX2 (VEX), FMA3, FMA4 and F16C on `xmm`/`ymm`. AVX-512 (EVEX: `zmm`,
//! `k` registers, `xmm16`..`xmm31`) is refused by name.

use super::{Syntax, lower, split_word};
use crate::asm::trim;

/// The most operands one statement has here (`vfmaddsd x, x, x, x`; `vpblendvb`).
const ARGS_MOST: usize = 4;

/// The longest x86 instruction.
const INSN_MOST: usize = 15;

// ---------------------------------------------------------------------------------------------
// Operands.

/// A register's file and the operand size of a general one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum File {
    /// A general register of `.0` bytes (1, 2, 4 or 8).
    Gpr(u8),
    /// `ah`, `ch`, `dh`, `bh` (numbers 4..7, encodable only without a REX prefix).
    High8,
    Xmm,
    Ymm,
    Zmm,
    /// An AVX-512 mask register `k0`..`k7`.
    Mask,
    /// A segment register (`es` 0 .. `gs` 5).
    Seg,
    Rip,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Reg {
    pub(crate) file: File,
    pub(crate) num: u8,
}

/// A memory operand: `[base + index*scale + disp]`, `[rip + disp]` or `[rip + 2f]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Mem<'t> {
    /// Its size in bytes from `byte ptr` and kin (or an AT&T suffix); 0 when unsized.
    pub(crate) size: u8,
    pub(crate) seg: Option<u8>,
    pub(crate) base: Option<Reg>,
    pub(crate) index: Option<(Reg, u8)>,
    pub(crate) disp: i64,
    pub(crate) rip: bool,
    /// A local label (`2b`, `2f`) its displacement reaches (with `rip`).
    pub(crate) label: Option<&'t [u8]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Operand<'t> {
    Reg(Reg),
    Mem(Mem<'t>),
    Imm(i128),
    /// A local label reference (`2b`, `2f`): a branch target.
    Label(&'t [u8]),
    /// A `sym` operand (`$sym<n>`, pass_x64/asm.rs renders it).
    Sym(u32),
}

/// A statement read: its mnemonic in lower case, its operands in Intel order (an AT&T
/// statement's reversed), and each operand's text for the error that names it.
pub(crate) struct Statement<'t> {
    pub(crate) mnemonic: &'t [u8],
    pub(crate) ops: [Operand<'t>; ARGS_MOST],
    pub(crate) texts: [&'t [u8]; ARGS_MOST],
    pub(crate) n: usize,
    pub(crate) syntax: Syntax,
    /// A `lock` prefix: `f0` after the segment, address-size and operand-size prefixes.
    pub(crate) lock: bool,
}

type Refusal<'t> = (&'static str, &'t [u8]);

impl<'t> Statement<'t> {
    pub(crate) fn parse(syntax: Syntax, mnemonic: &'t [u8], rest: &'t [u8]) -> Result<Statement<'t>, Refusal<'t>> {
        let mut st = Statement { mnemonic, ops: [Operand::Imm(0); ARGS_MOST], texts: [&[]; ARGS_MOST], n: 0, syntax, lock: false };
        if rest.is_empty() {
            return Ok(st);
        }
        let mut depth = 0i32;
        let mut start = 0usize;
        let mut pieces: [&'t [u8]; ARGS_MOST] = [&[]; ARGS_MOST];
        let mut n = 0usize;
        for (i, &b) in rest.iter().enumerate() {
            match b {
                b'[' | b'(' => depth += 1,
                b']' | b')' => depth -= 1,
                b',' if depth == 0 => {
                    if n == ARGS_MOST {
                        return Err(("a statement of more than four operands", rest));
                    }
                    pieces[n] = trim(&rest[start..i]);
                    n += 1;
                    start = i + 1;
                }
                _ => {}
            }
        }
        if n == ARGS_MOST {
            return Err(("a statement of more than four operands", rest));
        }
        pieces[n] = trim(&rest[start..]);
        n += 1;
        for (k, &text) in pieces[..n].iter().enumerate() {
            let op = match syntax {
                Syntax::Intel => intel_operand(text)?,
                Syntax::Att => att_operand(text)?,
            };
            // AT&T writes the destination last.
            let at = match syntax {
                Syntax::Intel => k,
                Syntax::Att => n - 1 - k,
            };
            st.ops[at] = op;
            st.texts[at] = text;
        }
        st.n = n;
        Ok(st)
    }

    fn ops(&self) -> &[Operand<'t>] {
        &self.ops[..self.n]
    }
}

/// The register named `name` (any case, no `%`).
pub(crate) fn register(name: &[u8]) -> Option<Reg> {
    let l = lower(name);
    let n = l.as_slice();
    const Q: [&[u8]; 16] = [b"rax", b"rcx", b"rdx", b"rbx", b"rsp", b"rbp", b"rsi", b"rdi", b"r8", b"r9", b"r10", b"r11", b"r12", b"r13", b"r14", b"r15"];
    const D: [&[u8]; 8] = [b"eax", b"ecx", b"edx", b"ebx", b"esp", b"ebp", b"esi", b"edi"];
    const W: [&[u8]; 8] = [b"ax", b"cx", b"dx", b"bx", b"sp", b"bp", b"si", b"di"];
    const B: [&[u8]; 8] = [b"al", b"cl", b"dl", b"bl", b"spl", b"bpl", b"sil", b"dil"];
    const H: [&[u8]; 4] = [b"ah", b"ch", b"dh", b"bh"];
    const SEG: [&[u8]; 6] = [b"es", b"cs", b"ss", b"ds", b"fs", b"gs"];
    let find = |table: &[&[u8]], file: File, base: u8| table.iter().position(|&t| t == n).map(|i| Reg { file, num: base + i as u8 });
    if let Some(r) = find(&Q, File::Gpr(8), 0)
        .or_else(|| find(&D, File::Gpr(4), 0))
        .or_else(|| find(&W, File::Gpr(2), 0))
        .or_else(|| find(&B, File::Gpr(1), 0))
        .or_else(|| find(&H, File::High8, 4))
        .or_else(|| find(&SEG, File::Seg, 0))
    {
        return Some(r);
    }
    if n == b"rip" {
        return Some(Reg { file: File::Rip, num: 0 });
    }
    // r8..r15 with a width suffix.
    if let Some(digits) = n.strip_prefix(b"r") {
        let (num, suffix) = digits.split_at(digits.iter().position(|b| !b.is_ascii_digit()).unwrap_or(digits.len()));
        let k = small(num)?;
        if !(8..=15).contains(&k) {
            return None;
        }
        let bytes = match suffix {
            b"d" => 4,
            b"w" => 2,
            b"b" | b"l" => 1,
            _ => return None,
        };
        return Some(Reg { file: File::Gpr(bytes), num: k });
    }
    for (prefix, file, most) in [(&b"xmm"[..], File::Xmm, 31), (b"ymm", File::Ymm, 31), (b"zmm", File::Zmm, 31), (b"k", File::Mask, 7)] {
        if let Some(digits) = n.strip_prefix(prefix) {
            let k = small(digits)?;
            return (k <= most).then_some(Reg { file, num: k });
        }
    }
    None
}

/// A decimal number of one or two digits, no leading zero.
fn small(digits: &[u8]) -> Option<u8> {
    match digits {
        [d] if d.is_ascii_digit() => Some(d - b'0'),
        [a, b] if a.is_ascii_digit() && b.is_ascii_digit() && *a != b'0' => Some((a - b'0') * 10 + (b - b'0')),
        _ => None,
    }
}

/// A number as LLVM reads one: decimal, `0x` hex, `0b` binary, `0o` octal, Intel's `0ffh`, a
/// character `'a'`, with leading `-`, `+` or `~`, and sums and differences of such terms.
pub(crate) fn number(text: &[u8]) -> Option<i128> {
    let text = trim(text);
    if text.is_empty() {
        return None;
    }
    // Split on a top-level `+`/`-` that follows a term.
    let mut split = None;
    for (i, &b) in text.iter().enumerate().skip(1) {
        if (b == b'+' || b == b'-') && !matches!(text[..i].iter().rev().find(|c| !c.is_ascii_whitespace()), Some(b'+' | b'-' | b'~' | b'*')) {
            split = Some(i);
        }
    }
    if let Some(i) = split {
        let (a, b) = (number(&text[..i])?, number(&text[i + 1..])?);
        return match text[i] {
            b'+' => a.checked_add(b),
            _ => a.checked_sub(b),
        };
    }
    match text[0] {
        b'-' => return number(&text[1..])?.checked_neg(),
        b'+' => return number(&text[1..]),
        b'~' => return Some(!(number(&text[1..])? as u64) as i128),
        b'(' if text.last() == Some(&b')') => return number(&text[1..text.len() - 1]),
        b'\'' if text.len() == 3 && text[2] == b'\'' => return Some(i128::from(text[1])),
        _ => {}
    }
    let l = lower(text);
    let s = l.as_slice();
    let (digits, radix) = if let Some(h) = s.strip_prefix(b"0x") {
        (h, 16)
    } else if let Some(b) = s.strip_prefix(b"0b") {
        (b, 2)
    } else if let Some(o) = s.strip_prefix(b"0o") {
        (o, 8)
    } else if let Some(h) = s.strip_suffix(b"h") {
        if !h.first()?.is_ascii_digit() {
            return None;
        }
        (h, 16)
    } else {
        (s, 10)
    };
    if digits.is_empty() || digits.len() > 40 {
        return None;
    }
    let mut value: i128 = 0;
    for &d in digits {
        let v = match d {
            b'0'..=b'9' => d - b'0',
            b'a'..=b'f' => d - b'a' + 10,
            _ => return None,
        };
        if u32::from(v) >= radix {
            return None;
        }
        value = value.checked_mul(i128::from(radix))?.checked_add(i128::from(v))?;
    }
    (value <= i128::from(u64::MAX)).then_some(value)
}

/// A local label reference `2b`/`2f` (digits then the direction).
fn label_ref(text: &[u8]) -> bool {
    matches!(text.split_last(), Some((b'b' | b'f' | b'B' | b'F', digits)) if !digits.is_empty() && digits.iter().all(u8::is_ascii_digit))
}

/// `$sym<n>`: a `sym` operand as pass_x64/asm.rs renders it.
fn sym_ref(text: &[u8]) -> Option<u32> {
    let digits = text.strip_prefix(b"$sym")?;
    if digits.is_empty() || digits.len() > 9 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    Some(digits.iter().fold(0u32, |a, d| a * 10 + u32::from(d - b'0')))
}

/// The size `byte ptr` and kin name, in bytes.
fn size_word(word: &[u8]) -> Option<u8> {
    Some(match lower(word).as_slice() {
        b"byte" => 1,
        b"word" => 2,
        b"dword" => 4,
        b"fword" => 6,
        b"qword" | b"mmword" => 8,
        b"tbyte" => 10,
        b"xmmword" | b"oword" => 16,
        b"ymmword" => 32,
        b"zmmword" => 64,
        _ => return None,
    })
}

fn intel_operand(text: &[u8]) -> Result<Operand<'_>, Refusal<'_>> {
    if text.is_empty() {
        return Err(("an empty operand", text));
    }
    if let Some(r) = register(text) {
        return Ok(Operand::Reg(r));
    }
    if let Some(s) = sym_ref(text) {
        return Ok(Operand::Sym(s));
    }
    if label_ref(text) {
        return Ok(Operand::Label(text));
    }
    // `<size> ptr`, then an optional segment, then `[..]` or a segment's absolute address.
    let mut rest = text;
    let mut size = 0u8;
    let (first, after) = split_word(rest);
    if let Some(s) = size_word(first) {
        size = s;
        let (ptr, after_ptr) = split_word(after);
        rest = match lower(ptr).as_slice() {
            b"ptr" => after_ptr,
            _ => after,
        };
    }
    let mut seg = None;
    if let Some(colon) = rest.iter().position(|&b| b == b':') {
        let name = trim(&rest[..colon]);
        if let Some(Reg { file: File::Seg, num }) = register(name) {
            seg = Some(num);
            rest = trim(&rest[colon + 1..]);
        }
    }
    if rest.first() == Some(&b'[') {
        let close = rest.iter().rposition(|&b| b == b']').ok_or(("a memory operand without its `]`", text))?;
        if !trim(&rest[close + 1..]).is_empty() {
            return Err(("text after a memory operand's `]`", text));
        }
        let mut inner = trim(&rest[1..close]);
        // `[fs:0x28]`.
        if let Some(colon) = inner.iter().position(|&b| b == b':') {
            if let Some(Reg { file: File::Seg, num }) = register(trim(&inner[..colon])) {
                seg = Some(num);
                inner = trim(&inner[colon + 1..]);
            }
        }
        let mut mem = address(inner, text)?;
        mem.size = size;
        mem.seg = seg;
        return Ok(Operand::Mem(mem));
    }
    if seg.is_some() {
        let disp = number(rest).ok_or(("a segment's address that is not a number", text))?;
        let disp = i64::try_from(disp).map_err(|_| ("an address past 64 bits", text))?;
        return Ok(Operand::Mem(Mem { size, seg, base: None, index: None, disp, rip: false, label: None }));
    }
    if size != 0 {
        return Err(("a sized operand that is not a memory operand", text));
    }
    let value = number(text).ok_or(("an operand that is no register, memory operand, number, local label or `sym`", text))?;
    Ok(Operand::Imm(value))
}

/// The inside of `[..]`: terms joined by `+` and `-`, each a register, `register*scale`,
/// `scale*register`, a number, `rip` or a local label.
fn address<'t>(inner: &'t [u8], whole: &'t [u8]) -> Result<Mem<'t>, Refusal<'t>> {
    let mut mem = Mem { size: 0, seg: None, base: None, index: None, disp: 0, rip: false, label: None };
    if inner.is_empty() {
        return Err(("an empty memory operand", whole));
    }
    let mut start = 0usize;
    let mut negative = false;
    let mut i = 0usize;
    loop {
        let at_end = i == inner.len();
        let sign = !at_end && (inner[i] == b'+' || inner[i] == b'-') && i > start;
        if at_end || sign {
            let term = trim(&inner[start..i]);
            term_into(&mut mem, term, negative, whole)?;
            if at_end {
                break;
            }
            negative = inner[i] == b'-';
            start = i + 1;
            // A sign right after an operator (`- -8`) belongs to the next term.
            while start < inner.len() && inner[start].is_ascii_whitespace() {
                start += 1;
            }
            i = start;
            if i < inner.len() && (inner[i] == b'-' || inner[i] == b'+') {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    Ok(mem)
}

fn term_into<'t>(mem: &mut Mem<'t>, term: &'t [u8], negative: bool, whole: &'t [u8]) -> Result<(), Refusal<'t>> {
    if term.is_empty() {
        return Err(("an empty term in a memory operand", whole));
    }
    if let Some(star) = term.iter().position(|&b| b == b'*') {
        let (a, b) = (trim(&term[..star]), trim(&term[star + 1..]));
        let (reg, scale) = match (register(a), register(b)) {
            (Some(r), None) => (r, number(b)),
            (None, Some(r)) => (r, number(a)),
            _ => return Err(("a scaled term that is not a register times a number", term)),
        };
        let scale = match scale {
            Some(s @ (1 | 2 | 4 | 8)) => s as u8,
            _ => return Err(("a scale other than 1, 2, 4 or 8", term)),
        };
        if negative || mem.index.is_some() {
            return Err(("a second index register, or a negated one", term));
        }
        mem.index = Some((reg, scale));
        return Ok(());
    }
    if let Some(r) = register(term) {
        if negative {
            return Err(("a negated register in a memory operand", term));
        }
        if r.file == File::Rip {
            mem.rip = true;
            return Ok(());
        }
        if mem.base.is_none() {
            mem.base = Some(r);
        } else if mem.index.is_none() {
            mem.index = Some((r, 1));
        } else {
            return Err(("a memory operand of three registers", term));
        }
        return Ok(());
    }
    if label_ref(term) {
        if negative || mem.label.is_some() {
            return Err(("a negated or second label in a memory operand", term));
        }
        mem.label = Some(term);
        return Ok(());
    }
    let value = number(term).ok_or(("a memory operand's term that is no register, number or local label", term))?;
    let value = i64::try_from(if negative { -value } else { value }).map_err(|_| ("a displacement past 64 bits", term))?;
    mem.disp = mem.disp.checked_add(value).ok_or(("a displacement past 64 bits", term))?;
    Ok(())
}

fn att_operand(text: &[u8]) -> Result<Operand<'_>, Refusal<'_>> {
    let text = match text.strip_prefix(b"*") {
        Some(t) => trim(t),
        None => text,
    };
    if let Some(name) = text.strip_prefix(b"%") {
        if let Some(r) = register(name) {
            if !text.contains(&b':') {
                return Ok(Operand::Reg(r));
            }
        }
    }
    if let Some(imm) = text.strip_prefix(b"$") {
        if let Some(s) = sym_ref(text) {
            return Ok(Operand::Sym(s));
        }
        let value = number(imm).ok_or(("an immediate that is not a number", text))?;
        return Ok(Operand::Imm(value));
    }
    if label_ref(text) {
        return Ok(Operand::Label(text));
    }
    // `%seg:disp(base, index, scale)`.
    let mut rest = text;
    let mut seg = None;
    if let Some(colon) = rest.iter().position(|&b| b == b':') {
        let name = trim(&rest[..colon]);
        match name.strip_prefix(b"%").and_then(register) {
            Some(Reg { file: File::Seg, num }) => {
                seg = Some(num);
                rest = trim(&rest[colon + 1..]);
            }
            _ => return Err(("a `:` that does not follow a segment register", text)),
        }
    }
    let mut mem = Mem { size: 0, seg, base: None, index: None, disp: 0, rip: false, label: None };
    let open = rest.iter().position(|&b| b == b'(');
    let disp_text = trim(&rest[..open.unwrap_or(rest.len())]);
    if !disp_text.is_empty() {
        if label_ref(disp_text) {
            mem.label = Some(disp_text);
        } else {
            let d = number(disp_text).ok_or(("a displacement that is not a number", text))?;
            mem.disp = i64::try_from(d).map_err(|_| ("a displacement past 64 bits", text))?;
        }
    }
    if let Some(open) = open {
        if rest.last() != Some(&b')') {
            return Err(("a memory operand without its `)`", text));
        }
        let inner = &rest[open + 1..rest.len() - 1];
        let mut parts = inner.split(|&b| b == b',');
        let reg_of = |p: &'_ [u8]| -> Option<Option<Reg>> {
            let p = trim(p);
            if p.is_empty() {
                return Some(None);
            }
            p.strip_prefix(b"%").and_then(register).map(Some)
        };
        let base = reg_of(parts.next().unwrap_or(&[])).ok_or(("a base that is not a register", text))?;
        match base {
            Some(Reg { file: File::Rip, .. }) => mem.rip = true,
            b => mem.base = b,
        }
        if let Some(index) = parts.next() {
            let index = reg_of(index).ok_or(("an index that is not a register", text))?;
            let scale = match parts.next().map(trim) {
                None | Some([]) => 1,
                Some(s) => match number(s) {
                    Some(v @ (1 | 2 | 4 | 8)) => v as u8,
                    _ => return Err(("a scale other than 1, 2, 4 or 8", text)),
                },
            };
            mem.index = index.map(|r| (r, scale));
        }
        if parts.next().is_some() {
            return Err(("a memory operand of more than three parts", text));
        }
    } else if mem.label.is_none() && seg.is_none() {
        return Err(("an operand that is no register, immediate, memory operand or local label", text));
    }
    Ok(Operand::Mem(mem))
}

// ---------------------------------------------------------------------------------------------
// Forms.

/// General register sizes, as a mask.
const B: u8 = 1;
const W: u8 = 2;
const D: u8 = 4;
const Q: u8 = 8;
/// 16, 32 or 64 bits: the operand size the form takes from its operands.
const V: u8 = W | D | Q;
const DQ: u8 = D | Q;

/// An operand kind a form takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum K {
    /// A general register whose size is in the mask.
    R(u8),
    /// A general register or memory whose size is in the mask (memory may be unsized).
    Rm(u8),
    /// Memory whose size is in the mask (0: any size; memory may be unsized).
    M(u8),
    /// Memory of exactly this many bytes (16: `xmmword`; 0: any), or unsized.
    Mb(u8),
    /// The accumulator of a size in the mask.
    Acc(u8),
    /// `cl`.
    Cl,
    /// The immediate 1 (the one-bit shifts).
    One,
    /// An 8-bit immediate (signed or not).
    Ib,
    /// An 8-bit immediate sign-extended to the operand size.
    Ibs,
    /// A 32-bit immediate (16-bit at a 16-bit operand size), sign-extended at 64.
    Iz,
    /// A 32-bit immediate sign-extended to 64 bits.
    Is32,
    /// A 64-bit immediate.
    Iq,
    /// An `xmm` register (`xmm0`..`xmm15`).
    X,
    /// `xmm0` (the implicit operand of `pblendvb`, `blendvps`, `sha256rnds2`).
    X0,
    /// An `xmm` register or memory of this many bytes (0: any size).
    Xm(u8),
    /// An `xmm` or `ymm` register: the VEX length.
    Vr,
    /// An `xmm`/`ymm` register or memory of the vector's size.
    Vm,
    /// A `ymm` register.
    Y,
    /// A `ymm` register or 32 bytes of memory.
    Ym,
    /// An `xmm`/`ymm` register in bits 7:4 of the immediate byte (FMA4, `vpblendvb`).
    Is4,
}

/// How the operand size makes prefixes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sz {
    /// No operand-size prefix nor REX.W.
    N,
    /// From the operands: 16 bits `66`, 32 none, 64 REX.W.
    V,
    /// 64 bits by default (`push`, `pop`, indirect `call`/`jmp`): 16 bits `66`, 64 none.
    DefQ,
    /// REX.W always.
    Q,
    /// `66` always (a 16-bit form whose size its operands do not give).
    W16,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Map {
    /// The one-byte opcodes.
    Base,
    M0f,
    M0f38,
    M0f3a,
}

/// The ModRM byte's source.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mo {
    /// No ModRM byte.
    No,
    /// `reg` from operand `.0`, `r/m` from operand `.1`.
    R(u8, u8),
    /// `reg` the digit `.0`, `r/m` from operand `.1`.
    D(u8, u8),
    /// The register of operand `.0` in the opcode's low three bits.
    Plus(u8),
}

/// The VEX prefix's length.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Vl {
    L0,
    L1,
    /// From the vector operands (`xmm` 0, `ymm` 1).
    Op,
}

/// The VEX prefix's W.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Vw {
    W0,
    W1,
    /// W1 at a 64-bit general operand size.
    Size,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Vx {
    No,
    /// `vvvv` from operand `v` (none: `1111`).
    Vex { l: Vl, w: Vw, v: Option<u8> },
}

#[derive(Clone, Copy, Debug)]
struct Form {
    mn: &'static [u8],
    ops: &'static [K],
    sz: Sz,
    /// A mandatory prefix: `66`, `f2`, `f3` or 0.
    pfx: u8,
    map: Map,
    op: u8,
    mo: Mo,
    vex: Vx,
}

const fn l(mn: &'static [u8], ops: &'static [K], sz: Sz, pfx: u8, map: Map, op: u8, mo: Mo) -> Form {
    Form { mn, ops, sz, pfx, map, op, mo, vex: Vx::No }
}

const fn vx(mn: &'static [u8], ops: &'static [K], pfx: u8, map: Map, op: u8, mo: Mo, l: Vl, w: Vw, v: Option<u8>) -> Form {
    Form { mn, ops, sz: Sz::N, pfx, map, op, mo, vex: Vx::Vex { l, w, v } }
}

/// A VEX form over general registers (BMI1, BMI2): the size from the operands, W1 at 64 bits.
const fn vg(mn: &'static [u8], ops: &'static [K], pfx: u8, map: Map, op: u8, mo: Mo, v: Option<u8>) -> Form {
    Form { mn, ops, sz: Sz::V, pfx, map, op, mo, vex: Vx::Vex { l: Vl::L0, w: Vw::Size, v } }
}

use K::*;
use Map::*;
use Mo::{D as Dg, Plus, R as Rr};

/// The ALU group `add`..`cmp`, by its digit.
macro_rules! alu {
    ($mn:literal, $d:literal) => {
        [
            l($mn, &[Rm(B), R(B)], Sz::N, 0, Base, $d * 8, Rr(1, 0)),
            l($mn, &[Rm(V), R(V)], Sz::V, 0, Base, $d * 8 + 1, Rr(1, 0)),
            l($mn, &[R(B), Rm(B)], Sz::N, 0, Base, $d * 8 + 2, Rr(0, 1)),
            l($mn, &[R(V), Rm(V)], Sz::V, 0, Base, $d * 8 + 3, Rr(0, 1)),
            l($mn, &[Acc(B), Ib], Sz::N, 0, Base, $d * 8 + 4, Mo::No),
            l($mn, &[Rm(V), Ibs], Sz::V, 0, Base, 0x83, Dg($d, 0)),
            l($mn, &[Acc(V), Iz], Sz::V, 0, Base, $d * 8 + 5, Mo::No),
            l($mn, &[Rm(B), Ib], Sz::N, 0, Base, 0x80, Dg($d, 0)),
            l($mn, &[Rm(V), Iz], Sz::V, 0, Base, 0x81, Dg($d, 0)),
        ]
    };
}

/// The shift and rotate group, by its digit.
macro_rules! shift {
    ($mn:literal, $d:literal) => {
        [
            l($mn, &[Rm(B), One], Sz::N, 0, Base, 0xd0, Dg($d, 0)),
            l($mn, &[Rm(B), Cl], Sz::N, 0, Base, 0xd2, Dg($d, 0)),
            l($mn, &[Rm(B), Ib], Sz::N, 0, Base, 0xc0, Dg($d, 0)),
            l($mn, &[Rm(V), One], Sz::V, 0, Base, 0xd1, Dg($d, 0)),
            l($mn, &[Rm(V), Cl], Sz::V, 0, Base, 0xd3, Dg($d, 0)),
            l($mn, &[Rm(V), Ib], Sz::V, 0, Base, 0xc1, Dg($d, 0)),
        ]
    };
}

/// The one-operand group of `f6`/`f7`, by its digit.
macro_rules! unary {
    ($mn:literal, $d:literal) => {
        [l($mn, &[Rm(B)], Sz::N, 0, Base, 0xf6, Dg($d, 0)), l($mn, &[Rm(V)], Sz::V, 0, Base, 0xf7, Dg($d, 0))]
    };
}

/// `bt`, `bts`, `btr`, `btc`: the register form's opcode and the immediate form's digit.
macro_rules! bit {
    ($mn:literal, $op:literal, $d:literal) => {
        [l($mn, &[Rm(V), R(V)], Sz::V, 0, M0f, $op, Rr(1, 0)), l($mn, &[Rm(V), Ib], Sz::V, 0, M0f, 0xba, Dg($d, 0))]
    };
}

/// An instruction of no operand: its bytes.
struct Fixed {
    mn: &'static [u8],
    bytes: &'static [u8],
}

const FIXED: &[Fixed] = &[
    Fixed { mn: b"nop", bytes: &[0x90] },
    Fixed { mn: b"pause", bytes: &[0xf3, 0x90] },
    Fixed { mn: b"ud2", bytes: &[0x0f, 0x0b] },
    Fixed { mn: b"int3", bytes: &[0xcc] },
    Fixed { mn: b"hlt", bytes: &[0xf4] },
    Fixed { mn: b"syscall", bytes: &[0x0f, 0x05] },
    Fixed { mn: b"cpuid", bytes: &[0x0f, 0xa2] },
    Fixed { mn: b"rdtsc", bytes: &[0x0f, 0x31] },
    Fixed { mn: b"rdtscp", bytes: &[0x0f, 0x01, 0xf9] },
    Fixed { mn: b"rdpmc", bytes: &[0x0f, 0x33] },
    Fixed { mn: b"xgetbv", bytes: &[0x0f, 0x01, 0xd0] },
    Fixed { mn: b"lfence", bytes: &[0x0f, 0xae, 0xe8] },
    Fixed { mn: b"mfence", bytes: &[0x0f, 0xae, 0xf0] },
    Fixed { mn: b"sfence", bytes: &[0x0f, 0xae, 0xf8] },
    Fixed { mn: b"ret", bytes: &[0xc3] },
    Fixed { mn: b"leave", bytes: &[0xc9] },
    Fixed { mn: b"clc", bytes: &[0xf8] },
    Fixed { mn: b"stc", bytes: &[0xf9] },
    Fixed { mn: b"cmc", bytes: &[0xf5] },
    Fixed { mn: b"cld", bytes: &[0xfc] },
    Fixed { mn: b"std", bytes: &[0xfd] },
    Fixed { mn: b"lahf", bytes: &[0x9f] },
    Fixed { mn: b"sahf", bytes: &[0x9e] },
    Fixed { mn: b"pushfq", bytes: &[0x9c] },
    Fixed { mn: b"popfq", bytes: &[0x9d] },
    Fixed { mn: b"pushf", bytes: &[0x9c] },
    Fixed { mn: b"popf", bytes: &[0x9d] },
    Fixed { mn: b"cwd", bytes: &[0x66, 0x99] },
    Fixed { mn: b"cdq", bytes: &[0x99] },
    Fixed { mn: b"cqo", bytes: &[0x48, 0x99] },
    Fixed { mn: b"cbw", bytes: &[0x66, 0x98] },
    Fixed { mn: b"cwde", bytes: &[0x98] },
    Fixed { mn: b"cdqe", bytes: &[0x48, 0x98] },
    Fixed { mn: b"endbr64", bytes: &[0xf3, 0x0f, 0x1e, 0xfa] },
    Fixed { mn: b"xend", bytes: &[0x0f, 0x01, 0xd5] },
    Fixed { mn: b"xtest", bytes: &[0x0f, 0x01, 0xd6] },
    Fixed { mn: b"rdpkru", bytes: &[0x0f, 0x01, 0xee] },
    Fixed { mn: b"emms", bytes: &[0x0f, 0x77] },
    Fixed { mn: b"vzeroupper", bytes: &[0xc5, 0xf8, 0x77] },
    Fixed { mn: b"vzeroall", bytes: &[0xc5, 0xfc, 0x77] },
    Fixed { mn: b"movsb", bytes: &[0xa4] },
    Fixed { mn: b"movsw", bytes: &[0x66, 0xa5] },
    Fixed { mn: b"movsd", bytes: &[0xa5] },
    Fixed { mn: b"movsq", bytes: &[0x48, 0xa5] },
    Fixed { mn: b"stosb", bytes: &[0xaa] },
    Fixed { mn: b"stosw", bytes: &[0x66, 0xab] },
    Fixed { mn: b"stosd", bytes: &[0xab] },
    Fixed { mn: b"stosq", bytes: &[0x48, 0xab] },
    Fixed { mn: b"lodsb", bytes: &[0xac] },
    Fixed { mn: b"lodsq", bytes: &[0x48, 0xad] },
    Fixed { mn: b"scasb", bytes: &[0xae] },
    Fixed { mn: b"cmpsb", bytes: &[0xa6] },
];

/// The general-purpose, system and scalar forms, in LLVM's order of preference per mnemonic.
const GPR: &[[Form; 9]] = &[alu!(b"add", 0), alu!(b"or", 1), alu!(b"adc", 2), alu!(b"sbb", 3), alu!(b"and", 4), alu!(b"sub", 5), alu!(b"xor", 6), alu!(b"cmp", 7)];

const SHIFTS: &[[Form; 6]] = &[
    shift!(b"rol", 0),
    shift!(b"ror", 1),
    shift!(b"rcl", 2),
    shift!(b"rcr", 3),
    shift!(b"shl", 4),
    shift!(b"sal", 4),
    shift!(b"shr", 5),
    shift!(b"sar", 7),
];

const UNARY: &[[Form; 2]] = &[
    unary!(b"not", 2),
    unary!(b"neg", 3),
    unary!(b"mul", 4),
    unary!(b"imul", 5),
    unary!(b"div", 6),
    unary!(b"idiv", 7),
    [l(b"inc", &[Rm(B)], Sz::N, 0, Base, 0xfe, Dg(0, 0)), l(b"inc", &[Rm(V)], Sz::V, 0, Base, 0xff, Dg(0, 0))],
    [l(b"dec", &[Rm(B)], Sz::N, 0, Base, 0xfe, Dg(1, 0)), l(b"dec", &[Rm(V)], Sz::V, 0, Base, 0xff, Dg(1, 0))],
    bit!(b"bt", 0xa3, 4),
    bit!(b"bts", 0xab, 5),
    bit!(b"btr", 0xb3, 6),
    bit!(b"btc", 0xbb, 7),
];

const FORMS: &[Form] = &[
    // mov (the r64-immediate forms in LLVM's order: sign-extended 32 bits, then 64).
    l(b"mov", &[Rm(B), R(B)], Sz::N, 0, Base, 0x88, Rr(1, 0)),
    l(b"mov", &[Rm(V), R(V)], Sz::V, 0, Base, 0x89, Rr(1, 0)),
    l(b"mov", &[R(B), Rm(B)], Sz::N, 0, Base, 0x8a, Rr(0, 1)),
    l(b"mov", &[R(V), Rm(V)], Sz::V, 0, Base, 0x8b, Rr(0, 1)),
    l(b"mov", &[R(B), Ib], Sz::N, 0, Base, 0xb0, Plus(0)),
    l(b"mov", &[R(Q), Is32], Sz::Q, 0, Base, 0xc7, Dg(0, 0)),
    l(b"mov", &[R(Q), Iq], Sz::Q, 0, Base, 0xb8, Plus(0)),
    l(b"mov", &[R(W | D), Iz], Sz::V, 0, Base, 0xb8, Plus(0)),
    l(b"mov", &[Rm(B), Ib], Sz::N, 0, Base, 0xc6, Dg(0, 0)),
    l(b"mov", &[Rm(V), Iz], Sz::V, 0, Base, 0xc7, Dg(0, 0)),
    l(b"movabs", &[R(Q), Iq], Sz::Q, 0, Base, 0xb8, Plus(0)),
    l(b"lea", &[R(V), M(0)], Sz::V, 0, Base, 0x8d, Rr(0, 1)),
    l(b"test", &[Rm(B), R(B)], Sz::N, 0, Base, 0x84, Rr(1, 0)),
    l(b"test", &[Rm(V), R(V)], Sz::V, 0, Base, 0x85, Rr(1, 0)),
    l(b"test", &[Acc(B), Ib], Sz::N, 0, Base, 0xa8, Mo::No),
    l(b"test", &[Acc(V), Iz], Sz::V, 0, Base, 0xa9, Mo::No),
    l(b"test", &[Rm(B), Ib], Sz::N, 0, Base, 0xf6, Dg(0, 0)),
    l(b"test", &[Rm(V), Iz], Sz::V, 0, Base, 0xf7, Dg(0, 0)),
    l(b"imul", &[R(V), Rm(V)], Sz::V, 0, M0f, 0xaf, Rr(0, 1)),
    l(b"imul", &[R(V), Rm(V), Ibs], Sz::V, 0, Base, 0x6b, Rr(0, 1)),
    l(b"imul", &[R(V), Rm(V), Iz], Sz::V, 0, Base, 0x69, Rr(0, 1)),
    l(b"shld", &[Rm(V), R(V), Ib], Sz::V, 0, M0f, 0xa4, Rr(1, 0)),
    l(b"shld", &[Rm(V), R(V), Cl], Sz::V, 0, M0f, 0xa5, Rr(1, 0)),
    l(b"shrd", &[Rm(V), R(V), Ib], Sz::V, 0, M0f, 0xac, Rr(1, 0)),
    l(b"shrd", &[Rm(V), R(V), Cl], Sz::V, 0, M0f, 0xad, Rr(1, 0)),
    l(b"bsf", &[R(V), Rm(V)], Sz::V, 0, M0f, 0xbc, Rr(0, 1)),
    l(b"bsr", &[R(V), Rm(V)], Sz::V, 0, M0f, 0xbd, Rr(0, 1)),
    l(b"tzcnt", &[R(V), Rm(V)], Sz::V, 0xf3, M0f, 0xbc, Rr(0, 1)),
    l(b"lzcnt", &[R(V), Rm(V)], Sz::V, 0xf3, M0f, 0xbd, Rr(0, 1)),
    l(b"popcnt", &[R(V), Rm(V)], Sz::V, 0xf3, M0f, 0xb8, Rr(0, 1)),
    l(b"bswap", &[R(DQ)], Sz::V, 0, M0f, 0xc8, Plus(0)),
    // xchg: the accumulator's short form first, as LLVM's.
    l(b"xchg", &[Acc(DQ), R(DQ)], Sz::V, 0, Base, 0x90, Plus(1)),
    l(b"xchg", &[R(DQ), Acc(DQ)], Sz::V, 0, Base, 0x90, Plus(0)),
    l(b"xchg", &[Acc(W), R(W)], Sz::V, 0, Base, 0x90, Plus(1)),
    l(b"xchg", &[R(W), Acc(W)], Sz::V, 0, Base, 0x90, Plus(0)),
    // Two registers: ModRM.reg the first, as LLVM's.
    l(b"xchg", &[R(B), Rm(B)], Sz::N, 0, Base, 0x86, Rr(0, 1)),
    l(b"xchg", &[R(V), Rm(V)], Sz::V, 0, Base, 0x87, Rr(0, 1)),
    l(b"xchg", &[M(B), R(B)], Sz::N, 0, Base, 0x86, Rr(1, 0)),
    l(b"xchg", &[M(V), R(V)], Sz::V, 0, Base, 0x87, Rr(1, 0)),
    l(b"cmpxchg", &[Rm(B), R(B)], Sz::N, 0, M0f, 0xb0, Rr(1, 0)),
    l(b"cmpxchg", &[Rm(V), R(V)], Sz::V, 0, M0f, 0xb1, Rr(1, 0)),
    l(b"cmpxchg8b", &[Mb(8)], Sz::N, 0, M0f, 0xc7, Dg(1, 0)),
    l(b"cmpxchg16b", &[Mb(16)], Sz::Q, 0, M0f, 0xc7, Dg(1, 0)),
    l(b"xadd", &[Rm(B), R(B)], Sz::N, 0, M0f, 0xc0, Rr(1, 0)),
    l(b"xadd", &[Rm(V), R(V)], Sz::V, 0, M0f, 0xc1, Rr(1, 0)),
    l(b"movzx", &[R(V), Rm(B)], Sz::V, 0, M0f, 0xb6, Rr(0, 1)),
    l(b"movzx", &[R(DQ), Rm(W)], Sz::V, 0, M0f, 0xb7, Rr(0, 1)),
    l(b"movsx", &[R(V), Rm(B)], Sz::V, 0, M0f, 0xbe, Rr(0, 1)),
    l(b"movsx", &[R(DQ), Rm(W)], Sz::V, 0, M0f, 0xbf, Rr(0, 1)),
    l(b"movsxd", &[R(Q), Rm(D)], Sz::Q, 0, Base, 0x63, Rr(0, 1)),
    l(b"push", &[R(Q | W)], Sz::DefQ, 0, Base, 0x50, Plus(0)),
    l(b"push", &[Ibs], Sz::N, 0, Base, 0x6a, Mo::No),
    l(b"push", &[Is32], Sz::N, 0, Base, 0x68, Mo::No),
    l(b"push", &[M(Q | W)], Sz::DefQ, 0, Base, 0xff, Dg(6, 0)),
    l(b"pop", &[R(Q | W)], Sz::DefQ, 0, Base, 0x58, Plus(0)),
    l(b"pop", &[M(Q | W)], Sz::DefQ, 0, Base, 0x8f, Dg(0, 0)),
    l(b"int", &[Ib], Sz::N, 0, Base, 0xcd, Mo::No),
    l(b"nop", &[Rm(W | D)], Sz::V, 0, M0f, 0x1f, Dg(0, 0)),
    l(b"rdrand", &[R(V)], Sz::V, 0, M0f, 0xc7, Dg(6, 0)),
    l(b"rdseed", &[R(V)], Sz::V, 0, M0f, 0xc7, Dg(7, 0)),
    l(b"rdpid", &[R(Q)], Sz::N, 0xf3, M0f, 0xc7, Dg(7, 0)),
    l(b"clflush", &[Mb(1)], Sz::N, 0, M0f, 0xae, Dg(7, 0)),
    l(b"clflushopt", &[Mb(1)], Sz::N, 0x66, M0f, 0xae, Dg(7, 0)),
    l(b"prefetchnta", &[Mb(1)], Sz::N, 0, M0f, 0x18, Dg(0, 0)),
    l(b"prefetcht0", &[Mb(1)], Sz::N, 0, M0f, 0x18, Dg(1, 0)),
    l(b"prefetcht1", &[Mb(1)], Sz::N, 0, M0f, 0x18, Dg(2, 0)),
    l(b"prefetcht2", &[Mb(1)], Sz::N, 0, M0f, 0x18, Dg(3, 0)),
    l(b"prefetchw", &[Mb(1)], Sz::N, 0, M0f, 0x0d, Dg(1, 0)),
    l(b"ldmxcsr", &[Mb(4)], Sz::N, 0, M0f, 0xae, Dg(2, 0)),
    l(b"stmxcsr", &[Mb(4)], Sz::N, 0, M0f, 0xae, Dg(3, 0)),
    l(b"fldcw", &[Mb(2)], Sz::N, 0, Base, 0xd9, Dg(5, 0)),
    l(b"fnstcw", &[Mb(2)], Sz::N, 0, Base, 0xd9, Dg(7, 0)),
    l(b"xsave", &[Mb(0)], Sz::N, 0, M0f, 0xae, Dg(4, 0)),
    l(b"xrstor", &[Mb(0)], Sz::N, 0, M0f, 0xae, Dg(5, 0)),
    l(b"xsave64", &[Mb(0)], Sz::Q, 0, M0f, 0xae, Dg(4, 0)),
    l(b"xrstor64", &[Mb(0)], Sz::Q, 0, M0f, 0xae, Dg(5, 0)),
    l(b"crc32", &[R(D), Rm(B)], Sz::N, 0xf2, M0f38, 0xf0, Rr(0, 1)),
    l(b"crc32", &[R(D), Rm(W)], Sz::W16, 0xf2, M0f38, 0xf1, Rr(0, 1)),
    l(b"crc32", &[R(D), Rm(D)], Sz::N, 0xf2, M0f38, 0xf1, Rr(0, 1)),
    l(b"crc32", &[R(Q), Rm(B)], Sz::Q, 0xf2, M0f38, 0xf0, Rr(0, 1)),
    l(b"crc32", &[R(Q), Rm(Q)], Sz::Q, 0xf2, M0f38, 0xf1, Rr(0, 1)),
    l(b"adcx", &[R(DQ), Rm(DQ)], Sz::V, 0x66, M0f38, 0xf6, Rr(0, 1)),
    l(b"adox", &[R(DQ), Rm(DQ)], Sz::V, 0xf3, M0f38, 0xf6, Rr(0, 1)),
    l(b"movbe", &[R(V), M(V)], Sz::V, 0, M0f38, 0xf0, Rr(0, 1)),
    l(b"movbe", &[M(V), R(V)], Sz::V, 0, M0f38, 0xf1, Rr(1, 0)),
    l(b"movnti", &[M(DQ), R(DQ)], Sz::V, 0, M0f, 0xc3, Rr(1, 0)),
    // BMI1, BMI2 (VEX, general registers).
    vg(b"andn", &[R(DQ), R(DQ), Rm(DQ)], 0, M0f38, 0xf2, Rr(0, 2), Some(1)),
    vg(b"bextr", &[R(DQ), Rm(DQ), R(DQ)], 0, M0f38, 0xf7, Rr(0, 1), Some(2)),
    vg(b"bzhi", &[R(DQ), Rm(DQ), R(DQ)], 0, M0f38, 0xf5, Rr(0, 1), Some(2)),
    vg(b"pdep", &[R(DQ), R(DQ), Rm(DQ)], 0xf2, M0f38, 0xf5, Rr(0, 2), Some(1)),
    vg(b"pext", &[R(DQ), R(DQ), Rm(DQ)], 0xf3, M0f38, 0xf5, Rr(0, 2), Some(1)),
    vg(b"mulx", &[R(DQ), R(DQ), Rm(DQ)], 0xf2, M0f38, 0xf6, Rr(0, 2), Some(1)),
    vg(b"sarx", &[R(DQ), Rm(DQ), R(DQ)], 0xf3, M0f38, 0xf7, Rr(0, 1), Some(2)),
    vg(b"shlx", &[R(DQ), Rm(DQ), R(DQ)], 0x66, M0f38, 0xf7, Rr(0, 1), Some(2)),
    vg(b"shrx", &[R(DQ), Rm(DQ), R(DQ)], 0xf2, M0f38, 0xf7, Rr(0, 1), Some(2)),
    vg(b"blsr", &[R(DQ), Rm(DQ)], 0, M0f38, 0xf3, Dg(1, 1), Some(0)),
    vg(b"blsmsk", &[R(DQ), Rm(DQ)], 0, M0f38, 0xf3, Dg(2, 1), Some(0)),
    vg(b"blsi", &[R(DQ), Rm(DQ)], 0, M0f38, 0xf3, Dg(3, 1), Some(0)),
    vg(b"rorx", &[R(DQ), Rm(DQ), Ib], 0xf2, M0f3a, 0xf0, Rr(0, 1), None),
    // SSE moves between general and vector registers, and scalar conversions.
    l(b"movd", &[X, Rm(D)], Sz::N, 0x66, M0f, 0x6e, Rr(0, 1)),
    l(b"movd", &[Rm(D), X], Sz::N, 0x66, M0f, 0x7e, Rr(1, 0)),
    l(b"movq", &[X, Xm(8)], Sz::N, 0xf3, M0f, 0x7e, Rr(0, 1)),
    l(b"movq", &[Mb(8), X], Sz::N, 0x66, M0f, 0xd6, Rr(1, 0)),
    l(b"movq", &[X, Rm(Q)], Sz::Q, 0x66, M0f, 0x6e, Rr(0, 1)),
    l(b"movq", &[Rm(Q), X], Sz::Q, 0x66, M0f, 0x7e, Rr(1, 0)),
    vx(b"vmovd", &[X, Rm(D)], 0x66, M0f, 0x6e, Rr(0, 1), Vl::L0, Vw::W0, None),
    vx(b"vmovd", &[Rm(D), X], 0x66, M0f, 0x7e, Rr(1, 0), Vl::L0, Vw::W0, None),
    vx(b"vmovq", &[X, Xm(8)], 0xf3, M0f, 0x7e, Rr(0, 1), Vl::L0, Vw::W0, None),
    vx(b"vmovq", &[Mb(8), X], 0x66, M0f, 0xd6, Rr(1, 0), Vl::L0, Vw::W0, None),
    vx(b"vmovq", &[X, Rm(Q)], 0x66, M0f, 0x6e, Rr(0, 1), Vl::L0, Vw::W1, None),
    vx(b"vmovq", &[Rm(Q), X], 0x66, M0f, 0x7e, Rr(1, 0), Vl::L0, Vw::W1, None),
    l(b"pmovmskb", &[R(DQ), X], Sz::N, 0x66, M0f, 0xd7, Rr(0, 1)),
    vx(b"vpmovmskb", &[R(DQ), Vr], 0x66, M0f, 0xd7, Rr(0, 1), Vl::Op, Vw::W0, None),
    l(b"movmskps", &[R(DQ), X], Sz::N, 0, M0f, 0x50, Rr(0, 1)),
    l(b"movmskpd", &[R(DQ), X], Sz::N, 0x66, M0f, 0x50, Rr(0, 1)),
    vx(b"vmovmskps", &[R(DQ), Vr], 0, M0f, 0x50, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vmovmskpd", &[R(DQ), Vr], 0x66, M0f, 0x50, Rr(0, 1), Vl::Op, Vw::W0, None),
    l(b"pextrw", &[R(DQ), X, Ib], Sz::N, 0x66, M0f, 0xc5, Rr(0, 1)),
    l(b"pinsrw", &[X, R(D), Ib], Sz::N, 0x66, M0f, 0xc4, Rr(0, 1)),
    l(b"pinsrw", &[X, M(W), Ib], Sz::N, 0x66, M0f, 0xc4, Rr(0, 1)),
    l(b"pextrb", &[R(DQ), X, Ib], Sz::N, 0x66, M0f3a, 0x14, Rr(1, 0)),
    l(b"pextrb", &[M(B), X, Ib], Sz::N, 0x66, M0f3a, 0x14, Rr(1, 0)),
    l(b"pextrd", &[Rm(D), X, Ib], Sz::N, 0x66, M0f3a, 0x16, Rr(1, 0)),
    l(b"pextrq", &[Rm(Q), X, Ib], Sz::Q, 0x66, M0f3a, 0x16, Rr(1, 0)),
    l(b"pinsrb", &[X, R(D), Ib], Sz::N, 0x66, M0f3a, 0x20, Rr(0, 1)),
    l(b"pinsrb", &[X, M(B), Ib], Sz::N, 0x66, M0f3a, 0x20, Rr(0, 1)),
    l(b"pinsrd", &[X, Rm(D), Ib], Sz::N, 0x66, M0f3a, 0x22, Rr(0, 1)),
    l(b"pinsrq", &[X, Rm(Q), Ib], Sz::Q, 0x66, M0f3a, 0x22, Rr(0, 1)),
    vx(b"vpextrb", &[R(DQ), X, Ib], 0x66, M0f3a, 0x14, Rr(1, 0), Vl::L0, Vw::W0, None),
    vx(b"vpextrd", &[Rm(D), X, Ib], 0x66, M0f3a, 0x16, Rr(1, 0), Vl::L0, Vw::W0, None),
    vx(b"vpextrq", &[Rm(Q), X, Ib], 0x66, M0f3a, 0x16, Rr(1, 0), Vl::L0, Vw::W1, None),
    vx(b"vpextrw", &[R(DQ), X, Ib], 0x66, M0f, 0xc5, Rr(0, 1), Vl::L0, Vw::W0, None),
    vx(b"vpinsrb", &[X, X, R(D), Ib], 0x66, M0f3a, 0x20, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vpinsrd", &[X, X, Rm(D), Ib], 0x66, M0f3a, 0x22, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vpinsrq", &[X, X, Rm(Q), Ib], 0x66, M0f3a, 0x22, Rr(0, 2), Vl::L0, Vw::W1, Some(1)),
    vx(b"vpinsrw", &[X, X, R(D), Ib], 0x66, M0f, 0xc4, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    l(b"cvtsi2ss", &[X, Rm(D)], Sz::N, 0xf3, M0f, 0x2a, Rr(0, 1)),
    l(b"cvtsi2ss", &[X, Rm(Q)], Sz::Q, 0xf3, M0f, 0x2a, Rr(0, 1)),
    l(b"cvtsi2sd", &[X, Rm(D)], Sz::N, 0xf2, M0f, 0x2a, Rr(0, 1)),
    l(b"cvtsi2sd", &[X, Rm(Q)], Sz::Q, 0xf2, M0f, 0x2a, Rr(0, 1)),
    l(b"cvttss2si", &[R(DQ), Xm(4)], Sz::V, 0xf3, M0f, 0x2c, Rr(0, 1)),
    l(b"cvttsd2si", &[R(DQ), Xm(8)], Sz::V, 0xf2, M0f, 0x2c, Rr(0, 1)),
    l(b"cvtss2si", &[R(DQ), Xm(4)], Sz::V, 0xf3, M0f, 0x2d, Rr(0, 1)),
    l(b"cvtsd2si", &[R(DQ), Xm(8)], Sz::V, 0xf2, M0f, 0x2d, Rr(0, 1)),
    vx(b"vcvtsi2ss", &[X, X, Rm(D)], 0xf3, M0f, 0x2a, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vcvtsi2ss", &[X, X, Rm(Q)], 0xf3, M0f, 0x2a, Rr(0, 2), Vl::L0, Vw::W1, Some(1)),
    vx(b"vcvtsi2sd", &[X, X, Rm(D)], 0xf2, M0f, 0x2a, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vcvtsi2sd", &[X, X, Rm(Q)], 0xf2, M0f, 0x2a, Rr(0, 2), Vl::L0, Vw::W1, Some(1)),
    // movss/movsd: a register pair, a load, a store.
    l(b"movss", &[X, Xm(4)], Sz::N, 0xf3, M0f, 0x10, Rr(0, 1)),
    l(b"movss", &[Mb(4), X], Sz::N, 0xf3, M0f, 0x11, Rr(1, 0)),
    l(b"movsd", &[X, Xm(8)], Sz::N, 0xf2, M0f, 0x10, Rr(0, 1)),
    l(b"movsd", &[Mb(8), X], Sz::N, 0xf2, M0f, 0x11, Rr(1, 0)),
    vx(b"vmovss", &[X, X, X], 0xf3, M0f, 0x10, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vmovss", &[X, Mb(4)], 0xf3, M0f, 0x10, Rr(0, 1), Vl::L0, Vw::W0, None),
    vx(b"vmovss", &[Mb(4), X], 0xf3, M0f, 0x11, Rr(1, 0), Vl::L0, Vw::W0, None),
    vx(b"vmovsd", &[X, X, X], 0xf2, M0f, 0x10, Rr(0, 2), Vl::L0, Vw::W0, Some(1)),
    vx(b"vmovsd", &[X, Mb(8)], 0xf2, M0f, 0x10, Rr(0, 1), Vl::L0, Vw::W0, None),
    vx(b"vmovsd", &[Mb(8), X], 0xf2, M0f, 0x11, Rr(1, 0), Vl::L0, Vw::W0, None),
    l(b"movhlps", &[X, X], Sz::N, 0, M0f, 0x12, Rr(0, 1)),
    l(b"movlhps", &[X, X], Sz::N, 0, M0f, 0x16, Rr(0, 1)),
    // The implicit `xmm0` of the variable blends and `sha256rnds2`.
    l(b"pblendvb", &[X, Xm(16), X0], Sz::N, 0x66, M0f38, 0x10, Rr(0, 1)),
    l(b"pblendvb", &[X, Xm(16)], Sz::N, 0x66, M0f38, 0x10, Rr(0, 1)),
    l(b"blendvps", &[X, Xm(16), X0], Sz::N, 0x66, M0f38, 0x14, Rr(0, 1)),
    l(b"blendvps", &[X, Xm(16)], Sz::N, 0x66, M0f38, 0x14, Rr(0, 1)),
    l(b"blendvpd", &[X, Xm(16), X0], Sz::N, 0x66, M0f38, 0x15, Rr(0, 1)),
    l(b"blendvpd", &[X, Xm(16)], Sz::N, 0x66, M0f38, 0x15, Rr(0, 1)),
    l(b"sha256rnds2", &[X, Xm(16), X0], Sz::N, 0, M0f38, 0xcb, Rr(0, 1)),
    l(b"sha256rnds2", &[X, Xm(16)], Sz::N, 0, M0f38, 0xcb, Rr(0, 1)),
    l(b"sha1nexte", &[X, Xm(16)], Sz::N, 0, M0f38, 0xc8, Rr(0, 1)),
    l(b"sha1msg1", &[X, Xm(16)], Sz::N, 0, M0f38, 0xc9, Rr(0, 1)),
    l(b"sha1msg2", &[X, Xm(16)], Sz::N, 0, M0f38, 0xca, Rr(0, 1)),
    l(b"sha256msg1", &[X, Xm(16)], Sz::N, 0, M0f38, 0xcc, Rr(0, 1)),
    l(b"sha256msg2", &[X, Xm(16)], Sz::N, 0, M0f38, 0xcd, Rr(0, 1)),
    l(b"sha1rnds4", &[X, Xm(16), Ib], Sz::N, 0, M0f3a, 0xcc, Rr(0, 1)),
    vx(b"vpblendvb", &[Vr, Vr, Vm, Is4], 0x66, M0f3a, 0x4c, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vblendvps", &[Vr, Vr, Vm, Is4], 0x66, M0f3a, 0x4a, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vblendvpd", &[Vr, Vr, Vm, Is4], 0x66, M0f3a, 0x4b, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    // AVX and AVX2 forms with no SSE counterpart.
    vx(b"vbroadcastss", &[Vr, Xm(4)], 0x66, M0f38, 0x18, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vbroadcastsd", &[Y, Xm(8)], 0x66, M0f38, 0x19, Rr(0, 1), Vl::L1, Vw::W0, None),
    vx(b"vbroadcasti128", &[Y, Mb(16)], 0x66, M0f38, 0x5a, Rr(0, 1), Vl::L1, Vw::W0, None),
    vx(b"vpbroadcastb", &[Vr, Xm(1)], 0x66, M0f38, 0x78, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vpbroadcastw", &[Vr, Xm(2)], 0x66, M0f38, 0x79, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vpbroadcastd", &[Vr, Xm(4)], 0x66, M0f38, 0x58, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vpbroadcastq", &[Vr, Xm(8)], 0x66, M0f38, 0x59, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vperm2i128", &[Y, Y, Ym, Ib], 0x66, M0f3a, 0x46, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vperm2f128", &[Y, Y, Ym, Ib], 0x66, M0f3a, 0x06, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vpermq", &[Y, Ym, Ib], 0x66, M0f3a, 0x00, Rr(0, 1), Vl::L1, Vw::W1, None),
    vx(b"vpermpd", &[Y, Ym, Ib], 0x66, M0f3a, 0x01, Rr(0, 1), Vl::L1, Vw::W1, None),
    vx(b"vpermd", &[Y, Y, Ym], 0x66, M0f38, 0x36, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vpermps", &[Y, Y, Ym], 0x66, M0f38, 0x16, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vinserti128", &[Y, Y, Xm(16), Ib], 0x66, M0f3a, 0x38, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vinsertf128", &[Y, Y, Xm(16), Ib], 0x66, M0f3a, 0x18, Rr(0, 2), Vl::L1, Vw::W0, Some(1)),
    vx(b"vextracti128", &[Xm(16), Y, Ib], 0x66, M0f3a, 0x39, Rr(1, 0), Vl::L1, Vw::W0, None),
    vx(b"vextractf128", &[Xm(16), Y, Ib], 0x66, M0f3a, 0x19, Rr(1, 0), Vl::L1, Vw::W0, None),
    vx(b"vpblendd", &[Vr, Vr, Vm, Ib], 0x66, M0f3a, 0x02, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vpsllvd", &[Vr, Vr, Vm], 0x66, M0f38, 0x47, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vpsllvq", &[Vr, Vr, Vm], 0x66, M0f38, 0x47, Rr(0, 2), Vl::Op, Vw::W1, Some(1)),
    vx(b"vpsrlvd", &[Vr, Vr, Vm], 0x66, M0f38, 0x45, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vpsrlvq", &[Vr, Vr, Vm], 0x66, M0f38, 0x45, Rr(0, 2), Vl::Op, Vw::W1, Some(1)),
    vx(b"vpsravd", &[Vr, Vr, Vm], 0x66, M0f38, 0x46, Rr(0, 2), Vl::Op, Vw::W0, Some(1)),
    vx(b"vtestps", &[Vr, Vm], 0x66, M0f38, 0x0e, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vtestpd", &[Vr, Vm], 0x66, M0f38, 0x0f, Rr(0, 1), Vl::Op, Vw::W0, None),
    // F16C.
    vx(b"vcvtph2ps", &[Vr, Xm(0)], 0x66, M0f38, 0x13, Rr(0, 1), Vl::Op, Vw::W0, None),
    vx(b"vcvtps2ph", &[Xm(0), Vr, Ib], 0x66, M0f3a, 0x1d, Rr(1, 0), Vl::Op, Vw::W0, None),
];

/// An SSE instruction and its VEX form (`v` + its name), by shape.
#[derive(Clone, Copy, Debug)]
struct Sse {
    mn: &'static [u8],
    vmn: &'static [u8],
    pfx: u8,
    map: Map,
    op: u8,
    shape: Shape,
    /// The VEX form takes `ymm` (AVX for the float forms, AVX2 for the integer ones).
    wide: bool,
}

/// The operand shapes of the SSE table (legacy form; VEX form).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    /// `op x, x/m128`; `vop v, v, v/m`.
    Ari,
    /// `op x, x/m128, ib`; `vop v, v, v/m, ib`.
    AriI,
    /// A count in an `xmm` (`psllw`): `op x, x/m128`; `vop v, v, x/m128`.
    Cnt,
    /// `op x, x/m128`; `vop v, v/m` (no `vvvv`).
    Mov,
    /// `op x, x/m128, ib`; `vop v, v/m, ib`.
    MovI,
    /// A store: `op x/m128, x`; `vop v/m, v`.
    Sto,
    /// A shift by an immediate, the digit in ModRM.reg: `op x, ib`; `vop v, v, ib`
    /// (`vvvv` the destination).
    ShI(u8),
    /// A scalar operation on `.0` bytes: `op x, x/m`; `vop x, x, x/m`.
    Sc(u8),
    /// `op x, x/m, ib` on `.0` bytes; `vop x, x, x/m, ib`.
    ScI(u8),
    /// A scalar compare to the flags on `.0` bytes: `op x, x/m`; `vop x, x/m`.
    ScMov(u8),
    /// A widening load from `.0` bytes (`pmovzxbw`, `cvtps2pd`): `op x, x/m`; `vop v, x/m`.
    Widen(u8),
    /// A load from memory only (`lddqu`, `movntdqa`): `op x, m128`; `vop v, m`.
    Load,
    /// A store to memory only (`movntdq`): `op m128, x`; `vop m, v`.
    Nt,
}

const fn s(mn: &'static [u8], vmn: &'static [u8], pfx: u8, map: Map, op: u8, shape: Shape, wide: bool) -> Sse {
    Sse { mn, vmn, pfx, map, op, shape, wide }
}

use Shape::*;

const SSE: &[Sse] = &[
    // SSE2 integer (66 0f).
    s(b"paddb", b"vpaddb", 0x66, M0f, 0xfc, Ari, true),
    s(b"paddw", b"vpaddw", 0x66, M0f, 0xfd, Ari, true),
    s(b"paddd", b"vpaddd", 0x66, M0f, 0xfe, Ari, true),
    s(b"paddq", b"vpaddq", 0x66, M0f, 0xd4, Ari, true),
    s(b"paddsb", b"vpaddsb", 0x66, M0f, 0xec, Ari, true),
    s(b"paddsw", b"vpaddsw", 0x66, M0f, 0xed, Ari, true),
    s(b"paddusb", b"vpaddusb", 0x66, M0f, 0xdc, Ari, true),
    s(b"paddusw", b"vpaddusw", 0x66, M0f, 0xdd, Ari, true),
    s(b"psubb", b"vpsubb", 0x66, M0f, 0xf8, Ari, true),
    s(b"psubw", b"vpsubw", 0x66, M0f, 0xf9, Ari, true),
    s(b"psubd", b"vpsubd", 0x66, M0f, 0xfa, Ari, true),
    s(b"psubq", b"vpsubq", 0x66, M0f, 0xfb, Ari, true),
    s(b"psubsb", b"vpsubsb", 0x66, M0f, 0xe8, Ari, true),
    s(b"psubsw", b"vpsubsw", 0x66, M0f, 0xe9, Ari, true),
    s(b"psubusb", b"vpsubusb", 0x66, M0f, 0xd8, Ari, true),
    s(b"psubusw", b"vpsubusw", 0x66, M0f, 0xd9, Ari, true),
    s(b"pand", b"vpand", 0x66, M0f, 0xdb, Ari, true),
    s(b"pandn", b"vpandn", 0x66, M0f, 0xdf, Ari, true),
    s(b"por", b"vpor", 0x66, M0f, 0xeb, Ari, true),
    s(b"pxor", b"vpxor", 0x66, M0f, 0xef, Ari, true),
    s(b"pcmpeqb", b"vpcmpeqb", 0x66, M0f, 0x74, Ari, true),
    s(b"pcmpeqw", b"vpcmpeqw", 0x66, M0f, 0x75, Ari, true),
    s(b"pcmpeqd", b"vpcmpeqd", 0x66, M0f, 0x76, Ari, true),
    s(b"pcmpgtb", b"vpcmpgtb", 0x66, M0f, 0x64, Ari, true),
    s(b"pcmpgtw", b"vpcmpgtw", 0x66, M0f, 0x65, Ari, true),
    s(b"pcmpgtd", b"vpcmpgtd", 0x66, M0f, 0x66, Ari, true),
    s(b"pminub", b"vpminub", 0x66, M0f, 0xda, Ari, true),
    s(b"pmaxub", b"vpmaxub", 0x66, M0f, 0xde, Ari, true),
    s(b"pminsw", b"vpminsw", 0x66, M0f, 0xea, Ari, true),
    s(b"pmaxsw", b"vpmaxsw", 0x66, M0f, 0xee, Ari, true),
    s(b"pavgb", b"vpavgb", 0x66, M0f, 0xe0, Ari, true),
    s(b"pavgw", b"vpavgw", 0x66, M0f, 0xe3, Ari, true),
    s(b"pmullw", b"vpmullw", 0x66, M0f, 0xd5, Ari, true),
    s(b"pmulhw", b"vpmulhw", 0x66, M0f, 0xe5, Ari, true),
    s(b"pmulhuw", b"vpmulhuw", 0x66, M0f, 0xe4, Ari, true),
    s(b"pmuludq", b"vpmuludq", 0x66, M0f, 0xf4, Ari, true),
    s(b"pmaddwd", b"vpmaddwd", 0x66, M0f, 0xf5, Ari, true),
    s(b"psadbw", b"vpsadbw", 0x66, M0f, 0xf6, Ari, true),
    s(b"punpcklbw", b"vpunpcklbw", 0x66, M0f, 0x60, Ari, true),
    s(b"punpcklwd", b"vpunpcklwd", 0x66, M0f, 0x61, Ari, true),
    s(b"punpckldq", b"vpunpckldq", 0x66, M0f, 0x62, Ari, true),
    s(b"punpcklqdq", b"vpunpcklqdq", 0x66, M0f, 0x6c, Ari, true),
    s(b"punpckhbw", b"vpunpckhbw", 0x66, M0f, 0x68, Ari, true),
    s(b"punpckhwd", b"vpunpckhwd", 0x66, M0f, 0x69, Ari, true),
    s(b"punpckhdq", b"vpunpckhdq", 0x66, M0f, 0x6a, Ari, true),
    s(b"punpckhqdq", b"vpunpckhqdq", 0x66, M0f, 0x6d, Ari, true),
    s(b"packsswb", b"vpacksswb", 0x66, M0f, 0x63, Ari, true),
    s(b"packuswb", b"vpackuswb", 0x66, M0f, 0x67, Ari, true),
    s(b"packssdw", b"vpackssdw", 0x66, M0f, 0x6b, Ari, true),
    s(b"psllw", b"vpsllw", 0x66, M0f, 0xf1, Cnt, true),
    s(b"pslld", b"vpslld", 0x66, M0f, 0xf2, Cnt, true),
    s(b"psllq", b"vpsllq", 0x66, M0f, 0xf3, Cnt, true),
    s(b"psrlw", b"vpsrlw", 0x66, M0f, 0xd1, Cnt, true),
    s(b"psrld", b"vpsrld", 0x66, M0f, 0xd2, Cnt, true),
    s(b"psrlq", b"vpsrlq", 0x66, M0f, 0xd3, Cnt, true),
    s(b"psraw", b"vpsraw", 0x66, M0f, 0xe1, Cnt, true),
    s(b"psrad", b"vpsrad", 0x66, M0f, 0xe2, Cnt, true),
    s(b"psllw", b"vpsllw", 0x66, M0f, 0x71, ShI(6), true),
    s(b"pslld", b"vpslld", 0x66, M0f, 0x72, ShI(6), true),
    s(b"psllq", b"vpsllq", 0x66, M0f, 0x73, ShI(6), true),
    s(b"psrlw", b"vpsrlw", 0x66, M0f, 0x71, ShI(2), true),
    s(b"psrld", b"vpsrld", 0x66, M0f, 0x72, ShI(2), true),
    s(b"psrlq", b"vpsrlq", 0x66, M0f, 0x73, ShI(2), true),
    s(b"psraw", b"vpsraw", 0x66, M0f, 0x71, ShI(4), true),
    s(b"psrad", b"vpsrad", 0x66, M0f, 0x72, ShI(4), true),
    s(b"psrldq", b"vpsrldq", 0x66, M0f, 0x73, ShI(3), true),
    s(b"pslldq", b"vpslldq", 0x66, M0f, 0x73, ShI(7), true),
    s(b"pshufd", b"vpshufd", 0x66, M0f, 0x70, MovI, true),
    s(b"pshufhw", b"vpshufhw", 0xf3, M0f, 0x70, MovI, true),
    s(b"pshuflw", b"vpshuflw", 0xf2, M0f, 0x70, MovI, true),
    s(b"movdqa", b"vmovdqa", 0x66, M0f, 0x6f, Mov, true),
    s(b"movdqu", b"vmovdqu", 0xf3, M0f, 0x6f, Mov, true),
    s(b"movdqa", b"vmovdqa", 0x66, M0f, 0x7f, Sto, true),
    s(b"movdqu", b"vmovdqu", 0xf3, M0f, 0x7f, Sto, true),
    s(b"movntdq", b"vmovntdq", 0x66, M0f, 0xe7, Nt, true),
    s(b"lddqu", b"vlddqu", 0xf2, M0f, 0xf0, Load, true),
    // SSSE3 (66 0f 38; `palignr` 66 0f 3a).
    s(b"pshufb", b"vpshufb", 0x66, M0f38, 0x00, Ari, true),
    s(b"phaddw", b"vphaddw", 0x66, M0f38, 0x01, Ari, true),
    s(b"phaddd", b"vphaddd", 0x66, M0f38, 0x02, Ari, true),
    s(b"phaddsw", b"vphaddsw", 0x66, M0f38, 0x03, Ari, true),
    s(b"pmaddubsw", b"vpmaddubsw", 0x66, M0f38, 0x04, Ari, true),
    s(b"phsubw", b"vphsubw", 0x66, M0f38, 0x05, Ari, true),
    s(b"phsubd", b"vphsubd", 0x66, M0f38, 0x06, Ari, true),
    s(b"psignb", b"vpsignb", 0x66, M0f38, 0x08, Ari, true),
    s(b"psignw", b"vpsignw", 0x66, M0f38, 0x09, Ari, true),
    s(b"psignd", b"vpsignd", 0x66, M0f38, 0x0a, Ari, true),
    s(b"pmulhrsw", b"vpmulhrsw", 0x66, M0f38, 0x0b, Ari, true),
    s(b"pabsb", b"vpabsb", 0x66, M0f38, 0x1c, Mov, true),
    s(b"pabsw", b"vpabsw", 0x66, M0f38, 0x1d, Mov, true),
    s(b"pabsd", b"vpabsd", 0x66, M0f38, 0x1e, Mov, true),
    s(b"palignr", b"vpalignr", 0x66, M0f3a, 0x0f, AriI, true),
    // SSE4.1, SSE4.2.
    s(b"pmuldq", b"vpmuldq", 0x66, M0f38, 0x28, Ari, true),
    s(b"pcmpeqq", b"vpcmpeqq", 0x66, M0f38, 0x29, Ari, true),
    s(b"packusdw", b"vpackusdw", 0x66, M0f38, 0x2b, Ari, true),
    s(b"pcmpgtq", b"vpcmpgtq", 0x66, M0f38, 0x37, Ari, true),
    s(b"pminsb", b"vpminsb", 0x66, M0f38, 0x38, Ari, true),
    s(b"pminsd", b"vpminsd", 0x66, M0f38, 0x39, Ari, true),
    s(b"pminuw", b"vpminuw", 0x66, M0f38, 0x3a, Ari, true),
    s(b"pminud", b"vpminud", 0x66, M0f38, 0x3b, Ari, true),
    s(b"pmaxsb", b"vpmaxsb", 0x66, M0f38, 0x3c, Ari, true),
    s(b"pmaxsd", b"vpmaxsd", 0x66, M0f38, 0x3d, Ari, true),
    s(b"pmaxuw", b"vpmaxuw", 0x66, M0f38, 0x3e, Ari, true),
    s(b"pmaxud", b"vpmaxud", 0x66, M0f38, 0x3f, Ari, true),
    s(b"pmulld", b"vpmulld", 0x66, M0f38, 0x40, Ari, true),
    s(b"ptest", b"vptest", 0x66, M0f38, 0x17, Mov, true),
    s(b"phminposuw", b"vphminposuw", 0x66, M0f38, 0x41, Mov, false),
    s(b"pmovsxbw", b"vpmovsxbw", 0x66, M0f38, 0x20, Widen(8), true),
    s(b"pmovsxbd", b"vpmovsxbd", 0x66, M0f38, 0x21, Widen(4), true),
    s(b"pmovsxbq", b"vpmovsxbq", 0x66, M0f38, 0x22, Widen(2), true),
    s(b"pmovsxwd", b"vpmovsxwd", 0x66, M0f38, 0x23, Widen(8), true),
    s(b"pmovsxwq", b"vpmovsxwq", 0x66, M0f38, 0x24, Widen(4), true),
    s(b"pmovsxdq", b"vpmovsxdq", 0x66, M0f38, 0x25, Widen(8), true),
    s(b"pmovzxbw", b"vpmovzxbw", 0x66, M0f38, 0x30, Widen(8), true),
    s(b"pmovzxbd", b"vpmovzxbd", 0x66, M0f38, 0x31, Widen(4), true),
    s(b"pmovzxbq", b"vpmovzxbq", 0x66, M0f38, 0x32, Widen(2), true),
    s(b"pmovzxwd", b"vpmovzxwd", 0x66, M0f38, 0x33, Widen(8), true),
    s(b"pmovzxwq", b"vpmovzxwq", 0x66, M0f38, 0x34, Widen(4), true),
    s(b"pmovzxdq", b"vpmovzxdq", 0x66, M0f38, 0x35, Widen(8), true),
    s(b"movntdqa", b"vmovntdqa", 0x66, M0f38, 0x2a, Load, true),
    s(b"blendps", b"vblendps", 0x66, M0f3a, 0x0c, AriI, true),
    s(b"blendpd", b"vblendpd", 0x66, M0f3a, 0x0d, AriI, true),
    s(b"pblendw", b"vpblendw", 0x66, M0f3a, 0x0e, AriI, true),
    s(b"dpps", b"vdpps", 0x66, M0f3a, 0x40, AriI, true),
    s(b"dppd", b"vdppd", 0x66, M0f3a, 0x41, AriI, false),
    s(b"mpsadbw", b"vmpsadbw", 0x66, M0f3a, 0x42, AriI, true),
    s(b"insertps", b"vinsertps", 0x66, M0f3a, 0x21, AriI, false),
    s(b"roundps", b"vroundps", 0x66, M0f3a, 0x08, MovI, true),
    s(b"roundpd", b"vroundpd", 0x66, M0f3a, 0x09, MovI, true),
    s(b"roundss", b"vroundss", 0x66, M0f3a, 0x0a, ScI(4), false),
    s(b"roundsd", b"vroundsd", 0x66, M0f3a, 0x0b, ScI(8), false),
    s(b"pcmpestrm", b"vpcmpestrm", 0x66, M0f3a, 0x60, MovI, false),
    s(b"pcmpestri", b"vpcmpestri", 0x66, M0f3a, 0x61, MovI, false),
    s(b"pcmpistrm", b"vpcmpistrm", 0x66, M0f3a, 0x62, MovI, false),
    s(b"pcmpistri", b"vpcmpistri", 0x66, M0f3a, 0x63, MovI, false),
    // AES-NI, PCLMULQDQ.
    s(b"aesenc", b"vaesenc", 0x66, M0f38, 0xdc, Ari, false),
    s(b"aesenclast", b"vaesenclast", 0x66, M0f38, 0xdd, Ari, false),
    s(b"aesdec", b"vaesdec", 0x66, M0f38, 0xde, Ari, false),
    s(b"aesdeclast", b"vaesdeclast", 0x66, M0f38, 0xdf, Ari, false),
    s(b"aesimc", b"vaesimc", 0x66, M0f38, 0xdb, Mov, false),
    s(b"aeskeygenassist", b"vaeskeygenassist", 0x66, M0f3a, 0xdf, MovI, false),
    // VPCLMULQDQ: the VEX form also takes `ymm` (VEX.256.66.0F3A.WIG 44 /r ib).
    s(b"pclmulqdq", b"vpclmulqdq", 0x66, M0f3a, 0x44, AriI, true),
    // SSE/SSE2 floating point.
    s(b"addps", b"vaddps", 0, M0f, 0x58, Ari, true),
    s(b"addpd", b"vaddpd", 0x66, M0f, 0x58, Ari, true),
    s(b"mulps", b"vmulps", 0, M0f, 0x59, Ari, true),
    s(b"mulpd", b"vmulpd", 0x66, M0f, 0x59, Ari, true),
    s(b"subps", b"vsubps", 0, M0f, 0x5c, Ari, true),
    s(b"subpd", b"vsubpd", 0x66, M0f, 0x5c, Ari, true),
    s(b"divps", b"vdivps", 0, M0f, 0x5e, Ari, true),
    s(b"divpd", b"vdivpd", 0x66, M0f, 0x5e, Ari, true),
    s(b"minps", b"vminps", 0, M0f, 0x5d, Ari, true),
    s(b"minpd", b"vminpd", 0x66, M0f, 0x5d, Ari, true),
    s(b"maxps", b"vmaxps", 0, M0f, 0x5f, Ari, true),
    s(b"maxpd", b"vmaxpd", 0x66, M0f, 0x5f, Ari, true),
    s(b"andps", b"vandps", 0, M0f, 0x54, Ari, true),
    s(b"andpd", b"vandpd", 0x66, M0f, 0x54, Ari, true),
    s(b"andnps", b"vandnps", 0, M0f, 0x55, Ari, true),
    s(b"andnpd", b"vandnpd", 0x66, M0f, 0x55, Ari, true),
    s(b"orps", b"vorps", 0, M0f, 0x56, Ari, true),
    s(b"orpd", b"vorpd", 0x66, M0f, 0x56, Ari, true),
    s(b"xorps", b"vxorps", 0, M0f, 0x57, Ari, true),
    s(b"xorpd", b"vxorpd", 0x66, M0f, 0x57, Ari, true),
    s(b"unpcklps", b"vunpcklps", 0, M0f, 0x14, Ari, true),
    s(b"unpcklpd", b"vunpcklpd", 0x66, M0f, 0x14, Ari, true),
    s(b"unpckhps", b"vunpckhps", 0, M0f, 0x15, Ari, true),
    s(b"unpckhpd", b"vunpckhpd", 0x66, M0f, 0x15, Ari, true),
    s(b"haddps", b"vhaddps", 0xf2, M0f, 0x7c, Ari, true),
    s(b"haddpd", b"vhaddpd", 0x66, M0f, 0x7c, Ari, true),
    s(b"hsubps", b"vhsubps", 0xf2, M0f, 0x7d, Ari, true),
    s(b"hsubpd", b"vhsubpd", 0x66, M0f, 0x7d, Ari, true),
    s(b"addsubps", b"vaddsubps", 0xf2, M0f, 0xd0, Ari, true),
    s(b"addsubpd", b"vaddsubpd", 0x66, M0f, 0xd0, Ari, true),
    s(b"cmpps", b"vcmpps", 0, M0f, 0xc2, AriI, true),
    s(b"cmppd", b"vcmppd", 0x66, M0f, 0xc2, AriI, true),
    s(b"shufps", b"vshufps", 0, M0f, 0xc6, AriI, true),
    s(b"shufpd", b"vshufpd", 0x66, M0f, 0xc6, AriI, true),
    s(b"sqrtps", b"vsqrtps", 0, M0f, 0x51, Mov, true),
    s(b"sqrtpd", b"vsqrtpd", 0x66, M0f, 0x51, Mov, true),
    s(b"rsqrtps", b"vrsqrtps", 0, M0f, 0x52, Mov, true),
    s(b"rcpps", b"vrcpps", 0, M0f, 0x53, Mov, true),
    s(b"cvtdq2ps", b"vcvtdq2ps", 0, M0f, 0x5b, Mov, true),
    s(b"cvtps2dq", b"vcvtps2dq", 0x66, M0f, 0x5b, Mov, true),
    s(b"cvttps2dq", b"vcvttps2dq", 0xf3, M0f, 0x5b, Mov, true),
    s(b"cvtps2pd", b"vcvtps2pd", 0, M0f, 0x5a, Widen(8), true),
    s(b"cvtdq2pd", b"vcvtdq2pd", 0xf3, M0f, 0xe6, Widen(8), true),
    s(b"movaps", b"vmovaps", 0, M0f, 0x28, Mov, true),
    s(b"movapd", b"vmovapd", 0x66, M0f, 0x28, Mov, true),
    s(b"movups", b"vmovups", 0, M0f, 0x10, Mov, true),
    s(b"movupd", b"vmovupd", 0x66, M0f, 0x10, Mov, true),
    s(b"movaps", b"vmovaps", 0, M0f, 0x29, Sto, true),
    s(b"movapd", b"vmovapd", 0x66, M0f, 0x29, Sto, true),
    s(b"movups", b"vmovups", 0, M0f, 0x11, Sto, true),
    s(b"movupd", b"vmovupd", 0x66, M0f, 0x11, Sto, true),
    s(b"movntps", b"vmovntps", 0, M0f, 0x2b, Nt, true),
    s(b"movntpd", b"vmovntpd", 0x66, M0f, 0x2b, Nt, true),
    s(b"movshdup", b"vmovshdup", 0xf3, M0f, 0x16, Mov, true),
    s(b"movsldup", b"vmovsldup", 0xf3, M0f, 0x12, Mov, true),
    s(b"addss", b"vaddss", 0xf3, M0f, 0x58, Sc(4), false),
    s(b"addsd", b"vaddsd", 0xf2, M0f, 0x58, Sc(8), false),
    s(b"mulss", b"vmulss", 0xf3, M0f, 0x59, Sc(4), false),
    s(b"mulsd", b"vmulsd", 0xf2, M0f, 0x59, Sc(8), false),
    s(b"subss", b"vsubss", 0xf3, M0f, 0x5c, Sc(4), false),
    s(b"subsd", b"vsubsd", 0xf2, M0f, 0x5c, Sc(8), false),
    s(b"divss", b"vdivss", 0xf3, M0f, 0x5e, Sc(4), false),
    s(b"divsd", b"vdivsd", 0xf2, M0f, 0x5e, Sc(8), false),
    s(b"minss", b"vminss", 0xf3, M0f, 0x5d, Sc(4), false),
    s(b"minsd", b"vminsd", 0xf2, M0f, 0x5d, Sc(8), false),
    s(b"maxss", b"vmaxss", 0xf3, M0f, 0x5f, Sc(4), false),
    s(b"maxsd", b"vmaxsd", 0xf2, M0f, 0x5f, Sc(8), false),
    s(b"sqrtss", b"vsqrtss", 0xf3, M0f, 0x51, Sc(4), false),
    s(b"sqrtsd", b"vsqrtsd", 0xf2, M0f, 0x51, Sc(8), false),
    s(b"rsqrtss", b"vrsqrtss", 0xf3, M0f, 0x52, Sc(4), false),
    s(b"rcpss", b"vrcpss", 0xf3, M0f, 0x53, Sc(4), false),
    s(b"cvtss2sd", b"vcvtss2sd", 0xf3, M0f, 0x5a, Sc(4), false),
    s(b"cvtsd2ss", b"vcvtsd2ss", 0xf2, M0f, 0x5a, Sc(8), false),
    s(b"cmpss", b"vcmpss", 0xf3, M0f, 0xc2, ScI(4), false),
    s(b"cmpsd", b"vcmpsd", 0xf2, M0f, 0xc2, ScI(8), false),
    s(b"ucomiss", b"vucomiss", 0, M0f, 0x2e, ScMov(4), false),
    s(b"ucomisd", b"vucomisd", 0x66, M0f, 0x2e, ScMov(8), false),
    s(b"comiss", b"vcomiss", 0, M0f, 0x2f, ScMov(4), false),
    s(b"comisd", b"vcomisd", 0x66, M0f, 0x2f, ScMov(8), false),
];

/// Every mnemonic the tables spell out (the `setcc`/`cmovcc`/`jcc` conditions and the FMA
/// names are patterns besides): for the report of the set's size.
#[cfg(test)]
pub(crate) fn mnemonics() -> impl Iterator<Item = &'static [u8]> {
    FIXED.iter().map(|f| f.mn).chain(FORMS.iter().map(|f| f.mn)).chain(GPR.iter().flatten().map(|f| f.mn))
        .chain(SHIFTS.iter().flatten().map(|f| f.mn)).chain(UNARY.iter().flatten().map(|f| f.mn))
        .chain(SSE.iter().flat_map(|s| [s.mn, s.vmn]))
}

/// The condition codes and their names.
const CONDS: &[(&[u8], u8)] = &[
    (b"o", 0),
    (b"no", 1),
    (b"b", 2),
    (b"c", 2),
    (b"nae", 2),
    (b"ae", 3),
    (b"nb", 3),
    (b"nc", 3),
    (b"e", 4),
    (b"z", 4),
    (b"ne", 5),
    (b"nz", 5),
    (b"be", 6),
    (b"na", 6),
    (b"a", 7),
    (b"nbe", 7),
    (b"s", 8),
    (b"ns", 9),
    (b"p", 10),
    (b"pe", 10),
    (b"np", 11),
    (b"po", 11),
    (b"l", 12),
    (b"nge", 12),
    (b"ge", 13),
    (b"nl", 13),
    (b"le", 14),
    (b"ng", 14),
    (b"g", 15),
    (b"nle", 15),
];

fn cond(suffix: &[u8]) -> Option<u8> {
    CONDS.iter().find(|(n, _)| *n == suffix).map(|&(_, c)| c)
}

// ---------------------------------------------------------------------------------------------
// Assembly.

/// What the caller fills once a label is placed or a symbol bound.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Reloc<'t> {
    None,
    /// `width` bytes at `field` of the instruction: the distance from its end to `token`.
    Label { field: usize, width: u8, token: &'t [u8] },
    /// The `disp32` at `field` of `call qword ptr [rip + disp32]`: `sym`'s import word.
    Sym { field: usize, sym: u32 },
}

/// One instruction's bytes and what is filled later.
pub(crate) struct Out<'t> {
    buf: [u8; INSN_MOST + 1],
    len: usize,
    pub(crate) reloc: Reloc<'t>,
}

impl<'t> Out<'t> {
    fn new() -> Out<'t> {
        Out { buf: [0; INSN_MOST + 1], len: 0, reloc: Reloc::None }
    }

    fn push(&mut self, b: u8) {
        if self.len < self.buf.len() {
            self.buf[self.len] = b;
        }
        self.len += 1;
    }

    fn extend(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.push(b);
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buf[..self.len.min(self.buf.len())]
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

/// Assembles `st`, the instruction at code offset `at`; `back` answers a backward local
/// label's address (`2b`) when it is already placed.
pub(crate) fn assemble<'t>(st: &Statement<'t>, syms: u32, at: usize, back: &dyn Fn(&[u8]) -> Option<usize>) -> Result<Out<'t>, Refusal<'t>> {
    let mn_low = lower(st.mnemonic);
    let mn = mn_low.as_slice();
    for (k, op) in st.ops().iter().enumerate() {
        match *op {
            Operand::Reg(Reg { file: File::Zmm | File::Mask, .. }) => {
                return Err(("an AVX-512 register (EVEX encodings are not assembled)", st.texts[k]));
            }
            Operand::Reg(Reg { file: File::Xmm | File::Ymm, num }) if num >= 16 => {
                return Err(("`xmm16`..`xmm31` or `ymm16`..`ymm31` (EVEX encodings are not assembled)", st.texts[k]));
            }
            Operand::Sym(s) if s >= syms => return Err(("a `sym` operand index past the block's", st.texts[k])),
            _ => {}
        }
    }
    if let Some(out) = branch(st, mn, at, back)? {
        return Ok(out);
    }
    if let Some(out) = try_mnemonic(st, mn, 0)? {
        return Ok(out);
    }
    // AT&T: `movzbl` and kin, then a size suffix (`btq`, `movl`, `addq`).
    if st.syntax == Syntax::Att {
        let alias: Option<(&[u8], u8)> = match mn {
            b"movzbw" | b"movzbl" | b"movzbq" | b"movzwl" | b"movzwq" => Some((b"movzx", 0)),
            b"movsbw" | b"movsbl" | b"movsbq" | b"movswl" | b"movswq" => Some((b"movsx", 0)),
            b"movslq" => Some((b"movsxd", 0)),
            b"cltq" => Some((b"cdqe", 0)),
            b"cqto" => Some((b"cqo", 0)),
            b"cltd" => Some((b"cdq", 0)),
            b"cwtl" => Some((b"cwde", 0)),
            b"movabsq" => Some((b"movabs", 8)),
            _ => None,
        };
        if let Some((name, hint)) = alias {
            // The source size of the extensions is the suffix's first letter.
            let src = match mn.get(4) {
                Some(b'b') if name != b"cdqe" => 1,
                Some(b'w') if name != b"cdqe" => 2,
                _ => hint,
            };
            if let Some(out) = try_mnemonic(st, name, src)? {
                return Ok(out);
            }
        }
        if let Some((&last, stem)) = mn.split_last() {
            let hint = match last {
                b'b' => 1,
                b'w' => 2,
                b'l' => 4,
                b'q' => 8,
                _ => 0,
            };
            if hint != 0 {
                if let Some(out) = try_mnemonic(st, stem, hint)? {
                    return Ok(out);
                }
            }
        }
    }
    if known(mn) {
        Err(("operands no form of this mnemonic takes", st.mnemonic))
    } else {
        Err(("a mnemonic the x86-64 assembler has not", st.mnemonic))
    }
}

/// Whether any table names `mn` (for the refusal's wording).
fn known(mn: &[u8]) -> bool {
    FIXED.iter().any(|f| f.mn == mn)
        || FORMS.iter().any(|f| f.mn == mn)
        || GPR.iter().flatten().any(|f| f.mn == mn)
        || SHIFTS.iter().flatten().any(|f| f.mn == mn)
        || UNARY.iter().flatten().any(|f| f.mn == mn)
        || SSE.iter().any(|f| f.mn == mn || f.vmn == mn)
        || cc_form(mn).is_some()
        || fma(mn).is_some()
}

/// The first form of `mn` that takes `st`'s operands, encoded; `hint` an AT&T suffix's size for
/// unsized memory.
fn try_mnemonic<'t>(st: &Statement<'t>, mn: &[u8], hint: u8) -> Result<Option<Out<'t>>, Refusal<'t>> {
    if st.n == 0 {
        if let Some(f) = FIXED.iter().find(|f| f.mn == mn) {
            let mut out = Out::new();
            if st.lock {
                out.push(0xf0);
            }
            out.extend(f.bytes);
            return Ok(Some(out));
        }
    }
    let ops = st.ops();
    let mut hinted = [Operand::Imm(0); ARGS_MOST];
    for (k, op) in ops.iter().enumerate() {
        hinted[k] = match *op {
            Operand::Mem(mut m) if m.size == 0 && hint != 0 => {
                m.size = hint;
                Operand::Mem(m)
            }
            o => o,
        };
    }
    let ops = &hinted[..st.n];
    let tables = FORMS.iter().chain(GPR.iter().flatten()).chain(SHIFTS.iter().flatten()).chain(UNARY.iter().flatten());
    for form in tables.filter(|f| f.mn == mn) {
        if let Some(fit) = fits(form, ops) {
            return encode(form, ops, fit, st).map(Some);
        }
    }
    if let Some(form) = cc_form(mn) {
        if let Some(fit) = fits(&form, ops) {
            return encode(&form, ops, fit, st).map(Some);
        }
    }
    for form in fma(mn).iter().flatten() {
        if let Some(fit) = fits(form, ops) {
            return encode(form, ops, fit, st).map(Some);
        }
    }
    for row in SSE.iter() {
        for vexed in [false, true] {
            let name = if vexed { row.vmn } else { row.mn };
            if name != mn {
                continue;
            }
            let form = sse_form(row, vexed);
            if let Some(fit) = fits(&form, ops) {
                if vexed && fit.l256 && !row.wide {
                    continue;
                }
                return encode(&form, ops, fit, st).map(Some);
            }
        }
    }
    Ok(None)
}

/// `setcc`, `cmovcc` by their condition.
fn cc_form(mn: &[u8]) -> Option<Form> {
    if let Some(c) = mn.strip_prefix(b"set").and_then(cond) {
        return Some(l(b"setcc", &[Rm(B)], Sz::N, 0, M0f, 0x90 + c, Dg(0, 0)));
    }
    if let Some(c) = mn.strip_prefix(b"cmov").and_then(cond) {
        return Some(l(b"cmovcc", &[R(V), Rm(V)], Sz::V, 0, M0f, 0x40 + c, Rr(0, 1)));
    }
    None
}

/// FMA3 (`vfmadd213ps` and kin: VEX.66.0F38, W0 single, W1 double; the one form twice) and
/// FMA4 (`vfmaddsd` and kin: VEX.66.0F3A, one source operand in the immediate's high bits; its
/// W1 then W0 form).
fn fma(mn: &[u8]) -> Option<[Form; 2]> {
    let rest = mn.strip_prefix(b"vf")?;
    let (neg, rest) = match rest.strip_prefix(b"n") {
        Some(r) => (true, r),
        None => (false, rest),
    };
    let (kind, rest): (u8, &[u8]) = if let Some(r) = rest.strip_prefix(b"maddsub") {
        (0, r)
    } else if let Some(r) = rest.strip_prefix(b"msubadd") {
        (1, r)
    } else if let Some(r) = rest.strip_prefix(b"madd") {
        (2, r)
    } else if let Some(r) = rest.strip_prefix(b"msub") {
        (3, r)
    } else {
        return None;
    };
    if neg && kind < 2 {
        return None;
    }
    // FMA4: `vfmaddss` .. no order digits.
    let (packed, double) = match rest.get(rest.len().checked_sub(2)?..)? {
        b"ps" => (true, false),
        b"pd" => (true, true),
        b"ss" => (false, false),
        b"sd" => (false, true),
        _ => return None,
    };
    let order = &rest[..rest.len() - 2];
    let w = if double { Vw::W1 } else { Vw::W0 };
    if order.is_empty() {
        // FMA4 (AMD): 68 ps, 69 pd, 6a ss, 6b sd; msub +4; nmadd +0x10; nmsub +0x14; maddsub
        // 5c/5d, msubadd 5e/5f.
        let base = match (kind, neg) {
            (0, _) => 0x5c,
            (1, _) => 0x5e,
            (2, false) => 0x68,
            (3, false) => 0x6c,
            (2, true) => 0x78,
            _ => 0x7c,
        };
        if kind < 2 && !packed {
            return None;
        }
        let op = base + u8::from(double) + if packed { 0 } else { 2 };
        let l = if packed { Vl::Op } else { Vl::L0 };
        // W1 takes the fourth operand in ModRM.rm and the third in the immediate; W0 the other
        // way round. LLVM chooses W1 whenever the third is a register.
        let (w1, w0): (&'static [K], &'static [K]) = if packed { (&[Vr, Vr, Is4, Vm], &[Vr, Vr, Vm, Is4]) } else { (&[X, X, Is4, Xm(0)], &[X, X, Xm(0), Is4]) };
        return Some([vx(b"fma4", w1, 0x66, M0f3a, op, Rr(0, 3), l, Vw::W1, Some(1)), vx(b"fma4", w0, 0x66, M0f3a, op, Rr(0, 2), l, Vw::W0, Some(1))]);
    }
    let o = match order {
        b"132" => 0x90,
        b"213" => 0xa0,
        b"231" => 0xb0,
        _ => return None,
    };
    let k = match (kind, neg) {
        (0, _) => 0x6,
        (1, _) => 0x7,
        (2, false) => 0x8,
        (3, false) => 0xa,
        (2, true) => 0xc,
        _ => 0xe,
    };
    if kind < 2 && !packed {
        return None;
    }
    let op = o + k + if packed { 0 } else { 1 };
    let ops: &'static [K] = if packed { &[Vr, Vr, Vm] } else if double { &[X, X, Xm(8)] } else { &[X, X, Xm(4)] };
    let l = if packed { Vl::Op } else { Vl::L0 };
    let form = vx(b"fma3", ops, 0x66, M0f38, op, Rr(0, 2), l, w, Some(1));
    Some([form, form])
}

/// The form of an SSE row, legacy or VEX.
fn sse_form(row: &Sse, vexed: bool) -> Form {
    let (pfx, map, op) = (row.pfx, row.map, row.op);
    if !vexed {
        let (ops, mo): (&'static [K], Mo) = match row.shape {
            Ari | Cnt | Mov => (&[X, Xm(16)], Rr(0, 1)),
            AriI | MovI => (&[X, Xm(16), Ib], Rr(0, 1)),
            Sto => (&[Xm(16), X], Rr(1, 0)),
            ShI(d) => (&[X, Ib], Dg(d, 0)),
            Sc(4) | ScMov(4) => (&[X, Xm(4)], Rr(0, 1)),
            Sc(_) | ScMov(_) => (&[X, Xm(8)], Rr(0, 1)),
            ScI(4) => (&[X, Xm(4), Ib], Rr(0, 1)),
            ScI(_) => (&[X, Xm(8), Ib], Rr(0, 1)),
            Widen(n) => (widen_ops(n, false), Rr(0, 1)),
            Load => (&[X, Mb(16)], Rr(0, 1)),
            Nt => (&[Mb(16), X], Rr(1, 0)),
        };
        return l(row.mn, ops, Sz::N, pfx, map, op, mo);
    }
    let w = Vw::W0;
    match row.shape {
        Ari => vx(row.vmn, &[Vr, Vr, Vm], pfx, map, op, Rr(0, 2), Vl::Op, w, Some(1)),
        AriI => vx(row.vmn, &[Vr, Vr, Vm, Ib], pfx, map, op, Rr(0, 2), Vl::Op, w, Some(1)),
        Cnt => vx(row.vmn, &[Vr, Vr, Xm(16)], pfx, map, op, Rr(0, 2), Vl::Op, w, Some(1)),
        Mov => vx(row.vmn, &[Vr, Vm], pfx, map, op, Rr(0, 1), Vl::Op, w, None),
        MovI => vx(row.vmn, &[Vr, Vm, Ib], pfx, map, op, Rr(0, 1), Vl::Op, w, None),
        Sto => vx(row.vmn, &[Vm, Vr], pfx, map, op, Rr(1, 0), Vl::Op, w, None),
        ShI(d) => vx(row.vmn, &[Vr, Vr, Ib], pfx, map, op, Dg(d, 1), Vl::Op, w, Some(0)),
        Sc(n) => vx(row.vmn, scalar_ops(n), pfx, map, op, Rr(0, 2), Vl::L0, w, Some(1)),
        ScI(n) => vx(row.vmn, scalar_ops_i(n), pfx, map, op, Rr(0, 2), Vl::L0, w, Some(1)),
        ScMov(4) => vx(row.vmn, &[X, Xm(4)], pfx, map, op, Rr(0, 1), Vl::L0, w, None),
        ScMov(_) => vx(row.vmn, &[X, Xm(8)], pfx, map, op, Rr(0, 1), Vl::L0, w, None),
        Widen(n) => vx(row.vmn, widen_ops(n, true), pfx, map, op, Rr(0, 1), Vl::Op, w, None),
        Load => vx(row.vmn, &[Vr, Mb(0)], pfx, map, op, Rr(0, 1), Vl::Op, w, None),
        Nt => vx(row.vmn, &[Mb(0), Vr], pfx, map, op, Rr(1, 0), Vl::Op, w, None),
    }
}

const fn scalar_ops(n: u8) -> &'static [K] {
    match n {
        4 => &[X, X, Xm(4)],
        _ => &[X, X, Xm(8)],
    }
}

const fn scalar_ops_i(n: u8) -> &'static [K] {
    match n {
        4 => &[X, X, Xm(4), Ib],
        _ => &[X, X, Xm(8), Ib],
    }
}

/// A widening load's operands: the source is an `xmm` or `n` bytes of memory (twice that
/// under a `ymm` destination, so any size is taken there).
const fn widen_ops(n: u8, vexed: bool) -> &'static [K] {
    match (vexed, n) {
        (true, _) => &[Vr, Xm(0)],
        (false, 2) => &[X, Xm(2)],
        (false, 4) => &[X, Xm(4)],
        (false, _) => &[X, Xm(8)],
    }
}

/// What matching found: the operand size of the `V` kinds and the VEX length.
#[derive(Clone, Copy, Debug)]
struct Fit {
    size: u8,
    l256: bool,
}

fn is_gpr(r: Reg) -> Option<u8> {
    match r.file {
        File::Gpr(n) => Some(n),
        File::High8 => Some(1),
        _ => None,
    }
}

/// Whether `form` takes `ops`, and with which sizes.
fn fits(form: &Form, ops: &[Operand<'_>]) -> Option<Fit> {
    if form.ops.len() != ops.len() {
        return None;
    }
    let variable = |k: K| matches!(k, R(m) | Rm(m) | M(m) | Acc(m) if m.count_ones() > 1);
    // The operand size: every sized operand of a variable kind agrees on it.
    let mut size = 0u8;
    // The vector length of the `xmm`/`ymm` kinds: 16 or 32 bytes.
    let mut vec_len = 0u8;
    for (&k, op) in form.ops.iter().zip(ops) {
        let given = match *op {
            Operand::Reg(r) => is_gpr(r).unwrap_or(0),
            Operand::Mem(m) => m.size,
            _ => 0,
        };
        if variable(k) && given != 0 {
            if size != 0 && size != given {
                return None;
            }
            size = given;
        }
        if let (Vr | Vm | Is4, Operand::Reg(r)) = (k, *op) {
            let len = match r.file {
                File::Xmm => 16,
                File::Ymm => 32,
                _ => return None,
            };
            if vec_len != 0 && vec_len != len {
                return None;
            }
            vec_len = len;
        }
    }
    // A variable form whose operands give no size (`not [rax]`) is ambiguous.
    if matches!(form.sz, Sz::V | Sz::DefQ) && size == 0 {
        return None;
    }
    // A general register or sized memory of mask `m`: in it, and the operand size when `m` is
    // variable.
    let sized = |m: u8, n: u8| m & n != 0 && (m.count_ones() == 1 || n == size);
    for (&k, op) in form.ops.iter().zip(ops) {
        let ok = match (k, *op) {
            (R(m) | Rm(m), Operand::Reg(r)) => is_gpr(r).is_some_and(|n| sized(m, n)),
            // Unsized memory takes its size from the other operands; with none to give it, a
            // sized form is ambiguous (`not [rax]`), as LLVM's parser says.
            (Rm(m) | M(m), Operand::Mem(mem)) => m == 0 || if mem.size == 0 { variable(k) } else { sized(m, mem.size) },
            (Mb(n), Operand::Mem(mem)) => n == 0 || mem.size == 0 || mem.size == n,
            (Acc(m), Operand::Reg(r)) => r.num == 0 && matches!(r.file, File::Gpr(_)) && is_gpr(r).is_some_and(|n| sized(m, n)),
            (Cl, Operand::Reg(r)) => r == Reg { file: File::Gpr(1), num: 1 },
            (One, Operand::Imm(v)) => v == 1,
            (Ib, Operand::Imm(v)) => (-128..=255).contains(&v),
            (Ibs, Operand::Imm(v)) => imm8s(v, if size == 0 { 8 } else { size }),
            (Iz, Operand::Imm(v)) => immz(v, size),
            (Is32, Operand::Imm(v)) => immz(v, 8),
            (Iq, Operand::Imm(v)) => v >= i128::from(i64::MIN) && v <= i128::from(u64::MAX),
            (X | Xm(_), Operand::Reg(r)) => r.file == File::Xmm,
            (X0, Operand::Reg(r)) => r == Reg { file: File::Xmm, num: 0 },
            (Xm(n), Operand::Mem(m)) => n == 0 || m.size == 0 || m.size == n,
            (Vr | Vm | Is4, Operand::Reg(r)) => matches!(r.file, File::Xmm | File::Ymm),
            // Memory takes the registers' length (`xmmword` beside `xmm`, `ymmword` beside `ymm`).
            (Vm, Operand::Mem(m)) => m.size == 0 || m.size == vec_len.max(16),
            (Y | Ym, Operand::Reg(r)) => r.file == File::Ymm,
            (Ym, Operand::Mem(m)) => m.size == 0 || m.size == 32,
            _ => false,
        };
        if !ok {
            return None;
        }
    }
    let l256 = vec_len == 32 || form.ops.iter().any(|k| matches!(k, Y | Ym));
    Some(Fit { size, l256 })
}

/// Whether `v` is an 8-bit immediate sign-extended at a `size`-byte operand size.
fn imm8s(v: i128, size: u8) -> bool {
    let bits = u32::from(size) * 8;
    if v < -(1i128 << (bits - 1)) || v >= (1i128 << bits) {
        return false;
    }
    let mask = (1i128 << bits) - 1;
    let low = v & mask;
    let signed = if low >= 1i128 << (bits - 1) { low - (1i128 << bits) } else { low };
    (-128..=127).contains(&signed)
}

/// Whether `v` is the immediate of a `size`-byte operation's `iz` (16 bits at 16, else 32,
/// sign-extended at 64).
fn immz(v: i128, size: u8) -> bool {
    match size {
        2 => (-32768..=65535).contains(&v),
        8 => {
            let v = if v >= 1i128 << 63 && v <= i128::from(u64::MAX) { v - (1i128 << 64) } else { v };
            (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&v)
        }
        _ => (i128::from(i32::MIN)..=i128::from(u32::MAX)).contains(&v),
    }
}

/// A register's number for an encoding field (`ah`..`bh` are 4..7).
fn num(op: &Operand<'_>) -> u8 {
    match *op {
        Operand::Reg(r) => r.num,
        _ => 0,
    }
}

/// Encodes `form` over `ops` (they fit it, `fit` says how).
fn encode<'t>(form: &Form, ops: &[Operand<'t>], fit: Fit, st: &Statement<'t>) -> Result<Out<'t>, Refusal<'t>> {
    let mut out = Out::new();
    let mem = ops.iter().find_map(|o| match *o {
        Operand::Mem(m) => Some(m),
        _ => None,
    });
    let text_of = |i: usize| st.texts.get(i).copied().unwrap_or(st.mnemonic);
    if let Some(m) = mem {
        if let Some(seg) = m.seg {
            out.push([0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65][seg as usize]);
        }
        let regs = m.base.into_iter().chain(m.index.map(|(r, _)| r));
        let mut addr32 = false;
        for r in regs {
            match r.file {
                File::Gpr(8) => {}
                File::Gpr(4) => addr32 = true,
                _ => return Err(("an address register that is not a 64- or 32-bit general register", st.mnemonic)),
            }
        }
        if addr32 {
            if m.base.is_some_and(|b| b.file != File::Gpr(4)) || m.index.is_some_and(|(i, _)| i.file != File::Gpr(4)) {
                return Err(("an address mixing 32- and 64-bit registers", st.mnemonic));
            }
            out.push(0x67);
        }
        if let Some((i, _)) = m.index {
            if i.num == 4 {
                return Err(("`rsp` as an index register", st.mnemonic));
            }
        }
    }
    // The ModRM fields.
    let (reg_field, rm_op): (u8, Option<usize>) = match form.mo {
        Mo::R(r, m) => (num(&ops[r as usize]), Some(m as usize)),
        Mo::D(d, m) => (d, Some(m as usize)),
        _ => (0, None),
    };
    let plus = match form.mo {
        Mo::Plus(i) => Some(num(&ops[i as usize])),
        _ => None,
    };
    let rm_reg = rm_op.and_then(|i| match ops[i] {
        Operand::Reg(r) => Some(r.num),
        _ => None,
    });
    let (x_bit, b_bit) = match (rm_op.map(|i| ops[i]), plus) {
        (Some(Operand::Mem(m)), _) => (m.index.map_or(0, |(r, _)| r.num >> 3), m.base.map_or(0, |r| r.num >> 3)),
        (_, Some(p)) => (0, p >> 3),
        _ => (0, rm_reg.map_or(0, |r| r >> 3)),
    };
    let r_bit = reg_field >> 3;
    let wide = match form.sz {
        Sz::Q => true,
        Sz::V => fit.size == 8,
        _ => false,
    };
    match form.vex {
        Vx::No => {
            let opsize16 = match form.sz {
                Sz::V | Sz::DefQ => fit.size == 2,
                Sz::W16 => true,
                _ => false,
            };
            if opsize16 {
                out.push(0x66);
            }
            if st.lock {
                out.push(0xf0);
            }
            if form.pfx != 0 && !(form.pfx == 0x66 && opsize16) {
                out.push(form.pfx);
            }
            let mut rex = (u8::from(wide && form.sz != Sz::DefQ) << 3) | (r_bit << 2) | (x_bit << 1) | b_bit;
            // `spl`, `bpl`, `sil`, `dil` need a REX prefix; `ah`..`bh` forbid one.
            let mut force = false;
            let mut high = false;
            for op in ops {
                if let Operand::Reg(r) = *op {
                    match r.file {
                        File::Gpr(1) if (4..8).contains(&r.num) => force = true,
                        File::High8 => high = true,
                        _ => {}
                    }
                }
            }
            if rex != 0 || force {
                if high {
                    return Err(("`ah`, `bh`, `ch` or `dh` in an instruction that needs a REX prefix", st.mnemonic));
                }
                rex |= 0x40;
                out.push(rex);
            }
            match form.map {
                Map::Base => {}
                Map::M0f => out.push(0x0f),
                Map::M0f38 => out.extend(&[0x0f, 0x38]),
                Map::M0f3a => out.extend(&[0x0f, 0x3a]),
            }
        }
        Vx::Vex { l, w, v } => {
            if st.lock {
                return Err(("a `lock` prefix on a VEX instruction", st.mnemonic));
            }
            let vvvv = v.map_or(0, |i| num(&ops[i as usize]));
            let l_bit = match l {
                Vl::L0 => 0,
                Vl::L1 => 1,
                Vl::Op => u8::from(fit.l256),
            };
            let w_bit = match w {
                Vw::W0 => 0,
                Vw::W1 => 1,
                Vw::Size => u8::from(wide),
            };
            let pp = match form.pfx {
                0x66 => 1,
                0xf3 => 2,
                0xf2 => 3,
                _ => 0,
            };
            let mmmmm = match form.map {
                Map::M0f => 1,
                Map::M0f38 => 2,
                Map::M0f3a => 3,
                Map::Base => return Err(("a VEX form of the one-byte map (a table bug)", st.mnemonic)),
            };
            let tail = (w_bit << 7) | ((!vvvv & 0xf) << 3) | (l_bit << 2) | pp;
            if mmmmm == 1 && w_bit == 0 && x_bit == 0 && b_bit == 0 {
                out.push(0xc5);
                out.push(((r_bit ^ 1) << 7) | ((!vvvv & 0xf) << 3) | (l_bit << 2) | pp);
            } else {
                out.push(0xc4);
                out.push(((r_bit ^ 1) << 7) | ((x_bit ^ 1) << 6) | ((b_bit ^ 1) << 5) | mmmmm);
                out.push(tail);
            }
        }
    }
    out.push(form.op + plus.map_or(0, |p| p & 7));
    match form.mo {
        Mo::R(..) | Mo::D(..) => {
            let rm = rm_op.map(|i| ops[i]).ok_or(("a form with no r/m operand (a table bug)", st.mnemonic))?;
            match rm {
                Operand::Reg(r) => out.push(0xc0 | ((reg_field & 7) << 3) | (r.num & 7)),
                Operand::Mem(m) => modrm_mem(&mut out, reg_field & 7, &m, st)?,
                _ => return Err(("an r/m operand that is no register or memory (a table bug)", st.mnemonic)),
            }
        }
        _ => {}
    }
    // Immediates, in operand order.
    for (i, (k, op)) in form.ops.iter().zip(ops).enumerate() {
        let v = match *op {
            Operand::Imm(v) => v,
            Operand::Reg(r) if *k == Is4 => {
                out.push(r.num << 4);
                continue;
            }
            _ => continue,
        };
        let width = match *k {
            Ib | Ibs => 1,
            Iz => {
                if fit.size == 2 {
                    2
                } else {
                    4
                }
            }
            Is32 => 4,
            Iq => 8,
            One => 0,
            _ => return Err(("an immediate where the form takes none (a table bug)", text_of(i))),
        };
        out.extend(&(v as u64).to_le_bytes()[..width]);
    }
    // A label's displacement is measured from the instruction's end.
    if let Some(Mem { label: Some(token), rip, .. }) = mem {
        if !rip {
            return Err(("a local label in a memory operand that is not `[rip + label]`", token));
        }
    }
    if out.len > INSN_MOST {
        return Err(("an instruction longer than 15 bytes", st.mnemonic));
    }
    Ok(out)
}

/// The ModRM, SIB and displacement of memory `m` under ModRM.reg `reg`.
fn modrm_mem<'t>(out: &mut Out<'t>, reg: u8, m: &Mem<'t>, st: &Statement<'t>) -> Result<(), Refusal<'t>> {
    let disp32 = |v: i64| -> Result<[u8; 4], Refusal<'t>> {
        i32::try_from(v).map(i32::to_le_bytes).map_err(|_| ("a displacement past 32 bits", st.mnemonic))
    };
    if m.rip {
        if m.base.is_some() || m.index.is_some() {
            return Err(("`rip` with another register", st.mnemonic));
        }
        out.push(reg << 3 | 0b101);
        if let Some(token) = m.label {
            out.reloc = Reloc::Label { field: out.len, width: 4, token };
            out.extend(&[0; 4]);
        } else {
            let d = disp32(m.disp)?;
            out.extend(&d);
        }
        return Ok(());
    }
    if m.label.is_some() {
        return Err(("a local label in a memory operand that is not `[rip + label]`", st.mnemonic));
    }
    let Some(base) = m.base else {
        // No base: SIB with base 101 and mod 00 (an absolute or index-only address).
        out.push(reg << 3 | 0b100);
        let (index, scale) = m.index.map_or((4, 0), |(r, s)| (r.num & 7, s.trailing_zeros() as u8));
        out.push(scale << 6 | index << 3 | 0b101);
        let d = disp32(m.disp)?;
        out.extend(&d);
        return Ok(());
    };
    let b = base.num & 7;
    let (md, short) = if m.disp == 0 && b != 0b101 {
        (0b00, None)
    } else if let Ok(d8) = i8::try_from(m.disp) {
        (0b01, Some(d8))
    } else {
        (0b10, None)
    };
    match m.index {
        None if b != 0b100 => out.push(md << 6 | reg << 3 | b),
        index => {
            out.push(md << 6 | reg << 3 | 0b100);
            let (i, scale) = index.map_or((0b100, 0), |(r, s)| (r.num & 7, s.trailing_zeros() as u8));
            out.push(scale << 6 | i << 3 | b);
        }
    }
    match (md, short) {
        (0b01, Some(d8)) => out.push(d8 as u8),
        (0b10, _) => {
            let d = disp32(m.disp)?;
            out.extend(&d);
        }
        _ => {}
    }
    Ok(())
}

/// The branches: `jmp`, `jcc`, `call` to a local label (or `call` of a `sym`), `loop`,
/// `jrcxz`, and an indirect `call`/`jmp` through a register or memory.
fn branch<'t>(st: &Statement<'t>, mn: &[u8], at: usize, back: &dyn Fn(&[u8]) -> Option<usize>) -> Result<Option<Out<'t>>, Refusal<'t>> {
    let (short, near): (Option<&[u8]>, Option<&[u8]>) = match mn {
        b"jmp" => (Some(&[0xeb]), Some(&[0xe9])),
        b"call" => (None, Some(&[0xe8])),
        b"loop" => (Some(&[0xe2]), None),
        b"loope" | b"loopz" => (Some(&[0xe1]), None),
        b"loopne" | b"loopnz" => (Some(&[0xe0]), None),
        b"jrcxz" => (Some(&[0xe3]), None),
        _ => match mn.strip_prefix(b"j").and_then(cond) {
            Some(_) => (Some(&[0]), Some(&[0x0f, 0])),
            None => return Ok(None),
        },
    };
    let cc = mn.strip_prefix(b"j").and_then(cond);
    if st.lock {
        return Err(("a `lock` prefix on a branch", st.mnemonic));
    }
    let mut out = Out::new();
    match st.ops() {
        [Operand::Label(token)] => {
            let target = back(token);
            let short_fits = |len: usize| target.is_some_and(|t| i8::try_from(t as i64 - (at + len) as i64).is_ok());
            if let Some(s) = short.filter(|_| near.is_none() || short_fits(2)) {
                match cc {
                    Some(c) => out.push(0x70 + c),
                    None => out.extend(s),
                }
                out.reloc = Reloc::Label { field: out.len, width: 1, token };
                out.push(0);
                return Ok(Some(out));
            }
            let n = near.ok_or(("a branch with no 32-bit form", st.mnemonic))?;
            match cc {
                Some(c) => out.extend(&[0x0f, 0x80 + c]),
                None => out.extend(n),
            }
            out.reloc = Reloc::Label { field: out.len, width: 4, token };
            out.extend(&[0; 4]);
            Ok(Some(out))
        }
        [Operand::Sym(sym)] if mn == b"call" => {
            out.extend(&[0xff, 0x15]);
            out.reloc = Reloc::Sym { field: out.len, sym: *sym };
            out.extend(&[0; 4]);
            Ok(Some(out))
        }
        [Operand::Sym(_)] => Err(("a `sym` operand outside `call {sym}` (its address is an import word, reached by `call`)", st.mnemonic)),
        [op @ (Operand::Reg(_) | Operand::Mem(_))] if mn == b"call" || mn == b"jmp" => {
            let digit = if mn == b"call" { 2 } else { 4 };
            let form = l(b"indirect", &[Rm(Q)], Sz::N, 0, Base, 0xff, Dg(digit, 0));
            let mut op = *op;
            if let Operand::Mem(m) = &mut op {
                if m.size == 0 {
                    m.size = 8;
                }
            }
            let ops = [op];
            let fit = fits(&form, &ops).ok_or(("an indirect branch through other than a 64-bit register or memory", st.mnemonic))?;
            encode(&form, &ops, fit, st).map(Some)
        }
        _ => Err(("a branch whose target is no local label (`2f`, `2b`), register or memory", st.mnemonic)),
    }
}
