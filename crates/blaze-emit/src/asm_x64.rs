//! The x86-64 `asm!` template reader of the x86-64 Reference tier (pass_x64/asm.rs feeds it):
//! the template's text, its placeholders already rendered as register names, read the way
//! LLVM's x86 assembler reads inline assembly, each statement assembled by the form table
//! (asm_x64/forms.rs) into machine bytes. No outside assembler runs.
//!
//! What LLVM's assembler takes as a comment or a separator on an x86-64 ELF target
//! (llvm/lib/MC/MCParser/AsmLexer.cpp; X86MCAsmInfo.cpp `X86ELFMCAsmInfo`: the comment string
//! `#`, the separator `;`):
//! - `#` to the end of the line, anywhere in a statement (zeroize's `"# {}"`);
//! - `/* .. */` anywhere, also across lines (zmij's `"/*{0}*/"`); an unterminated one is
//!   refused, as LLVM refuses it; `//` to the end of the line;
//! - `;` ends a statement, as a newline does (the Reference: several template strings are
//!   joined with `\n`).
//!
//! A statement is, in order: numeric label definitions (`2:`), the prefixes `lock`, `rep`,
//! `repe`/`repz`, `repne`/`repnz`, `xacquire`, `xrelease` (each its byte, so a prefix on a line
//! of its own, parking_lot's `"xacquire"`, `"lock"`, `"cmpxchg [{}], {}"`, prefixes the next
//! instruction as LLVM's does), then one instruction or one data directive (`.byte`, `.short`/
//! `.word`/`.2byte`, `.long`/`.int`/`.4byte`, `.quad`/`.8byte`), or `.intel_syntax noprefix` /
//! `.att_syntax prefix`. The syntax starts as Intel's (rustc's `asm!` default), or AT&T's under
//! `options(att_syntax)`. A named label, any other directive, a mnemonic the table has not and
//! an operand shape no form of the mnemonic takes are refused with [`AsmError`], naming the
//! line of the template and the token.
//!
//! Local labels: a backward reference to a label already placed takes the short form of a
//! jump when the distance fits a byte, as LLVM's relaxation does; every forward one takes the
//! 32-bit form (LLVM may relax it to the short one: equal behavior, other bytes). A
//! `[rip + 2f]` operand's displacement is filled from the label at [`Assembler::finish`].

use core::alloc::Allocator;
use core::ops::Range;

use blaze_own::{AVec, Alloc, Vec};

use crate::asm::{AsmToken, STATEMENT_MOST, trim};

mod forms;
#[cfg(test)]
mod tests;

/// Why a template was not assembled: the line of the template (from 1) and the token.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct AsmError {
    pub(crate) line: u32,
    pub(crate) why: &'static str,
    pub(crate) token: AsmToken,
}

/// How operands are written.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Syntax {
    /// `mov rax, qword ptr [rdi + 8]` (rustc's default: LLVM's Intel dialect, `noprefix`).
    Intel,
    /// `movq 8(%rdi), %rax` (`options(att_syntax)`).
    Att,
}

/// A `call` of a `sym` operand, emitted as `call qword ptr [rip + disp32]` (`FF 15`): its
/// displacement field's offset in the code and the operand's index among the block's `sym`s.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SymSite {
    pub(crate) field: u32,
    pub(crate) sym: u32,
}

/// Where the reader is in the text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lex {
    Code,
    /// After `//` or `#`: up to the newline.
    LineComment,
    /// Inside `/* .. */`; `star` when the last byte was `*`.
    BlockComment { star: bool },
}

/// An occurrence of a local label number (a definition, or a reference with its `b`/`f`),
/// its spelling kept for the error that names it.
struct Local {
    token: Range<usize>,
    /// A definition: the address it names. A reference: the address of its instruction.
    at: usize,
    line: u32,
}

impl Local {
    fn new(spellings: &mut AVec<'_, u8>, token: &[u8], at: usize, line: u32) -> Self {
        let start = spellings.len();
        spellings.extend_from_slice(token);
        Self { token: start..spellings.len(), at, line }
    }

    /// The label's number, its leading zeros gone (`01` is `1`), without the `b`/`f` or `:`.
    fn number<'a>(&self, spellings: &'a [u8]) -> &'a [u8] {
        let digits = &spellings[self.token.start..self.token.end - 1];
        &digits[digits.iter().position(|&d| d != b'0').unwrap_or(digits.len())..]
    }

    fn error(&self, spellings: &[u8], why: &'static str) -> AsmError {
        AsmError { line: self.line, why, token: AsmToken::of(&spellings[self.token.clone()]) }
    }
}

/// A field filled once a local label is placed: `width` bytes (1 or 4) at `field` of the
/// code, the distance from `end` (the end of its instruction) to the label.
struct Fixup {
    label: Local,
    field: usize,
    width: u8,
    end: usize,
}

/// The template reader of one `asm!` block.
pub(crate) struct Assembler<'out, 's, A: Allocator> {
    code: &'out mut Vec<u8, A>,
    syntax: Syntax,
    /// How many `sym` operands the block has (a `$sym<n>` past them is refused).
    syms: u32,
    sym_sites: AVec<'s, SymSite>,
    spellings: AVec<'s, u8>,
    definitions: AVec<'s, Local>,
    fixups: AVec<'s, Fixup>,
    lex: Lex,
    /// A `/` seen in code, not yet known to start a comment.
    slash: bool,
    /// A `lock` prefix read, for the next instruction (it may be on a line of its own).
    lock: bool,
    /// The statement so far, its comments gone.
    statement: [u8; STATEMENT_MOST],
    len: usize,
    statement_line: u32,
    line: u32,
}

impl<'out, 's, A: Allocator> Assembler<'out, 's, A> {
    pub(crate) fn new(syntax: Syntax, code: &'out mut Vec<u8, A>, syms: u32, scratch: Alloc<'s>) -> Self {
        Assembler {
            code,
            syntax,
            syms,
            sym_sites: AVec::new_in(scratch),
            spellings: AVec::new_in(scratch),
            definitions: AVec::new_in(scratch),
            fixups: AVec::new_in(scratch),
            lex: Lex::Code,
            slash: false,
            lock: false,
            statement: [0; STATEMENT_MOST],
            len: 0,
            statement_line: 1,
            line: 1,
        }
    }

    /// Reads another rendered piece of the template.
    pub(crate) fn feed(&mut self, text: &[u8]) -> Result<(), AsmError> {
        for &byte in text {
            self.byte(byte)?;
        }
        Ok(())
    }

    /// Ends the last statement and fills every forward label's field; answers the `sym`
    /// call sites.
    pub(crate) fn finish(mut self) -> Result<AVec<'s, SymSite>, AsmError> {
        if self.slash {
            self.slash = false;
            self.push(b'/')?;
        }
        if let Lex::BlockComment { .. } = self.lex {
            return Err(AsmError { line: self.line, why: "an unterminated `/*` comment", token: AsmToken::of(b"/*") });
        }
        self.end_statement()?;
        if self.lock {
            return Err(AsmError { line: self.line, why: "a `lock` prefix with no instruction after it", token: AsmToken::of(b"lock") });
        }
        let names = &self.spellings;
        self.definitions.sort_unstable_by(|a, b| (a.number(names), a.at, a.token.start).cmp(&(b.number(names), b.at, b.token.start)));
        for fix in self.fixups.iter() {
            let target = find(&self.definitions, names, &fix.label)?;
            let distance = target as i64 - fix.end as i64;
            match fix.width {
                1 => {
                    let byte = i8::try_from(distance).map_err(|_| fix.label.error(names, "a local label past a short jump's reach"))?;
                    self.code[fix.field] = byte as u8;
                }
                _ => {
                    let word = i32::try_from(distance).map_err(|_| fix.label.error(names, "a local label past 2 GiB"))?;
                    self.code[fix.field..fix.field + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        Ok(self.sym_sites)
    }

    fn byte(&mut self, byte: u8) -> Result<(), AsmError> {
        match self.lex {
            Lex::LineComment => {
                if byte == b'\n' {
                    self.lex = Lex::Code;
                    self.newline()?;
                }
                Ok(())
            }
            Lex::BlockComment { star } => {
                self.lex = match (star, byte) {
                    (true, b'/') => Lex::Code,
                    (_, b'*') => Lex::BlockComment { star: true },
                    _ => Lex::BlockComment { star: false },
                };
                if byte == b'\n' {
                    self.line += 1;
                }
                Ok(())
            }
            Lex::Code => {
                if self.slash {
                    self.slash = false;
                    match byte {
                        b'/' => {
                            self.lex = Lex::LineComment;
                            return Ok(());
                        }
                        b'*' => {
                            self.lex = Lex::BlockComment { star: false };
                            return Ok(());
                        }
                        _ => self.push(b'/')?,
                    }
                }
                match byte {
                    b'/' => {
                        self.slash = true;
                        Ok(())
                    }
                    b'#' => {
                        self.lex = Lex::LineComment;
                        Ok(())
                    }
                    b'\n' => self.newline(),
                    b';' => self.end_statement(),
                    b':' => self.colon(),
                    _ => self.push(byte),
                }
            }
        }
    }

    /// A `:`: a numeric label's definition when the statement so far is its digits; a named
    /// label (an identifier alone) is refused; otherwise a segment's `fs:`.
    fn colon(&mut self) -> Result<(), AsmError> {
        let token = trim(&self.statement[..self.len]);
        if !token.is_empty() && token.iter().all(u8::is_ascii_digit) {
            let mut spelled = [0u8; STATEMENT_MOST];
            spelled[..token.len()].copy_from_slice(token);
            spelled[token.len()] = b':';
            let local = Local::new(&mut self.spellings, &spelled[..token.len() + 1], self.code.len(), self.statement_line);
            self.definitions.push(local);
            self.len = 0;
            return Ok(());
        }
        // A whole statement of one identifier is a label; a segment (`fs:[..]`, `%fs:8`) only
        // ever follows a mnemonic, so the statement holds a blank before it.
        let ident = !token.is_empty() && token.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'$');
        if ident {
            return Err(AsmError {
                line: self.statement_line,
                why: "a named label (rustc denies `named_asm_labels`; a local label is a number)",
                token: AsmToken::of(token),
            });
        }
        self.push(b':')
    }

    fn push(&mut self, byte: u8) -> Result<(), AsmError> {
        if self.len == STATEMENT_MOST {
            return Err(AsmError {
                line: self.statement_line,
                why: "a statement longer than the assembler's 256-byte statement buffer",
                token: AsmToken::of(&self.statement[..self.len]),
            });
        }
        if self.len == 0 || self.statement[..self.len].iter().all(u8::is_ascii_whitespace) {
            self.statement_line = self.line;
        }
        self.statement[self.len] = byte;
        self.len += 1;
        Ok(())
    }

    fn newline(&mut self) -> Result<(), AsmError> {
        self.end_statement()?;
        self.line += 1;
        Ok(())
    }

    /// Assembles the statement held, if it is not blank, and empties the buffer.
    fn end_statement(&mut self) -> Result<(), AsmError> {
        let len = core::mem::replace(&mut self.len, 0);
        let line = self.statement_line;
        self.statement_line = self.line;
        let held = self.statement;
        let mut text = trim(&held[..len]);
        let refuse = |why: &'static str, token: &[u8]| AsmError { line, why, token: AsmToken::of(token) };
        // Prefixes before the instruction they prefix: `rep` and the lock elision hints as their
        // bytes here; `lock` carried to the instruction, whose encoding puts it after its
        // segment, address-size and operand-size prefixes, where LLVM's does.
        loop {
            if text.is_empty() {
                return Ok(());
            }
            let (word, rest) = split_word(text);
            let byte = match lower(word).as_slice() {
                b"lock" => {
                    self.lock = true;
                    text = rest;
                    continue;
                }
                b"rep" | b"repe" | b"repz" | b"xrelease" => 0xf3,
                b"repne" | b"repnz" | b"xacquire" => 0xf2,
                _ => break,
            };
            self.code.push(byte);
            text = rest;
        }
        if text.first() == Some(&b'.') {
            if self.lock {
                return Err(refuse("a `lock` prefix before a directive", text));
            }
            return self.directive(text, line);
        }
        let (mnemonic, rest) = split_word(text);
        let mut stmt = forms::Statement::parse(self.syntax, mnemonic, rest).map_err(|(why, token)| refuse(why, token))?;
        stmt.lock = core::mem::replace(&mut self.lock, false);
        let at = self.code.len();
        // A backward local label already placed: its address, so a jump to it may be short.
        let (definitions, spellings) = (&self.definitions, &self.spellings);
        let back = |token: &[u8]| -> Option<usize> {
            let (digits, dir) = token.split_at(token.len().checked_sub(1)?);
            if !matches!(dir, [b'b' | b'B']) {
                return None;
            }
            let number = &digits[digits.iter().position(|&d| d != b'0').unwrap_or(digits.len())..];
            definitions.iter().filter(|d| d.number(spellings) == number && d.at <= at).map(|d| d.at).max()
        };
        let out = forms::assemble(&stmt, self.syms, at, &back).map_err(|(why, token)| refuse(why, token))?;
        self.code.extend_from_slice(out.bytes());
        match out.reloc {
            forms::Reloc::None => {}
            forms::Reloc::Label { field, width, token } => {
                let label = Local::new(&mut self.spellings, token, at, line);
                let end = at + out.len();
                self.fixups.push(Fixup { label, field: at + field, width, end });
            }
            forms::Reloc::Sym { field, sym } => {
                let field = u32::try_from(at + field).map_err(|_| refuse("assembly past 4 GiB", text))?;
                self.sym_sites.push(SymSite { field, sym });
            }
        }
        Ok(())
    }

    /// A data directive or a syntax switch.
    fn directive(&mut self, text: &[u8], line: u32) -> Result<(), AsmError> {
        let (name, rest) = split_word(text);
        let refuse = |why: &'static str, token: &[u8]| AsmError { line, why, token: AsmToken::of(token) };
        let width = match lower(name).as_slice() {
            b".byte" => 1,
            b".short" | b".word" | b".2byte" | b".value" => 2,
            b".long" | b".int" | b".4byte" => 4,
            b".quad" | b".8byte" => 8,
            b".intel_syntax" => {
                if !matches!(lower(trim(rest)).as_slice(), b"" | b"noprefix") {
                    return Err(refuse("`.intel_syntax` other than `noprefix`", text));
                }
                self.syntax = Syntax::Intel;
                return Ok(());
            }
            b".att_syntax" => {
                if !matches!(lower(trim(rest)).as_slice(), b"" | b"prefix") {
                    return Err(refuse("`.att_syntax` other than `prefix`", text));
                }
                self.syntax = Syntax::Att;
                return Ok(());
            }
            _ => return Err(refuse("a directive the x86-64 assembler has not (it has the data directives and the syntax switches)", name)),
        };
        for item in rest.split(|&b| b == b',') {
            let item = trim(item);
            let value = forms::number(item).ok_or(refuse("a data directive's value that is not a number", item))?;
            let fits = match width {
                8 => true,
                w => {
                    let bits = 8 * w;
                    value >= -(1i128 << (bits - 1)) && value < (1i128 << bits)
                }
            };
            if !fits || value < i128::from(i64::MIN) || value > i128::from(u64::MAX) {
                return Err(refuse("a data directive's value past its width", item));
            }
            self.code.extend_from_slice(&(value as u64).to_le_bytes()[..width]);
        }
        Ok(())
    }
}

/// The definition `reference` (`2b`, `2f`) names, among `definitions` sorted by number then
/// address: `b` the nearest at or before its instruction, `f` the nearest after it.
fn find(definitions: &[Local], names: &[u8], reference: &Local) -> Result<usize, AsmError> {
    let number = reference.number(names);
    let next = definitions.partition_point(|d| (d.number(names), d.at) <= (number, reference.at));
    let target = match names[reference.token.end - 1] {
        b'f' | b'F' => definitions.get(next),
        _ => next.checked_sub(1).and_then(|i| definitions.get(i)),
    };
    target
        .filter(|d| d.number(names) == number)
        .map(|d| d.at)
        .ok_or_else(|| reference.error(names, "no local label in the requested direction"))
}

/// The first whitespace-delimited word of `text` and the rest, trimmed.
pub(crate) fn split_word(text: &[u8]) -> (&[u8], &[u8]) {
    let end = text.iter().position(u8::is_ascii_whitespace).unwrap_or(text.len());
    (&text[..end], trim(&text[end..]))
}

/// `text` in lower case, at most 32 bytes (a longer word is cut, which matches no name).
pub(crate) fn lower(text: &[u8]) -> Lower {
    let mut out = Lower { bytes: [0; 32], len: 0 };
    if text.len() > 32 {
        out.len = 0xff;
        return out;
    }
    for (i, &b) in text.iter().enumerate() {
        out.bytes[i] = b.to_ascii_lowercase();
    }
    out.len = text.len() as u8;
    out
}

/// A word in lower case ([`lower`]).
#[derive(Clone, Copy)]
pub(crate) struct Lower {
    bytes: [u8; 32],
    len: u8,
}

impl Lower {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self.len {
            0xff => b"\xff",
            n => &self.bytes[..n as usize],
        }
    }
}
