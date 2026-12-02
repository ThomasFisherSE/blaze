//! The GNU linker scripts that stand for a library on a link line: glibc's `libc.so`
//! (`GROUP ( /usr/lib/libc.so.6 /usr/lib/libc_nonshared.a AS_NEEDED ( /usr/lib/ld-linux-x86-64.so.2 ) )`)
//! and `libm.so`, and the `INPUT (..)` scripts some distributions install in place of a
//! `lib<name>.so` link. A linker reads such a file when it is not an object, an archive or a
//! shared library ("If the linker cannot recognize the format of an object file, it will assume
//! that it is a linker script", GNU ld's manual, "Implicit Linker Scripts").
//!
//! The commands read are the ones such a script holds (GNU ld's manual, "File Commands" and
//! "Format Commands"): `GROUP ( file .. )` and `INPUT ( file .. )`, whose files are linked as if
//! named on the line (a `GROUP`'s archives searched again until nothing new is pulled, which
//! changes no name's definition here), `AS_NEEDED ( file .. )` inside either, and
//! `OUTPUT_FORMAT ( .. )`, which names the BFD format and changes no input. Files are separated
//! by blanks or commas; comments are `/* .. */`. A file is an absolute path, a bare file name
//! (GCC's `libgcc_s.so` is `GROUP ( libgcc_s.so.1 -lgcc )`), which ld searches for through the
//! library search path when it is not in the current folder ("File Commands", `INPUT`), or
//! `-l<name>` (a library searched for as on the command line). Any other command (`SEARCH_DIR`,
//! `INCLUDE`, `SECTIONS`, ..), a relative path with a folder in it, or a quoted name is refused
//! by name ([`ScriptError`]), never skipped: each can change what the script links. Sans-IO:
//! bytes in, names borrowed from them out.

use blaze_own::{AVec, Alloc, Vec};

/// One input a script names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScriptInput<'a> {
    /// An absolute path, linked as named.
    Path(&'a str),
    /// A bare file name, searched for through the library search path as named.
    Name(&'a str),
    /// `-l<name>`: searched for as the command line's `-l<name>`.
    Library(&'a str),
}

/// One input with whether it is inside `AS_NEEDED`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry<'a> {
    pub input: ScriptInput<'a>,
    pub as_needed: bool,
}

/// Why a script is not read. `at` is the byte the refusal is about.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScriptError {
    /// Not UTF-8 text.
    NotText,
    /// A command this reader does not take.
    Command { at: u32 },
    /// A file name that is neither an absolute path, a bare file name nor `-l<name>`.
    Name { at: u32 },
    /// A `(` without its `)`, a `)` without its `(`, or a comment that does not end.
    Unbalanced { at: u32 },
    /// No `GROUP` or `INPUT`: the script names nothing to link.
    Empty,
    /// The caller's allocator refused.
    Alloc,
}

impl core::fmt::Display for ScriptError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ScriptError::NotText => f.write_str("a linker script that is not UTF-8 text"),
            ScriptError::Command { at } => write!(f, "a linker-script command other than GROUP, INPUT, AS_NEEDED and OUTPUT_FORMAT (byte {at})"),
            ScriptError::Name { at } => write!(f, "a linker-script file name that is neither an absolute path, a bare file name nor -l<name> (byte {at})"),
            ScriptError::Unbalanced { at } => write!(f, "an unbalanced parenthesis or an unended comment in a linker script (byte {at})"),
            ScriptError::Empty => f.write_str("a linker script with no GROUP or INPUT"),
            ScriptError::Alloc => f.write_str("the allocator refused"),
        }
    }
}

fn at32(at: usize) -> u32 {
    u32::try_from(at).unwrap_or(u32::MAX)
}

/// One token: a word (a command, a file name) or a parenthesis.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Token<'a> {
    Word(&'a str),
    Open,
    Close,
}

/// The next token from `at`, past blanks, commas and comments; `None` at the end.
fn next(text: &str, mut at: usize) -> Result<Option<(Token<'_>, usize, usize)>, ScriptError> {
    let bytes = text.as_bytes();
    loop {
        while at < bytes.len() && (bytes[at].is_ascii_whitespace() || bytes[at] == b',') {
            at += 1;
        }
        if bytes[at..].starts_with(b"/*") {
            let end = text[at + 2..].find("*/").ok_or(ScriptError::Unbalanced { at: at32(at) })?;
            at += 2 + end + 2;
            continue;
        }
        break;
    }
    match bytes.get(at) {
        None => Ok(None),
        Some(b'(') => Ok(Some((Token::Open, at, at + 1))),
        Some(b')') => Ok(Some((Token::Close, at, at + 1))),
        Some(b'"') => Err(ScriptError::Name { at: at32(at) }),
        Some(_) => {
            let start = at;
            while at < bytes.len() && !(bytes[at].is_ascii_whitespace() || matches!(bytes[at], b',' | b'(' | b')')) && !bytes[at..].starts_with(b"/*") {
                at += 1;
            }
            Ok(Some((Token::Word(&text[start..at]), start, at)))
        }
    }
}

/// Reads a linker script that stands for a library: each input it names, in order.
pub fn read<'a>(bytes: &'a [u8], alloc: Alloc<'a>) -> Result<AVec<'a, Entry<'a>>, ScriptError> {
    let text = core::str::from_utf8(bytes).map_err(|_| ScriptError::NotText)?;
    let mut entries: AVec<'a, Entry<'a>> = Vec::new_in(alloc);
    let mut named = false;
    let mut at = 0;
    while let Some((token, start, end)) = next(text, at)? {
        at = end;
        let Token::Word(command) = token else { return Err(ScriptError::Unbalanced { at: at32(start) }) };
        let Some((Token::Open, open, after)) = next(text, at)? else { return Err(ScriptError::Command { at: at32(start) }) };
        at = after;
        match command {
            "OUTPUT_FORMAT" => {
                // One to three BFD names; none changes an input.
                loop {
                    match next(text, at)? {
                        Some((Token::Word(_), _, after)) => at = after,
                        Some((Token::Close, _, after)) => {
                            at = after;
                            break;
                        }
                        Some((Token::Open, at, _)) => return Err(ScriptError::Unbalanced { at: at32(at) }),
                        None => return Err(ScriptError::Unbalanced { at: at32(open) }),
                    }
                }
            }
            "GROUP" | "INPUT" => {
                named = true;
                at = files(text, at, open, false, &mut entries)?;
            }
            _ => return Err(ScriptError::Command { at: at32(start) }),
        }
    }
    if !named {
        return Err(ScriptError::Empty);
    }
    Ok(entries)
}

/// The files of a `GROUP`, `INPUT` or `AS_NEEDED` list opened at `open`, from `at` to its `)`:
/// where the list ends.
fn files<'a>(text: &'a str, mut at: usize, open: usize, as_needed: bool, entries: &mut AVec<'a, Entry<'a>>) -> Result<usize, ScriptError> {
    loop {
        match next(text, at)? {
            None => return Err(ScriptError::Unbalanced { at: at32(open) }),
            Some((Token::Close, _, after)) => return Ok(after),
            Some((Token::Open, start, _)) => return Err(ScriptError::Unbalanced { at: at32(start) }),
            Some((Token::Word("AS_NEEDED"), start, after)) => {
                if as_needed {
                    return Err(ScriptError::Command { at: at32(start) });
                }
                let Some((Token::Open, inner, after)) = next(text, after)? else { return Err(ScriptError::Command { at: at32(start) }) };
                at = files(text, after, inner, true, entries)?;
            }
            Some((Token::Word(word), start, after)) => {
                let input = if let Some(name) = word.strip_prefix("-l") {
                    if name.is_empty() {
                        return Err(ScriptError::Name { at: at32(start) });
                    }
                    ScriptInput::Library(name)
                } else if word.starts_with('/') {
                    ScriptInput::Path(word)
                } else if !word.contains('/') && word != "." && word != ".." {
                    ScriptInput::Name(word)
                } else {
                    return Err(ScriptError::Name { at: at32(start) });
                };
                entries.try_push(Entry { input, as_needed }).map_err(|_| ScriptError::Alloc)?;
                at = after;
            }
        }
    }
}
