//! ELF64 little-endian shared libraries (`ET_DYN`), read for what a static linker takes from one
//! named on a link line: its `DT_SONAME` (what the output's `DT_NEEDED` carries), the libraries
//! it needs (`DT_NEEDED`), and the names a reference of the output binds to.
//!
//! The rules are the gABI's ("Dynamic Section", "Symbol Table") and lld's reading of a shared
//! object (`SharedFile::parse`, lld/ELF/InputFiles.cpp), with the GNU symbol versions of the LSB
//! ("Symbol Versioning"):
//!
//! - the names come from the `SHT_DYNSYM` section and the string table its `sh_link` names; the
//!   dynamic entries from the `SHT_DYNAMIC` section and its `sh_link` string table (a linker
//!   reads the section headers of a shared object, not its program headers);
//! - a name is defined when its symbol's `st_shndx` is not `SHN_UNDEF`, its binding is
//!   `STB_GLOBAL`, `STB_WEAK` or `STB_GNU_UNIQUE`, its type is not `STT_SECTION` or `STT_FILE`,
//!   and its visibility is not `STV_HIDDEN` or `STV_INTERNAL`;
//! - with a `.gnu.version` table (`SHT_GNU_versym`, one half-word per dynamic symbol), a symbol
//!   whose entry is `VER_NDX_LOCAL` (0) is local, and one with `VERSYM_HIDDEN` (bit 15) set is a
//!   non-default version (`memcpy@GLIBC_2.2.5`): a plain reference never binds to either, so
//!   neither is defined here.
//!
//! The machine (`e_machine`) is returned, not checked: a linker skips a library built for
//! another machine and searches on ("skipping incompatible"), so the caller holds it to the
//! target's ([`machine_of_arch`]). Sans-IO: bytes in, names borrowed from them out.

use blaze_own::{AVec, Alloc, Vec};

use crate::elf::{
    ELFCLASS64, ELFDATA2LSB, EV_CURRENT, MAGIC_BYTES, SHDR_LEN, SHN_UNDEF, SHT_DYNAMIC, SHT_DYNSYM, SHT_STRTAB, STB_GLOBAL, STB_WEAK, STT_SECTION, STV_HIDDEN, STV_INTERNAL, Shdr,
    contents, shdr_at,
};
use crate::object::{ReadError, at32, fits, index, name_at, offset, push, slice, u8_at, u16_at, u32_at, u64_at};

/// `ET_DYN`.
const ET_DYN: u16 = 3;
/// `SHT_GNU_versym`.
const SHT_GNU_VERSYM: u32 = 0x6fff_ffff;
/// `STB_GNU_UNIQUE`.
const STB_GNU_UNIQUE: u8 = 10;
/// `STT_FILE`.
const STT_FILE: u8 = 4;
/// `DT_NULL`, `DT_NEEDED`, `DT_SONAME`.
const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_SONAME: u64 = 14;
/// `sizeof(Elf64_Dyn)`.
const DYN_LEN: usize = 16;
/// `VER_NDX_LOCAL`, and `VERSYM_HIDDEN`, the bit of a non-default version.
const VER_NDX_LOCAL: u16 = 0;
const VERSYM_HIDDEN: u16 = 0x8000;

/// `EM_X86_64`.
pub const EM_X86_64: u16 = 62;
/// `EM_AARCH64`.
pub const EM_AARCH64: u16 = 183;

/// The `e_machine` of a target triple's architecture (its first component), for the machines
/// blaze targets; `None` for any other.
pub fn machine_of_arch(arch: &str) -> Option<u16> {
    match arch {
        "x86_64" => Some(EM_X86_64),
        "aarch64" | "arm64" => Some(EM_AARCH64),
        _ => None,
    }
}

/// What a link takes from a shared library.
pub struct SharedLibrary<'a> {
    /// `e_machine`.
    pub machine: u16,
    /// `DT_SONAME`, when it has one.
    pub soname: Option<&'a [u8]>,
    /// Each `DT_NEEDED`, in order.
    pub needed: AVec<'a, &'a [u8]>,
    /// The names a plain reference binds to (module docs), sorted, each once.
    pub defined: AVec<'a, &'a [u8]>,
}

impl SharedLibrary<'_> {
    /// Whether a plain reference to `name` binds to this library.
    pub fn defines(&self, name: &[u8]) -> bool {
        self.defined.binary_search(&name).is_ok()
    }
}

/// Whether `bytes` start as an ELF file (of any class or type).
pub fn is_elf(bytes: &[u8]) -> bool {
    bytes.get(0..4) == Some(&MAGIC_BYTES[..])
}

/// Reads one ELF64 little-endian shared library in place. A file that is not one (another
/// class, encoding or type) is refused naming the field; a broken table is refused naming it.
pub fn read<'a>(bytes: &'a [u8], alloc: Alloc<'a>) -> Result<SharedLibrary<'a>, ReadError> {
    fits(bytes)?;
    if !is_elf(bytes) {
        return Err(ReadError::Malformed { what: "not an ELF file (no \\x7fELF magic)", at: 0 });
    }
    let class = u8_at(bytes, 4)?;
    if class != ELFCLASS64 {
        return Err(ReadError::Unsupported { what: "elf class (ELFCLASS64 only)", value: u32::from(class), at: 4 });
    }
    let data = u8_at(bytes, 5)?;
    if data != ELFDATA2LSB {
        return Err(ReadError::Unsupported { what: "elf data encoding (ELFDATA2LSB only)", value: u32::from(data), at: 5 });
    }
    let version = u8_at(bytes, 6)?;
    if version != EV_CURRENT {
        return Err(ReadError::Unsupported { what: "elf ident version (EV_CURRENT only)", value: u32::from(version), at: 6 });
    }
    let e_type = u16_at(bytes, 16)?;
    if e_type != ET_DYN {
        return Err(ReadError::Unsupported { what: "elf type (ET_DYN only: a shared library)", value: u32::from(e_type), at: 16 });
    }
    let machine = u16_at(bytes, 18)?;
    let shoff = index(u64_at(bytes, 40)?, 40)?;
    let shentsize = u16_at(bytes, 58)?;
    let e_shnum = u16_at(bytes, 60)?;
    if shoff == 0 {
        return Err(ReadError::Malformed { what: "a shared library without section headers (e_shoff 0)", at: 40 });
    }
    if usize::from(shentsize) != SHDR_LEN {
        return Err(ReadError::Malformed { what: "e_shentsize is not sizeof(Elf64_Shdr)", at: 58 });
    }
    let first = shdr_at(bytes, shoff)?;
    let shnum = if e_shnum == 0 { index(first.size, shoff + 32)? } else { usize::from(e_shnum) };
    slice(bytes, shoff, offset(0, shnum, SHDR_LEN, 60)?)?;
    let mut headers: AVec<'a, Shdr> = Vec::try_with_capacity_in(shnum, alloc).map_err(|_| ReadError::Alloc)?;
    for n in 0..shnum {
        push(&mut headers, shdr_at(bytes, shoff + n * SHDR_LEN)?)?;
    }
    let one = |kind: u32, what: &'static str| -> Result<Option<(usize, Shdr)>, ReadError> {
        let mut found = None;
        for (n, h) in headers.iter().enumerate() {
            if h.kind == kind {
                if found.is_some() {
                    return Err(ReadError::Malformed { what, at: at32(h.at) });
                }
                found = Some((n, *h));
            }
        }
        Ok(found)
    };
    let strings_of = |h: &Shdr, what: &'static str| -> Result<&'a [u8], ReadError> {
        let linked = headers.get(h.link as usize).ok_or(ReadError::Malformed { what, at: at32(h.at + 40) })?;
        if linked.kind != SHT_STRTAB {
            return Err(ReadError::Malformed { what, at: at32(h.at + 40) });
        }
        contents(bytes, linked)
    };

    let mut soname = None;
    let mut needed: AVec<'a, &'a [u8]> = Vec::new_in(alloc);
    if let Some((_, h)) = one(SHT_DYNAMIC, "a second SHT_DYNAMIC section")? {
        let strings = strings_of(&h, "SHT_DYNAMIC's sh_link is not a string table")?;
        let entries = contents(bytes, &h)?;
        if entries.len() % DYN_LEN != 0 {
            return Err(ReadError::Malformed { what: "SHT_DYNAMIC's size is not a multiple of sizeof(Elf64_Dyn)", at: at32(h.at + 32) });
        }
        let base = index(h.offset, h.at + 24)?;
        for n in 0..entries.len() / DYN_LEN {
            let at = base + n * DYN_LEN;
            let (tag, value) = (u64_at(bytes, at)?, u64_at(bytes, at + 8)?);
            let name = || -> Result<&'a [u8], ReadError> {
                let strx = u32::try_from(value).map_err(|_| ReadError::Malformed { what: "a dynamic entry's string offset is past 4 GiB", at: at32(at + 8) })?;
                name_at(strings, strx, at + 8)
            };
            match tag {
                DT_NULL => break,
                DT_NEEDED => push(&mut needed, name()?)?,
                DT_SONAME => {
                    if soname.replace(name()?).is_some() {
                        return Err(ReadError::Malformed { what: "a second DT_SONAME", at: at32(at) });
                    }
                }
                _ => {}
            }
        }
    }

    let mut defined: AVec<'a, &'a [u8]> = Vec::new_in(alloc);
    if let Some((table, h)) = one(SHT_DYNSYM, "a second SHT_DYNSYM section")? {
        let strings = strings_of(&h, "SHT_DYNSYM's sh_link is not a string table")?;
        let entries = contents(bytes, &h)?;
        if entries.len() % crate::elf::SYM_LEN != 0 {
            return Err(ReadError::Malformed { what: "SHT_DYNSYM's size is not a multiple of sizeof(Elf64_Sym)", at: at32(h.at + 32) });
        }
        let count = entries.len() / crate::elf::SYM_LEN;
        let versions = match one(SHT_GNU_VERSYM, "a second SHT_GNU_versym section")? {
            Some((_, v)) if v.link as usize != table => return Err(ReadError::Malformed { what: "SHT_GNU_versym's sh_link is not the SHT_DYNSYM section", at: at32(v.at + 40) }),
            Some((_, v)) => {
                let words = contents(bytes, &v)?;
                if words.len() != count * 2 {
                    return Err(ReadError::Malformed { what: "SHT_GNU_versym does not hold one half-word per dynamic symbol", at: at32(v.at + 32) });
                }
                Some(words)
            }
            None => None,
        };
        let base = index(h.offset, h.at + 24)?;
        // Symbol 0 is the null symbol; the locals come first (`sh_info` is one past the last).
        for n in 1..count {
            let at = base + n * crate::elf::SYM_LEN;
            let info = u8_at(bytes, at + 4)?;
            let (bind, kind, visibility) = (info >> 4, info & 0xf, u8_at(bytes, at + 5)? & 0x3);
            let shndx = u16_at(bytes, at + 6)?;
            if shndx == SHN_UNDEF || !matches!(bind, STB_GLOBAL | STB_WEAK | STB_GNU_UNIQUE) || matches!(kind, STT_SECTION | STT_FILE) || matches!(visibility, STV_HIDDEN | STV_INTERNAL) {
                continue;
            }
            if let Some(words) = versions {
                let version = u16::from_le_bytes([words[2 * n], words[2 * n + 1]]);
                if version == VER_NDX_LOCAL || version & VERSYM_HIDDEN != 0 {
                    continue;
                }
            }
            let name = name_at(strings, u32_at(bytes, at)?, at)?;
            if !name.is_empty() {
                push(&mut defined, name)?;
            }
        }
    }
    defined.sort_unstable();
    defined.dedup();
    Ok(SharedLibrary { machine, soname, needed, defined })
}
