//! `BLAZE_SANDBOX=off:ld` (blaze-build-script `sandbox_off`): a build script's link probe
//! (blaze-build-script probe_link.rs, a `rustc` try-compile linked against `-l<name>`) decided
//! from this machine's library folders ([`HostLibraries`]), in place of the sandbox's, which
//! serve none (script_link_probe.rs `NoLibraries`). OUTSIDE THE SANDBOX BY THE USER'S CHOICE: the
//! verdict says what this machine's libraries define, so its record describes this machine; the
//! read's subject is the whole probe (probe_link.rs `subject` under
//! [`sandbox_off::HOST_LD_HEAD`]) with the reply's digest, decided again by every later command
//! ([`reply_now`]), so a library installed, removed or upgraded reruns the script.
//!
//! The one decision of the reply ([`reply`]) is taken by the sandbox's spawn and by the lookup
//! alike. Plain `std::fs`: these are this machine's own files, read where the user chose it.

use blaze_build_script::probe_link::{self, LinkFiles, LinkProbe, Linked};
use blaze_build_script::sandbox_off;
use blaze_own::{AString, AVec, Alloc, String, Vec};

/// The most bytes one library file read may hold (rule 18): past it the link is not decided.
pub const MOST_BYTES: u64 = 1 << 30;

/// The most names one library folder's listing may hold (rule 18).
pub const MOST_NAMES: usize = 1 << 16;

/// This machine's files, as a linker on it reads them.
pub struct HostLibraries;

impl LinkFiles for HostLibraries {
    fn read<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, AString<'a>> {
        let said = |what: core::fmt::Arguments<'_>| -> AString<'a> { blaze_own::format_in!(alloc.clone(), "{path} (BLAZE_SANDBOX=off:ld): {what}") };
        let meta = match std::fs::metadata(path) {
            Ok(meta) => meta,
            Err(error) if matches!(error.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => return Ok(None),
            Err(error) => return Err(said(format_args!("{error}"))),
        };
        // A folder where a library is looked for is no library: the search goes on, as ld's.
        if meta.is_dir() {
            return Ok(None);
        }
        if meta.len() > MOST_BYTES {
            return Err(said(format_args!("{} bytes, more than the {MOST_BYTES} a link probe reads", meta.len())));
        }
        let bytes = std::fs::read(path).map_err(|error| said(format_args!("{error}")))?;
        let mut out = Vec::with_capacity_in(bytes.len(), alloc);
        out.extend_from_slice(&bytes);
        Ok(Some(out))
    }

    fn list<'a>(&mut self, path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, AString<'a>>>, AString<'a>> {
        let said = |what: core::fmt::Arguments<'_>| -> AString<'a> { blaze_own::format_in!(alloc.clone(), "{path} (BLAZE_SANDBOX=off:ld): {what}") };
        let entries = match std::fs::read_dir(path) {
            Ok(entries) => entries,
            Err(error) if matches!(error.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory) => return Ok(None),
            Err(error) => return Err(said(format_args!("{error}"))),
        };
        let mut names: AVec<'a, AString<'a>> = Vec::new_in(alloc.clone());
        for entry in entries {
            let entry = entry.map_err(|error| said(format_args!("{error}")))?;
            if names.len() == MOST_NAMES {
                return Err(said(format_args!("more than {MOST_NAMES} names")));
            }
            let Ok(name) = entry.file_name().into_string() else { return Err(said(format_args!("a name that is not UTF-8"))) };
            names.push(String::from_str_in(&name, alloc.clone()));
        }
        names.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        Ok(Some(names))
    }
}

/// The child's reply to the link of `probe` for `target` over `files`: exit 0 and nothing
/// printed when it links, exit 1 and the linker's words when it does not (probe_link.rs
/// `Failure::stderr`); `Err` when the link is not decided, the words naming why.
pub fn reply<'a>(probe: &LinkProbe<'a, '_>, target: &str, files: &mut dyn LinkFiles, alloc: Alloc<'a>) -> Result<(i32, std::vec::Vec<u8>, std::vec::Vec<u8>), std::string::String> {
    match probe_link::link(probe, target, files, alloc.clone()) {
        Ok(Linked::Yes) => Ok((0, std::vec::Vec::new(), std::vec::Vec::new())),
        Ok(Linked::No(failure)) => Ok((1, std::vec::Vec::new(), failure.stderr(alloc).as_bytes().to_vec())),
        Err(unknown) => Err(unknown.to_string()),
    }
}

/// A host link probe's read (`subject`, [`sandbox_off::HOST_LD_HEAD`]'s) decided again now on
/// this machine: its reply, `None` when the subject is not one or the link is not decided now.
pub fn reply_now(subject: &str, alloc: Alloc<'_>) -> Option<(i32, std::vec::Vec<u8>, std::vec::Vec<u8>)> {
    let (target, probe) = probe_link::parse_subject(sandbox_off::HOST_LD_HEAD, subject, alloc.clone())?;
    reply(&probe, target, &mut HostLibraries, alloc).ok()
}
