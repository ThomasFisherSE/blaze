//! A macro call of the project's own code whose expansion FAILED (no `macro_rules!` rule took
//! its input, `compile_error!`, a proc macro's error; D104's implicit `#[::std::main]` over a
//! root `fn main` no arm of `std::main` takes): an ERROR finding of the crate's names record at
//! the call, with the matcher's own reason (implicit-main-reason; rules 19 and 81). Before it,
//! `blaze check` said nothing: the call was noted and counted, never shown, and a `main` it
//! did not write was silence on `check` (only `run` failed, later, with "no `main`").
//!
//! The finding is placed item-relative (rule 71) like an unresolved path (names.rs
//! [`super::UNRESOLVED`]'s message form: file, item chain, edition, then the words), so a body
//! edit elsewhere moves no byte of it and the printer turns it into `file:line` only when it
//! prints. The range is the word the call is about inside its item: `main` for the implicit
//! call (its input is the whole item), else the macro's last path segment from the call's
//! place. The words are two pieces: the call (`the implicit `#[::std::main]` over `fn main``,
//! or `the call of `make``) and the reason, [`blaze_expand::Failed`]'s own words through
//! blaze-scope's note ("no rule of the macro's 1 matched; the closest, rule 1 of 1, expected ..
//! and found .. (token N of the call's input)").
//!
//! A dependency's failed calls are not the project's to fix and are not listed as findings.
//! They refuse the dependency's names instead ([`dependency_refusal`]): what such a call would
//! have written is missing, and not every missing item is one a name waits on (an impl is
//! found by its trait, never by a name), so a member read against those names was checked as
//! if the call wrote nothing. bevy_ecs's `variadics_please::all_tuples!` writes `impl Bundle`
//! for each tuple; while variadics_please's module did not self-compile, a member's
//! `world.spawn((A(1), B(2)))` was "`(A, B)` is not a `Component`", and the check said it was
//! complete.

use std::alloc::Global;

use blaze_scope::resolve::CrateNames;

use super::{Unresolved, find_word};

/// The rule of a macro call in the project's own code whose expansion failed. An error:
/// blaze-report's words, number 22, "macro-call-failed".
pub(crate) const FAILED_CALL: u16 = 22;

/// The findings of crate `c`'s failed and refused calls in its own files, sorted by (message,
/// range): one per call the solve stored refused, whatever refused it (its row in the names
/// record, blaze-scope names_record.rs `refused_row`, the one join of the two). A call whose
/// file or item is not found is placed at the crate (an empty file piece), never dropped.
///
/// Before 2026-11-17 only a call whose expansion RAN and failed was listed: a call refused
/// before or around its run (a proc macro's read the host could not answer, its module
/// absent, an expansion that does not read as items) said nothing, and what it would have
/// written was only "no `X` in `m`" further on (tempo: 28 "no `XApiServer`" behind
/// jsonrpsee's `#[rpc]`, whose `proc-macro-crate` read of `CARGO` was refused).
pub(super) fn findings<'n, 'b>(c: &CrateNames<'n>, bump: blaze_own::Bump<'b>) -> blaze_own::Vec<Unresolved, Global>
where
    'n: 'b,
{
    let mut own = blaze_own::Vec::new_in(Global);
    if !c.files.iter().any(|file| file.path.starts_with("/0/")) {
        return own;
    }
    let mut calls: blaze_own::AVec<'b, blaze_id::ItemKey> = blaze_own::AVec::new_in(bump.alloc());
    calls.extend(c.expansions.iter().filter(|(_, e)| e.refused().is_some()).map(|(call, _)| *call));
    calls.sort_unstable();
    for call in calls.iter() {
        let Some(row) = blaze_scope::names_record::refused_row(c, *call, bump) else { continue };
        let (path, implicit, failed) = (row.path, row.implicit, row.why);
        let at = c.tables.calls.get(call).map(|src| src.loc);
        let mut message = blaze_own::Vec::new_in(Global);
        let mut range = (0u32, 0u32);
        let file = at.and_then(|loc| c.files.get(loc.file as usize).map(|file| (loc, *file)));
        match file.and_then(|(loc, file)| Some((loc, file, crate::work::item_holding(&file.outline, loc.offset)?))) {
            Some((loc, file, item)) => {
                let text = file.text;
                let entry = item.range.of(text);
                let from = loc.offset.saturating_sub(item.range.start) as usize;
                let (word, search_from) = match implicit {
                    true => ("main", 0),
                    false => (path.rsplit("::").next().unwrap_or(path), from),
                };
                range = match find_word(entry, word, search_from) {
                    Some(start) => (start as u32, (start + word.len()) as u32),
                    None => (from as u32, from as u32),
                };
                message.extend_from_slice(file.path.trim_start_matches("/0/").as_bytes());
                message.push(0x1F);
                let chain = crate::work::item_chain(&file.outline, item, text);
                for shift in (0..16).rev() {
                    message.push(b"0123456789abcdef"[((chain >> (shift * 4)) & 0xF) as usize]);
                }
            }
            None => message.push(0x1F),
        }
        message.push(0x1F);
        message.push(b'0' + c.edition.byte());
        message.push(0x1F);
        let what = match (implicit, row.shape) {
            (true, _) => std::format!("the implicit `#[{path}]` over `fn main` (D104: a blaze-edition binary's root `fn main` is its input, the whole item)"),
            (false, blaze_surface::CallShape::FnLike) => std::format!("the call of `{path}`"),
            (false, shape) => std::format!("the {} call of `{path}`", shape.name()),
        };
        message.extend_from_slice(what.as_bytes());
        message.push(0x1F);
        message.extend_from_slice(std::format!("{failed}").as_bytes());
        own.push(Unresolved { at: range, message });
    }
    // The record holds them sorted by their words (rule 25).
    own.sort_unstable_by(|a, b| (&a.message[..], a.at).cmp(&(&b.message[..], b.at)));
    own
}

/// Why the names of DEPENDENCY `c` cannot be handed to its dependents: a call of its code that
/// the solve stored refused (its macro crate's module absent or not self-compiled, a read the
/// host refused, an expansion that failed), named by the macro's path, its file and line, and
/// the refusal's own words, with how many more there are. `None`: no call of `c` was refused.
/// The first is the least call key (rule 25), so the words are a function of the solve alone.
pub(super) fn dependency_refusal<'n, 'b>(c: &CrateNames<'n>, bump: blaze_own::Bump<'b>) -> Option<std::string::String>
where
    'n: 'b,
{
    let first = c.expansions.iter().filter(|(_, e)| e.refused().is_some()).map(|(call, _)| *call).min()?;
    let count = c.expansions.iter().filter(|(_, e)| e.refused().is_some()).count();
    let row = blaze_scope::names_record::refused_row(c, first, bump)?;
    let line = c.tables.calls.get(&first).and_then(|src| {
        let file = c.files.get(src.loc.file as usize)?;
        let before = file.text.get(..src.loc.offset as usize)?;
        Some(before.bytes().filter(|&b| b == b'\n').count() + 1)
    });
    let at = match line {
        Some(line) => std::format!("{}:{line}", row.file),
        None => std::format!("{} (its place is not known)", row.file),
    };
    let more = match count - 1 {
        0 => std::string::String::new(),
        n => std::format!(" (and {n} more refused macro calls)"),
    };
    Some(std::format!(
        "its names lack what a refused macro call would write, which its dependents need and cannot be checked without: the call of `{}` at {at} was refused: {}{more}",
        row.path, row.why
    ))
}
