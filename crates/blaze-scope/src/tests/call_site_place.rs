//! A proc macro's call site is placed where the call is written (blaze-expand
//! `ExpandCx::written`, `ProcCall::written`), in a module's text and in a body's: rustc answers
//! `Span::call_site().line()` and `.column()` there (bevy_scene_macros 0.20.1's `bsn!`, written
//! as a function's tail expression, asks both). A body's statement calls are lowered from its
//! block module, a text rendered from the body's slices (crate::blocks); the call is placed back
//! through those slices ([`crate::task::CopiedFrom`]), never at the body's own place.
//!
//! An expansion whose run asked its line reads its file's bytes (`ExpandCx::read_written_file`,
//! a data read of the file), so an edit above the call asks it again; one that asked nothing of
//! its place reads no file's bytes.

use std::string::String;
use std::sync::Mutex;
use std::vec::Vec;

use blaze_expand::{CALL_LINE, HostAsk, HostError, HostWhy, MacroDefinition, ProcCall, ProcKind, Produced, ReadAnswer, ReadKind, Reads, lex};
use blaze_id::{ContentId, CrateItemKey};
use blaze_own::{AVec, Alloc};
use blaze_surface::Edition;
use blaze_unit_graph::{Implicit, Prelude, StdIs};

use super::entry::input;
use crate::graph::Sysroot;
use crate::resolve::{SourceTexts, resolve_crates};
use crate::task::Serial;

const MACROS: &str = "#![no_core]
#[proc_macro]
pub fn here(input: TokenStream) -> TokenStream { input }
#[proc_macro]
pub fn plain(input: TokenStream) -> TokenStream { input }
";

/// Three calls of `here`: at module level, as a function's tail expression, and in the body of
/// a function declared in another's body (a block module of a block module). `quiet.rs` calls
/// only `plain`, which asks nothing of its place.
const USER: &str = "#![no_core]
mod quiet;
here::here!();
pub const fn at_fn() -> u8 {
    here::here!()
}
pub fn outer() { fn inner() -> u8 { here::here!() } }
";

const QUIET: &str = "here::plain!();
";

const RUNNER: CrateItemKey = CrateItemKey(ContentId([12; 32]));

/// The sources; the place each run of `here` was given (its offset in the calling file's text,
/// or `None` when the call was not placed); and each file read as data, `(from, path)`.
struct Placing {
    seen: Mutex<Vec<Option<usize>>>,
    data: Mutex<Vec<(String, String)>>,
}

impl SourceTexts<'static> for Placing {
    fn read(&self, krate: usize, path: &str) -> Option<&'static str> {
        match (krate, path) {
            (0, "/user/lib.rs") => Some(USER),
            (0, "/user/quiet.rs") => Some(QUIET),
            (1, "/here/lib.rs") => Some(MACROS),
            _ => None,
        }
    }

    fn read_data(&self, krate: usize, from: &str, path: &str) -> Option<&'static [u8]> {
        self.data.lock().unwrap_or_else(|e| e.into_inner()).push((String::from(from), String::from(path)));
        self.read(krate, path).map(str::as_bytes)
    }

    fn proc_macro_key(&self, krate: usize) -> Option<CrateItemKey> {
        (krate == 1).then_some(RUNNER)
    }

    fn run_proc_macro<'b>(&self, _: usize, def: &MacroDefinition<'_>, call: ProcCall<'_>, alloc: Alloc<'b>) -> Result<Produced<'b>, HostError> {
        let refused = HostError { ask: HostAsk::ProcMacro, why: HostWhy::Refused };
        let mut reads = Reads::new_in(alloc);
        match (call.kind, def.proc_name()) {
            (ProcKind::FnLike, Some("here")) => {
                // Placed in the user's file: the text is that file's own.
                let at = call.written.ok().map(|w| {
                    assert!(core::ptr::eq(w.text, USER), "placed in the calling file's text");
                    w.at as usize
                });
                self.seen.lock().unwrap_or_else(|e| e.into_inner()).push(at);
                // As the server records `Span::call_site().line()`.
                let line = call.written.ok().and_then(|w| w.line()).ok_or(refused)?;
                reads.push(ReadKind::ProcMacro, CALL_LINE, ReadAnswer::Number(line)).map_err(|_| refused)?;
            }
            (ProcKind::FnLike, Some("plain")) => {}
            _ => return Err(refused),
        }
        let tokens = lex("", Edition::E2021, alloc).map_err(|_| refused)?;
        Ok(Produced { tokens, origins: AVec::new_in(alloc), reads, diagnostics: AVec::new_in(alloc), text: AVec::new_in(alloc) })
    }
}

/// Rule: each call of `here` is placed at its own path in the file, in a module's text, in a
/// function's body and in a body inside a body, and each of its expansions reads the calling
/// file's bytes; `plain`'s reads no file's bytes. So a proc macro asking the call site's line
/// is answered as rustc answers it, and asked again when the file moves.
///
/// Expected: "1 passed, 0 failed". With the body's block module made without its copy map
/// (resolve.rs `make_blocks`: `copied: None`) the two body calls are unplaced (`None`), as
/// blaze answered before: "asked span_file of the call site: the call is written by an
/// expansion". With blaze-expand's `proc_macro` not asking `read_written_file`, no data read is
/// made, and an edit above a call left its stale line standing (the crate's names read only the
/// file's items, which a blank line does not move).
#[test]
fn a_proc_macro_call_is_placed_where_it_is_written_in_a_module_and_in_bodies() {
    let bump = super::SyncFrame::leaked();
    let macros = input("here", "/here/lib.rs", &[]);
    let implicit = Implicit { std: StdIs::Rust, prelude: Prelude::Rust(edition::Edition::Edition2021), proc_macro: true, entry: false };
    let crates = [input("user", "/user/lib.rs", &[("here", 1)]), crate::resolve::CrateInput { implicit, ..macros }];
    let sources = Placing { seen: Mutex::new(Vec::new()), data: Mutex::new(Vec::new()) };
    resolve_crates(&crates, Sysroot::default(), &sources, &Serial, bump).unwrap_or_else(|e| panic!("resolve_crates: {e}"));
    let mut seen = sources.seen.into_inner().unwrap_or_else(|e| e.into_inner());
    seen.sort();
    seen.dedup();
    let written: Vec<Option<usize>> = USER.match_indices("here::here!").map(|(at, _)| Some(at)).collect();
    assert_eq!(seen, written, "each call's place in /user/lib.rs (the calls are at {written:?})");
    let mut data = sources.data.into_inner().unwrap_or_else(|e| e.into_inner());
    data.sort();
    data.dedup();
    let own = String::from("/user/lib.rs");
    assert_eq!(data, [(own.clone(), own)], "the asking calls' file read as bytes, and no other file");
}
