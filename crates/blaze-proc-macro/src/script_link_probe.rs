//! A wasm build script's link probe (blaze-build-script probe_link.rs, the sans-IO core): a
//! `rustc` try-compile whose output is linked, which probe_ask answered
//! [`Verdict::Links`](blaze_build_script::probe_ask::Verdict::Links). The compile is decided from
//! the snippet; the link from the libraries of the machine the link would read, which the
//! build-script sandbox serves none of ([`NoLibraries`]). So a link that needs no library (a
//! program calling nothing and naming none) is answered, and any other is refused by name
//! ([`SpawnRefusal::LinkProbe`]), never answered as a failed link the script would read as "not
//! there" (rule 3).

use blaze_build_script::probe_ask::Compile;
use blaze_build_script::probe_link::{self, LinkFiles, Linked};
use blaze_ids::ContentId;
use blaze_own::{AString, AVec, Alloc};
use blaze_wasi::Stop;

use crate::script_sandbox::{Refusal, ScriptSandbox, SpawnRefusal};
use crate::spawn_route::{Decoded, child_env};

/// The words of a link that needs a library the sandbox does not serve.
pub const NO_LIBRARIES: &str = "the build-script sandbox serves no system library, so whether it links is not known";

/// The libraries the build-script sandbox serves: none. Every read is refused, naming that.
pub struct NoLibraries;

impl LinkFiles for NoLibraries {
    fn read<'a>(&mut self, _path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, u8>>, AString<'a>> {
        Err(AString::from_str_in(NO_LIBRARIES, alloc))
    }

    fn list<'a>(&mut self, _path: &str, alloc: Alloc<'a>) -> Result<Option<AVec<'a, AString<'a>>>, AString<'a>> {
        Err(AString::from_str_in(NO_LIBRARIES, alloc))
    }
}

impl ScriptSandbox {
    /// The link probe `compile` of `snippet` (its key `key`, asked for `target`, spawned as
    /// `spawned` with `args`) answered: the child's exit and outputs, or the script stopped by
    /// name.
    pub(crate) fn link_probe(&mut self, compile: &Compile<'_, '_>, key: ContentId, target: &str, snippet: &[u8], spawned: &Decoded, args: &[String]) -> Result<(i32, Vec<u8>, Vec<u8>), Stop> {
        let refuse = |why: String| Refusal::Spawn(SpawnRefusal::LinkProbe { key, args: args.to_vec(), why });
        // The C compiler rustc links with reads `LIBRARY_PATH` as more folders: not modeled.
        if child_env(&self.script.env, spawned).iter().any(|(name, _)| name == "LIBRARY_PATH") {
            return Err(self.refuse(refuse("its environment sets LIBRARY_PATH, a search path probe_link.rs does not model".to_owned())));
        }
        let frame = match blaze_mem::Frame::new(blaze_mem::Tag::Other) {
            Ok(frame) => frame,
            Err(error) => return Err(self.refuse(refuse(format!("no frame for the link's answer: {error}")))),
        };
        let erased = blaze_own::Erased::new(&frame);
        let alloc = erased.handle();
        let probe = match probe_link::calls_of(compile, snippet).and_then(|calls| probe_link::question(compile, &calls, alloc)) {
            Ok(probe) => probe,
            Err(open) => return Err(self.refuse(refuse(open.to_string()))),
        };
        match probe_link::link(&probe, target, &mut NoLibraries, alloc) {
            Ok(Linked::Yes) => Ok((0, Vec::new(), Vec::new())),
            Ok(Linked::No(failure)) => Ok((1, Vec::new(), failure.stderr(alloc).as_bytes().to_vec())),
            Err(unknown) => Err(self.refuse(refuse(unknown.to_string()))),
        }
    }
}
