//! A dependency's proc macro whose `#[proc_macro_derive]` a call of another crate's macro
//! writes (encase_derive 0.12: `encase_derive_impl::implement!(..);` is its whole root;
//! synstructure's `decl_derive!` the same).
//!
//! units.rs lists a dependency's proc macro without its own dependencies: its macros come from
//! its module ([`SourceTexts::proc_exports`], the module record's `macros` list, made once the
//! crate's calls were expanded with its dependencies). Its text alone cannot declare such a
//! derive here: the call's macro is in a crate this world does not hold. With the module's
//! list the root declares it in the macro namespace, beside the trait of the same name a
//! library re-exports it with (the Reference, "Procedural Macros": a derive is bound in the
//! macro namespace; "Names": a trait and a derive of one name are in different namespaces).

use blaze_expand::{HostAsk, HostError, HostWhy, MacroDefinition, ProcCall, Produced, Reads, lex};
use blaze_id::{ContentId, CrateItemKey};
use blaze_own::{AVec, Alloc};
use blaze_surface::{Edition, Namespace, PathKind, ProcKind};
use blaze_unit_graph::{Implicit, Prelude, StdIs};

use super::entry::input;
use crate::graph::Sysroot;
use crate::names::Written;
use crate::resolve::{CrateInput, CrateNames, ProcExport, SourceTexts, resolve_crates};
use crate::task::Serial;

/// encase_derive's root, reduced: a call of a macro of a crate it is not given here.
const DERIVE: &str = "#![no_core]
impl_crate::implement!(::lib);
";

/// encase's root, reduced: the derive re-exported beside the trait of its name.
const LIB: &str = "#![no_core]
pub use derive::Shape;
pub trait Shape {}
";

/// A user naming both, as `use encase::ShaderType; #[derive(ShaderType)]` does.
const USER: &str = "#![no_core]
use lib::Shape;
#[derive(Shape)]
pub struct Params {}
pub fn bound<T: Shape>() {}
";

const DERIVE_AT: usize = 2;
const RUNNER: CrateItemKey = CrateItemKey(ContentId([7; 32]));

/// What the derive crate's module lists: the derive and its helper.
static LISTED: [ProcExport<'static>; 1] = [ProcExport { kind: ProcKind::Derive, name: "Shape", helpers: "shader" }];

/// The texts, and the module's list when `module` (a runner whose store holds the module).
struct Files {
    module: bool,
}

impl SourceTexts<'static> for Files {
    fn read(&self, krate: usize, path: &str) -> Option<&'static str> {
        let files: &[(&str, &str)] = match krate {
            0 => &[("/user/lib.rs", USER)],
            1 => &[("/lib/lib.rs", LIB)],
            DERIVE_AT => &[("/derive/lib.rs", DERIVE)],
            _ => &[],
        };
        files.iter().find(|(p, _)| *p == path).map(|(_, t)| *t)
    }

    fn proc_macro_key(&self, krate: usize) -> Option<CrateItemKey> {
        (krate == DERIVE_AT).then_some(RUNNER)
    }

    fn proc_exports(&self, krate: usize) -> Option<&'static [ProcExport<'static>]> {
        (self.module && krate == DERIVE_AT).then_some(&LISTED[..])
    }

    /// The derive writes nothing (an impl of it is not what this test is of).
    fn run_proc_macro<'b>(&self, _: usize, def: &MacroDefinition<'_>, call: ProcCall<'_>, alloc: Alloc<'b>) -> Result<Produced<'b>, HostError> {
        let refused = HostError { ask: HostAsk::ProcMacro, why: HostWhy::Refused };
        if (call.kind, def.proc_name()) != (ProcKind::Derive, Some("Shape")) {
            return Err(refused);
        }
        let tokens = lex("", Edition::E2021, alloc).map_err(|_| refused)?;
        Ok(Produced { tokens, origins: AVec::new_in(alloc), reads: Reads::new_in(alloc), diagnostics: AVec::new_in(alloc), text: AVec::new_in(alloc) })
    }
}

static WITH_MODULE: Files = Files { module: true };
static TEXT_ONLY: Files = Files { module: false };

fn errors(names: &CrateNames<'_>) -> std::vec::Vec<std::string::String> {
    let mut out: std::vec::Vec<_> = names.done.values().flat_map(|d| d.scope.errors.iter()).map(|e| std::format!("{e:?}")).collect();
    out.sort();
    out
}

/// Rule: with its module's list, the derive crate's root binds `Shape` in the macro namespace
/// though its text's call cannot expand (`impl_crate` is not in its world), so `lib::Shape`
/// re-exports both the trait (types) and the derive (macros), and the user's `#[derive(Shape)]`
/// and `T: Shape` resolve with no error in the user's or the library's scopes.
/// CONTROL (the cause removed, rule 23): with no list the text is read, nothing declares the
/// derive, and the user's macro-namespace `Shape` is not found while its trait still is: what
/// `blaze check` reported for every such crate (`no ShaderType in this scope`) while its names
/// job answered no list.
#[test]
fn a_dependency_proc_macro_declares_the_macros_its_module_lists() {
    let bump = super::SyncFrame::leaked();
    let procm = Implicit { std: StdIs::Rust, prelude: Prelude::Rust(edition::Edition::Edition2021), proc_macro: true, entry: false };
    let crates = [
        input("user", "/user/lib.rs", &[("lib", 1)]),
        input("lib", "/lib/lib.rs", &[("derive", DERIVE_AT)]),
        CrateInput { implicit: procm, ..input("derive", "/derive/lib.rs", &[]) },
    ];
    for module in [true, false] {
        let files = if module { &WITH_MODULE } else { &TEXT_ONLY };
        let names = resolve_crates(&crates, Sysroot::default(), files, &Serial, bump).unwrap_or_else(|e| panic!("resolve_crates: {e}"));
        let at = |ns: Namespace| names.item_at(names.root(0), ns, Written { kind: PathKind::Plain, segments: &["Shape"] }, bump.alloc());
        let trait_ = at(Namespace::Types).unwrap_or_else(|e| panic!("module {module}: the user's `Shape` trait: {e}"));
        assert_eq!(trait_.krate, 1, "module {module}: the trait is the library's");
        let derive = at(Namespace::Macros);
        if module {
            let derive = derive.unwrap_or_else(|e| panic!("the user's `Shape` derive, from the module's list: {e}"));
            assert_eq!(derive.krate, DERIVE_AT, "the derive is the proc-macro crate's");
            for krate in 0..2 {
                assert_eq!(errors(names.krate(krate)), std::vec::Vec::<std::string::String>::new(), "crate {krate}: no scope error");
            }
        } else {
            assert!(derive.is_err(), "control: from the text alone no derive is declared: {derive:?}");
        }
    }
}
