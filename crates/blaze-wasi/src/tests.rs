use std::path::{Path, PathBuf};

use wasmtime::{Caller, Engine, Extern, FuncType, Linker, Module, Store};

use crate::{
    Embed, FUNCTIONS, Stop, System, W32, W64, Width, link,
    seed::{self, Call},
    surface::{self, PREVIEW1, Signature, Ty},
};

/// Store data that links every call and serves none: the names are what is checked.
struct Nothing;

impl Embed for Nothing {
    fn with<R>(
        _: &mut Caller<'_, Self>,
        _: impl FnOnce(&mut [u8], &mut dyn System) -> Result<R, Stop>,
    ) -> wasmtime::Result<R> {
        Err(wasmtime::Error::msg("no guest"))
    }
}

/// The names `define` puts in a linker, sorted, each checked to be under `module`.
fn defined(module: &str, define: fn(&mut Linker<Nothing>) -> wasmtime::Result<()>) -> Vec<String> {
    let engine = Engine::default();
    let mut l = Linker::new(&engine);
    define(&mut l).unwrap();
    let mut store = Store::new(&engine, Nothing);
    let mut names: Vec<String> = l
        .iter(&mut store)
        .map(|(defined_in, name, _)| {
            assert_eq!(defined_in, module, "`{name}` is defined under `{defined_in}`");
            name.to_owned()
        })
        .collect();
    names.sort();
    names
}

fn sorted(names: &[&str]) -> Vec<String> {
    let mut names: Vec<String> = names.iter().map(|name| (*name).to_owned()).collect();
    names.sort();
    names
}

/// `FUNCTIONS` is what an embedder checks a sandboxed guest's imports against: it is exactly
/// what `link` defines at each width. (`seed::Call::ALL` against `seed::link`, which needs the
/// `seed` feature, is blaze-seed-run's test.)
#[test]
fn each_list_of_calls_is_exactly_what_its_link_defines() {
    assert_eq!(defined(W32::MODULE, link::<W32, Nothing>), sorted(FUNCTIONS));
    assert_eq!(defined(W64::MODULE, link::<W64, Nothing>), sorted(FUNCTIONS));
}

/// A function type as words, to compare and to show.
fn shape(ty: &FuncType) -> String {
    let params: Vec<String> = ty.params().map(|it| it.to_string()).collect();
    let results: Vec<String> = ty.results().map(|it| it.to_string()).collect();
    format!("({}) -> ({})", params.join(", "), results.join(", "))
}

/// Each call `link` serves is defined at its type in [`PREVIEW1`], at each width.
#[test]
fn link_defines_each_call_at_its_preview1_type() {
    fn check<W: Width>() {
        let engine = Engine::default();
        let mut l = Linker::new(&engine);
        link::<W, Nothing>(&mut l).unwrap();
        let mut store = Store::new(&engine, Nothing);
        let defined: Vec<(String, Extern)> = l.iter(&mut store).map(|(_, name, it)| (name.to_owned(), it)).collect();
        for (name, it) in defined {
            let Extern::Func(func) = it else { panic!("`{name}` is not a function") };
            let name = name.as_str();
            let want = surface::preview1(name).unwrap_or_else(|| panic!("`{name}` is not preview 1"));
            assert_eq!(shape(&func.ty(&store)), shape(&want.func_type::<W>(&engine)), "`{}.{name}`", W::MODULE);
        }
    }
    check::<W32>();
    check::<W64>();
}

/// `Call::ALL` holds every variant once, each under its own name.
#[test]
fn every_seed_call_is_listed_once() {
    assert_eq!(Call::ALL.len(), core::mem::variant_count::<Call>());
    let mut names: Vec<&str> = Call::ALL.iter().map(|call| call.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), Call::ALL.len(), "{names:?}");
}

/// A host whose linker defines nothing of the surface: the importer module fails against it,
/// naming a call, so a host test that instantiates it is a real check (rule 23's control).
#[test]
fn the_whole_surface_module_is_valid_and_fails_an_empty_linker() {
    let engine = Engine::default();
    let module = Module::new(&engine, surface::importing_the_whole_surface()).expect("the module is valid wasm");
    assert_eq!(module.imports().len(), 2 * PREVIEW1.len() + Call::ALL.len());
    let linker: Linker<()> = Linker::new(&engine);
    let error = linker.instantiate_pre(&module).err().expect("nothing is defined");
    assert!(format!("{error:#}").contains("unknown import"), "{error:#}");
    // A refusal of one call, defined from the table, satisfies its import exactly.
    let mut linker: Linker<()> = Linker::new(&engine);
    for (name, sig) in PREVIEW1 {
        for (module, wide) in [(W32::MODULE, false), (W64::MODULE, true)] {
            if sig.answers_errno() {
                let defined = if wide {
                    surface::define_errno::<W64, ()>(&mut linker, module, name, sig, crate::Errno::PERM)
                } else {
                    surface::define_errno::<W32, ()>(&mut linker, module, name, sig, crate::Errno::PERM)
                };
                defined.unwrap();
            }
        }
    }
    for call in Call::ALL.into_iter().filter(|call| call.signature().answers_errno()) {
        surface::define_errno::<W64, ()>(&mut linker, seed::MODULE, call.name(), call.signature(), crate::Errno::PERM).unwrap();
    }
    let error = linker.instantiate_pre(&module).err().expect("proc_exit and four seed calls answer no errno");
    assert!(format!("{error:#}").contains("unknown import"), "{error:#}");
    assert!(surface::define_errno::<W64, ()>(&mut linker, seed::MODULE, "fiber_new", Call::FiberNew.signature(), crate::Errno::PERM).is_err(), "a call with no errno answer cannot be refused by one");
}

/// One import a wasm-side `extern` block declares.
#[derive(Debug)]
struct Declared {
    file: PathBuf,
    module: String,
    name: String,
    params: Vec<Ty>,
    results: Vec<Ty>,
}

/// The wasm type of a Rust type as a declaration of the surface writes it.
fn ty_of(file: &Path, rust: &str) -> Ty {
    let rust = rust.trim();
    if rust.starts_with('*') || rust.starts_with('&') || rust.contains("fn(") || rust.contains("fn (") {
        return Ty::Ptr;
    }
    match rust.rsplit("::").next().unwrap_or(rust) {
        "usize" | "isize" => Ty::Ptr,
        "u64" | "i64" => Ty::I64,
        "u32" | "i32" | "c_int" | "c_uint" | "u16" | "i16" | "u8" | "i8" | "bool" => Ty::I32,
        other => panic!("{}: an import declares the type `{other}`, which this test does not map to wasm: add it", file.display()),
    }
}

/// `text` from its first byte, an opening `open`, to the matching `close`, exclusive.
fn balanced(text: &str, open: char, close: char) -> &str {
    let mut depth = 0usize;
    for (at, c) in text.char_indices() {
        if c == open {
            depth += 1;
        } else if c == close {
            depth -= 1;
            if depth == 0 {
                return &text[1..at];
            }
        }
    }
    panic!("unbalanced `{open}`: {text:.80}")
}

/// `text` split at the commas outside any brackets.
fn top_level_commas(text: &str) -> Vec<&str> {
    let (mut parts, mut depth, mut from) = (Vec::new(), 0i32, 0);
    for (at, c) in text.char_indices() {
        match c {
            '(' | '<' | '[' => depth += 1,
            ')' | '>' | ']' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(&text[from..at]);
                from = at + 1;
            }
            _ => {}
        }
    }
    parts.push(&text[from..]);
    parts.into_iter().filter(|part| !part.trim().is_empty()).collect()
}

/// Every declaration of a module of the surface in `text`, the file `file`.
fn declarations(file: &Path, text: &str) -> Vec<Declared> {
    const MARK: &str = "wasm_import_module = \"";
    let modules = [W32::MODULE, W64::MODULE, seed::MODULE];
    let mut found = Vec::new();
    for (at, _) in text.match_indices(MARK) {
        let rest = &text[at + MARK.len()..];
        let module = &rest[..rest.find('"').expect("a closing quote")];
        if !modules.contains(&module) {
            continue;
        }
        let ext = rest.find("extern \"C\"").unwrap_or_else(|| panic!("{}: `{module}` marks no extern block", file.display()));
        assert!(!rest[..ext].contains(['{', ';']), "{}: `{module}` is not on the extern block after it", file.display());
        let block = &rest[ext..];
        let block = balanced(&block[block.find('{').expect("the block opens")..], '{', '}');
        let block: String = block.lines().map(|line| line.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
        for item in block.split(';').filter(|item| item.contains("fn ")) {
            let link_name = item
                .split("#[link_name = \"")
                .nth(1)
                .map(|it| it[..it.find('"').expect("a closing quote")].to_owned());
            let after = &item[item.find("fn ").expect("a fn") + 3..];
            let open = after.find('(').expect("its parameters");
            let name = link_name.unwrap_or_else(|| after[..open].trim().to_owned());
            let params_text = balanced(&after[open..], '(', ')');
            let params = top_level_commas(params_text)
                .into_iter()
                .map(|param| ty_of(file, &param[param.find(':').expect("a parameter's type") + 1..]))
                .collect();
            let tail = &after[open + params_text.len() + 2..];
            let results = match tail.split("->").nth(1).map(str::trim) {
                None | Some("!") | Some("()") => Vec::new(),
                Some(rust) => vec![ty_of(file, rust)],
            };
            found.push(Declared { file: file.to_owned(), module: module.to_owned(), name, params, results });
        }
    }
    found
}

/// Every `.rs` file under `dir`, past `target` and hidden folders.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display())) {
        let path = entry.expect("a folder entry").path();
        let name = path.file_name().and_then(|it| it.to_str()).unwrap_or("");
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                rust_files(&path, out);
            }
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
}

/// Every declaration of the surface on the wasm side (the wasip1 crate, library/wasi_rt,
/// blaze-mem, blaze-graph and anything else under library/ and crates/) is a call of the table
/// at the table's type, so a host that defines the table defines all a guest can import. The
/// files known to declare some each gave at least one, so the reading is checked too.
#[test]
fn every_wasm_side_declaration_of_the_surface_is_in_the_table() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    rust_files(&root.join("library"), &mut files);
    rust_files(&root.join("crates"), &mut files);
    let mut all = Vec::new();
    for file in &files {
        let Ok(text) = std::fs::read_to_string(file) else { continue };
        if text.contains("wasm_import_module") {
            all.extend(declarations(file, &text));
        }
    }
    for known in ["library/vendor/wasip1-1.0.0/src/lib_generated.rs", "library/wasi_rt/src/rt/seed.rs", "crates/blaze-mem/src/os.rs", "crates/blaze-graph/src/sched/stack/wasm.rs"] {
        assert!(all.iter().any(|it| it.file.ends_with(known)), "no declaration read from {known}");
    }
    let mut wrong = Vec::new();
    for it in &all {
        let want: Option<Signature> = if it.module == seed::MODULE {
            Call::ALL.into_iter().find(|call| call.name() == it.name).map(Call::signature)
        } else {
            surface::preview1(&it.name)
        };
        match want {
            Some(sig) if sig.params == it.params.as_slice() && sig.results == it.results.as_slice() => {}
            Some(sig) => wrong.push(format!("{}: `{}.{}` is {:?} -> {:?}, the table says {:?} -> {:?}", it.file.display(), it.module, it.name, it.params, it.results, sig.params, sig.results)),
            None => wrong.push(format!("{}: `{}.{}` is not in the table (blaze-wasi surface.rs / seed.rs)", it.file.display(), it.module, it.name)),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(all.len() >= PREVIEW1.len() + 16, "read only {} declarations", all.len());
}
