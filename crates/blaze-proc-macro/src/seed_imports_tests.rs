//! The seed's calls (`blaze_seed`, library/wasi_rt's way to std's `fs` on 64-bit guests) and
//! the rest of the import surface (blaze-wasi `surface`), in the proc-macro and build-script
//! hosts: every call defined, so a module loads whatever of it it links, and each refused one
//! failing at the call as the sandbox says.

use super::*;
use crate::script::ScriptRuntime;

/// Reduced from logos-derive 0.16.1 (2026-12-02: "the proc-macro module of logos-derive 0.16.1
/// does not load: unknown import: `blaze_seed::create_dir` has not been defined"): a module
/// importing the whole surface (all of preview 1 at both widths, every seed call) loads in
/// the proc-macro host. blaze-wasi's own test checks the same module fails against a linker
/// that defines nothing, naming the import.
#[test]
fn the_proc_macro_host_defines_the_whole_import_surface() {
    let wasm = blaze_wasi::surface::importing_the_whole_surface();
    let runtime = Runtime::new(blaze_own::testing::heap()).expect("the runtime");
    let loaded = runtime.load(&module_in(&folder("surface"), &wasm, 0)).map(drop).map_err(|e| e.to_string());
    assert_eq!(loaded, Ok(()));
}

/// The same in the build-script host, which left out the seed's `pread`, `pwrite`,
/// `decommit`, `abi_version` and fibers and 14 calls of preview 1 (`fd_pread`, `path_symlink`,
/// the sockets, ...): a script whose std linked one did not load.
#[test]
fn the_build_script_host_defines_the_whole_import_surface() {
    let wasm = blaze_wasi::surface::importing_the_whole_surface();
    let runtime = ScriptRuntime::new(&folder("surface-scripts")).unwrap_or_else(|e| panic!("the script runtime: {e}"));
    let loaded = runtime.load("surface 0.0.0", &wasm).map(drop).map_err(|e| e.to_string());
    assert_eq!(loaded, Ok(()));
}

/// What one call of the first macro of a module made of `body` and the imports `extra` gives:
/// its load's error, or its call's.
fn expand_with(name: &str, body: &[u8], extra: &[(&str, &str, u8)]) -> Result<(), String> {
    let runtime = Runtime::new(blaze_own::testing::heap()).expect("the runtime");
    let module = module_in(&folder(name), wasm_importing_typed(body, extra), 1);
    let loaded = runtime.load(&module).map_err(|e| format!("load: {e}"))?;
    let alloc = blaze_own::testing::heap().alloc();
    let input = lex("struct A;", EDITION, alloc).expect("the input lexes");
    let call = ProcCall { kind: ProcKind::FnLike, input: &input, attr_args: None, file: Ok(CALL_FILE_SHOWN) };
    runtime
        .expand(&loaded, &module.macros[0], &call, EDITION, package(&folder(&format!("{name}-pkg")), &[]), Limits::STANDARD, alloc)
        .map(drop)
        .map_err(|e| format!("call: {e}"))
}

/// `create_dir(64, 13)` (`package/a.txt`), trapping unless it answered `errno`.
fn create_dir_answers(errno: i64) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(op::i64(64));
    body.extend(op::i64(13));
    body.extend(op::call(FIRST_EXTRA));
    body.extend(op::i32(errno));
    body.push(op::NE);
    body.extend(op::IF);
    body.push(op::UNREACHABLE);
    body.push(op::END);
    body
}

/// std's `fs::create_dir` in a proc macro: linked and never called, the module loads and
/// expands; called, it answers `EPERM` (63), `io::ErrorKind::PermissionDenied`, the sandbox
/// giving a proc macro no writable file system (rule 9). The twin: the call checked against
/// success traps, so the errno check runs. CONTROL (rule 23): a seed name no host defines still
/// fails the load, naming it, so the load is what was checked.
#[test]
fn a_module_importing_create_dir_loads_and_a_call_answers_eperm() {
    let create_dir = [("blaze_seed", "create_dir", 8)];
    assert_eq!(expand_with("seed-linked", &[], &create_dir), Ok(()), "linked, never called");
    assert_eq!(expand_with("seed-called", &create_dir_answers(63), &create_dir), Ok(()), "called: EPERM");
    let twin = expand_with("seed-success", &create_dir_answers(0), &create_dir);
    assert!(twin.as_ref().is_err_and(|e| e.starts_with("call: ")), "a call checked against success must trap: {twin:?}");
    let control = expand_with("seed-unknown", &[], &[("blaze_seed", "create_dirs", 8)]);
    assert!(control.as_ref().is_err_and(|e| e.starts_with("load: ") && e.contains("create_dirs")), "{control:?}");
}

/// A fiber, which has no `errno` to answer: linked, the module loads; called, the macro stops
/// with a refusal naming the call.
#[test]
fn a_proc_macro_making_a_fiber_is_stopped_naming_the_call() {
    let fiber_new = [("blaze_seed", "fiber_new", 9)];
    assert_eq!(expand_with("fiber-linked", &[], &fiber_new), Ok(()));
    let mut body = Vec::new();
    for arg in [0, 0, 0] {
        body.extend(op::i64(arg));
    }
    body.extend(op::call(FIRST_EXTRA));
    body.push(op::DROP);
    let called = expand_with("fiber-called", &body, &fiber_new);
    assert!(called.as_ref().is_err_and(|e| e.contains("`blaze_seed.fiber_new`") && e.contains("may not make or switch fibers")), "{called:?}");
}

/// `decommit` zeroes its range, all it promises: the byte at 64 (`p` of `package/a.txt`) reads
/// 0 after it. The twin without the call reads it as it was, so the check runs.
#[test]
fn decommit_zeroes_its_range() {
    let decommit = [("blaze_seed", "decommit", 10)];
    let byte_64_is_zero = |decommit_first: bool| {
        let mut body = Vec::new();
        if decommit_first {
            body.extend(op::i64(64));
            body.extend(op::i64(13));
            body.extend(op::call(FIRST_EXTRA));
        }
        body.extend(op::i32(64));
        body.extend_from_slice(&[0x2d, 0, 0]); // i32.load8_u
        body.extend(op::IF);
        body.push(op::UNREACHABLE);
        body.push(op::END);
        body
    };
    assert_eq!(expand_with("decommit", &byte_64_is_zero(true), &decommit), Ok(()));
    let twin = expand_with("decommit-twin", &byte_64_is_zero(false), &decommit);
    assert!(twin.as_ref().is_err_and(|e| e.starts_with("call: ")), "{twin:?}");
}
