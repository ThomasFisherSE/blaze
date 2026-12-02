//! `BLAZE_SANDBOX=off:pkg-config` reaches the NATIVE runner's fact shim as it reaches the wasm
//! sandbox: both take the one decision (host_pkg_config.rs `pkg_config`). A native build script
//! that runs `pkg-config --libs udev` (found first on its `PATH`, the run's `bin/` link to the
//! shim) gets this machine's pkg-config's reply when the command's pins name it, given only the
//! script's `PKG_CONFIG_*` variables, and the run's read is the host subject whose digest the
//! next command's lookup computes again; with the opt-out off the pinned database answers, and
//! both its failure and a question it does not answer name the opt-out.
//!
//! This test binary (harness = false) is the shim when started as `pkg-config` (argv[0], as the
//! runner's `bin/` links start it) and the test otherwise. "This machine's pkg-config" is a
//! script the test writes, so the reply is known. Prints "native fact shim: pkg-config answered
//! by the host's with the opt-out on, the pinned database's naming it off".

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

use blaze_build_script::fact_shim::{FOLDER_VAR, PROGRAMS, REFUSED_CODE, program_name};
use blaze_own::Heap;
use blaze_proc_macro::{
    fact_pins::{FactNow, fact_now},
    native_facts::{self, ShimRun},
    spawn_route::FactPins,
};

fn main() {
    let argv0 = std::env::args().next().unwrap_or_default();
    if PROGRAMS.contains(&program_name(&argv0)) {
        std::process::exit(native_facts::shim_main(Heap::process()));
    }
    the_shim_takes_the_opt_out();
}

/// What a script's `pkg-config <args>` got through the run's link, with `PKG_CONFIG_PATH=/pc`
/// and one other variable in its environment.
fn ask(run: &ShimRun, args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(format!("{}/pkg-config", run.bin))
        .args(args)
        .env_clear()
        .env(FOLDER_VAR, &run.folder)
        .env("PKG_CONFIG_PATH", "/pc")
        .env("NOT_FOR_PKG_CONFIG", "x")
        .output()
        .expect("the shim starts");
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn the_shim_takes_the_opt_out() {
    let alloc = blaze_own::testing::heap().alloc();
    let root = std::env::temp_dir().join(format!("blaze-shim-pkg-config-{}", std::process::id()));
    _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("work")).expect("a test folder");
    let root = root.canonicalize().expect("the folder's real path");
    let work = root.join("work").to_str().expect("a UTF-8 temp path").to_owned();
    // This machine's pkg-config, as the opt-out finds it: it says what it was given.
    let host = root.join("pkg-config");
    std::fs::write(&host, "#!/bin/sh\nprintf -- '-L/host/lib -ludev PKG_CONFIG_PATH=%s OTHER=%s args=%s\\n' \"${PKG_CONFIG_PATH-unset}\" \"${NOT_FOR_PKG_CONFIG-unset}\" \"$*\"\n")
        .expect("the host's pkg-config");
    std::fs::set_permissions(&host, std::fs::Permissions::from_mode(0o755)).expect("executable");
    let host = host.to_str().expect("a UTF-8 path").to_owned();
    let exe = std::env::current_exe().expect("the test binary").canonicalize().expect("its real path");
    let shim = native_facts::place_shim(&work, exe.to_str().expect("a UTF-8 path")).unwrap_or_else(|e| panic!("{e}"));
    let pins = |host_pkg_config: Option<String>| FactPins {
        clang_version_text: "clang version 23.1.4\nTarget: x86_64-unknown-linux-gnu\n".to_owned(),
        macos_product_version: String::new(),
        macos_build_version: String::new(),
        host_pkg_config,
        host_ld: false,
    };

    // On: the host's reply, given only `PKG_CONFIG_*`; the read is the host subject, and the
    // next command's lookup works out the same digest.
    let on = pins(Some(host.clone()));
    let run = native_facts::prepare(&shim, &work, "on", Some(&on), alloc).unwrap_or_else(|e| panic!("{e}"));
    let (code, stdout, stderr) = ask(&run, &["--libs", "udev"]);
    assert_eq!((code, stdout.as_str(), stderr.as_str()), (Some(0), "-L/host/lib -ludev PKG_CONFIG_PATH=/pc OTHER=unset args=--libs udev\n", ""));
    let asked = native_facts::reads(&run, Some(&on), alloc).unwrap_or_else(|e| panic!("{e}"));
    let subject = "pkg-config-host\n1\nPKG_CONFIG_PATH=/pc\n--libs\nudev";
    let read = asked.reads.iter().find(|read| read.subject == subject).unwrap_or_else(|| panic!("the host read is listed: {:?}", asked.reads));
    assert_eq!(fact_now(subject, Some(&on), alloc), FactNow::Answer(read.digest), "the lookup asks the host again and gets the reply recorded");
    assert!(read.digest.is_some() && asked.refused.is_empty());

    // Off: the pinned, empty database answers; its failure names the opt-out on stderr.
    let off = pins(None);
    let run = native_facts::prepare(&shim, &work, "off", Some(&off), alloc).unwrap_or_else(|e| panic!("{e}"));
    let (code, stdout, stderr) = ask(&run, &["--libs", "udev"]);
    assert_eq!((code, stdout.as_str()), (Some(1), ""), "{stderr}");
    assert!(stderr.contains("BLAZE_SANDBOX=off:pkg-config"), "the failure names the opt-out: {stderr}");
    let asked = native_facts::reads(&run, Some(&off), alloc).unwrap_or_else(|e| panic!("{e}"));
    assert!(asked.reads.iter().any(|read| read.subject == "pkg-config\n--libs\nudev" && read.digest.is_some()), "{:?}", asked.reads);
    // A question the pinned database does not answer: refused, naming the opt-out.
    let (code, _, stderr) = ask(&run, &["--variable=libdir", "udev"]);
    assert_eq!(code, Some(REFUSED_CODE), "{stderr}");
    assert!(stderr.contains("refused") && stderr.contains("BLAZE_SANDBOX=off:pkg-config"), "the refusal names the opt-out: {stderr}");
    _ = std::fs::remove_dir_all(&root);
    println!("native fact shim: pkg-config answered by the host's with the opt-out on, the pinned database's naming it off");
}
