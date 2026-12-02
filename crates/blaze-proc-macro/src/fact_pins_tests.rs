//! The derived facts' pins reaching a script's spawns (brief P), driven through
//! `ScriptSandbox::spawn` with the shim's encoding (spawn_route_tests.rs's `shim`); nothing runs
//! pkg-config, sw_vers or the machine's reader (the userland's text is given).
//!
//! What is right: libusb1-sys 0.7.0's build.rs asks `pkg-config --libs --cflags libusb-1.0`;
//! the sandbox has no `.pc` file, so pkg-config 0.29.2 exits 1 and prints its not-found message
//! (pkg.c `internal_get_package`, quoted in blaze-build-script's facts_tests.rs). With no pins
//! the spawn is refused by name. A fact read is reused only under the same pins (rule 21).
//!
//! Expected from `lanecheck.sh blaze-proc-macro test fact_pins`:
//! `test blaze-proc-macro: exit 0; 4 passed, 0 failed`.

use blaze_build_script::key::CMode;
use blaze_build_script::sandbox_off::HostTools;
use blaze_own::AString;
use blaze_record::Digest;

use crate::{
    fact_pins::{FactNow, UserlandText, command_spawn_setting, fact_now, linux_pinned_setting, pinned_setting, read_now},
    script_sandbox::{Refusal, ScriptSandbox, SpawnRefusal, Tree},
    spawn_route::SpawnSetting,
    spawn_route_tests::{script, shim},
};

fn plist(product_version: &str, build_version: &str) -> String {
    format!(
        "<plist version=\"1.0\">\n<dict>\n\t<key>ProductBuildVersion</key>\n\t<string>{build_version}</string>\n\t<key>ProductVersion</key>\n\t<string>{product_version}</string>\n</dict>\n</plist>\n"
    )
}

fn setting(product_version: &str, build_version: &str, darwin_release: &str) -> SpawnSetting {
    let alloc = blaze_own::testing::heap().alloc();
    let text = UserlandText {
        plist: AString::from_str_in(&plist(product_version, build_version), alloc),
        darwin_release: AString::from_str_in(darwin_release, alloc),
    };
    pinned_setting("aarch64-apple-darwin", &text, alloc).unwrap_or_else(|e| panic!("{e}"))
}

/// The reply the shim reads back: code, stdout, stderr.
fn reply(bytes: &[u8]) -> (i32, Vec<u8>, Vec<u8>) {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes")) as usize;
    let code = i32::from_le_bytes(bytes[0..4].try_into().expect("four bytes"));
    let out_len = word(4);
    let stdout = bytes[8..8 + out_len].to_vec();
    let err_len = word(8 + out_len);
    let stderr = bytes[12 + out_len..12 + out_len + err_len].to_vec();
    (code, stdout, stderr)
}

const LIBUSB: [&str; 4] = ["pkg-config", "--libs", "--cflags", "libusb-1.0"];
const LIBUSB_SUBJECT: &str = "pkg-config\n--libs\n--cflags\nlibusb-1.0";

#[test]
fn fact_pins_libusb1_sys_pkg_config_is_answered_with_pins() {
    let script = script(CMode::Deferred, None, setting("27.0.1", "26A434", "27.0.0"));
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script));
    sandbox.spawn(&shim(&LIBUSB, false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    let (code, stdout, stderr) = reply(&sandbox.reply);
    let stderr = String::from_utf8(stderr).expect("utf-8");
    assert_eq!((code, stdout.as_slice()), (1, &b""[..]));
    assert!(stderr.starts_with("Package libusb-1.0 was not found in the pkg-config search path.\n"), "{stderr}");
    assert!(stderr.ends_with("Package 'libusb-1.0', required by 'virtual:world', not found\n"), "{stderr}");
    let read = sandbox.reads.iter().find(|read| read.subject == LIBUSB_SUBJECT).expect("the fact is in the read list");
    assert_eq!(FactNow::Answer(read.digest), fact_now(LIBUSB_SUBJECT, script.spawn_setting.pins.as_ref(), blaze_own::testing::heap().alloc()));
}

/// `BLAZE_SANDBOX=off:pkg-config`: the machine's pkg-config (here a stand-in script that prints
/// its arguments and the one `PKG_CONFIG_*` variable it was given) answers, given only the
/// script's `PKG_CONFIG_*` variables; the read is the host subject with the reply's digest, which
/// the next command answers again equal; with the opt-out off that read has no answer, and with
/// it on the pinned read has none (each turn reruns exactly the scripts that asked). Off, a
/// pinned not-found names the opt-out on the script's stderr.
#[test]
fn sandbox_off_pkg_config_is_the_hosts_and_keyed_by_its_reply() {
    use std::os::unix::fs::PermissionsExt;
    let alloc = blaze_own::testing::heap().alloc();
    let dir = std::env::temp_dir().join(format!("blaze-sandbox-off-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let host = dir.join("pkg-config");
    std::fs::write(&host, "#!/bin/sh\necho \"-lasound $* ${PKG_CONFIG_ALLOW_CROSS:-unset} ${HOME:-nohome}\"\n").expect("the stand-in");
    std::fs::set_permissions(&host, std::fs::Permissions::from_mode(0o755)).expect("executable");
    let host = host.to_str().expect("utf-8").to_owned();

    let off = command_spawn_setting("x86_64-unknown-linux-gnu", HostTools::default(), alloc).unwrap_or_else(|e| panic!("{e}"));
    let on = command_spawn_setting("x86_64-unknown-linux-gnu", HostTools { pkg_config: Some(&host), ld: false }, alloc).unwrap_or_else(|e| panic!("{e}"));
    assert_ne!(on, off);

    let script_on = script(CMode::Deferred, None, on.clone());
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script_on));
    let alsa = ["pkg-config", "--libs", "alsa"];
    sandbox.spawn(&shim(&alsa, false, &[(true, "PKG_CONFIG_ALLOW_CROSS", "1"), (true, "HOME", "/h")], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    let (code, stdout, _) = reply(&sandbox.reply);
    assert_eq!((code, String::from_utf8(stdout).expect("utf-8").as_str()), (0, "-lasound --libs alsa 1 nohome\n"));
    let subject = "pkg-config-host\n1\nPKG_CONFIG_ALLOW_CROSS=1\n--libs\nalsa";
    let read = sandbox.reads.iter().find(|read| read.subject == subject).unwrap_or_else(|| panic!("the host read: {:?}", sandbox.reads));
    assert_eq!(fact_now(subject, on.pins.as_ref(), alloc), FactNow::Answer(read.digest), "asked again equal");
    assert_eq!(fact_now(subject, off.pins.as_ref(), alloc), FactNow::Answer(None), "off: no answer now");
    assert_eq!(fact_now("pkg-config\n--libs\nalsa", on.pins.as_ref(), alloc), FactNow::Answer(None), "on: the pinned read moves");

    let script_off = script(CMode::Deferred, None, off);
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script_off));
    sandbox.spawn(&shim(&alsa, false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    assert_eq!(reply(&sandbox.reply).0, 1);
    assert!(String::from_utf8_lossy(&sandbox.stderr).contains("BLAZE_SANDBOX=off:pkg-config"), "{}", String::from_utf8_lossy(&sandbox.stderr));
    // Off, a question the derived fact does not answer is refused naming the opt-out; on, the
    // host answers it.
    let libdir = ["pkg-config", "--variable=libdir", "xext"];
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script_off));
    let Err(stop) = sandbox.spawn(&shim(&libdir, false, &[], None, b"", [2, 2])) else { panic!("answered off: {:?}", sandbox.reply) };
    assert!(stop.0.contains("BLAZE_SANDBOX=off:pkg-config"), "{}", stop.0);
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script_on));
    sandbox.spawn(&shim(&libdir, false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused on: {}", stop.0));
    assert_eq!(reply(&sandbox.reply).0, 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fact_pins_none_is_refused_by_name() {
    let script = script(CMode::Deferred, None, SpawnSetting::off());
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script));
    let Err(stop) = sandbox.spawn(&shim(&LIBUSB, false, &[], None, b"", [2, 2])) else { panic!("answered with no pins") };
    assert!(stop.0.contains("the command gave no pins for derived facts"), "{}", stop.0);
    assert!(
        matches!(&sandbox.refused, Some(Refusal::Spawn(SpawnRefusal::Fact { program, .. })) if program == "pkg-config"),
        "{:?}",
        sandbox.refused
    );
}

/// The pins are part of what a fact read says: the same pins give the recorded digest, another
/// userland's give another (a `fact_now` that ignored its pins fails here), no pins cannot be
/// worked out (the list is passed over), and a file read is not a fact's.
#[test]
fn fact_pins_reads_are_answered_again_under_todays_pins() {
    let alloc = blaze_own::testing::heap().alloc();
    let today = setting("27.0.1", "26A434", "27.0.0");
    let script = script(CMode::Deferred, None, today.clone());
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script));
    sandbox.spawn(&shim(&["sw_vers", "-productVersion"], false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    assert_eq!(reply(&sandbox.reply).1, b"27.0.1\n");
    let subject = "sw_vers\n-productVersion";
    let read = sandbox.reads.iter().find(|read| read.subject == subject).expect("the fact is in the read list");
    let recorded = read.digest.expect("an answered fact has a digest");

    let tree = Tree::Mem { files: std::sync::Arc::new(Vec::new()), submodules: std::sync::Arc::from([]), git: None };
    assert_eq!(read_now(&tree, subject, today.pins.as_ref(), alloc), Some(Digest::Is(recorded)));
    let upgraded = setting("27.1", "26B12", "27.1.0");
    assert_ne!(read_now(&tree, subject, upgraded.pins.as_ref(), alloc), Some(Digest::Is(recorded)), "another userland misses");
    assert_eq!(fact_now(subject, None, alloc), FactNow::NoPins);
    assert_eq!(read_now(&tree, subject, None, alloc), None);
    assert_eq!(fact_now("file:build.rs", today.pins.as_ref(), alloc), FactNow::NotAFact);
}

#[test]
fn linux_arm64_command_spawn_setting_answers_cc_and_pkg_config_and_refuses_sw_vers() {
    let alloc = blaze_own::testing::heap().alloc();
    let setting = command_spawn_setting("aarch64-unknown-linux-gnu", HostTools::default(), alloc).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(setting, linux_pinned_setting("aarch64-unknown-linux-gnu", alloc).unwrap_or_else(|e| panic!("{e}")));
    let script = script(CMode::Deferred, None, setting);
    let mut sandbox = ScriptSandbox::new(std::sync::Arc::clone(&script));

    sandbox.spawn(&shim(&["cc", "--version"], false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    let (code, stdout, _) = reply(&sandbox.reply);
    let stdout = String::from_utf8(stdout).expect("utf-8");
    assert_eq!(code, 0);
    assert!(stdout.contains("Target: aarch64-unknown-linux-gnu\n"), "{stdout}");

    sandbox.spawn(&shim(&LIBUSB, false, &[], None, b"", [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    assert_eq!(reply(&sandbox.reply).0, 1);

    let Err(stop) = sandbox.spawn(&shim(&["sw_vers", "-productVersion"], false, &[], None, b"", [2, 2])) else {
        panic!("sw_vers answered on Linux");
    };
    assert!(stop.0.contains("no Apple userland"), "{}", stop.0);
}

/// `BLAZE_SANDBOX=off:ld` (host_link.rs): a wasm script's link probe, libudev-sys's shape (a
/// snippet calling a C function, compiled and linked), is decided from this machine's
/// libraries: a function its libc defines links (exit 0), one no library defines does not (exit
/// 1, the linker's words); the read is the whole probe under `ld-host`, decided again equal by
/// the lookup, and with the opt-out off it has no answer now. Off, the probe is refused naming
/// the opt-out; a `-L` into the sandbox's own `OUT_DIR` is refused on. Reads this machine's
/// glibc and GCC folders, as the opt-out does.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn sandbox_off_ld_decides_a_link_probe_from_this_machines_libraries() {
    use blaze_build_script::{probe::Row, probe_ask::ships_key};
    const TARGET: &str = "x86_64-unknown-linux-gnu";
    let alloc = blaze_own::testing::heap().alloc();
    let off = command_spawn_setting(TARGET, HostTools::default(), alloc).unwrap_or_else(|e| panic!("{e}"));
    let on = command_spawn_setting(TARGET, HostTools { pkg_config: None, ld: true }, alloc).unwrap_or_else(|e| panic!("{e}"));
    assert_ne!(on, off, "the opt-out is in the executor's identity");
    // The script on this target, with the pinned std the compile half needs.
    let linux = |setting: SpawnSetting| {
        let mut one = (*script(CMode::Deferred, None, setting)).clone();
        one.target = TARGET.to_owned();
        one.host = TARGET.to_owned();
        one.table = std::sync::Arc::new(std::vec![Row { key: ships_key(TARGET, "std"), accepted: true }]);
        std::sync::Arc::new(one)
    };
    let line = ["rustc", "-", "--crate-name", "probe", "--out-dir", "/out"];
    let libc: &[u8] = b"extern \"C\" { fn getpid(); } fn main() { unsafe { getpid(); } }";
    let nowhere: &[u8] = b"extern \"C\" { fn blaze_defined_nowhere(); } fn main() { unsafe { blaze_defined_nowhere(); } }";

    let mut sandbox = ScriptSandbox::new(linux(off.clone()));
    let Err(stop) = sandbox.spawn(&shim(&line, false, &[], None, libc, [2, 2])) else { panic!("decided with the opt-out off: {:?}", sandbox.reply) };
    assert!(stop.0.contains("BLAZE_SANDBOX=off:ld"), "the refusal names the opt-out: {}", stop.0);

    let mut sandbox = ScriptSandbox::new(linux(on.clone()));
    sandbox.spawn(&shim(&line, false, &[], None, libc, [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    assert_eq!(reply(&sandbox.reply).0, 0, "this machine's libc defines getpid");
    let read = sandbox.reads.iter().find(|read| read.subject.starts_with("ld-host\n")).unwrap_or_else(|| panic!("the host read: {:?}", sandbox.reads)).clone();
    assert_eq!(read.subject, "ld-host\nx86_64-unknown-linux-gnu\n0\n0\n1\ngetpid");
    assert_eq!(fact_now(&read.subject, on.pins.as_ref(), alloc), FactNow::Answer(read.digest), "decided again equal");
    assert_eq!(fact_now(&read.subject, off.pins.as_ref(), alloc), FactNow::Answer(None), "off: no answer now");

    sandbox.spawn(&shim(&line, false, &[], None, nowhere, [2, 2])).unwrap_or_else(|stop| panic!("refused: {}", stop.0));
    let (code, _, stderr) = reply(&sandbox.reply);
    assert_eq!(code, 1);
    assert!(String::from_utf8_lossy(&stderr).contains("undefined reference to `blaze_defined_nowhere'"), "{}", String::from_utf8_lossy(&stderr));

    let guest = ["rustc", "-", "--out-dir", "/out", "-L", "/out/lib", "-l", "udev"];
    let Err(stop) = sandbox.spawn(&shim(&guest, false, &[], None, libc, [2, 2])) else { panic!("a guest folder searched on the host") };
    assert!(stop.0.contains("names the sandbox's tree"), "{}", stop.0);
}
