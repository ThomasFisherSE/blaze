//! `BLAZE_SANDBOX=off:pkg-config` (blaze-build-script `sandbox_off`): this machine's pkg-config,
//! found once at the command's edge ([`resolve`], rule 75) and run unsandboxed for a script's
//! `pkg-config` spawn and for a record's read of one ([`ask`]). OUTSIDE THE SANDBOX BY THE
//! USER'S CHOICE: the reply holds the machine's paths and its own `.pc` files, so its record
//! describes this machine; the read's subject and the reply's digest are the key
//! (`sandbox_off::host_subject`), asked again by every later command.

use std::io::Read as _;
use std::path::Path;
use std::time::{Duration, Instant};

use blaze_build_script::facts::{self, Fact, Pins};
use blaze_build_script::sandbox_off;
use blaze_own::{AString, Alloc};

/// A script's `pkg-config` question answered ([`pkg_config`]).
#[derive(Debug, PartialEq, Eq)]
pub struct PkgConfigReply<'a> {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// The read's subject: the host's ([`sandbox_off::host_subject`]) or the pinned fact's
    /// ([`facts::subject`]); its digest is the reply's (`spawn_route::reply_digest`).
    pub subject: AString<'a>,
    /// Words for the script's own standard error beside the reply, never part of it: the
    /// opt-out ([`sandbox_off::PINNED_PKG_CONFIG_HINT`]) when the pinned database found nothing.
    pub hint: Option<&'static str>,
}

/// A build script's `pkg-config` (or `pkgconf`) question, `args`, answered: the ONE decision of
/// what answers it, taken by both runners (the wasm sandbox's spawn, spawn_route.rs
/// `spawn_fact`, and the native runner's fact shim, native_facts.rs `shim_main`). `host` is
/// `BLAZE_SANDBOX=off:pkg-config`'s program (`FactPins::host_pkg_config`): when set, this
/// machine's pkg-config answers, given only the `PKG_CONFIG_*` variables of `env` (the spawn's
/// whole environment), and the read is the whole question ([`sandbox_off::host_subject`]).
/// Otherwise the pinned database answers; a question it does not answer is refused naming the
/// opt-out, and a reply that found nothing carries the opt-out as its [`PkgConfigReply::hint`].
/// `Err` is the refusal's words (the host's failure, named; rule 3).
pub fn pkg_config<'a>(args: &[&str], env: &[(&str, &str)], pins: &Pins<'_>, host: Option<&str>, alloc: Alloc<'a>) -> Result<PkgConfigReply<'a>, String> {
    if let Some(host) = host {
        let mut given: Vec<(&str, &str)> = env.iter().copied().filter(|(name, _)| sandbox_off::pkg_config_env(name)).collect();
        given.sort_by(|a, b| a.0.cmp(b.0));
        let (code, stdout, stderr) = ask(host, &given, args)?;
        let subject = sandbox_off::host_subject(&given, args, alloc);
        return Ok(PkgConfigReply { code, stdout, stderr, subject, hint: None });
    }
    let fact = Fact::PkgConfig { args };
    let answer = facts::answer(&fact, pins, alloc).map_err(|why| format!("{why}; {}", sandbox_off::PKG_CONFIG_OPT_OUT))?;
    let hint = (answer.code != 0).then_some(sandbox_off::PINNED_PKG_CONFIG_HINT);
    Ok(PkgConfigReply { code: answer.code, stdout: answer.stdout.as_bytes().to_vec(), stderr: answer.stderr.as_bytes().to_vec(), subject: facts::subject(&fact, alloc), hint })
}

/// The longest one host `pkg-config` may run (rule 18): it reads small `.pc` files.
pub const DEADLINE: Duration = Duration::from_secs(60);

/// How often a running `pkg-config` is looked at while it is waited for.
const POLL: Duration = Duration::from_millis(2);

/// The real path of the first `pkg-config` (else `pkgconf`) on `path_var` (the command's
/// `PATH`, read at the edge), or why none is found, naming the variable.
pub fn resolve(path_var: Option<&str>) -> Result<String, String> {
    let path_var = path_var.ok_or_else(|| "BLAZE_SANDBOX=off:pkg-config: PATH is not set, so this machine's pkg-config is not found".to_owned())?;
    for name in ["pkg-config", "pkgconf"] {
        for folder in path_var.split(':').filter(|folder| folder.starts_with('/')) {
            let candidate = Path::new(folder).join(name);
            let Ok(meta) = std::fs::metadata(&candidate) else { continue };
            use std::os::unix::fs::PermissionsExt;
            if meta.is_file() && meta.permissions().mode() & 0o111 != 0 {
                let real = std::fs::canonicalize(&candidate).map_err(|error| format!("BLAZE_SANDBOX=off:pkg-config: {}: {error}", candidate.display()))?;
                return real.into_os_string().into_string().map_err(|_| format!("BLAZE_SANDBOX=off:pkg-config: {}: not UTF-8", candidate.display()));
            }
        }
    }
    Err(format!("BLAZE_SANDBOX=off:pkg-config: no pkg-config or pkgconf on PATH ({path_var})"))
}

/// The host `program`'s reply to `args`, run with only `env` (the `PKG_CONFIG_*` variables the
/// script gave it) and no input, stopped at [`DEADLINE`]: its exit code, stdout and stderr.
/// A program that cannot be started, is killed by a signal or outlives its deadline is an
/// error naming it, never an answer (rule 3).
pub fn ask(program: &str, env: &[(&str, &str)], args: &[&str]) -> Result<(i32, Vec<u8>, Vec<u8>), String> {
    let mut child = std::process::Command::new(program)
        .args(args)
        .env_clear()
        .envs(env.iter().copied())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|error| format!("{program} (BLAZE_SANDBOX=off:pkg-config): could not start: {error}"))?;
    let (mut out, mut err) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
    // Each pipe is drained on its own thread so a reply larger than a pipe's buffer cannot stall
    // the child; both end when the child does.
    let out_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        out.read_to_end(&mut bytes).map(|_| bytes)
    });
    let err_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        err.read_to_end(&mut bytes).map(|_| bytes)
    });
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < DEADLINE => std::thread::sleep(POLL),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{program} (BLAZE_SANDBOX=off:pkg-config) {args:?}: still running after {} s, stopped", DEADLINE.as_secs()));
            }
            Err(error) => return Err(format!("{program} (BLAZE_SANDBOX=off:pkg-config) {args:?}: waiting for it failed: {error}")),
        }
    };
    let joined = |reader: std::thread::JoinHandle<std::io::Result<Vec<u8>>>| match reader.join() {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(error)) => Err(format!("{program} (BLAZE_SANDBOX=off:pkg-config) {args:?}: reading its output failed: {error}")),
        Err(_) => Err(format!("{program} (BLAZE_SANDBOX=off:pkg-config) {args:?}: its output's reader panicked")),
    };
    let (stdout, stderr) = (joined(out_reader)?, joined(err_reader)?);
    let code = status.code().ok_or_else(|| format!("{program} (BLAZE_SANDBOX=off:pkg-config) {args:?}: ended by a signal ({status})"))?;
    Ok((code, stdout, stderr))
}
