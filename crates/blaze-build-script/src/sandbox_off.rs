//! `BLAZE_SANDBOX`, the documented way out of the build-script sandbox (rule 9), narrowed to
//! named host programs: `BLAZE_SANDBOX=off:pkg-config` answers a build script's `pkg-config`
//! from this machine's own pkg-config, run unsandboxed, in place of the pinned, empty database
//! ([`crate::facts`]). Unset, the sandbox is whole. Read once at the command's edge (rule 75)
//! and printed when on, so turning it on is a deliberate act that shows.
//!
//! Keys (rule 21): a spawn so answered is recorded as its own subject ([`host_subject`]: the
//! program, the `PKG_CONFIG_*` variables the script gave it, its arguments) with the digest of
//! the host's reply; a later command answers that subject again on this machine and reruns the
//! script only when the reply changed, as a `git:` fact is (D54). With the opt-out off that
//! subject has no answer, and with it on the pinned `pkg-config` subject has none, so turning it
//! on or off reruns exactly the scripts that asked.
//!
//! What it is not: the deterministic sandbox's answer. The reply holds the machine's paths
//! (`-I/usr/include/..`, `-L/usr/lib`), so a record made with it describes this machine. Until
//! system libraries are served to the sandbox (pinned `.pc` files and their headers), this is
//! the only way a script that links a system library gets past `pkg-config`.
//!
//! `BLAZE_SANDBOX=off:ld` is the same choice for a link probe (a `rustc` try-compile of a
//! snippet calling a C function, linked against `-l<name>`, crate::probe_link): its link is
//! decided from this machine's library folders, read in place of the sandbox's (which serve
//! none), the read's subject the whole probe ([`HOST_LD_HEAD`], probe_link.rs `subject`) and its
//! digest the reply's, asked again by every later command. Both may be named:
//! `BLAZE_SANDBOX=off:pkg-config,ld`.
#![blaze::sans_io]

use blaze_own::{AString, Alloc, String};

/// The variable, read from the command's environment.
pub const VAR: &str = "BLAZE_SANDBOX";

/// The value's prefix naming the host programs run unsandboxed.
pub const OFF_FOR: &str = "off:";

/// The host programs the opt-out can name: those whose answer a build script reads and that the
/// sandbox has no deterministic answer for.
pub const PROGRAMS: &[&str] = &["pkg-config", "ld"];

/// The head of a host-answered `pkg-config` read's subject.
pub const HOST_PKG_CONFIG_HEAD: &str = "pkg-config-host";

/// The head of a link probe's read decided from this machine's libraries (`off:ld`).
pub const HOST_LD_HEAD: &str = "ld-host";

/// What the variable says: the host programs answered unsandboxed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SandboxOff {
    /// `pkg-config` (and `pkgconf`) answered by the host's pkg-config.
    pub pkg_config: bool,
    /// A link probe's link decided from this machine's library folders.
    pub ld: bool,
}

impl SandboxOff {
    /// Whether anything runs outside the sandbox.
    pub fn any(&self) -> bool {
        self.pkg_config || self.ld
    }
}

/// What the command's edge made of the opt-out: the host tools build scripts get, each as the
/// edge found it (rule 75). The default keeps the sandbox whole.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct HostTools<'a> {
    /// `off:pkg-config`: the real path of this machine's pkg-config.
    pub pkg_config: Option<&'a str>,
    /// `off:ld`: a link probe is decided from this machine's libraries.
    pub ld: bool,
}

/// Why the variable's value is not read: it names what is wrong, and what is accepted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SandboxOffRefused<'v> {
    /// `off` alone: every build script outside the sandbox is not built here.
    Whole,
    /// A program the opt-out cannot name.
    Program { name: &'v str },
    /// Not `off:<program>[,<program>..]`.
    Malformed { value: &'v str },
}

impl core::fmt::Display for SandboxOffRefused<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SandboxOffRefused::Whole => write!(f, "{VAR}=off: running every build script outside the sandbox is not built; name the host programs to run unsandboxed: {VAR}=off:pkg-config,ld"),
            SandboxOffRefused::Program { name } => write!(f, "{VAR}: `{name}` is not a host program the opt-out runs (it runs: pkg-config, ld)"),
            SandboxOffRefused::Malformed { value } => write!(f, "{VAR}=`{value}` is not `off:<program>[,<program>..]` (it runs: pkg-config, ld)"),
        }
    }
}

/// The variable's `value` read: unset or empty is the whole sandbox; `off:<program>,..` names
/// host programs from [`PROGRAMS`]; anything else is refused by name, never guessed (rule 3).
pub fn read(value: Option<&str>) -> Result<SandboxOff, SandboxOffRefused<'_>> {
    let Some(value) = value.filter(|value| !value.is_empty()) else { return Ok(SandboxOff::default()) };
    if value == "off" {
        return Err(SandboxOffRefused::Whole);
    }
    let Some(list) = value.strip_prefix(OFF_FOR) else { return Err(SandboxOffRefused::Malformed { value }) };
    let mut off = SandboxOff::default();
    for name in list.split(',') {
        match name {
            "pkg-config" => off.pkg_config = true,
            "ld" => off.ld = true,
            "" => return Err(SandboxOffRefused::Malformed { value }),
            name => return Err(SandboxOffRefused::Program { name }),
        }
    }
    Ok(off)
}

/// The opt-out's words, in every refusal or failure it would answer (rule 9: the refusal names
/// the way out).
macro_rules! pkg_config_opt_out {
    () => {
        "BLAZE_SANDBOX=off:pkg-config answers it from this machine's pkg-config, unsandboxed"
    };
}

/// What a refused `pkg-config` question (one the derived fact does not answer, such as
/// `--variable=libdir`) adds to its refusal.
pub const PKG_CONFIG_OPT_OUT: &str = pkg_config_opt_out!();

/// The words a build script's stderr gets when a pinned `pkg-config` found nothing: the sandbox
/// serves no system library, and the opt-out that answers from this machine.
pub const PINNED_PKG_CONFIG_HINT: &str =
    concat!("blaze: pkg-config is answered in the build-script sandbox from an empty database (no system library is served yet); ", pkg_config_opt_out!(), "\n");

/// What a link probe's refusal adds with `off:ld` unset: the opt-out that decides it.
pub const LD_OPT_OUT: &str = "BLAZE_SANDBOX=off:ld decides it from this machine's libraries, unsandboxed";

/// Whether `name` (an environment variable's) is one a host `pkg-config` is given: the
/// `PKG_CONFIG_*` variables the script set, and nothing else of its environment.
pub fn pkg_config_env(name: &str) -> bool {
    name.starts_with("PKG_CONFIG")
}

/// The subject of a host-answered `pkg-config` read: [`HOST_PKG_CONFIG_HEAD`], the number of
/// variables, each `NAME=value` (sorted by name, as given), then one argument per line. The
/// whole question: what the reply depends on besides the machine's own pkg-config database,
/// which the next command asks again.
pub fn host_subject<'a>(env: &[(&str, &str)], args: &[&str], alloc: Alloc<'a>) -> AString<'a> {
    let mut out = String::from_str_in(HOST_PKG_CONFIG_HEAD, alloc);
    out.push('\n');
    let mut count = [0u8; 20];
    out.push_str(decimal(env.len(), &mut count));
    for (name, value) in env {
        out.push('\n');
        out.push_str(name);
        out.push('=');
        out.push_str(value);
    }
    for arg in args {
        out.push('\n');
        out.push_str(arg);
    }
    out
}

/// A host-answered `pkg-config` subject read back: its variables and arguments; `None` when it
/// is not one, or malformed.
#[allow(clippy::type_complexity, reason = "the subject's two parts, borrowed from it")]
pub fn parse_host_subject<'s, 'a>(subject: &'s str, alloc: Alloc<'a>) -> Option<(blaze_own::AVec<'a, (&'s str, &'s str)>, blaze_own::AVec<'a, &'s str>)> {
    let mut lines = subject.split('\n');
    if lines.next()? != HOST_PKG_CONFIG_HEAD {
        return None;
    }
    let count: usize = lines.next()?.parse().ok()?;
    let mut env = blaze_own::Vec::new_in(alloc);
    for _ in 0..count {
        let (name, value) = lines.next()?.split_once('=')?;
        env.push((name, value));
    }
    let mut args = blaze_own::Vec::new_in(alloc);
    args.extend(lines);
    Some((env, args))
}

fn decimal(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut at = buf.len();
    loop {
        at -= 1;
        buf[at] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[at..]).expect("ASCII digits")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variable_is_off_only_for_the_programs_it_names() {
        assert_eq!(read(None), Ok(SandboxOff { pkg_config: false, ld: false }));
        assert_eq!(read(Some("")), Ok(SandboxOff { pkg_config: false, ld: false }));
        assert_eq!(read(Some("off:pkg-config")), Ok(SandboxOff { pkg_config: true, ld: false }));
        assert_eq!(read(Some("off:ld")), Ok(SandboxOff { pkg_config: false, ld: true }));
        assert_eq!(read(Some("off:pkg-config,ld")), Ok(SandboxOff { pkg_config: true, ld: true }));
        assert_eq!(read(Some("off")), Err(SandboxOffRefused::Whole));
        assert_eq!(read(Some("off:cmake")), Err(SandboxOffRefused::Program { name: "cmake" }));
        assert_eq!(read(Some("off:")), Err(SandboxOffRefused::Malformed { value: "off:" }));
        assert_eq!(read(Some("off:ld,")), Err(SandboxOffRefused::Malformed { value: "off:ld," }));
        assert_eq!(read(Some("on")), Err(SandboxOffRefused::Malformed { value: "on" }));
        assert!(SandboxOffRefused::Whole.to_string().contains("BLAZE_SANDBOX=off:pkg-config,ld"));
        assert!(LD_OPT_OUT.contains("BLAZE_SANDBOX=off:ld"));
    }

    #[test]
    fn a_host_subject_holds_the_whole_question() {
        let alloc = Alloc::global();
        let subject = host_subject(&[("PKG_CONFIG_ALLOW_CROSS", "1")], &["--libs", "--cflags", "alsa"], alloc);
        assert_eq!(subject.as_str(), "pkg-config-host\n1\nPKG_CONFIG_ALLOW_CROSS=1\n--libs\n--cflags\nalsa");
        let (env, args) = parse_host_subject(subject.as_str(), alloc).expect("a host subject");
        assert_eq!((&env[..], &args[..]), (&[("PKG_CONFIG_ALLOW_CROSS", "1")][..], &["--libs", "--cflags", "alsa"][..]));
        let other = host_subject(&[], &["--libs", "--cflags", "alsa"], alloc);
        assert_ne!(subject, other, "the variables are part of the question");
        assert!(parse_host_subject("pkg-config\n--libs\nalsa", alloc).is_none());
        assert!(pkg_config_env("PKG_CONFIG_PATH") && !pkg_config_env("PATH"));
    }
}
