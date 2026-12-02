//! The one profile setting the build of a program takes today: `overflow-checks` of the profile a
//! command builds with (decision D101), read from the workspace root's manifest text. Cargo's
//! profiles reference ("Profiles", "Default profiles"): `dev` has `overflow-checks = true` and
//! `release` has `overflow-checks = false`; a `[profile.<name>]` table in the root manifest
//! overrides it. Profiles in a member's manifest are not read (Cargo: "profiles ... are only
//! read from the root of the workspace").
//!
//! Not read here, and so never wrong here: `profile.<name>.package.<spec>` overrides (they set
//! a dependency's own setting, and its record is keyed by it), the configuration's `profile`
//! tables and `CARGO_PROFILE_<NAME>_OVERFLOW_CHECKS` (the command takes neither yet).

use blaze_own::{Alloc, String};
use blaze_toml::{Document, Kind, Limits};

use super::{LayoutError, ManifestId, Span};

/// A built-in profile a command builds with: `run` and `test` take `Dev`, `export` takes
/// `Release`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuiltinProfile {
    Dev,
    Release,
}

impl BuiltinProfile {
    /// The table's name under `[profile]`.
    pub const fn name(self) -> &'static str {
        match self {
            BuiltinProfile::Dev => "dev",
            BuiltinProfile::Release => "release",
        }
    }

    /// The profile's `overflow-checks` when the manifest does not set it.
    pub const fn default_overflow_checks(self) -> bool {
        match self {
            BuiltinProfile::Dev => true,
            BuiltinProfile::Release => false,
        }
    }

    /// The profile's `debug-assertions` when the manifest does not set it (cargo's "Default
    /// profiles": `dev` on, `release` off).
    pub const fn default_debug_assertions(self) -> bool {
        match self {
            BuiltinProfile::Dev => true,
            BuiltinProfile::Release => false,
        }
    }
}

/// Whether integer overflow is checked in `profile`, by the workspace root's manifest `text`
/// (whose path, for an error, is `path`; its id `id`): the table's `overflow-checks` when it
/// is there, else the profile's built-in value. A value that is not a bool, or a `profile` or
/// `profile.<name>` that is not a table, is refused naming its line.
pub fn overflow_checks<'a>(text: &str, id: ManifestId, path: &str, profile: BuiltinProfile, alloc: Alloc<'a>) -> Result<bool, LayoutError<'a>> {
    setting(text, id, path, profile, Setting::OverflowChecks, alloc)
}

/// Whether `cfg(debug_assertions)` is on in `profile`, read as [`overflow_checks`] reads its
/// key: the table's `debug-assertions`, else the profile's built-in value. A
/// `profile.<name>.package.<spec>` or `build-override` value is not read here (a note says it:
/// blaze-cli units.rs `INPUT_NOT_APPLIED`).
pub fn debug_assertions<'a>(text: &str, id: ManifestId, path: &str, profile: BuiltinProfile, alloc: Alloc<'a>) -> Result<bool, LayoutError<'a>> {
    setting(text, id, path, profile, Setting::DebugAssertions, alloc)
}

/// A bool setting of a built-in profile this module reads.
#[derive(Clone, Copy)]
enum Setting {
    OverflowChecks,
    DebugAssertions,
}

impl Setting {
    const fn key(self) -> &'static str {
        match self {
            Setting::OverflowChecks => "overflow-checks",
            Setting::DebugAssertions => "debug-assertions",
        }
    }

    /// Its dotted key as an error names it.
    const fn dotted(self) -> &'static str {
        match self {
            Setting::OverflowChecks => "profile.<name>.overflow-checks",
            Setting::DebugAssertions => "profile.<name>.debug-assertions",
        }
    }

    const fn default(self, profile: BuiltinProfile) -> bool {
        match self {
            Setting::OverflowChecks => profile.default_overflow_checks(),
            Setting::DebugAssertions => profile.default_debug_assertions(),
        }
    }
}

fn setting<'a>(text: &str, id: ManifestId, path: &str, profile: BuiltinProfile, setting: Setting, alloc: Alloc<'a>) -> Result<bool, LayoutError<'a>> {
    let doc = match Document::parse_in(text, Limits::CARGO, alloc) {
        Ok(doc) => doc,
        Err(error) => return Err(LayoutError::Toml { manifest: String::from_str_in(path, alloc), error }),
    };
    let at = |span: core::ops::Range<usize>| Span::new(id, span.start, span.end);
    let Some(profiles) = doc.root().get("profile") else {
        return Ok(setting.default(profile));
    };
    if profiles.kind() != Kind::Table {
        return Err(LayoutError::Expected { at: at(profiles.span()), key: "profile", kind: "a table" });
    }
    let Some(table) = profiles.get(profile.name()) else {
        return Ok(setting.default(profile));
    };
    if table.kind() != Kind::Table {
        return Err(LayoutError::Expected { at: at(table.span()), key: "profile.<name>", kind: "a table" });
    }
    match table.get(setting.key()) {
        None => Ok(setting.default(profile)),
        Some(item) => match item.as_bool() {
            Some(on) => Ok(on),
            None => Err(LayoutError::Expected { at: at(item.span()), key: setting.dotted(), kind: "a bool" }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{BuiltinProfile, debug_assertions, overflow_checks};
    use crate::layout::{LayoutError, ManifestId};

    /// `debug-assertions` follows the profile as cargo's "Default profiles" say (`dev` on,
    /// `release` off) unless the root's `[profile.<name>]` sets it; a value that is not a bool
    /// is refused naming its key; `overflow-checks` is read from its own key, untouched.
    #[test]
    fn debug_assertions_follow_the_profile_and_its_table() {
        let alloc = blaze_own::testing::heap().alloc();
        let read = |text: &str, profile| debug_assertions(text, ManifestId(0), "Cargo.toml", profile, alloc);
        let plain = "[workspace]\n";
        assert!(read(plain, BuiltinProfile::Dev).expect("dev"));
        assert!(!read(plain, BuiltinProfile::Release).expect("release"));
        let set = "[profile.dev]\ndebug-assertions = false\n\n[profile.release]\ndebug-assertions = true\noverflow-checks = true\n";
        assert!(!read(set, BuiltinProfile::Dev).expect("dev off"));
        assert!(read(set, BuiltinProfile::Release).expect("release on"));
        assert!(overflow_checks(set, ManifestId(0), "Cargo.toml", BuiltinProfile::Dev, alloc).expect("dev overflow"), "a key of its own");
        let wrong = "[profile.release]\ndebug-assertions = \"yes\"\n";
        assert!(matches!(read(wrong, BuiltinProfile::Release), Err(LayoutError::Expected { key: "profile.<name>.debug-assertions", .. })));
    }
}
