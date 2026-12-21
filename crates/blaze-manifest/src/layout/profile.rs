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

/// An `opt-level` as cargo takes it (cargo's "Profiles": `0`, `1`, `2`, `3`, `"s"`, `"z"`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OptLevel {
    O0,
    O1,
    O2,
    O3,
    S,
    Z,
}

impl OptLevel {
    /// The profile's `opt-level` when the manifest does not set it (cargo's "Default profiles":
    /// `dev` 0, `release` 3).
    pub const fn default_of(profile: BuiltinProfile) -> OptLevel {
        match profile {
            BuiltinProfile::Dev => OptLevel::O0,
            BuiltinProfile::Release => OptLevel::O3,
        }
    }

    /// As a manifest writes it.
    pub const fn as_str(self) -> &'static str {
        match self {
            OptLevel::O0 => "0",
            OptLevel::O1 => "1",
            OptLevel::O2 => "2",
            OptLevel::O3 => "3",
            OptLevel::S => "\"s\"",
            OptLevel::Z => "\"z\"",
        }
    }
}

/// The `opt-level`s of a built-in profile, as the workspace root's manifest sets them (cargo's
/// "Profiles" and "Overrides"): the profile's own, which the workspace's members take; its
/// `package."*"` override's, which every other package takes; and each `package.<name>`
/// override's, which that package takes over both. A spec with a version (`name@1.2.3`) is
/// refused naming its line: blaze has one version of a name per run's crate list only where the
/// lock file says so, and a spec it cannot match would be dropped quietly (rule 3).
#[derive(Debug)]
pub struct OptLevels<'a> {
    pub own: OptLevel,
    pub others: Option<OptLevel>,
    pub by_name: blaze_own::AVec<'a, (blaze_own::AString<'a>, OptLevel)>,
}

impl OptLevels<'_> {
    /// The `opt-level` package `name` takes: its own override, else the profile's own for a
    /// member, else `package."*"`'s, else the profile's own.
    pub fn of(&self, name: &str, member: bool) -> OptLevel {
        if let Some((_, level)) = self.by_name.iter().find(|(named, _)| named.as_str() == name) {
            return *level;
        }
        if member { self.own } else { self.others.unwrap_or(self.own) }
    }
}

/// The [`OptLevels`] of `profile` by the workspace root's manifest `text`, read as
/// [`overflow_checks`] reads its key. A value that is not one of cargo's six is refused naming
/// its line; a `build-override`'s is not read (build scripts and proc macros are made once as
/// wasm64 modules whatever it says: blaze-cli units.rs says so at its line).
pub fn opt_levels<'a>(text: &str, id: ManifestId, path: &str, profile: BuiltinProfile, alloc: Alloc<'a>) -> Result<OptLevels<'a>, LayoutError<'a>> {
    let mut levels = OptLevels { own: OptLevel::default_of(profile), others: None, by_name: blaze_own::Vec::new_in(alloc) };
    let doc = match Document::parse_in(text, Limits::CARGO, alloc) {
        Ok(doc) => doc,
        Err(error) => return Err(LayoutError::Toml { manifest: String::from_str_in(path, alloc), error }),
    };
    let at = |span: core::ops::Range<usize>| Span::new(id, span.start, span.end);
    let Some(profiles) = doc.root().get("profile") else { return Ok(levels) };
    if profiles.kind() != Kind::Table {
        return Err(LayoutError::Expected { at: at(profiles.span()), key: "profile", kind: "a table" });
    }
    let Some(table) = profiles.get(profile.name()) else { return Ok(levels) };
    if table.kind() != Kind::Table {
        return Err(LayoutError::Expected { at: at(table.span()), key: "profile.<name>", kind: "a table" });
    }
    let level_of = |item: &blaze_toml::Item<'_, '_, Alloc<'a>>, key: &'static str| -> Result<OptLevel, LayoutError<'a>> {
        match (item.as_integer(), item.as_str()) {
            (Some(0), _) => Ok(OptLevel::O0),
            (Some(1), _) => Ok(OptLevel::O1),
            (Some(2), _) => Ok(OptLevel::O2),
            (Some(3), _) => Ok(OptLevel::O3),
            (_, Some("s")) => Ok(OptLevel::S),
            (_, Some("z")) => Ok(OptLevel::Z),
            _ => Err(LayoutError::Expected { at: at(item.span()), key, kind: "0, 1, 2, 3, \"s\" or \"z\"" }),
        }
    };
    if let Some(item) = table.get("opt-level") {
        levels.own = level_of(&item, "profile.<name>.opt-level")?;
    }
    let Some(packages) = table.get("package") else { return Ok(levels) };
    if packages.kind() != Kind::Table {
        return Err(LayoutError::Expected { at: at(packages.span()), key: "profile.<name>.package", kind: "a table" });
    }
    for package in packages.children() {
        if package.kind() != Kind::Table {
            return Err(LayoutError::Expected { at: at(package.span()), key: "profile.<name>.package.<spec>", kind: "a table" });
        }
        let Some(item) = package.get("opt-level") else { continue };
        let level = level_of(&item, "profile.<name>.package.<spec>.opt-level")?;
        match package.key() {
            "*" => levels.others = Some(level),
            spec if spec.contains(['@', ':', '/']) => {
                return Err(LayoutError::Expected { at: at(package.span()), key: "profile.<name>.package.<spec>", kind: "`*` or a package's name" });
            }
            name => levels.by_name.push((String::from_str_in(name, alloc), level)),
        }
    }
    Ok(levels)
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
    use super::{BuiltinProfile, OptLevel, debug_assertions, opt_levels, overflow_checks};
    use crate::layout::{LayoutError, ManifestId};

    /// `opt-level` follows cargo's "Default profiles" (`dev` 0, `release` 3) unless the root's
    /// `[profile.<name>]` sets it; `package."*"` sets every package but the members, a named
    /// override sets its package over both; a value outside cargo's six, and a spec with a
    /// version, are refused naming their key.
    #[test]
    fn opt_levels_follow_the_profile_its_star_and_its_names() {
        let alloc = blaze_own::testing::heap().alloc();
        let read = |text: &str, profile| opt_levels(text, ManifestId(0), "Cargo.toml", profile, alloc);
        let plain = read("[workspace]\n", BuiltinProfile::Dev).expect("plain dev");
        assert_eq!((plain.own, plain.others, plain.of("dep", false)), (OptLevel::O0, None, OptLevel::O0));
        assert_eq!(read("[workspace]\n", BuiltinProfile::Release).expect("plain release").own, OptLevel::O3);
        let set = "[profile.dev]\nopt-level = 1\n\n[profile.dev.package.\"*\"]\nopt-level = 3\n\n[profile.dev.package.glam]\nopt-level = \"s\"\n\n[profile.dev.build-override]\nopt-level = 0\n";
        let dev = read(set, BuiltinProfile::Dev).expect("dev");
        assert_eq!(dev.of("game", true), OptLevel::O1, "a member takes the profile's own");
        assert_eq!(dev.of("hashbrown", false), OptLevel::O3, "another package takes `*`'s");
        assert_eq!(dev.of("glam", false), OptLevel::S, "a named package takes its own");
        assert_eq!(read(set, BuiltinProfile::Release).expect("release").own, OptLevel::O3, "release's table is its own");
        let four = "[profile.dev]\nopt-level = 4\n";
        assert!(matches!(read(four, BuiltinProfile::Dev), Err(LayoutError::Expected { key: "profile.<name>.opt-level", .. })));
        let versioned = "[profile.dev.package.\"glam@0.29.0\"]\nopt-level = 3\n";
        assert!(matches!(read(versioned, BuiltinProfile::Dev), Err(LayoutError::Expected { key: "profile.<name>.package.<spec>", .. })));
    }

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
