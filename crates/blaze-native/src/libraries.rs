//! The libraries a program's image loads (NATIVE.md 3.5, M5): which shared library of the
//! platform a name in `#[link(name = ..)]` or a build script's `rustc-link-lib` stands for, as
//! the install name the native image's load command carries. Sans-IO: nothing here reads a file.
//!
//! The Rust Reference (items/external-blocks.html): "dylib — Indicates a dynamic library. This is
//! the default if kind is not specified."; "framework — Indicates a macOS framework. This is only
//! valid for macOS targets."
//!
//! - macOS: the install name is a FACT OF THE SDK, never built from the name. ld64 links `-l<N>`
//!   against `<SDK>/usr/lib/lib<N>.tbd` and `-framework <N>` against
//!   `<SDK>/System/Library/Frameworks/<N>.framework/<N>.tbd`, and writes the stub's
//!   `install-name` into the load command ([`crate::tbd`]). [`source`] names that stub
//!   ([`StubPath`]); the caller reads it through the file system it was handed and
//!   [`StubPath::linked`] takes the install name from its bytes. A library whose stub is missing
//!   (a header-only framework such as `Kernel`) is refused by that read, naming the path asked.
//! - Linux: glibc's sonames, a fixed table (the names glibc's own `.so` linker scripts and
//!   empty compatibility archives stand for); any other name's soname is a FACT OF THE
//!   LIBRARY, never built from the name: as `ld -l<N>` does, the first `lib<N>.so` of the
//!   platform's machine in [`linux_library_folders`] is read and its `DT_SONAME` is the load
//!   command's ([`SharedPath`]; a GNU linker script in its place names the file to read). The
//!   caller reads the files; `stdc++` waits on the owner (`Undecided`).
//!
//! A [`Linked`] is the proof a library was resolved: the resolver and the writers take it, and
//! nothing checks a library's name twice (rule 74).

use core::fmt;

use crate::Platform;
use crate::tbd::{self, TbdError};

/// How a library is named: a plain shared library (`dylib`, the default kind) or a macOS
/// framework.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum LibraryKind {
    Dylib,
    Framework,
}

/// One library a crate of the program declares, by its name as written (no `lib` prefix, no
/// suffix).
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub struct Library<'a> {
    pub kind: LibraryKind,
    pub name: &'a str,
}

/// Why a library name has no install name on the platform.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LibraryError<'a> {
    /// The name cannot be one file's name (empty, or with a `/`, a `\` or a NUL in it): the
    /// SDK stub's path (macOS) or `lib<N>.so` (Linux) would name another file.
    Name { kind: LibraryKind, name: &'a str },
    /// `framework=` on a platform other than macOS (Reference: "only valid for macOS targets").
    FrameworkOffMac { name: &'a str },
    /// A name whose library is an open question of the owner's, quoted in `question`.
    Undecided { name: &'a str, question: &'static str },
}

/// The question `stdc++` on Linux waits on (NATIVE.md 3.5).
const STDCXX_QUESTION: &str = "toolchain-c.md ships a static libc++, but rocksdb asks for `stdc++`: link the system \
     libstdc++.so.6, or map `stdc++` to the shipped libc++? (owner's decision, NATIVE.md 3.5)";

/// Linux's (glibc's) table: the name as written, then the soname (NATIVE.md 3.5).
const LINUX: &[(&str, &str)] = &[
    ("c", "libc.so.6"),
    ("pthread", "libc.so.6"),
    ("dl", "libc.so.6"),
    ("rt", "libc.so.6"),
    ("util", "libc.so.6"),
    ("m", "libm.so.6"),
    ("gcc_s", "libgcc_s.so.1"),
];

/// Where the SDK keeps the stubs of `-l<N>`, relative to its root.
const MACOS_LIBRARIES: &str = "usr/lib";
/// Where the SDK keeps the stubs of `-framework <N>`, relative to its root.
const MACOS_FRAMEWORKS: &str = "System/Library/Frameworks";

/// A library resolved to the install name its load command carries (a soname on Linux): made
/// only by [`source`] (Linux) or [`StubPath::linked`] (macOS, from the SDK's stub).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Linked<'a> {
    library: Library<'a>,
    platform: Platform,
    install: &'a str,
}

impl<'a> Linked<'a> {
    /// The library as declared.
    pub fn library(&self) -> Library<'a> {
        self.library
    }

    /// The platform it was resolved for.
    pub fn platform(&self) -> Platform {
        self.platform
    }

    /// The install name (macOS) or soname (Linux): the text a load command holds.
    pub fn install(&self) -> &'a str {
        self.install
    }
}

/// Where a library's install name comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source<'a> {
    /// Known without a read (glibc's sonames on Linux).
    Linked(Linked<'a>),
    /// Stated by the SDK's stub at this path (macOS).
    Stub(StubPath<'a>),
    /// Stated by the shared library a linker finds for `-l<N>` (Linux, a name outside glibc's
    /// table): its `DT_SONAME` ([`SharedPath`]).
    Shared(SharedPath<'a>),
}

impl<'a> Source<'a> {
    /// The library as declared.
    pub fn library(&self) -> Library<'a> {
        match self {
            Source::Linked(linked) => linked.library,
            Source::Stub(at) => at.library,
            Source::Shared(at) => at.library,
        }
    }
}

/// The folders, under the Linux sysroot's root, a link searches for `lib<N>.so`, in order: the
/// multiarch folders of Debian's layout, then the 64-bit folders of Fedora's, then the plain
/// ones (Arch's, and the rest). GNU ld's default search path for a 64-bit Linux target
/// (`ld --verbose`, `SEARCH_DIR`) holds these less `/usr/local`, left out so a library the
/// distribution does not own never enters an image by accident (a refusal names the folders).
pub fn linux_library_folders(platform: Platform) -> &'static [&'static str] {
    match platform {
        Platform::LinuxX86_64 => &["usr/lib/x86_64-linux-gnu", "lib/x86_64-linux-gnu", "usr/lib64", "lib64", "usr/lib", "lib"],
        Platform::LinuxArm64 => &["usr/lib/aarch64-linux-gnu", "lib/aarch64-linux-gnu", "usr/lib64", "lib64", "usr/lib", "lib"],
        Platform::MacosArm64 => &[],
    }
}

/// `-l<N>` on Linux for a name outside glibc's table: the file `lib<N>.so` a linker finds in
/// the first of [`linux_library_folders`] holding one of the platform's machine, and the
/// soname that file states (gABI "Dynamic Section": `DT_SONAME`, what the output's
/// `DT_NEEDED` carries), read by the caller ([`SharedPath::read`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SharedPath<'a> {
    library: Library<'a>,
    platform: Platform,
}

/// What one file found for a [`SharedPath`] says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SharedRead<'a> {
    /// A shared library of the platform's machine: the library, linked.
    Linked(Linked<'a>),
    /// A shared library of another machine: a linker skips it and searches on ("skipping
    /// incompatible").
    OtherMachine { machine: u16 },
    /// A GNU linker script standing for the library (`INPUT(libncursesw.so.6)`): the one file it
    /// names, an absolute path or a bare file name searched for through the same folders.
    Names(crate::ld_script::ScriptInput<'a>),
}

/// Why a file found for a [`SharedPath`] gives no soname.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SharedError {
    /// Neither a shared library nor a linker script the reader takes.
    Script(crate::ld_script::ScriptError),
    /// A linker script naming other than exactly one input outside `AS_NEEDED`, or naming it by
    /// `-l`: each names more than one library's load command.
    ScriptInputs { inputs: u32 },
    /// The shared library's bytes break its format (blaze-native elf_dyn.rs).
    Read(crate::object::ReadError),
    /// The soname (or the file's name, standing for a missing one) is not UTF-8.
    NotText,
}

impl<'a> SharedPath<'a> {
    /// The library whose file this is.
    pub fn library(self) -> Library<'a> {
        self.library
    }

    /// The file's name in a folder: `lib<N>.so`.
    pub fn file(self) -> SharedFile<'a> {
        SharedFile(self.library)
    }

    /// What the file `name` (its name, the soname of last resort) whose bytes are `bytes` says.
    /// A shared library without `DT_SONAME` is linked by its file's name, as lld writes
    /// `DT_NEEDED` for one (`SharedFile::soName` defaults to the path's file name).
    pub fn read(self, name: &'a [u8], bytes: &'a [u8], alloc: blaze_own::Alloc<'a>) -> Result<SharedRead<'a>, SharedError> {
        if crate::elf_dyn::is_elf(bytes) {
            let shared = crate::elf_dyn::read(bytes, alloc).map_err(SharedError::Read)?;
            let want = match self.platform {
                Platform::LinuxX86_64 => crate::elf_dyn::EM_X86_64,
                Platform::LinuxArm64 => crate::elf_dyn::EM_AARCH64,
                Platform::MacosArm64 => return Err(SharedError::Read(crate::object::ReadError::WrongFormat { want: self.platform })),
            };
            if shared.machine != want {
                return Ok(SharedRead::OtherMachine { machine: shared.machine });
            }
            let soname = shared.soname.unwrap_or(name);
            let install = core::str::from_utf8(soname).map_err(|_| SharedError::NotText)?;
            return Ok(SharedRead::Linked(Linked { library: self.library, platform: self.platform, install }));
        }
        let entries = crate::ld_script::read(bytes, alloc).map_err(SharedError::Script)?;
        let mut named = entries.iter().filter(|e| !e.as_needed);
        match (named.next(), named.next()) {
            (Some(one), None) if !matches!(one.input, crate::ld_script::ScriptInput::Library(_)) => Ok(SharedRead::Names(one.input)),
            _ => Err(SharedError::ScriptInputs { inputs: u32::try_from(entries.len()).unwrap_or(u32::MAX) }),
        }
    }
}

/// A shared library's file name in a folder, as text ([`SharedPath::file`]).
#[derive(Clone, Copy)]
pub struct SharedFile<'a>(Library<'a>);

impl fmt::Display for SharedFile<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lib{}.so", self.0.name)
    }
}

/// The SDK's text stub of one library: [`StubPath::folder`] under the SDK's root, then
/// [`StubPath::file`] (its `Display`) under that folder.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StubPath<'a> {
    library: Library<'a>,
}

impl<'a> StubPath<'a> {
    /// The library whose stub this is.
    pub fn library(&self) -> Library<'a> {
        self.library
    }

    /// The folder under the SDK's root: `usr/lib` or `System/Library/Frameworks`.
    pub fn folder(&self) -> &'static str {
        match self.library.kind {
            LibraryKind::Dylib => MACOS_LIBRARIES,
            LibraryKind::Framework => MACOS_FRAMEWORKS,
        }
    }

    /// The stub's path under [`StubPath::folder`]: `lib<N>.tbd` or `<N>.framework/<N>.tbd`.
    pub fn file(&self) -> StubFile<'a> {
        StubFile(self.library)
    }

    /// The library linked as the stub `bytes` states (its install name, borrowed from them).
    pub fn linked(self, bytes: &'a [u8]) -> Result<Linked<'a>, TbdError> {
        let stub = tbd::read(bytes)?;
        Ok(Linked { library: self.library, platform: Platform::MacosArm64, install: stub.install_name })
    }
}

/// A stub's path under its folder, as text ([`StubPath::file`]).
#[derive(Clone, Copy)]
pub struct StubFile<'a>(Library<'a>);

impl fmt::Display for StubFile<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self.0.name;
        match self.0.kind {
            LibraryKind::Dylib => write!(f, "lib{name}.tbd"),
            LibraryKind::Framework => write!(f, "{name}.framework/{name}.tbd"),
        }
    }
}

impl fmt::Display for StubPath<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.folder(), self.file())
    }
}

/// A name that can be one file's name: not empty, no `/`, `\` or NUL, not `.` or `..`.
fn file_name_ok(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0'])
}

fn find(table: &[(&str, &'static str)], name: &str) -> Option<&'static str> {
    table.iter().find(|(written, _)| *written == name).map(|(_, path)| *path)
}

/// Where the install name of `library` on `platform` comes from, or why it has none.
pub fn source(platform: Platform, library: Library<'_>) -> Result<Source<'_>, LibraryError<'_>> {
    match (platform, library.kind) {
        (Platform::MacosArm64, kind) => {
            if !file_name_ok(library.name) {
                return Err(LibraryError::Name { kind, name: library.name });
            }
            Ok(Source::Stub(StubPath { library }))
        }
        (Platform::LinuxArm64 | Platform::LinuxX86_64, LibraryKind::Framework) => Err(LibraryError::FrameworkOffMac { name: library.name }),
        (Platform::LinuxArm64 | Platform::LinuxX86_64, LibraryKind::Dylib) => {
            if library.name == "stdc++" {
                return Err(LibraryError::Undecided { name: library.name, question: STDCXX_QUESTION });
            }
            match find(LINUX, library.name) {
                Some(soname) => Ok(Source::Linked(Linked { library, platform, install: soname })),
                None if file_name_ok(library.name) => Ok(Source::Shared(SharedPath { library, platform })),
                None => Err(LibraryError::Name { kind: library.kind, name: library.name }),
            }
        }
    }
}
