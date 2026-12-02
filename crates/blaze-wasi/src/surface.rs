//! The import surface of a guest of blaze's std, each call's type written once: WASI preview 1
//! ([`PREVIEW1`], under [`W32`]'s and [`W64`]'s modules) and the seed's own calls
//! ([`seed::Call`], module `blaze_seed`, 64-bit only).
//!
//! **The class this guards.** Wasmtime instantiates a module only when every import it names
//! is defined, so an import a host leaves out fails the whole module at load, whether or not
//! the guest would ever call it: logos-derive 0.16.1 links std's `fs::create_dir`
//! (`blaze_seed.create_dir`) and no macro of it ran (2026-12-02); napi-derive 3.5.2 the same
//! for `path_unlink_file` (2026-11-21). So every host that runs a module of blaze's std defines
//! the whole surface: each call it grants served, each other one refused at the call
//! ([`define_errno`], or a trap naming what was refused), never left out.
//!
//! **Where it is checked.** tests.rs reads every `#[link(wasm_import_module = ...)]` block of
//! these modules in the tree (the wasip1 crate, library/wasi_rt, blaze-mem, blaze-graph) and
//! checks each declaration's name and type against this table, so the wasm side cannot grow a
//! call the table lacks. Each host's tests instantiate [`importing_the_whole_surface`] against
//! its linker, so a host cannot lack a call the table has. A host decides each seed call by an
//! exhaustive `match` on [`seed::Call`], so a new one does not build until every host says what
//! it does.

use alloc::vec::Vec;

use wasmtime::{Caller, Engine, FuncType, Linker, Val, ValType};

use crate::{
    Embed, Errno, Pointers, Stop, W32, W64, Width,
    layout::{Halt, range},
    seed,
};

/// A value type of an imported call as its declaration names it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty {
    /// A descriptor, a flag, an `errno`, a clock id.
    I32,
    /// A time, an offset, a right, a cookie, a fiber.
    I64,
    /// A pointer or a size (`usize`): an `i32` at [`W32`], an `i64` at [`W64`].
    Ptr,
}

impl Ty {
    /// The wasm type at pointer width `W`.
    pub fn at<W: Pointers>(self) -> ValType {
        match self {
            Ty::I32 => ValType::I32,
            Ty::I64 => ValType::I64,
            Ty::Ptr if W::BYTES == 8 => ValType::I64,
            Ty::Ptr => ValType::I32,
        }
    }
}

/// A call's type: what it takes and what it answers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signature {
    pub params: &'static [Ty],
    pub results: &'static [Ty],
}

impl Signature {
    /// The function type at pointer width `W`.
    pub fn func_type<W: Pointers>(&self, engine: &Engine) -> FuncType {
        FuncType::new(
            engine,
            self.params.iter().map(|ty| ty.at::<W>()),
            self.results.iter().map(|ty| ty.at::<W>()),
        )
    }

    /// Whether it answers one `i32`: an `errno`, which a refusal can be.
    pub fn answers_errno(&self) -> bool {
        self.results == [Ty::I32]
    }
}

const fn sig(params: &'static [Ty], results: &'static [Ty]) -> Signature {
    Signature { params, results }
}

use Ty::{I32 as I, I64 as L, Ptr as P};

/// An `errno` answer.
const E: &[Ty] = &[I];

/// The whole of WASI preview 1 (`wasi_snapshot_preview1.witx`), each call with its type as the
/// wasip1 crate declares it (library/vendor/wasip1, `lib_generated.rs`).
pub const PREVIEW1: [(&str, Signature); 46] = [
    ("args_get", sig(&[P, P], E)),
    ("args_sizes_get", sig(&[P, P], E)),
    ("clock_res_get", sig(&[I, P], E)),
    ("clock_time_get", sig(&[I, L, P], E)),
    ("environ_get", sig(&[P, P], E)),
    ("environ_sizes_get", sig(&[P, P], E)),
    ("fd_advise", sig(&[I, L, L, I], E)),
    ("fd_allocate", sig(&[I, L, L], E)),
    ("fd_close", sig(&[I], E)),
    ("fd_datasync", sig(&[I], E)),
    ("fd_fdstat_get", sig(&[I, P], E)),
    ("fd_fdstat_set_flags", sig(&[I, I], E)),
    ("fd_fdstat_set_rights", sig(&[I, L, L], E)),
    ("fd_filestat_get", sig(&[I, P], E)),
    ("fd_filestat_set_size", sig(&[I, L], E)),
    ("fd_filestat_set_times", sig(&[I, L, L, I], E)),
    ("fd_pread", sig(&[I, P, P, L, P], E)),
    ("fd_prestat_dir_name", sig(&[I, P, P], E)),
    ("fd_prestat_get", sig(&[I, P], E)),
    ("fd_pwrite", sig(&[I, P, P, L, P], E)),
    ("fd_read", sig(&[I, P, P, P], E)),
    ("fd_readdir", sig(&[I, P, P, L, P], E)),
    ("fd_renumber", sig(&[I, I], E)),
    ("fd_seek", sig(&[I, L, I, P], E)),
    ("fd_sync", sig(&[I], E)),
    ("fd_tell", sig(&[I, P], E)),
    ("fd_write", sig(&[I, P, P, P], E)),
    ("path_create_directory", sig(&[I, P, P], E)),
    ("path_filestat_get", sig(&[I, I, P, P, P], E)),
    ("path_filestat_set_times", sig(&[I, I, P, P, L, L, I], E)),
    ("path_link", sig(&[I, I, P, P, I, P, P], E)),
    ("path_open", sig(&[I, I, P, P, I, L, L, I, P], E)),
    ("path_readlink", sig(&[I, P, P, P, P, P], E)),
    ("path_remove_directory", sig(&[I, P, P], E)),
    ("path_rename", sig(&[I, P, P, I, P, P], E)),
    ("path_symlink", sig(&[P, P, I, P, P], E)),
    ("path_unlink_file", sig(&[I, P, P], E)),
    ("poll_oneoff", sig(&[P, P, P, P], E)),
    ("proc_exit", sig(&[I], &[])),
    ("proc_raise", sig(&[I], E)),
    ("random_get", sig(&[P, P], E)),
    ("sched_yield", sig(&[], E)),
    ("sock_accept", sig(&[I, I, P], E)),
    ("sock_recv", sig(&[I, P, P, I, P, P], E)),
    ("sock_send", sig(&[I, P, P, I, P], E)),
    ("sock_shutdown", sig(&[I, I], E)),
];

/// The preview 1 call `name`'s type, or `None` for a name preview 1 has not.
pub fn preview1(name: &str) -> Option<Signature> {
    PREVIEW1.iter().find(|(it, _)| *it == name).map(|(_, sig)| *sig)
}

/// The seed's call `call`'s type (pointers and sizes at [`W64`], the only width it has).
pub(crate) const fn seed_signature(call: seed::Call) -> Signature {
    use seed::Call::*;
    match call {
        AbiVersion => sig(&[], E),
        CreateDir | RemoveDir | Unlink => sig(&[P, P], E),
        Decommit => sig(&[P, P], &[]),
        FdSetTimes => sig(&[I, L, L], E),
        FiberDrop => sig(&[L], &[]),
        FiberNew => sig(&[P, P, P], &[L]),
        FiberResume => sig(&[L], E),
        FiberSuspend => sig(&[], &[]),
        HardLink | Rename | Symlink => sig(&[P, P, P, P], E),
        Pread | Pwrite => sig(&[I, P, P, L, P], E),
        SetLen => sig(&[I, L], E),
        SetTimes => sig(&[P, P, I, L, L], E),
        Sync => sig(&[I, I], E),
    }
}

/// Defines `name` under `module` in `l`, of type `sig` at pointer width `W`, answering `errno`
/// to every call without reading its arguments: how a host refuses a call it grants nothing,
/// so a module that imports it still loads and the guest sees the call fail as the Rust API
/// does for a denied operation (`EPERM` is `io::ErrorKind::PermissionDenied`). A call that
/// answers no `i32` has no `errno` to give: refused here, before any guest runs.
pub fn define_errno<W: Pointers, T: 'static>(
    l: &mut Linker<T>,
    module: &str,
    name: &str,
    sig: Signature,
    errno: Errno,
) -> wasmtime::Result<()> {
    if !sig.answers_errno() {
        // alloc: error path, once at the host's start
        return Err(wasmtime::Error::msg(alloc::format!(
            "`{module}.{name}` answers {:?}, not an errno: a refusal of it must stop the guest",
            sig.results
        )));
    }
    let code = i32::from(errno.0);
    let ty = sig.func_type::<W>(l.engine());
    l.func_new(module, name, ty, move |_: Caller<'_, T>, _: &[Val], results: &mut [Val]| {
        results[0] = Val::I32(code);
        Ok(())
    })?;
    Ok(())
}

/// Defines `name` under `module` in `l`, of type `sig` at pointer width `W`, stopping the guest
/// at any call of it with a [`Stop`] naming the call and `why`: how a host refuses a call that
/// has no `errno` to answer (a fiber). The embedder's error names the guest before it.
pub fn define_stop<W: Pointers, T: Embed>(
    l: &mut Linker<T>,
    module: &'static str,
    name: &'static str,
    sig: Signature,
    why: &'static str,
) -> wasmtime::Result<()> {
    let ty = sig.func_type::<W>(l.engine());
    l.func_new(module, name, ty, move |mut c: Caller<'_, T>, _: &[Val], _: &mut [Val]| {
        // alloc: error path, once per guest
        T::with(&mut c, |_, _| Err(Stop(alloc::format!("called `{module}.{name}`: {why}"))))
    })?;
    Ok(())
}

/// Defines the seed's `decommit` in `l` by zeroing the range: all it promises the guest (the
/// range reads zeros after), on the guest's own memory, which no sandbox grants or withholds.
/// A range outside the memory stops the guest, naming it.
pub fn define_decommit_zeroing<T: Embed>(l: &mut Linker<T>) -> wasmtime::Result<()> {
    const CALL: &str = seed::Call::Decommit.name();
    l.func_wrap(seed::MODULE, CALL, |mut c: Caller<'_, T>, ptr: u64, len: u64| {
        T::with(&mut c, |mem, _| {
            let at = range(mem.len(), ptr, len).map_err(|fault| Stop::from(Halt::Fault { call: CALL, fault }))?;
            mem[at].fill(0);
            Ok(())
        })
    })?;
    Ok(())
}

/// A module that imports the whole surface, each call at its type, and does nothing else:
/// preview 1 under [`W32::MODULE`] and [`W64::MODULE`], and every [`seed::Call`] under
/// [`seed::MODULE`]. A host's test instantiates it against its linker
/// (`Linker::instantiate_pre`): Wasmtime then names any call the host leaves out or defines at
/// another type.
pub fn importing_the_whole_surface() -> Vec<u8> {
    let mut imports: Vec<(&str, &str, Vec<ValType>, Vec<ValType>)> = Vec::new(); // alloc: a test module, once
    let types_of = |sig: &Signature, wide: bool| {
        let at = |ty: &Ty| if wide { ty.at::<W64>() } else { ty.at::<W32>() };
        (sig.params.iter().map(at).collect::<Vec<_>>(), sig.results.iter().map(at).collect::<Vec<_>>())
    };
    for (module, wide) in [(W32::MODULE, false), (W64::MODULE, true)] {
        for (name, sig) in &PREVIEW1 {
            let (params, results) = types_of(sig, wide);
            imports.push((module, name, params, results));
        }
    }
    for call in seed::Call::ALL {
        let (params, results) = types_of(&call.signature(), true);
        imports.push((seed::MODULE, call.name(), params, results));
    }
    let mut out = Vec::new(); // alloc: as above
    out.extend_from_slice(b"\0asm\x01\0\0\0");
    let mut types = Vec::new(); // alloc: as above
    uleb(imports.len() as u64, &mut types);
    for (_, _, params, results) in &imports {
        types.push(0x60);
        for list in [params, results] {
            uleb(list.len() as u64, &mut types);
            types.extend(list.iter().map(|ty| if matches!(ty, ValType::I64) { 0x7e } else { 0x7f }));
        }
    }
    section(1, &types, &mut out);
    let mut section_2 = Vec::new(); // alloc: as above
    uleb(imports.len() as u64, &mut section_2);
    for (index, (module, name, _, _)) in imports.iter().enumerate() {
        for text in [module, name] {
            uleb(text.len() as u64, &mut section_2);
            section_2.extend_from_slice(text.as_bytes());
        }
        section_2.push(0x00);
        uleb(index as u64, &mut section_2);
    }
    section(2, &section_2, &mut out);
    out
}

fn section(id: u8, body: &[u8], out: &mut Vec<u8>) {
    out.push(id);
    uleb(body.len() as u64, out);
    out.extend_from_slice(body);
}

fn uleb(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}
