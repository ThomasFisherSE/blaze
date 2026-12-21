//! Thread-locals by index: the descriptor, row and table forms byte for byte (port27/tempo-run
//! THREADS.md, D2), in one home for the three that meet them: blaze-build's getter and ender
//! (`tls::index`, which re-exports these), blaze-emit's access sequence (`pass/tls_index.rs`)
//! and the launcher's run mode, which makes the descriptor and writes each row
//! (blaze-launch-rt `run_mode.rs`, "Thread-locals").
//!
//! - One run-wide DESCRIPTOR ([`DESC_BYTES`], 8-aligned): `key` (the pthread key), `root`
//!   (where a thread's table pointer lives, from the thread register; [`ROOT_OWN`] set = the
//!   Linux form, where the getter stores the root itself), `count` (rows written), `cap` (rows
//!   reserved, at most [`CAP`]), `vars` (the first row). Written by the launcher only; the
//!   getter and the access sequence read it.
//! - A `VarRow` ([`var_row`]): `size`, `align` (a power of two), `init`, `init_len` (at most
//!   `size`). Written once by the control thread before the first record naming its index is
//!   published.
//! - A thread's TABLE: `len`, `rounds`, `desc`, `root_at`, then `len` pointers from
//!   [`TABLE_SLOTS`], null until touched.

/// The descriptor's fields: byte offsets, and its size.
pub const DESC_KEY: i32 = 0;
pub const DESC_ROOT: i32 = 8;
pub const DESC_COUNT: i32 = 16;
pub const DESC_CAP: i32 = 24;
pub const DESC_VARS: i32 = 32;
pub const DESC_BYTES: usize = 40;

/// Bit 63 of the descriptor's `root`: the Linux form, where the root is the launcher's own
/// thread-local and the getter stores the table's address there itself. The other 63 bits are
/// the root's offset from the thread pointer as a 63-bit two's-complement number
/// ([`own_root`], [`own_root_offset`]): above the thread pointer on AArch64 (TLS variant 1,
/// so its access sequence clears the flag), below it on x86-64 (variant 2: the static TLS block
/// ends at the thread pointer, so the offset is negative and the access sequence sign-extends
/// the 63 bits).
pub const ROOT_OWN: u64 = 1 << 63;

/// The Linux form's `root` word for a root `offset` bytes from the thread pointer: [`ROOT_OWN`]
/// set, the offset in the 63 bits below it. `None` when the offset does not fit 63 bits (no
/// static TLS block is that far from its thread pointer; the caller refuses it by name).
pub const fn own_root(offset: i64) -> Option<u64> {
    let word = (offset as u64 & !ROOT_OWN) | ROOT_OWN;
    if own_root_offset(word) == offset { Some(word) } else { None }
}

/// The offset from the thread pointer a Linux-form `root` word holds ([`own_root`]): its low 63
/// bits, sign-extended.
pub const fn own_root_offset(root: u64) -> i64 {
    ((root << 1) as i64) >> 1
}

/// A `VarRow`'s fields: byte offsets, and its size.
pub const ROW_SIZE: i32 = 0;
pub const ROW_ALIGN: i32 = 8;
pub const ROW_INIT: i32 = 16;
pub const ROW_INIT_LEN: i32 = 24;
pub const ROW_BYTES: usize = 32;

/// A thread's table header: byte offsets; the slots start at [`TABLE_SLOTS`].
pub const TABLE_LEN: i32 = 0;
pub const TABLE_ROUNDS: i32 = 8;
pub const TABLE_DESC: i32 = 16;
pub const TABLE_ROOT_AT: i32 = 24;
pub const TABLE_SLOTS: i32 = 32;

/// The rows reserved at start: a thread-local past it is a typed refusal naming it.
pub const CAP: u64 = 65_536;

/// One `VarRow`, little-endian: `size`, `align`, `init`, `init_len`.
pub fn var_row(size: u64, align: u64, init: u64, init_len: u64) -> [u8; ROW_BYTES] {
    let mut row = [0u8; ROW_BYTES];
    let fields = [(ROW_SIZE, size), (ROW_ALIGN, align), (ROW_INIT, init), (ROW_INIT_LEN, init_len)];
    for (at, value) in fields {
        let at = at as usize;
        row[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    row
}

/// The descriptor's bytes, little-endian: `key`, `root`, `count`, `cap`, `vars`.
pub fn descriptor(key: u64, root: u64, count: u64, cap: u64, vars: u64) -> [u8; DESC_BYTES] {
    let mut desc = [0u8; DESC_BYTES];
    let fields = [(DESC_KEY, key), (DESC_ROOT, root), (DESC_COUNT, count), (DESC_CAP, cap), (DESC_VARS, vars)];
    for (at, value) in fields {
        let at = at as usize;
        desc[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    desc
}
