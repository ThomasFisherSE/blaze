//! The Linux form's `root` word (tls.rs `own_root`, `own_root_offset`): an offset above the
//! thread pointer (AArch64, TLS variant 1) and one below it (x86-64, variant 2) both come back
//! from the word, the flag is set, and an offset past 63 bits is refused rather than wrapped.

use crate::tls::{ROOT_OWN, own_root, own_root_offset};

#[test]
fn an_offset_on_either_side_of_the_thread_pointer_comes_back() {
    // An AArch64 launcher's root a little above `tpidr_el0`; an x86-64 one a little below `%fs`;
    // the ends of the 63 bits.
    for offset in [0x10, 0, -8, -0x2c8, (1 << 62) - 1, -(1 << 62)] {
        let word = own_root(offset).unwrap_or_else(|| panic!("{offset:#x} fits 63 bits"));
        assert_eq!(word & ROOT_OWN, ROOT_OWN, "{offset:#x}: the Linux form's flag");
        assert_eq!(own_root_offset(word), offset, "{offset:#x} read back from {word:#x}");
    }
    // A non-negative offset is the word with the flag cleared: AArch64's access sequence (`and`
    // with `!ROOT_OWN`) reads the same offset the decoder does.
    assert_eq!(own_root(0x10).map(|word| word & !ROOT_OWN), Some(0x10));
}

#[test]
fn an_offset_past_63_bits_is_refused() {
    assert_eq!(own_root(1 << 62), None);
    assert_eq!(own_root(-(1 << 62) - 1), None);
    assert_eq!(own_root(i64::MAX), None);
    assert_eq!(own_root(i64::MIN), None);
}
