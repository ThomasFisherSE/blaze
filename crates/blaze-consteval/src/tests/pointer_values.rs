//! Pointer-valued constants and statics: a value holding the address of a fn, of a static, of a
//! string literal or of a promoted constant is a word with a relocation naming that target
//! plus an offset (the Reference, "Constant evaluation": a constant may hold a pointer to a
//! static or a fn; "Type cast expressions": a fn item casts to a raw pointer, and a pointer
//! casts to another pointer type), through `as` casts between pointer types, and wrapped in
//! `AtomicPtr`-, `UnsafeCell`- and `NonNull`-shaped newtypes, arrays and structs. memchr's
//! x86-64 dispatch is `static FN: AtomicPtr<()> = AtomicPtr::new(detect as *mut ())`: the
//! `release` build of every program reaching it left `memchr_raw` an unbuilt stub, refused as
//! "a pointer used as an integer".
//!
//! The line, as rustc draws it: an address used as a number (`f as usize`, `p as usize`, a
//! pointer transmuted to an integer, arithmetic on one) is refused (`PointerAsInt`; rustc
//! "pointers cannot be cast to integers during const eval", and "unable to turn pointer into
//! integer" for a transmute); every pointer-to-pointer step keeps the relocation.
//!
//! Control (rule 23): with the `(FnDef, Ptr)` arm of code.rs `C::Cast` taken out, every
//! constant here made from `f as *mut ()` or `f as *const u8` is refused with
//! `PointerAsInt`.

use super::{refusal, world};
use crate::Refusal;
use crate::fixture::World;
use crate::record::DataTarget;

/// The pointer targets of `name`'s root allocation, by offset.
fn targets(w: &mut World, name: &str) -> std::vec::Vec<(u32, DataTarget)> {
    let r = w.eval(name).unwrap_or_else(|e| panic!("`{name}`: {:?}", e.refusal));
    r.data.allocs[0].relocs.iter().map(|x| (x.offset, x.target)).collect()
}

/// The fn item a `DataTarget::Fn` word of `name` names, read from the record's instances.
fn fn_item(w: &mut World, name: &str, target: DataTarget) -> blaze_typeck::ItemKey {
    let DataTarget::Fn(key) = target else { panic!("`{name}`: {target:?} is not a fn instance") };
    let r = w.eval(name).expect("evaluated above");
    r.fn_named(key).unwrap_or_else(|| panic!("`{name}`: its record does not name the instance its word holds")).instance.item
}

fn ptr_world() -> World {
    let mut w = world();
    w.plain_fn("detect", &[("x", "u32")], "u32", "{ x }");
    w.plain_fn("other", &[("x", "u32")], "u32", "{ x }");
    let cell = w.strukt("UnsafeCell", &[("value", "*mut ()")]);
    w.unsafe_cell_is(cell);
    w.strukt("AtomicPtr", &[("p", "UnsafeCell")]);
    w.const_fn("atomic_new", &[("p", "*mut ()")], "AtomicPtr", "{ AtomicPtr { p: UnsafeCell { value: p } } }");
    w.strukt("NonNull", &[("pointer", "*const u32")]);
    w.strukt("Table", &[("first", "*mut ()"), ("word", "&u32"), ("second", "fn(u32) -> u32")]);
    w.stat("WORD", "u32", "7");
    w
}

/// Prints `test tests::pointer_values::a_fn_item_cast_to_a_raw_pointer_names_its_fn ... ok`.
#[test]
fn a_fn_item_cast_to_a_raw_pointer_names_its_fn() {
    let mut w = ptr_world();
    w.stat("RAW", "*mut ()", "detect as *mut ()");
    w.konst("BYTE", "*const u8", "detect as *const u8");
    w.stat("VIA_FN_PTR", "*mut ()", "detect as fn(u32) -> u32 as *mut ()");
    w.stat("TRANSMUTED", "*mut ()", "transmute::<fn(u32) -> u32, *mut ()>(detect)");
    // memchr's `static FN: AtomicPtr<()> = AtomicPtr::new(detect as Fn)`.
    w.stat("FN", "AtomicPtr", "atomic_new(detect as *mut ())");
    w.stat("PAIR", "[*mut (); 2]", "[detect as *mut (), other as *mut ()]");
    w.build();
    let (detect, other) = (w.key("detect"), w.key("other"));
    for name in ["RAW", "BYTE", "VIA_FN_PTR", "TRANSMUTED", "FN"] {
        let t = targets(&mut w, name);
        assert_eq!(t.len(), 1, "`{name}`: one word, one relocation");
        assert_eq!(t[0].0, 0, "`{name}`: at offset 0");
        assert_eq!(fn_item(&mut w, name, t[0].1), detect, "`{name}`: the word names `detect`");
        let r = w.eval(name).expect("evaluated");
        assert_eq!(r.data.allocs[0].bytes.as_slice(), &[0; 8], "`{name}`: the addend is 0");
    }
    let pair = targets(&mut w, "PAIR");
    assert_eq!(pair.iter().map(|&(at, _)| at).collect::<std::vec::Vec<u32>>(), [0, 8], "two words");
    assert_eq!((fn_item(&mut w, "PAIR", pair[0].1), fn_item(&mut w, "PAIR", pair[1].1)), (detect, other));
    // A static holding an `UnsafeCell` is written in place: its one allocation is mutable.
    assert!(w.eval("FN").expect("FN").data.allocs[0].mutable, "`FN`'s cell is the static's own memory");
}

/// Prints `test tests::pointer_values::addresses_of_statics_literals_and_promoted_constants ... ok`.
#[test]
fn addresses_of_statics_literals_and_promoted_constants() {
    let mut w = ptr_world();
    w.stat("REF", "&u32", "&WORD");
    w.stat("BYTE", "*const u8", "&WORD as *const u32 as *const u8");
    w.stat("NN", "NonNull", "NonNull { pointer: &WORD as *const u32 }");
    w.stat("LIT", "*const u8", "\"abc\" as *const str as *const u8");
    w.stat("PROMOTED", "*const u32", "&9u32 as *const u32");
    w.stat("TABLE", "Table", "Table { first: detect as *mut (), word: &WORD, second: other }");
    w.build();
    let word = w.key("WORD");
    for name in ["REF", "BYTE", "NN"] {
        assert_eq!(targets(&mut w, name), [(0, DataTarget::Static(word))], "`{name}`: the static's address");
    }
    for (name, bytes) in [("LIT", &b"abc"[..]), ("PROMOTED", &[9, 0, 0, 0][..])] {
        assert_eq!(targets(&mut w, name), [(0, DataTarget::Local(1))], "`{name}`: its own data allocation");
        assert_eq!(w.eval(name).expect(name).data.allocs[1].bytes.as_slice(), bytes, "`{name}`: the data it points to");
    }
    let table = targets(&mut w, "TABLE");
    assert_eq!(table.len(), 3, "three pointer fields: {table:?}");
    let detect = w.key("detect");
    let other = w.key("other");
    let fns: std::vec::Vec<_> = table.iter().filter(|(_, t)| matches!(t, DataTarget::Fn(_))).map(|&(_, t)| fn_item(&mut w, "TABLE", t)).collect();
    assert_eq!(fns.len(), 2, "two fn words");
    assert!(fns.contains(&detect) && fns.contains(&other), "`detect` and `other`: {fns:?}");
    assert!(table.iter().any(|&(_, t)| t == DataTarget::Static(word)), "`&WORD`");
}

/// An address read as a number stays refused, as rustc refuses it: "pointers cannot be cast to
/// integers during const eval" (`as`), "unable to turn pointer into integer" (a transmute).
/// Prints `test tests::pointer_values::an_address_as_a_number_is_refused ... ok`.
#[test]
fn an_address_as_a_number_is_refused() {
    let mut w = ptr_world();
    w.konst("FN_AS_INT", "usize", "detect as usize");
    w.konst("RAW_AS_INT", "usize", "detect as *mut () as usize");
    w.konst("STATIC_AS_INT", "usize", "&WORD as *const u32 as usize");
    w.konst("TRANSMUTED_INT", "usize", "transmute::<*const u32, usize>(&WORD as *const u32)");
    w.konst("FN_TRANSMUTED_INT", "usize", "transmute::<fn(u32) -> u32, usize>(detect)");
    w.build();
    for name in ["FN_AS_INT", "RAW_AS_INT", "STATIC_AS_INT", "TRANSMUTED_INT", "FN_TRANSMUTED_INT"] {
        assert_eq!(refusal(&mut w, name), std::format!("{:?}", Refusal::PointerAsInt), "`{name}`");
    }
}
