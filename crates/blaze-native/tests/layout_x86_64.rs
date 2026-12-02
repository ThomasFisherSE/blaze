//! `blaze_native::layout::lay` for Linux x86-64 objects, built as values (what the ELF reader
//! gives for `EM_X86_64`). Each expectation is the System V AMD64 psABI's: a pc-relative field
//! holds `dest + A - P` (A is `-4` for a field its instruction ends with), `R_X86_64_PLT32` reaches
//! a function outside the image through its PLT entry (here a stub `jmp *cell(%rip)`),
//! `GOTPCREL` reaches the GOT entry of its target, B.2's relaxation of `mov foo@GOTPCREL(%rip)`
//! to `lea foo(%rip)`, and the TLS models of "ELF Handling For Thread-Local Storage" (Drepper,
//! 4.3 for x86-64: `tls_index` pairs for general and local dynamic, a `TPOFF64` cell for
//! initial exec). Without the x86-64 layout: every one of these refuses.

use blaze_native::image::{FixTo, Image, Region, TlsReloc};
use blaze_native::layout::{Far, Layout, LayoutError, Reach, lay};
use blaze_native::object::{Bind, Def, Object, Reloc, RelocKind, RelocTo, Section, SectionKind, Symbol};
use blaze_native::resolve::{Input, InputKind, Origin, Plan, Pulled, Resolution};
use blaze_own::{AVec, Alloc, Vec};

const ORIGIN: Origin<'static> = Origin { package: "t@0.1.0", file: "libt.a" };

fn a() -> Alloc<'static> {
    Alloc::global()
}

fn bytes(parts: &[&[u8]]) -> &'static [u8] {
    let mut b: AVec<'static, u8> = Vec::new_in(a());
    for p in parts {
        b.extend_from_slice(p);
    }
    b.leak_static()
}

fn section(name: &'static [u8], kind: SectionKind, align_log2: u8, data: &'static [u8], relocs: core::ops::Range<u32>) -> Section<'static> {
    Section { segment: b"", name, kind, align_log2, bytes: data, size: data.len() as u64, relocs }
}

fn zero_section(name: &'static [u8], kind: SectionKind, align_log2: u8, size: u64) -> Section<'static> {
    Section { segment: b"", name, kind, align_log2, bytes: &[], size, relocs: 0..0 }
}

fn sym(name: &'static [u8], def: Def, bind: Bind) -> Symbol<'static> {
    Symbol { name, def, bind, hidden: false }
}

fn reloc(section: u32, offset: u32, kind: RelocKind, symbol: u32, addend: i64) -> Reloc {
    Reloc { section, offset, kind, to: RelocTo::Symbol(symbol), addend }
}

fn object(sections: &[Section<'static>], symbols: &[Symbol<'static>], relocs: &[Reloc]) -> Object<'static> {
    let mut s = Vec::new_in(a());
    for x in sections {
        s.push(Section { segment: x.segment, name: x.name, kind: x.kind, align_log2: x.align_log2, bytes: x.bytes, size: x.size, relocs: x.relocs.clone() });
    }
    let mut y = Vec::new_in(a());
    for x in symbols {
        y.push(Symbol { name: x.name, def: x.def, bind: x.bind, hidden: x.hidden });
    }
    let mut r = Vec::new_in(a());
    r.extend_from_slice(relocs);
    Object { sections: s, symbols: y, relocs: r, unwind: Vec::new_in(a()), groups: Vec::new_in(a()) }
}

fn plan(object: Object<'static>, names: &[(&'static [u8], Resolution)], words: &[&'static [u8]], imports: &[&'static [u8]]) -> Plan<'static> {
    let mut n = Vec::new_in(a());
    n.extend_from_slice(names);
    n.sort_unstable_by(|x: &(&[u8], Resolution), y| x.0.cmp(y.0));
    let mut w = Vec::new_in(a());
    w.extend_from_slice(words);
    let mut i = Vec::new_in(a());
    i.extend_from_slice(imports);
    Plan {
        objects: Vec::from_array_in([Pulled { input: 0, member: 0, name: b"one.o", object }], a()),
        names: n,
        words: w,
        imports: i,
        dropped: Vec::new_in(a()),
        libraries: Vec::new_in(a()),
    }
}

fn inputs() -> [Input<'static>; 1] {
    [Input { from: ORIGIN, bytes: &[], kind: InputKind::Archive { whole: false } }]
}

fn laid(plan: &Plan<'static>) -> Image<'static> {
    match lay(plan, &inputs(), Layout::LINUX_X86_64, a()) {
        Ok(image) => image,
        Err(e) => panic!("lay refused: {e:?}"),
    }
}

fn region(image: &Image<'_>, region: Region) -> (u64, u64) {
    let p = image.region(region).expect("every region is listed");
    (p.at, p.len)
}

fn byte(image: &Image<'_>, addr: u64) -> u8 {
    image.bytes[(addr - image.file_start) as usize]
}

fn disp(image: &Image<'_>, addr: u64) -> i32 {
    let i = (addr - image.file_start) as usize;
    i32::from_le_bytes(image.bytes[i..i + 4].try_into().expect("four bytes"))
}

/// Where a rel32 field at `field` of an instruction ending at `end` points.
fn dest(image: &Image<'_>, field: u64, end: u64) -> u64 {
    end.wrapping_add(disp(image, field) as i64 as u64)
}

/// Where the stub at `stub` jumps through (its `jmp *disp32(%rip)` cell).
fn stub_cell(image: &Image<'_>, stub: u64) -> u64 {
    assert_eq!((byte(image, stub), byte(image, stub + 1)), (0xFF, 0x25), "a stub is `jmp *disp32(%rip)`");
    assert_eq!((byte(image, stub + 6), byte(image, stub + 7)), (0xCC, 0xCC), "then two int3");
    dest(image, stub + 2, stub + 6)
}

const CALL: [u8; 5] = [0xE8, 0, 0, 0, 0];
const MOV_RAX_RIP: [u8; 7] = [0x48, 0x8B, 0x05, 0, 0, 0, 0];
const CALL_RIP: [u8; 6] = [0xFF, 0x15, 0, 0, 0, 0];

/// psABI: `R_X86_64_PLT32` to a Rust word and to an import goes through a stub reading the
/// word or the import's GOT entry; `R_X86_64_REX_GOTPCRELX` on a `mov` of a place of the image
/// is relaxed to `lea` of the place (no GOT entry, no fixup); on an import or a Rust word the
/// `mov` reads its GOT entry or word; a `call *foo@GOTPCREL(%rip)` (opcode `ff`) is not the
/// relaxed `mov` and reads a GOT entry rebased to the place. Gaps in the code are `int3`.
/// Prints `x86_64_calls_and_got_loads: ...`.
#[test]
fn x86_64_calls_and_got_loads() {
    let code = bytes(&[&CALL, &CALL, &MOV_RAX_RIP, &MOV_RAX_RIP, &MOV_RAX_RIP, &CALL_RIP, &[0xC3]]);
    assert_eq!(code.len(), 38);
    let data = bytes(&[&[0u8; 8]]);
    let gotpcrelx = RelocKind::GotPcRel32 { relax: true };
    let p = plan(
        object(
            &[section(b".text.f", SectionKind::Code, 4, code, 0..6), section(b".data.counter", SectionKind::Data, 3, data, 6..6)],
            &[sym(b"rust_cb", Def::Undefined, Bind::Global), sym(b"puts", Def::Undefined, Bind::Global), sym(b"counter", Def::In { section: 1, offset: 0 }, Bind::Global)],
            &[
                reloc(0, 1, RelocKind::Branch32, 0, -4),
                reloc(0, 6, RelocKind::Branch32, 1, -4),
                reloc(0, 13, gotpcrelx, 2, -4),
                reloc(0, 20, gotpcrelx, 1, -4),
                reloc(0, 27, gotpcrelx, 0, -4),
                reloc(0, 33, gotpcrelx, 2, -4),
            ],
        ),
        &[
            (b"counter", Resolution::Defined { object: 0, symbol: 2 }),
            (b"puts", Resolution::Import { index: 0, weak: false }),
            (b"rust_cb", Resolution::Rust { word: 0 }),
        ],
        &[b"rust_cb"],
        &[b"puts"],
    );
    let image = laid(&p);
    let (text, text_len) = region(&image, Region::Text);
    let (words, _) = region(&image, Region::Words);
    let (got, got_len) = region(&image, Region::Got);
    let counter = image.exports.iter().find(|e| e.0 == b"counter").expect("counter is exported").1;

    let rust_stub = dest(&image, text + 1, text + 5);
    let puts_stub = dest(&image, text + 6, text + 10);
    assert!(rust_stub >= text + 38 && rust_stub % 8 == 0 && puts_stub + 8 <= text + text_len, "the stubs follow the code, 8-aligned");
    assert_eq!(stub_cell(&image, rust_stub), words, "a call to Rust jumps through its word");
    let puts_cell = stub_cell(&image, puts_stub);
    assert!(puts_cell >= got && puts_cell + 8 <= got + got_len, "a call to an import jumps through its GOT entry");
    assert!(image.fixups.contains(&blaze_native::image::Fixup { at: puts_cell, to: FixTo::Import { index: 0, addend: 0 } }));
    for gap in text + 38..rust_stub {
        assert_eq!(byte(&image, gap), 0xCC, "the gap before the stubs is int3");
    }

    assert_eq!(byte(&image, text + 11), 0x8D, "mov counter@GOTPCREL(%rip) is relaxed to lea");
    assert_eq!(dest(&image, text + 13, text + 17), counter, "the lea reaches counter itself");
    assert_eq!(byte(&image, text + 18), 0x8B, "an import's GOT load stays a load");
    assert_eq!(dest(&image, text + 20, text + 24), puts_cell, "and reads puts's GOT entry");
    assert_eq!(dest(&image, text + 27, text + 31), words, "a GOT load of a Rust name reads its word");
    let call_cell = dest(&image, text + 33, text + 37);
    assert_eq!(byte(&image, text + 31), 0xFF, "an indirect call is not the relaxed mov");
    assert!(image.fixups.contains(&blaze_native::image::Fixup { at: call_cell, to: FixTo::rebase(counter) }), "its GOT entry is counter, rebased");
    assert_eq!(got_len, 16, "two GOT entries: puts and the indirect call's counter; the relaxed load has none");
    println!("x86_64_calls_and_got_loads: stubs at {rust_stub:#x}, {puts_stub:#x}; lea of counter {counter:#x}; GOT {got:#x}+{got_len}");
}

/// Drepper 4.3.4 and psABI: general dynamic (`lea x@tlsgd(%rip), %rdi; call __tls_get_addr`) reads
/// a `tls_index` pair of the variable (module id, offset), local dynamic (`lea x@tlsld(%rip)`)
/// the module's own pair (offset 0) with each variable's `x@dtpoff` in the instruction, and
/// initial exec (`mov x@gottpoff(%rip)`) a `TPOFF64` cell. The variable here is the second of
/// the template (after 4 bytes of `.tdata`), so its offset is 4. Local exec (`TPOFF32`) is
/// refused: the image is also loaded as a shared object. Prints `x86_64_thread_locals: ...`.
#[test]
fn x86_64_thread_locals() {
    let code = bytes(&[
        &[0x66, 0x48, 0x8D, 0x3D, 0, 0, 0, 0], // 0: lea tz@tlsgd(%rip), %rdi
        &[0x66, 0x66, 0x48, 0xE8, 0, 0, 0, 0], // 8: call __tls_get_addr@PLT
        &[0x48, 0x8D, 0x3D, 0, 0, 0, 0],       // 16: lea tz@tlsld(%rip), %rdi
        &CALL,                                 // 23: call __tls_get_addr@PLT
        &[0x8B, 0x80, 0, 0, 0, 0],             // 28: mov tz@dtpoff(%rax), %eax
        &MOV_RAX_RIP,                          // 34: mov tz@gottpoff(%rip), %rax
        &[0xC3],                               // 41
    ]);
    let tdata = bytes(&[&7u32.to_le_bytes()]);
    let sections = [section(b".text", SectionKind::Code, 4, code, 0..6), section(b".tdata.tv", SectionKind::ThreadData, 2, tdata, 6..6), zero_section(b".tbss.tz", SectionKind::ThreadZero, 2, 4)];
    let symbols = [
        sym(b"tz", Def::In { section: 2, offset: 0 }, Bind::Global),
        sym(b"__tls_get_addr", Def::Undefined, Bind::Global),
        sym(b"tv", Def::In { section: 1, offset: 0 }, Bind::Global),
    ];
    let names = [
        (&b"__tls_get_addr"[..], Resolution::Import { index: 0, weak: false }),
        (&b"tv"[..], Resolution::Defined { object: 0, symbol: 2 }),
        (&b"tz"[..], Resolution::Defined { object: 0, symbol: 0 }),
    ];
    let relocs = [
        reloc(0, 4, RelocKind::TlsGd32, 0, -4),
        reloc(0, 12, RelocKind::Branch32, 1, -4),
        reloc(0, 19, RelocKind::TlsLd32, 0, -4),
        reloc(0, 24, RelocKind::Branch32, 1, -4),
        reloc(0, 30, RelocKind::DtpOff32, 0, 0),
        reloc(0, 37, RelocKind::GotTpOff32, 0, -4),
    ];
    let p = plan(object(&sections, &symbols, &relocs), &names, &[], &[b"__tls_get_addr"]);
    let image = laid(&p);
    let (text, _) = region(&image, Region::Text);
    let gd = dest(&image, text + 4, text + 8);
    let ld = dest(&image, text + 19, text + 23);
    let ie = dest(&image, text + 37, text + 41);
    let mut tls: std::vec::Vec<TlsReloc> = image.tls.iter().copied().collect();
    tls.sort_unstable_by_key(|t| t.got_at());
    let mut want = std::vec![TlsReloc::Module { got_at: gd, offset: 4 }, TlsReloc::Module { got_at: ld, offset: 0 }, TlsReloc::TpRel { got_at: ie, offset: 4 }];
    want.sort_unstable_by_key(|t| t.got_at());
    assert_eq!(tls, want, "a pair for tz, the module's pair, and tz's TPOFF64 cell");
    assert_eq!(disp(&image, text + 30), 4, "tz@dtpoff is its offset in the template");
    let stub = dest(&image, text + 12, text + 16);
    assert_eq!(dest(&image, text + 24, text + 28), stub, "both calls reach __tls_get_addr's one stub");

    // Local exec: refused, naming the input.
    let le = [reloc(0, 4, RelocKind::TpOff32, 0, 0)];
    let le_sections = [section(b".text", SectionKind::Code, 4, code, 0..1), section(b".tdata.tv", SectionKind::ThreadData, 2, tdata, 1..1), zero_section(b".tbss.tz", SectionKind::ThreadZero, 2, 4)];
    let p = plan(object(&le_sections, &symbols, &le), &names, &[], &[b"__tls_get_addr"]);
    let refused = lay(&p, &inputs(), Layout::LINUX_X86_64, a()).err().expect("TPOFF32 is refused");
    assert_eq!(refused, LayoutError::TlsLocalExec { from: ORIGIN });
    println!("x86_64_thread_locals: gd pair {gd:#x}, ld pair {ld:#x}, ie cell {ie:#x}; TPOFF32 refused");
}

/// A relocation the layout does not apply is refused naming its psABI name, member, section,
/// offset and target (rule 3: never dropped); so is a 32-bit absolute one (`R_X86_64_32`),
/// which cannot hold a position-independent image's address. Prints the refusal.
#[test]
fn x86_64_unapplied_relocations_are_refused_by_name() {
    let code = bytes(&[&[0x90u8; 8]]);
    for (kind, reach) in [
        (RelocKind::Unsupported { code: 32, name: "R_X86_64_SIZE32" }, Reach::Unapplied { name: "R_X86_64_SIZE32" }),
        (RelocKind::Abs32, Reach::Abs32),
    ] {
        let p = plan(
            object(
                &[section(b".text.f", SectionKind::Code, 4, code, 0..1), section(b".data", SectionKind::Data, 3, bytes(&[&[0u8; 8]]), 1..1)],
                &[sym(b"counter", Def::In { section: 1, offset: 0 }, Bind::Global)],
                &[reloc(0, 2, kind, 0, 0)],
            ),
            &[(b"counter", Resolution::Defined { object: 0, symbol: 0 })],
            &[],
            &[],
        );
        let refused = lay(&p, &inputs(), Layout::LINUX_X86_64, a()).err().expect("refused");
        let LayoutError::OutOfRange(far) = refused else { panic!("{refused:?}") };
        assert_eq!(
            far,
            Far { kind, from: ORIGIN, member: b"one.o", segment: b"", section: b".text.f", offset: 2, symbol: b"counter", reach },
            "{far}"
        );
        println!("{far}");
    }
}

/// lld's `getPriority`: `.init_array.N` sections run by N, before every plain `.init_array`;
/// equal priorities keep the inputs' order. Three sections written plain, 200, 101 run 101, 200,
/// plain. Without the order: plain, 200, 101.
#[test]
fn init_array_priorities_run_in_order() {
    let code = bytes(&[&[0xC3, 0xC3, 0xC3]]);
    let p = plan(
        object(
            &[
                section(b".text", SectionKind::Code, 4, code, 0..0),
                section(b".init_array", SectionKind::InitPointers, 3, bytes(&[&[0u8; 8]]), 0..1),
                section(b".init_array.200", SectionKind::InitPointers, 3, bytes(&[&[0u8; 8]]), 1..2),
                section(b".init_array.101", SectionKind::InitPointers, 3, bytes(&[&[0u8; 8]]), 2..3),
            ],
            &[sym(b"plain", Def::In { section: 0, offset: 0 }, Bind::Local), sym(b"p200", Def::In { section: 0, offset: 1 }, Bind::Local), sym(b"p101", Def::In { section: 0, offset: 2 }, Bind::Local)],
            &[reloc(1, 0, RelocKind::Abs64, 0, 0), reloc(2, 0, RelocKind::Abs64, 1, 0), reloc(3, 0, RelocKind::Abs64, 2, 0)],
        ),
        &[],
        &[],
        &[],
    );
    let image = laid(&p);
    let (text, _) = region(&image, Region::Text);
    let (inits, inits_len) = region(&image, Region::Inits);
    assert_eq!((inits_len, image.inits), (24, 3));
    let at = |k: u64| image.fixups.iter().find(|f| f.at == inits + 8 * k).map(|f| f.to);
    assert_eq!([at(0), at(1), at(2)], [Some(FixTo::rebase(text + 2)), Some(FixTo::rebase(text + 1)), Some(FixTo::rebase(text))], "101, 200, then plain");
    println!("init_array_priorities_run_in_order: 101, 200, plain at {inits:#x}");
}

/// ELF term pointers (`.fini_array`, `.fini_array.N`) are laid in `Finis` as lld lays them:
/// sorted by `getPriority` as initializers are (the loader runs the array last first, so the
/// highest priority runs last), each cell rebased to its function; nothing is counted as an
/// initializer. TWIN: on macOS a term pointer section (`__mod_term_func`) is refused by its
/// input, as dyld runs none. Prints `fini_array_is_laid_in_priority_order: 101, 200, plain at <addr>`.
#[test]
fn fini_array_is_laid_in_priority_order() {
    let code = bytes(&[&[0xC3, 0xC3, 0xC3]]);
    let terms = || {
        object(
            &[
                section(b".text", SectionKind::Code, 4, code, 0..0),
                section(b".fini_array", SectionKind::TermPointers, 3, bytes(&[&[0u8; 8]]), 0..1),
                section(b".fini_array.200", SectionKind::TermPointers, 3, bytes(&[&[0u8; 8]]), 1..2),
                section(b".fini_array.101", SectionKind::TermPointers, 3, bytes(&[&[0u8; 8]]), 2..3),
            ],
            &[sym(b"plain", Def::In { section: 0, offset: 0 }, Bind::Local), sym(b"p200", Def::In { section: 0, offset: 1 }, Bind::Local), sym(b"p101", Def::In { section: 0, offset: 2 }, Bind::Local)],
            &[reloc(1, 0, RelocKind::Abs64, 0, 0), reloc(2, 0, RelocKind::Abs64, 1, 0), reloc(3, 0, RelocKind::Abs64, 2, 0)],
        )
    };
    let image = laid(&plan(terms(), &[], &[], &[]));
    let (text, _) = region(&image, Region::Text);
    let (finis, finis_len) = region(&image, Region::Finis);
    assert_eq!((finis_len, image.inits, region(&image, Region::Inits).1), (24, 0, 0), "three term cells, no initializer");
    let at = |k: u64| image.fixups.iter().find(|f| f.at == finis + 8 * k).map(|f| f.to);
    assert_eq!([at(0), at(1), at(2)], [Some(FixTo::rebase(text + 2)), Some(FixTo::rebase(text + 1)), Some(FixTo::rebase(text))], "101, 200, then plain");
    let refused = lay(&plan(terms(), &[], &[], &[]), &inputs(), Layout::of(blaze_native::Platform::MacosArm64), a()).err();
    assert_eq!(refused, Some(LayoutError::TermFunctions { from: ORIGIN }), "macOS: dyld runs no term functions");
    println!("fini_array_is_laid_in_priority_order: 101, 200, plain at {finis:#x}");
}
