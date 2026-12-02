//! The x86-64 assembler (asm_x64.rs, forms.rs) against the bytes LLVM's assembler makes.
//!
//! `oracle_intel.tsv` and `oracle_att.tsv` hold one instruction per row and the bytes the
//! pinned shelf clang (23.1.4, `--target=x86_64-unknown-linux-gnu -c`, one section per row)
//! assembled for it. The rows cover every x86-64 `asm!` template form of the survey (cpuid's
//! `rbx` swap, rustix's `syscall`, portable-atomic's `lock` forms and `cmpxchg16b`, parking_lot's
//! elision prefixes, libm's `sqrtss`/FMA3/FMA4, constant_time_eq's SSE2/AVX compares, core's
//! `bt` in AT&T syntax and its non-temporal stores) and each family's other encodings (every
//! ModRM/SIB shape, REX and VEX bits, the immediate widths). [`the_oracle_rows_are_clangs`]
//! (ignored: it needs the shelf clang, named by `BLAZE_X64_ORACLE_CLANG`) assembles the rows
//! again and checks the tables are clang's bytes.

use std::alloc::Global;

use blaze_own::Vec;

use super::{AsmError, Assembler, Syntax};

const INTEL: &str = include_str!("oracle_intel.tsv");
const ATT: &str = include_str!("oracle_att.tsv");

fn assembled(syntax: Syntax, text: &str) -> Result<Vec<u8, Global>, AsmError> {
    let heap = blaze_own::testing::heap();
    let mut code = Vec::new_in(Global);
    let mut reader = Assembler::new(syntax, &mut code, 1, heap.alloc());
    reader.feed(text.as_bytes())?;
    reader.finish()?;
    Ok(code)
}

fn hex(bytes: &[u8]) -> std::string::String {
    bytes.iter().map(|b| std::format!("{b:02x}")).collect()
}

/// Each row of `table` against its bytes; every mismatch listed.
fn rows_match(syntax: Syntax, table: &str) -> usize {
    let mut wrong = std::vec::Vec::new();
    let mut rows = 0;
    for line in table.lines().filter(|l| !l.is_empty()) {
        let (text, want) = line.split_once('\t').expect("a row is text, a tab, its bytes");
        rows += 1;
        match assembled(syntax, text) {
            Ok(got) if hex(&got) == want => {}
            Ok(got) => wrong.push(std::format!("{text:40} clang {want:30} blaze {}", hex(&got))),
            Err(e) => wrong.push(std::format!("{text:40} clang {want:30} refused: {} {}", e.why, e.token)),
        }
    }
    assert!(wrong.is_empty(), "{} of {rows} rows differ from clang's bytes:\n{}", wrong.len(), wrong.join("\n"));
    rows
}

#[test]
fn every_intel_row_is_clangs_bytes() {
    let rows = rows_match(Syntax::Intel, INTEL);
    println!("asm_x64::oracle: {rows} Intel-syntax rows equal the shelf clang's bytes");
}

#[test]
fn every_att_row_is_clangs_bytes() {
    let rows = rows_match(Syntax::Att, ATT);
    println!("asm_x64::oracle: {rows} AT&T-syntax rows equal the shelf clang's bytes");
}

/// The tables were made by the shelf clang: each row assembled again by it, in one object of
/// one section per row, equals the table's bytes. Run with
/// `BLAZE_X64_ORACLE_CLANG=<home>/.blaze/v2/toolchain/clang/<sha>/bin/clang cargo test -p
/// blaze-emit --lib asm_x64 -- --ignored`.
#[test]
#[ignore = "needs the shelf clang (BLAZE_X64_ORACLE_CLANG)"]
fn the_oracle_rows_are_clangs() {
    let clang = std::env::var("BLAZE_X64_ORACLE_CLANG").expect("BLAZE_X64_ORACLE_CLANG names the shelf clang");
    for (table, directive) in [(INTEL, ".intel_syntax noprefix"), (ATT, ".att_syntax prefix")] {
        let rows: std::vec::Vec<(&str, &str)> = table.lines().filter(|l| !l.is_empty()).map(|l| l.split_once('\t').expect("a row")).collect();
        let dir = std::env::temp_dir().join(std::format!("blaze-x64-oracle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let source = dir.join("rows.s");
        let object = dir.join("rows.o");
        let mut text = std::format!("{directive}\n");
        for (i, (row, _)) in rows.iter().enumerate() {
            text.push_str(&std::format!(".section .t{i},\"ax\",@progbits\n{row}\n"));
        }
        std::fs::write(&source, text).expect("the rows' source");
        let status = std::process::Command::new(&clang)
            .args(["--target=x86_64-unknown-linux-gnu", "-c"])
            .arg(&source)
            .arg("-o")
            .arg(&object)
            .status()
            .expect("the shelf clang runs");
        assert!(status.success(), "the shelf clang assembles every row");
        let elf = std::fs::read(&object).expect("the object");
        let sections = sections(&elf);
        for (i, (row, want)) in rows.iter().enumerate() {
            let got = sections.iter().find(|(n, _)| *n == std::format!(".t{i}")).map(|(_, b)| hex(b)).expect("each row's section");
            assert_eq!(&got, want, "clang's bytes for `{row}`");
        }
        std::fs::remove_dir_all(&dir).expect("the scratch folder goes");
    }
}

/// An ELF64 object's sections: name and bytes.
fn sections(elf: &[u8]) -> std::vec::Vec<(std::string::String, &[u8])> {
    let u16_at = |o: usize| u16::from_le_bytes([elf[o], elf[o + 1]]) as usize;
    let u32_at = |o: usize| u32::from_le_bytes(elf[o..o + 4].try_into().unwrap()) as usize;
    let u64_at = |o: usize| u64::from_le_bytes(elf[o..o + 8].try_into().unwrap()) as usize;
    let (shoff, shentsize, shnum, shstrndx) = (u64_at(0x28), u16_at(0x3a), u16_at(0x3c), u16_at(0x3e));
    let header = |i: usize| shoff + i * shentsize;
    let names = u64_at(header(shstrndx) + 0x18);
    (0..shnum)
        .map(|i| {
            let h = header(i);
            let name_at = names + u32_at(h);
            let end = elf[name_at..].iter().position(|&b| b == 0).unwrap() + name_at;
            let (off, size) = (u64_at(h + 0x18), u64_at(h + 0x20));
            (std::string::String::from_utf8_lossy(&elf[name_at..end]).into_owned(), &elf[off..off + size])
        })
        .collect()
}

#[test]
fn comments_make_no_bytes() {
    for text in ["", "  ", "/* rax */", "/*{0}*/", "/* a\n b */", "// mov", "# rdi", "  # x", "/* v */\n// d\n# w\n", "nop # trailing"] {
        let want: &[u8] = if text.starts_with("nop") { &[0x90] } else { &[] };
        assert_eq!(assembled(Syntax::Intel, text).map_err(|e| e.why).as_deref(), Ok(want), "{text:?}");
    }
    println!("asm_x64::comments: comment-only templates make no bytes");
}

#[test]
fn statements_split_at_newlines_and_semicolons() {
    let one = assembled(Syntax::Intel, "mov rsi, rbx\ncpuid\nxchg rsi, rbx").unwrap();
    let two = assembled(Syntax::Intel, "mov rsi, rbx; cpuid ; xchg rsi, rbx").unwrap();
    assert_eq!(hex(&one), "4889de0fa24887f3");
    assert_eq!(one, two);
}

#[test]
fn a_lock_on_its_own_line_prefixes_the_next_instruction() {
    // parking_lot's elision: "xacquire", "lock", "cmpxchg [{:e}], {:e}" are three template
    // strings, so three lines.
    let got = assembled(Syntax::Intel, "xacquire\nlock\ncmpxchg dword ptr [rdi], ecx").unwrap();
    assert_eq!(hex(&got), "f2f00fb10f");
    let e = assembled(Syntax::Intel, "nop\nlock").unwrap_err();
    assert_eq!(e.token.text(), "lock");
}

#[test]
fn local_labels_reach_both_ways() {
    // A backward jump in reach is short (`75 fb`), as LLVM's relaxation makes it.
    let back = assembled(Syntax::Intel, "2: dec rcx\njnz 2b").unwrap();
    assert_eq!(hex(&back), "48ffc975fb");
    // A forward one is the 32-bit form, filled at the end.
    let fwd = assembled(Syntax::Intel, "jz 2f\nnop\n2:").unwrap();
    assert_eq!(hex(&fwd), "0f840100000090");
    // `[rip + 2f]`: the distance from the instruction's end.
    let lea = assembled(Syntax::Intel, "lea rax, [rip + 2f]\nnop\n2:").unwrap();
    assert_eq!(hex(&lea), "488d050100000090");
    // portable-atomic's cmpxchg16b loop: a backward `jne 2b` over a locked instruction.
    let loop_ = assembled(Syntax::Intel, "2:\nlock cmpxchg16b xmmword ptr [rdi]\njne 2b").unwrap();
    assert_eq!(hex(&loop_), "f0480fc70f75f9");
    let missing = assembled(Syntax::Intel, "jmp 3f\n2:").unwrap_err();
    assert_eq!((missing.why, missing.token.text()), ("no local label in the requested direction", "3f"));
}

#[test]
fn refusals_name_the_line_and_token() {
    let e = assembled(Syntax::Intel, "nop\n  frob rax, 1").unwrap_err();
    assert_eq!((e.line, e.token.text(), e.why), (2, "frob", "a mnemonic the x86-64 assembler has not"));
    let e = assembled(Syntax::Intel, "add rax").unwrap_err();
    assert_eq!((e.token.text(), e.why), ("add", "operands no form of this mnemonic takes"));
    let e = assembled(Syntax::Intel, "foo: nop").unwrap_err();
    assert_eq!(e.token.text(), "foo");
    let e = assembled(Syntax::Intel, "vpaddd zmm0, zmm1, zmm2").unwrap_err();
    assert_eq!(e.why, "an AVX-512 register (EVEX encodings are not assembled)");
    let e = assembled(Syntax::Intel, ".p2align 4").unwrap_err();
    assert_eq!(e.token.text(), ".p2align");
    let e = assembled(Syntax::Intel, "not [rax]").unwrap_err();
    assert_eq!(e.why, "operands no form of this mnemonic takes", "an unsized operand of a sized form is ambiguous");
    let e = assembled(Syntax::Intel, "mov ah, r8b").unwrap_err();
    assert_eq!(e.why, "`ah`, `bh`, `ch` or `dh` in an instruction that needs a REX prefix");
}

#[test]
fn data_directives_and_syntax_switches() {
    assert_eq!(hex(&assembled(Syntax::Intel, ".byte 0x0f, 0x0b\n.short 1\n.long -1\n.quad 2").unwrap()), "0f0b0100ffffffff0200000000000000");
    assert_eq!(hex(&assembled(Syntax::Intel, ".att_syntax prefix\nmovq %rax, %rbx\n.intel_syntax noprefix\nmov rbx, rax").unwrap()), "4889c34889c3");
}

#[test]
fn a_sym_call_is_an_import_site() {
    let heap = blaze_own::testing::heap();
    let mut code = Vec::new_in(Global);
    let mut reader = Assembler::new(Syntax::Intel, &mut code, 1, heap.alloc());
    reader.feed(b"call $sym0").unwrap();
    let sites = reader.finish().unwrap();
    assert_eq!(hex(&code), "ff1500000000");
    assert_eq!((sites.len(), sites[0].field, sites[0].sym), (1, 2, 0));
    let e = assembled(Syntax::Intel, "call $sym1").unwrap_err();
    assert_eq!(e.why, "a `sym` operand index past the block's");
}

#[test]
fn the_mnemonic_set() {
    let mut names: std::vec::Vec<&[u8]> = super::forms::mnemonics().collect();
    names.sort_unstable();
    names.dedup();
    println!("asm_x64::set: {} mnemonics spelled out, plus 30 condition spellings each of jcc/setcc/cmovcc and the FMA3/FMA4 names", names.len());
    assert!(names.len() > 300);
}
