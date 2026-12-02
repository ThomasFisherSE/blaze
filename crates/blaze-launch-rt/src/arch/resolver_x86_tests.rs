//! The x86-64 resolver keeps a 256-bit vector argument whole across its call.
//!
//! A call through a stub reaches [`x86_resolver`] with its arguments in registers, `$resolve`
//! runs, and the resolver jumps to the callee with those registers as the caller left them.
//! Here `$resolve` is [`clobbering_resolve`], which clears every ymm register (`vzeroall`), as
//! anything the real `table::resolve` reaches may (glibc's AVX `memcpy` ends in
//! `vzeroupper`); the callee [`callee`] takes two `__m256i` in ymm0 and ymm1 and writes them
//! out.
//!
//! Control: [`low_128_resolver`], the resolver as it was (xmm0 to xmm7 saved with `movups`),
//! hands the callee its arguments' low halves and zeros above them, and the test says so; the
//! XSAVE resolver hands them over whole. Prints `the resolver kept ymm0 and ymm1 whole (save
//! area <XSTATE> bytes)`.

use core::arch::x86_64::{__m256i, _mm256_storeu_si256};
use core::ffi::c_void;
use core::sync::atomic::{AtomicU64, Ordering};

/// The address a stub would be at: what r11 holds when the resolver is reached.
const STUB_AT: u64 = 0x5a5a_0000_1234;
/// The launcher's context, as the stub region's head pushes it.
const CONTEXT: u64 = 0xc0de_0000_5678;

/// The word the resolver jumps through: the callee's address.
static WORD: AtomicU64 = AtomicU64::new(0);
/// What `clobbering_resolve` was handed: the stub's address and the context.
static SEEN_STUB: AtomicU64 = AtomicU64::new(0);
static SEEN_CONTEXT: AtomicU64 = AtomicU64::new(0);

/// The resolve under test: records its arguments, clears every ymm register whole, and
/// returns the word.
extern "C" fn clobbering_resolve(stub: usize, context: *const c_void) -> *const usize {
    SEEN_STUB.store(stub as u64, Ordering::Relaxed);
    SEEN_CONTEXT.store(context as u64, Ordering::Relaxed);
    // SAFETY: `vzeroall` writes ymm0 to ymm15 alone, which the C convention lets a callee
    // change (`clobber_abi("C")`); the test runs only where AVX is (`needs_avx`).
    unsafe { core::arch::asm!("vzeroall", clobber_abi("C")) };
    WORD.as_ptr().cast_const().cast()
}

/// The callee: writes its two vector arguments to `out`, the first then the second.
#[target_feature(enable = "avx")]
unsafe extern "C" fn callee(a: __m256i, b: __m256i, out: *mut [u8; 64]) {
    // SAFETY: `out` is the test's 64-byte array; the unaligned stores take any address.
    unsafe {
        _mm256_storeu_si256(out.cast(), a);
        _mm256_storeu_si256(out.cast::<__m256i>().add(1), b);
    }
}

/// The resolver over [`clobbering_resolve`].
///
/// # Safety
///
/// As [`super::resolver`]: reached only by [`enter`]'s jump.
#[unsafe(naked)]
unsafe extern "C" fn xsave_resolver() {
    x86_resolver!(clobbering_resolve)
}

/// The resolver as it was before it kept whole vector registers: rdi to r9, rax and r10
/// pushed, xmm0 to xmm7 stored with `movups` (their low 128 bits), the context above.
///
/// # Safety
///
/// As [`super::resolver`]: reached only by [`enter_low_128`]'s jump.
#[unsafe(naked)]
unsafe extern "C" fn low_128_resolver() {
    core::arch::naked_asm!(
        "push rdi",
        "push rsi",
        "push rdx",
        "push rcx",
        "push r8",
        "push r9",
        "push rax",
        "push r10",
        "sub rsp, 128",
        "movups xmmword ptr [rsp], xmm0",
        "movups xmmword ptr [rsp + 16], xmm1",
        "mov rdi, r11",
        "mov rsi, qword ptr [rsp + 192]",
        "call {resolve}",
        "mov r11, rax",
        "movups xmm1, xmmword ptr [rsp + 16]",
        "movups xmm0, xmmword ptr [rsp]",
        "add rsp, 128",
        "pop r10",
        "pop rax",
        "pop r9",
        "pop r8",
        "pop rcx",
        "pop rdx",
        "pop rsi",
        "pop rdi",
        "add rsp, 8",
        "jmp qword ptr [r11]",
        resolve = sym clobbering_resolve,
    )
}

/// A call through a stub to `callee(input[..32], input[32..], out)`, arriving at `$resolver`
/// as a stub's does: ymm0 and ymm1 loaded from `input`, r11 the stub's address, the stack
/// 16-aligned after a return address and the pushed context.
macro_rules! enter_through {
    ($name:ident, $resolver:path) => {
        /// `enter(out, input, context)`: see [`enter_through`].
        ///
        /// # Safety
        ///
        /// `out` and `input` are 64-byte arrays; [`WORD`] holds [`callee`]'s address; the
        /// processor has AVX.
        #[unsafe(naked)]
        unsafe extern "C" fn $name(out: *mut [u8; 64], input: *const [u8; 64], context: u64) {
            core::arch::naked_asm!(
                "vmovdqu ymm0, ymmword ptr [rsi]",
                "vmovdqu ymm1, ymmword ptr [rsi + 32]",
                "mov r11, {stub}",
                // Entered 8 below a 16-aligned stack: the call below is made 16-aligned, as
                // every call is.
                "sub rsp, 8",
                "call 2f",
                "add rsp, 8",
                "ret",
                // The stub region's head: the context pushed, then the resolver.
                "2:",
                "push rdx",
                "jmp {resolver}",
                stub = const STUB_AT,
                resolver = sym $resolver,
            )
        }
    };
}

enter_through!(enter, xsave_resolver);
enter_through!(enter_low_128, low_128_resolver);

fn needs_avx() {
    assert!(std::arch::is_x86_feature_detected!("avx"), "this test clears ymm registers and passes __m256i: it needs AVX");
}

/// What `enter` hands the callee for one input, after the resolve it went through.
fn through(enter: unsafe extern "C" fn(*mut [u8; 64], *const [u8; 64], u64), input: &[u8; 64]) -> [u8; 64] {
    WORD.store(callee as unsafe extern "C" fn(__m256i, __m256i, *mut [u8; 64]) as usize as u64, Ordering::Relaxed);
    SEEN_STUB.store(0, Ordering::Relaxed);
    SEEN_CONTEXT.store(0, Ordering::Relaxed);
    let mut out = [0u8; 64];
    // SAFETY: `out` and `input` are 64-byte arrays, `WORD` holds the callee, AVX is checked.
    unsafe { enter(&mut out, input, CONTEXT) };
    assert_eq!(SEEN_STUB.load(Ordering::Relaxed), STUB_AT, "the resolve is handed the stub's address (r11)");
    assert_eq!(SEEN_CONTEXT.load(Ordering::Relaxed), CONTEXT, "the resolve is handed the context the head pushed");
    out
}

#[test]
fn the_resolver_keeps_whole_vector_arguments_across_its_call() {
    needs_avx();
    let input: [u8; 64] = core::array::from_fn(|i| (i as u8).wrapping_mul(37) ^ 0xa5);
    assert!(input.iter().all(|&b| b != 0), "every byte non-zero, so a cleared one shows");

    // The control: the low 128 bits of each survive, the upper halves are the cleared zeros.
    let low = through(enter_low_128, &input);
    assert_eq!(low[..16], input[..16], "xmm0 survives a `movups` save");
    assert_eq!(low[32..48], input[32..48], "xmm1 survives a `movups` save");
    assert_eq!(low[16..32], [0u8; 16], "ymm0's upper half is lost through a 128-bit save (the bug)");
    assert_eq!(low[48..64], [0u8; 16], "ymm1's upper half is lost through a 128-bit save (the bug)");

    assert_eq!(through(enter, &input), input, "ymm0 and ymm1 reach the callee whole");
    let area = super::XSTATE.load(Ordering::Relaxed);
    println!("the resolver kept ymm0 and ymm1 whole (save area {:#x}: {} bytes)", area, area & 0x7fff_ffff);
}
