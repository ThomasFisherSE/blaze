//! The crash report's x86-64 Linux reads (fault_report.rs `x86_64_regs`, `x86_64_write`,
//! `frame_of`) over a PLANTED `gregs`: each register a distinct value at its kernel index, so a
//! register read from the wrong index, or put at the wrong place of the wire's encoding order
//! (`rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8..r15`), fails by name. Then a real delivery: a
//! SIGSEGV on a write and on a read, caught by a handler that reads the kernel's `ucontext_t`
//! as the crash report does, so the kernel's layout and what it puts in `REG_ERR` and
//! `REG_TRAPNO` are checked, not just the planted ones. A handler for SIGSEGV is the process's,
//! so that case runs in a child (as signals_tests.rs's cases do): the parent re-runs this test
//! binary with [`CASE`] set and the filter naming [`child`], and reads the child's one line.
//!
//! Without fault_report.rs's x86-64 reads, `thread_state` and `regs` gave `None` on x86-64: the
//! parent was told no registers, no pc and no callers.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use blaze_launch::wire::fault::{Regs, X86_64};
use blaze_sys::posix::{io, signal as os, types::sighandler_t};

use super::fault_report::{frame_of, x86_64_regs, x86_64_write};

/// The environment variable that makes [`child`] fault.
const CASE: &str = "BLAZE_FAULT_X86_CASE";
/// The full name of [`child`], as the test binary's filter takes it.
const CHILD: &str = "run_mode::fault_x86_tests::child";
/// How long the child may take (rule 18): two faults.
const DEADLINE: Duration = Duration::from_secs(60);

/// `gregs` with each slot `0x1000 + index`, then the vector and error code set.
fn planted(trapno: os::greg_t, err: os::greg_t) -> [os::greg_t; 23] {
    let mut gregs = [0; 23];
    for (index, word) in gregs.iter_mut().enumerate() {
        *word = 0x1000 + index as os::greg_t;
    }
    gregs[os::REG_TRAPNO as usize] = trapno;
    gregs[os::REG_ERR as usize] = err;
    gregs
}

#[test]
fn the_registers_are_read_in_the_encoding_order() {
    let Regs::X86_64(X86_64 { gpr, rip, rflags }) = x86_64_regs(&planted(14, 6)) else {
        panic!("an x86-64 delivery read as another architecture's registers");
    };
    // The kernel's `gregs` index of each register in encoding order (sys/ucontext.h).
    let expected = [13, 14, 12, 11, 15, 10, 9, 8, 0, 1, 2, 3, 4, 5, 6, 7];
    let names = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    for (n, (&index, name)) in expected.iter().zip(names).enumerate() {
        assert_eq!(gpr[n], 0x1000 + index, "{name} (general register {n}) read from the wrong `gregs` slot");
    }
    assert_eq!(rip, 0x1000 + 16, "rip");
    assert_eq!(rflags, 0x1000 + 17, "rflags");
    let regs = Regs::X86_64(X86_64 { gpr, rip, rflags });
    assert_eq!(frame_of(&regs), (0x1000 + 10, 0x1000 + 15), "the walk starts from rbp, bounded by rsp");
}

#[test]
fn a_page_fault_says_whether_it_wrote_and_nothing_else_does() {
    // Error code bit 1 (W/R): 6 = user write to a non-present page, 4 = user read.
    assert_eq!(x86_64_write(&planted(14, 6)), Some(true));
    assert_eq!(x86_64_write(&planted(14, 4)), Some(false));
    // #UD (6, a `ud1` trap) and #GP (13) carry no access.
    assert_eq!(x86_64_write(&planted(6, 0)), None);
    assert_eq!(x86_64_write(&planted(13, 2)), None);
}

/// What the child's handler saw last: `rip`, the write bit as 1 (a write), 2 (a read) or 3 (not
/// said), and whether `rsp` was the interrupted thread's (inside the page below `rbp`'s frame).
static SEEN: [core::sync::atomic::AtomicU64; 2] = [const { core::sync::atomic::AtomicU64::new(0) }; 2];
/// The page the faults strike: mapped with no access, so a read and a write both fault.
static PAGE: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

/// Reads the delivery as fault_report.rs `on_signal` does, then makes the page writable so the
/// faulting instruction runs again and completes.
extern "C" fn caught(_sig: core::ffi::c_int, _info: *mut os::siginfo_t, ctx: *mut core::ffi::c_void) {
    use core::sync::atomic::Ordering;
    // SAFETY: an SA_SIGINFO handler is given the kernel's live `ucontext_t`.
    let gregs = unsafe { &(*ctx.cast::<os::ucontext_t>()).uc_mcontext.gregs };
    let Regs::X86_64(regs) = x86_64_regs(gregs) else { return };
    SEEN[0].store(regs.rip, Ordering::SeqCst);
    SEEN[1].store(
        match x86_64_write(gregs) {
            Some(true) => 1,
            Some(false) => 2,
            None => 3,
        },
        Ordering::SeqCst,
    );
    let page = core::ptr::NonNull::new(PAGE.load(Ordering::SeqCst) as *mut u8).expect("the page");
    // SAFETY: the page the child mapped; `mprotect` is a system call, async-signal-safe.
    let _ = unsafe { io::mprotect(page, 4096, io::Prot::READ | io::Prot::WRITE) };
}

/// The child: faults on a write and then a read of a page with no access, and prints one line,
/// `rip0 write0 rip1 write1 start end`, where `start..end` is this function's code. Run alone it
/// does nothing: only the parent's [`CASE`] makes it fault.
#[test]
fn child() {
    use core::sync::atomic::Ordering;

    if std::env::var_os(CASE).is_none() {
        return;
    }
    // SAFETY: a fresh private anonymous mapping that nothing else names.
    let page = unsafe { io::mmap(None, 4096, io::Prot::NONE, io::MapFlags::PRIVATE | io::MapFlags::ANONYMOUS, None, 0) }
        .expect("mmap of a PROT_NONE page");
    PAGE.store(page.as_ptr() as usize, Ordering::SeqCst);
    let mut ours = os::sigaction::DEFAULT;
    ours.sa_sigaction = caught as extern "C" fn(core::ffi::c_int, *mut os::siginfo_t, *mut core::ffi::c_void) as sighandler_t;
    ours.sa_flags = os::SA_SIGINFO;
    // SAFETY: `caught` is async-signal-safe; this child process ends after the two faults.
    unsafe { os::set_action(os::SIGSEGV, &ours) }.expect("the child's handler");
    let mut line = String::new();
    for write in [true, false] {
        // SAFETY: the page mapped above; `caught` makes it accessible, so the access runs again
        // and completes. Volatile: the access happens, once, here.
        unsafe {
            io::mprotect(page, 4096, io::Prot::NONE).expect("mprotect to no access");
            if write {
                core::ptr::write_volatile(page.as_ptr().cast::<u64>(), 7);
            } else {
                let _ = core::ptr::read_volatile(page.as_ptr().cast::<u64>());
            }
        }
        line.push_str(&format!("{} {} ", SEEN[0].load(Ordering::SeqCst), SEEN[1].load(Ordering::SeqCst)));
    }
    let start = child as fn() as usize;
    println!("x86-faults: {line}{start} {}", start + (1 << 16));
}

/// A real SIGSEGV on a write and then on a read (the child): the kernel's context gives `rip`
/// inside the faulting function, a write as a write and a read as a read. The real kernel is
/// the fact this needs: its `ucontext_t`'s layout and the error code and vector it saves.
#[test]
fn a_real_fault_is_read_from_the_kernels_context() {
    let exe = std::env::current_exe().expect("this test binary");
    let mut child = Command::new(exe)
        .args([CHILD, "--exact", "--nocapture", "--test-threads", "1"])
        .env(CASE, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the child starts");
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("the child's status") {
            break status;
        }
        if started.elapsed() > DEADLINE {
            let _ = child.kill();
            panic!("the child did not end within {DEADLINE:?} (rule 18)");
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let output = child.wait_with_output().expect("the child's output");
    let out = String::from_utf8_lossy(&output.stdout);
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(status.success(), "the child ended {status:?}; stdout:\n{out}\nstderr:\n{err}");
    // libtest prints the test's name on the same line before the child's own words.
    let line = out.lines().find_map(|line| line.split_once("x86-faults: ").map(|(_, words)| words)).unwrap_or_else(|| panic!("no line from the child:\n{out}\n{err}"));
    let words: Vec<u64> = line.split_whitespace().map(|word| word.parse().expect("a number")).collect();
    let [rip0, write0, rip1, write1, start, end] = words[..] else { panic!("the child's line has {} words: {line}", words.len()) };
    for (n, rip, write, expected) in [(0, rip0, write0, 1), (1, rip1, write1, 2)] {
        assert!((start..end).contains(&rip), "fault {n}: rip {rip:#x} is not in the faulting function ({start:#x}..{end:#x})");
        assert_eq!(write, expected, "fault {n}: the write bit (1 a write, 2 a read, 3 not said)");
    }
}
