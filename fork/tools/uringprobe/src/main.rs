// io_uring_setup probe: how many rings of blaze's shape (SQPOLL|CQSIZE|SUBMIT_ALL,
// 4096 SQ / 16384 CQ) can this user make, and does a smaller ring fail too?
use std::arch::asm;
#[repr(C)]
#[derive(Default)]
struct P { sq_entries: u32, cq_entries: u32, flags: u32, sq_thread_cpu: u32, sq_thread_idle: u32,
  features: u32, wq_fd: u32, resv: [u32; 3], sq_off: [u32; 10], cq_off: [u32; 10] }
fn setup(entries: u32, p: &mut P) -> isize {
    let ret: isize;
    unsafe { asm!("syscall", inlateout("rax") 425isize => ret, in("rdi") entries as usize,
        in("rsi") p as *mut P as usize, lateout("rcx") _, lateout("r11") _); }
    ret
}
fn main() {
    let args: Vec<u32> = std::env::args().skip(1).map(|a| a.parse().unwrap()).collect();
    let (entries, cq, flags) = (args[0], args[1], args[2]);
    let mut fds = vec![];
    for i in 0..64 {
        let mut p = P { flags, sq_thread_idle: 1000, cq_entries: cq, ..Default::default() };
        let r = setup(entries, &mut p);
        if r < 0 { println!("ring {i}: errno {}", -r); break; }
        fds.push(r);
    }
    println!("made {} rings of {entries}/{cq} flags {flags:#x}", fds.len());
}
