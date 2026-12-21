//! The run's thread-local root on x86-64 Linux (thread_locals.rs `root_word`): the one word the
//! descriptor holds names, on EVERY thread, that thread's own `ROOT`, read as the access sequence
//! reads it: the 63 signed bits (blaze-code tls.rs `own_root_offset`) added to the thread
//! pointer. Threads have different thread pointers and different copies of `ROOT`, so a word
//! that held an address, or an offset read without its sign, names the wrong word on a thread
//! other than the one it was made on.
//!
//! Before this, `root_word` refused every x86-64 run ("thread-locals off AArch64 macOS and
//! Linux").

use blaze_code::tls::{ROOT_OWN, own_root_offset};

use super::thread_locals::{ROOT, root_word, thread_pointer};

/// Where the root word says this thread's root is.
fn named_by(word: u64) -> u64 {
    thread_pointer().wrapping_add(own_root_offset(word) as u64)
}

#[test]
fn the_root_word_names_each_threads_own_root() {
    let word = root_word(0).expect("the root word on x86-64 Linux");
    assert_eq!(word & ROOT_OWN, ROOT_OWN, "the Linux form: the getter stores the table at the root itself");
    assert!(own_root_offset(word) < 0, "x86-64's static TLS block is below the thread pointer (variant 2): {:#x}", own_root_offset(word));
    assert_eq!(named_by(word), ROOT.as_ptr() as u64, "the main thread's root");
    let threads: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(move || (named_by(word), ROOT.as_ptr() as u64, root_word(0).expect("the root word"))))
        .collect();
    let main = ROOT.as_ptr() as u64;
    for (n, thread) in threads.into_iter().enumerate() {
        let (named, own, again) = thread.join().expect("the thread ends");
        assert_eq!(named, own, "thread {n}: the word names another thread's root");
        assert_ne!(own, main, "thread {n}: has its own root");
        assert_eq!(again, word, "thread {n}: the same word on every thread");
    }
}
