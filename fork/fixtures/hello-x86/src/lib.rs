//! A tiny, dependency-free fixture for checking that blaze can check, build,
//! run and test a crate natively on the host.

/// Sums the first `n` odd numbers (equals `n * n`).
pub fn sum_odds(n: u64) -> u64 {
    (0..n).map(|i| 2 * i + 1).sum()
}

/// Formats a greeting, exercising `String`, formatting and the allocator.
pub fn greet(name: &str) -> String {
    format!("hello, {name}!")
}

/// Collects, sorts and dedups values, exercising `Vec` and generic code.
pub fn sorted_unique(mut v: Vec<i32>) -> Vec<i32> {
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odds_are_squares() {
        for n in 0..50 {
            assert_eq!(sum_odds(n), n * n);
        }
    }

    #[test]
    fn greets() {
        assert_eq!(greet("x86-64"), "hello, x86-64!");
    }
}
