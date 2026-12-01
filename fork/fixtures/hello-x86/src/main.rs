use hello_x86::{greet, sorted_unique, sum_odds};

fn main() {
    println!("{}", greet("x86-64"));
    println!("sum_odds(10) = {}", sum_odds(10));
    println!("sorted_unique = {:?}", sorted_unique(vec![3, 1, 3, 2, 1]));
    // cfg!, not std::env::consts::ARCH: blaze does not carry STD_ENV_ARCH yet on any target.
    println!("x86_64 = {}", cfg!(target_arch = "x86_64"));
    std::process::exit(if sum_odds(10) == 100 { 0 } else { 1 });
}
