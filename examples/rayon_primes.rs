//! Example: Finding prime numbers using Rayon for parallel computation
//!
//! Run with: `cargo run --example rayon_primes --release`

use lockfree_progress_bar::ProgressBar;
use rayon::prelude::*;

fn main() {
    println!("Finding prime numbers from 100,000,000 to 200,000,000 using parallel computation\n");

    let prog = ProgressBar::new(100_000_000)
        .with_eta()
        .with_cpu_usage()
        .with_update_interval(50)
        .start();

    let handle = prog.clone_handle();

    // Use rayon to parallelize prime checking across all available cores
    // Each thread will update the progress bar as it processes numbers
    let primes: Vec<u64> = (100_000_000..=200_000_000)
        .into_par_iter()
        .filter(|&n| {
            handle.inc();
            is_prime(n)
        })
        .collect();

    prog.done();

    println!(
        "Found {} prime numbers between 100,000,000 and 200,000,000",
        primes.len()
    );
}

/// Check if a number is prime (synthetic CPU load)
fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 {
        return true;
    }
    if n % 2 == 0 {
        return false;
    }
    let sqrt_n = (n as f64).sqrt() as u64;
    for i in (3..=sqrt_n).step_by(2) {
        if n % i == 0 {
            return false;
        }
    }
    true
}
