// SPDX-License-Identifier: MIT OR Apache-2.0
include!("body.rs");
fn main() {
    for (label, n, b) in [("short", 301, 9), ("long", 8192, 128), ("wide", 16385, 257)] {
        let x: Vec<_> =
            (0..n).map(|i| (i as f64 * 0.004).sin() + 0.1 * (i as f64 * 7.3).cos()).collect();
        let t = std::time::Instant::now();
        let mut result = Vec::new();
        for _ in 0..if n == 301 { 1024 } else { 4 } {
            result.push(block_effective_rows(std::hint::black_box(&x), b).to_bits());
        }
        eprintln!("bartlett-{label},{}", t.elapsed().as_micros());
        println!("{result:?}");
    }
    for n in 0..60 {
        let x: Vec<_> = (0..n).map(|i| 1e12 + (i as f64).sin()).collect();
        for b in 0..=n + 1 {
            println!("{}", block_effective_rows(&x, b).to_bits());
        }
    }
}
