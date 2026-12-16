// SPDX-License-Identifier: MIT OR Apache-2.0
mod ar_kernel;
mod splitmix;
use ar_kernel::*;
use std::hint::black_box;
fn main() {
    for n in (0..=137).chain([511, 1024, 1025, 4097, 10000, 50000]) {
        let x: Vec<_> = (0..n)
            .scan(0., |s, i| {
                *s = 0.82 * *s + ((i as f64) * 1.31).cos() + ((i * i % 317) as f64).sin();
                Some(*s)
            })
            .collect();
        for lag in 0..=n.min(64) {
            println!("{}", dot(&x[lag..], &x).to_bits());
        }
        for block in [1, 8, 32, 63] {
            println!("{}", kernel_bias_factor(&x, block).to_bits());
        }
        if n >= 1024 {
            let mut rng = antecedent_core::CausalRng::from_seed(47);
            let scores: Vec<_> = (0..n)
                .scan(0., |s, _| {
                    *s = 0.72 * *s + rng.next_f64() - 0.5;
                    Some(*s)
                })
                .collect();
            for block in [1, 8, 32, 63] {
                println!("{}", kernel_bias_factor(&scores, block).to_bits());
            }
            let start = std::time::Instant::now();
            for _ in 0..(200000 / n) {
                black_box(kernel_bias_factor(black_box(&scores), 32));
            }
            eprintln!("scores-{n},{}", start.elapsed().as_micros());
            let start = std::time::Instant::now();
            for _ in 0..(200000 / n) {
                black_box(kernel_bias_factor(black_box(&x), 32));
            }
            eprintln!("bias-{n},{}", start.elapsed().as_micros());
        }
    }
    for n in 1..=23 {
        for i in 0..n {
            for v in [0., -0., f64::MAX, f64::INFINITY, f64::NAN, f64::MIN_POSITIVE, 1e-250] {
                let mut x = vec![1.; n];
                x[i] = v;
                for y in [
                    vec![2.; n],
                    vec![0.; n],
                    (0..n).map(|i| if i % 2 == 0 { 1. } else { -1. }).collect(),
                ] {
                    println!("{}", dot(&x, &y).to_bits());
                }
            }
        }
    }
}
