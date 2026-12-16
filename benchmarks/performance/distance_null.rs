// SPDX-License-Identifier: MIT OR Apache-2.0
mod dcor;
use std::hint::black_box;

fn main() {
    for n in [1024, 8192] {
        let x: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut y: Vec<_> = (0..n).map(|i| (0.7 * i as f64).cos()).collect();
        let start = std::time::Instant::now();
        #[cfg(prepared)]
        let fixed = dcor::DistanceX::new(&x);
        let mut stream = 19_u64;
        let mut scores = Vec::new();
        for _ in 0..100 {
            #[cfg(prepared)]
            let value = fixed.correlate(black_box(&y));
            #[cfg(not(prepared))]
            let value = dcor::distance_correlation(black_box(&x), black_box(&y));
            scores.push(value.to_bits());
            for i in 1..n {
                stream = stream.wrapping_mul(6364136223846793005).wrapping_add(1);
                y.swap(i, (stream >> 32) as usize % (i + 1));
            }
        }
        eprintln!("null-{n},{}", start.elapsed().as_micros());
        println!("{scores:?}");
    }
}
