// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_core::{ExecutionContext, NonZeroThreadCount, Parallelism};
mod smoother {
    use antecedent_core::ExecutionContext;
    use antecedent_stats::StatsError as ValidationError;
    include!("body.rs");
}
fn main() {
    let mut ctx = ExecutionContext::production_default(17);
    ctx.parallelism = Parallelism::bounded(NonZeroThreadCount::new(1).unwrap());
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (label, d, k, h) in [
        ("constant", 1, 1, 0.3),
        ("binary", 1, 2, 0.3),
        ("levels", 1, 31, 0.3),
        ("continuous", 1, 3001, 0.3),
        ("tiny", 1, 3001, 1e-8),
        ("two", 2, 3001, 0.3),
        ("three", 3, 3001, 0.3),
        ("four", 4, 3001, 0.3),
        ("wide", 11, 3001, 0.3),
    ] {
        if !label.contains(&filter) {
            continue;
        }
        let n = 2003;
        let x: Vec<_> = (0..n * d).map(|i| ((i * 179) % k) as f64 / k as f64).collect();
        let a: Vec<_> = (0..n).map(|i| (i as f64).sin() * 1e10).collect();
        let b: Vec<_> = (0..n).map(|i| (i as f64).cos()).collect();
        let start = std::time::Instant::now();
        let (u, v) = smoother::nw_loo_predict_pair(&a, &b, &x, d, h, &ctx).unwrap();
        eprintln!("{label},{}", start.elapsed().as_micros());
        for z in u.into_iter().chain(v) {
            std::io::Write::write_all(&mut std::io::stdout(), &z.to_bits().to_le_bytes()).unwrap();
        }
    }
}
