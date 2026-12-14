//! Rank-normalized R-hat / Geyer ESS benchmark.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]

use antecedent_prob::{mcmc_summary, parameter_mcmc_diagnostics};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

fn fill_ar1(n_chains: usize, n_draws: usize, rho: f64, seed: u64) -> Vec<f64> {
    let n = n_chains * n_draws;
    let mut rng = antecedent_core::CausalRng::from_seed(seed);
    let innov: Vec<f64> = (0..n).map(|_| antecedent_kernels::standard_normal(&mut rng)).collect();
    let mut samples = vec![0.0; n];
    let scale = (1.0 - rho * rho).sqrt();
    for c in 0..n_chains {
        let base = c * n_draws;
        samples[base] = innov[base];
        for d in 1..n_draws {
            samples[base + d] = rho * samples[base + d - 1] + scale * innov[base + d];
        }
    }
    samples
}

fn bench_mcmc_stats(c: &mut Criterion) {
    let n_chains = 4usize;
    let n_draws = 256usize;
    let n_params = 2usize;
    let mut samples = vec![0.0; n_chains * n_draws * n_params];
    for p in 0..n_params {
        let col = fill_ar1(n_chains, n_draws, 0.5, 11 + p as u64);
        // Column-major param: samples[(chain * n_draws + draw) * n_params + param]
        for (i, v) in col.iter().enumerate() {
            samples[i * n_params + p] = *v;
        }
    }

    print_diagnostics("c4_n256_p2_continuous", &samples, n_chains, n_draws, n_params);
    c.bench_function("mcmc_summary_c4_n256_p2", |b| {
        b.iter(|| {
            black_box(mcmc_summary(
                black_box(&samples),
                black_box(n_chains),
                black_box(n_draws),
                black_box(n_params),
            ));
        });
    });
}

fn bench_binary_edges(c: &mut Criterion) {
    let mut group = c.benchmark_group("mcmc_binary_edges");
    for (n_draws, n_params) in [(512, 16), (4_096, 32)] {
        let n_chains = 4;
        let mut samples = vec![0.0; n_chains * n_draws * n_params];
        for param in 0..n_params {
            let draws = fill_ar1(n_chains, n_draws, 0.96, 101 + param as u64);
            for (row, value) in draws.into_iter().enumerate() {
                // A fixed mixture of dense and sparse edge traces.
                samples[row * n_params + param] = f64::from(value > 0.3 * (param % 8) as f64);
            }
        }
        let name = format!("c{n_chains}_n{n_draws}_p{n_params}");
        print_diagnostics(&name, &samples, n_chains, n_draws, n_params);
        group.bench_function(name, |b| {
            b.iter(|| black_box(mcmc_summary(black_box(&samples), n_chains, n_draws, n_params)));
        });
    }
    group.finish();
}

fn print_diagnostics(
    name: &str,
    samples: &[f64],
    n_chains: usize,
    n_draws: usize,
    n_params: usize,
) {
    for (p, diag) in
        parameter_mcmc_diagnostics(samples, n_chains, n_draws, n_params).into_iter().enumerate()
    {
        println!(
            "MCMC_BITS {name} {p} {:016x} {:016x} {:016x} {:016x} {:016x}",
            diag.rhat_rank.to_bits(),
            diag.rhat_folded.to_bits(),
            diag.rhat.to_bits(),
            diag.ess_bulk.to_bits(),
            diag.ess_tail.to_bits(),
        );
    }
}

criterion_group!(benches, bench_mcmc_stats, bench_binary_edges);
criterion_main!(benches);
