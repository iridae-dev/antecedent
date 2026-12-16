// SPDX-License-Identifier: MIT OR Apache-2.0
mod aggregate;
mod budget;
mod dense;
mod error;
mod reconcile;
mod compose {
    pub mod gaussian_linear;
}
use aggregate::{AggregateOperator, RowKind, RowSpec};
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest, mix64};
use antecedent_kernels::standard_normal;
use antecedent_stats::result_law::*;
use budget::{admit, f64_bytes};
use compose::gaussian_linear::law_error;
use dense::{numerical, psd_factor};
use error::ModelError;
use reconcile::{ErrorCovariance, SummingStructure, reconcile};
struct PredictiveLaw {
    law: GaussianLaw,
    law_identity: SemanticDigest,
}
fn main() {
    let workers = std::env::var("DRAW_WORKERS").map_or(4, |n| n.parse().unwrap());
    let ctx = ExecutionContext::production(1, workers);
    let mut stdout = std::io::stdout().lock();
    for (n, count) in [
        (1, 24576),
        (2, 12288),
        (3, 8192),
        (5, 4096),
        (9, 2048),
        (25, 512),
        (64, 256),
        (128, 128),
        (256, 64),
        (9, 7),
        (3, 65539),
        (25, 8192),
        (128, 2048),
    ] {
        for seed in [73, 0, u64::MAX] {
            let cov: Vec<_> = (0..n * n)
                .map(|i| {
                    if seed == 0 {
                        0.0
                    } else if i % n == i / n {
                        1.0
                    } else {
                        0.1
                    }
                })
                .collect();
            let law = GaussianLaw::new(
                (0..n).map(|i| if seed == 0 { -0.0 } else { i as f64 - 0.7 }).collect(),
                &cov,
                NormalityBasis::DeclaredModelLaw,
            )
            .unwrap();
            let pred = PredictiveLaw { law, law_identity: SemanticDigest::from_bytes([4; 32]) };
            let draws = || ResultLaw::Draws(pred.draws(count, seed, &ctx).unwrap());
            let input = draws();
            use std::io::Write;
            writeln!(stdout, "{:?}", input.content_digest()).unwrap();
            for x in input.as_draws().unwrap().values() {
                stdout.write_all(&x.to_le_bytes()).unwrap();
            }
            if seed == 73 {
                let start = std::time::Instant::now();
                for _ in 0..8 {
                    std::hint::black_box(draws());
                }
                eprintln!("draw-{count}x{n},{}", start.elapsed().as_micros());
            }
        }
    }
}

#[test]
fn original_draw_stream_including_partial_batches() {
    let ctx = ExecutionContext::for_tests(1);
    for m in [1, 3, 9, 33] {
        let cov: Vec<_> = (0..m * m).map(|k| if k % m == k / m { 1.0 } else { -0.01 }).collect();
        let law = GaussianLaw::new(vec![-0.0; m], &cov, NormalityBasis::DeclaredModelLaw).unwrap();
        let pred = PredictiveLaw { law, law_identity: SemanticDigest::from_bytes([4; 32]) };
        let l = psd_factor(&cov, m).unwrap();
        for seed in [0, 73, u64::MAX] {
            for n in [1, 7, 8, 9, 15, 16, 19, 1025] {
                let out = pred.draws(n, seed, &ctx).unwrap();
                for (d, row) in out.values().chunks_exact(m).enumerate() {
                    let mut rng = CausalRng::from_seed(mix64(mix64(seed) ^ (d as u64 + 1)));
                    let z: Vec<_> = (0..m).map(|_| standard_normal(&mut rng)).collect();
                    for i in 0..m {
                        let mut v = -0.0f64;
                        for j in 0..=i {
                            v += l[i * m + j] * z[j];
                        }
                        assert_eq!(row[i].to_bits(), v.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn worker_count_preserves_draw_prefix_and_alignment() {
    let n = 5;
    let cov: Vec<_> = (0..n * n).map(|k| if k % n == k / n { 1.0 } else { 0.1 }).collect();
    let law = GaussianLaw::new(vec![0.0; n], &cov, NormalityBasis::DeclaredModelLaw).unwrap();
    let pred = PredictiveLaw { law, law_identity: SemanticDigest::from_bytes([4; 32]) };
    let serial = pred.draws(10017, 91, &ExecutionContext::production(1, 1)).unwrap();
    for workers in [2, 3, 4, 8] {
        let ctx = ExecutionContext::production(1, workers);
        for count in [1, 8193, 10017] {
            let actual = pred.draws(count, 91, &ctx).unwrap();
            assert_eq!(actual.alignment(), serial.alignment());
            assert_eq!(actual.values().len(), count * n);
            assert!(
                actual
                    .values()
                    .iter()
                    .zip(serial.values())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}

#[test]
fn shared_normals_reapply_each_law_and_respect_cache_controls() {
    let mut ctx = ExecutionContext::production(1, 1);
    let mut off = ctx.clone();
    off.cache_policy = antecedent_core::CachePolicy::disabled();
    for (m, count, seed, shift) in [
        (3, 1001, 93, 0.),
        (3, 1001, 93, 1.),
        (3, 999, 93, -1.),
        (5, 1000, 93, 2.),
        (5, 1000, 94, 0.),
        (5, 1000, 94, 3.),
        (5, 1000, 94, 2.),
    ] {
        let cov: Vec<_> =
            (0..m * m).map(|i| if i % m == i / m { 2.0 + shift } else { 0.1 }).collect();
        let law = GaussianLaw::new(vec![shift; m], &cov, NormalityBasis::DeclaredModelLaw).unwrap();
        let pred = PredictiveLaw { law, law_identity: SemanticDigest::from_bytes([4; 32]) };
        let expected = pred.draws(count, seed, &off).unwrap();
        for cap in [1_000_000, 8] {
            ctx.cache_policy = antecedent_core::CachePolicy::enabled(Some(cap));
            let actual = pred.draws(count, seed, &ctx).unwrap();
            assert!(
                actual
                    .values()
                    .iter()
                    .zip(expected.values())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert_eq!(actual.alignment(), expected.alignment());
        }
    }
}
