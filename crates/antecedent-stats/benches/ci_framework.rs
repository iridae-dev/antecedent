//! CI batch benches (conditioning size + missingness).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use antecedent_core::ExecutionContext;
use antecedent_stats::{
    BlockTest, CiBatchRequest, CiQuery, CiWorkspace, ConditionalIndependence, ConfidenceMethod,
    GSquared, KnnDependence, MultivariatePartialCorrelation, PartialCorrelation,
    RobustPartialCorrelation, SignificanceMethod,
};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

fn columns(n: usize, p: usize) -> Vec<Vec<f64>> {
    (0..p)
        .map(|j| (0..n).map(|i| ((i + j * 17) as f64 * 0.01).sin() + 0.05 * (i as f64)).collect())
        .collect()
}

fn discrete_columns(n: usize, p: usize, levels: usize) -> Vec<Vec<f64>> {
    (0..p).map(|j| (0..n).map(|i| ((i + j * 3) % levels) as f64).collect()).collect()
}

/// Simulate missingness via a keep-mask (true = observe), then gather complete-case rows.
fn masked_complete_case<'a>(
    cols: &'a [Vec<f64>],
    keep: &[bool],
    scratch: &'a mut Vec<Vec<f64>>,
) -> Vec<&'a [f64]> {
    scratch.clear();
    for c in cols {
        let mut out = Vec::with_capacity(keep.iter().filter(|k| **k).count());
        for (i, &k) in keep.iter().enumerate() {
            if k {
                out.push(c[i]);
            }
        }
        scratch.push(out);
    }
    scratch.iter().map(Vec::as_slice).collect()
}

fn keep_mask(n: usize, drop_frac: f64, seed: u64) -> Vec<bool> {
    let mut rng = antecedent_core::CausalRng::from_seed(seed);
    let mut keep = vec![true; n];
    let drop_n = ((n as f64) * drop_frac) as usize;
    let mut dropped = 0usize;
    let mut i = 0usize;
    while dropped < drop_n && i < n {
        if rng.next_u64().is_multiple_of(5) {
            keep[i] = false;
            dropped += 1;
        }
        i += 1;
    }
    // Force remaining drops from the end if the sparse walk under-dropped.
    let mut j = n;
    while dropped < drop_n && j > 0 {
        j -= 1;
        if keep[j] {
            keep[j] = false;
            dropped += 1;
        }
    }
    keep
}

fn bench_one_ci<C: ConditionalIndependence>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    name: &str,
    ci: &C,
    raw: &[Vec<f64>],
    z_len: usize,
    keep: Option<&[bool]>,
) {
    let n = raw[0].len();
    let ctx = ExecutionContext::for_tests(1);
    let mut scratch = Vec::new();
    let all_keep = vec![true; n];
    let mask = keep.unwrap_or(&all_keep);
    group.bench_function(name, |b| {
        let mut ws = CiWorkspace::default();
        b.iter(|| {
            let cols = masked_complete_case(raw, mask, &mut scratch);
            let z_flat: Vec<usize> = (2..2 + z_len).collect();
            let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len }];
            let req = CiBatchRequest {
                columns: black_box(&cols),
                queries: black_box(&queries),
                z_flat: black_box(&z_flat),
                significance: SignificanceMethod::Analytic,
                confidence: ConfidenceMethod::default(),
            };
            let _ = black_box(ci.test_batch_adhoc(&req, &mut ws, &ctx));
        });
    });
}

fn bench_ci_batches(c: &mut Criterion) {
    let n = 400usize;
    let raw = columns(n, 6);
    let disc = discrete_columns(n, 4, 4);
    let miss = keep_mask(n, 0.20, 42);

    let mut group = c.benchmark_group("ci_batch_parcorr");
    for z_len in [0usize, 1, 2, 4] {
        let pc = PartialCorrelation::new();
        bench_one_ci(&mut group, &format!("z{z_len}_full"), &pc, &raw, z_len, None);
        bench_one_ci(&mut group, &format!("z{z_len}_missing20"), &pc, &raw, z_len, Some(&miss));
    }
    group.finish();

    let mut group = c.benchmark_group("ci_batch_robust");
    let robust = RobustPartialCorrelation::new();
    bench_one_ci(&mut group, "z1_full", &robust, &raw, 1, None);
    bench_one_ci(&mut group, "z1_missing20", &robust, &raw, 1, Some(&miss));
    group.finish();

    let mut group = c.benchmark_group("ci_batch_gsquared");
    let g2 = GSquared::new();
    bench_one_ci(&mut group, "z0_full", &g2, &disc, 0, None);
    bench_one_ci(&mut group, "z1_full", &g2, &disc, 1, None);
    bench_one_ci(&mut group, "z1_missing20", &g2, &disc, 1, Some(&miss));
    group.finish();

    let mut group = c.benchmark_group("ci_batch_knn");
    let knn_raw = columns(120, 3);
    let knn_miss = keep_mask(120, 0.20, 7);
    let knn = KnnDependence::new(3);
    bench_one_ci(&mut group, "z1_full", &knn, &knn_raw, 1, None);
    bench_one_ci(&mut group, "z1_missing20", &knn, &knn_raw, 1, Some(&knn_miss));
    group.finish();
}

fn bench_knn_reuse(c: &mut Criterion) {
    let n = 120usize;
    let raw = columns(n, 3);
    let keep = vec![true; n];
    let mut scratch = Vec::new();
    let cols = masked_complete_case(&raw, &keep, &mut scratch);
    let cols_owned: Vec<Vec<f64>> = cols.iter().map(|c| c.to_vec()).collect();
    let cols_refs: Vec<&[f64]> = cols_owned.iter().map(Vec::as_slice).collect();
    let z_flat = [2usize];
    let queries = [CiQuery { x: 0, y: 1, z_start: 0, z_len: 1 }; 8];
    let ctx = ExecutionContext::for_tests(2);
    c.bench_function("knn_dependence_reuse_batch8", |b| {
        let mut ws = CiWorkspace::default();
        let req = CiBatchRequest {
            columns: &cols_refs,
            queries: &queries,
            z_flat: &z_flat,
            significance: SignificanceMethod::Analytic,
            confidence: ConfidenceMethod::default(),
        };
        let _ = KnnDependence::new(3).test_batch_adhoc(&req, &mut ws, &ctx);
        let gen0 = ws.knn.index_generation;
        b.iter(|| {
            let req = CiBatchRequest {
                columns: black_box(&cols_refs),
                queries: black_box(&queries),
                z_flat: black_box(&z_flat),
                significance: SignificanceMethod::Analytic,
                confidence: ConfidenceMethod::default(),
            };
            let _ = black_box(KnnDependence::new(3).test_batch_adhoc(&req, &mut ws, &ctx));
            assert_eq!(ws.knn.index_generation, gen0, "kNN must not rebuild index per query batch");
        });
    });
}

fn bench_block_shuffle(c: &mut Criterion) {
    let ctx = ExecutionContext::for_tests(43);
    let scalar = PartialCorrelation::new();
    let multivariate = MultivariatePartialCorrelation::new();
    let blocks = BlockTest { x_cols: &[0, 1], y_cols: &[2, 3], z_flat: &[4] };
    let mut group = c.benchmark_group("ci_block_shuffle");
    for (n, block_size, width) in [(1_003, 1, 1), (10_003, 8, 1), (10_003, 64, 1), (1_003, 16, 2)] {
        let raw: Vec<Vec<f64>> = (0..5)
            .map(|column| {
                let mut rng = ctx.rng.stream(column + 1);
                (0..n)
                    .map(|row| {
                        rng.next_u64() as f64 / u64::MAX as f64
                            + 0.045 * (f64::from(row) * 0.02).sin()
                    })
                    .collect()
            })
            .collect();
        let cols: Vec<_> = raw.iter().map(Vec::as_slice).collect();
        let significance = SignificanceMethod::BlockShuffle { replicates: 99, block_size };
        let name = format!("n{n}_b{block_size}_w{width}");
        let mut ws = CiWorkspace::default();
        let mut run = || {
            if width == 1 {
                scalar.test_one(black_box(&cols), &[4], significance, &mut ws, &ctx)
            } else {
                multivariate.test_blocks(black_box(&cols), &blocks, significance, &mut ws, &ctx)
            }
            .unwrap()
        };
        let out = run();
        println!(
            "CI_BITS {name} {:016x} {:016x} {:016x} {:?}",
            out.statistic.to_bits(),
            out.p_value.to_bits(),
            out.df.to_bits(),
            out.ci.map(|(lower, upper)| (lower.to_bits(), upper.to_bits())),
        );
        group.bench_function(name, |b| b.iter(|| black_box(run())));
    }
    group.finish();
}

criterion_group!(benches, bench_ci_batches, bench_knn_reuse, bench_block_shuffle);
criterion_main!(benches);
