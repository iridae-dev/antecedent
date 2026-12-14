//! Criterion benchmark for sample gather .
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]

use antecedent_core::KernelPolicy;
use antecedent_kernels::{F64VectorView, gather};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

fn bench_gather(c: &mut Criterion) {
    let n = 100_000usize;
    let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let src = F64VectorView::contiguous(&data);
    let indices: Vec<usize> = (0..n).step_by(10).collect();
    let mut out = vec![0.0; indices.len()];
    let policy = KernelPolicy::default_policy();

    c.bench_function("gather_stride10_n100k", |b| {
        b.iter(|| {
            gather(black_box(&policy), black_box(src), black_box(&indices), black_box(&mut out))
                .unwrap();
        });
    });
}

// The fixed regression control also runs on CI. This sweep is for local profiling.
fn bench_working_sets(c: &mut Criterion) {
    if std::env::var("GATHER_WORKING_SETS").as_deref() != Ok("1") {
        return;
    }
    let mut group = c.benchmark_group("gather_working_set");
    let policy = KernelPolicy::default_policy();
    for source_bytes in [32 * 1024, 1024 * 1024, 64 * 1024 * 1024] {
        let n = source_bytes / size_of::<f64>();
        let data: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let src = F64VectorView::contiguous(&data);
        let indices: Vec<usize> = (0..n).step_by(10).collect();
        let mut out = vec![0.0; indices.len()];
        gather(&policy, src, &indices, &mut out).unwrap();
        assert!(
            out.iter()
                .zip(&indices)
                .all(|(&value, &index)| value.to_bits() == data[index].to_bits())
        );

        group.throughput(Throughput::Elements(indices.len() as u64));
        group.bench_function(BenchmarkId::from_parameter(source_bytes), |b| {
            b.iter(|| {
                gather(
                    black_box(&policy),
                    black_box(src),
                    black_box(&indices),
                    black_box(&mut out),
                )
                .unwrap();
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_gather, bench_working_sets);
criterion_main!(benches);
