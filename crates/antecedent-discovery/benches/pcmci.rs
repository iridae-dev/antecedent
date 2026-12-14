//! PCMCI parent-search / MCI benchmark .
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;
use std::time::Instant;

use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, NonZeroThreadCount, Parallelism,
    RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{DiscoveryConstraints, DiscoveryWorkspace, Pcmci, TemporalConstraints};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

fn synth(n: usize, p: usize, noise: f64) -> (TimeSeriesData, Vec<VariableId>) {
    let mut b = CausalSchemaBuilder::new();
    for i in 0..p {
        b.add_variable(
            format!("v{i}"),
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut cols = Vec::new();
    let mut random = 137_u64;
    for v in 0..p {
        let values: Vec<f64> = (0..n)
            .map(|t| {
                random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let jitter = ((random >> 40) as f64) / (1_u64 << 24) as f64 - 0.5;
                ((t + v * 13) as f64 * 0.01).sin() + 0.1 * ((t as f64) * 0.001) + noise * jitter
            })
            .collect();
        cols.push(OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(v as u32),
                Arc::from(values),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ));
    }
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let vars: Vec<_> = (0..p).map(|i| VariableId::from_raw(i as u32)).collect();
    (data, vars)
}

fn pcmci_config(max_lag: Lag, max_cond_size: usize) -> Pcmci {
    Pcmci::new().with_fdr(false).with_constraints(DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag, min_lag: Lag::from_raw(1) },
        max_cond_size,
        alpha: 0.05,
        ..DiscoveryConstraints::default()
    })
}

fn bench_pcmci(c: &mut Criterion) {
    for (name, n, p, lag, max_cond_size, noise) in
        [("pcmci_n500_p4_lag2", 500, 4, 2, 1, 0.0), ("pcmci_n2000_p24_lag3", 2_000, 24, 3, 2, 0.8)]
    {
        let (data, vars) = synth(n, p, noise);
        let pcmci = pcmci_config(Lag::from_raw(lag), max_cond_size);
        let mut ws = DiscoveryWorkspace::default();
        let ctx = ExecutionContext::for_tests(1);
        c.bench_function(name, |b| {
            b.iter(|| {
                let _ = black_box(
                    pcmci
                        .run_kernel(
                            black_box(&data),
                            black_box(&vars),
                            black_box(&mut ws),
                            black_box(&ctx),
                        )
                        .expect("PCMCI benchmark must return a complete result"),
                );
            });
        });
    }
}

fn bench_pcmci_target_parallel_scaling(c: &mut Criterion) {
    // Larger target count so target-wise parallelism is meaningful.
    let (data, vars) = synth(400, 8, 0.0);
    let pcmci = pcmci_config(Lag::from_raw(2), 1);
    let expected = pcmci
        .run_kernel(
            &data,
            &vars,
            &mut DiscoveryWorkspace::default(),
            &ExecutionContext::for_tests(1),
        )
        .expect("serial discovery truth");
    let mut group = c.benchmark_group("pcmci_target_parallel");
    for threads in [1u32, 2, 4] {
        let mut probe = ExecutionContext::for_tests(1);
        probe.parallelism =
            Parallelism::bounded(NonZeroThreadCount::new(threads).expect("threads"));
        probe = probe
            .with_admission(antecedent_core::execution::AdmissionPool::fixed(threads, u64::MAX));
        let result = pcmci
            .run_kernel(&data, &vars, &mut DiscoveryWorkspace::default(), &probe)
            .expect("parallel discovery truth");
        assert_eq!(result.performance.ci_tests, expected.performance.ci_tests);
        assert_eq!(result.evidence.links, expected.evidence.links);
        eprintln!(
            "pcmci_target_parallel threads={threads} admitted={} ci_tests={} links={} matches_serial=true",
            probe.admission().thread_budget(),
            result.performance.ci_tests,
            result.evidence.links.len()
        );
        group.bench_function(format!("threads_{threads}"), |b| {
            b.iter_custom(|iters| {
                let mut ws = DiscoveryWorkspace::default();
                let mut ctx = ExecutionContext::for_tests(1);
                ctx.parallelism =
                    Parallelism::bounded(NonZeroThreadCount::new(threads).expect("threads"));
                ctx = ctx.with_admission(antecedent_core::execution::AdmissionPool::fixed(
                    threads,
                    u64::MAX,
                ));
                let start = Instant::now();
                for _ in 0..iters {
                    let _ = black_box(
                        pcmci
                            .run_kernel(&data, &vars, &mut ws, &ctx)
                            .expect("PCMCI benchmark must return a complete result"),
                    );
                }
                start.elapsed()
            });
        });
    }
    // Same fixture as the historical requested-4/one-slot context. This measures
    // the scheduler's bounded serial fallback separately from funded parallelism.
    group.bench_function("requested_4_admitted_1", |b| {
        b.iter_custom(|iters| {
            let mut ws = DiscoveryWorkspace::default();
            let mut ctx = ExecutionContext::for_tests(1);
            ctx.parallelism = Parallelism::bounded(NonZeroThreadCount::new(4).expect("threads"));
            let result =
                pcmci.run_kernel(&data, &vars, &mut ws, &ctx).expect("capped discovery truth");
            assert_eq!(result.evidence.links, expected.evidence.links);
            assert_eq!(result.performance.ci_tests, expected.performance.ci_tests);
            let start = Instant::now();
            for _ in 0..iters {
                black_box(
                    pcmci
                        .run_kernel(&data, &vars, &mut ws, &ctx)
                        .expect("complete capped discovery"),
                );
            }
            start.elapsed()
        });
    });
    group.finish();
}

fn bench_pcmci_wide(c: &mut Criterion) {
    let (data, vars) = synth(10_003, 16, 0.2);
    let pcmci = pcmci_config(Lag::from_raw(2), 1);
    let mut group = c.benchmark_group("pcmci_wide_n10003_p16");
    for threads in [1, 4] {
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.parallelism = Parallelism::bounded(NonZeroThreadCount::new(threads).unwrap());
        ctx =
            ctx.with_admission(antecedent_core::execution::AdmissionPool::fixed(threads, u64::MAX));
        let mut ws = DiscoveryWorkspace::default();
        let mut run = || pcmci.run_kernel(&data, &vars, &mut ws, &ctx).unwrap();
        let result = run();
        let scored: Vec<_> = result
            .evidence
            .links
            .iter()
            .map(|link| {
                (
                    link.link,
                    link.statistic.to_bits(),
                    link.p_value.to_bits(),
                    link.adjusted_p_value.map(f64::to_bits),
                )
            })
            .collect();
        let mut sepsets: Vec<_> =
            result.sepsets.iter().map(|(key, value)| (format!("{key:?}"), value)).collect();
        sepsets.sort_by(|a, b| a.0.cmp(&b.0));
        println!(
            "PCMCI_BITS {threads} {:?}",
            (result.performance.ci_tests, result.performance.links_retained, scored, sepsets)
        );
        group.bench_function(format!("threads_{threads}"), |b| b.iter(&mut run));
    }
    group.finish();
}

criterion_group!(benches, bench_pcmci, bench_pcmci_target_parallel_scaling, bench_pcmci_wide);
criterion_main!(benches);
