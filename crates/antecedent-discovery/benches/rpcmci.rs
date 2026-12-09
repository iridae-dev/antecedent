//! Regime discovery sparse/stress benches .
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_discovery::{
    DiscoveryConstraints, DiscoveryWorkspace, PcmciPlus, Rpcmci, TemporalConstraints,
    two_regime_half_split,
};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

#[path = "../../../benches/soft_budget.rs"]
mod soft_budget;

fn two_regime_series(n: usize) -> TimeSeriesData {
    let mut b = CausalSchemaBuilder::new();
    for name in ["x", "y"] {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mid = n / 2;
    for t in 1..n {
        if t < mid {
            x[t] = 0.6 * x[t - 1] + 0.05 * (t as f64).sin();
            y[t] = 0.5 * x[t] + 0.1 * y[t - 1];
        } else {
            x[t] = 0.2 * x[t - 1] + 0.05 * (t as f64).cos();
            y[t] = -0.4 * x[t] + 0.1 * y[t - 1];
        }
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(x), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

fn bench_rpcmci(c: &mut Criterion) {
    // Soft budgets from benches/baselines/regime_mediation.md (Apple M1 class).
    const SPARSE_BUDGET: Duration = Duration::from_millis(500);
    const STRESS_BUDGET: Duration = Duration::from_secs(2);

    let plus = PcmciPlus::new().with_fdr(false).with_constraints(DiscoveryConstraints {
        temporal: TemporalConstraints { max_lag: Lag::from_raw(1), min_lag: Lag::CONTEMPORANEOUS },
        alpha: 0.2,
        max_cond_size: 1,
        ..DiscoveryConstraints::default()
    });
    // Caller-supplied labels: no alternating collapse.
    let alg = Rpcmci::new().with_min_regime_len(30).with_alternating_iters(0).with_pcmci_plus(plus);
    let vars = [VariableId::from_raw(0), VariableId::from_raw(1)];

    c.bench_function("rpcmci_sparse_120", |b| {
        let data = two_regime_series(120);
        let assign = two_regime_half_split(120);
        b.iter(|| {
            let mut ws = DiscoveryWorkspace::default();
            let r = alg
                .run_kernel(&data, &vars, &assign, &mut ws, &ExecutionContext::for_tests(1))
                .unwrap();
            black_box(r.graphs.graphs.len());
        });
    });

    c.bench_function("rpcmci_stress_240", |b| {
        let data = two_regime_series(240);
        let assign = two_regime_half_split(240);
        b.iter(|| {
            let mut ws = DiscoveryWorkspace::default();
            let r = alg
                .run_kernel(&data, &vars, &assign, &mut ws, &ExecutionContext::for_tests(2))
                .unwrap();
            black_box(r.graphs.graphs.len());
        });
    });

    // Gate `--test` path: single timed iteration must stay under soft budgets.
    {
        let data = two_regime_series(120);
        let assign = two_regime_half_split(120);
        let mut ws = DiscoveryWorkspace::default();
        let t0 = Instant::now();
        let r = alg
            .run_kernel(&data, &vars, &assign, &mut ws, &ExecutionContext::for_tests(1))
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(r.graphs.graphs.len(), 2);
        soft_budget::check(elapsed < SPARSE_BUDGET, || {
            format!("rpcmci_sparse_120 exceeded soft budget: {elapsed:?} >= {SPARSE_BUDGET:?}")
        });
    }
    {
        let data = two_regime_series(240);
        let assign = two_regime_half_split(240);
        let mut ws = DiscoveryWorkspace::default();
        let t0 = Instant::now();
        let r = alg
            .run_kernel(&data, &vars, &assign, &mut ws, &ExecutionContext::for_tests(2))
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(r.graphs.graphs.len(), 2);
        soft_budget::check(elapsed < STRESS_BUDGET, || {
            format!("rpcmci_stress_240 exceeded soft budget: {elapsed:?} >= {STRESS_BUDGET:?}")
        });
    }
}

criterion_group!(benches, bench_rpcmci);
criterion_main!(benches);
