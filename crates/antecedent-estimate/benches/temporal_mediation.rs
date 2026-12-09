//! Temporal mediation sparse/stress benches .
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
use std::time::{Duration, Instant};

use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, MeasurementSpec, MediationContrast, MediationQuery,
    RoleHint, SmallRoleSet, Value, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_estimate::TemporalMediationEstimator;
use antecedent_expr::{CausalExprArena, IdentifiedEstimand};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

#[path = "../../../benches/soft_budget.rs"]
mod soft_budget;

fn mediated(n: usize) -> (TimeSeriesData, MediationQuery, IdentifiedEstimand) {
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "m", "y"] {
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
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 1..n {
        t[i] = 0.3 * t[i - 1] + 0.05 * (i as f64).sin() + 0.01 * ((i * 3) as f64).cos();
        m[i] = 0.7 * t[i - 1] + 0.02 * (i as f64).cos();
        y[i] = 0.5 * m[i] + 0.2 * t[i - 1] + 0.01 * (i as f64).sin();
    }
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(m), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let data = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let q = MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        [VariableId::from_raw(1)],
        MediationContrast::Mediated,
    );
    let mut arena = CausalExprArena::new();
    let functional =
        arena.frontdoor_ate(q.treatment, q.outcome, &q.mediators, Value::f64(1.0), Value::f64(0.0));
    let estimand = IdentifiedEstimand::frontdoor(
        "temporal_mediation.mediated",
        Arc::clone(&q.mediators),
        functional,
    );
    (data, q, estimand)
}

fn bench_mediation(c: &mut Criterion) {
    // Soft budgets (regime_mediation.md); 2× headroom for gate `--test` noise.
    const SPARSE_BUDGET: Duration = Duration::from_millis(10);
    const STRESS_BUDGET: Duration = Duration::from_millis(40);

    let est = TemporalMediationEstimator::new();
    c.bench_function("bayesian_mediation_n800_draws512", |b| {
        let (data, query, estimand) = mediated(800);
        let ctx = ExecutionContext::for_tests(12);
        let prep = antecedent_estimate::bayesian_mediation::prepare_temporal_mediation(
            &data, &estimand, &query, &ctx,
        )
        .unwrap();
        let mut workspace = antecedent_estimate::BayesianGCompWorkspace::default();
        let first = antecedent_estimate::BayesianGComputationAte::conjugate().with_n_draws(512);
        let mut second = first.clone();
        second.seed = first.seed.wrapping_add(1);
        b.iter(|| {
            let status = antecedent_core::IdentificationStatus::NonparametricallyIdentified;
            let m = first.fit(&prep[0], status, &mut workspace, &ctx).unwrap();
            let y = second.fit(&prep[1], status, &mut workspace, &ctx).unwrap();
            let post = antecedent_estimate::bayesian_mediation::compose_temporal_mediation(
                &m, &y, &query, status,
            )
            .unwrap();
            assert_eq!(post.draws.values.len(), 512 * 4); // retained payload is O(draws), not O(rows*draws)
            black_box(post);
        });
    });

    c.bench_function("mediation_sparse_200", |b| {
        let (data, q, estimand) = mediated(200);
        b.iter(|| {
            let r =
                est.estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(1)).unwrap();
            black_box(r.mediated);
        });
    });
    c.bench_function("mediation_stress_800", |b| {
        let (data, q, estimand) = mediated(800);
        b.iter(|| {
            let r =
                est.estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(2)).unwrap();
            black_box(r.total);
        });
    });

    {
        let (data, q, estimand) = mediated(200);
        let t0 = Instant::now();
        let r = est.estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(1)).unwrap();
        let elapsed = t0.elapsed();
        assert!(r.mediated.is_some());
        soft_budget::check(elapsed < SPARSE_BUDGET, || {
            format!("mediation_sparse_200 exceeded soft budget: {elapsed:?} >= {SPARSE_BUDGET:?}")
        });
    }
    {
        let (data, q, estimand) = mediated(800);
        let t0 = Instant::now();
        let r = est.estimate_kernel(&data, &estimand, &q, &ExecutionContext::for_tests(2)).unwrap();
        let elapsed = t0.elapsed();
        assert!(r.total.is_some());
        soft_budget::check(elapsed < STRESS_BUDGET, || {
            format!("mediation_stress_800 exceeded soft budget: {elapsed:?} >= {STRESS_BUDGET:?}")
        });
    }
}

criterion_group!(benches, bench_mediation);
criterion_main!(benches);
