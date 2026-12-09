//! Event align + Panel stacked estimate facade paths.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{RefuteSuite, Study};
use antecedent_contract::DataClassification;
use antecedent_core::{
    CausalSchemaBuilder, ExecutionContext, Lag, MeasurementSpec, RoleHint, SmallRoleSet,
    TemporalEffectQuery, TemporalPolicy, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, PanelData, PanelUnit, SamplingRegularity,
    TimeIndex, TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{TemporalCpdag, TemporalDag, ensure_lagged};

fn xy_series(n: usize, seed: f64) -> TimeSeriesData {
    xy_series_regular(n, seed, 1)
}

fn xy_series_regular(n: usize, seed: f64, interval_ns: u64) -> TimeSeriesData {
    let mut b = CausalSchemaBuilder::new();
    b.add_variable(
        "x",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "y",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    let schema = b.build().unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = ((t as f64) * 0.07 + seed).sin();
        y[t] = 0.8 * x[t - 1];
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
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns }, length: n },
    )
    .unwrap()
}

fn lagged_xy_graph() -> TemporalDag {
    let mut g = TemporalDag::empty();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(x1, y0).unwrap();
    g
}

#[test]
fn panel_stacked_estimate_with_cluster_se() {
    let panel = PanelData::try_new(Arc::from([
        PanelUnit { unit_id: 0, series: xy_series(180, 0.1) },
        PanelUnit { unit_id: 1, series: xy_series(180, 0.4) },
        PanelUnit { unit_id: 2, series: xy_series(180, 0.7) },
    ]))
    .unwrap();
    let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1));
    let analysis = Study::panel(panel)
        .graph(lagged_xy_graph())
        .temporal_query(q)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let result = analysis.run(&ExecutionContext::for_tests(2)).unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - 0.8).abs() < 1e-9,
        "ate={}",
        result.estimate().as_effect().unwrap().ate
    );
    assert_eq!(result.logical_plan.data_classification, DataClassification::Panel);
    assert!(result.estimate().as_effect().unwrap().se_analytic().is_finite());
    assert!(
        result.unit().unwrap().record_id().ends_with("#panel_temporal_effect_dag"),
        "panel effect must not inherit the series unit"
    );
}

fn pulse_query() -> TemporalEffectQuery {
    TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
}

#[test]
fn panel_class_pulse_uses_completion_masses() {
    let panel = PanelData::try_new(Arc::from([
        PanelUnit { unit_id: 0, series: xy_series(180, 0.1) },
        PanelUnit { unit_id: 1, series: xy_series(180, 0.4) },
        PanelUnit { unit_id: 2, series: xy_series(180, 0.7) },
    ]))
    .unwrap();
    let result = Study::panel(panel)
        .graph(TemporalCpdag::from_temporal_dag(&lagged_xy_graph()))
        .temporal_query(pulse_query())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(2))
        .unwrap();
    assert_eq!(result.logical_plan.data_classification, DataClassification::Panel);
    assert!(result.unit().unwrap().record_id().ends_with("#panel_temporal_effect_class"));
    assert!(
        (result.estimate().as_effect().unwrap().ate - 0.8).abs() < 1e-9,
        "ate={}",
        result.estimate().as_effect().unwrap().ate
    );
    assert!(result.structural_response.is_some(), "class Pulse must publish completion masses");
    assert!(
        result.diagnostics.iter().any(|item| {
            item.code.as_ref() == "estimate.temporal_effect.panel.class.cluster_units"
        }),
        "missing panel class diagnostic"
    );
}

#[test]
fn multi_env_pulse_pools_every_environment() {
    use antecedent_data::MultiEnvironmentData;
    use common::panel_dgp::{UnitSpec, lagged_ty_dag, pulse_query, series, unit_series};
    // Two environments with different slopes: the effect must not be environment 0's,
    // and it must not depend on the argument order.
    let first = unit_series(UnitSpec::iid(300, 0.3), 170);
    let second = unit_series(UnitSpec::iid(300, 2.1), 171);
    let run = |series: [TimeSeriesData; 2]| {
        Study::series_multi(MultiEnvironmentData::try_new(Arc::from(series)).unwrap())
            .graph(lagged_ty_dag())
            .temporal_query(pulse_query())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(2))
            .unwrap()
    };
    let one = |series: TimeSeriesData| {
        Study::series(series)
            .graph(lagged_ty_dag())
            .temporal_query(pulse_query())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(2))
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate
    };
    let (a, b) = (one(first.clone()), one(second.clone()));
    assert!((b - a).abs() > 1.0, "the environments must disagree: {a} vs {b}");
    let forward = run([first.clone(), second.clone()]);
    let reversed = run([second, first]);
    assert!(
        (forward.estimate().as_effect().unwrap().ate
            - reversed.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-9,
        "argument order changed the answer: {} vs {}",
        forward.estimate().as_effect().unwrap().ate,
        reversed.estimate().as_effect().unwrap().ate
    );
    assert!(
        forward.estimate().as_effect().unwrap().ate > a.min(b) + 0.2
            && forward.estimate().as_effect().unwrap().ate < a.max(b) - 0.2,
        "the pooled effect must use both environments: {} (envs {a}, {b})",
        forward.estimate().as_effect().unwrap().ate
    );
    assert_eq!(forward.logical_plan.data_classification, DataClassification::MultiEnvironment);
    assert!(forward.unit().unwrap().record_id().ends_with("#multi_environment_temporal_effect"));
    assert!(
        forward.diagnostics.iter().any(|d| {
            d.code.as_ref() == "estimate.temporal_effect.panel.estimand"
                && d.fields
                    .iter()
                    .any(|(k, v)| k.as_ref() == "cluster" && v.as_ref() == "environment")
        }),
        "the pooled multi-environment estimand must be named"
    );
    assert!(forward.estimate().as_effect().unwrap().se_analytic().is_finite());

    // Identical treatment rows give both environments equal centered treatment sum of squares.
    // The pooled slope is (0.3 + 2.1) / 2, even when the intercepts differ.
    let treatment: Vec<_> = (0..240).map(|i| (f64::from(i) * 0.17).sin()).collect();
    let covariate = vec![0.0; treatment.len()];
    let exact = |slope: f64, intercept: f64| {
        let outcome: Vec<_> = std::iter::once(0.0)
            .chain(treatment.iter().take(treatment.len() - 1).map(|x| intercept + slope * x))
            .collect();
        series(&treatment, &outcome, &covariate)
    };
    let exact_result = run([exact(0.3, 2.0), exact(2.1, 5.0)]);
    let estimate = exact_result.estimate().as_effect().unwrap().ate;
    assert!((estimate - 1.2).abs() < 1e-9, "equal-design pooled slope: {estimate}");
}
