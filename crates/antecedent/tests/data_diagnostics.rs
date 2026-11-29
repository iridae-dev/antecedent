//! Diagnostic lifecycle invariance and prepared-context integration.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::{
    BatchStudy, DataDiagnosticContext, DataDiagnostics, EstimatorId, RefuteSuite, Study,
    diagnose_data,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

fn study(diagnostics: Option<DataDiagnostics>) -> Study {
    let t: Vec<f64> = (0..200).map(|i| f64::from(i % 2)).collect();
    let y: Vec<f64> = (0..200).map(|i| 2. * t[i] + (i as f64).sin()).collect();
    let data = TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .data_diagnostics(diagnostics)
        .build()
        .unwrap()
}

#[test]
fn standalone_diagnostic_recovers_population_moments_from_five_values() {
    let values = [-2., -1., 0., 1., 2.];
    let data = TabularData::from_f64_columns([("x", values.as_slice())]).unwrap();
    let ctx = ExecutionContext::for_tests(7);
    let report =
        diagnose_data(&data, &DataDiagnostics::default(), &DataDiagnosticContext::default(), &ctx)
            .unwrap();
    assert_eq!(report.rows_complete, Some(5));
    assert_eq!(report.duplicate_rows, Some(0));
    let column = &report.columns[0];
    assert_eq!(column.sample_distinct, 5);
    // E[X²] = 2 and E[X⁴] = 34/5. Symmetry makes E[X³] zero.
    assert!(column.skewness.unwrap().abs() < 1e-14);
    assert!((column.excess_kurtosis.unwrap() + 1.3).abs() < 1e-14);
}

#[test]
fn prepared_diagnostic_recovers_the_declared_arm_counts_and_roles() {
    let ctx = ExecutionContext::for_tests(7);
    let prepared = study(None).prepare_deferred(&ctx).unwrap();
    let report = prepared.diagnose_data(&DataDiagnostics::default(), &ctx).unwrap();
    assert_eq!(report.rows_complete, Some(200));
    assert_eq!(report.treatment_arms["t"], vec![(0., 100), (1., 100)]);
    assert_eq!(report.context.roles["t"], "treatment");
    assert_eq!(report.context.roles["y"], "outcome");
}

#[test]
fn batch_diagnostic_keeps_member_order_and_distinct_arm_counts() {
    let t: Vec<f64> = (0..200).map(|i| f64::from(i % 2)).collect();
    let b: Vec<f64> = (0..200).map(|i| f64::from(u8::from(i % 4 == 0))).collect();
    let y: Vec<f64> = (0..200).map(|i| f64::from(i).sin()).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let query = |treatment| {
        AverageEffectQuery::binary_ate(VariableId::from_raw(treatment), VariableId::from_raw(2))
    };
    let ctx = ExecutionContext::for_tests(7);
    let batch = BatchStudy::new(data, graph)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .data_diagnostics(None)
        .prepare_deferred(&[query(1), query(0)], &ctx)
        .unwrap();
    let reports = batch.diagnose_data(&DataDiagnostics::default(), &ctx).unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[0].treatment_arms["b"], vec![(0., 150), (1., 50)]);
    assert_eq!(reports[1].treatment_arms["t"], vec![(0., 100), (1., 100)]);
    assert_eq!(reports[0].rows_complete, Some(200));
    assert_eq!(reports[1].rows_complete, Some(200));
    assert_eq!(reports[0].snapshot_identity, reports[1].snapshot_identity);
    assert_ne!(reports[0].context.plan_identity, reports[1].context.plan_identity);
}

#[test]
fn automatic_and_explicit_reports_do_not_change_scientific_contracts_or_estimates() {
    let ctx = ExecutionContext::for_tests(7);
    let enabled = study(Some(DataDiagnostics::default())).prepare_deferred(&ctx).unwrap();
    let disabled = study(None).prepare_deferred(&ctx).unwrap();
    assert!(disabled.data_diagnostics().is_none());
    let report = enabled.data_diagnostics().unwrap();
    assert_eq!(report.context.roles["t"], "treatment");
    assert_eq!(report.context.roles["y"], "outcome");
    assert_eq!(report, &disabled.diagnose_data(&DataDiagnostics::default(), &ctx).unwrap());
    let a = enabled.prepared_inspection().unwrap().summary();
    let b = disabled.prepared_inspection().unwrap().summary();
    assert_eq!(a["identities"], b["identities"]);
    assert!(a["data_diagnostics"].is_object());
}

#[test]
fn rebound_data_rebuilds_evidence_and_relationship_limits_are_explicit() {
    let ctx = ExecutionContext::for_tests(7);
    let prepared =
        study(Some(DataDiagnostics { max_sample_rows: Some(100), ..DataDiagnostics::default() }))
            .prepare_deferred(&ctx)
            .unwrap();
    assert!(
        prepared
            .data_diagnostics()
            .unwrap()
            .checks
            .iter()
            .any(|c| c.code == "data.relationships" && c.status == "not_evaluated")
    );
    let data =
        TabularData::from_f64_columns([("t", &[0., 1., 0., 1.][..]), ("y", &[0., 2., 1., 3.][..])])
            .unwrap();
    let rebound = prepared.rebind_data(data, &ctx).unwrap();
    assert_ne!(
        prepared.data_diagnostics().unwrap().identity,
        rebound.data_diagnostics().unwrap().identity
    );
    assert_eq!(rebound.data_diagnostics().unwrap().rows_total, 4);
}

#[test]
fn series_refresh_replaces_evidence_atomically_and_cancelled_refresh_keeps_it() {
    use antecedent_core::{Lag, TemporalEffectQuery};
    use antecedent_data::TimeSeriesData;
    use antecedent_graph::{TemporalDag, ensure_lagged};

    let series = |shift: f64| {
        let t: Vec<f64> = (0..80).map(|i| (f64::from(i) * 0.37).sin()).collect();
        let y: Vec<f64> = (0..80)
            .map(|i| {
                shift + if i == 0 { 0.0 } else { 1.5 * t[i - 1] } + (i as f64 * 0.61).cos() * 0.01
            })
            .collect();
        TimeSeriesData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())], 1).unwrap()
    };
    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    let ctx = ExecutionContext::for_tests(7);
    let mut prepared = Study::series(series(0.0))
        .graph(graph)
        .query(
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .with_horizon_steps(1),
        )
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let original = prepared.data_diagnostics().unwrap().clone();
    prepared.refresh_series(series(1.0), &ctx).unwrap();
    let refreshed = prepared.data_diagnostics().unwrap().clone();
    assert_ne!(original.identity, refreshed.identity);
    assert_ne!(original.snapshot_identity, refreshed.snapshot_identity);
    assert_eq!(original.rows_total, 80);
    ctx.cancellation.cancel();
    assert!(prepared.refresh_series(series(2.0), &ctx).is_err());
    assert_eq!(prepared.data_diagnostics().unwrap().identity, refreshed.identity);
}
