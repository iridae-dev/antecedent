//! Engineering tests of the surface `data_diagnostics.rs` covers. `data_diagnostics.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::{BatchStudy, DataDiagnostics, EstimatorId, RefuteSuite, Study};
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

#[test]
fn execution_reuses_the_bound_report_and_rebinding_replaces_it() {
    let ctx = ExecutionContext::for_tests(7);
    let next = ExecutionContext::for_tests(8);
    let prepared = study(Some(DataDiagnostics::default())).prepare_deferred(&ctx).unwrap();
    let report = prepared.data_diagnostics().unwrap();
    let ready = prepared.materialize(&ctx).unwrap();
    ready.estimate_retained(&ctx).unwrap();
    assert!(std::ptr::eq(report, ready.data_diagnostics().unwrap()));
    let changed = ready.reconfigure_execution(&next).unwrap();
    assert!(std::ptr::eq(report, changed.data_diagnostics().unwrap()));

    let table = |n: usize| {
        let t: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
        let y: Vec<_> = (0..n).map(|i| 2. * t[i] + (i as f64).sin()).collect();
        TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())]).unwrap()
    };
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let batch = BatchStudy::new(table(200), graph)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .prepare_deferred(&[query], &ctx)
        .unwrap();
    let original = batch.data_diagnostics()[0].unwrap();
    let result = batch.execute_retained(&ctx).unwrap();
    let again = result.prepared().execute_retained(&next).unwrap();
    for completed in [&result, &again] {
        assert!(std::ptr::eq(original, completed.prepared().data_diagnostics()[0].unwrap()));
    }
    let rebound = batch.rebind_data(table(300), &ctx).unwrap();
    let new = rebound.data_diagnostics()[0].unwrap();
    assert_eq!(new.rows_complete, Some(300));
    assert_ne!(original.snapshot_identity, new.snapshot_identity);
}

#[test]
fn retained_model_rebinds_diagnostics_to_each_query_and_policy() {
    use antecedent::analysis::mechanism_reuse::{
        admit_retained_mechanism, retain_fitted_mechanism,
    };
    use antecedent::query::{CausalQuery, SimulateQuery, SimulationTarget};
    let x: Vec<_> = (0..200).map(|i| f64::from(i % 2)).collect();
    let y: Vec<_> = (0..200).map(|i| 2. * x[i] + (i as f64).sin()).collect();
    let table = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let model = |active, policy| {
        Study::tabular(table.clone())
            .graph(graph.clone())
            .query(CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::UnitEffects {
                treatment: VariableId::from_raw(0),
                outcome: VariableId::from_raw(1),
                active,
                control: 0.0,
            })))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .data_diagnostics(policy)
            .build()
            .unwrap()
    };
    let ctx = ExecutionContext::for_tests(7);
    let source = model(1.0, Some(DataDiagnostics::default())).prepare(&ctx).unwrap();
    let fit = retain_fitted_mechanism(&source).unwrap();
    for policy in [
        Some(DataDiagnostics::default()),
        Some(DataDiagnostics { max_sample_rows: Some(50), ..DataDiagnostics::default() }),
        None,
    ] {
        let q = model(2.0, policy);
        let fresh = q.prepare(&ctx).unwrap();
        let reused = admit_retained_mechanism(&fit, &q, &ctx).unwrap().prepare(&ctx).unwrap();
        assert_eq!(fresh.data_diagnostics(), reused.data_diagnostics());
        if let Some(report) = reused.data_diagnostics() {
            assert_ne!(
                report.context.plan_identity,
                source.data_diagnostics().unwrap().context.plan_identity
            );
        }
    }
    let invalid = model(
        2.0,
        Some(DataDiagnostics { max_sample_rows: Some(0), ..DataDiagnostics::default() }),
    );
    assert!(admit_retained_mechanism(&fit, &invalid, &ctx).is_err());
}
