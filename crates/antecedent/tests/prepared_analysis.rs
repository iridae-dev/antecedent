//! Prepared analysis re-estimate conformance (backlog B).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent::analysis::RetainedOperation;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, LatencyMode,
    PreparedStudy, RefuteSuite, Study,
};
use antecedent_contract::TransformIntent;
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchemaBuilder, ConditionalEffectQuery, ExecutionContext,
    IdentificationStatus, Intervention, InterventionalDistributionQuery, Lag, MeasurementSpec,
    MediationContrast, MediationQuery, PathSpecificEffectQuery, RoleHint, SmallRoleSet, Value,
    ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TabularData, TimeIndex,
    TimeSeriesData, ValidityBitmap,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, Pag, TemporalDag, ensure_lagged};
use antecedent_io::{causal_query_to_wire, executed_functional_labels, replay_analysis_result};

#[path = "fixtures_common/mod.rs"]
mod common;

// The confounded static ATE study five suites run, in one owner.
use common::fixtures::confounded_scm;

/// Independent reference for the confounded fixture: the coefficient on `t` in the ordinary
/// least-squares fit of `y` on `[1, t, z]`, solved from the normal equations in-test. `adjusted =
/// false` drops `z`, giving the naive difference of means that the confounding biases.
#[allow(
    clippy::needless_range_loop,
    reason = "the bounded reference fixture preserves its exact calculations and local structure"
)]
fn ols_treatment_coefficient(data: &TabularData, adjusted: bool) -> f64 {
    use antecedent_data::TableView;
    let col = |i: u32| data.float64_slice(VariableId::from_raw(i)).unwrap().to_vec();
    let (t, y, z) = (col(0), col(1), col(2));
    let k = if adjusted { 3 } else { 2 };
    let row = |i: usize| if adjusted { vec![1.0, t[i], z[i]] } else { vec![1.0, t[i]] };
    let mut a = vec![vec![0.0; k + 1]; k];
    for i in 0..t.len() {
        let x = row(i);
        for r in 0..k {
            for c in 0..k {
                a[r][c] += x[r] * x[c];
            }
            a[r][k] += x[r] * y[i];
        }
    }
    for p in 0..k {
        let piv = (p..k).max_by(|&u, &v| a[u][p].abs().total_cmp(&a[v][p].abs())).unwrap();
        a.swap(p, piv);
        for r in 0..k {
            if r != p {
                let f = a[r][p] / a[p][p];
                for c in p..=k {
                    let v = a[p][c];
                    a[r][c] -= f * v;
                }
            }
        }
    }
    a[1][k] / a[1][1]
}

/// Front-door functional `E[Y | do(T = level)] = sum_m P(m | t = level) sum_t' P(t') E[Y | t', m]`
/// computed by exact counting over the observed rows, independent of the product's estimators.
fn frontdoor_do_mean(t: &[f64], m: &[f64], y: &[f64], level: f64) -> f64 {
    let n = t.len() as f64;
    let mut total = 0.0;
    for mv in [0.0, 1.0] {
        let (in_level, with_m) = (
            t.iter().filter(|&&x| x == level).count() as f64,
            t.iter().zip(m).filter(|&(&x, &mi)| x == level && mi == mv).count() as f64,
        );
        let mut inner = 0.0;
        for tv in [0.0, 1.0] {
            let p_t = t.iter().filter(|&&x| x == tv).count() as f64 / n;
            let cell: Vec<f64> =
                (0..t.len()).filter(|&i| t[i] == tv && m[i] == mv).map(|i| y[i]).collect();
            inner += p_t * cell.iter().sum::<f64>() / cell.len() as f64;
        }
        total += with_m / in_level * inner;
    }
    total
}

fn build_analysis(data: TabularData, dag: Dag, query: AverageEffectQuery) -> Study {
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

#[test]
fn prepared_reestimate_matches_fresh_analyze() {
    let (data, dag, query) = confounded_scm(500, 19);
    let ctx = ExecutionContext::for_tests(1);

    let fresh = build_analysis(data.clone(), dag.clone(), query.clone()).run(&ctx).unwrap();

    let prepared = build_analysis(data.clone(), dag, query).prepare(&ctx).unwrap();
    assert!(
        !matches!(prepared.retained_operation(), RetainedOperation::BayesianGcomp { .. }),
        "frequentist mean ATE must not claim the Bayesian g-computation route"
    );
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();

    assert!(first.estimate().as_effect().unwrap().ate.is_finite());
    // Independent z-adjusted OLS reference; the confounded naive contrast is far from it, so a
    // dropped adjustment cannot pass.
    let reference = ols_treatment_coefficient(&data, true);
    assert!((ols_treatment_coefficient(&data, false) - reference).abs() > 0.2);
    assert!(
        (first.estimate().as_effect().unwrap().ate - reference).abs() < 1e-8,
        "ate={} reference={reference}",
        first.estimate().as_effect().unwrap().ate
    );
    assert!(
        (first.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert!(
        (second.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert_eq!(
        format!("{:?}", first.identification.status),
        format!("{:?}", fresh.identification.status)
    );
    assert_eq!(first.estimand.adjustment_set, fresh.estimand.adjustment_set);
    assert_eq!(first.physical_plan.plan_id, fresh.physical_plan.plan_id);
    assert_eq!(second.physical_plan.plan_id, first.physical_plan.plan_id);

    // One-shot linear adjustment now runs through the same prepared boundary,
    // so all three executions reuse identification prepared before fitting.
    for result in [&fresh, &first, &second] {
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "prepared estimate missing exec.identify.cached diagnostic"
        );
    }
}

#[test]
fn prepared_accepted_graph_and_cheap_validation_reuse_identification() {
    let (data, dag, query) = confounded_scm(400, 47);
    let ctx = ExecutionContext::for_tests(1);
    let analysis = Study::tabular(data.clone())
        .graph(AcceptedGraph::from(dag))
        .query(query)
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::Cheap)
        .build()
        .unwrap();
    let fresh = analysis.run(&ctx).unwrap();
    let prepared = analysis.prepare(&ctx).unwrap();
    let click = prepared.estimate(&data, &ctx).unwrap();
    assert!(
        (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    assert!(!click.refutations.is_empty(), "cheap suite must still run on a prepared click");
    assert_eq!(analysis.structure_source(), antecedent::StructureSource::Accepted);
    assert_eq!(analysis.support_status().unwrap().as_str(), "supported");
}

#[test]
fn supplied_dag_is_explicit_structure_source() {
    let (data, dag, query) = confounded_scm(80, 11);
    let analysis = build_analysis(data, dag, query);
    assert_eq!(analysis.structure_source(), antecedent::StructureSource::Explicit);
    assert_eq!(analysis.support_status().unwrap().as_str(), "supported");
}

#[test]
fn prepared_refresh_rejects_schema_mismatch() {
    let (data, dag, query) = confounded_scm(200, 23);
    let ctx = ExecutionContext::for_tests(1);
    let mut prepared = build_analysis(data.clone(), dag, query).prepare(&ctx).unwrap();

    let (other, _, _) = confounded_scm(50, 29);
    // Same SCM schema actually — rebuild with different variable names.
    let mut b = CausalSchemaBuilder::new();
    b.add_variable(
        "treatment",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "outcome",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    let schema = b.build().unwrap();
    let n = 10;
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(vec![0.0; n]),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(vec![0.0; n]),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let bad = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let err = rebind_estimate(&mut prepared, bad, &ctx).unwrap_err();
    assert!(matches!(err, antecedent::CausalError::Compile { .. }), "unexpected: {err}");
    // Original data still works after failed refresh.
    let ok = prepared.estimate(&data, &ctx).unwrap();
    assert!(ok.estimate().as_effect().unwrap().ate.is_finite());
    let _ = other;
}

/// Records progress labels; `identify.compute` fires only when identification
/// is actually computed, so a prepared click can be shown to skip it.
#[derive(Default)]
struct RecordingProgress(std::sync::Mutex<Vec<String>>);

impl antecedent_core::ProgressSink for RecordingProgress {
    fn report(&self, _fraction: f64, stage: &str) {
        self.0.lock().unwrap().push(stage.to_owned());
    }
}

fn identify_computations(sink: &RecordingProgress) -> usize {
    sink.0.lock().unwrap().iter().filter(|stage| stage.as_str() == "identify.compute").count()
}

#[test]
fn prepared_second_shot_reuses_identification() {
    let (data, dag, query) = confounded_scm(800, 31);
    let sink = Arc::new(RecordingProgress::default());
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.progress = Some(Arc::clone(&sink) as Arc<dyn antecedent_core::ProgressSink>);

    let analysis = build_analysis(data.clone(), dag.clone(), query.clone());
    let _ = analysis.inspect().unwrap();
    assert_eq!(identify_computations(&sink), 0, "inspect must not identify");
    let mut prepared = analysis.prepare(&ctx).unwrap();
    assert_eq!(identify_computations(&sink), 1, "prepare computes identification once");
    let first = prepared.estimate(&data, &ctx).unwrap();
    let _ = prepared.refute(&first, &data, RefuteSuite::Cheap, &ctx).unwrap();
    let _ = rebind_estimate(&mut prepared, data.clone(), &ctx).unwrap();
    let third = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(prepared.plan().record.plan_id.as_ref(), third.physical_plan.plan_id.as_ref());
    assert!(
        third.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "prepared second shot did not hit the identification cache"
    );
    assert_eq!(
        identify_computations(&sink),
        1,
        "inspect/estimate/refute/refresh/estimate must not compute identification again"
    );
}

fn build_bayesian_analysis(data: TabularData, dag: Dag, query: AverageEffectQuery) -> Study {
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .latency_mode(LatencyMode::Interactive)
        .refute(RefuteSuite::None)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .build()
        .unwrap()
}

#[test]
fn prepared_bayesian_reestimate_matches_fresh_analyze() {
    let (data, dag, query) = confounded_scm(300, 53);
    let ctx = ExecutionContext::for_tests(1);

    let fresh =
        build_bayesian_analysis(data.clone(), dag.clone(), query.clone()).run(&ctx).unwrap();
    let study = build_bayesian_analysis(data.clone(), dag, query.clone());
    let prepared = study.prepare(&ctx).unwrap();
    drop(study);
    let RetainedOperation::BayesianGcomp { operation: checked, .. } = prepared.retained_operation()
    else {
        panic!("static Bayesian mean ATE retains its checked route receipt")
    };
    assert_eq!(checked.query(), &query);
    let first = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(checked.estimand().adjustment_set, first.estimand.adjustment_set);

    assert!(first.estimate().as_effect().unwrap().ate.is_finite());
    let reference = ols_treatment_coefficient(&data, true);
    assert!(
        // Conjugate-prior shrinkage and draw noise move the posterior mean by < 0.01 here.
        (first.estimate().as_effect().unwrap().ate - reference).abs() < 0.03,
        "ate={} reference={reference}",
        first.estimate().as_effect().unwrap().ate
    );
    // Bit-identical ATE and posterior summaries between the prepared click and
    // a fresh, un-prepared run: identification caching must not perturb the
    // downstream Bayesian fit (same prep, prior, draws, seed).
    assert_eq!(
        first.estimate().as_effect().unwrap().ate.to_bits(),
        fresh.estimate().as_effect().unwrap().ate.to_bits()
    );
    assert_eq!(first.estimand.adjustment_set, fresh.estimand.adjustment_set);
    assert_eq!(
        format!("{:?}", first.identification.status),
        format!("{:?}", fresh.identification.status)
    );

    let first_post = first.posterior.as_ref().expect("prepared run must carry a posterior");
    let fresh_post = fresh.posterior.as_ref().expect("fresh run must carry a posterior");
    assert_eq!(first_post.summaries.n_draws, fresh_post.summaries.n_draws);
    let first_bits: Vec<u64> = first_post.summaries.mean.iter().map(|v| v.to_bits()).collect();
    let fresh_bits: Vec<u64> = fresh_post.summaries.mean.iter().map(|v| v.to_bits()).collect();
    assert_eq!(first_bits, fresh_bits);
    let first_sd_bits: Vec<u64> = first_post.summaries.sd.iter().map(|v| v.to_bits()).collect();
    let fresh_sd_bits: Vec<u64> = fresh_post.summaries.sd.iter().map(|v| v.to_bits()).collect();
    assert_eq!(first_sd_bits, fresh_sd_bits);

    // One-shot execution now prepares the sealed Bayesian plan before fitting.
    for result in [&fresh, &first] {
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "sealed Bayesian estimate missing exec.identify.cached diagnostic"
        );
    }
}

#[test]
fn prepared_bayesian_two_clicks_agree_exactly() {
    let (data, dag, query) = confounded_scm(250, 61);
    let ctx = ExecutionContext::for_tests(1);
    let prepared = build_bayesian_analysis(data.clone(), dag, query).prepare(&ctx).unwrap();

    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();

    assert_eq!(
        first.estimate().as_effect().unwrap().ate.to_bits(),
        second.estimate().as_effect().unwrap().ate.to_bits()
    );
    let first_post = first.posterior.as_ref().expect("posterior");
    let second_post = second.posterior.as_ref().expect("posterior");
    let first_bits: Vec<u64> = first_post.summaries.mean.iter().map(|v| v.to_bits()).collect();
    let second_bits: Vec<u64> = second_post.summaries.mean.iter().map(|v| v.to_bits()).collect();
    assert_eq!(first_bits, second_bits);
    for result in [&first, &second] {
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "prepared Bayesian click missing exec.identify.cached diagnostic"
        );
    }
}

#[test]
fn prepare_accepts_temporal_effect_query_and_reuses_identification() {
    use antecedent_core::{Lag, TemporalEffectQuery, TemporalPolicy};
    use antecedent_data::{SamplingRegularity, TimeIndex, TimeSeriesData};
    use antecedent_graph::{TemporalDag, ensure_lagged};

    let n = 60usize;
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
        x[t] = ((t as f64) * 0.05).sin();
        y[t] = 0.5 * x[t - 1];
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
    let series = TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap();
    let mut g = TemporalDag::empty();
    let x1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(x1, y0).unwrap();
    let q = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);

    let study = Study::series(series.clone())
        .graph(g)
        .temporal_query(q)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let prepared = study.prepare(&ctx).unwrap();
    let click = prepared.estimate_series(&series, &ctx).unwrap();
    assert!(
        click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "prepared TemporalEffect estimate_series must reuse identification"
    );
    assert!(click.estimate().as_effect().unwrap().ate.is_finite());
    assert!((click.effect() - 0.5).abs() < 1e-8, "effect={}", click.effect());
    let contract = prepared.contract().unwrap();
    assert!(contract.identities.identification_product.is_some());
    let bytes = prepared.encode_contracted_result(&click, "prepared-pulse", &ctx).unwrap();
    let consumed = replay_analysis_result(&bytes).unwrap();
    assert_eq!(
        consumed.acceptance.unresolved.as_ref(),
        &[std::sync::Arc::<str>::from("dependencies.checked_temporal_dag_effect_operation")]
    );
    let labels: std::collections::HashMap<_, _> = executed_functional_labels(
        &consumed.contract.as_ref().expect("verified contract").target.query,
    )
    .into_iter()
    .collect();
    assert_eq!(labels["query_kind"], "temporal_effect");
    assert!(labels["temporal_coordinates"].contains("horizon:1"));
}

#[test]
fn refresh_updates_retained_data() {
    let (data1, dag, query) = confounded_scm(400, 41);
    let (data2, _, _) = confounded_scm(400, 43);
    let ctx = ExecutionContext::for_tests(1);
    let (data1_ref, data2_ref) = (data1.clone(), data2.clone());
    let mut prepared: PreparedStudy =
        build_analysis(data1.clone(), dag, query).prepare(&ctx).unwrap();
    let a =
        rebind_estimate(&mut prepared, data1, &ctx).unwrap().estimate().as_effect().unwrap().ate;
    let b =
        rebind_estimate(&mut prepared, data2, &ctx).unwrap().estimate().as_effect().unwrap().ate;
    // Each refresh estimates its own data: both equal a fresh run on the data bound at that
    // moment, and the two differ.
    let fresh = |data: &TabularData| {
        let (_, dag, query) = confounded_scm(400, 41);
        build_analysis(data.clone(), dag, query)
            .run(&ctx)
            .unwrap()
            .estimate()
            .as_effect()
            .unwrap()
            .ate
    };
    assert!((a - fresh(&data1_ref)).abs() < 1e-8, "a={a}");
    assert!((b - fresh(&data2_ref)).abs() < 1e-8, "b={b}");
    assert!((a - b).abs() > 1e-6);
}

// -- ConditionalEffect / PathSpecific / InterventionalDistribution staging -----------------

/// Deterministic 3-column continuous fixture (no RNG): `t -> y <- w` interaction table.
fn conditional_effect_fixture() -> (TabularData, Dag, ConditionalEffectQuery) {
    let n = 120usize;
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "w"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let w: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
    let y: Vec<f64> =
        t.iter().zip(w.iter()).map(|(&ti, &wi)| 1.0 + 2.0 * ti + 0.5 * ti * wi).collect();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(0), Arc::from(t), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(1), Arc::from(y), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(VariableId::from_raw(2), Arc::from(w), ValidityBitmap::all_valid(n))
                .unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    let inner = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1))
        .with_effect_modifiers([VariableId::from_raw(2)]);
    let query = ConditionalEffectQuery::try_new(inner).unwrap();
    (data, g, query)
}

/// Deterministic discrete chain `t -> m -> y` (no direct edge): all-path natural effect.
fn path_specific_fixture() -> (TabularData, Dag, PathSpecificEffectQuery) {
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "m", "y"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let mut t_vals = Vec::new();
    let mut m_vals = Vec::new();
    let mut y_vals = Vec::new();
    for (t, m, y, count) in [
        (0.0, 0.0, 0.0, 40),
        (0.0, 0.0, 1.0, 10),
        (0.0, 1.0, 0.0, 10),
        (0.0, 1.0, 1.0, 40),
        (1.0, 0.0, 0.0, 10),
        (1.0, 0.0, 1.0, 10),
        (1.0, 1.0, 0.0, 10),
        (1.0, 1.0, 1.0, 70),
    ] {
        for _ in 0..count {
            t_vals.push(t);
            m_vals.push(m);
            y_vals.push(y);
        }
    }
    let n = t_vals.len();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(t_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(m_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(2),
                Arc::from(y_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let query = PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(2))
        .with_path_nodes([VariableId::from_raw(1)]);
    (data, g, query)
}

/// Deterministic confounded `z -> t -> y <- z` count table (8 cells): interventional
/// distribution `P(y | do(t=1))`.
fn distribution_fixture() -> (TabularData, Dag, InterventionalDistributionQuery) {
    let mut b = CausalSchemaBuilder::new();
    for name in ["t", "y", "z"] {
        b.add_variable(
            name,
            antecedent_core::ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let combos = [
        (0.0, 0.0, 0.0, 21),
        (0.0, 0.0, 1.0, 9),
        (0.0, 1.0, 0.0, 4),
        (0.0, 1.0, 1.0, 16),
        (1.0, 0.0, 0.0, 12),
        (1.0, 0.0, 1.0, 3),
        (1.0, 1.0, 0.0, 14),
        (1.0, 1.0, 1.0, 21),
    ];
    let mut t_vals = Vec::new();
    let mut y_vals = Vec::new();
    let mut z_vals = Vec::new();
    for (z, t, y, count) in combos {
        for _ in 0..count {
            z_vals.push(z);
            t_vals.push(t);
            y_vals.push(y);
        }
    }
    let n = t_vals.len();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                Arc::from(t_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                Arc::from(y_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(2),
                Arc::from(z_vals),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let mut g = Dag::with_variables(3);
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    g.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = InterventionalDistributionQuery::new(
        VariableId::from_raw(1),
        [Intervention::set(VariableId::from_raw(0), Value::f64(1.0))],
    );
    (data, g, query)
}

fn assert_prepared_contract_consume(
    prepared: &PreparedStudy,
    result: &antecedent::StudyResult,
    ctx: &ExecutionContext,
    artifact_id: &str,
    query_kind: &str,
    expected_dependency: Option<&str>,
) {
    let inspected_id = prepared.contract().unwrap().identities.target;
    let preview = prepared.preview_transform(TransformIntent::CompatibleDataReplace).unwrap();
    assert!(!preview.refused);
    let contract = prepared.contract().unwrap();
    assert_eq!(inspected_id, contract.identities.target);
    let claim = result.claim(&contract, ctx).unwrap();
    assert_eq!(claim.identities.program, contract.identities.program);
    let bytes = prepared.encode_contracted_result(result, artifact_id, ctx).unwrap();
    let consumed = replay_analysis_result(&bytes).unwrap();
    if let Some(dependency) = expected_dependency {
        // A conditional target also leaves the estimand-criterion check unevaluated: the
        // consumer's criterion check covers the marginal average effect only.
        let mut expected = vec![std::sync::Arc::<str>::from(dependency)];
        if query_kind == "conditional_effect" {
            expected.push("dependencies.identification_estimand_criterion".into());
        }
        assert_eq!(consumed.acceptance.unresolved.as_ref(), expected.as_slice());
    } else {
        assert!(
            consumed.acceptance.accepts_as_replayed_program(),
            "{query_kind} artifact unresolved: {:?}",
            consumed.acceptance.unresolved
        );
    }
    let labels: std::collections::HashMap<_, _> = executed_functional_labels(
        &consumed.contract.as_ref().expect("verified contract").target.query,
    )
    .into_iter()
    .collect();
    assert_eq!(labels["query_kind"], query_kind);
    assert_eq!(
        executed_functional_labels(&causal_query_to_wire(prepared.query()).unwrap()),
        executed_functional_labels(&consumed.contract.as_ref().unwrap().target.query)
    );
    assert_eq!(consumed.body.estimate, Some(result.effect()));
    if query_kind == "distribution" {
        assert!(consumed.body.interventional_distribution.is_some());
    }
}

fn assert_cached_only_on_prepared(
    fresh: &antecedent::StudyResult,
    prepared_clicks: &[&antecedent::StudyResult],
) {
    assert!(fresh.diagnostics.iter().all(|d| d.code.as_ref() != "exec.identify.cached"));
    for click in prepared_clicks {
        assert!(
            click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
            "prepared click missing exec.identify.cached diagnostic"
        );
    }
}

fn assert_cached_on_one_shot_and_prepared(
    one_shot: &antecedent::StudyResult,
    prepared_clicks: &[&antecedent::StudyResult],
) {
    assert!(one_shot.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    for click in prepared_clicks {
        assert!(click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"));
    }
}

#[test]
fn prepared_conditional_bayesian_records_bayesian_estimator() {
    let (data, dag, query) = conditional_effect_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let analysis = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::ConditionalEffect(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let fresh = analysis.clone().run(&ctx).unwrap();
    let prepared = analysis.prepare(&ctx).unwrap();
    assert_eq!(prepared.plan().logical.record.estimator.as_deref(), Some("conditional.bayesian"),);
    let click = prepared.estimate(&data, &ctx).unwrap();
    assert!(click.posterior.is_some());
    assert_eq!(click.logical_plan.estimator.as_deref(), Some("conditional.bayesian"));
    assert_eq!(
        click.estimate().as_effect().unwrap().ate.to_bits(),
        fresh.estimate().as_effect().unwrap().ate.to_bits()
    );
    assert_cached_only_on_prepared(&fresh, &[&click]);
    assert!((click.effect() - 3.0).abs() < 0.03, "effect={}", click.effect());
    assert_prepared_contract_consume(
        &prepared,
        &click,
        &ctx,
        "prepared-ce-b",
        "conditional_effect",
        Some("dependencies.checked_bayesian_conditional_operation"),
    );
}

/// A prepared conditional-effect or path-specific study re-estimates bit for bit what a fresh
/// run computes, reads the cached identification on every click, and publishes a consumable
/// contract.
#[test]
#[allow(clippy::type_complexity, reason = "a local case table of heterogeneous fixture fields")]
fn prepared_conditional_and_path_specific_reestimates_match_fresh() {
    type Extra = Box<dyn Fn(&antecedent::StudyResult, &antecedent::StudyResult)>;
    let ctx = ExecutionContext::for_tests(1);
    let (ce_data, ce_dag, ce_query) = conditional_effect_fixture();
    let (ps_data, ps_dag, ps_query) = path_specific_fixture();
    let conditional = Study::tabular(ce_data.clone())
        .graph(ce_dag)
        .query(CausalQuery::ConditionalEffect(ce_query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let path_specific = Study::tabular(ps_data.clone())
        .graph(ps_dag)
        .query(CausalQuery::PathSpecific(ps_query))
        .identifier(IdentifierId::PathSpecificNatural)
        .estimator(EstimatorId::FunctionalEffect)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    // (label, study, data, artifact id, query kind, expected unresolved dependency, extras)
    let cases: Vec<(&str, Study, TabularData, &str, &str, Option<&str>, Extra)> = vec![
        (
            "conditional effect",
            conditional,
            ce_data,
            "prepared-ce",
            "conditional_effect",
            Some("dependencies.checked_conditional_effect_operation"),
            Box::new(|fresh, first| {
                assert_eq!(first.estimand.adjustment_set, fresh.estimand.adjustment_set);
                assert!((first.effect() - 3.0).abs() < 1e-8);
            }),
        ),
        (
            "path specific",
            path_specific,
            ps_data,
            "prepared-path",
            "path_specific",
            None,
            Box::new(|fresh, first| {
                assert_eq!(first.estimand.method.as_ref(), fresh.estimand.method.as_ref());
                assert!(fresh.refutations.is_empty(), "path-specific must not wrap ATE refuters");
            }),
        ),
    ];
    for (label, study, data, artifact_id, query_kind, dependency, extra) in cases {
        let fresh = study.run(&ctx).unwrap();
        let prepared = study.prepare(&ctx).unwrap();
        let first = prepared.estimate(&data, &ctx).unwrap();
        let second = prepared.estimate(&data, &ctx).unwrap();

        assert!(first.estimate().as_effect().unwrap().ate.is_finite(), "{label}");
        assert_eq!(
            first.estimate().as_effect().unwrap().ate.to_bits(),
            fresh.estimate().as_effect().unwrap().ate.to_bits(),
            "{label}: first click"
        );
        assert_eq!(
            second.estimate().as_effect().unwrap().ate.to_bits(),
            fresh.estimate().as_effect().unwrap().ate.to_bits(),
            "{label}: second click"
        );
        extra(&fresh, &first);
        assert_cached_on_one_shot_and_prepared(&fresh, &[&first, &second]);
        assert_prepared_contract_consume(
            &prepared,
            &first,
            &ctx,
            artifact_id,
            query_kind,
            dependency,
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "one test walks the whole checked-program lifecycle")]
fn test_interventional_distribution_dag_explicit_frequentist_none_executes_checked_program() {
    let (data, dag, query) = distribution_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let build = |data: TabularData, dag: Dag, query: InterventionalDistributionQuery| {
        Study::tabular(data)
            .graph(dag)
            .query(CausalQuery::Distribution(query))
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalDistribution)
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
    };
    let fresh = build(data.clone(), dag.clone(), query.clone()).run(&ctx).unwrap();
    let builder = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::Distribution(query.clone()))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .refute(RefuteSuite::None);
    let study = builder.clone().build().unwrap();
    let mut prepared = study.prepare(&ctx).unwrap();
    drop(builder);
    drop(study);
    let contract = prepared.contract().unwrap();
    assert_eq!(prepared.query(), &CausalQuery::Distribution(query));
    assert_eq!(contract.query_kind.as_ref(), "InterventionalDistribution");
    assert_eq!(contract.identifier.as_deref(), Some("general.id"));
    assert_eq!(contract.estimator.as_deref(), Some("functional.distribution"));
    assert_eq!(prepared.plan().logical.record.identifier.as_deref(), Some("general.id"));
    assert_eq!(
        prepared.plan().logical.record.estimator.as_deref(),
        Some("functional.distribution")
    );
    assert!(contract.identities.identification_product.is_some());
    match &contract.reasoning.identification {
        antecedent_contract::SlotAvailability::Available(slot) => {
            assert_eq!(slot.status, IdentificationStatus::NonparametricallyIdentified);
        }
        other => panic!("prepared distribution has no identification product: {other:?}"),
    }
    let RetainedOperation::Distribution(plan) = prepared.retained_operation() else {
        panic!("retained distribution program")
    };
    assert_eq!(plan.mapping().source, plan.mapping().executable);
    assert!(!plan.factor_requirements().is_empty());
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();

    assert!(first.estimate().as_effect().unwrap().ate.is_finite());
    let first_dist = first.distribution().expect("prepared distribution payload");
    let fresh_dist = fresh.distribution().expect("fresh distribution payload");
    assert_eq!(first_dist.mean.to_bits(), fresh_dist.mean.to_bits());
    let second_dist = second.distribution().expect("second distribution payload");
    assert_eq!(second_dist.mean.to_bits(), fresh_dist.mean.to_bits());
    assert_eq!(first.estimand.method.as_ref(), fresh.estimand.method.as_ref());
    assert!(fresh.refutations.is_empty(), "distribution must not wrap ATE refuters");
    assert_cached_on_one_shot_and_prepared(&fresh, &[&first, &second]);
    // Independent g-formula reference from the fixture counts:
    // P(z=0)=P(z=1)=1/2, P(y=1|t=1,z=0)=16/20, and
    // P(y=1|t=1,z=1)=21/35, so P(y=1|do(t=1))=0.7.
    assert!((first_dist.mean - 0.7).abs() < 1e-12);
    let true_atom = first_dist
        .atoms
        .iter()
        .find(|atom| {
            atom.outcomes.iter().any(|(variable, value)| {
                *variable == VariableId::from_raw(1) && *value == Value::f64(1.0)
            })
        })
        .expect("true outcome atom");
    assert!((true_atom.probability - 0.7).abs() < 1e-12);
    let refreshed = rebind_estimate(&mut prepared, data.clone(), &ctx).unwrap();
    assert!((refreshed.distribution().unwrap().mean - 0.7).abs() < 1e-12);
    let (incompatible, _, _) = confounded_scm(64, 91);
    assert!(rebind_estimate(&mut prepared, incompatible, &ctx).is_err());
    assert!(
        (prepared.estimate(&data, &ctx).unwrap().distribution().unwrap().mean - 0.7).abs() < 1e-12
    );
    assert_prepared_contract_consume(
        &prepared,
        &first,
        &ctx,
        "prepared-dist",
        "distribution",
        None,
    );

    // Independent replay retains the complete distribution and its empirical
    // factor laws, so the consumer can verify both atom probabilities.
    let bytes =
        prepared.encode_contracted_result(&first, "prepared-dist-independent", &ctx).unwrap();
    let consumed = replay_analysis_result(&bytes).unwrap();
    assert!(
        consumed.acceptance.accepts_as_replayed_program(),
        "{:?}",
        consumed.acceptance.unresolved
    );
    assert_eq!(consumed.body.estimate, Some(0.7));
    let labels: std::collections::HashMap<_, _> =
        executed_functional_labels(&consumed.body.query).into_iter().collect();
    assert_eq!(labels["query_kind"], "distribution");
    let artifact_dist =
        consumed.body.interventional_distribution.as_ref().expect("portable distribution atoms");
    let atom_probability = |outcome: f64| {
        artifact_dist
            .atoms
            .iter()
            .find(|atom| {
                atom.outcomes.iter().any(|(variable, value)| {
                    *variable == 1 && *value == antecedent_io::ValueWire::Float64(outcome)
                })
            })
            .expect("outcome atom")
            .probability
    };
    assert!((atom_probability(0.0) - 0.3).abs() < 1e-12);
    assert!((atom_probability(1.0) - 0.7).abs() < 1e-12);

    // Rehash a changed, still-normalized empirical law. The writer must reject
    // the altered law when independent replay no longer generates the atoms.
    let mut tampered_contract = consumed.contract.clone().expect("verified contract");
    let snapshot = tampered_contract.data_snapshot.as_mut().expect("data snapshot");
    let laws = snapshot.distribution_factor_laws.as_mut().expect("portable factor laws");
    let rows = &mut laws.factors[0].rows;
    assert!(rows.len() >= 2);
    rows[0].probability += 0.01;
    rows[1].probability -= 0.01;
    tampered_contract.identities.data_snapshot =
        *antecedent_io::data_snapshot_digest(tampered_contract.data_snapshot.as_ref().unwrap())
            .unwrap()
            .as_bytes();
    tampered_contract.seal = antecedent_io::contract_seal(
        &tampered_contract.identities,
        &tampered_contract.reasoning,
        &tampered_contract.graph_class,
        &tampered_contract.structure_source,
        tampered_contract.identifier.as_deref(),
        tampered_contract.estimator.as_deref(),
    )
    .unwrap();
    let result_digest = antecedent_io::result_digest(&consumed.body).unwrap();
    let seal = tampered_contract.seal;
    let claim = tampered_contract.claim.as_mut().unwrap();
    claim.claim_id = *antecedent_io::claim_digest(&antecedent_io::ClaimIdentityWire::new(
        seal,
        claim,
        result_digest,
    ))
    .unwrap()
    .as_bytes();
    let rejected = antecedent_io::encode_analysis_result_artifact_with_contract(
        &consumed.body,
        consumed.header.variable_names.clone(),
        "prepared-dist-tampered-laws",
        Some(&tampered_contract),
    );
    assert!(rejected.is_err(), "rehashed factor-law tampering must be refused");
}

/// The mixed-graph conditional and path-specific routes have separate supported cells.
#[test]
fn prepare_supports_path_specific_and_conditional_on_admg() {
    let (data, _dag, cq) = conditional_effect_fixture();
    let mut admg = Admg::with_variables(3);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(admg)
        .query(CausalQuery::ConditionalEffect(cq))
        .refute(RefuteSuite::None)
        .build()
        .expect("the mixed-graph conditional effect is a supported cell");

    let mut admg2 = Admg::with_variables(3);
    admg2.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg2.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    let (data, _dag, pq) = path_specific_fixture();
    let study = Study::tabular(data)
        .graph(admg2)
        .query(CausalQuery::PathSpecific(pq))
        .identifier(IdentifierId::PathSpecificNatural)
        .estimator(EstimatorId::FunctionalEffect)
        .refute(RefuteSuite::None)
        .build()
        .expect("the path-specific effect on this mixed graph is supported");
    assert_eq!(study.support_status().unwrap().as_str(), "supported");
}

/// `PreparedStudy::refute` is supported for `AverageEffect` only; a prepared
/// `ConditionalEffect` handle must refuse cleanly (`route_not_supported`), not panic.
#[test]
fn refute_on_prepared_conditional_effect_refuses_cleanly() {
    let (data, dag, query) = conditional_effect_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let prepared = Study::tabular(data.clone())
        .graph(dag)
        .query(CausalQuery::ConditionalEffect(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    let err = prepared.refute(&first, &data, RefuteSuite::Cheap, &ctx).unwrap_err();
    match err {
        antecedent::CausalError::Unsupported { message } => {
            assert!(message.starts_with("reason=route_not_supported: "), "{message}");
            assert!(message.contains("AverageEffect"), "{message}");
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for prepared temporal mediation reuses identification"
)]
fn prepared_temporal_mediation_reuses_identification() {
    // Known-truth pin: statsmodels oracle for the exact DGP below (three
    // independently fitted OLS models + Sobel product), n=320. Reproducing
    // the oracle's data-generating process here (not an arbitrary series)
    // is what makes the fixture a genuine known-truth check rather than a
    // name mentioned in an unrelated file.
    let pin = include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_mediation_grid/expected.json"
    );
    let expected: serde_json::Value = serde_json::from_str(pin).unwrap();
    let reference = &expected["reference"];
    let expected_mediated = reference["mediated"].as_f64().unwrap();

    let n = 320usize;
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
    // Matches assurance/verification/conformance/estimate/temporal_mediation_grid/expected.json's
    // "data" block exactly: treatment/mediator/outcome formulas, n=320.
    let mut t = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for (i, slot) in t.iter_mut().enumerate() {
        *slot = (0.071 * i as f64).sin() + 0.35 * (0.137 * i as f64).cos();
    }
    for i in 1..n {
        m[i] = 0.8 * t[i - 1] + 0.12 * (0.43 * i as f64).sin();
        y[i] = 0.25 * t[i - 1] + 0.55 * m[i] + 0.09 * (0.29 * i as f64).cos();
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
    let mut g = TemporalDag::empty();
    let t1 = ensure_lagged(&mut g, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut g, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut g, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    g.insert_directed(t1, m0).unwrap();
    g.insert_directed(m0, y0).unwrap();
    g.insert_directed(t1, y0).unwrap();
    let q = MediationQuery::binary(
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        [VariableId::from_raw(1)],
        MediationContrast::Mediated,
    );
    let ctx = ExecutionContext::for_tests(7);
    let study = Study::series(data.clone())
        .graph(g.clone())
        .query(CausalQuery::Mediation(q.clone()))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let click = prepared.estimate_series(&data, &ctx).unwrap();
    assert!(
        click.diagnostics.iter().any(|d| d.code.as_ref() == "exec.identify.cached"),
        "prepared temporal mediation missing exec.identify.cached"
    );
    assert!(fresh.diagnostics.iter().all(|d| d.code.as_ref() != "exec.identify.cached"));
    assert!(
        (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    // Known-truth check: contrast is Mediated, so `estimate.ate` is the
    // path-product a*b*delta the statsmodels oracle also reports.
    assert!(
        (click.estimate().as_effect().unwrap().ate - expected_mediated).abs() < 1e-6,
        "mediated estimate {} vs statsmodels oracle {}",
        click.estimate().as_effect().unwrap().ate,
        expected_mediated
    );
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let builder = Study::series(data.clone());
            let builder = if accepted {
                builder.graph(AcceptedGraph::temporal_dag(g.clone()))
            } else {
                builder.graph(g.clone())
            };
            let result = builder
                .query(q.clone())
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&data, &ctx)
                .unwrap();
            assert!((result.estimate().as_effect().unwrap().ate - expected_mediated).abs() < 1e-6);
            let expected_reports = match suite {
                RefuteSuite::Full => 3,
                RefuteSuite::Cheap => 2,
                _ => 0,
            };
            assert_eq!(result.refutations.len(), expected_reports);
            if suite == RefuteSuite::None {
                continue;
            }
            assert!(result.refutations.iter().all(|r| r.refuter.starts_with("mediation.")));
            assert!(
                result
                    .refutations
                    .iter()
                    .any(|r| r.refuter.as_ref() == "mediation.placebo_mediator"
                        && r.refuted_ate.abs() < 0.05)
            );
        }
    }

    let bayes_pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/temporal_mediation/expected.json"
    ))
    .unwrap();
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let builder = Study::series(data.clone());
            let builder = if accepted {
                builder.graph(AcceptedGraph::temporal_dag(g.clone()))
            } else {
                builder.graph(g.clone())
            };
            let result = builder
                .query(q.clone())
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(2048)))
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate_series(&data, &ctx)
                .unwrap();
            let post = result.posterior.as_ref().unwrap();
            assert!(
                (result.estimate().as_effect().unwrap().ate
                    - bayes_pin["mediated"].as_f64().unwrap())
                .abs()
                    < bayes_pin["tolerance"].as_f64().unwrap()
            );
            assert_ne!(
                result.estimate().as_effect().unwrap().ate.to_bits(),
                click.estimate().as_effect().unwrap().ate.to_bits()
            );
            for ((total, direct), indirect) in post
                .draws
                .column(1)
                .unwrap()
                .iter()
                .zip(post.draws.column(2).unwrap())
                .zip(post.draws.column(3).unwrap())
            {
                assert!((total - direct - indirect).abs() < 1e-12);
            }
            if suite != RefuteSuite::None {
                assert_eq!(result.predictive_checks.len(), 4);
            }
            if suite == RefuteSuite::Full {
                assert!(post.prior_sensitivity.is_some());
            }
        }
    }
}

/// The visibility-witness PAG `R -> T`, `Z -> T`, `Z -> Y`, `T -> Y` with the exact table
/// `y = 2 t + z`, and the binary ATE of `T` on `Y`.
fn pag_ate_fixture() -> (TabularData, Pag, AverageEffectQuery) {
    let t: Vec<_> = (0..80).map(|i| f64::from(i % 2)).collect();
    let z: Vec<_> = (0..80).map(|i| f64::from((i / 2) % 2)).collect();
    let r: Vec<_> = (0..80).map(|i| f64::from((i / 4) % 2)).collect();
    let y: Vec<_> = t.iter().zip(&z).map(|(t, z)| 2.0 * t + z).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let mut pag = Pag::with_variables(4);
    pag.insert_directed(DenseNodeId::from_raw(3), DenseNodeId::from_raw(0)).unwrap();
    pag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    pag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    pag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    (data, pag, query)
}

#[test]
fn a_pag_ate_envelope_agrees_with_the_generalized_adjustment_oracle() {
    // Visibility witness R -> T is required in the MAG interpretation.
    let pin = include_str!(
        "../../../assurance/verification/conformance/identify/generalized_adjustment/expected.json"
    );
    let expected: serde_json::Value = serde_json::from_str(pin).unwrap();
    let case = expected["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == "visible_observed_confounder")
        .unwrap();
    assert_eq!(case["status"], "identified");
    let expected_adjustment_set = case["adjustment_set"].as_array().unwrap();
    assert_eq!(expected_adjustment_set.len(), 1);
    assert_eq!(expected_adjustment_set[0], "Z");

    // Variable 2 is "z" (the confounder) in the fixture's schema order.
    let (_, pag, query) = pag_ate_fixture();
    let envelope = antecedent_identify::GeneralizedAdjustmentIdentifier::new()
        .identify_pag_envelope(&pag, &query)
        .unwrap();
    assert_eq!(envelope.status, antecedent_core::IdentificationStatus::NonparametricallyIdentified);
    let invariant = envelope.invariant.as_ref().unwrap();
    assert_eq!(invariant.adjustment_set.as_ref(), &[VariableId::from_raw(2)]);
}

#[test]
fn a_prepared_pag_ate_reports_its_cached_envelope_once_per_click() {
    let (data, pag, query) = pag_ate_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let study = Study::tabular(data.clone())
        .graph(pag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(cached_count_dist(&fresh), 0);
    for click in [&first, &second] {
        assert_eq!(
            cached_count_dist(click),
            1,
            "prepared PAG click must report its generalized-adjustment cache exactly once"
        );
        assert!(
            (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
                .abs()
                < 1e-12
        );
        assert_eq!(click.support_status().unwrap().as_str(), "supported");
    }
}

#[test]
fn a_pag_ate_is_the_exact_adjusted_contrast_on_every_route() {
    let (data, pag, query) = pag_ate_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let study = Study::tabular(data.clone())
        .graph(pag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    // y = 2 t + z exactly, so the {z}-adjusted contrast is 2.
    for result in [&fresh, &first] {
        assert!(
            (result.estimate().as_effect().unwrap().ate - 2.0).abs() < 1e-9,
            "pag ate={}",
            result.estimate().as_effect().unwrap().ate
        );
    }
}

/// The Bayesian/accepted coordinate takes the same cached envelope through its custom mixture
/// diagnostics path.
#[test]
fn an_accepted_bayesian_pag_ate_reports_its_cached_envelope() {
    let (data, pag, query) = pag_ate_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let bayesian = Study::tabular(data.clone())
        .graph(AcceptedGraph::from(pag))
        .query(query)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let bayesian_fresh = bayesian.clone().run(&ctx).unwrap();
    let bayesian_prepared = bayesian.prepare(&ctx).unwrap();
    assert_eq!(bayesian_prepared.structure_source(), antecedent::StructureSource::Accepted);
    let bayesian_click = bayesian_prepared.estimate(&data, &ctx).unwrap();
    assert!(
        (bayesian_click.estimate().as_effect().unwrap().ate
            - bayesian_fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    // A one-shot Bayesian class effect prepares and executes its sealed envelope, so the fresh
    // result reports its identification as cached once.
    assert_eq!(cached_count_dist(&bayesian_fresh), 1);
    assert_eq!(cached_count_dist(&bayesian_click), 1);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for prepared admg ate reuses general id result"
)]
fn prepared_admg_ate_reuses_general_id_result() {
    // Frozen pinned-baseline identify() oracle for the frontdoor case (t -> m -> y with
    // U -> t, U -> y, i.e. t <-> y in the ADMG projection below). The oracle
    // pins identified/front-door status on this graph, not a numeric ATE.
    let pin = include_str!(
        "../../../assurance/verification/conformance/identify/general_id_frontdoor/expected.json"
    );
    let expected: serde_json::Value = serde_json::from_str(pin).unwrap();
    assert_eq!(expected["case"], "identifiable_frontdoor");
    assert_eq!(expected["expected_status_family"], "identified");
    assert!(
        expected["reference"]["outputs"]["estimand"]
            .as_str()
            .unwrap()
            .contains("Estimand name: frontdoor"),
        "oracle must certify the front-door estimand for this graph"
    );

    let (admg, nodes) = antecedent_identify::oracle_dot::admg_from_oracle_dot(
        expected["graph_dot"].as_str().unwrap(),
    );
    let t_id = nodes.id(expected["treatment"].as_str().unwrap());
    let y_id = nodes.id(expected["outcome"].as_str().unwrap());
    let m_id = nodes.id("m");

    let n = 300usize;
    let mut t = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let ui = u32::from(i % 5 < 2);
        let ti = u32::from(i % 3 == 0);
        let mi = (ti + ui) % 2;
        let yi = (mi + ui) % 2;
        t.push(f64::from(ti));
        m.push(f64::from(mi));
        y.push(f64::from(yi));
    }
    let (t_ref, m_ref, y_ref) = (t.clone(), m.clone(), y.clone());
    let mut b = CausalSchemaBuilder::new();
    for name in nodes.observed() {
        b.add_variable(
            name.as_str(),
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(t_id, Arc::from(t), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(m_id, Arc::from(m), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(y_id, Arc::from(y), ValidityBitmap::all_valid(n)).unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let query = AverageEffectQuery::binary_ate(t_id, y_id);

    // Confirm our own general-ID algorithm agrees with the pinned external
    // status on the ADMG projected from the frozen oracle DOT.
    let prepared_admg = antecedent_identify::IdIdentifier::new().prepare(&admg).unwrap();
    let mut workspace = antecedent_identify::IdentificationWorkspace::default();
    let id_result = antecedent_identify::IdIdentifier::new()
        .identify_ate(&prepared_admg, &query, &mut workspace)
        .unwrap();
    assert_eq!(
        id_result.status,
        antecedent_core::IdentificationStatus::NonparametricallyIdentified
    );

    let ctx = ExecutionContext::for_tests(1);
    let study = Study::tabular(data.clone())
        .graph(admg.clone())
        .query(query.clone())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(
        fresh
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.code.as_ref() == "exec.identify.cached")
            .count(),
        0
    );
    for click in [&first, &second] {
        assert_eq!(
            click
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.code.as_ref() == "exec.identify.cached")
                .count(),
            1,
            "prepared bidirected ADMG click must report its general-ID cache exactly once"
        );
        assert!(click.estimate().as_effect().unwrap().ate.is_finite());
        assert!(
            (click.estimate().as_effect().unwrap().ate - fresh.estimate().as_effect().unwrap().ate)
                .abs()
                < 1e-12
        );
        assert_eq!(click.support_status().unwrap().as_str(), "supported");
    }
    let frontdoor_ate = frontdoor_do_mean(&t_ref, &m_ref, &y_ref, 1.0)
        - frontdoor_do_mean(&t_ref, &m_ref, &y_ref, 0.0);
    assert!(
        (fresh.estimate().as_effect().unwrap().ate - frontdoor_ate).abs() < 1e-9,
        "ate={} front-door counts={frontdoor_ate}",
        fresh.estimate().as_effect().unwrap().ate
    );

    let accepted = Study::tabular(data.clone())
        .graph(AcceptedGraph::from(admg))
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let accepted_prepared = accepted.prepare(&ctx).unwrap();
    assert_eq!(accepted_prepared.structure_source(), antecedent::StructureSource::Accepted);
    let accepted_click = accepted_prepared.estimate(&data, &ctx).unwrap();
    assert!(
        (accepted_click.estimate().as_effect().unwrap().ate
            - fresh.estimate().as_effect().unwrap().ate)
            .abs()
            < 1e-12
    );
    assert_eq!(
        accepted_click
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.code.as_ref() == "exec.identify.cached")
            .count(),
        1
    );
}

/// Prepared-and-estimated results of the frozen path-specific and distribution fixtures for one
/// graph provenance and validation suite.
fn functional_validation_results(
    accepted: bool,
    suite: RefuteSuite,
    ctx: &ExecutionContext,
) -> (antecedent::StudyResult, antecedent::StudyResult) {
    let (data, dag, query) = path_specific_fixture();
    let builder = Study::tabular(data.clone());
    let builder =
        if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
    let path = builder
        .query(CausalQuery::PathSpecific(query))
        .refute(suite)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
        .estimate(&data, ctx)
        .unwrap();
    let (data, dag, query) = distribution_fixture();
    let builder = Study::tabular(data.clone());
    let builder =
        if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
    let distribution = builder
        .query(CausalQuery::Distribution(query))
        .refute(suite)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
        .estimate(&data, ctx)
        .unwrap();
    (path, distribution)
}

/// Numeric pins only: the staged path effect and intervention mean equal the closed-form table
/// values to the fixture tolerance whatever the graph provenance or validation suite (validation
/// never moves the answer). Report counts are a separate contract below.
#[test]
fn functional_validation_staged_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ))
    .unwrap();
    let (path_truth, mean_truth, tolerance) = (
        pin["path_effect"].as_f64().unwrap(),
        pin["distribution_mean"].as_f64().unwrap(),
        pin["tolerance"].as_f64().unwrap(),
    );
    let ctx = ExecutionContext::for_tests(1);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (path, distribution) = functional_validation_results(accepted, suite, &ctx);
            let ate = path.estimate().as_effect().unwrap().ate;
            assert!(
                (ate - path_truth).abs() < tolerance,
                "path-specific ate={ate} expected={path_truth} suite={suite:?} accepted={accepted}"
            );
            let mean = distribution.distribution().unwrap().mean;
            assert!(
                (mean - mean_truth).abs() < tolerance,
                "distribution mean={mean} expected={mean_truth} suite={suite:?} accepted={accepted}"
            );
        }
    }
}

/// Report-count contract: how many validation reports each suite publishes for the two staged
/// functional queries, that each carries its own family prefix, and that all pass on the frozen
/// tables. These counts are design choices of the suites, not numerical truth.
#[test]
fn functional_validation_report_count_contract() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/functional_validation/expected.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(1);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (path, distribution) = functional_validation_results(accepted, suite, &ctx);
            let (path_count, distribution_count) = match suite {
                RefuteSuite::None => (0, 0),
                RefuteSuite::Cheap => (
                    pin["cheap_path_reports"].as_u64().unwrap(),
                    pin["cheap_distribution_reports"].as_u64().unwrap(),
                ),
                _ => (
                    pin["full_path_reports"].as_u64().unwrap(),
                    pin["full_distribution_reports"].as_u64().unwrap(),
                ),
            };
            assert_eq!(path.refutations.len() as u64, path_count, "{suite:?} accepted={accepted}");
            assert!(path.refutations.iter().all(|r| r.refuter.starts_with("path.") && r.passed));
            assert_eq!(
                distribution.refutations.len() as u64,
                distribution_count,
                "{suite:?} accepted={accepted}"
            );
            assert!(
                distribution
                    .refutations
                    .iter()
                    .all(|r| r.refuter.starts_with("distribution.") && r.passed)
            );
        }
    }
}

#[test]
fn bayesian_conditional_staged_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/bayesian/conditional_effect/expected.json"
    ))
    .unwrap();
    let ctx = ExecutionContext::for_tests(12);
    for accepted in [false, true] {
        for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
            let (data, dag, query) = conditional_effect_fixture();
            let frequentist = Study::tabular(data.clone())
                .graph(dag.clone())
                .query(query.clone())
                .refute(RefuteSuite::None)
                .build()
                .unwrap()
                .run(&ctx)
                .unwrap();
            // The frequentist comparison run is the noise-free interaction regression: it
            // recovers the structural average 2 + 0.5 * mean(W) exactly.
            assert!(
                (frequentist.estimate().as_effect().unwrap().ate - pin["effect"].as_f64().unwrap())
                    .abs()
                    < 1e-8,
                "frequentist conditional effect {}",
                frequentist.estimate().as_effect().unwrap().ate
            );
            let builder = Study::tabular(data.clone());
            let builder =
                if accepted { builder.graph(AcceptedGraph::dag(dag)) } else { builder.graph(dag) };
            let result = builder
                .query(query)
                .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(512)))
                .refute(suite)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap()
                .estimate(&data, &ctx)
                .unwrap();
            let deviation = (result.estimate().as_effect().unwrap().ate
                - pin["effect"].as_f64().unwrap())
            .abs();
            assert!(deviation < pin["tolerance"].as_f64().unwrap());
            // The fixture is noise-free, so only prior shrinkage and draw noise remain (< 0.02).
            assert!(deviation < 0.03, "deviation {deviation}");
            assert_ne!(
                result.estimate().as_effect().unwrap().ate.to_bits(),
                frequentist.estimate().as_effect().unwrap().ate.to_bits()
            );
            assert!(result.posterior.is_some());
            if suite == RefuteSuite::None {
                assert!(result.refutations.is_empty());
                assert!(result.predictive_checks.is_empty());
            } else {
                assert!(
                    result.refutations.iter().any(|r| r.refuter.as_ref() == "sensitivity.evalue"),
                    "cheap/full must run the E-value on the conditional scalar"
                );
                assert!(!result.predictive_checks.is_empty());
            }
            if suite == RefuteSuite::Full {
                assert!(result.posterior.as_ref().unwrap().prior_sensitivity.is_some());
            }
        }
    }
}

/// The front-door ADMG of the oracle fixture with a binary table, the query `do(T = 1)` on the
/// outcome's distribution, and the raw `t`, `m`, `y` columns the enumerated truth counts over.
fn admg_distribution_fixture() -> (TabularData, Admg, InterventionalDistributionQuery, [Vec<f64>; 3])
{
    let pin = include_str!(
        "../../../assurance/verification/conformance/identify/general_id_frontdoor/expected.json"
    );
    let expected: serde_json::Value = serde_json::from_str(pin).unwrap();
    let (admg, nodes) = antecedent_identify::oracle_dot::admg_from_oracle_dot(
        expected["graph_dot"].as_str().unwrap(),
    );
    let t_id = nodes.id(expected["treatment"].as_str().unwrap());
    let y_id = nodes.id(expected["outcome"].as_str().unwrap());
    let m_id = nodes.id("m");
    let n = 300usize;
    let mut t = Vec::with_capacity(n);
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let ui = u32::from(i % 5 < 2);
        let ti = u32::from(i % 3 == 0);
        let mi = (ti + ui) % 2;
        let yi = (mi + ui) % 2;
        t.push(f64::from(ti));
        m.push(f64::from(mi));
        y.push(f64::from(yi));
    }
    let columns = [t.clone(), m.clone(), y.clone()];
    let mut b = CausalSchemaBuilder::new();
    for name in nodes.observed() {
        b.add_variable(
            name.as_str(),
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::Context),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(t_id, Arc::from(t), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(m_id, Arc::from(m), ValidityBitmap::all_valid(n)).unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(y_id, Arc::from(y), ValidityBitmap::all_valid(n)).unwrap(),
        ),
    ];
    let data = TabularData::new(OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap());
    let query =
        InterventionalDistributionQuery::new(y_id, [Intervention::set(t_id, Value::f64(1.0))]);
    (data, admg, query, columns)
}

fn admg_distribution_study(
    data: &TabularData,
    admg: Admg,
    query: &InterventionalDistributionQuery,
    accepted: bool,
) -> Study {
    let builder = Study::tabular(data.clone());
    let builder =
        if accepted { builder.graph(AcceptedGraph::from(admg)) } else { builder.graph(admg) };
    builder
        .query(CausalQuery::Distribution(query.clone()))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
fn a_prepared_admg_distribution_reuses_its_cached_identification() {
    let (data, admg, query, _) = admg_distribution_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let study = admg_distribution_study(&data, admg, &query, false);
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let first = prepared.estimate(&data, &ctx).unwrap();
    let second = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(cached_count_dist(&fresh), 1);
    assert_eq!(cached_count_dist(&first), 1);
    assert_eq!(cached_count_dist(&second), 1);
    let fresh_dist = fresh.distribution().expect("fresh ADMG distribution");
    let first_dist = first.distribution().expect("prepared ADMG distribution");
    assert!((first_dist.mean - fresh_dist.mean).abs() < 1e-12);
    assert_eq!(first.support_status().unwrap().as_str(), "supported");
    assert!(fresh.refutations.is_empty());
}

#[test]
fn an_admg_distribution_mean_is_the_enumerated_frontdoor_value() {
    let (data, admg, query, [t, m, y]) = admg_distribution_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let fresh = admg_distribution_study(&data, admg, &query, false).run(&ctx).unwrap();
    let fresh_dist = fresh.distribution().expect("fresh ADMG distribution");
    let truth = frontdoor_do_mean(&t, &m, &y, 1.0);
    assert!((fresh_dist.mean - truth).abs() < 1e-9, "mean={} counts={truth}", fresh_dist.mean);
}

#[test]
fn a_prepared_bayesian_admg_distribution_publishes_draws_and_unit_mass() {
    let (data, admg, query, _) = admg_distribution_fixture();
    let ctx = ExecutionContext::for_tests(1);
    for accepted_structure in [false, true] {
        let builder = Study::tabular(data.clone());
        let builder = if accepted_structure {
            builder.graph(AcceptedGraph::from(admg.clone()))
        } else {
            builder.graph(admg.clone())
        };
        let prepared_bayesian = builder
            .query(CausalQuery::Distribution(query.clone()))
            .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap();
        let bayesian_result = prepared_bayesian.estimate(&data, &ctx).unwrap();
        let posterior = bayesian_result.posterior.as_ref().expect("ADMG posterior draws");
        assert_eq!(posterior.draws.n_draws, 32, "accepted={accepted_structure}");
        assert!(bayesian_result.distribution().unwrap().mean.is_finite());
        let mass: f64 = bayesian_result
            .distribution()
            .as_ref()
            .unwrap()
            .atoms
            .iter()
            .map(|atom| atom.probability)
            .sum();
        assert!((mass - 1.0).abs() < 1e-9, "accepted={accepted_structure}");
    }
}

#[test]
fn an_accepted_admg_distribution_click_equals_the_explicit_fresh_run() {
    let (data, admg, query, _) = admg_distribution_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let fresh = admg_distribution_study(&data, admg.clone(), &query, false).run(&ctx).unwrap();
    let accepted = admg_distribution_study(&data, admg, &query, true);
    let accepted_click = accepted.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    assert!(
        (accepted_click.distribution().unwrap().mean - fresh.distribution().unwrap().mean).abs()
            < 1e-12
    );
}

fn cached_count_dist(result: &antecedent::StudyResult) -> usize {
    result.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count()
}

#[test]
fn admg_distribution_nonidentified_bidirected_pair_refuses() {
    let mut admg = Admg::with_variables(3);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let (data, _dag, query) = distribution_fixture();
    let err = Study::tabular(data)
        .graph(admg)
        .query(CausalQuery::Distribution(query))
        .identifier(IdentifierId::GeneralId)
        .estimator(EstimatorId::FunctionalDistribution)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(1))
        .unwrap_err();
    match err {
        antecedent::CausalError::NotIdentified { status, search_capped, message } => {
            assert_eq!(status, antecedent_core::IdentificationStatus::NotIdentified);
            assert!(!search_capped, "the search must complete, not be capped");
            assert!(message.contains("effect_not_identified"), "{message}");
        }
        other => panic!("a t <-> y bidirected pair must refuse as NotIdentified, got {other:?}"),
    }
}

/// Unconditional ADMG `InterventionalDistribution` against a known SCM truth.
///
/// `assurance/verification/conformance/estimate/admg_frontdoor_distribution`: binary SCM
/// `U ~ Bern(0.5)`, `P(T=1|U)=0.2/0.8`, `P(M=1|T)=0.25/0.75`,
/// `P(Y=1|M,U)=0.1+0.5M+0.3U`, `U` unobserved, so the observed graph is the
/// front-door ADMG `T -> M -> Y`, `T <-> Y`. Truth from the SCM:
/// `P(Y=1|do(T=t)) = 0.25 + 0.5·P(M=1|t)` = 0.375 (t=0) and 0.625 (t=1). The
/// fixture table is the exact 800-row observed law, so the Frequentist plug-in
/// equals the truth to 1e-12; its bootstrap interval must be finite and bracket
/// the estimate. The Bayesian functional's posterior mean must sit within the
/// fixture tolerance of the truth, with a finite credible interval bracketing
/// it. Explicit and accepted ADMGs, fresh and prepared.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one scenario kept in one body: the fixture, the run and the pinned assertions for admg frontdoor distribution known truth"
)]
fn admg_frontdoor_distribution_known_truth() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_distribution/expected.json"
    ))
    .unwrap();
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(columns, ["t", "m", "y"]);
    let index = |name: &str| columns.iter().position(|c| *c == name).unwrap();

    // Recompute the table and the truth from the SCM parameters, so the pinned
    // counts and probabilities are checked rather than trusted.
    let scm = &pin["scm"];
    let prob_u1 = scm["p_u1"].as_f64().unwrap();
    let t_given_u = |u: usize| scm["p_t1_given_u"][u.to_string()].as_f64().unwrap();
    let m_given_t = |t: usize| scm["p_m1_given_t"][t.to_string()].as_f64().unwrap();
    let coef = &scm["p_y1_given_m_u"];
    let y_given_mu = |m: usize, u: usize| {
        coef["intercept"].as_f64().unwrap()
            + coef["m"].as_f64().unwrap() * m as f64
            + coef["u"].as_f64().unwrap() * u as f64
    };
    let bern = |p: f64, x: usize| if x == 1 { p } else { 1.0 - p };
    let p_u = |u: usize| bern(prob_u1, u);
    let rows = pin["rows"].as_f64().unwrap();
    let mut t = Vec::new();
    let mut m = Vec::new();
    let mut y = Vec::new();
    for cell in pin["contingency_table"].as_array().unwrap() {
        let (tv, mv, yv) =
            (cell["t"].as_f64().unwrap(), cell["m"].as_f64().unwrap(), cell["y"].as_f64().unwrap());
        let (ti, mi, yi) = (usize::from(tv > 0.5), usize::from(mv > 0.5), usize::from(yv > 0.5));
        let law: f64 = (0..2)
            .map(|u| {
                p_u(u)
                    * bern(t_given_u(u), ti)
                    * bern(m_given_t(ti), mi)
                    * bern(y_given_mu(mi, u), yi)
            })
            .sum();
        let count = cell["count"].as_u64().unwrap();
        assert!((law * rows - count as f64).abs() < 1e-9, "count for ({ti},{mi},{yi})");
        for _ in 0..count {
            t.push(tv);
            m.push(mv);
            y.push(yv);
        }
    }
    let truth: Vec<(f64, f64)> = pin["truth"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["t"].as_f64().unwrap(), row["p_y1"].as_f64().unwrap()))
        .collect();
    for &(tv, pinned) in &truth {
        let ti = usize::from(tv > 0.5);
        let scm_truth: f64 = (0..2)
            .map(|mi| {
                bern(m_given_t(ti), mi) * (0..2).map(|u| p_u(u) * y_given_mu(mi, u)).sum::<f64>()
            })
            .sum();
        assert!((scm_truth - pinned).abs() < 1e-12, "SCM truth for do(T={ti})");
    }

    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let node = |name: &str| DenseNodeId::from_raw(u32::try_from(index(name)).unwrap());
    let mut admg = Admg::with_variables(3);
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap()))
            .unwrap();
    }
    let t_id = VariableId::from_raw(u32::try_from(index("t")).unwrap());
    let y_id = VariableId::from_raw(u32::try_from(index("y")).unwrap());
    let freq = &pin["frequentist"];
    let freq_tolerance = freq["absolute_tolerance"].as_f64().unwrap();
    let replicates = u32::try_from(freq["bootstrap_replicates"].as_u64().unwrap()).unwrap();
    let bayes = &pin["bayesian"];
    let bayes_tolerance = bayes["absolute_tolerance"].as_f64().unwrap();
    let draws = usize::try_from(bayes["n_draws"].as_u64().unwrap()).unwrap();
    let ctx = ExecutionContext::for_tests(17);

    for &(level, p_truth) in &truth {
        let query = InterventionalDistributionQuery::new(
            y_id,
            [Intervention::set(t_id, Value::f64(level))],
        );
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let label = format!(
                    "do(T={level}) {} {}",
                    if accepted { "accepted" } else { "explicit" },
                    if bayesian { "Bayesian" } else { "Frequentist" }
                );
                let builder = Study::tabular(data.clone());
                let builder = if accepted {
                    builder.graph(AcceptedGraph::from(admg.clone()))
                } else {
                    builder.graph(admg.clone())
                };
                let study = builder
                    .query(CausalQuery::Distribution(query.clone()))
                    .identifier(IdentifierId::GeneralId)
                    .estimator(EstimatorId::FunctionalDistribution)
                    .inference(if bayesian {
                        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
                    } else {
                        InferenceMode::Frequentist
                    })
                    .refute(RefuteSuite::None)
                    .bootstrap_replicates(if bayesian { 0 } else { replicates })
                    .build()
                    .unwrap();
                let fresh = study.clone().run(&ctx).unwrap();
                let click = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
                for (stage, result) in [("fresh", &fresh), ("prepared", &click)] {
                    assert_eq!(result.support_status().unwrap().as_str(), "supported", "{label}");
                    assert_eq!(
                        result.identification.status,
                        antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                        "{label} {stage}"
                    );
                    let dist = result.distribution().expect("distribution estimate");
                    let one = dist
                        .atoms
                        .iter()
                        .find(|atom| {
                            atom.outcomes.first().and_then(|(_, v)| v.as_f64()) == Some(1.0)
                        })
                        .expect("P(Y=1) atom")
                        .probability;
                    assert!((dist.mean - one).abs() < 1e-12, "{label} {stage}: mean is P(Y=1)");
                    if bayesian {
                        let posterior = result.posterior.as_ref().expect("functional posterior");
                        let mean = posterior.summaries.mean[0];
                        let (lo, hi) = (posterior.summaries.q025[0], posterior.summaries.q975[0]);
                        assert!(
                            (mean - p_truth).abs() < bayes_tolerance,
                            "{label} {stage}: posterior mean {mean} vs truth {p_truth}"
                        );
                        assert!(
                            lo.is_finite() && hi.is_finite() && lo < mean && mean < hi,
                            "{label} {stage}: credible interval [{lo}, {hi}] around {mean}"
                        );
                        assert!(lo > 0.0 && hi < 1.0, "{label} {stage}: probability bounds");
                    } else {
                        assert!(
                            (dist.mean - p_truth).abs() < freq_tolerance,
                            "{label} {stage}: plug-in {} vs truth {p_truth}",
                            dist.mean
                        );
                        let Some(antecedent_estimate::ProbabilityInterval::Bounded {
                            lower,
                            upper,
                            ..
                        }) = dist.mean_interval
                        else {
                            panic!(
                                "{label} {stage}: bounded interval expected, got {:?}",
                                dist.mean_interval
                            );
                        };
                        assert!(
                            lower.is_finite()
                                && upper.is_finite()
                                && lower < dist.mean
                                && dist.mean < upper,
                            "{label} {stage}: interval [{lower}, {upper}] around {}",
                            dist.mean
                        );
                        let se = result
                            .estimate()
                            .as_effect()
                            .unwrap()
                            .se_bootstrap()
                            .expect("bootstrap SE");
                        assert!(se.is_finite() && se > 0.0, "{label} {stage}: SE {se}");
                    }
                }
                if !bayesian {
                    let (a, b) = (fresh.distribution(), click.distribution());
                    assert!((a.as_ref().unwrap().mean - b.as_ref().unwrap().mean).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn claim_refuses_a_result_that_carries_no_execution_stamp() {
    let (data, dag, query) = confounded_scm(300, 3);
    let ctx = ExecutionContext::for_tests(1);
    let study = build_analysis(data.clone(), dag, query);
    let prepared = study.clone().prepare(&ctx).unwrap();
    let contract = prepared.contract().unwrap();

    // Direct low-level execute remains callable but does not carry a prepared
    // contract stamp. One-shot run now prepares and stamps this route.
    let low_level_plan = study.compile(&ctx).unwrap();
    let unstamped = study.execute(&low_level_plan, &ctx).unwrap();
    match unstamped.claim(&contract, &ctx) {
        Err(antecedent::CausalError::Conflict { what, .. }) => assert_eq!(what, "result"),
        other => panic!("an unstamped result must not be sealed: {other:?}"),
    }

    // The prepared handle's own execution still seals.
    let stamped = prepared.estimate(&data, &ctx).unwrap();
    assert!(stamped.claim(&contract, &ctx).is_ok());
}

/// Bind `data` on a new branch, materialize and estimate it, then adopt the branch as the handle.
/// A failure leaves the handle unchanged, as the immutable lifecycle does.
fn rebind_estimate(
    prepared: &mut antecedent::PreparedStudy,
    data: antecedent_data::TabularData,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<antecedent::StudyResult, antecedent::CausalError> {
    let branch = prepared.rebind_data(data, ctx)?.materialize(ctx)?;
    let result = branch.estimate_retained(ctx)?;
    *prepared = branch;
    Ok(result)
}

/// Every case of the generalized-adjustment fixture is run through the identifier, not only the
/// two the other tests happen to read: the stored edge strings build the PAG, treatment is `T`
/// and outcome `Y`, and the envelope status, adjustment set and mass accounting must match.
#[test]
fn generalized_adjustment_fixture_cases_all_match_the_pag_envelope() {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/identify/generalized_adjustment/expected.json"
    ))
    .unwrap();
    let cases = expected["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let edges: Vec<(String, bool, String)> = case["pag"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                let (from, to) = e.as_str().unwrap().split_once("->").unwrap();
                match from.strip_suffix('o') {
                    Some(tail) => (tail.to_owned(), true, to.to_owned()),
                    None => (from.to_owned(), false, to.to_owned()),
                }
            })
            .collect();
        // T and Y first so the query ids are fixed; the rest in order of appearance.
        let mut names: Vec<String> = vec!["T".into(), "Y".into()];
        for (from, _, to) in &edges {
            for name in [from, to] {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
        }
        let node = |name: &String| {
            DenseNodeId::from_raw(
                u32::try_from(names.iter().position(|n| n == name).unwrap()).unwrap(),
            )
        };
        let mut pag = Pag::with_variables(u32::try_from(names.len()).unwrap());
        for (from, circle, to) in &edges {
            if *circle {
                pag.insert_circle_arrow(node(from), node(to)).unwrap();
            } else {
                pag.insert_directed(node(from), node(to)).unwrap();
            }
        }
        let query =
            AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
        let env = antecedent_identify::GeneralizedAdjustmentIdentifier::new()
            .identify_pag_envelope(&pag, &query)
            .unwrap();
        match case["status"].as_str() {
            Some("not_identified_by_adjustment") => {
                assert_eq!(
                    env.status,
                    antecedent_core::IdentificationStatus::NotIdentified,
                    "{id}"
                );
                assert_eq!(env.identified_weight.0, 0.0, "{id}");
                assert!(case["adjustment_set"].is_null(), "{id}");
            }
            Some("identified") => {
                assert_eq!(
                    env.status,
                    antecedent_core::IdentificationStatus::NonparametricallyIdentified,
                    "{id}"
                );
                let found: Vec<&str> = env
                    .invariant
                    .as_ref()
                    .unwrap()
                    .adjustment_set
                    .iter()
                    .map(|v| names[v.raw() as usize].as_str())
                    .collect();
                let declared: Vec<&str> = case["adjustment_set"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap())
                    .collect();
                assert_eq!(found, declared, "{id}");
            }
            None => {
                assert_eq!(
                    case["invariant"].as_str(),
                    Some("identified_weight+unidentified_weight=completion_count"),
                    "{id}"
                );
                let total = env.identified_weight.0 + env.unidentified_weight.0;
                assert!(total > 0.0, "{id}");
                assert!((total - env.cases.len() as f64).abs() < 1e-9, "{id}");
            }
            Some(other) => panic!("{id}: unknown status {other}"),
        }
    }
}

/// A declared participant binding labels the rows it was declared for; a replacement with
/// another row count is refused before any state changes.
mod participant_binding {
    use antecedent::{CausalError, RefuteSuite, Study};
    use antecedent_core::{AverageEffectQuery, ExecutionContext, StreamDomain, VariableId};
    use antecedent_data::{TabularData, UnitKey};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_io::ParticipantBindingWire;
    use antecedent_kernels::standard_normal;

    const ROWS: usize = 120;

    fn table(rows: usize, seed: u64) -> TabularData {
        let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x37);
        let (mut t, mut y, mut z) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]);
        for i in 0..rows {
            z[i] = standard_normal(&mut rng);
            t[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-0.6 * z[i]).exp()));
            y[i] = 2.0 * t[i] + z[i] + 0.5 * standard_normal(&mut rng);
        }
        let columns = [("t", t), ("y", y), ("z", z)];
        let borrowed: Vec<(&str, &[f64])> =
            columns.iter().map(|(name, v)| (*name, v.as_slice())).collect();
        TabularData::from_f64_columns(borrowed).unwrap()
    }

    fn study(binding: Option<ParticipantBindingWire>) -> Study {
        let mut graph = Dag::with_variables(3);
        for (from, to) in [(2, 0), (2, 1), (0, 1)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let mut builder = Study::tabular(table(ROWS, 1))
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
            .refute(RefuteSuite::None);
        if let Some(binding) = binding {
            builder = builder.participants(binding);
        }
        builder.build().unwrap()
    }

    fn binding(rows: usize) -> ParticipantBindingWire {
        ParticipantBindingWire {
            rows: u64::try_from(rows).unwrap(),
            labels: "0".repeat(64),
            codes: "1".repeat(64),
        }
    }

    fn keyed(table: TabularData, label: &str) -> TabularData {
        let units = (0..ROWS).map(|row| format!("{label}{row}")).collect::<Vec<_>>();
        table.with_unit_key(UnitKey::from_row_labels(units).unwrap()).unwrap()
    }

    #[test]
    fn a_rebind_is_checked_against_the_declared_participants() {
        // A declared binding refuses another row count, and accepts the declared row count.
        let ctx = ExecutionContext::for_tests(37);
        let prepared = study(Some(binding(ROWS))).prepare(&ctx).unwrap();
        assert!(prepared.rebind_data(table(ROWS, 2), &ctx).is_ok());
        let error = prepared.rebind_data(table(ROWS - 1, 3), &ctx).unwrap_err();
        assert!(
            matches!(&error, CausalError::Compile { message } if message.contains("participants")),
            "other row count: {error:?}"
        );

        // The same rows keyed for other participants are refused; the same participants, or an
        // unkeyed table, are accepted.
        let ctx = ExecutionContext::for_tests(39);
        let declared = UnitKey::from_row_labels((0..ROWS).map(|row| format!("p{row}"))).unwrap();
        let prepared =
            study(Some(ParticipantBindingWire::from_unit_key(&declared))).prepare(&ctx).unwrap();

        assert!(prepared.rebind_data(keyed(table(ROWS, 2), "p"), &ctx).is_ok());
        assert!(prepared.rebind_data(table(ROWS, 2), &ctx).is_ok(), "an unkeyed table inherits");

        let error = prepared.rebind_data(keyed(table(ROWS, 2), "q"), &ctx).unwrap_err();
        assert!(
            matches!(&error, CausalError::Compile { message } if message.contains("other participants")),
            "other participants: {error:?}"
        );

        let mut order = (0..ROWS).map(|row| format!("p{row}")).collect::<Vec<_>>();
        order.swap(0, 1);
        let reordered =
            table(ROWS, 2).with_unit_key(UnitKey::from_row_labels(order).unwrap()).unwrap();
        assert!(prepared.rebind_data(reordered, &ctx).is_err(), "reordered participants");

        // A study without participants rebinds onto any row count.
        let ctx = ExecutionContext::for_tests(38);
        let prepared = study(None).prepare(&ctx).unwrap();
        assert!(prepared.rebind_data(table(ROWS - 1, 3), &ctx).is_ok(), "unbound study");
    }
}

/// Post-identification projection renumbers the used columns; every id a result, score table
/// or portable model names is the caller's original id. The unused column sits first, so each
/// used column's projected id differs from its own.
mod projected_ids {
    use antecedent::{EstimatorSpec, RefuteSuite, Study};
    use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
    use antecedent_data::TabularData;
    use antecedent_estimate::{AipwAte, CausalForest, DmlAte, DrLearner};
    use antecedent_graph::{Dag, DenseNodeId};
    use antecedent_learn::{LearnerSpec, LinearSpec};

    const UNUSED: u32 = 0;
    const T: u32 = 1;
    const Y: u32 = 2;
    const Z: u32 = 3;

    /// Every (T, Z) cell occurs 40 times, so the outcome regressions are exact:
    /// `tau(Z) = 2 + 0.5 Z`. Column 0 is read by no identified role.
    fn study(estimator: impl Into<EstimatorSpec>) -> Study {
        let (mut unused, mut t, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for rep in 0..40_u32 {
            for treatment in [0.0, 1.0] {
                for confounder in [-1.0, 1.0] {
                    unused.push(f64::from(rep) * 0.1 + treatment);
                    t.push(treatment);
                    z.push(confounder);
                    y.push(1.0 + confounder + treatment * (2.0 + 0.5 * confounder));
                }
            }
        }
        let columns = [("unused", unused), ("t", t), ("y", y), ("z", z)];
        let borrowed: Vec<(&str, &[f64])> =
            columns.iter().map(|(name, v)| (*name, v.as_slice())).collect();
        let data = TabularData::from_f64_columns(borrowed).unwrap();
        let mut graph = Dag::with_variables(4);
        for (from, to) in [(Z, T), (Z, Y), (T, Y)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        Study::tabular(data)
            .graph(graph)
            .query(AverageEffectQuery::binary_ate(VariableId::from_raw(T), VariableId::from_raw(Y)))
            .estimator(estimator)
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
    }

    fn linear() -> LearnerSpec {
        LearnerSpec::Linear(LinearSpec::default())
    }

    fn assert_table_ids(table: &antecedent_estimate::ScoreTable) {
        assert_eq!(table.treatment, VariableId::from_raw(T));
        assert_ne!(table.treatment, VariableId::from_raw(UNUSED));
        assert_eq!(&*table.adjustment_set, &[VariableId::from_raw(Z)]);
        assert!(table.intervened.is_empty());
    }

    #[test]
    fn score_tables_and_portable_models_name_original_ids_with_an_unused_column() {
        // (label, estimator, seed, whether the result also carries a portable CATE map).
        let cases: Vec<(&str, EstimatorSpec, u64, bool)> = vec![
            ("AIPW", AipwAte::new().with_bootstrap_replicates(0).into(), 11, false),
            ("DML", DmlAte::new().with_outcome(linear()).with_folds(4).into(), 12, false),
            ("DR-learner", DrLearner::new().with_outcome(linear()).with_folds(4).into(), 13, true),
            ("causal forest", CausalForest::new().with_n_trees(20).into(), 15, true),
        ];
        for (label, estimator, seed, portable) in cases {
            let ctx = ExecutionContext::for_tests(seed);
            let result = study(estimator).run(&ctx).unwrap();
            assert!(
                result.diagnostics.iter().any(|d| d.code.as_ref() == "exec.project.columns"),
                "{label}"
            );
            let effect = result.estimate().as_effect().unwrap();
            assert_table_ids(
                effect
                    .scores
                    .table
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label} exports its score table")),
            );
            if portable {
                let model = effect
                    .heterogeneity
                    .fitted_effect
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label} has a portable CATE map"));
                assert_eq!(
                    model.features,
                    vec![Z],
                    "{label}: the model must name the original covariate id"
                );
            }
        }
    }

    #[test]
    fn a_prepared_retarget_reads_the_original_treatment_column_with_an_unused_column() {
        let ctx = ExecutionContext::for_tests(14);
        let prepared = study(AipwAte::new().with_bootstrap_replicates(0)).prepare(&ctx).unwrap();
        let table = prepared.score_table().expect("prepare keeps the AIPW table");
        assert_table_ids(table);
        let weights = vec![1.0; table.n_rows];
        let retargeted = prepared.retarget(&weights, &[VariableId::from_raw(Z)], &ctx).unwrap();
        let got = retargeted.estimate().as_effect().unwrap().ate;
        assert!((got - 2.0).abs() < 0.2, "uniform retarget of the exact-structure table: {got}");
    }
}

struct NoIdentification;

impl antecedent_core::ProgressSink for NoIdentification {
    fn report(&self, _fraction: f64, stage: &str) {
        assert_ne!(stage, "identify.compute", "estimator swap must reuse the retained proof");
    }
}

#[test]
fn a_prepared_estimator_swap_executes_the_new_program_with_the_original_proof() {
    use antecedent_data::TableView;

    let treatment: Vec<_> = (0..160).map(|i| f64::from(i % 2)).collect();
    let outcome: Vec<_> =
        (0..160).map(|i| f64::from(u8::from((i / 2) % 4 <= (i % 2) * 2))).collect();
    let data =
        TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())])
            .unwrap();
    let graph = Dag::from_named_edges(data.schema(), &[("t", "y")]).unwrap();
    let query = AverageEffectQuery::binary_ate(
        data.schema().id_of("t").unwrap(),
        data.schema().id_of("y").unwrap(),
    );
    let mut ctx = ExecutionContext::for_tests(17);
    let prepared = Study::tabular(data)
        .graph(graph)
        .query(query)
        .estimator(EstimatorId::LinearAdjustmentAte)
        .bootstrap_replicates(0)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let original = prepared.estimate_retained(&ctx).unwrap();

    ctx.progress = Some(Arc::new(NoIdentification));
    let refused = prepared.swap_estimator(EstimatorId::BayesianGcomp, &ctx).unwrap_err();
    assert_eq!(refused.reason_code(), Some("route_not_supported"));
    let incompatible = prepared.swap_estimator(EstimatorId::Iv2Sls, &ctx).unwrap_err();
    assert_eq!(incompatible.reason_code(), Some("strategy_incompatible"));

    let swapped = prepared.swap_estimator(EstimatorId::GlmAdjustment, &ctx).unwrap();
    let result = swapped.estimate_retained(&ctx).unwrap();
    let original_id = original.executed_contract().unwrap().identities;
    let swapped_id = result.executed_contract().unwrap().identities;
    assert_ne!(original_id.program, swapped_id.program);
    assert_eq!(original_id.identification, swapped_id.identification);
    assert!(original_id.identification_product.is_some());
    assert_eq!(original_id.identification_product, swapped_id.identification_product);
    assert_eq!(swapped.plan().logical.record.estimator.as_deref(), Some("glm.adjustment"));

    let restored = swapped.swap_estimator(EstimatorId::LinearAdjustmentAte, &ctx).unwrap();
    let result = restored.estimate_retained(&ctx).unwrap();
    assert_eq!(result.executed_contract().unwrap().identities.program, original_id.program);
}
