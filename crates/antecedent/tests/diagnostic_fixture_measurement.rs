//! Exact diagnostic fixtures: data moments, arm counts, staleness profiles, and the
//! derivative-target refutation. Each record is the cited case. None is a coverage study.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::staleness::{
    FindingKind, Recommendation, StalenessBaseline, StalenessPolicy, assess_artifact_staleness,
};
use antecedent::analysis::target_validation::{
    PreparedTargetData, TargetRefitOptions, TargetRefutationConfig, TargetRefuterKind, TargetSuite,
    refute_prepared_target, result_target_values,
};
use antecedent::{
    BatchStudy, DataDiagnosticContext, DataDiagnostics, EstimatorId, RefuteSuite, Study,
    diagnose_data,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalRng, DerivativeScale, ExecutionContext,
    ResponseFunctional, ResponseQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::{sigmoid, standard_normal};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "diagnostic_fixtures_match";

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
    criterion: &'static str,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 1,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture(criterion);
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
fn count(arms: &[(f64, usize)], value: f64) -> f64 {
    arms.iter().find(|(arm, _)| *arm == value).map_or(0.0, |(_, n)| *n as f64)
}

fn two_column_study(diagnostics: Option<DataDiagnostics>) -> Study {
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

fn columns(n: usize, seed: u64) -> Vec<(String, Vec<f64>)> {
    let mut rng = CausalRng::from_seed(seed);
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let zi = standard_normal(&mut rng);
        let ti = if rng.next_f64() < sigmoid(0.5 * zi) { 1.0 } else { 0.0 };
        z.push(zi);
        t.push(ti);
        y.push(1.0 + 2.0 * ti + zi + standard_normal(&mut rng));
    }
    vec![("t".into(), t), ("y".into(), y), ("z".into(), z)]
}

fn table(columns: &[(String, Vec<f64>)]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(n, v)| (n.as_str(), v.as_slice()))).unwrap()
}

fn prepare_ate(data: TabularData, ctx: &ExecutionContext) -> antecedent::PreparedStudy {
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    dag.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(dag)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(EstimatorId::LinearAdjustmentAte)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

fn policy() -> StalenessPolicy {
    StalenessPolicy { subsample: 60, permutations: 99, ..StalenessPolicy::default() }
}

fn derivative_fixture(n: u32) -> (TabularData, Dag) {
    let b: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.13).cos()).collect();
    let a: Vec<f64> = (0..n)
        .zip(&b)
        .map(|(i, b)| {
            2.0 + 0.5 * b + (f64::from(i) * 0.71).sin() + 0.2 * (f64::from(i) * 0.13).cos()
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .zip(a.iter().zip(&b))
        .map(|(i, (a, b))| 5.0 + 2.0 * a - 0.5 * b + 0.3 * (f64::from(i) * 2.39).sin())
        .collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (source, target) in [(1, 0), (0, 2), (1, 2)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    (data, graph)
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2000 once"]
#[doc = "antecedent-measurement-assay capability:associational.retained_data_diagnostics data.diagnostics.diagnostic cov.data_diagnostic.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.moments"]
#[doc = "antecedent-measurement-assay capability:associational.prepared_data_diagnostics data.diagnostics_prepared.diagnostic cov.prepared_diagnostic.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.arms"]
#[doc = "antecedent-measurement-assay capability:associational.batch_data_diagnostics data.diagnostics_batch.diagnostic cov.batch_diagnostic.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.batch"]
#[doc = "antecedent-measurement-assay capability:associational.staleness_baseline validate.staleness_baseline.diagnostic cov.staleness_baseline.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.baseline"]
#[doc = "antecedent-measurement-assay capability:associational.prepared_staleness_report validate.staleness_prepared.diagnostic cov.staleness_prepared.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.prepared"]
#[doc = "antecedent-measurement-assay capability:associational.artifact_staleness_report validate.staleness_artifact.diagnostic cov.staleness_artifact.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.artifact"]
#[doc = "antecedent-measurement-assay capability:design_based.target_refutation validate.target_refutation.diagnostic cov.target_refutation.not_applicable.frequentist.none.l95.diagnostic_fixtures_match.v2_validation_not_applicable.refutation"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn diagnostic_fixtures_match() {
    score(
        "moments",
        "associational.retained_data_diagnostics",
        "data.diagnostics.diagnostic",
        "five_symmetric_values",
        "DataDiagnostic",
        || {
            let ctx = ExecutionContext::for_tests(7);
            let values = [-2., -1., 0., 1., 2.];
            let data = TabularData::from_f64_columns([("x", values.as_slice())]).unwrap();
            let report = diagnose_data(
                &data,
                &DataDiagnostics::default(),
                &DataDiagnosticContext::default(),
                &ctx,
            )
            .unwrap();
            let column = &report.columns[0];
            vec![
                report.rows_complete.unwrap() as f64,
                report.duplicate_rows.unwrap() as f64,
                column.sample_distinct as f64,
                column.skewness.unwrap(),
                column.excess_kurtosis.unwrap(),
            ]
        },
        &[(5.0, 0.0), (0.0, 0.0), (5.0, 0.0), (0.0, 1e-14), (-1.3, 1e-14)],
        "counts_agree_exactly_and_moments_within_1e-14",
    );

    score(
        "arms",
        "associational.prepared_data_diagnostics",
        "data.diagnostics_prepared.diagnostic",
        "two_hundred_rows_balanced_binary_treatment",
        "PreparedDiagnostic",
        || {
            let ctx = ExecutionContext::for_tests(7);
            let prepared = two_column_study(None).prepare_deferred(&ctx).unwrap();
            let report = prepared.diagnose_data(&DataDiagnostics::default(), &ctx).unwrap();
            vec![
                report.rows_complete.unwrap() as f64,
                count(&report.treatment_arms["t"], 0.0),
                count(&report.treatment_arms["t"], 1.0),
            ]
        },
        &[(200.0, 0.0), (100.0, 0.0), (100.0, 0.0)],
        "complete_rows_and_arm_counts_agree_exactly",
    );

    score(
        "batch",
        "associational.batch_data_diagnostics",
        "data.diagnostics_batch.diagnostic",
        "two_members_sharing_one_snapshot",
        "BatchDiagnostic",
        || {
            let ctx = ExecutionContext::for_tests(7);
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
                AverageEffectQuery::binary_ate(
                    VariableId::from_raw(treatment),
                    VariableId::from_raw(2),
                )
            };
            let batch = BatchStudy::new(data, graph)
                .estimator(EstimatorId::LinearAdjustmentAte)
                .refute(RefuteSuite::None)
                .data_diagnostics(None)
                .prepare_deferred(&[query(1), query(0)], &ctx)
                .unwrap();
            let reports = batch.diagnose_data(&DataDiagnostics::default(), &ctx).unwrap();
            assert_eq!(reports[0].snapshot_identity, reports[1].snapshot_identity);
            assert_ne!(reports[0].context.plan_identity, reports[1].context.plan_identity);
            vec![
                reports[0].rows_complete.unwrap() as f64,
                count(&reports[0].treatment_arms["b"], 0.0),
                count(&reports[0].treatment_arms["b"], 1.0),
                reports[1].rows_complete.unwrap() as f64,
                count(&reports[1].treatment_arms["t"], 0.0),
                count(&reports[1].treatment_arms["t"], 1.0),
            ]
        },
        &[(200.0, 0.0), (150.0, 0.0), (50.0, 0.0), (200.0, 0.0), (100.0, 0.0), (100.0, 0.0)],
        "member_order_and_arm_counts_agree_exactly",
    );

    score(
        "baseline",
        "associational.staleness_baseline",
        "validate.staleness_baseline.diagnostic",
        "alternating_covariate_negative_two_and_two",
        "StalenessBaseline",
        || {
            let staleness_ctx = ExecutionContext::for_tests(17);
            let mut old = columns(400, 1);
            old[2].1 = (0..400).map(|i| if i % 2 == 0 { -2. } else { 2. }).collect();
            let prepared = prepare_ate(table(&old), &staleness_ctx);
            let baseline = prepared.staleness_baseline(&policy(), &staleness_ctx).unwrap();
            let wire = baseline.wire();
            wire.verify().unwrap();
            let covariate = wire.columns.iter().find(|column| column.name == "z").unwrap();
            let numeric = covariate.numeric.as_ref().unwrap();
            vec![
                wire.rows as f64,
                wire.complete_rows as f64,
                numeric.mean,
                numeric.m2,
                numeric.min,
                numeric.max,
                numeric.bin_counts.iter().sum::<u64>() as f64,
            ]
        },
        &[
            (400.0, 0.0),
            (400.0, 0.0),
            (0.0, 1e-12),
            (1600.0, 1e-9),
            (-2.0, 0.0),
            (2.0, 0.0),
            (400.0, 0.0),
        ],
        "row_counts_and_extrema_agree_exactly_mean_within_1e-12_and_m2_within_1e-9",
    );

    score(
        "prepared",
        "associational.prepared_staleness_report",
        "validate.staleness_prepared.diagnostic",
        "same_six_hundred_rows_seed_2",
        "StalenessPrepared",
        || {
            let staleness_ctx = ExecutionContext::for_tests(17);
            let retained = columns(600, 2);
            let prepared = prepare_ate(table(&retained), &staleness_ctx);
            let report = prepared.staleness(&table(&retained), &policy(), &staleness_ctx).unwrap();
            assert_eq!(report.recommendation, Recommendation::Reuse);
            assert!(report.changed_keys.is_empty());
            let mean =
                report.evaluations.iter().find(|finding| finding.subject == "z:mean").unwrap();
            vec![report.new_rows as f64, mean.statistic]
        },
        &[(600.0, 0.0), (0.0, 1e-14)],
        "reuse_on_the_retained_rows_and_mean_difference_within_1e-14",
    );

    score(
        "artifact",
        "associational.artifact_staleness_report",
        "validate.staleness_artifact.diagnostic",
        "added_column_after_the_baseline_is_exported",
        "StalenessArtifact",
        || {
            let staleness_ctx = ExecutionContext::for_tests(17);
            let artifact_rows = columns(400, 12);
            let artifact_data = table(&artifact_rows);
            let prepared = prepare_ate(artifact_data.clone(), &staleness_ctx);
            let bytes = StalenessBaseline::build_kernel(
                &artifact_data,
                &prepared.staleness_plan(),
                &policy(),
                &staleness_ctx,
            )
            .unwrap()
            .export()
            .unwrap();
            let mut wider = artifact_rows;
            wider.push(("unseen".into(), vec![1.0; 400]));
            let report =
                assess_artifact_staleness(&bytes, &table(&wider), &policy(), &staleness_ctx)
                    .unwrap();
            assert_eq!(report.recommendation, Recommendation::Refuse);
            assert!(report.findings().any(|finding| finding.kind == FindingKind::SchemaChange));
            vec![report.new_rows as f64]
        },
        &[(400.0, 0.0)],
        "schema_change_is_refused_and_the_row_count_stays_400",
    );

    score(
        "refutation",
        "design_based.target_refutation",
        "validate.target_refutation.diagnostic",
        "linear_derivative_two_five_hundred_rows",
        "TargetRefutation",
        || {
            let (data, graph) = derivative_fixture(500);
            let ctx = ExecutionContext::for_tests(61);
            let prepared = Study::tabular(data.clone())
                .graph(graph)
                .query(CausalQuery::Response(ResponseQuery::new(
                    ResponseFunctional::PointDerivative {
                        outcome: VariableId::from_raw(2),
                        treatment: VariableId::from_raw(0),
                        at: 2.0,
                        order: 1,
                        scale: DerivativeScale::Identity,
                    },
                )))
                .response_options(ContinuousResponseOptions {
                    bandwidth: Some(0.35),
                    ..Default::default()
                })
                .refute(RefuteSuite::None)
                .build()
                .unwrap()
                .prepare(&ctx)
                .unwrap();
            let result = prepared.estimate(&data, &ctx).unwrap();
            let (_, _, values) = result_target_values(&result).unwrap();
            let outcome = refute_prepared_target(
                &prepared,
                &result,
                PreparedTargetData::Tabular(&data),
                TargetSuite::Cheap,
                &TargetRefutationConfig { replicates: 12, ..TargetRefutationConfig::default() },
                &TargetRefitOptions::default(),
                &ctx,
            )
            .unwrap();
            let placebo = outcome
                .run
                .reports
                .iter()
                .find(|report| report.kind == TargetRefuterKind::PlaceboTreatment)
                .unwrap();
            let again = refute_prepared_target(
                &prepared,
                &result,
                PreparedTargetData::Tabular(&data),
                TargetSuite::Cheap,
                &TargetRefutationConfig { replicates: 12, ..TargetRefutationConfig::default() },
                &TargetRefitOptions::default(),
                &ctx,
            )
            .unwrap();
            assert_eq!(again.run, outcome.run);
            vec![values[0], placebo.refuted[0].abs()]
        },
        &[(2.0, 0.03), (0.0, 0.25)],
        "derivative_within_0_03_of_2_and_placebo_within_0_25_of_zero",
    );
}
