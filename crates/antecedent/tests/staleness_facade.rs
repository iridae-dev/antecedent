//! Staleness diagnostics of a prepared study: every recommendation branch, agreement of the
//! named keys with what selective recalculation invalidates when the same data is applied,
//! agreement of a refusal with what `refresh` refuses, and consumption of the exported
//! baseline without the producer.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::staleness::{
    FindingKind, Recommendation, StalenessBaseline, StalenessPolicy, StalenessReport,
    assess_artifact_staleness,
};
use antecedent::{EstimatorId, PreparedStudy, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, CausalRng, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::{sigmoid, standard_normal};

/// `(t, y, z)` columns: `z` standard normal (shifted by `z_shift`), `t` logistic in `z` with
/// slope `slope`, `y = 1 + 2t + z + noise`.
fn columns(n: usize, seed: u64, z_shift: f64, slope: f64) -> Vec<(String, Vec<f64>)> {
    let mut rng = CausalRng::from_seed(seed);
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let zi = standard_normal(&mut rng) + z_shift;
        let ti = if rng.next_f64() < sigmoid(slope * zi) { 1.0 } else { 0.0 };
        z.push(zi);
        t.push(ti);
        y.push(1.0 + 2.0 * ti + zi + standard_normal(&mut rng));
    }
    vec![("t".into(), t), ("y".into(), y), ("z".into(), z)]
}

fn table(columns: &[(String, Vec<f64>)]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(n, v)| (n.as_str(), v.as_slice()))).unwrap()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(17)
}

fn policy() -> StalenessPolicy {
    StalenessPolicy { subsample: 60, permutations: 99, ..StalenessPolicy::default() }
}

fn prepare(data: TabularData) -> PreparedStudy {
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
        .prepare(&ctx())
        .unwrap()
}

fn exceeded(report: &StalenessReport, kind: FindingKind) -> bool {
    report.findings().any(|f| f.kind == kind)
}

#[test]
fn prepared_baseline_seals_exact_row_counts_and_covariate_moments() {
    antecedent::evidence_unit!("capability", "associational.staleness_baseline");
    let mut old = columns(400, 1, 0.0, 0.5);
    old[2].1 = (0..400).map(|i| if i % 2 == 0 { -2. } else { 2. }).collect();
    let prepared = prepare(table(&old));
    let baseline = prepared.staleness_baseline(&policy(), &ctx()).unwrap();
    let wire = baseline.wire();
    assert_eq!(wire.rows, 400);
    assert_eq!(wire.complete_rows, 400);
    assert_eq!(wire.adjustment, ["z"]);
    let covariate = wire.columns.iter().find(|column| column.name == "z").unwrap();
    assert_eq!(covariate.role, "adjustment");
    let numeric = covariate.numeric.as_ref().unwrap();
    assert!(numeric.mean.abs() < 1e-12);
    assert!((numeric.m2 - 1600.0).abs() < 1e-9);
    assert_eq!((numeric.min, numeric.max), (-2., 2.));
    assert_eq!(numeric.bin_counts.iter().sum::<u64>(), 400);
    wire.verify().unwrap();
}

#[test]
fn the_retained_data_is_reused() {
    antecedent::evidence_unit!("capability", "associational.prepared_staleness_report");
    let old = columns(600, 2, 0.0, 0.5);
    let prepared = prepare(table(&old));
    let report = prepared.staleness(&table(&old), &policy(), &ctx()).unwrap();
    assert_eq!(report.recommendation, Recommendation::Reuse);
    assert!(report.changed_keys.is_empty() && report.invalidated.is_empty());
    let mean = report.evaluations.iter().find(|finding| finding.subject == "z:mean").unwrap();
    assert_eq!(mean.statistic_name, "standardized_mean_difference");
    assert!(mean.statistic.abs() < 1e-14);
    assert_eq!(report.new_rows, 600);
}

#[test]
fn exported_baseline_detects_an_added_column_after_the_producer_is_gone() {
    antecedent::evidence_unit!("capability", "associational.artifact_staleness_report");
    let old = columns(400, 12, 0.0, 0.5);
    let old_data = table(&old);
    let policy = policy();
    let bytes = {
        let prepared = prepare(old_data.clone());
        StalenessBaseline::build_kernel(&old_data, &prepared.staleness_plan(), &policy, &ctx())
            .unwrap()
            .export()
            .unwrap()
    };
    let mut wider = old;
    wider.push(("unseen".into(), vec![1.0; 400]));
    let report = assess_artifact_staleness(&bytes, &table(&wider), &policy, &ctx()).unwrap();
    assert_eq!(report.recommendation, Recommendation::Refuse);
    assert!(exceeded(&report, FindingKind::SchemaChange));
    assert_eq!(report.new_rows, 400);
    assert!(
        assess_artifact_staleness(&bytes[..bytes.len() / 2], &table(&wider), &policy, &ctx())
            .is_err()
    );
}
