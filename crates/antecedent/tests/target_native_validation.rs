//! Target-native validation through the compiler: a derivative target refuted by refits of
//! the prepared program, and a claim that refuses a scalar average-effect refutation for it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::target_validation::{
    PreparedTargetData, TargetFamily, TargetRefitOptions, TargetRefutationConfig,
    TargetRefuterKind, TargetSuite, refute_prepared_target, result_refutation_target,
    result_target_family, result_target_values,
};
use antecedent::{RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, DerivativeScale, ExecutionContext, ResponseFunctional, ResponseQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Dag, DenseNodeId};

/// `y = 5 + 2a − 0.5b + e`, `a` confounded by `b`; the derivative of `E[y | do(a)]` is 2.
fn fixture(n: u32) -> (TabularData, Dag) {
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

fn query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at: 2.0,
        order: 1,
        scale: DerivativeScale::Identity,
    })
}

fn prepared(data: &TabularData, graph: &Dag, ctx: &ExecutionContext) -> antecedent::PreparedStudy {
    Study::tabular(data.clone())
        .graph(graph.clone())
        .query(CausalQuery::Response(query()))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.35), ..Default::default() })
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

#[test]
fn a_derivative_target_is_refuted_by_refits_of_its_own_program() {
    antecedent::evidence_unit!("capability", "design_based.target_refutation");
    let (data, graph) = fixture(500);
    let ctx = ExecutionContext::for_tests(61);
    let prepared = prepared(&data, &graph, &ctx);
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(result_target_family(&result), TargetFamily::ResponseDerivative);
    let (_, labels, values) = result_target_values(&result).unwrap();
    assert_eq!(labels.len(), 1);
    // The true derivative is the coefficient 2 of `a`; the local fit lands within 0.007 of it.
    assert!((values[0] - 2.0).abs() < 0.03, "derivative {values:?}");
    let target = result_refutation_target(&result).unwrap();
    assert_eq!(
        target.source(),
        result.lowered_program_identity().unwrap().as_bytes(),
        "the target is defined by the lowered program"
    );

    let config = TargetRefutationConfig { replicates: 12, ..TargetRefutationConfig::default() };
    let outcome = refute_prepared_target(
        &prepared,
        &result,
        PreparedTargetData::Tabular(&data),
        TargetSuite::Cheap,
        &config,
        &TargetRefitOptions::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(outcome.plan.target(), &target);
    let placebo = outcome
        .run
        .reports
        .iter()
        .find(|r| r.kind == TargetRefuterKind::PlaceboTreatment)
        .expect("placebo report");
    assert!(placebo.passed, "{:?}", placebo.failure);
    // A permuted treatment has no effect on the outcome: the placebo derivative is near 0
    // (observed -0.06), far from the real derivative 2.
    assert!(placebo.refuted[0].abs() < 0.25, "placebo derivative {:?}", placebo.refuted);
    // The derivative diagnostics read the study's own fitted response curve.
    let refused: Vec<_> = outcome.run.refused.iter().map(|r| r.kind).collect();
    assert!(
        outcome
            .run
            .reports
            .iter()
            .any(|r| r.kind == TargetRefuterKind::FiniteDifferenceConsistency),
        "{:?}",
        outcome.run.refused
    );
    assert!(outcome.run.refused.iter().all(|r| !r.next_attempt.is_empty()));
    // Subset stability either ran on the whole vector or was refused with its reason.
    assert!(
        outcome.run.reports.iter().any(|r| r.kind == TargetRefuterKind::SubsetStability)
            || refused.contains(&TargetRefuterKind::SubsetStability)
    );
    assert!(outcome.run.refused.iter().all(|r| !r.next_attempt.is_empty()));
    assert_eq!(outcome.certificate.target, target);
    // Deterministic under the same seed.
    let again = refute_prepared_target(
        &prepared,
        &result,
        PreparedTargetData::Tabular(&data),
        TargetSuite::Cheap,
        &config,
        &TargetRefitOptions::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(again.run, outcome.run);
}
