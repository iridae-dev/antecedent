//! Checked natural-direct-effect operation and detached numeric replay.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::RetainedOperation;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{CausalQuery, ExecutionContext, NestedCounterfactualQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

/// Independent check previously cited by the claim of matrix
/// `NestedCounterfactualEffect/Dag/explicit/Bayesian/none`; kept a scientific row after the
/// per-unit citation fields were removed.
#[test]
fn bayesian_natural_direct_effect_publishes_the_posterior_mean_without_an_interval() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/nested_counterfactual/expected.json"
    ))
    .unwrap();
    let index: Vec<f64> = (0..300).map(f64::from).collect();
    let x: Vec<f64> = index.iter().map(|i| (i * 0.37).sin()).collect();
    let m: Vec<f64> = index.iter().zip(&x).map(|(i, x)| 0.8 * x + (i * 0.91).cos()).collect();
    let y: Vec<f64> = index
        .iter()
        .zip(&x)
        .zip(&m)
        .map(|((i, x), m)| 1.7 * x + 4.0 * m + (i * 0.23).sin() * 0.01)
        .collect();
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (source, target) in [(0, 1), (0, 2), (1, 2)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    let query = NestedCounterfactualQuery::with_levels(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        VariableId::from_raw(2),
        -1.0,
        2.0,
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(41);
    let builder = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(CausalQuery::NestedCounterfactual(query))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64)))
        .refute(RefuteSuite::None);
    let study = builder.clone().build().unwrap();
    assert_eq!(study.support_status(), Some(antecedent::support::CellStatus::Supported));
    let prepared = study.prepare(&ctx).unwrap();
    drop(builder);
    drop(study);
    let RetainedOperation::NestedCounterfactual(retained) = prepared.retained_operation() else {
        panic!("retained checked nested counterfactual operation")
    };
    assert_eq!(retained.query(), &query);
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(
        prepared.contract().unwrap().identities.program,
        result.executed_contract().unwrap().identities.program
    );
    let expected = pin["reference"]["natural_direct_effect"].as_f64().unwrap();
    assert!(
        (result.estimate().as_effect().unwrap().ate - expected).abs() < 0.05,
        "posterior mean {} vs linear-Gaussian pin {expected}",
        result.estimate().as_effect().unwrap().ate
    );
    assert!(result.interval().is_none());
    assert!(result.posterior.is_none());
    assert!(result.estimate().as_effect().unwrap().se_analytic().is_nan());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "counterfactual.nested.posterior_mean_only")
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "counterfactual.nested.shared_exogenous")
    );

    let accepted = Study::tabular(
        TabularData::from_f64_columns([
            ("x", x.as_slice()),
            ("m", m.as_slice()),
            ("y", y.as_slice()),
        ])
        .unwrap(),
    )
    .graph(AcceptedGraph::from(graph))
    .query(CausalQuery::NestedCounterfactual(query))
    .inference(InferenceMode::Bayesian(BayesianConfig::conjugate()))
    .build()
    .expect("an accepted Dag executes the nested natural effect as a supplied one does");
    // The accepted-structure cell is supported beside the supplied one (validation none).
    assert_eq!(accepted.support_status(), Some(antecedent::support::CellStatus::Supported));
}
