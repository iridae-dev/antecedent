//! Engineering tests of the surface `cross_world_class_truth.rs` covers. `cross_world_class_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "test fixtures: small exact indices and one coordinate walk per test"
)]

use std::sync::Arc;

use antecedent::analysis::{RetainedOperation, StudyBuilder};
use antecedent::{
    AcceptedGraph, BayesianConfig, CellStatus, InferenceMode, IntoGraphInput, RefuteSuite, Study,
};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention, NestedCounterfactualQuery,
    Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, Cpdag, DenseNodeId, Pag, TemporalAdmg};

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_class_truth/expected.json"
    ))
    .unwrap()
}

fn expected(pin: &serde_json::Value, case: &str) -> f64 {
    pin["cases"][case]["expected"].as_f64().unwrap()
}

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The columns of a count table: every cell repeated `count` times.
fn columns_of(pin: &serde_json::Value, name: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let spec = &pin["tables"][name];
    let names: Vec<String> = spec["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    let mut data: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for cell in spec["counts"].as_array().unwrap() {
        let levels: Vec<f64> =
            cell["levels"].as_array().unwrap().iter().map(|l| l.as_f64().unwrap()).collect();
        for _ in 0..cell["count"].as_u64().unwrap() {
            for (column, level) in data.iter_mut().zip(&levels) {
                column.push(*level);
            }
        }
    }
    (names, data)
}

fn table(pin: &serde_json::Value, name: &str) -> TabularData {
    let (names, data) = columns_of(pin, name);
    TabularData::from_f64_columns(
        names.iter().zip(&data).map(|(name, column)| (name.as_str(), column.as_slice())),
    )
    .unwrap()
}

fn admg(n: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    for &(a, b) in bidirected {
        graph.insert_bidirected(d(a), d(b)).unwrap();
    }
    graph
}

fn pag(n: u32, directed: &[(u32, u32)]) -> Pag {
    let mut graph = Pag::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    graph
}

fn cpdag(n: u32, directed: &[(u32, u32)], undirected: &[(u32, u32)]) -> Cpdag {
    let mut graph = Cpdag::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    for &(a, b) in undirected {
        graph.insert_undirected(d(a), d(b)).unwrap();
    }
    graph
}

fn counterfactual(treatment: u32, outcome: u32) -> CausalQuery {
    CausalQuery::Counterfactual(CounterfactualQuery::new(
        v(outcome),
        Arc::from([Intervention::set(v(treatment), Value::f64(1.0))]),
    ))
}

fn nested(treatment: u32, mediator: u32, outcome: u32) -> CausalQuery {
    CausalQuery::NestedCounterfactual(
        NestedCounterfactualQuery::new(v(treatment), v(mediator), v(outcome)).unwrap(),
    )
}

fn inference(bayesian: bool) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200))
    } else {
        InferenceMode::Frequentist
    }
}

fn builder(
    data: TabularData,
    graph: impl IntoGraphInput + Into<AcceptedGraph>,
    accepted: bool,
    query: CausalQuery,
    bayesian: bool,
    suite: RefuteSuite,
) -> StudyBuilder {
    let base = Study::tabular(data);
    let base = if accepted { base.graph(graph.into()) } else { base.graph(graph) };
    base.query(query).inference(inference(bayesian)).refute(suite).bootstrap_replicates(0)
}

/// `x` on a grid, `y = intercept + slope x` exactly (the line of the fixture).
fn line_table(pin: &serde_json::Value) -> TabularData {
    let line = &pin["line"];
    let (rows, intercept, slope) = (
        line["rows"].as_u64().unwrap(),
        line["intercept"].as_f64().unwrap(),
        line["slope"].as_f64().unwrap(),
    );
    let x: Vec<f64> = (0..rows).map(|i| i as f64 / 20.0 - 2.0).collect();
    let y: Vec<f64> = x.iter().map(|x| intercept + slope * x).collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
}

/// A coordinate of the matrix this file supports: a graph class, its data, query and truth.
struct Case {
    class: &'static str,
    query_name: &'static str,
    build: Box<dyn Fn(bool, bool, RefuteSuite) -> (StudyBuilder, TabularData)>,
    truth: f64,
    tolerance: f64,
}

fn cases(pin: &serde_json::Value) -> Vec<Case> {
    let front = || table(pin, "front_door");
    let pin = pin.clone();
    let mut out: Vec<Case> = Vec::new();
    let t = |case: &str| expected(&pin, case);
    macro_rules! case {
        ($class:expr, $name:expr, $truth:expr, $tol:expr, $data:expr, $graph:expr, $query:expr) => {{
            let data_pin = pin.clone();
            out.push(Case {
                class: $class,
                query_name: $name,
                build: Box::new(move |accepted, bayesian, suite| {
                    let data = $data(&data_pin);
                    (builder(data.clone(), $graph(), accepted, $query, bayesian, suite), data)
                }),
                truth: $truth,
                tolerance: $tol,
            });
        }};
    }
    let _ = front;
    case!(
        "Admg",
        "Counterfactual",
        t("admg_counterfactual"),
        1e-9,
        |p: &serde_json::Value| table(p, "front_door"),
        || admg(3, &[(0, 1), (1, 2)], &[(0, 2)]),
        counterfactual(0, 2)
    );
    case!(
        "TemporalAdmg",
        "Counterfactual",
        t("admg_counterfactual"),
        1e-9,
        |p: &serde_json::Value| table(p, "front_door"),
        || TemporalAdmg::from_static_contemporaneous(&admg(3, &[(0, 1), (1, 2)], &[(0, 2)]))
            .unwrap(),
        counterfactual(0, 2)
    );
    case!(
        "Pag",
        "Counterfactual",
        t("pag_counterfactual"),
        1e-9,
        |p: &serde_json::Value| table(p, "side_path_chain"),
        || pag(4, &[(0, 1), (0, 2), (2, 3), (1, 3)]),
        counterfactual(1, 3)
    );
    case!(
        "Admg",
        "NestedCounterfactualEffect",
        t("admg_natural_direct"),
        1e-9,
        |p: &serde_json::Value| table(p, "front_door"),
        || admg(3, &[(0, 1), (0, 2), (1, 2)], &[]),
        nested(0, 1, 2)
    );
    case!(
        "TemporalAdmg",
        "NestedCounterfactualEffect",
        t("admg_natural_direct"),
        1e-9,
        |p: &serde_json::Value| table(p, "front_door"),
        || TemporalAdmg::from_static_contemporaneous(&admg(3, &[(0, 1), (0, 2), (1, 2)], &[]))
            .unwrap(),
        nested(0, 1, 2)
    );
    case!(
        "Pag",
        "NestedCounterfactualEffect",
        t("pag_natural_direct"),
        1e-9,
        |p: &serde_json::Value| table(p, "mediated_two_parents"),
        || pag(5, &[(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)]),
        nested(2, 3, 4)
    );
    case!(
        "Cpdag",
        "NestedCounterfactualEffect",
        t("cpdag_path_specific"),
        1e-9,
        |p: &serde_json::Value| table(p, "two_mediators"),
        || cpdag(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], &[]),
        nested(0, 1, 3)
    );
    case!(
        "Cpdag",
        "Counterfactual",
        pin["line"]["mean"].as_f64().unwrap(),
        1e-6,
        |p: &serde_json::Value| line_table(p),
        || cpdag(2, &[], &[(0, 1)]),
        counterfactual(0, 1)
    );
    out
}

#[test]
fn class_cross_world_effects_that_are_not_identified_are_refused_with_the_typed_witness() {
    let pin = pin();
    let ctx = ExecutionContext::for_tests(6);
    // The bow arc x <-> y: the effect on the treated is not identified from the observed law.
    let bow = admg(3, &[(0, 1), (1, 2), (0, 2)], &[(0, 2)]);
    let error = builder(
        table(&pin, "front_door"),
        bow,
        false,
        counterfactual(0, 2),
        false,
        RefuteSuite::None,
    )
    .build()
    .and_then(|study| study.run(&ctx))
    .unwrap_err();
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error}");
    assert!(
        error.reason_detail().is_some_and(|detail| detail.starts_with("counterfactual_id.")),
        "{error}"
    );
    // A mediator-outcome latent confounder leaves the natural direct effect unidentified.
    let confounded = admg(3, &[(0, 1), (0, 2), (1, 2)], &[(1, 2)]);
    let error = builder(
        table(&pin, "front_door"),
        confounded,
        false,
        nested(0, 1, 2),
        false,
        RefuteSuite::None,
    )
    .build()
    .and_then(|study| study.run(&ctx))
    .unwrap_err();
    assert!(error.is_identification_refusal(), "{error}");
}

#[test]
fn class_cross_world_effects_execute_from_the_retained_plan_without_the_builder() {
    let pin = pin();
    let ctx = ExecutionContext::for_tests(7);
    for case in cases(&pin) {
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let label = format!(
                    "{} {} accepted={accepted} bayesian={bayesian}",
                    case.class, case.query_name
                );
                let (builder, data) = (case.build)(accepted, bayesian, RefuteSuite::None);
                let study = builder.clone().build().unwrap();
                let prepared = study.prepare(&ctx).unwrap();
                drop(builder);
                drop(study);
                assert!(
                    matches!(prepared.retained_operation(), RetainedOperation::StaticCrossWorld),
                    "{label}"
                );
                let estimator = prepared.plan().logical.record.estimator.clone();
                let expected = if case.class == "Cpdag" && case.query_name == "Counterfactual" {
                    "gcm.fit"
                } else {
                    "functional.effect"
                };
                assert_eq!(estimator.as_deref(), Some(expected), "{label}");
                let result = prepared.estimate(&data, &ctx).unwrap();
                assert_eq!(result.support_status(), Some(CellStatus::Supported), "{label}");
                // The exact-table agreement of the frequentist route is deterministic; the Bayesian
                // route's posterior mean over 200 conjugate draws is only required to be finite
                // here, its agreement with the exact functional being asserted (with the loose
                // posterior-draw tolerance) by `cross_world_class_truth.rs`.
                if bayesian {
                    assert!(result.effect().is_finite(), "{label}");
                } else {
                    assert!(
                        (result.effect() - case.truth).abs() <= case.tolerance,
                        "{label}: {}",
                        result.effect()
                    );
                }
            }
        }
    }
}
