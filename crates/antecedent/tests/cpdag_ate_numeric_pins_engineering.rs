//! Engineering tests of the surface `cpdag_ate_numeric_pins.rs` covers. `cpdag_ate_numeric_pins.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use antecedent::analysis::RetainedOperation;
use antecedent::Study;
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Cpdag, DenseNodeId};

fn cpdag_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cpdag_ate_envelope/expected.json"
    ))
    .unwrap()
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            let value = cell[*name].as_f64().unwrap();
            values[i].extend(std::iter::repeat_n(value, count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

fn cpdag_from_pin(pin: &serde_json::Value) -> Cpdag {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut cpdag = Cpdag::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        cpdag
            .insert_directed(
                node(&columns, edge[0].as_str().unwrap()),
                node(&columns, edge[1].as_str().unwrap()),
            )
            .unwrap();
    }
    for edge in pin["graph"]["undirected_edges"].as_array().unwrap() {
        cpdag
            .insert_undirected(
                node(&columns, edge[0].as_str().unwrap()),
                node(&columns, edge[1].as_str().unwrap()),
            )
            .unwrap();
    }
    cpdag
}

fn query_from_pin(pin: &serde_json::Value) -> AverageEffectQuery {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let treatment = node(&columns, pin["query"]["treatment"].as_str().unwrap());
    let outcome = node(&columns, pin["query"]["outcome"].as_str().unwrap());
    AverageEffectQuery::with_levels(
        VariableId::from_raw(treatment.raw()),
        VariableId::from_raw(outcome.raw()),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
}

#[test]
fn cpdag_effect_executes_from_retained_plan_after_builder_is_dropped() {
    let pin = cpdag_pin();
    let data = expand_contingency(&pin);
    let graph = cpdag_from_pin(&pin);
    let query = query_from_pin(&pin);
    let expected = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    let context = ExecutionContext::for_tests(19);
    let builder = Study::tabular(data.clone())
        .graph(graph)
        .query(query)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let prepared = builder.prepare(&context).unwrap();
    assert!(matches!(prepared.retained_operation(), RetainedOperation::StaticClassEffect(..)));
    let plan = prepared.plan().clone();
    assert_eq!(plan.logical.record.identifier.as_deref(), Some("generalized.adjustment"));
    drop(builder);

    let result = prepared.estimate(&data, &context).unwrap();
    assert!((result.estimate().as_effect().unwrap().ate - expected).abs() < 1e-12);
    assert!(result.diagnostics.iter().any(|item| { item.code.as_ref() == "exec.identify.cached" }));
    let artifact = prepared
        .encode_contracted_result(&result, "checked-static-class-effect", &context)
        .unwrap();
    let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
    assert!(
        consumed.acceptance.unresolved.iter().any(|reason| {
            reason.as_ref() == "dependencies.checked_static_class_effect_operation"
        })
    );
    assert!(!consumed.acceptance.accepts_as_replayed_program());
}

/// The frozen 64-draw Bayesian pin is checked against the table's own closed forms,
/// so the pin cannot enshrine a rank-coupling or prior-scale defect present when it
/// was frozen. The two completion effects come from the contingency table by
/// arithmetic alone (stratified difference in means; crude difference), the
/// equal-weight mixture is their mean, and the pin must lie within four Monte Carlo
/// standard errors of it. Under the conjugate prior (scale 10, n = 1000) the
/// posterior mean differs from the least-squares effect by far less than that, and
/// each draw picks a completion, so one draw's SD is
/// `sqrt(se² + (gap/2)²)` with `se` the pinned per-completion joint-IF SE.
#[test]
fn cpdag_ate_envelope_bayesian_pin_matches_closed_form_mixture() {
    let pin = cpdag_pin();
    let cell = |z: f64, t: f64, y: f64| -> f64 {
        pin["contingency_table"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["z"] == z && c["t"] == t && c["y"] == y)
            .map_or(0.0, |c| c["count"].as_f64().unwrap())
    };
    let n_of = |z: f64, t: f64| cell(z, t, 0.0) + cell(z, t, 1.0);
    let mean_y = |z: f64, t: f64| cell(z, t, 1.0) / n_of(z, t);
    let n_total: f64 = [0.0, 1.0].iter().flat_map(|&z| [0.0, 1.0].map(|t| n_of(z, t))).sum();
    // Z -> T completion: adjust for Z (backdoor formula over the observed law of Z).
    let adjusted: f64 = [0.0, 1.0]
        .iter()
        .map(|&z| (n_of(z, 0.0) + n_of(z, 1.0)) / n_total * (mean_y(z, 1.0) - mean_y(z, 0.0)))
        .sum();
    // T -> Z completion: Z is a mediator, so the effect is the crude contrast.
    let crude_mean =
        |t: f64| (cell(0.0, t, 1.0) + cell(1.0, t, 1.0)) / (n_of(0.0, t) + n_of(1.0, t));
    let crude = crude_mean(1.0) - crude_mean(0.0);
    assert!((adjusted - 0.40).abs() < 1e-12, "adjusted completion effect {adjusted}");
    assert!((crude - 0.52).abs() < 1e-12, "crude completion effect {crude}");
    let mixture = 0.5 * (adjusted + crude);
    let se = pin["frequentist"]["expected_se"].as_f64().unwrap();
    let draws = pin["bayesian"]["n_draws"].as_f64().unwrap();
    let draw_sd = se.hypot(0.5 * (crude - adjusted));
    let mc_se = draw_sd / draws.sqrt();
    let pinned = pin["bayesian"]["expected_ate"].as_f64().unwrap();
    assert!(
        (pinned - mixture).abs() <= 4.0 * mc_se,
        "Bayesian pin {pinned} is {:.2} Monte Carlo SEs from the closed-form mixture {mixture}",
        (pinned - mixture).abs() / mc_se
    );
}

