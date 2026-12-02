//! The joint `InterventionResponse` on a `CoDetermined` tier closure.
//!
//! The fixture `assurance/verification/conformance/estimate/codetermined_joint_level` states the
//! design as exact cell counts over `(z, t1, t2)` (the treatments are confounded by `z`) and the
//! additive outcome law `y = 0.2 + 0.4 t1 + 0.3 t2 + 0.2 z` up to a small deterministic wiggle
//! `0.01 sin(0.31 i)`. The closure adjusts for `{z}`; the outcome regression of the cell estimator
//! and of the Bayesian level is additive in the treatments, which is exactly the law, so the joint
//! level `E[y | do(t1 = 1, t2 = 1)]` is `0.2 + 0.4 + 0.3 + 0.2 mean(z)` with `mean(z)` taken from
//! the exact counts.
//!
//! Factored from `tiered_average_effect_closed_form.rs` (the cell AIPW, held to 0.03) and
//! `codetermined_bayesian_response_truth.rs` (the conjugate Bayesian level, held to the fixture's
//! posterior-mean tolerance).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "test scaffolding builds small deterministic fixtures"
)]

use std::sync::Arc;

use antecedent::{BayesianConfig, EstimatorId, InferenceMode, Study};
use antecedent_core::{
    CausalQuery, Intervention, ResponseFunctional, ResponseIdentification, ResponseQuery,
    ResponseValue, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_graph::{TieredBackground, WithinTier};

use crate::matrix_harness::{Case, Run};

const FIXTURE: &str = include_str!(
    "../../../../../assurance/verification/conformance/estimate/codetermined_joint_level/expected.json"
);

/// Columns `z, t1, t2, y` from the fixture's counts; the wiggle is `0.01 sin(0.31 i)`.
fn design(document: &serde_json::Value) -> TabularData {
    let (mut z, mut t1, mut t2, mut y) = (vec![], vec![], vec![], vec![]);
    for cell in document["design"]["cells"].as_array().unwrap() {
        let at = |key: &str| cell[key].as_f64().unwrap();
        for _ in 0..cell["count"].as_u64().unwrap() {
            let i = z.len() as f64;
            z.push(at("z"));
            t1.push(at("t1"));
            t2.push(at("t2"));
            y.push(0.2 + 0.4 * at("t1") + 0.3 * at("t2") + 0.2 * at("z") + 0.01 * (0.31 * i).sin());
        }
    }
    TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t1", t1.as_slice()),
        ("t2", t2.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap()
}

fn level_value(result: &antecedent::StudyResult) -> f64 {
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => *value,
        other => panic!("expected a point-identified joint level, got {other:?}"),
    }
}

/// `InterventionResponse x CoDetermined x explicit`: the cell AIPW (frequentist) and the
/// conjugate Bayesian level of the joint level against the closed-form additive law.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let document: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
    let level = document["level"]["value"].as_f64().unwrap();
    let data = design(&document);
    let background = TieredBackground::from_named(
        data.schema(),
        &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
        WithinTier::CoDetermined,
    )
    .unwrap();
    let query =
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(3),
            interventions: Arc::from([
                Intervention::set(VariableId::from_raw(1), Value::f64(1.0)),
                Intervention::set(VariableId::from_raw(2), Value::f64(1.0)),
            ]),
        }));
    let builder = Study::tabular(data)
        .tiered_background(background)
        .unwrap()
        .query(query)
        .bootstrap_replicates(0);
    match case.estimator {
        EstimatorId::CellAipw if !case.bayesian() => {
            let builder = builder.estimator(EstimatorId::CellAipw);
            Ok(Run::new(builder, 17, move |case, result| {
                let got = level_value(result);
                assert!(
                    (got - level).abs() < 0.03,
                    "{}: joint cell level {got} vs closed form {level}",
                    case.label()
                );
            }))
        }
        EstimatorId::ResponseBayesian if case.bayesian() => {
            let tolerance = document["tolerance"]["posterior_mean"].as_f64().unwrap();
            let builder = builder.inference(InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(400).prior_scale(1_000.0),
            ));
            Ok(Run::new(builder, 9_121, move |case, result| {
                let got = level_value(result);
                assert!(
                    (got - level).abs() < tolerance,
                    "{}: joint level {got} vs closed form {level}",
                    case.label()
                );
            }))
        }
        _ => Err(case.no_design()),
    }
}
