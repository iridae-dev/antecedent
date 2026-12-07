//! Joint participant inference.
//!
//! One participant seen by a survey and a behaviour log contributes one joint term, so the
//! posterior weights are 0.4 and 0.6 and the projected state probabilities 0.5 and 0.75.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::joint_participant_inference::{
    Field, Observed, ParameterPoint, Projection, Request, Source, SourceRow, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn returned() -> Vec<f64> {
    let quantity = ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "state".into(),
        variable_name: "State".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    });
    let sd = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let point = |p: f64| ParameterPoint {
        parameters: vec![],
        cells: vec![1.0 - p, p],
        gaussians: vec![vec![[0.0, sd], [1.0, sd]]],
    };
    let field = |id: &str, kind: &str, levels: Vec<String>, units: Option<String>| Field {
        id: id.into(),
        role: "outcome".into(),
        kind: kind.into(),
        levels,
        units,
    };
    let source = |id: &str, family: &str, fields: Vec<usize>, value: Observed| Source {
        id: id.into(),
        family: family.into(),
        namespace: "people".into(),
        fields,
        rows: vec![SourceRow { key: "p".into(), group: None, values: vec![Some(value)] }],
    };
    let request = Request {
        target_population: "target".into(),
        iid_assumption: "independent participants".into(),
        missingness_assumption: "the collection design fixes the recorded fields".into(),
        composition: "joint_participants".into(),
        disjoint_assumption: None,
        parameters: vec![],
        fields: vec![
            field("state", "categorical", vec!["0".into(), "1".into()], None),
            field("score", "gaussian", vec![], Some("points".into())),
        ],
        sources: vec![
            source("survey", "measurement_survey", vec![1], Observed::Measure(0.0)),
            source("log", "behavioural_log", vec![0], Observed::Level(1)),
        ],
        support: vec![point(0.5), point(0.75)],
        prior: vec![0.5, 0.5],
        hierarchy: None,
        projections: vec![Projection::Level { field: 0, level: 1, quantity }],
    };
    let law = evaluate(&request, &ExecutionContext::for_tests(0)).unwrap().law;
    let mut values = law.metadata().weights.clone().unwrap();
    values.extend_from_slice(law.draws());
    values
}

#[doc = "antecedent-measurement-group 2691 once"]
#[doc = "antecedent-measurement-assay capability:structural.joint_participant_inference_decision joint_participant_inference.1 cov.joint_participant_inference_decision.not_applicable.bayesian.none.l95.shared_participant_posterior_matches_the_hand_weights.v2_validation_not_applicable.shared_participant_weights"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn shared_participant_posterior_matches_the_hand_weights() {
    let test = "shared_participant_posterior_matches_the_hand_weights";
    let unit = "structural.joint_participant_inference_decision";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "shared_participant_survey_and_log", interval: "none" },
        LEVEL,
    )
    .labelled("shared_participant_weights")
    .measures("capability", unit)
    .for_product("joint_participant_inference.1");
    let construction = Construction {
        query: "JointParticipantInferenceDecision".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "exact_finite_summation_v1".into(),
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
    for returned in map_replicates(1, |_| returned()) {
        let expected = [0.4, 0.6, 0.5, 0.75];
        let matched = returned.len() == expected.len()
            && returned.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
        assert!(matched, "shared_participant_weights: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-12_of_the_shared_participant_weights");
}
