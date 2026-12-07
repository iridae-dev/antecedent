//! Finite joint observation.
//!
//! Two participants, one fully observed and one with behaviour only, give posterior weights
//! 4/11 and 7/11 and projected behaviour probabilities 0.5 and 0.7.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::finite_joint_observation::{
    Projection, Request, Row, Variable, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};

const LEVEL: f64 = 0.95;

fn returned() -> Vec<f64> {
    let quantity = ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "behavior".into(),
        variable_name: "Behavior".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    });
    let variable = |id: &str| Variable {
        id: id.into(),
        role: "outcome".into(),
        levels: vec!["0".into(), "1".into()],
    };
    let row = |key: &str, values: Vec<Option<u16>>| Row {
        population: "target".into(),
        namespace: "people".into(),
        key: key.into(),
        values,
    };
    let request = Request {
        populations: vec!["target".into()],
        target_population: "target".into(),
        iid_assumption: "iid participants".into(),
        missingness_assumption: "the observed masks are ignorable".into(),
        transport_assumption: None,
        variables: vec![variable("reference"), variable("behavior")],
        rows: vec![row("a", vec![Some(1), Some(1)]), row("b", vec![None, Some(1)])],
        hypotheses: vec![vec![vec![0.4, 0.1, 0.1, 0.4]], vec![vec![0.1, 0.2, 0.2, 0.5]]],
        prior: vec![0.5, 0.5],
        projections: vec![Projection { variable: 1, level: 1, quantity }],
        measurement: None,
    };
    let law = evaluate(&request, &ExecutionContext::for_tests(0)).unwrap().law;
    let mut values = law.metadata().weights.clone().unwrap();
    values.extend_from_slice(law.draws());
    values
}

#[doc = "antecedent-measurement-group 2692 once"]
#[doc = "antecedent-measurement-assay capability:structural.finite_joint_observation_decision finite_joint_observation.1 cov.finite_joint_observation_decision.not_applicable.bayesian.none.l95.partial_observations_match_the_hand_weights.v2_validation_not_applicable.hand_enumerated_weights"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn partial_observations_match_the_hand_weights() {
    let test = "partial_observations_match_the_hand_weights";
    let unit = "structural.finite_joint_observation_decision";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "partially_observed_pair", interval: "none" },
        LEVEL,
    )
    .labelled("hand_enumerated_weights")
    .measures("capability", unit)
    .for_product("finite_joint_observation.1");
    let construction = Construction {
        query: "FiniteJointObservationDecision".into(),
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
        row_count: 2,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(1, |_| returned()) {
        let expected = [4.0 / 11.0, 7.0 / 11.0, 0.5, 0.7];
        let matched = returned.len() == expected.len()
            && returned.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
        assert!(matched, "hand_enumerated_weights: {returned:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_1e-12_of_the_hand_enumerated_weights");
}
