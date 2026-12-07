//! Finite joint observation posterior derived by hand.
//!
//! Hypothesis 1 has joint law (reference, behaviour) = (0.4, 0.1, 0.1, 0.4) and hypothesis 2 has
//! (0.1, 0.2, 0.2, 0.5), each with prior 1/2. Participant a is fully observed as (1, 1) and b has
//! behaviour 1 only. The term of a is 0.4 under hypothesis 1 and 0.5 under hypothesis 2, and the
//! term of b is 0.1 + 0.4 = 0.5 and 0.2 + 0.5 = 0.7. The products 0.2 and 0.35 give weights
//! 4/11 and 7/11, and the projected behaviour probabilities are 0.5 and 0.7.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::finite_joint_observation::{
    Projection, Request, Row, Variable, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn variable(id: &str) -> Variable {
    Variable { id: id.into(), role: "outcome".into(), levels: vec!["0".into(), "1".into()] }
}

fn row(key: &str, values: Vec<Option<u16>>) -> Row {
    Row { population: "target".into(), namespace: "people".into(), key: key.into(), values }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn partially_observed_participants_match_the_hand_enumeration() {
    antecedent::evidence_unit!("capability", "structural.finite_joint_observation_decision");
    let quantity = ScientificQuantity {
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
        projections: vec![Projection {
            variable: 1,
            level: 1,
            quantity: ScientificQuantityWire::from(&quantity),
        }],
        measurement: None,
    };
    let got = evaluate(&request, &ExecutionContext::for_tests(0)).unwrap();
    let weights = got.law.metadata().weights.as_ref().unwrap();
    assert!((weights[0] - 4.0 / 11.0).abs() < 1e-12 && (weights[1] - 7.0 / 11.0).abs() < 1e-12);
    assert!((got.law.draws()[0] - 0.5).abs() < 1e-12 && (got.law.draws()[1] - 0.7).abs() < 1e-12);
}
