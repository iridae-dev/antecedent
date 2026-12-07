//! The joint participant and finite joint decision receipts refuse hostile input and changed bytes.
//!
//! Each test feeds an entry one crafted input, asserts the typed refusal detail the entry's
//! contract names, and feeds the control that differs only in the offending value.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::{
    finite_joint_observation as finite, joint_participant_inference as joint,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn contract(variable: &str) -> DecisionContract {
    let input = quantity(variable);
    DecisionContract {
        actions: vec![
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![input.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.5)),
            },
            DecisionAction {
                id: "act".into(),
                kind: ActionKind::External,
                inputs: vec![input],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "probability".into(),
        criterion: DecisionCriterion::ThresholdProbability { threshold: 0.6 },
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::Maximin,
    }
}

fn joint_request(second_key: &str) -> joint::Request {
    let field = |id: &str| joint::Field {
        id: id.into(),
        role: "outcome".into(),
        kind: "categorical".into(),
        levels: vec!["0".into(), "1".into()],
        units: None,
    };
    let source = |id: &str, key: &str| joint::Source {
        id: id.into(),
        family: "behavioural_log".into(),
        namespace: "people".into(),
        fields: vec![0],
        rows: vec![joint::SourceRow {
            key: key.into(),
            group: None,
            values: vec![Some(joint::Observed::Level(1))],
        }],
    };
    let point = |p: f64| joint::ParameterPoint {
        parameters: vec![],
        cells: vec![1.0 - p, p],
        gaussians: vec![],
    };
    joint::Request {
        target_population: "target".into(),
        iid_assumption: "independent participants".into(),
        missingness_assumption: "the design fixes the recorded fields".into(),
        composition: "independent_sources".into(),
        disjoint_assumption: None,
        parameters: vec![],
        fields: vec![field("behavior")],
        sources: vec![source("first", "a"), source("second", second_key)],
        support: vec![point(0.4), point(0.8)],
        prior: vec![0.5, 0.5],
        hierarchy: None,
        projections: vec![joint::Projection::Level {
            field: 0,
            level: 1,
            quantity: ScientificQuantityWire::from(&quantity("behavior")),
        }],
    }
}

#[test]
fn joint_participant_produce_refuses_independent_pooling_of_a_shared_participant() {
    let ctx = ExecutionContext::for_tests(0);
    let refused = joint::DecisionReceipt::produce(joint_request("a"), contract("behavior"), &ctx)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::joint_participant::INDEPENDENT_POOLING
    );
    let (_, result, _, composition) =
        joint::DecisionReceipt::produce(joint_request("b"), contract("behavior"), &ctx)
            .expect("disjoint sources pool independently");
    assert_eq!(composition.participants, 2);
    assert!(result.actions.len() == 2);
}

#[test]
fn joint_participant_receipt_refuses_changed_bytes_and_a_foreign_identity() {
    let ctx = ExecutionContext::for_tests(0);
    let (receipt, _, _, _) =
        joint::DecisionReceipt::produce(joint_request("b"), contract("behavior"), &ctx).unwrap();
    let bytes = receipt.to_bytes().unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    assert!(joint::DecisionReceipt::consume_expecting(&bytes, &retained, &ctx).is_ok());
    let mismatch = antecedent_core::reason_details::joint_participant::RECEIPT_MISMATCH;
    let mut changed = bytes.clone();
    changed.push(0);
    assert_eq!(
        joint::DecisionReceipt::consume_expecting(&changed, &retained, &ctx)
            .map(|_| ())
            .unwrap_err()
            .detail,
        mismatch
    );
    let foreign = RetainedArtifactIdentity::of_bytes(b"another artifact");
    assert_eq!(
        joint::DecisionReceipt::consume_expecting(&bytes, &foreign, &ctx)
            .map(|_| ())
            .unwrap_err()
            .detail,
        mismatch
    );
    assert_eq!(
        joint::DecisionReceipt::consume_expecting(&bytes[..bytes.len() / 2], &retained, &ctx)
            .map(|_| ())
            .unwrap_err()
            .detail,
        mismatch
    );
    let refusal =
        joint::DecisionReceipt::consume_expecting(&bytes, &foreign, &ctx).map(|_| ()).unwrap_err();
    assert!(
        antecedent_core::reason_details::codes_of(refusal.detail)
            .is_some_and(|codes| codes.contains(&refusal.code))
    );
}

#[test]
fn joint_participant_evaluate_refuses_a_cancelled_context() {
    let ctx = ExecutionContext::for_tests(0);
    assert!(joint::evaluate(&joint_request("b"), &ctx).is_ok());
    ctx.cancellation.cancel();
    let refused = joint::evaluate(&joint_request("b"), &ctx).map(|_| ()).unwrap_err();
    assert_eq!(refused.detail, antecedent_core::reason_details::joint_participant::CANCELLED);
}

fn finite_request(second_key: &str) -> finite::Request {
    let variable = |id: &str| finite::Variable {
        id: id.into(),
        role: "outcome".into(),
        levels: vec!["0".into(), "1".into()],
    };
    let row = |key: &str| finite::Row {
        population: "target".into(),
        namespace: "people".into(),
        key: key.into(),
        values: vec![Some(1)],
    };
    finite::Request {
        populations: vec!["target".into()],
        target_population: "target".into(),
        iid_assumption: "iid participants".into(),
        missingness_assumption: "the observed masks are ignorable".into(),
        transport_assumption: None,
        variables: vec![variable("behavior")],
        rows: vec![row("a"), row(second_key)],
        hypotheses: vec![vec![vec![0.6, 0.4]], vec![vec![0.2, 0.8]]],
        prior: vec![0.5, 0.5],
        projections: vec![finite::Projection {
            variable: 0,
            level: 1,
            quantity: ScientificQuantityWire::from(&quantity("behavior")),
        }],
        measurement: None,
    }
}

#[test]
fn finite_joint_produce_refuses_a_duplicate_participant() {
    let ctx = ExecutionContext::for_tests(0);
    let refused = finite::DecisionReceipt::produce(finite_request("a"), contract("behavior"), &ctx)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::finite_joint_observation::DUPLICATE_PARTICIPANT
    );
    assert!(
        finite::DecisionReceipt::produce(finite_request("b"), contract("behavior"), &ctx).is_ok()
    );
}

#[test]
fn finite_joint_receipt_refuses_changed_bytes_and_a_foreign_identity() {
    let ctx = ExecutionContext::for_tests(0);
    let (receipt, _, _) =
        finite::DecisionReceipt::produce(finite_request("b"), contract("behavior"), &ctx).unwrap();
    let bytes = receipt.to_bytes().unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    assert!(finite::DecisionReceipt::consume_expecting(&bytes, &retained, None, &ctx).is_ok());
    let mismatch = antecedent_core::reason_details::finite_joint_observation::RECEIPT_MISMATCH;
    let mut changed = bytes.clone();
    changed.push(0);
    assert_eq!(
        finite::DecisionReceipt::consume_expecting(&changed, &retained, None, &ctx)
            .map(|_| ())
            .unwrap_err()
            .detail,
        mismatch
    );
    let foreign = RetainedArtifactIdentity::of_bytes(b"another artifact");
    assert_eq!(
        finite::DecisionReceipt::consume_expecting(&bytes, &foreign, None, &ctx)
            .map(|_| ())
            .unwrap_err()
            .detail,
        mismatch
    );
    assert_eq!(
        finite::DecisionReceipt::consume_expecting(
            &bytes[..bytes.len() / 2],
            &retained,
            None,
            &ctx
        )
        .map(|_| ())
        .unwrap_err()
        .detail,
        mismatch
    );
    let refusal = finite::DecisionReceipt::consume_expecting(&bytes, &foreign, None, &ctx)
        .map(|_| ())
        .unwrap_err();
    assert!(
        antecedent_core::reason_details::codes_of(refusal.detail)
            .is_some_and(|codes| codes.contains(&refusal.code))
    );
}

#[test]
fn projection_mismatch_carries_its_registered_code() {
    let ctx = ExecutionContext::for_tests(0);
    let mut request = joint_request("b");
    request.projections = vec![joint::Projection::Level {
        field: 0,
        level: 1,
        quantity: ScientificQuantityWire::from(&quantity("another_variable")),
    }];
    let refused = joint::evaluate(&request, &ctx).map(|_| ()).unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::joint_participant::PROJECTION_MISMATCH
    );
    assert!(
        antecedent_core::reason_details::codes_of(refused.detail)
            .is_some_and(|codes| codes.contains(&refused.code))
    );
    assert_eq!(refused.code, antecedent_core::reason_code!("quantity_semantics_mismatch"));
    let mut request = finite_request("b");
    request.projections[0].quantity = ScientificQuantityWire::from(&quantity("another_variable"));
    let refused = finite::evaluate(&request, &ctx).map(|_| ()).unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::finite_joint_observation::PROJECTION_MISMATCH
    );
    assert_eq!(refused.code, antecedent_core::reason_code!("quantity_semantics_mismatch"));
}
