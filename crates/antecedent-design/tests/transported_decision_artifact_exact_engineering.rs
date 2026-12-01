//! Engineering tests of the surface `transported_decision_artifact_exact.rs` covers. `transported_decision_artifact_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ScientificQuantity;
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, Lineage, ObservationId, SourceDeclaration, SourceKind, TransportIdentity,
};
use antecedent_core::{SemanticDigest, SupportStatus};
use antecedent_design::composition_boundary::{
    SupportPolicy, UnsupportedActionPolicy,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_transported_source::{
    TransportedDemand, TransportedResponse, evaluate_transported_decision,
};
use antecedent_design::transported_synthesis::{
    TransportedContribution, TransportedSynthesisMethod, synthesize_transported,
};

mod common;

fn rows(start: u32, end: u32) -> Vec<ObservationId> {
    (start..end).map(|i| ObservationId::from_key("registry", &i.to_le_bytes())).collect()
}

fn coordinate() -> ScientificQuantity {
    ScientificQuantity {
        population_id: "registry".into(),
        functional_id: "mean".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        ..common::quantity("effect")
    }
}

fn contract(coordinate: &ScientificQuantity) -> DecisionContract {
    let action = |id: &str, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![coordinate.clone()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "treat",
                UtilityExpr::difference(
                    UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(4.0)),
                    UtilityExpr::Const(3.5),
                ),
            ),
            action("wait", UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0))),
        ],
        utility_units: "utility".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "registry".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn policy() -> SupportPolicy {
    SupportPolicy {
        unsupported: UnsupportedActionPolicy::RequireAllActions,
        weakest_support: SupportStatus::Extrapolative,
    }
}

fn pooled_response(transport_variance: f64) -> TransportedResponse {
    let mut ledger = EvidenceLedger::new();
    let cohort = ledger
        .add_source(
            SourceDeclaration::new("registry cohort", SourceKind::ObservationSet)
                .with_observations(rows(0, 100)),
        )
        .unwrap();
    let carried = ledger
        .add_source(
            SourceDeclaration::new("trial claim", SourceKind::ExternalClaim)
                .with_observations(rows(1_000, 1_100))
                .with_lineage(Lineage::Original)
                .with_transport(TransportIdentity {
                    source_populations: vec!["trial_a".to_owned()],
                    target_population: "registry".to_owned(),
                    selection_diagram: SemanticDigest::from_bytes([1; 32]),
                    assumptions: vec!["outcome mechanism invariant".to_owned()],
                }),
        )
        .unwrap();
    let synthesis = synthesize_transported(
        &mut ledger,
        "pooled effect",
        &[
            TransportedContribution {
                source: cohort,
                estimate: 0.6,
                sampling_variance: 0.2,
                transport_variance: None,
            },
            TransportedContribution {
                source: carried,
                estimate: 1.4,
                sampling_variance: 0.1,
                transport_variance: Some(transport_variance),
            },
        ],
        &TransportedSynthesisMethod::Pool { sampling_covariance: None },
    )
    .unwrap();
    TransportedResponse::from_transported_synthesis(&synthesis, coordinate(), "synthesis").unwrap()
}

#[test]
fn the_choice_depends_on_counting_the_transport_variance() {
    // Without the 0.3 transport variance the claim weighs 10 and the pooled mean is 17/15,
    // whose treat value 4 * 17/15 - 3.5 = 31/30 is positive: treat is chosen instead.
    let contract = contract(&coordinate());
    let decide = |transport_variance: f64| {
        evaluate_transported_decision(
            &contract,
            &pooled_response(transport_variance),
            TransportedDemand::ExpectedUtility,
            &policy(),
        )
        .unwrap()
        .decision
        .outcomes[0]
            .expected_utility
    };
    assert!((decide(0.3) - (-1.0 / 30.0)).abs() < 1e-12);
    // Transport variance 1e-300 stands in for none (zero is refused): weights 5 and 10.
    assert!((decide(1e-300) - 31.0 / 30.0).abs() < 1e-9);
}
