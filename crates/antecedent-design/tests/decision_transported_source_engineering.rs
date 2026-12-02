//! Engineering tests of the surface `decision_transported_source.rs` covers. `decision_transported_source.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#![allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "dyadic oracles; one scenario per test"
)]

use antecedent_contract::ScientificQuantity;
use antecedent_core::SupportStatus;
use antecedent_design::composition_boundary::{SupportPolicy, UnsupportedActionPolicy};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_transported_source::{
    TransportDeclaration, TransportedResponse, TransportedRoute,
};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;

mod common;

fn effect(population: &str) -> ScientificQuantity {
    ScientificQuantity {
        population_id: population.into(),
        functional_id: "mean".into(),
        regime_id: "contrast:do(t=1)-do(t=0)".into(),
        ..common::quantity("effect")
    }
}

fn declaration() -> TransportDeclaration {
    TransportDeclaration {
        route: TransportedRoute::Declared,
        source_identity: "transport-1".into(),
        source_populations: vec!["trial".into()],
        target_population: "clinic_b".into(),
        transport_identities: vec!["diagram-1".into()],
        assumptions: vec!["selection acts on age only".into()],
        support: SupportStatus::Extrapolative,
        uncalibrated_standard_error: Some(0.3),
        provider_id: "transport-provider".into(),
        snapshot_id: "snapshot-1".into(),
        causal_contract_id: "contract-1".into(),
    }
}

fn accepting() -> SupportPolicy {
    SupportPolicy {
        unsupported: UnsupportedActionPolicy::RequireAllActions,
        weakest_support: SupportStatus::Extrapolative,
    }
}

fn outcome(arm: &str) -> ScientificQuantity {
    ScientificQuantity {
        population_id: "clinic_b".into(),
        regime_id: format!("do({arm})"),
        functional_id: "outcome".into(),
        ..common::quantity("y")
    }
}

fn transported_law(
    calibration: DistributionCalibration,
    trust: DistributionTrust,
) -> DistributionArtifact {
    let columns = [outcome("a"), outcome("b")];
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "transported-law".into(),
            provider_id: "transport-provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot-1".into(),
            causal_contract_id: "contract-1".into(),
        },
    )
    .unwrap();
    // rows: (a, b) = (1,1), (1,1), (0,1), (0,0)
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 2],
            weights: None,
            supported: None,
            calibration,
            trust,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    )
    .unwrap()
}

fn law_contract() -> DecisionContract {
    let action = |id: &str, arm: &str| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![outcome(arm)],
        utility: UtilityExpr::Input(0),
    };
    DecisionContract {
        actions: vec![action("a", "a"), action("b", "b")],
        utility_units: "units".into(),
        criterion: DecisionCriterion::ThresholdProbability { threshold: 1.0 },
        constraints: vec![],
        target_population: "clinic_b".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `finalize` and `TransportReceipt::canonical_identity`: source populations, transport
/// identities and assumptions are sets. Reordering or repeating an entry keeps the receipt
/// identity; dropping one changes it.
#[test]
fn identity_site_receipt_lists_are_sets() {
    let identity = |declaration: &TransportDeclaration| {
        TransportedResponse::declared_point(vec![effect("clinic_b")], vec![2.0], declaration)
            .unwrap()
            .receipt()
            .canonical_identity()
    };
    let mut listed = declaration();
    listed.source_populations = vec!["trial".into(), "registry".into()];
    listed.assumptions = vec!["selection acts on age only".into(), "no interference".into()];
    let base = identity(&listed);
    let mut reordered = listed.clone();
    reordered.source_populations.reverse();
    reordered.assumptions.reverse();
    assert_eq!(base, identity(&reordered));
    let mut repeated = listed.clone();
    repeated.transport_identities.push("diagram-1".into());
    repeated.assumptions.push("no interference".into());
    assert_eq!(base, identity(&repeated));
    let mut dropped = listed;
    dropped.assumptions.pop();
    assert_ne!(base, identity(&dropped));
}

/// `TransportedResponse::merge_points` (identity v2): the merged source identity does not
/// depend on the order the members are passed, and binds each member's values, so the same
/// members carrying different means do not share it.
#[test]
fn identity_site_merged_points_bind_member_values() {
    let member = |regime: &str, value: f64| {
        TransportedResponse::declared_point(
            vec![ScientificQuantity { regime_id: regime.into(), ..effect("clinic_b") }],
            vec![value],
            &declaration(),
        )
        .unwrap()
    };
    let merged = |members: &[TransportedResponse]| {
        TransportedResponse::merge_points(members).unwrap().receipt().source_identity.clone()
    };
    let (first, second) = (member("r1", 2.0), member("r2", 1.0));
    let base = merged(&[first.clone(), second.clone()]);
    assert_eq!(base, merged(&[second.clone(), first.clone()]));
    assert_ne!(base, merged(&[first, member("r2", 1.5)]));
    assert_ne!(base, merged(&[member("r1", -0.0), second]));
}
