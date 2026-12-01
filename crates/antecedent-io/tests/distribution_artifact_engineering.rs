//! Engineering tests of the surface `distribution_artifact.rs` covers. `distribution_artifact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;

fn expected_identity() -> DistributionIdentity {
    let quantities = ["x", "y"].map(|name| ScientificQuantity {
        variable_id: format!("schema:{name}"),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: "dimensionless".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    });
    DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "study".into(),
            provider_id: "provider".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap()
}

fn enumerated_metadata(identity: DistributionIdentity) -> DistributionMetadata {
    DistributionMetadata {
        version: 1,
        identity,
        axes: ["draw".into(), "quantity".into()],
        shape: [2, 2],
        weights: None,
        supported: None,
        calibration: DistributionCalibration::Exact,
        trust: DistributionTrust::Unverified,
        legacy_posterior: None,
        legacy_bindings: None,
    }
}

const ENUMERATED_DRAWS: [f64; 4] = [0.0, 0.0, 1.0, 2.0];

#[test]
fn independent_marginals_cannot_supply_covariance() {
    let mut identity = expected_identity();
    identity.alignment = DrawAlignment::IndependentMarginals;
    let marginals =
        DistributionArtifact::new(enumerated_metadata(identity), ENUMERATED_DRAWS.to_vec())
            .unwrap();
    for error in [
        marginals.covariance(0, 1).unwrap_err(),
        marginals.joint_expectation(0, 1, |x, y| x * y).unwrap_err(),
    ] {
        match error {
            antecedent_io::error::IoError::Refused { code, message } => {
                assert_eq!(code, "joint_law_required");
                assert!(
                    message.starts_with("aligned_joint_draws.marginals_not_joint:"),
                    "{message}"
                );
            }
            other => panic!("unexpected error {other:?}"),
        }
    }
    // Per-coordinate means remain available; only the dependence is refused.
    assert!((marginals.mean(0).unwrap() - 0.5).abs() < 1e-12);
}

#[test]
fn resealed_axes_alignment_and_meaning_changes_are_refused() {
    let expected = expected_identity();
    let reseal = |metadata: DistributionMetadata| {
        DistributionArtifact::new(metadata, ENUMERATED_DRAWS.to_vec())
            .unwrap()
            .to_bytes("joint-fixture")
            .unwrap()
    };
    let refused = |bytes: &[u8]| {
        DistributionArtifact::from_bytes(bytes, &expected).unwrap_err().reason_code()
    };
    // Control: the unchanged artifact is accepted.
    DistributionArtifact::from_bytes(&reseal(enumerated_metadata(expected.clone())), &expected)
        .unwrap();

    // Swapped physical axes cannot even be sealed by a conforming producer.
    let mut swapped_axes = enumerated_metadata(expected.clone());
    swapped_axes.axes = ["quantity".into(), "draw".into()];
    assert!(DistributionArtifact::new(swapped_axes, ENUMERATED_DRAWS.to_vec()).is_err());

    // Quantity (column) order of the axis pair changed and resealed.
    let mut reordered = expected.clone();
    reordered.quantities.reverse();
    assert_eq!(
        refused(&reseal(enumerated_metadata(reordered))),
        Some("quantity_semantics_mismatch")
    );

    // Draw alignment weakened from joint to independent marginals.
    let mut marginals = expected.clone();
    marginals.alignment = DrawAlignment::IndependentMarginals;
    assert_eq!(
        refused(&reseal(enumerated_metadata(marginals))),
        Some("quantity_semantics_mismatch")
    );

    // Quantity meaning changed in the semantic tag.
    for meaning in [
        DistributionMeaningWire::Bootstrap,
        DistributionMeaningWire::CausalFunctionalPosterior,
        DistributionMeaningWire::PosteriorPredictive,
    ] {
        let mut changed = expected.clone();
        changed.semantic = meaning;
        assert_eq!(
            refused(&reseal(enumerated_metadata(changed))),
            Some("quantity_semantics_mismatch"),
            "{meaning:?}"
        );
    }

    // Quantity meaning changed in a coordinate's functional.
    let mut functional = expected.clone();
    functional.quantities[1].functional_id = "mean".into();
    assert_eq!(
        refused(&reseal(enumerated_metadata(functional))),
        Some("quantity_semantics_mismatch")
    );

    // Snapshot changed.
    let mut snapshot = expected.clone();
    snapshot.snapshot_id = "other-snapshot".into();
    assert_eq!(
        refused(&reseal(enumerated_metadata(snapshot))),
        Some("quantity_semantics_mismatch")
    );
}
