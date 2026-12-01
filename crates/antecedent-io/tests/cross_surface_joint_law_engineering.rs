//! Engineering tests of the surface `cross_surface_joint_law.rs` covers. `cross_surface_joint_law.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::DistributionMeaningWire;
use antecedent_test_support::{conformance_dir, read_fixture_bytes};

fn fixture_dir() -> std::path::PathBuf {
    conformance_dir("cross_surface")
}

fn read_fixture(name: &str) -> Vec<u8> {
    read_fixture_bytes(
        &fixture_dir(),
        name,
        "run \
            `python python/tests/generate_cross_surface_fixtures.py` from the repo root",
    )
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

fn quantities(second: &str) -> Vec<ScientificQuantity> {
    ["x", second]
        .iter()
        .map(|name| ScientificQuantity {
            variable_id: (*name).into(),
            variable_name: (*name).into(),
            role: QuantityRole::Outcome,
            units: "units".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
        .collect()
}

fn identity(
    meaning: DistributionMeaningWire,
    alignment: DrawAlignment,
    second: &str,
) -> DistributionIdentity {
    DistributionIdentity::new(
        meaning,
        &quantities(second),
        alignment,
        DistributionProvenance {
            source_id: "enumerated-law".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "law-snapshot".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap()
}

fn expected_identity() -> DistributionIdentity {
    identity(DistributionMeaningWire::InterventionalPredictive, DrawAlignment::Joint, "y")
}

fn law(identity: DistributionIdentity) -> DistributionArtifact {
    DistributionArtifact::new(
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
        },
        vec![0.0, 0.0, 1.0, 2.0],
    )
    .unwrap()
}

fn assert_enumerated_truth(artifact: &DistributionArtifact) {
    assert!(near(artifact.mean(0).unwrap(), 0.5));
    assert!(near(artifact.mean(1).unwrap(), 1.0));
    assert!(near(artifact.covariance(0, 1).unwrap(), 0.5));
    assert!(near(artifact.joint_expectation(0, 1, |x, y| x * y).unwrap(), 1.0));
}

/// Negative: a changed semantic ID or a wrong distribution meaning refuses, and
/// independent marginals refuse the joint operations with the shared detail.
#[test]
fn changed_semantic_id_wrong_meaning_and_marginals_refuse() {
    let bytes = read_fixture("py_joint_law.bin");
    for changed in [
        identity(DistributionMeaningWire::InterventionalPredictive, DrawAlignment::Joint, "z"),
        identity(DistributionMeaningWire::Bootstrap, DrawAlignment::Joint, "y"),
        identity(DistributionMeaningWire::CausalFunctionalPosterior, DrawAlignment::Joint, "y"),
    ] {
        let error = DistributionArtifact::from_bytes(&bytes, &changed).unwrap_err();
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::aligned_joint_draws::IDENTITY_EXPECTED),
            "{error}"
        );
    }
    let marginals = law(identity(
        DistributionMeaningWire::InterventionalPredictive,
        DrawAlignment::IndependentMarginals,
        "y",
    ));
    let error = marginals.covariance(0, 1).unwrap_err();
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::aligned_joint_draws::MARGINALS_NOT_JOINT),
        "{error}"
    );
}

/// Artifact: both directions round-trip through the one bounded wire format; the
/// Rust-built bytes are written for Python and the Python-built bytes survive here.
#[test]
fn both_directions_round_trip_through_one_wire_format() {
    let python = read_fixture("py_joint_law.bin");
    let loaded = DistributionArtifact::from_bytes(&python, &expected_identity()).unwrap();
    let again = loaded.to_bytes("joint-law").unwrap();
    let reloaded = DistributionArtifact::from_bytes(&again, &expected_identity()).unwrap();
    assert_enumerated_truth(&reloaded);
    assert_eq!(reloaded.draws(), loaded.draws());
    // A flipped byte of the Python-built artifact is refused.
    let mut tampered = python;
    let last = tampered.len() - 1;
    tampered[last] ^= 0xff;
    assert!(DistributionArtifact::from_bytes(&tampered, &expected_identity()).is_err());
}

