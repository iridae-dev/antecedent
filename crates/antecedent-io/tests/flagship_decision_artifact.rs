//! The mixed decision artifact, consumed without the facade crate.
//!
//! The decision is the joint combination of a cluster margin, a temporal
//! effect, and a cost contrast under a declared cross-covariance. It is sealed
//! in the test from the same declaration the flagship workflow makes (a
//! weighted sum over three moment-only estimates under a named covariance), so
//! nothing here reads a committed file.
//!
//! Hand-derived truth for coefficients `(1, 1, -1)` and covariance `S`:
//! mean `= m0 + m1 - m2` and variance `= sum c_i c_j S_ij
//! = S00 + S11 + S22 + 2 (S01 - S02 - S12)`. The off-diagonal terms are not
//! zero, so the variance differs from the sum of the diagonal.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading,
};
use antecedent_core::ExecutionContext;
use antecedent_io::joint_law_propagation_artifact::{
    JointLawPropagationArtifactWire, PropagationRequestWire, float_bits,
};

/// Means of the margin, temporal effect and cost; coefficients are `(1, 1, -1)`.
const MEANS: [f64; 3] = [2.0, 1.0, 0.5];
/// Row-major covariance: variances `(4, 2.25, 1)` and correlations `0.3`, `-0.2`, `0.1`
/// of the standard deviations `(2, 1.5, 1)`, i.e. cross terms `0.9`, `-0.4`, `0.15`.
const COVARIANCE: [f64; 9] = [4.0, 0.9, -0.4, 0.9, 2.25, 0.15, -0.4, 0.15, 1.0];

fn moment(id: &str, evidence_id: &str) -> PropagationInput {
    PropagationInput {
        id: id.to_owned(),
        evidence_id: evidence_id.to_owned(),
        role: InputRole::Estimate,
        alignment: InputAlignment::MomentsOnly,
    }
}

fn sealed() -> JointLawPropagationArtifactWire {
    JointLawPropagationArtifactWire::seal(
        &PropagationRequest {
            operation: PropagationOperation::WeightedSum,
            inputs: vec![
                moment("margin", "cluster-trial"),
                moment("temporal_drift", "temporal-panel"),
                moment("bayesian_cost", "bayesian-cost"),
            ],
            dependence: PropagationDependence::Covariance { id: "flagship-cross".into() },
            reading: RequestedReading::Point,
        },
        PropagationRequestWire::LinearCombination {
            coefficients: float_bits(&[1.0, 1.0, -1.0]),
            means: float_bits(&MEANS),
            covariance: float_bits(&COVARIANCE),
        },
        &context(),
    )
    .expect("seal")
}

fn fixture() -> Vec<u8> {
    sealed().export().expect("export")
}

fn retained_identity() -> String {
    sealed().identity
}

fn context() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn floats(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|b| f64::from_bits(*b)).collect()
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

/// Positive: the in-process sealed bytes replay under the retained identity and report
/// the hand-derived mean and variance of the stored declaration.
#[test]
fn committed_decision_replays_to_the_hand_derived_moments() {
    let identity = retained_identity();
    let wire = JointLawPropagationArtifactWire::decode(&fixture()).unwrap();
    let consumed = wire.consume(Some(&identity), &context()).unwrap();
    assert_eq!(consumed.identity, identity);
    assert_eq!(consumed.route, "linear_moments");
    assert_eq!(wire.covariance_id.as_deref(), Some("flagship-cross"));
    let PropagationRequestWire::LinearCombination { coefficients, means, covariance } =
        &wire.request
    else {
        panic!("the decision is a linear combination");
    };
    let (c, m, s) = (floats(coefficients), floats(means), floats(covariance));
    assert_eq!(c, [1.0, 1.0, -1.0]);
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(s[i * 3 + j] != 0.0, "cross term {i}{j} is declared");
        assert_eq!(s[i * 3 + j].to_bits(), s[j * 3 + i].to_bits());
    }
    let expected_variance = s[0] + s[4] + s[8] + 2.0 * (s[1] - s[2] - s[5]);
    let diagonal = s[0] + s[4] + s[8];
    assert!(near(consumed.value("variance").unwrap(), expected_variance));
    assert!((consumed.value("variance").unwrap() - diagonal).abs() > 1e-9 * diagonal);
    assert!(near(consumed.value("mean").unwrap(), m[0] + m[1] - m[2]));
    // Hand values: mean 2 + 1 - 0.5 = 2.5; variance 7.25 + 2 (0.9 + 0.4 - 0.15) = 9.55.
    assert!(near(consumed.value("mean").unwrap(), 2.5));
    assert!(near(consumed.value("variance").unwrap(), 9.55));
    assert!(!consumed.is_envelope());
}

/// Negative: another retained identity or an edited byte refuses.
#[test]
fn a_different_identity_or_an_edited_byte_refuses() {
    let bytes = fixture();
    let wire = JointLawPropagationArtifactWire::decode(&bytes).unwrap();
    assert!(wire.consume(Some("not-the-retained-identity"), &context()).is_err());
    let mut edited = bytes;
    let last = edited.len() - 1;
    edited[last] ^= 0xff;
    let outcome = JointLawPropagationArtifactWire::decode(&edited)
        .and_then(|wire| wire.consume(Some(&retained_identity()), &context()));
    assert!(outcome.is_err());
}
