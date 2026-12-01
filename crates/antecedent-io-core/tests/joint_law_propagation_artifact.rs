//! `joint_law_propagation_v1`: sealed composition of uncertain quantities.
//!
//! Hand-derived oracles. Contrast: `Var(X - Y) = 4 + 9 - 2 * 3 = 7`.
//! Mixture: weights `(0.25, 0.75)`, means `(0, 4)`, variances `(1, 4)` give
//! mean `3` and variance `0.25 + 3 + (0.25 * 9 + 0.75 * 1) = 6.25`. Finite
//! joint law `(0,0) 0.1, (0,2) 0.4, (1,0) 0.3, (1,2) 0.2`: `E[XY] = 0.4`,
//! `E[min(X, Y)] = 0.2`. Bernoulli marginals `p = 0.3`, `q = 0.6`:
//! `E[XY]` lies in `[0, 0.3]`, `P(X + Y <= 0)` in `[0.1, 0.4]`.

use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::joint_law_propagation_artifact::{
    JointLawPropagationArtifactWire, PropagationRequestWire, float_bits,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn summary(id: &str, evidence: &str) -> PropagationInput {
    PropagationInput {
        id: id.to_owned(),
        evidence_id: evidence.to_owned(),
        role: InputRole::Estimate,
        alignment: InputAlignment::MomentsOnly,
    }
}

fn declared(
    operation: PropagationOperation,
    inputs: Vec<PropagationInput>,
    dependence: PropagationDependence,
    reading: RequestedReading,
) -> PropagationRequest {
    PropagationRequest { operation, inputs, dependence, reading }
}

fn value(wire: &JointLawPropagationArtifactWire, name: &str) -> f64 {
    wire.result.value(name).expect("named value")
}

fn contrast() -> JointLawPropagationArtifactWire {
    JointLawPropagationArtifactWire::seal(
        &declared(
            PropagationOperation::Contrast,
            vec![summary("effect_a", "snapshot_1"), summary("effect_b", "snapshot_1")],
            PropagationDependence::Covariance { id: "cov_ab".into() },
            RequestedReading::Point,
        ),
        PropagationRequestWire::LinearCombination {
            coefficients: float_bits(&[1.0, -1.0]),
            means: float_bits(&[5.0, 2.0]),
            covariance: float_bits(&[4.0, 3.0, 3.0, 9.0]),
        },
        &ctx(),
    )
    .expect("seal")
}

#[test]
fn a_covariance_aware_contrast_replays_to_the_closed_form() {
    let wire = contrast();
    assert_eq!(wire.route, "linear_moments");
    assert_eq!(wire.label, "point_only");
    assert_eq!(wire.covariance_id.as_deref(), Some("cov_ab"));
    assert_eq!(wire.shared_evidence, vec!["snapshot_1".to_owned()]);
    assert!((value(&wire, "mean") - 3.0).abs() < 1e-15);
    assert!((value(&wire, "variance") - 7.0).abs() < 1e-12);
    let bytes = wire.export().expect("export");
    let decoded = JointLawPropagationArtifactWire::decode(&bytes).expect("decode");
    let consumed = decoded.consume(Some(&wire.identity), &ctx()).expect("consume");
    assert_eq!(consumed.identity, wire.identity);
    assert_eq!(consumed.value("variance"), Some(7.0));
    assert!(!consumed.is_envelope());
}

