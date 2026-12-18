//! `joint_law_propagation_v1` is a saved-study container around CBOR, so the reader bounds it
//! before it allocates: outer bytes before the container is opened, and every item and string right after the
//! typed decode, not only when the artifact is consumed.

use antecedent_contract::{
    InputAlignment, InputRole, PropagationDependence, PropagationInput, PropagationOperation,
    PropagationRequest, RequestedReading,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::joint_law_propagation_artifact::{
    JointLawPropagationArtifactError, JointLawPropagationArtifactWire, JointLawPropagationLimits,
    MAX_JOINT_LAW_PROPAGATION_SHARED_EVIDENCE, MAX_JOINT_LAW_PROPAGATION_TEXT_BYTES,
    PropagationRequestWire, float_bits,
};

/// The saved-study container an export writes around the wire's encoding, so an edited wire
/// reaches the bounds the reader applies to the family encoding.
fn to_cbor(wire: &JointLawPropagationArtifactWire) -> Result<Vec<u8>, antecedent_io_core::IoError> {
    antecedent_io_core::compiled_study::export_family_artifact(
        "joint_law_propagation",
        &[&wire.identity],
        antecedent_io_core::to_cbor(wire)?,
    )
}

fn sealed() -> JointLawPropagationArtifactWire {
    let input = |id: &str| PropagationInput {
        id: id.to_owned(),
        evidence_id: "snapshot_1".to_owned(),
        role: InputRole::Estimate,
        alignment: InputAlignment::MomentsOnly,
    };
    JointLawPropagationArtifactWire::seal(
        &PropagationRequest {
            operation: PropagationOperation::Contrast,
            inputs: vec![input("effect_a"), input("effect_b")],
            dependence: PropagationDependence::Covariance { id: "cov_ab".into() },
            reading: RequestedReading::Point,
        },
        PropagationRequestWire::LinearCombination {
            coefficients: float_bits(&[1.0, -1.0]),
            means: float_bits(&[5.0, 2.0]),
            covariance: float_bits(&[4.0, 3.0, 3.0, 9.0]),
        },
        &ExecutionContext::for_tests(11),
    )
    .expect("seal")
}

#[test]
fn an_oversized_artifact_is_refused_before_it_is_parsed() {
    let bytes = vec![0xff_u8; 4096];
    assert_eq!(
        JointLawPropagationArtifactWire::decode_within(
            &bytes,
            &JointLawPropagationLimits { max_bytes: 1024, ..JointLawPropagationLimits::default() }
        )
        .expect_err("too large"),
        JointLawPropagationArtifactError::LimitsExceeded("artifact bytes")
    );
}

#[test]
fn a_long_string_is_refused_at_decode_not_only_at_consume() {
    let wire = sealed();
    let ok = to_cbor(&wire).expect("encodes");
    JointLawPropagationArtifactWire::decode(&ok).expect("the sealed artifact decodes");

    let mut long_label = wire.clone();
    long_label.label = "x".repeat(MAX_JOINT_LAW_PROPAGATION_TEXT_BYTES + 1);
    let bytes = to_cbor(&long_label).expect("encodes");
    assert_eq!(
        JointLawPropagationArtifactWire::decode(&bytes).expect_err("label too long"),
        JointLawPropagationArtifactError::LimitsExceeded("text")
    );

    let mut long_input = wire;
    long_input.inputs[0].input_id = "y".repeat(MAX_JOINT_LAW_PROPAGATION_TEXT_BYTES + 1);
    let bytes = to_cbor(&long_input).expect("encodes");
    assert_eq!(
        JointLawPropagationArtifactWire::decode(&bytes).expect_err("input id too long"),
        JointLawPropagationArtifactError::LimitsExceeded("text")
    );
}

#[test]
fn shared_evidence_is_bounded() {
    let mut wire = sealed();
    wire.shared_evidence = vec!["e".to_owned(); MAX_JOINT_LAW_PROPAGATION_SHARED_EVIDENCE + 1];
    let bytes = to_cbor(&wire).expect("encodes");
    assert_eq!(
        JointLawPropagationArtifactWire::decode(&bytes).expect_err("too many"),
        JointLawPropagationArtifactError::LimitsExceeded("shared evidence")
    );
}

#[test]
fn caller_limits_refuse_what_the_defaults_admit() {
    let wire = sealed();
    let ok = to_cbor(&wire).expect("encodes");
    let defaults = JointLawPropagationLimits::default();
    JointLawPropagationArtifactWire::decode_within(&ok, &defaults).expect("default bounds");
    let ctx = ExecutionContext::for_tests(11);
    wire.consume_within(None, &ctx, &defaults).expect("default consume");

    let tight_bytes = JointLawPropagationLimits { max_bytes: ok.len() - 1, ..defaults };
    assert_eq!(
        JointLawPropagationArtifactWire::decode_within(&ok, &tight_bytes).expect_err("bytes"),
        JointLawPropagationArtifactError::LimitsExceeded("artifact bytes")
    );
    let one_input = JointLawPropagationLimits { max_inputs: 1, ..defaults };
    assert_eq!(
        JointLawPropagationArtifactWire::decode_within(&ok, &one_input).expect_err("inputs"),
        JointLawPropagationArtifactError::LimitsExceeded("inputs")
    );
    assert!(wire.consume_within(None, &ctx, &one_input).is_err());
    assert!(wire.export_within(&one_input).is_err());
    let short_text = JointLawPropagationLimits { max_text_bytes: 1, ..defaults };
    assert_eq!(
        JointLawPropagationArtifactWire::decode_within(&ok, &short_text).expect_err("text"),
        JointLawPropagationArtifactError::LimitsExceeded("text")
    );
}
