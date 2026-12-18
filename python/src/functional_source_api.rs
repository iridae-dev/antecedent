//! Original finite-law functional proof binding; historical replay issues no authority.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::design::decision_artifact::contract_from_json_refusal_within;
use pyo3::prelude::*;

/// Retain the original law and full functional request for independent original-engine replay.
#[pyfunction]
fn export_law_functional_source(
    contract_json: &str,
    action_id: &str,
    functional_json: &str,
    input: &crate::composition_api::PyDecisionInput,
) -> PyResult<(String, Vec<u8>)> {
    crate::catch_ffi(|| {
        crate::bridge::check_declared_size(contract_json, "functional source contract")?;
        let functional = crate::composition_api::parsed_functional(functional_json)?;
        let contract = contract_from_json_refusal_within(
            contract_json,
            &crate::transport_common::execution_context(0, None, None),
        )
        .map_err(|cause| crate::value_err_code(cause.code, cause.detail))?;
        let antecedent::design::composition_boundary::InputSource::JointLaw(source) =
            input.inner().source()
        else {
            return Err(crate::with_reason_code(
                crate::value_err(
                    antecedent::reason::reason_details::functional_source::ORIGINAL_LAW_REQUIRED,
                ),
                antecedent::reason::reason_code!("route_not_supported"),
            ));
        };
        let mut artifact = antecedent::design::functional_source::LawFunctionalArtifact::produce(
            source.clone(),
            contract,
            action_id,
            functional,
        )
        .map_err(functional_source_error)?;
        if let Some(claim) = &input.source_claim {
            artifact = artifact
                .with_source_evidence(
                    &crate::source_evidence_api::PySourceEvidence::from_claim(claim)?.inner,
                )
                .map_err(functional_source_error)?;
        }
        Ok((
            artifact.summary().map_err(functional_source_error)?.to_string(),
            artifact.export().map_err(functional_source_error)?,
        ))
    })
}
fn functional_source_error(error: antecedent::io::IoError) -> PyErr {
    if let antecedent::io::IoError::Refused { code, message } = error {
        crate::value_err_code(code, message)
    } else {
        crate::serialization_err(error.to_string())
    }
}
/// Recompute the original finite-law functional from retained rows, semantics and request.
#[pyfunction]
#[pyo3(signature = (bytes, expected_identity=None))]
fn consume_law_functional_source(
    bytes: &[u8],
    expected_identity: Option<&str>,
) -> PyResult<String> {
    crate::catch_ffi(|| {
        // The identity a summary reports is the digest of the saved-study container the export
        // writes, so that is the one a retained identity is held to once the family's own
        // admission and replay have run; its own check reads only the encoding inside.
        let artifact =
            antecedent::design::functional_source::LawFunctionalArtifact::consume_expected(
                bytes, None,
            )
            .map_err(functional_source_error)?;
        if expected_identity
            .is_some_and(|id| id != antecedent::identity::blake3_hex(bytes).as_str())
        {
            return Err(functional_source_error(antecedent::io::IoError::Refused {
                code: antecedent::reason::reason_code!("invalid_argument"),
                message: antecedent::reason::reason_details::functional_source::EXPECTED_IDENTITY_MISMATCH
                    .into(),
            }));
        }
        artifact.summary().map(|value| value.to_string()).map_err(functional_source_error)
    })
}

/// Explicit actual producer replay validates retained original rows without importing authority.
#[pyfunction]
fn resolve_law_functional_source(
    bytes: &[u8],
    actual: &crate::program_claims_api::PyNativeResponseClaim,
) -> PyResult<String> {
    crate::catch_ffi(|| {
        use antecedent::analysis::native_claims::NativeDecisionSource;
        use antecedent::design::decision_contract::{SourceRepresentation, SourceRequirement};
        let artifact = antecedent::design::functional_source::LawFunctionalArtifact::consume(bytes)
            .map_err(functional_source_error)?;
        let expected = artifact.source_evidence().ok_or_else(|| {
            crate::with_reason_code(
                crate::value_err(
                    antecedent::reason::reason_details::functional_source::NATIVE_SOURCE_UNAVAILABLE,
                ),
                antecedent::reason::reason_code!("invalid_argument"),
            )
        })?;
        let fresh = crate::source_evidence_api::PySourceEvidence::from_claim(actual)?;
        expected.require_same_source(&fresh.inner).map_err(|_| {
            crate::with_reason_code(
                crate::value_err(
                    antecedent::reason::reason_details::functional_source::SOURCE_MISMATCH,
                ),
                antecedent::reason::reason_code!("invalid_argument"),
            )
        })?;
        let original = actual
            .claim
            .decision_source_in(
                &SourceRequirement {
                    any_of: vec![SourceRepresentation::JointDraws],
                    sampled_needs_error_receipt: false,
                },
                &crate::execution_api::context(0),
            )
            .map_err(|cause| crate::value_err_code(cause.code, cause.detail))?;
        let NativeDecisionSource::JointLaw(law) = original.source else {
            return Err(crate::with_reason_code(
                crate::value_err(
                    antecedent::reason::reason_details::functional_source::NATIVE_SOURCE_UNAVAILABLE,
                ),
                antecedent::reason::reason_code!("invalid_argument"),
            ));
        };
        // The issued law carries its producer's method provenance, as the law the claim handed
        // the exporter did (`joint_artifact_for`), so the two serialize alike for the same source.
        let law = law.with_method_provenance(actual.authority.result.method_records());
        if artifact
            .original_law()
            .to_bytes("native-law-source-check")
            .map_err(functional_source_error)?
            != law.to_bytes("native-law-source-check").map_err(functional_source_error)?
        {
            return Err(crate::with_reason_code(
                crate::value_err(
                    antecedent::reason::reason_details::functional_source::SOURCE_MISMATCH,
                ),
                antecedent::reason::reason_code!("invalid_argument"),
            ));
        }
        let mut report = artifact.summary().map_err(functional_source_error)?;
        report["native_row_origin_verified"] = serde_json::json!(true);
        report["source_resolution"] = serde_json::json!({"kind":"actual_original_native_law_comparison","native_authority_issued":false,"calibration_support_issued":false});
        Ok(report.to_string())
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(export_law_functional_source, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_law_functional_source, m)?)?;
    m.add_function(wrap_pyfunction!(consume_law_functional_source, m)?)
}
