//! Bounded finite source-state, terminal-decision and ranking artifact bridge.
//! Historical numerical replay preserves source standing and issues no native authority.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::bridge::{check_declared_len, check_declared_size, serialization};
use crate::{detach_catch, value_err, value_err_code, with_reason_code};
use pyo3::prelude::*;

/// The saved-study kind `ExportedArtifact` writes for a rollout artifact
/// (`antecedent.design.RolloutResult`).
const FAMILY_KIND: &str = "rollout_state_v1";
/// The `kind` of the Python `ExportedArtifact` of the finite source law a rollout binds
/// (`antecedent.joint_distribution`).
const SOURCE_KIND: &str = "joint_distribution_v1";
/// The `kind` of the Python `ExportedArtifact` of the ranking a rollout binds
/// (`antecedent.design`).
const RANKING_KIND: &str = "design_ranking_v1";

fn invalid_rollout_request(error: serde_json::Error) -> PyErr {
    with_reason_code(
        value_err(format!("rollout.invalid_request: {error}")),
        antecedent::reason::reason_code!("invalid_argument"),
    )
}

fn check_binding_size(json: &str) -> PyResult<()> {
    check_declared_size(json, "rollout binding")
}

/// Bind and independently check the original finite source law and ranking.
#[pyfunction]
#[pyo3(signature=(source, ranking, binding_json, artifact_id, source_evidence=None))]
fn export_rollout(
    py: Python<'_>,
    source: &[u8],
    ranking: &[u8],
    binding_json: &str,
    artifact_id: &str,
    source_evidence: Option<&[u8]>,
) -> PyResult<(String, Vec<u8>)> {
    check_binding_size(binding_json)?;
    check_declared_len(source.len(), "rollout source")?;
    check_declared_len(ranking.len(), "rollout ranking")?;
    if source_evidence.is_some_and(|bytes| bytes.len() > crate::bridge::artifact_ceiling()) {
        return Err(with_reason_code(
            value_err(antecedent::reason::reason_details::rollout::SOURCE_EVIDENCE_MISMATCH),
            antecedent::reason::reason_code!("invalid_argument"),
        ));
    }
    let source_evidence = source_evidence.map(<[u8]>::to_vec);
    let binding: antecedent::design::rollout_artifact::RolloutExpectation =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(binding_json)?)
            .map_err(invalid_rollout_request)?;
    let source = crate::bridge::family_input_io(source, SOURCE_KIND).map_err(rollout_error)?;
    let ranking = crate::bridge::family_input_io(ranking, RANKING_KIND).map_err(rollout_error)?;
    let artifact_id = artifact_id.to_owned();
    detach_catch(py, move || {
        let artifact =
            antecedent::design::rollout_artifact::RolloutArtifact::new(source, ranking, binding)
                .map_err(rollout_error)?;
        let artifact = if let Some(bytes) = source_evidence {
            artifact.with_source_evidence(bytes).map_err(rollout_error)?
        } else {
            artifact
        };
        let bytes = artifact.to_bytes(&artifact_id).map_err(rollout_error)?;
        let container =
            crate::bridge::family_output(FAMILY_KIND, &serde_json::json!(artifact.digest), &bytes)?;
        Ok((rollout_json(&artifact)?, container))
    })
}

fn rollout_error(error: antecedent::io::IoError) -> PyErr {
    if let antecedent::io::IoError::Refused { code, message } = error {
        value_err_code(code, message)
    } else {
        serialization(error)
    }
}

fn rollout_json(
    artifact: &antecedent::design::rollout_artifact::RolloutArtifact,
) -> PyResult<String> {
    let ctx = crate::transport_common::execution_context(0, None, None);
    let chain = artifact.provenance_chain_within(&ctx).map_err(rollout_error)?;
    let mut lineage = Vec::with_capacity(chain.links().len());
    for link in chain.links() {
        let digest = chain
            .digest_of(&link.id)
            .map_err(|error| serialization(format!("validated link: {error:?}")))?;
        let mut parent_digests = Vec::with_capacity(link.parents.len());
        for id in &link.parents {
            parent_digests.push(
                chain
                    .digest_of(id)
                    .map_err(|error| serialization(format!("validated parent: {error:?}")))?,
            );
        }
        lineage.push(serde_json::json!({
            "id": link.id,
            "stage": link.stage.as_str(),
            "parents": link.parents,
            "digest": digest,
            "parent_digests": parent_digests,
        }));
    }
    serde_json::to_string(&serde_json::json!({
        "identity": artifact.digest,
        "expectation": artifact.binding,
        "source_evidence": {
            "source_verified":true,"verification_scope":"original finite source law and ranking replay; source standing retained",
            "resolved_source_digest":artifact.binding.source_digest,
            "unresolved_source_digests":antecedent::analysis::design_ranking::DesignRankingArtifactWire::from_bytes_within(&artifact.ranking_artifact, &ctx).map_err(serialization)?.source_digests.iter().filter(|digest| *digest != &artifact.binding.source_digest).collect::<Vec<_>>(),
            "source":artifact.binding.source,"state":artifact.binding.state,
            "original_diagnostics":artifact.diagnostic_evidence_within(&ctx).map_err(rollout_error)?.map(|evidence| evidence.summary()),
            "native_row_origin_verified":false,
            "lineage": lineage
        },
        "native_execution_authority": false,
    }))
    .map_err(serialization)
}

/// Replay source projection and ranking under independent full expected inputs.
#[pyfunction]
#[pyo3(signature = (artifact, expectation_json, retained_identity=None))]
fn consume_rollout(
    py: Python<'_>,
    artifact: &[u8],
    expectation_json: &str,
    retained_identity: Option<&str>,
) -> PyResult<String> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    check_binding_size(expectation_json)?;
    check_declared_len(artifact.len(), "rollout artifact")?;
    // The retained identity is of the container the caller holds: bind it there, then read the
    // rollout artifact the container wraps.
    if let Some(retained) = &retained {
        antecedent::io::bind_retained_artifact(artifact, retained).map_err(rollout_error)?;
    }
    let artifact = crate::bridge::family_input_io(artifact, FAMILY_KIND).map_err(rollout_error)?;
    let expected: antecedent::design::rollout_artifact::RolloutExpectation =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(invalid_rollout_request)?;
    detach_catch(py, move || {
        let ctx = crate::transport_common::execution_context(0, None, None);
        let artifact =
            antecedent::design::rollout_artifact::consume_within(&artifact, &expected, &ctx)
                .map_err(rollout_error)?;
        rollout_json(&artifact)
    })
}

/// Original ranking bytes after complete source-state/terminal replay.
#[pyfunction]
#[pyo3(signature = (artifact, expectation_json, retained_identity=None))]
fn rollout_ranking(
    artifact: &[u8],
    expectation_json: &str,
    retained_identity: Option<&str>,
) -> PyResult<Vec<u8>> {
    let retained = crate::retained_artifact_api::retained(retained_identity)?;
    check_binding_size(expectation_json)?;
    check_declared_len(artifact.len(), "rollout artifact")?;
    let expected: antecedent::design::rollout_artifact::RolloutExpectation =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expectation_json)?)
            .map_err(invalid_rollout_request)?;
    // The retained identity is of the container the caller holds: bind it there, then read the
    // rollout artifact the container wraps.
    if let Some(retained) = &retained {
        antecedent::io::bind_retained_artifact(artifact, retained).map_err(rollout_error)?;
    }
    let artifact = crate::bridge::family_input_io(artifact, FAMILY_KIND).map_err(rollout_error)?;
    let ctx = crate::transport_common::execution_context(0, None, None);
    let consumed = antecedent::design::rollout_artifact::consume_within(&artifact, &expected, &ctx)
        .map_err(rollout_error)?;
    // The ranking is handed on as the saved-study container its export wrote, under the ranking
    // identity the rollout binds.
    crate::bridge::family_output(
        RANKING_KIND,
        &serde_json::json!(consumed.binding.ranking_identity),
        &consumed.ranking_artifact,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(export_rollout, m)?)?;
    m.add_function(wrap_pyfunction!(rollout_ranking, m)?)?;
    m.add_function(wrap_pyfunction!(consume_rollout, m)?)
}
