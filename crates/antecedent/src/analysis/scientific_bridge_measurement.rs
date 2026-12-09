//! Checked measurement-prevalence producer for the ordinary scientific bridge.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::bridge::BridgeSource;
use antecedent_contract::claim::{ClaimDomains, ClaimEnvelope, ClaimKind, DomainStatus};
use antecedent_contract::quantity::QuantityRole;
use antecedent_contract::reasoning::{ReasoningView, SlotAvailability};
use antecedent_core::identity::{CanonicalWriter, ContractIdentities, SemanticDigest};
use antecedent_core::measurement_model::{MeasurementModel, MeasurementRoute};
use antecedent_estimate::measurement_transport::PopulationErrorStructure;
use antecedent_io::{RetainedArtifactIdentity, bind_retained_artifact};
use std::sync::Arc;

use super::measurement_model::{MeasurementAnalysisBinding, consume_measurement_model_artifact};
use super::scientific_bridge::{PreparedScientificBridge, ScientificBridgeResult};
use super::transported_measurement::transport_measurement_in;

/// Recompute a retained measurement correction and its transport before bridging it.
/// The result is a point and an uncalibrated propagated spread, never a law.
/// Its ordinary bridge export does not retain this producer evidence: callers must
/// keep and replay the measurement, transport declaration, and retained identity.
///
/// # Errors
/// Any byte, transport, model, target, functional, uncertainty, or bridge mismatch.
#[deprecated(since = "3.1.0", note = "use derive_measurement_bridge_expecting_in; removed in 4.0")]
#[allow(
    clippy::too_many_arguments,
    reason = "Every argument is an independently retained or expected identity that the caller must supply separately."
)]
pub fn derive_measurement_bridge_expecting(
    bridge: &PreparedScientificBridge,
    measurement_bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected_model: &str,
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
    expected_transport: &str,
) -> Result<ScientificBridgeResult, String> {
    derive_measurement_bridge_expecting_in(
        bridge,
        measurement_bytes,
        retained,
        expected_model,
        models,
        structure,
        binding,
        expected_transport,
        &crate::analysis::supplied_terminal::ambient_context(),
    )
}

/// [`derive_measurement_bridge_expecting`] under the execution context `ctx`: its artifact byte
/// ceiling, work limits, cancellation and seed.
///
/// # Errors
/// As [`derive_measurement_bridge_expecting`].
#[allow(
    clippy::too_many_arguments,
    reason = "Every argument is an independently retained or expected identity that the caller must supply separately."
)]
pub fn derive_measurement_bridge_expecting_in(
    bridge: &PreparedScientificBridge,
    measurement_bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected_model: &str,
    models: &[MeasurementModel],
    structure: Option<&PopulationErrorStructure>,
    binding: &MeasurementAnalysisBinding,
    expected_transport: &str,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ScientificBridgeResult, String> {
    if measurement_bytes.len() > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx)
    {
        return Err("measurement bridge artifact exceeds bounds".into());
    }
    bind_retained_artifact(measurement_bytes, retained).map_err(|e| e.to_string())?;
    let measurement = consume_measurement_model_artifact(measurement_bytes, expected_model)
        .map_err(|e| e.to_string())?;
    measurement
        .check_use(
            binding,
            antecedent_contract::measurement::MeasurementOperation::LatentPrevalence,
        )
        .map_err(|e| e.to_string())?;
    let transported = transport_measurement_in(
        models,
        structure,
        binding,
        ctx,
    )
    .map_err(|e| e.to_string())?;
    if transported.receipt().identity.to_hex() != expected_transport
        || transported.model().identities().model.to_hex() != expected_model
        || measurement.model().identities().model.to_hex() != expected_model
    {
        return Err("measurement bridge transport/model identity differs".into());
    }
    let result = measurement.record().ok_or("measurement artifact has no result")?;
    let replayed = measurement.replayed().ok_or("measurement artifact has no replay")?;
    if result.route != MeasurementRoute::BinaryMisclassification
        || result.functional_id != "latent_prevalence"
        || replayed.functional_id != "latent_prevalence"
        || result.standard_error.is_none()
    {
        return Err("measurement bridge requires replayable prevalence with standard error".into());
    }
    let q = &bridge.contract().source.quantity;
    if q.variable_id != binding.construct_id
        || q.population_id != binding.population_id
        || q.regime_id != binding.regime_id
        || q.role != QuantityRole::Outcome
        || q.units != "probability"
        || q.functional_id != "mean"
        || q.horizon != 0
        || !q.conditioning.is_empty()
        || q.transform_id != "identity"
        || binding.arm_id.is_some()
    {
        return Err("measurement bridge source coordinate differs from corrected prevalence".into());
    }
    let digest = |tag: &str| {
        SemanticDigest::from_bytes(
            CanonicalWriter::new(tag)
                .text(&retained.to_hex())
                .text(expected_model)
                .text(expected_transport)
                .text(&result.data_identity.to_hex())
                .finish(),
        )
    };
    let identities = ContractIdentities::new(
        digest("measurement_bridge.target"),
        digest("measurement_bridge.identification"),
        None,
        None,
        digest("measurement_bridge.inference"),
        digest("measurement_bridge.observation"),
        result.data_identity,
    );
    let evidence: Vec<Arc<str>> = vec![
        Arc::from(retained.to_hex()),
        Arc::from(expected_model),
        Arc::from(expected_transport),
    ];
    let claim = ClaimEnvelope::new(
        digest("measurement_bridge.claim"),
        identities,
        ClaimKind::Point,
        Some(replayed.point),
        Some(Arc::from("probability")),
        ReasoningView::new(
            SlotAvailability::unavailable("measurement_bridge"),
            SlotAvailability::unavailable("measurement_bridge"),
            SlotAvailability::unavailable("measurement_bridge"),
            SlotAvailability::unavailable("measurement_bridge"),
        ),
        ClaimDomains::new(DomainStatus::Unknown, DomainStatus::Unknown, DomainStatus::Evaluated),
        None,
        evidence,
    );
    bridge
        .derive_with_standard_error(
            &BridgeSource { claim: &claim, quantity: q },
            Some(replayed.variance.sqrt()),
        )
        .map_err(|e| e.to_string())
}
