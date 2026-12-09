//! Original diagnostic evidence shared with native decision/inverse artifacts.
use antecedent_contract::ResponseCoordinateLabels;
use antecedent_core::{ExecutionContext, reason_code};
pub use antecedent_design::source_evidence::{
    MAX_SOURCE_EVIDENCE_BYTES, SourceEvidence, SourceEvidenceError,
};
use std::sync::Arc;

use crate::analysis::supplied_terminal::{enter_family, rendered_question};
use crate::planner::lowered::ProgramCell;
use crate::support::DeferredPublications;

/// A read-only receipt issued only after actual original checked estimation and full comparison.
/// It restores no executable state, provider authority or calibration support.
#[derive(Clone, Debug)]
pub struct SourceResolution {
    source_digest: String,
    dependencies: Vec<Arc<str>>,
}
impl SourceResolution {
    /// Execute the supplied original checked preparation and compare the complete producing artifact.
    /// # Errors
    /// Unsupported source dependencies, original estimation/encoding refusal, or changed scientific evidence.
    pub fn execute(
        evidence: &SourceEvidence,
        prepared: &crate::PreparedStudy,
        ctx: &ExecutionContext,
    ) -> Result<Self, SourceEvidenceError> {
        let (_, publication) = enter_family(
            ctx,
            ProgramCell::SourceEvidenceResolution,
            "antecedent.source_evidence.SourceEvidence.resolve_with",
            rendered_question("antecedent.source_evidence_resolution.v1", &[evidence]),
        )
        .map_err(|refusal| SourceEvidenceError { code: refusal.code(), detail: refusal.detail })?;
        let refuse =
            |detail| SourceEvidenceError { code: reason_code!("invalid_argument"), detail };
        if !evidence.is_native_source() {
            return Err(refuse(
                antecedent_core::reason_details::source_evidence::RESOLUTION_SCOPE_UNSUPPORTED,
            ));
        }
        // The retained response operation, and the identification criterion the consumer
        // cannot evaluate from the bytes alone: both are resolved here by re-running the
        // original estimation and comparing the whole producing artifact, identification
        // product included.
        if evidence.unresolved().iter().any(|dependency| {
            !matches!(
                dependency.as_ref(),
                "dependencies.checked_response_grid_operation"
                    | "dependencies.identification_estimand_criterion"
            )
        }) {
            return Err(refuse(
                antecedent_core::reason_details::source_evidence::RESOLUTION_SCOPE_UNSUPPORTED,
            ));
        }
        let super::builder::DataInput::Tabular(data) = &prepared.study().data else {
            return Err(refuse(
                antecedent_core::reason_details::source_evidence::RESOLUTION_SCOPE_UNSUPPORTED,
            ));
        };
        // The historical child calculation is for comparison only. It cannot
        // earn live evidence, even when the source does compare successfully.
        let (result, _) = DeferredPublications::capture(|| prepared.estimate(data, ctx));
        let result = result.map_err(|_| {
            refuse(antecedent_core::reason_details::source_evidence::SOURCE_EXECUTION_FAILED)
        })?;
        let first = evidence.coordinates().first().ok_or_else(|| {
            refuse(antecedent_core::reason_details::source_evidence::COORDINATES_UNAVAILABLE)
        })?;
        let labels = ResponseCoordinateLabels {
            outcome_units: &first.units,
            population_id: &first.population_id,
            transform_id: &first.transform_id,
        };
        let bytes = prepared
            .encode_contracted_result_with_quantity_labels(
                &result,
                evidence.artifact_id(),
                ctx,
                Some(&labels),
            )
            .map_err(|_| {
                refuse(antecedent_core::reason_details::source_evidence::SOURCE_ENCODING_FAILED)
            })?;
        evidence.require_same_source(&SourceEvidence::from_result_within(&bytes, ctx)?)?;
        publication.finish_without_product(Ok(Self {
            source_digest: evidence.summary()["source_artifact_digest"]
                .as_str()
                .ok_or_else(|| {
                    refuse(
                        antecedent_core::reason_details::source_evidence::INVALID_SOURCE_ARTIFACT,
                    )
                })?
                .to_owned(),
            dependencies: evidence.unresolved().to_vec(),
        }))
    }
    /// Exact independently compared original source artifact digest.
    #[must_use]
    pub fn source_artifact_digest(&self) -> &str {
        &self.source_digest
    }
    /// Only the original checked-operation dependencies resolved by execution.
    #[must_use]
    pub fn resolved_dependencies(&self) -> &[Arc<str>] {
        &self.dependencies
    }
}
