//! Nonlinear continuous-mediator mediation: natural direct, indirect and total effects of a
//! binary treatment through a continuous mediator with a nonlinear outcome model, with a
//! portable, independently consumable artifact.
//!
//! Only the natural-effects estimand is open. It needs cross-world independence and sequential
//! ignorability (no unmeasured treatment-outcome, treatment-mediator or mediator-outcome
//! confounding and no treatment-induced mediator-outcome confounder); a declared violation
//! refuses (`effect_not_identified` / `cross_world_not_identified`). The interventional
//! (randomized-draw) effects are not supported:
//! `nonlinear_mediation.interventional_effects_not_supported`.
//!
//! The integral over the cross-world mediator law is a deterministic Gauss-Hermite rule; the
//! estimate is evaluated at `n` and `2n` nodes and the disagreement is the reported integration
//! error. Bootstrap standard errors use a fixed seed and replicate ids. Calibration is
//! **`not_measured`**: no coverage claim and no public interval; the point estimates and the
//! diagnostics are the claim.
//!
//! [`NonlinearMediation::estimate`] runs and seals the estimate; [`NonlinearMediation::consume`]
//! re-estimates from the artifact's embedded dataset and, given a retained
//! [`NonlinearMediationIdentity`], refuses a resealed change.
//!
//! The estimator has no row ceiling. [`NonlinearMediation::estimate_with`] and
//! [`NonlinearMediation::consume_with`] run under an [`ExecutionContext`] memory budget and
//! cancellation; [`NonlinearMediation::export_within`] embeds the dataset only inside an export
//! byte budget, and [`NonlinearMediation::export_digest_bound`] exports the record bound to the
//! dataset by its digest, which [`NonlinearMediation::consume_with`] then needs the caller to
//! supply.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::nonlinear_mediation::{
    NONLINEAR_MEDIATION_CALIBRATION, NONLINEAR_MEDIATION_INTERVAL_STATUS,
    NONLINEAR_MEDIATION_MAX_DEGREE, NONLINEAR_MEDIATION_MAX_NODES, NonlinearMediationConfig,
    NonlinearMediationEstimand, NonlinearMediationEstimate, NonlinearMediationPremises,
};
pub use antecedent_io::nonlinear_mediation_artifact::{
    MediationBootstrapWire, MediationConfigWire, MediationDataWire, MediationMediatorWire,
    MediationModelSpecs, MediationOverlapWire, MediationPremiseRecord, MediationPremisesWire,
    MediationResultWire, NONLINEAR_MEDIATION_ARTIFACT_VERSION, NonlinearMediationArtifact,
    NonlinearMediationArtifactError, NonlinearMediationIdentity, NonlinearMediationMeta,
    NonlinearMediationRequestWire,
};

use antecedent_core::ExecutionContext;

use crate::error::CausalError;

/// A sealed or consumed nonlinear-mediation answer.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearMediation {
    artifact: NonlinearMediationArtifact,
}

impl NonlinearMediation {
    /// Estimate the natural effects on a declared request and seal them with their identity.
    ///
    /// # Errors
    /// Refusals `nonlinear_mediation.confounding`, `.treatment_induced_confounding`,
    /// `.cross_world_independence_not_declared`, `.interventional_effects_closed`, `.overlap`,
    /// `.integration_error`, `.rank_deficient` or an input-validation detail, and bounds
    /// exceeded; see [`NonlinearMediationArtifactError::refusal`].
    pub fn estimate(
        request: &NonlinearMediationRequestWire,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        let publication = crate::analysis::supplied_terminal::enter_family_unscoped(
            crate::planner::lowered::ProgramCell::NonlinearMediationEstimate,
            "NonlinearMediation::estimate",
            crate::analysis::supplied_terminal::rendered_question(
                "antecedent.nonlinear_mediation.estimate.v1",
                &[request],
            ),
        )
        .map_err(|error| {
            NonlinearMediationArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        let artifact = NonlinearMediationArtifact::seal(request)?;
        #[cfg(feature = "evidence-trace")]
        if artifact.estimate().total_interval.is_some() {
            publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
            return Ok(Self { artifact });
        }
        publication.returned();
        Ok(Self { artifact })
    }

    /// Estimate under the computation budget of `ctx`: its hard memory limit bounds the planned
    /// working set and a cancelled context stops the run. No row ceiling applies.
    ///
    /// # Errors
    /// The refusals of [`Self::estimate`], `nonlinear_mediation.memory_budget_exceeded` and
    /// `nonlinear_mediation.cancelled`.
    pub fn estimate_with(
        request: &NonlinearMediationRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        let (_, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::NonlinearMediationEstimate,
            "NonlinearMediation::estimate_with",
            crate::analysis::supplied_terminal::rendered_question(
                "antecedent.estimate.nonlinear_mediation.v1",
                &[request],
            ),
        )
        .map_err(|error| {
            NonlinearMediationArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        let artifact = NonlinearMediationArtifact::seal_with(request, ctx)?;
        #[cfg(feature = "evidence-trace")]
        if artifact.estimate().total_interval.is_some() {
            publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);
            return Ok(Self { artifact });
        }
        publication.returned();
        Ok(Self { artifact })
    }

    /// Consume an exported artifact by re-estimating from its embedded dataset, premises and
    /// configuration under the stored seed.
    ///
    /// `expected` is an identity the consumer retained independently.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, or a stored record that does
    /// not replay.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&NonlinearMediationIdentity>,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        Ok(Self { artifact: NonlinearMediationArtifact::from_bytes(bytes, expected)? })
    }

    /// Consume within the replay budget of `ctx`. A digest-bound artifact
    /// ([`Self::export_digest_bound`]) takes the dataset to re-estimate on in `data`, which must
    /// match the stored digest; an artifact that embeds its dataset takes `None`.
    ///
    /// # Errors
    /// The refusals of [`Self::consume`], `nonlinear_mediation.data_required`,
    /// `IdentityMismatch` (`data`), `nonlinear_mediation.memory_budget_exceeded` and
    /// `nonlinear_mediation.cancelled`.
    pub fn consume_with(
        bytes: &[u8],
        expected: Option<&NonlinearMediationIdentity>,
        data: Option<&MediationDataWire>,
        ctx: &ExecutionContext,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        Ok(Self {
            artifact: NonlinearMediationArtifact::from_bytes_with(bytes, expected, data, ctx)?,
        })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, NonlinearMediationArtifactError> {
        self.artifact.to_bytes(artifact_id)
    }

    /// Export, embedding the dataset, within `export_budget` bytes. A refusal
    /// (`nonlinear_mediation.export_budget_exceeded`) leaves the estimate available.
    ///
    /// # Errors
    /// An empty id or `nonlinear_mediation.export_budget_exceeded`.
    pub fn export_within(
        &self,
        artifact_id: &str,
        export_budget: usize,
    ) -> Result<Vec<u8>, NonlinearMediationArtifactError> {
        self.artifact.to_bytes_within(artifact_id, export_budget)
    }

    /// Export the record without its dataset, bound to it by the digest `identity().data_id`.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn export_digest_bound(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, NonlinearMediationArtifactError> {
        self.artifact.to_bytes_digest_bound(artifact_id)
    }

    /// The core estimate.
    #[must_use]
    pub fn result(&self) -> &NonlinearMediationEstimate {
        self.artifact.estimate()
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &NonlinearMediationIdentity {
        self.artifact.identity()
    }

    /// The self-describing report record.
    #[must_use]
    pub fn report(&self) -> &NonlinearMediationMeta {
        self.artifact.meta()
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &NonlinearMediationArtifact {
        &self.artifact
    }
}

impl From<NonlinearMediationArtifactError> for CausalError {
    fn from(error: NonlinearMediationArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, text)) => CausalError::Compile {
                message: format!("{}{code}: {detail}: {text}", crate::error::REASON_PREFIX),
            },
            None => match error {
                NonlinearMediationArtifactError::LimitsExceeded(_) => {
                    CausalError::Compile { message: error.to_string() }
                }
                other => {
                    CausalError::Serialization(antecedent_io::IoError::Convert(other.to_string()))
                }
            },
        }
    }
}
