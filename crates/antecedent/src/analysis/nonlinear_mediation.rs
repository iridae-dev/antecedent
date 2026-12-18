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

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "nonlinear-mediation";

/// The question of one estimate under the family's `tag`: the request's premises, configuration
/// and dataset, as its wire.
fn estimate_question(tag: &str, request: &NonlinearMediationRequestWire) -> [u8; 32] {
    let mut d = crate::analysis::supplied_identity::Declaration::new(tag);
    d.field("request", &crate::analysis::supplied_identity::Wire(request));
    d.finish()
}

/// A sealed or consumed nonlinear-mediation answer.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearMediation {
    artifact: NonlinearMediationArtifact,
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedNonlinearMediation {
    request: NonlinearMediationRequestWire,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedNonlinearMediation {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`NonlinearMediation::estimate_with`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<NonlinearMediation, NonlinearMediationArtifactError> {
        NonlinearMediation::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl NonlinearMediation {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: NonlinearMediationRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedNonlinearMediation, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            crate::planner::lowered::ProgramCell::NonlinearMediationEstimate,
            "NonlinearMediation::estimate_with",
            estimate_question("antecedent.estimate.nonlinear_mediation.v2", &request),
        )?;
        Ok(PreparedNonlinearMediation { request, family })
    }

    /// Estimate the natural effects on a declared request and seal them with their identity.
    ///
    /// # Errors
    /// Refusals `nonlinear_mediation.confounding`, `.treatment_induced_confounding`,
    /// `.cross_world_independence_not_declared`, `.interventional_effects_closed`, `.overlap`,
    /// `.integration_error`, `.rank_deficient` or an input-validation detail, and bounds
    /// exceeded; see [`NonlinearMediationArtifactError::refusal`].
    #[deprecated(since = "3.1.0", note = "use NonlinearMediation::estimate_with; removed in 4.0")]
    pub fn estimate(
        request: &NonlinearMediationRequestWire,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_ambient(
            crate::planner::lowered::ProgramCell::NonlinearMediationEstimate,
            "NonlinearMediation::estimate",
            estimate_question("antecedent.nonlinear_mediation.estimate.v2", request),
        )
        .map_err(|error| {
            NonlinearMediationArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        // `seal` computes under its own unbounded context; the scoped context carries the
        // program guard for anything it reaches through the calling thread's workflow context.
        let artifact = antecedent_core::numerical_admission::with_context(&scoped, || {
            NonlinearMediationArtifact::seal(request)
        })?;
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
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &NonlinearMediationRequestWire,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, NonlinearMediationArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => crate::analysis::supplied_terminal::enter_family(
                ctx,
                crate::planner::lowered::ProgramCell::NonlinearMediationEstimate,
                "NonlinearMediation::estimate_with",
                estimate_question("antecedent.estimate.nonlinear_mediation.v2", request),
            ),
        }
        .map_err(|error| {
            NonlinearMediationArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        let artifact = NonlinearMediationArtifact::seal_with(request, &scoped)?;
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
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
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
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self {
            artifact: NonlinearMediationArtifact::from_bytes_with(bytes, expected, data, ctx)?,
        })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, NonlinearMediationArtifactError> {
        let bytes = self.artifact.to_bytes(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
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
        let bytes = self.artifact.to_bytes_within(artifact_id, export_budget)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// Export the record without its dataset, bound to it by the digest `identity().data_id`.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn export_digest_bound(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, NonlinearMediationArtifactError> {
        let bytes = self.artifact.to_bytes_digest_bound(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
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

    /// What the measurement records say about the products of the nonlinear-mediation estimate
    /// unit; each interval of the estimate shares it.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::STRUCTURAL_NONLINEAR_MEDIATION_ESTIMATE,
        )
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

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(outcome: f64, nodes: u32) -> NonlinearMediationRequestWire {
        NonlinearMediationRequestWire {
            premises: MediationPremisesWire {
                unmeasured_treatment_outcome_confounding: false,
                unmeasured_treatment_mediator_confounding: false,
                unmeasured_mediator_outcome_confounding: false,
                treatment_induced_mediator_outcome_confounders: Vec::new(),
                cross_world_independence: true,
            },
            config: MediationConfigWire {
                estimand: "natural_effects".into(),
                outcome_degree: 2,
                quadrature_nodes: nodes,
                integration_tolerance: 0.01,
                min_arm_count: 5,
                max_support_violation: 0.1,
                bootstrap_replicates: 0,
                seed: 0,
            },
            data: MediationDataWire {
                treatment: vec![0.0, 1.0],
                mediator: vec![0.1, 0.2],
                outcome: vec![outcome, 1.0],
                covariate_names: Vec::new(),
                covariates: Vec::new(),
            },
        }
    }

    #[test]
    fn the_estimate_question_binds_the_request() {
        let tag = "antecedent.nonlinear_mediation.estimate.v2";
        let base = estimate_question(tag, &request(0.0, 8));
        assert_eq!(base, estimate_question(tag, &request(0.0, 8)));
        assert_ne!(base, estimate_question(tag, &request(0.5, 8)));
        assert_ne!(base, estimate_question(tag, &request(0.0, 9)));
    }
}
