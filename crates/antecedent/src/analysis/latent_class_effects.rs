//! Latent-class (finite mixture) regime effects: class-specific effects, class weights, the
//! mixture-average effect and the per-unit posterior class responsibilities, with a portable,
//! independently consumable artifact.
//!
//! The number of classes `K` (2 to 4) is declared, never selected. Classes are reported in a
//! canonical order (ascending class effect, then intercept, then weight) and the artifact keeps
//! the mapping to the raw EM components, so label switching cannot change the reported result.
//! Identification rests on a declared within-class conditional randomization and the
//! Gaussian-linear class model; the fit refuses without the randomization declaration and
//! refuses weak or degenerate classes (`latent_class.weak_class`,
//! `latent_class.degenerate_class`).
//!
//! Standard errors are a seeded, label-aligned bootstrap with **`not_measured`** calibration: no
//! coverage or interval claim is made.
//!
//! [`LatentClassEffects::fit`] fits and seals; [`LatentClassEffects::consume`] refits from the
//! artifact's embedded dataset under the stored seed and configuration and checks the canonical
//! output bit for bit, refusing a resealed change when given a retained
//! [`LatentClassIdentity`].
//!
//! The fit has no row ceiling. [`LatentClassEffects::fit_with`] and
//! [`LatentClassEffects::consume_with`] run under an [`ExecutionContext`] memory budget and
//! cancellation; [`LatentClassEffects::export_within`] embeds the dataset only inside an export
//! byte budget, and [`LatentClassEffects::export_digest_bound`] exports the record bound to the
//! dataset by its digest, which [`LatentClassEffects::consume_with`] then needs the caller to
//! supply.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::latent_class_effects::{
    LATENT_CLASS_CAVEAT, LATENT_CLASS_INFERENCE_CLAIM, LATENT_CLASS_MAX_CLASSES, LatentClassConfig,
    LatentClassResult, PremiseStatus,
};
pub use antecedent_io::latent_class_artifact::{
    LATENT_CLASS_ARTIFACT_VERSION, LatentClassArtifact, LatentClassArtifactError,
    LatentClassBootstrapWire, LatentClassConfigWire, LatentClassDataWire, LatentClassIdentity,
    LatentClassLikelihoodWire, LatentClassMeta, LatentClassPremiseRecord, LatentClassReportWire,
    LatentClassRequestWire, LatentClassWire, ResponsibilitiesSummaryWire,
};

use antecedent_core::ExecutionContext;

use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::error::CausalError;
use crate::planner::lowered::ProgramCell;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "latent-class-effects";

/// A sealed or consumed latent-class answer.
#[derive(Clone, Debug, PartialEq)]
pub struct LatentClassEffects {
    artifact: LatentClassArtifact,
}

/// The identity of one latent-class fit: the whole request, configuration and data.
fn fit_question(request: &LatentClassRequestWire) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.estimate.latent_class_effects.v2");
    d.field("request", &Wire(request));
    d.finish()
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedLatentClassEffects {
    request: LatentClassRequestWire,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedLatentClassEffects {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`LatentClassEffects::fit_with`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<LatentClassEffects, LatentClassArtifactError> {
        LatentClassEffects::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl LatentClassEffects {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: LatentClassRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedLatentClassEffects, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            ProgramCell::LatentClassEffects,
            "LatentClassEffects::fit_with",
            fit_question(&request),
        )?;
        Ok(PreparedLatentClassEffects { request, family })
    }

    /// Fit the mixture on a declared request and seal the answer with its identity.
    ///
    /// # Errors
    /// Refusals `latent_class.randomization_not_declared`, `.weak_class`, `.degenerate_class`,
    /// `.not_converged`, `.likelihood_not_monotone`, `.treatment_constant`,
    /// `.design_support_too_small` or an input-validation detail, and bounds exceeded; see
    /// [`LatentClassArtifactError::refusal`].
    #[deprecated(since = "3.1.0", note = "use LatentClassEffects::fit_with; removed in 4.0")]
    pub fn fit(request: &LatentClassRequestWire) -> Result<Self, LatentClassArtifactError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_ambient(
            ProgramCell::LatentClassEffects,
            "LatentClassEffects::fit",
            fit_question(request),
        )
        .map_err(|error| {
            LatentClassArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            LatentClassArtifact::seal(request).map(|artifact| Self { artifact })
        }))
    }

    /// Fit under the computation budget of `ctx`: its hard memory limit bounds the planned
    /// working set and a cancelled context stops the run. No row ceiling applies.
    ///
    /// # Errors
    /// The refusals of [`Self::fit`], `latent_class.memory_budget_exceeded` and
    /// `latent_class.cancelled`.
    pub fn fit_with(
        request: &LatentClassRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, LatentClassArtifactError> {
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &LatentClassRequestWire,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, LatentClassArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => enter_family(
                ctx,
                ProgramCell::LatentClassEffects,
                "LatentClassEffects::fit_with",
                fit_question(request),
            ),
        }
        .map_err(|error| {
            LatentClassArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(
            LatentClassArtifact::seal_with(request, &scoped).map(|artifact| Self { artifact }),
        )
    }

    /// Consume an exported artifact by refitting under the stored seed and configuration.
    ///
    /// `expected` is an identity the consumer retained independently.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, or a canonical record that does
    /// not replay bit for bit.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&LatentClassIdentity>,
    ) -> Result<Self, LatentClassArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self { artifact: LatentClassArtifact::from_bytes(bytes, expected)? })
    }

    /// Consume within the replay budget of `ctx`. A digest-bound artifact
    /// ([`Self::export_digest_bound`]) takes the dataset to refit on in `data`, which must match
    /// the stored digest; an artifact that embeds its dataset takes `None`.
    ///
    /// # Errors
    /// The refusals of [`Self::consume`], `latent_class.data_required`, `IdentityMismatch`
    /// (`data`), `latent_class.memory_budget_exceeded` and `latent_class.cancelled`.
    pub fn consume_with(
        bytes: &[u8],
        expected: Option<&LatentClassIdentity>,
        data: Option<&LatentClassDataWire>,
        ctx: &ExecutionContext,
    ) -> Result<Self, LatentClassArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self { artifact: LatentClassArtifact::from_bytes_with(bytes, expected, data, ctx)? })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, LatentClassArtifactError> {
        let bytes = self.artifact.to_bytes(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// Export, embedding the dataset, within `export_budget` bytes. A refusal
    /// (`latent_class.export_budget_exceeded`) leaves the fit available.
    ///
    /// # Errors
    /// An empty id or `latent_class.export_budget_exceeded`.
    pub fn export_within(
        &self,
        artifact_id: &str,
        export_budget: usize,
    ) -> Result<Vec<u8>, LatentClassArtifactError> {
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
    ) -> Result<Vec<u8>, LatentClassArtifactError> {
        let bytes = self.artifact.to_bytes_digest_bound(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// The core result, with the full responsibilities matrix.
    #[must_use]
    pub fn result(&self) -> &LatentClassResult {
        self.artifact.result()
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &LatentClassIdentity {
        self.artifact.identity()
    }

    /// The report: the record plus the full responsibilities.
    #[must_use]
    pub fn report(&self) -> LatentClassReportWire {
        self.artifact.report()
    }

    /// What the measurement records say about the products of the latent-class effects unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DESIGN_BASED_LATENT_CLASS_EFFECTS,
        )
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &LatentClassArtifact {
        &self.artifact
    }
}

impl From<LatentClassArtifactError> for CausalError {
    fn from(error: LatentClassArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, text)) => CausalError::Compile {
                message: format!("{}{code}: {detail}: {text}", crate::error::REASON_PREFIX),
            },
            None => match error {
                LatentClassArtifactError::LimitsExceeded(_) => {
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
mod tests {
    use super::*;

    use antecedent_io::latent_class_artifact::{LatentClassConfigWire, LatentClassDataWire};

    fn request(tolerance: f64) -> LatentClassRequestWire {
        LatentClassRequestWire {
            config: LatentClassConfigWire {
                classes: 2,
                seed: 7,
                restarts: 3,
                max_iterations: 100,
                tolerance,
                min_class_weight: 0.05,
                min_separation: 0.1,
                variance_floor: 1e-3,
                bootstrap_replicates: 0,
                initial_labels: None,
                assume_conditional_randomization: true,
            },
            data: LatentClassDataWire {
                outcome: vec![0.0, 1.0, 2.0],
                treatment: vec![0.0, 1.0, 0.0],
                covariate_names: vec!["x".into()],
                covariates: vec![vec![0.1, 0.2, 0.3]],
            },
        }
    }

    #[test]
    fn the_fit_question_is_deterministic_and_binds_configuration_and_data() {
        let base = fit_question(&request(1e-6));
        assert_eq!(base, fit_question(&request(1e-6)));
        assert_ne!(base, fit_question(&request(1e-5)));
        let mut changed = request(1e-6);
        changed.data.outcome[2] = 2.5;
        assert_ne!(base, fit_question(&changed));
        let mut changed = request(1e-6);
        changed.config.seed = 8;
        assert_ne!(base, fit_question(&changed));
    }
}
