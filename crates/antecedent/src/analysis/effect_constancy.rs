//! `EffectConstancy`: a global heterogeneity test of one effect across a declared region or
//! time partition, with a portable, independently consumable artifact.
//!
//! The null is frozen (the effect is equal across all declared partitions) and the estimand is
//! shared: a partition that changes the estimand, units, regime or population refuses the
//! global test with `route_not_supported` / `effect_constancy.incompatible_partitions`.
//! Dependence between partition estimates is declared, never assumed from silence.
//!
//! The claim is **point only** and the calibration coordinate is **`not_measured`**: failing to
//! reject the null never proves constancy, and the test's Type I error and power have not been
//! measured. The per-partition effects are part of the result so transport diagnostics, prior
//! transfer and policy generalization can consume them directly.
//!
//! [`EffectConstancy::evaluate`] produces and seals the result; [`EffectConstancy::consume`]
//! recomputes it from an exported artifact and, given a retained
//! [`EffectConstancyIdentity`], refuses a resealed change of partition identity, estimand,
//! covariance, null or multiplicity family.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::effect_constancy::{
    CalibrationStatus, ConstancyConclusion, ContrastFamily, EFFECT_CONSTANCY_NULL,
    EffectConstancyResult, EffectEstimandIdentity, HeterogeneityStatistic, NON_REJECTION_CAVEAT,
    POWER_CAVEAT, PartitionDependence, PartitionSupport,
};
#[allow(deprecated)]
pub use antecedent_io::effect_constancy_artifact::effect_constancy_calibration;
pub use antecedent_io::effect_constancy_artifact::{
    ContrastWire, DependenceWire, EFFECT_CONSTANCY_ARTIFACT_FEATURE,
    EFFECT_CONSTANCY_ARTIFACT_VERSION, EffectConstancyArtifact, EffectConstancyArtifactError,
    EffectConstancyIdentity, EffectConstancyReportWire, EffectConstancyRequestWire,
    EffectEstimandWire, FamilyWire, PartitionReportWire, PartitionWire, ResultWire,
};

use crate::error::CausalError;

/// A sealed or consumed effect-constancy answer.
#[derive(Clone, Debug, PartialEq)]
pub struct EffectConstancy {
    artifact: EffectConstancyArtifact,
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedEffectConstancy {
    request: EffectConstancyRequestWire,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedEffectConstancy {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`EffectConstancy::evaluate_in`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<EffectConstancy, EffectConstancyArtifactError> {
        EffectConstancy::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl EffectConstancy {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: EffectConstancyRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedEffectConstancy, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            crate::planner::lowered::ProgramCell::EffectConstancyTest,
            "EffectConstancy::evaluate",
            evaluate_question(&request),
        )?;
        Ok(PreparedEffectConstancy { request, family })
    }

    /// What the measurement records say about the products of
    /// `temporal.effect_constancy_test`.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::TEMPORAL_EFFECT_CONSTANCY_TEST,
        )
    }

    /// Run the global constancy test on a declared request and seal it with its identity,
    /// published as `temporal.effect_constancy_test`.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build; `route_not_supported` (`effect_constancy.incompatible_partitions`,
    /// `effect_constancy.unsupported_partition`), `invalid_argument`
    /// (`effect_constancy.too_few_partitions`, `.invalid_covariance`, `.unknown_reference`, ...)
    /// or a bound exceeded; see [`EffectConstancyArtifactError::refusal`].
    #[deprecated(since = "3.1.0", note = "use evaluate_in; removed in 4.0")]
    pub fn evaluate(
        request: &EffectConstancyRequestWire,
    ) -> Result<Self, EffectConstancyArtifactError> {
        Self::evaluate_in(request, &crate::analysis::supplied_terminal::ambient_context())
    }

    /// [`Self::evaluate`] under `ctx`: the publication and the test are scoped to the program.
    ///
    /// # Errors
    /// As [`Self::evaluate`].
    pub fn evaluate_in(
        request: &EffectConstancyRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, EffectConstancyArtifactError> {
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &EffectConstancyRequestWire,
        ctx: &antecedent_core::ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, EffectConstancyArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => crate::analysis::supplied_terminal::enter_family(
                ctx,
                crate::planner::lowered::ProgramCell::EffectConstancyTest,
                "EffectConstancy::evaluate",
                evaluate_question(request),
            ),
        }
        .map_err(|error| {
            EffectConstancyArtifactError::refused(error.code(), error.detail, error.message())
        })?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            EffectConstancyArtifact::seal(request).map(|artifact| Self { artifact })
        }))
    }

    /// Consume an exported artifact by recomputing the statistic, p-value and Holm values from
    /// its embedded effects, standard errors and covariance.
    ///
    /// `expected` is an identity the consumer retained independently.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, or a stored result that does
    /// not replay.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&EffectConstancyIdentity>,
    ) -> Result<Self, EffectConstancyArtifactError> {
        let family = super::family_container::unseal_io(bytes, EFFECT_CONSTANCY_ARTIFACT_FEATURE)?;
        Ok(Self { artifact: EffectConstancyArtifact::from_bytes(&family, expected)? })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, EffectConstancyArtifactError> {
        let family = self.artifact.to_bytes(artifact_id)?;
        Ok(super::family_container::seal_io(EFFECT_CONSTANCY_ARTIFACT_FEATURE, &family)?)
    }

    /// The core test result.
    #[must_use]
    pub fn result(&self) -> &EffectConstancyResult {
        self.artifact.result()
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &EffectConstancyIdentity {
        self.artifact.identity()
    }

    /// The self-describing report.
    #[must_use]
    pub fn report(&self) -> EffectConstancyReportWire {
        self.artifact.report()
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &EffectConstancyArtifact {
        &self.artifact
    }
}

impl From<EffectConstancyArtifactError> for CausalError {
    fn from(error: EffectConstancyArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, text)) => CausalError::Compile {
                message: format!("{}{code}: {detail}: {text}", crate::error::REASON_PREFIX),
            },
            None => match error {
                EffectConstancyArtifactError::LimitsExceeded(_) => {
                    CausalError::Compile { message: error.to_string() }
                }
                other => {
                    CausalError::Serialization(antecedent_io::IoError::Convert(other.to_string()))
                }
            },
        }
    }
}

/// The question of one evaluation: the whole declared request, by its wire encoding.
fn evaluate_question(request: &EffectConstancyRequestWire) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Declaration, Wire};
    let mut declaration = Declaration::new("antecedent.effect_constancy.evaluate.v2");
    declaration.field("request", &Wire(request));
    declaration.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(alpha: f64) -> EffectConstancyRequestWire {
        EffectConstancyRequestWire {
            partitions: Vec::new(),
            dependence: DependenceWire { kind: "independent".into(), covariance: Vec::new() },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha,
        }
    }

    #[test]
    fn the_evaluation_question_binds_the_declared_request() {
        assert_eq!(evaluate_question(&request(0.05)), evaluate_question(&request(0.05)));
        assert_ne!(evaluate_question(&request(0.05)), evaluate_question(&request(0.1)));
    }
}
