//! Joint vector-treatment coefficients: several treatments estimated *together* by one
//! regression that shares ONE adjustment set and ONE row snapshot, with the named coefficient
//! vector, its full covariance (off-diagonals included), declared contrasts and a portable,
//! independently consumable artifact.
//!
//! A treatment that declares a different adjustment set, row snapshot or row count than the
//! shared one is refused with `route_not_supported` (`vector_treatment.adjustment_set_mismatch`,
//! `.row_snapshot_mismatch`, `.row_count_mismatch`); nothing is dropped silently.
//!
//! Every p-value (Wald, Holm, joint chi-square) is asymptotic and its calibration is
//! **`not_measured`**: no coverage claim is made and no interval is produced. The caller owns that
//! the shared adjustment set is valid.
//!
//! [`VectorTreatment::evaluate`] fits and seals the result with its embedded compact design;
//! [`VectorTreatment::consume`] recomputes it from an exported artifact and, given a retained
//! [`VectorTreatmentIdentity`], refuses a resealed change of snapshot, adjustment set,
//! coefficient order, design, covariance kind, contrasts or result.
//!
//! The fit has no row ceiling, and every covariance kind (HC0 to HC3 included) exports a
//! summary of fixed size bound to the rows by a digest. [`VectorTreatment::evaluate_with`] and
//! [`VectorTreatment::consume_with`] run under an [`ExecutionContext`] memory budget and
//! cancellation, [`VectorTreatment::export_within`] under an export byte budget, and
//! [`VectorTreatment::verify_data`] checks held rows against the digest.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::effect_constancy::CalibrationStatus;
pub use antecedent_estimate::vector_treatment::{
    VECTOR_TREATMENT_INFERENCE_CLAIM, VECTOR_TREATMENT_NULL, VectorCovariance, VectorTreatmentFit,
};
#[allow(deprecated, reason = "re-exports the deprecated accessor at its earlier path")]
pub use antecedent_io::vector_treatment_artifact::vector_treatment_calibration;
pub use antecedent_io::vector_treatment_artifact::{
    AdjustmentColumnRequest, CoefficientWire, ContrastResultWire, ContrastWire, TreatmentRequest,
    VECTOR_TREATMENT_ARTIFACT_VERSION, VECTOR_TREATMENT_HC_ROW_CAP, VectorResultWire,
    VectorTreatmentArtifact, VectorTreatmentArtifactError, VectorTreatmentIdentity,
    VectorTreatmentReportWire, VectorTreatmentRequest, WaldWire,
};

use antecedent_core::ExecutionContext;

use crate::analysis::supplied_identity::{Canonical, Declaration};
use crate::analysis::supplied_terminal::enter_family;
use crate::error::CausalError;
use crate::planner::lowered::ProgramCell;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "vector-treatment";

/// A vector-treatment request: every column, name, snapshot, the covariance estimator and the
/// contrasts with their weights, each in declared order.
struct RequestIdentity<'a>(&'a VectorTreatmentRequest);

impl Canonical for RequestIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let request = self.0;
        out.reals(&request.outcome).text(&request.row_snapshot);
        out.ordered_items(&request.adjustment, |out, column| {
            out.text(&column.name).reals(&column.values);
        });
        out.ordered_items(&request.treatments, |out, treatment| {
            out.text(&treatment.name)
                .reals(&treatment.values)
                .texts(&treatment.adjustment_set)
                .text(&treatment.row_snapshot);
        });
        out.text(&request.covariance);
        out.ordered_items(&request.contrasts, |out, contrast| {
            out.text(&contrast.name);
            out.ordered_items(&contrast.weights, |out, (coefficient, weight)| {
                out.text(coefficient).real(*weight);
            });
        });
    }
}

/// Identity of one joint vector-treatment fit.
fn vector_treatment_question(request: &VectorTreatmentRequest) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.vector_treatment_fit.v2");
    d.field("request", &RequestIdentity(request));
    d.finish()
}

/// A sealed or consumed joint vector-treatment answer.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorTreatment {
    artifact: VectorTreatmentArtifact,
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedVectorTreatment {
    request: VectorTreatmentRequest,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedVectorTreatment {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`VectorTreatment::evaluate_with`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<VectorTreatment, VectorTreatmentArtifactError> {
        VectorTreatment::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl VectorTreatment {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: VectorTreatmentRequest,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedVectorTreatment, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            ProgramCell::VectorTreatmentFit,
            "VectorTreatment::evaluate_with",
            vector_treatment_question(&request),
        )?;
        Ok(PreparedVectorTreatment { request, family })
    }

    /// Fit the declared treatments jointly and seal the result with its identity.
    ///
    /// # Errors
    /// `route_not_supported` for incompatible treatments, `design_rank_deficient`,
    /// `invalid_argument` or a bound exceeded; see [`VectorTreatmentArtifactError::refusal`].
    #[deprecated(since = "3.1.0", note = "use VectorTreatment::evaluate_with; removed in 4.0")]
    pub fn evaluate(
        request: &VectorTreatmentRequest,
    ) -> Result<Self, VectorTreatmentArtifactError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_ambient(
            ProgramCell::VectorTreatmentFit,
            "VectorTreatment::evaluate",
            vector_treatment_question(request),
        )
        .map_err(|error| {
            VectorTreatmentArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            VectorTreatmentArtifact::seal(request).map(|artifact| Self { artifact })
        }))
    }

    /// Fit under the computation budget of `ctx`: its hard memory limit bounds the planned
    /// working set and a cancelled context stops the run. No row ceiling applies.
    ///
    /// # Errors
    /// The refusals of [`Self::evaluate`], `vector_treatment.memory_budget_exceeded` and
    /// `vector_treatment.cancelled`.
    pub fn evaluate_with(
        request: &VectorTreatmentRequest,
        ctx: &ExecutionContext,
    ) -> Result<Self, VectorTreatmentArtifactError> {
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &VectorTreatmentRequest,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, VectorTreatmentArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => enter_family(
                ctx,
                ProgramCell::VectorTreatmentFit,
                "VectorTreatment::evaluate_with",
                vector_treatment_question(request),
            ),
        }
        .map_err(|error| {
            VectorTreatmentArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(
            VectorTreatmentArtifact::seal_with(request, &scoped).map(|artifact| Self { artifact }),
        )
    }

    /// Consume an exported artifact by recomputing the coefficients, full covariance, contrasts
    /// and joint test from its embedded design.
    ///
    /// `expected` is an identity the consumer retained independently.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, or a stored result that does
    /// not replay.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&VectorTreatmentIdentity>,
    ) -> Result<Self, VectorTreatmentArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self { artifact: VectorTreatmentArtifact::from_bytes(bytes, expected)? })
    }

    /// Consume within the replay budget of `ctx`.
    ///
    /// # Errors
    /// The refusals of [`Self::consume`], `vector_treatment.memory_budget_exceeded` and
    /// `vector_treatment.cancelled`.
    pub fn consume_with(
        bytes: &[u8],
        expected: Option<&VectorTreatmentIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, VectorTreatmentArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self { artifact: VectorTreatmentArtifact::from_bytes_with(bytes, expected, ctx)? })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, VectorTreatmentArtifactError> {
        let bytes = self.artifact.to_bytes(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// Export within `export_budget` bytes. A refusal
    /// (`vector_treatment.export_budget_exceeded`) leaves the fit available.
    ///
    /// # Errors
    /// An empty id or `vector_treatment.export_budget_exceeded`.
    pub fn export_within(
        &self,
        artifact_id: &str,
        export_budget: usize,
    ) -> Result<Vec<u8>, VectorTreatmentArtifactError> {
        let bytes = self.artifact.to_bytes_within(artifact_id, export_budget)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// Check rows still held against the digest the artifact's summary was computed from.
    ///
    /// # Errors
    /// `IdentityMismatch` (`data`) for other rows; `vector_treatment.data_not_bound` for a legacy
    /// artifact that embeds its rows.
    pub fn verify_data(
        &self,
        request: &VectorTreatmentRequest,
    ) -> Result<(), VectorTreatmentArtifactError> {
        self.artifact.verify_data(request)
    }

    /// The core fit.
    #[must_use]
    pub fn fit(&self) -> &VectorTreatmentFit {
        self.artifact.fit()
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &VectorTreatmentIdentity {
        self.artifact.identity()
    }

    /// The self-describing report.
    #[must_use]
    pub fn report(&self) -> VectorTreatmentReportWire {
        self.artifact.report()
    }

    /// What the measurement records say about the products of the vector-treatment fit unit.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DESIGN_BASED_VECTOR_TREATMENT_FIT,
        )
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &VectorTreatmentArtifact {
        &self.artifact
    }
}

impl From<VectorTreatmentArtifactError> for CausalError {
    fn from(error: VectorTreatmentArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, text)) => CausalError::Compile {
                message: format!("{}{code}: {detail}: {text}", crate::error::REASON_PREFIX),
            },
            None => match error {
                VectorTreatmentArtifactError::LimitsExceeded(_) => {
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

    fn request(value: f64, covariance: &str) -> VectorTreatmentRequest {
        VectorTreatmentRequest {
            outcome: vec![1.0, 2.0, 3.0],
            row_snapshot: "rows".to_owned(),
            adjustment: vec![AdjustmentColumnRequest {
                name: "z".to_owned(),
                values: vec![0.0, 1.0, 0.0],
            }],
            treatments: vec![TreatmentRequest {
                name: "a".to_owned(),
                values: vec![value, 1.0, 0.0],
                adjustment_set: vec!["z".to_owned()],
                row_snapshot: "rows".to_owned(),
            }],
            covariance: covariance.to_owned(),
            contrasts: vec![ContrastWire {
                name: "c".to_owned(),
                weights: vec![("a".to_owned(), 1.0)],
            }],
        }
    }

    #[test]
    fn fa7_vector_treatment_roles() {
        let cases: Vec<_> = (0_u8..32).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&mask| {
                let mut r = request(0.5, "hc3");
                r.treatments.push(TreatmentRequest {
                    name: "b".into(),
                    values: vec![0.1, 0.2, 0.3],
                    adjustment_set: vec!["z".into()],
                    row_snapshot: "rows".into(),
                });
                r.contrasts[0].weights.push(("b".into(), 2.0));
                if mask & 1 != 0 {
                    r.outcome.reverse();
                }
                if mask & 2 != 0 {
                    r.treatments[0].values.reverse();
                }
                if mask & 4 != 0 {
                    r.treatments.reverse();
                }
                if mask & 8 != 0 {
                    r.contrasts[0].weights.reverse();
                }
                if mask & 16 != 0 {
                    r.contrasts[0].weights[0].1 += 3.0;
                }
                Some(vector_treatment_question(&r))
            },
        );
    }

    #[test]
    fn the_vector_treatment_question_binds_columns_and_estimator() {
        let base = vector_treatment_question(&request(1.0, "hc3"));
        assert_eq!(base, vector_treatment_question(&request(1.0, "hc3")));
        assert_ne!(base, vector_treatment_question(&request(0.0, "hc3")));
        assert_ne!(base, vector_treatment_question(&request(1.0, "hc1")));
        let mut other = request(1.0, "hc3");
        other.contrasts[0].weights[0].1 = 2.0;
        assert_ne!(base, vector_treatment_question(&other));
    }
}
