//! Categorical treatments: ordered and unordered regimes with a declared reference level,
//! per-level and requested pairwise contrasts from the dummy-coded regression's full covariance,
//! Holm multiplicity over the declared family, a declared monotonicity test for ordered levels,
//! and a portable, independently consumable artifact.
//!
//! A declared level with no rows (`categorical_treatment.absent_level`) or too few
//! (`categorical_treatment.sparse_level`) refuses with the level named; a level is never silently
//! dropped or merged. Unordered levels are canonicalised (sorted) before any arithmetic, so the
//! declared order of an unordered level list does not change a number.
//!
//! Every p-value (Wald, Holm, chi-square, monotonicity) is asymptotic and its calibration is
//! **`not_measured`**. The monotonicity p-value is a conservative union-intersection bound whose
//! rejection is evidence against monotonicity; failing to reject does not prove it.
//!
//! The fit has no row ceiling, and every covariance kind (HC0 to HC3 included) exports a
//! summary of fixed size bound to the rows by a digest. [`CategoricalTreatment::evaluate_with`]
//! and [`CategoricalTreatment::consume_with`] run under an [`ExecutionContext`] memory budget and
//! cancellation, [`CategoricalTreatment::export_within`] under an export byte budget, and
//! [`CategoricalTreatment::verify_data`] checks held rows against the digest.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::categorical_treatment::{
    CATEGORICAL_OMNIBUS_NULL, LevelScale, MONOTONICITY_NON_DECREASING_NULL,
    MONOTONICITY_NON_INCREASING_NULL, MonotonicityDirection,
};
pub use antecedent_estimate::effect_constancy::CalibrationStatus;
#[allow(deprecated, reason = "re-exports the deprecated accessor at its earlier path")]
pub use antecedent_io::categorical_treatment_artifact::categorical_treatment_calibration;
pub use antecedent_io::categorical_treatment_artifact::{
    AdjacentStepWire, CATEGORICAL_DECLARED_ROWS_FORMAT, CATEGORICAL_TREATMENT_ARTIFACT_VERSION,
    CategoricalPosteriorDeclaration, CategoricalPosteriorWire, CategoricalResultWire,
    CategoricalRowsRequest, CategoricalSpecWire, CategoricalTreatmentArtifact,
    CategoricalTreatmentArtifactError, CategoricalTreatmentIdentity,
    CategoricalTreatmentReportWire, CategoricalTreatmentRequest, CovarianceKindWire,
    DeclaredRowsWire, LevelContrastWire, LevelCountWire, LevelScaleWire, MonotonicityDirectionWire,
    MonotonicityWire, PairContrastWire, PosteriorContrastWire, PosteriorMonotonicityWire,
};

use antecedent_core::ExecutionContext;
use antecedent_estimate::categorical_treatment::CategoricalTreatmentFit;
use antecedent_io::categorical_treatment_artifact::CATEGORICAL_TREATMENT_ARTIFACT_FEATURE as KIND;

use super::family_container;

use crate::error::CausalError;

/// A sealed or consumed categorical-treatment answer.
#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalTreatment {
    artifact: CategoricalTreatmentArtifact,
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedCategoricalTreatment {
    request: CategoricalTreatmentRequest,
    rows: CategoricalRowsRequest,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedCategoricalTreatment {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`CategoricalTreatment::evaluate_declared`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<CategoricalTreatment, CategoricalTreatmentArtifactError> {
        CategoricalTreatment::run_request(&self.request, &self.rows, ctx, Some(&self.family))
    }
}

impl CategoricalTreatment {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: CategoricalTreatmentRequest,
        rows: CategoricalRowsRequest,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedCategoricalTreatment, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            crate::planner::lowered::ProgramCell::CategoricalTreatmentDeclared,
            "CategoricalTreatment::evaluate_declared",
            declared_question(&request, Some(&rows)),
        )?;
        Ok(PreparedCategoricalTreatment { request, rows, family })
    }

    /// Fit the declared categorical regime and seal the result with its identity.
    ///
    /// # Errors
    /// `arm_not_populated` for an absent or sparse level, `invalid_argument` for an undeclared
    /// level or reference, `route_not_supported` for a monotonicity test on unordered levels, or
    /// a bound exceeded; see [`CategoricalTreatmentArtifactError::refusal`].
    #[deprecated(since = "3.1.0", note = "use CategoricalTreatment::evaluate_with; removed in 4.0")]
    pub fn evaluate(
        request: &CategoricalTreatmentRequest,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family_ambient(
            crate::planner::lowered::ProgramCell::CategoricalTreatmentDeclared,
            "CategoricalTreatment::evaluate",
            declared_question(request, None),
        )
        .map_err(|error| {
            CategoricalTreatmentArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            CategoricalTreatmentArtifact::seal(request).map(|artifact| Self { artifact })
        }))
    }

    /// Fit under the computation budget of `ctx`: its hard memory limit bounds the planned
    /// working set and a cancelled context stops the run. No row ceiling applies.
    ///
    /// # Errors
    /// The refusals of [`Self::evaluate`], `categorical_treatment.memory_budget_exceeded` and
    /// `categorical_treatment.cancelled`.
    pub fn evaluate_with(
        request: &CategoricalTreatmentRequest,
        ctx: &ExecutionContext,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        Self::evaluate_declared(request, &CategoricalRowsRequest::default(), ctx)
    }

    /// Fit the declared regime under declared sampling weights, clusters or a Newey-West lag.
    ///
    /// Sampling weights follow the shared contract (rows of weight zero are deleted and counted,
    /// the rest are normalized to mean one, a sandwich covariance is required); clusters are read
    /// by the `cluster_robust` covariance and the lag by `newey_west`. A declaration its covariance
    /// kind does not read, or a kind whose declaration is missing, is refused, never dropped. The
    /// Gaussian posterior is refused for declared rows. With nothing declared this is
    /// [`Self::evaluate_with`].
    ///
    /// # Errors
    /// The refusals of [`Self::evaluate_with`]; `sampling_weights_invalid`; and
    /// `vector_treatment.weights_need_robust_covariance`, `.cluster_ids_required`,
    /// `.cluster_unread`, `.too_few_clusters`, `.lag_required`, `.lag_unread`, `.invalid_lag`.
    pub fn evaluate_declared(
        request: &CategoricalTreatmentRequest,
        rows: &CategoricalRowsRequest,
        ctx: &ExecutionContext,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        Self::run_request(request, rows, ctx, None)
    }

    fn run_request(
        request: &CategoricalTreatmentRequest,
        rows: &CategoricalRowsRequest,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => crate::analysis::supplied_terminal::enter_family(
                ctx,
                crate::planner::lowered::ProgramCell::CategoricalTreatmentDeclared,
                "CategoricalTreatment::evaluate_declared",
                declared_question(request, Some(rows)),
            ),
        }
        .map_err(|error| {
            CategoricalTreatmentArtifactError::refused(
                error.code(),
                antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED,
                error.to_string(),
            )
        })?;
        publication.finish(
            CategoricalTreatmentArtifact::seal_declared(request, rows, &scoped)
                .map(|artifact| Self { artifact }),
        )
    }

    /// Check rows still held, with their declared weights and clusters, against the digest.
    ///
    /// # Errors
    /// As [`Self::verify_data`].
    pub fn verify_data_declared(
        &self,
        request: &CategoricalTreatmentRequest,
        rows: &CategoricalRowsRequest,
    ) -> Result<(), CategoricalTreatmentArtifactError> {
        self.artifact.verify_data_declared(request, rows)
    }

    /// Attach the Bayesian counterpart of the fit under a declared prior: the posterior of the
    /// same dummy-coefficient contrasts under Gaussian homoskedastic errors, a Student-t
    /// marginal for each level and requested pair, and the Bonferroni/Frechet bounds of the
    /// declared monotonicity. The estimand is the superpopulation coefficient contrast of the
    /// stated linear model, not the finite-population average of the rows' effects; the section
    /// is unsupported, its calibration is `not_measured`, and it is recomputed from the stored design
    /// when the artifact is consumed. The covariance kind of the declared design is not read:
    /// the model-based likelihood is the posterior's.
    ///
    /// # Errors
    /// `invalid_argument` for a prior or credible level outside its range.
    pub fn with_posterior(
        self,
        declaration: &CategoricalPosteriorDeclaration,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        Ok(Self { artifact: self.artifact.with_posterior(declaration)? })
    }

    /// The posterior section, when one was attached.
    #[must_use]
    pub fn posterior(&self) -> Option<&CategoricalPosteriorWire> {
        self.artifact.posterior()
    }

    /// Consume an exported artifact by recomputing every coefficient, contrast, Holm value and
    /// test from its embedded design.
    ///
    /// `expected` is an identity the consumer retained independently.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, or a stored result that does
    /// not replay.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&CategoricalTreatmentIdentity>,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        let family = family_container::unseal_io(bytes, KIND)?;
        Ok(Self { artifact: CategoricalTreatmentArtifact::from_bytes(&family, expected)? })
    }

    /// Consume within the replay budget of `ctx`.
    ///
    /// # Errors
    /// The refusals of [`Self::consume`], `categorical_treatment.memory_budget_exceeded` and
    /// `categorical_treatment.cancelled`.
    pub fn consume_with(
        bytes: &[u8],
        expected: Option<&CategoricalTreatmentIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, CategoricalTreatmentArtifactError> {
        let family = family_container::unseal_io(bytes, KIND)?;
        Ok(Self {
            artifact: CategoricalTreatmentArtifact::from_bytes_with(&family, expected, ctx)?,
        })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, CategoricalTreatmentArtifactError> {
        let family = self.artifact.to_bytes(artifact_id)?;
        Ok(family_container::seal_io(KIND, &family)?)
    }

    /// Export within `export_budget` bytes of the categorical-treatment encoding, which the
    /// study container wraps. A refusal
    /// (`categorical_treatment.export_budget_exceeded`) leaves the fit available.
    ///
    /// # Errors
    /// An empty id or `categorical_treatment.export_budget_exceeded`.
    pub fn export_within(
        &self,
        artifact_id: &str,
        export_budget: usize,
    ) -> Result<Vec<u8>, CategoricalTreatmentArtifactError> {
        let family = self.artifact.to_bytes_within(artifact_id, export_budget)?;
        Ok(family_container::seal_io(KIND, &family)?)
    }

    /// Check rows still held against the digest the artifact's summary was computed from.
    ///
    /// # Errors
    /// `IdentityMismatch` (`data`) for other rows; `categorical_treatment.data_not_bound` for a
    /// legacy artifact that embeds its rows.
    pub fn verify_data(
        &self,
        request: &CategoricalTreatmentRequest,
    ) -> Result<(), CategoricalTreatmentArtifactError> {
        self.artifact.verify_data(request)
    }

    /// The core fit.
    #[must_use]
    pub fn fit(&self) -> &CategoricalTreatmentFit {
        self.artifact.fit()
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &CategoricalTreatmentIdentity {
        self.artifact.identity()
    }

    /// The self-describing report.
    #[must_use]
    pub fn report(&self) -> CategoricalTreatmentReportWire {
        self.artifact.report()
    }

    /// What the measurement records say about the products of the declared categorical-treatment
    /// unit; the attached posterior section shares it.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::DESIGN_BASED_CATEGORICAL_TREATMENT_DECLARED,
        )
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &CategoricalTreatmentArtifact {
        &self.artifact
    }
}

impl From<CategoricalTreatmentArtifactError> for CausalError {
    fn from(error: CategoricalTreatmentArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, text)) => CausalError::Compile {
                message: format!("{}{code}: {detail}: {text}", crate::error::REASON_PREFIX),
            },
            None => match error {
                CategoricalTreatmentArtifactError::LimitsExceeded(_) => {
                    CausalError::Compile { message: error.to_string() }
                }
                other => {
                    CausalError::Serialization(antecedent_io::IoError::Convert(other.to_string()))
                }
            },
        }
    }
}

/// The request and declared rows of a categorical treatment, as the identity of a question.
struct DeclaredIdentity<'a>(&'a CategoricalTreatmentRequest, Option<&'a CategoricalRowsRequest>);

impl crate::analysis::supplied_identity::Canonical for DeclaredIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        use crate::analysis::supplied_identity::Wire;
        let request = self.0;
        out.reals(&request.outcome).text(&request.row_snapshot);
        out.ordered_items(&request.adjustment, |out, column| {
            out.text(&column.name).reals(&column.values);
        });
        request.levels.encode(out);
        Wire(&request.spec).encode(out);
        match self.1 {
            Some(rows) => {
                out.presence(true);
                match &rows.sampling_weights {
                    Some(weights) => {
                        out.presence(true).reals(weights);
                    }
                    None => {
                        out.presence(false);
                    }
                }
                match &rows.cluster {
                    Some(cluster) => {
                        out.presence(true).u32s(cluster);
                    }
                    None => {
                        out.presence(false);
                    }
                }
                out.opt_word(rows.serial_lag);
            }
            None => {
                out.presence(false);
            }
        }
    }
}

fn declared_question(
    request: &CategoricalTreatmentRequest,
    rows: Option<&CategoricalRowsRequest>,
) -> [u8; 32] {
    let mut declaration = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.categorical_treatment.declared.v2",
    );
    declaration.field("declared", &DeclaredIdentity(request, rows));
    declaration.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(outcome: f64) -> CategoricalTreatmentRequest {
        CategoricalTreatmentRequest {
            outcome: vec![outcome, 2.0],
            row_snapshot: "snap".to_owned(),
            adjustment: Vec::new(),
            levels: vec!["a".to_owned(), "b".to_owned()],
            spec: CategoricalSpecWire {
                declared_levels: vec!["a".to_owned(), "b".to_owned()],
                scale: LevelScaleWire::Unordered,
                reference: "a".to_owned(),
                min_level_rows: 1,
                pairwise: Vec::new(),
                monotonicity: None,
                covariance: CovarianceKindWire::Hc3,
            },
        }
    }

    #[test]
    fn a_declared_question_binds_the_rows_and_the_declared_weights() {
        assert_eq!(declared_question(&request(1.0), None), declared_question(&request(1.0), None));
        assert_ne!(declared_question(&request(1.0), None), declared_question(&request(1.5), None));
        let rows = CategoricalRowsRequest { serial_lag: Some(2), ..Default::default() };
        assert_ne!(
            declared_question(&request(1.0), None),
            declared_question(&request(1.0), Some(&rows))
        );
        let other = CategoricalRowsRequest { serial_lag: Some(3), ..Default::default() };
        assert_ne!(
            declared_question(&request(1.0), Some(&rows)),
            declared_question(&request(1.0), Some(&other))
        );
    }
    #[test]
    fn fa7_declared_columns_and_optional_rows_keep_associations() {
        type Case<'a> = (Vec<(&'a str, Vec<f64>)>, Option<Vec<f64>>, Option<Vec<u32>>);
        use antecedent_io::vector_treatment_artifact::AdjustmentColumnRequest;
        let cases = [
            (vec![("X", vec![1.0_f64, 2.0]), ("Z", vec![3.0, 4.0])], None, None),
            (vec![("Z", vec![3.0, 4.0]), ("X", vec![1.0, 2.0])], None, None),
            (vec![("X", vec![3.0, 4.0]), ("Z", vec![1.0, 2.0])], None, None),
            (vec![("X", vec![2.0, 1.0]), ("Z", vec![3.0, 4.0])], None, None),
            (vec![("X", vec![1.0, 2.0]), ("Z", vec![3.0, 4.0])], Some(vec![1.0, 2.0]), None),
            (vec![("X", vec![1.0, 2.0]), ("Z", vec![3.0, 4.0])], None, Some(vec![1_u32, 2])),
        ];
        let key = |(columns, weights, clusters): &Case<'_>| {
            (
                columns
                    .iter()
                    .map(|(name, values)| {
                        ((*name).to_owned(), values.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    })
                    .collect::<Vec<_>>(),
                weights.as_ref().map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
                clusters.clone(),
            )
        };
        let digest = |(columns, weights, clusters): &Case<'_>| {
            let mut r = request(1.0);
            r.adjustment = columns
                .iter()
                .map(|(name, values)| AdjustmentColumnRequest {
                    name: (*name).into(),
                    values: values.clone(),
                })
                .collect();
            let rows = CategoricalRowsRequest {
                sampling_weights: weights.clone(),
                cluster: clusters.clone(),
                serial_lag: None,
            };
            declared_question(&r, Some(&rows))
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
        assert_ne!(
            declared_question(&request(1.0), None),
            declared_question(&request(1.0), Some(&CategoricalRowsRequest::default()))
        );
    }
}
