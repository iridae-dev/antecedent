//! Retained predictive operations. The inputs and lowering are fixed, while execution
//! always re-enters the family gate and repeats the kernel and any artifact sealing.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::ExecutionContext;

use super::{
    DependenceDeclaration, DistributionDrift, EnsembleCrpsForm, ForecastLaw, Outcome,
    PredictiveAssessmentError, PredictiveAssessmentRefusal, PredictiveAssessmentReport,
    PredictiveAssessmentSpec, PreparedPredictiveAssessment, ScoreKind, case_question,
    drift_question, rolling_cases_from_ledger, spec_question, variance_question,
};
use crate::CausalError;
use crate::analysis::supplied_terminal::{PreparedFamily, TerminalError, admit_compile};
use crate::planner::lowered::{LoweredProgram, ProgramCell};

pub(super) fn bind_rolling(
    spec: &mut PredictiveAssessmentSpec,
    ledger: &EvidenceLedger,
    sources: &[SourceId],
) -> Result<(), PredictiveAssessmentRefusal> {
    if sources.len() != spec.predictors.len() {
        return Err(PredictiveAssessmentRefusal::rolling_shape(
            "declare one rolling source per predictor",
        ));
    }
    for (predictor, &source) in spec.predictors.iter_mut().zip(sources) {
        let cases = rolling_cases_from_ledger(ledger, source)?;
        if cases.observations != spec.observations.ids {
            return Err(PredictiveAssessmentRefusal::rolling_shape(format!(
                "predictor `{}` must follow its rolling source's test observation order",
                predictor.name
            )));
        }
        predictor.fit = cases.fit;
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct AssessmentInputs {
    spec: PredictiveAssessmentSpec,
    sources: Option<Vec<SourceId>>,
}

impl AssessmentInputs {
    fn bind(
        mut spec: PredictiveAssessmentSpec,
        rolling: Option<(&EvidenceLedger, Vec<SourceId>)>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TerminalError<PredictiveAssessmentRefusal>> {
        admit_compile(ctx).map_err(TerminalError::Refused)?;
        let sources = if let Some((ledger, ids)) = rolling {
            bind_rolling(&mut spec, ledger, &ids).map_err(TerminalError::Kernel)?;
            Some(ids)
        } else {
            None
        };
        Ok(Self { spec, sources })
    }

    fn check(&self, ledger: Option<&EvidenceLedger>) -> Result<(), PredictiveAssessmentRefusal> {
        match (&self.sources, ledger) {
            (Some(sources), Some(ledger)) => {
                for (predictor, &source) in self.spec.predictors.iter().zip(sources) {
                    let cases = rolling_cases_from_ledger(ledger, source)?;
                    if cases.observations != self.spec.observations.ids
                        || cases.fit != predictor.fit
                    {
                        return Err(PredictiveAssessmentRefusal::rolling_shape(format!(
                            "the evidence of predictor `{}` changed; prepare the assessment again",
                            predictor.name
                        )));
                    }
                }
            }
            (None, None) => {}
            _ => {
                return Err(PredictiveAssessmentRefusal::rolling_shape(
                    "supply the evidence ledger exactly when rolling sources were bound",
                ));
            }
        }
        Ok(())
    }
}

/// A predictive assessment before scoring. The retained report is produced only at execution.
#[derive(Clone, Debug)]
pub struct CompiledPredictiveAssessment {
    program: PreparedFamily,
    inputs: AssessmentInputs,
}

impl CompiledPredictiveAssessment {
    /// Bind the predictors, observations, design, scores and optional rolling sources.
    ///
    /// # Errors
    /// Nested public compilation, lowering failure or an inadmissible rolling source.
    pub fn prepare(
        spec: PredictiveAssessmentSpec,
        rolling: Option<(&EvidenceLedger, Vec<SourceId>)>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TerminalError<PredictiveAssessmentRefusal>> {
        let inputs = AssessmentInputs::bind(spec, rolling, ctx)?;
        let program = PreparedFamily::new(
            ProgramCell::PredictiveAssessmentSealedReport,
            "PreparedPredictiveAssessment::assess",
            spec_question("antecedent.predictive_assessment.sealed_report.v2", &inputs.spec),
        )
        .map_err(TerminalError::Refused)?;
        Ok(Self { program, inputs })
    }

    /// The program bound to the declaration, including each rolling fit.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.lowered()
    }

    /// Recheck live evidence, score the laws and seal a new assessment.
    ///
    /// # Errors
    /// A missing, changed or invalid rolling source, or any refusal of
    /// [`PreparedPredictiveAssessment::assess`].
    pub fn run(
        &self,
        ledger: Option<&EvidenceLedger>,
        ctx: &ExecutionContext,
    ) -> Result<PreparedPredictiveAssessment, PredictiveAssessmentRefusal> {
        self.inputs.check(ledger)?;
        let (scoped, publication) = self.program.enter(ctx).map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        publication.finish(PreparedPredictiveAssessment::seal(&self.inputs.spec, &scoped))
    }
}

/// Calibration diagnostics on predictive laws without sealing a report artifact.
#[derive(Clone, Debug)]
pub struct CompiledCalibrationDiagnostics {
    program: PreparedFamily,
    inputs: AssessmentInputs,
}

impl CompiledCalibrationDiagnostics {
    /// Bind an assessment specification to the calibration diagnostics route.
    ///
    /// # Errors
    /// Nested public compilation, lowering failure or an inadmissible rolling source.
    pub fn prepare(
        spec: PredictiveAssessmentSpec,
        rolling: Option<(&EvidenceLedger, Vec<SourceId>)>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TerminalError<PredictiveAssessmentRefusal>> {
        let inputs = AssessmentInputs::bind(spec, rolling, ctx)?;
        let program = PreparedFamily::new(
            ProgramCell::PredictiveCalibrationDiagnostics,
            "calibration_diagnostics",
            spec_question(
                "antecedent.predictive_assessment.calibration_diagnostics.v2",
                &inputs.spec,
            ),
        )
        .map_err(TerminalError::Refused)?;
        Ok(Self { program, inputs })
    }

    /// The published diagnostics program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.lowered()
    }

    /// Check the ledger and evaluate the predictive diagnostics.
    ///
    /// # Errors
    /// Changed rolling evidence, a scoring contract refusal or a publication refusal.
    pub fn run(
        &self,
        ledger: Option<&EvidenceLedger>,
        ctx: &ExecutionContext,
    ) -> Result<PredictiveAssessmentReport, PredictiveAssessmentRefusal> {
        self.inputs.check(ledger)?;
        let (scoped, publication) = self.program.enter(ctx).map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        publication.finish(
            antecedent_validate::predictive_assessment::assess_predictive_laws(
                &self.inputs.spec,
                &scoped,
            )
            .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error)),
        )
    }
}

/// Variance of the mean of an ordered vector of paired score differences.
#[derive(Clone, Debug)]
pub struct CompiledScoreDifferenceVariance {
    program: PreparedFamily,
    differences: Vec<f64>,
    dependence: DependenceDeclaration,
}

fn cluster_labels(dependence: &DependenceDeclaration) -> Option<&[u32]> {
    match dependence {
        DependenceDeclaration::Cluster { labels } => Some(labels),
        _ => None,
    }
}

impl CompiledScoreDifferenceVariance {
    /// Bind differences in case order, with exactly one label or time per case.
    /// Serial inputs are already ordered by time. No observations are reordered.
    ///
    /// # Errors
    /// A non-finite difference, a misaligned declaration, nested compilation or a lowering error.
    pub fn prepare(
        differences: Vec<f64>,
        dependence: DependenceDeclaration,
        ctx: &ExecutionContext,
    ) -> Result<Self, TerminalError<PredictiveAssessmentRefusal>> {
        admit_compile(ctx).map_err(TerminalError::Refused)?;
        let n = differences.len();
        let aligned = match &dependence {
            DependenceDeclaration::Iid => true,
            DependenceDeclaration::Serial { time_index, .. } => {
                time_index.len() == n && time_index.is_sorted()
            }
            DependenceDeclaration::Cluster { labels } => labels.len() == n,
        };
        if !aligned || !differences.iter().all(|d| d.is_finite()) {
            return Err(TerminalError::Kernel(PredictiveAssessmentRefusal::new(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::predictive_assessment::DESIGN_INVALID,
                "supply finite paired differences in case order with one matching label or ordered time per case",
            )));
        }
        let program = PreparedFamily::new(
            ProgramCell::PredictiveScoreDifferences,
            "score_difference_variance",
            variance_question(&differences, &dependence, cluster_labels(&dependence)),
        )
        .map_err(TerminalError::Refused)?;
        Ok(Self { program, differences, dependence })
    }

    /// The comparison program with its declared dependence.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.lowered()
    }

    /// Estimate the variance of the mean difference.
    ///
    /// # Errors
    /// The comparison contract or publication gate refuses the request.
    pub fn run(&self, ctx: &ExecutionContext) -> Result<f64, PredictiveAssessmentError> {
        evaluate(&self.program, ctx, || {
            antecedent_validate::predictive_assessment::variance_of_mean(
                &self.differences,
                &self.dependence,
                cluster_labels(&self.dependence),
            )
        })
    }
}

/// A retained pair of diagnostic windows. No bins or distances are computed at preparation.
#[derive(Clone, Debug)]
pub struct CompiledDistributionDrift {
    program: PreparedFamily,
    reference: Vec<f64>,
    comparison: Vec<f64>,
    bins: usize,
}

impl CompiledDistributionDrift {
    /// Bind the two windows in order and the diagnostic bin count.
    ///
    /// # Errors
    /// Nested public compilation or a lowering error.
    pub fn prepare(
        reference: Vec<f64>,
        comparison: Vec<f64>,
        bins: usize,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        admit_compile(ctx)?;
        let program = PreparedFamily::new(
            ProgramCell::PredictiveDistributionDrift,
            "distribution_drift_diagnostic",
            drift_question(&reference, &comparison, bins),
        )?;
        Ok(Self { program, reference, comparison, bins })
    }

    /// The checked program of the two windows.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.lowered()
    }

    /// Rerun the diagnostic under the current execution limits.
    ///
    /// # Errors
    /// The diagnostic contract or publication gate refuses the request.
    pub fn run(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<DistributionDrift, PredictiveAssessmentError> {
        evaluate(&self.program, ctx, || {
            super::distribution_drift(&self.reference, &self.comparison, self.bins)
        })
    }
}

/// A retained proper-score request for one predictor and one observation.
#[derive(Clone, Debug)]
pub struct CompiledCaseScore {
    program: PreparedFamily,
    kind: ScoreKind,
    form: EnsembleCrpsForm,
    law: ForecastLaw,
    outcome: Outcome,
}

impl CompiledCaseScore {
    /// Bind the scoring rule, ensemble form, predictive law and observed value.
    ///
    /// # Errors
    /// Nested public compilation or a lowering error.
    pub fn prepare(
        kind: ScoreKind,
        form: EnsembleCrpsForm,
        law: ForecastLaw,
        outcome: Outcome,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        admit_compile(ctx)?;
        let program = PreparedFamily::new(
            ProgramCell::PredictiveProperScores,
            "proper_score_case",
            case_question(kind, form, &law, &outcome),
        )?;
        Ok(Self { program, kind, form, law, outcome })
    }

    /// The program of the declared case and scoring rule.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.lowered()
    }

    /// Compute the score using the retained declaration.
    ///
    /// # Errors
    /// The scoring contract or publication gate refuses the request.
    pub fn run(&self, ctx: &ExecutionContext) -> Result<f64, PredictiveAssessmentError> {
        evaluate(&self.program, ctx, || {
            antecedent_validate::predictive_assessment::score_case(
                self.kind,
                self.form,
                &self.law,
                &self.outcome,
            )
        })
    }
}

fn evaluate<T>(
    program: &PreparedFamily,
    ctx: &ExecutionContext,
    evaluate: impl FnOnce() -> Result<T, PredictiveAssessmentError>,
) -> Result<T, PredictiveAssessmentError> {
    let (scoped, publication) =
        program.enter(ctx).map_err(|refusal| PredictiveAssessmentError {
            code: refusal.code(),
            detail: refusal.detail,
            message: refusal.message().to_owned(),
        })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, evaluate))
}
