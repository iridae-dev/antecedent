//! Predictive assessment as a facade object: score predictive laws against
//! realized observations under a declared design, with the overlap check taken
//! from the evidence ledger.
//!
//! The scoring contract lives in [`antecedent_validate::predictive_assessment`];
//! this module routes requests through it and adds no scientific rule of its
//! own:
//!
//! * **Overlap from the ledger.** [`fit_declaration_from_ledger`] resolves what a
//!   law was fitted or tuned on from the evidence ledger's row-level observation
//!   identities (derivation lineage already applied), and
//!   [`observation_keys_from_ledger`] resolves the assessed observations the
//!   same way, so held-out is decided from identities and never from a label.
//!   An undeclared source gives an `unverified` assessment, never a held-out one.
//! * **One scoring surface.** [`posterior_predictive_predictor`] turns a
//!   Bayesian posterior predictive check's replicates into sample laws scored
//!   by the same CRPS and PIT as any other law.
//! * **Point values and a record-gated interval.** Scores, paired differences and
//!   diagnostics are point values; the interval of an expected score or score
//!   difference ([`PreparedPredictiveAssessment::expected_score_interval`]) is published only
//!   inside a measured design and an unscoped request
//!   ([`PreparedPredictiveAssessment::request_score_interval`]) refuses, a
//!   predictive score is not causal validity
//!   ([`PreparedPredictiveAssessment::request_causal_validity`]) and not the
//!   probability that a claim holds
//!   ([`PreparedPredictiveAssessment::request_score_as_probability`]).
//!
//! # Artifact
//!
//! [`PreparedPredictiveAssessment::export`] writes `predictive_assessment_v1`;
//! [`consume_predictive_assessment_artifact`] re-scores every case from the
//! stored laws and observations and refuses a stored identity or value that does
//! not replay, including a consistently resealed edit when the consumer retained
//! the identity independently.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{
    EffectiveObservations, EvidenceLedger, ObservationId, SourceId,
};
use antecedent_core::ExecutionContext;

use crate::error::CausalError;
use antecedent_estimate::{CausalPosterior, PreparedBayesianProblem};
use antecedent_io::IoError;
use antecedent_io::predictive_assessment_artifact::{
    PredictiveAssessmentArtifact, PredictiveAssessmentArtifactError,
};
use antecedent_validate::PosteriorPredictiveCheck;
use antecedent_validate::predictive_assessment::PredictiveAssessmentError;

pub use antecedent_io::predictive_assessment_artifact::{
    PREDICTIVE_ASSESSMENT_ARTIFACT_FEATURE, PREDICTIVE_ASSESSMENT_ARTIFACT_VERSION,
    PREDICTIVE_ASSESSMENT_CAVEATS, PredictiveAssessmentConsumeLimits,
};
pub use antecedent_validate::predictive_assessment::{
    AssessmentIdentity, DependenceDeclaration, DistributionDrift, EnsembleCrpsForm, FiniteTruth,
    ForecastLaw, Horizon, LawSource, Outcome, OverlapPolicy, OverlapStatus, PredictiveReplicates,
    ProviderIdentity, ProviderTrustLabel, RealizedObservations, ScoreDifference, ScoreInterval,
    ScoreIntervalQuery, ScoreIntervalRequest, ScoreKind, ValidationDesign, distribution_drift,
    exact_expected_score,
};
pub use antecedent_validate::predictive_assessment::{
    FitDeclaration, ObservationKey, PredictiveAssessmentReport, PredictiveAssessmentSpec,
    PredictiveTarget, PredictorLaws,
};

/// One refusal as plain data: registered reason code, namespaced
/// `predictive_assessment.*` detail and the explanation of what was refused and
/// what would support it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PredictiveAssessmentRefusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail, `predictive_assessment.<rule>`.
    pub detail: String,
    /// What was refused and what would support it.
    pub message: String,
}

impl PredictiveAssessmentRefusal {
    fn new(code: &'static str, detail: &str, message: impl Into<String>) -> Self {
        Self { code, detail: detail.to_owned(), message: message.into() }
    }

    fn from_contract(error: &PredictiveAssessmentError) -> Self {
        Self::new(error.reason_code(), error.detail(), error.message.clone())
    }

    fn from_artifact(error: &PredictiveAssessmentArtifactError) -> Self {
        match error.refusal() {
            Some((code, detail, message)) => Self::new(code, &detail, message),
            None => Self::new(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::predictive_assessment::INVALID_ARTIFACT,
                error.to_string(),
            ),
        }
    }
}

impl std::fmt::Display for PredictiveAssessmentRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}{}: {}: {}",
            antecedent_core::reason_code::PREFIX,
            self.code,
            self.detail,
            self.message
        )
    }
}

impl std::error::Error for PredictiveAssessmentRefusal {}

impl From<PredictiveAssessmentRefusal> for IoError {
    fn from(refusal: PredictiveAssessmentRefusal) -> Self {
        Self::Refused {
            code: refusal.code,
            message: format!("{}: {}", refusal.detail, refusal.message),
        }
    }
}

impl From<PredictiveAssessmentRefusal> for crate::CausalError {
    fn from(refusal: PredictiveAssessmentRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

fn key_of(id: ObservationId) -> ObservationKey {
    ObservationKey::from_bytes(*id.digest().as_bytes())
}

/// What a law was fitted or tuned on, from the ledger's resolved observation
/// identities of the sources it was fitted and tuned on.
///
/// The union of the sources' effective observations (lineage applied) is the fit
/// set. A source whose observations are not computable, or no source at all,
/// gives [`FitDeclaration::Undeclared`]: the assessment is then `unverified`,
/// never held out.
///
/// # Errors
/// A source id that is not in the ledger.
pub fn fit_declaration_from_ledger(
    ledger: &EvidenceLedger,
    fit_sources: &[SourceId],
) -> Result<FitDeclaration, PredictiveAssessmentRefusal> {
    if fit_sources.is_empty() {
        return Ok(FitDeclaration::Undeclared {
            reason: "no fit source was declared in the ledger".to_owned(),
        });
    }
    let mut keys: Vec<ObservationKey> = Vec::new();
    for id in fit_sources {
        let Some(source) = ledger.source(*id) else {
            return Err(PredictiveAssessmentRefusal::new(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::predictive_assessment::UNKNOWN_SOURCE,
                format!("fit source {id} is not in the evidence ledger"),
            ));
        };
        match &source.effective {
            EffectiveObservations::Known(rows) => keys.extend(rows.iter().copied().map(key_of)),
            EffectiveObservations::Unknown(reason) => {
                return Ok(FitDeclaration::Undeclared {
                    reason: format!(
                        "the observations behind fit source `{}` are not declared: {reason}",
                        source.declaration.label
                    ),
                });
            }
        }
    }
    keys.sort_unstable();
    keys.dedup();
    Ok(FitDeclaration::FittedOn(keys))
}

/// The assessed observations' identities from one ledger observation source.
///
/// # Errors
/// An unknown source, or one whose observations are not declared: held-out
/// cannot be decided without identities.
pub fn observation_keys_from_ledger(
    ledger: &EvidenceLedger,
    source: SourceId,
) -> Result<Vec<ObservationKey>, PredictiveAssessmentRefusal> {
    let Some(entry) = ledger.source(source) else {
        return Err(PredictiveAssessmentRefusal::new(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::predictive_assessment::UNKNOWN_SOURCE,
            format!("observation source {source} is not in the evidence ledger"),
        ));
    };
    match &entry.effective {
        EffectiveObservations::Known(rows) => Ok(rows.iter().copied().map(key_of).collect()),
        EffectiveObservations::Unknown(reason) => Err(PredictiveAssessmentRefusal::new(
            antecedent_core::reason_code!("evidence_overlap_unknown"),
            antecedent_core::reason_details::predictive_assessment::OVERLAP_UNKNOWN,
            format!(
                "the observations of source `{}` are not declared ({reason}); declare their \
                 row-level identities in the ledger so that held-out can be decided",
                entry.declaration.label
            ),
        )),
    }
}

/// The posterior predictive replicates of a Bayesian check as a named predictor
/// of the observed rows, with the observed outcomes as realized outcomes.
///
/// Each row's replicates become a sample law scored by the CRPS and checked by
/// the PIT through the one scoring surface; the check's own discrepancy
/// statistics and tail probabilities stay on its report. The replicates are
/// drawn at parameters fitted to these rows, so `fit` should name the rows the
/// posterior was conditioned on.
///
/// # Errors
/// Missing coefficients or posterior draws.
pub fn posterior_predictive_predictor(
    check: &PosteriorPredictiveCheck,
    problem: &PreparedBayesianProblem,
    posterior: &CausalPosterior,
    name: &str,
    model: &str,
    target: PredictiveTarget,
    fit: FitDeclaration,
) -> Result<(PredictorLaws, Vec<Outcome>), PredictiveAssessmentRefusal> {
    let replicates = check.replicates(problem, posterior).map_err(|error| {
        PredictiveAssessmentRefusal::new(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::predictive_assessment::INVALID_LAW,
            error.to_string(),
        )
    })?;
    let outcomes = problem.design.outcome.iter().map(|y| Outcome::Real(*y)).collect();
    Ok((replicates.into_predictor(name, model, target, fit), outcomes))
}

/// The posterior predictive replicates a Bayesian study retained at fit time: one sample law
/// per design row, the observed outcomes they are laws of, and the source row of each.
///
/// Built by [`posterior_predictive_predictor`] on the study's own prepared problem and
/// posterior when the study declared bounds with
/// [`crate::StudyBuilder::bayesian_predictive_replicates`], and admitted against the Execution
/// memory pool for as long as the result holds it. The replicates are drawn at parameters
/// fitted to these very rows, so the predictor's fit declaration is the consumer's to make.
#[derive(Clone, Debug)]
pub struct RetainedPredictiveReplicates {
    predictor: PredictorLaws,
    outcomes: Vec<Outcome>,
    rows: Vec<usize>,
}

impl RetainedPredictiveReplicates {
    /// The replicates as a named native predictor of the observed outcome.
    #[must_use]
    pub fn predictor(&self) -> &PredictorLaws {
        &self.predictor
    }

    /// The observed outcome of each design row, in the order of the laws.
    #[must_use]
    pub fn outcomes(&self) -> &[Outcome] {
        &self.outcomes
    }

    /// The source-table row each law and outcome belongs to.
    #[must_use]
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }
}

/// Build and admit the replicates a study declared bounds for.
///
/// The row bound is checked before anything is allocated; the retained bytes (replicate
/// matrix, outcomes and row map) and the transient copy made while the laws are formed are
/// both leased from the Execution pool. The returned lease is held by the result.
///
/// # Errors
/// More design rows than `max_rows` (`invalid_argument`), a pool that cannot fund the
/// replicates, a cancellation, or a posterior without coefficient draws.
pub(crate) fn retain_predictive_replicates(
    bounds: crate::inference::PredictiveReplicateBounds,
    fitter: &antecedent_estimate::BayesianGComputationAte,
    problem: &PreparedBayesianProblem,
    posterior: &CausalPosterior,
    quantity: &str,
    ctx: &ExecutionContext,
) -> Result<(RetainedPredictiveReplicates, antecedent_core::execution::AdmissionLease), CausalError>
{
    let rows = problem.design.nrows;
    if rows > bounds.max_rows as usize {
        return Err(crate::unsupported_reason!(
            "invalid_argument",
            "the design has more rows than the declared predictive replicate bound (max_rows); \
             raise max_rows or drop the declaration rather than retain a truncated set of laws"
        ));
    }
    let draws = posterior.draws.n_draws.min(bounds.n_sims as usize);
    let cells = draws.checked_mul(rows).ok_or_else(|| CausalError::Resource {
        message: "predictive replicate dimensions overflow".into(),
    })?;
    let admit = |bytes: Option<usize>| {
        bytes
            .and_then(|bytes| u64::try_from(bytes).ok())
            .ok_or_else(|| CausalError::Resource {
                message: "predictive replicate byte count overflows".into(),
            })
            .and_then(|bytes| {
                ctx.acquire_admission(0, bytes).map_err(|error| match error {
                    antecedent_core::execution::AdmissionError::Cancelled => {
                        CausalError::Cancelled { stage: "validate" }
                    }
                    error => CausalError::Resource {
                        message: format!(
                            "the Execution memory pool cannot fund the predictive replicates: \
                             {error}"
                        ),
                    },
                })
            })
    };
    let f64_size = size_of::<f64>();
    // Retained: the laws' draws, the outcomes and the row map. Transient: the draw-major
    // replicate matrix the laws are transposed from.
    let retained_bytes = cells
        .checked_mul(f64_size)
        .and_then(|b| b.checked_add(rows.checked_mul(f64_size + size_of::<usize>())?));
    let retention = admit(retained_bytes)?;
    let _transient = admit(cells.checked_mul(f64_size))?;
    let check =
        PosteriorPredictiveCheck::for_estimator_kernel(fitter, ctx).with_n_sims(bounds.n_sims);
    let target = PredictiveTarget::new(
        quantity,
        Horizon::Contemporaneous,
        "analysis sample",
        "outcome units",
    );
    let fit = FitDeclaration::Undeclared {
        reason: "the replicates are conditioned on every design row; the consumer declares the \
                 identities of those rows"
            .to_owned(),
    };
    let (predictor, outcomes) = posterior_predictive_predictor(
        &check,
        problem,
        posterior,
        "posterior_predictive",
        "bayesian.gcomp",
        target,
        fit,
    )
    .map_err(|refusal| CausalError::Compile { message: refusal.to_string() })?;
    let retained = RetainedPredictiveReplicates {
        predictor,
        outcomes,
        rows: problem.design.row_selection.to_vec(),
    };
    Ok((retained, retention))
}

/// A sealed predictive assessment: the report, its identity and its artifact.
#[derive(Clone, Debug)]
pub struct PreparedPredictiveAssessment {
    artifact: PredictiveAssessmentArtifact,
}

impl PreparedPredictiveAssessment {
    /// Assess the declared laws against the realized observations.
    ///
    /// # Errors
    /// Any refusal of the assessment contract: a target or horizon mismatch, a
    /// malformed law, a callback law, an unsupported score, an iid declaration
    /// for a temporal or clustered design, an unmet held-out requirement, a
    /// requested interval, an exceeded bound or a cancellation.
    pub fn assess(
        spec: &PredictiveAssessmentSpec,
        ctx: &ExecutionContext,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        let (_, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::PredictiveAssessmentSealedReport,
            "PreparedPredictiveAssessment::assess",
            crate::analysis::supplied_terminal::rendered_question(
                "antecedent.predictive_assessment.sealed_report.v1",
                &[spec],
            ),
        )
        .map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        publication.finish(
            PredictiveAssessmentArtifact::seal(spec, ctx)
                .map(|artifact| Self { artifact })
                .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error)),
        )
    }

    /// The scores, paired differences and diagnostics.
    #[must_use]
    pub fn report(&self) -> &PredictiveAssessmentReport {
        self.artifact.report()
    }

    /// The identity digests of the inputs.
    #[must_use]
    pub fn identity(&self) -> &AssessmentIdentity {
        self.artifact.identity()
    }

    /// The assessment as declared, in canonical case order.
    #[must_use]
    pub fn spec(&self) -> &PredictiveAssessmentSpec {
        self.artifact.spec()
    }

    /// Serialize the portable `predictive_assessment_v1` artifact.
    ///
    /// # Errors
    /// An empty id, an encoding failure or an oversized payload.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, PredictiveAssessmentRefusal> {
        self.artifact
            .to_bytes(artifact_id)
            .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))
    }

    /// The interval of one predictor's expected score, or of the expected difference of
    /// two predictors' scores, under the declared dependence.
    ///
    /// Published only for a held-out or unfitted predictor, with its calibration status:
    /// `calibrated` where a current attesting coverage record measured the construction at
    /// this design, score, law family, level and number of cases, and otherwise the status
    /// that names why not; the record is resolved from the shipped coverage table.
    ///
    /// Published as `design_based.predictive_score_interval`; with no context, a development
    /// build records what a release build would refuse in the calling thread's log.
    ///
    /// # Errors
    /// The support refusal of the unit in a release build; an invalid request, an undeclared
    /// dependence, an in-sample or unverified predictor, or a degenerate sample variance.
    pub fn expected_score_interval(
        &self,
        query: &ScoreIntervalQuery,
    ) -> Result<ScoreInterval, PredictiveAssessmentRefusal> {
        self.published_score_interval(query, None)
    }

    /// [`Self::expected_score_interval`], recording the support decision in `ctx`.
    ///
    /// # Errors
    /// As [`Self::expected_score_interval`].
    pub fn expected_score_interval_with_context(
        &self,
        query: &ScoreIntervalQuery,
        ctx: &ExecutionContext,
    ) -> Result<ScoreInterval, PredictiveAssessmentRefusal> {
        self.published_score_interval(query, Some(ctx))
    }

    fn published_score_interval(
        &self,
        query: &ScoreIntervalQuery,
        ctx: Option<&ExecutionContext>,
    ) -> Result<ScoreInterval, PredictiveAssessmentRefusal> {
        let cell = crate::planner::lowered::ProgramCell::PredictiveScoreInterval;
        let entry = "PreparedPredictiveAssessment::expected_score_interval";
        let question = crate::analysis::supplied_terminal::rendered_question(
            "antecedent.predictive_assessment.score_interval.v1",
            &[query],
        );
        let publication = match ctx {
            Some(ctx) => {
                crate::analysis::supplied_terminal::enter_family(ctx, cell, entry, question)
                    .map(|(_scoped, publication)| publication)
            }
            None => {
                crate::analysis::supplied_terminal::enter_family_unscoped(cell, entry, question)
            }
        }
        .map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        let interval = antecedent_validate::predictive_assessment::expected_score_interval(
            self.spec(),
            self.report(),
            query,
        )
        .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error))?;
        publication.returned_interval(interval.construction);
        Ok(interval)
    }

    /// Refuse an unscoped score or score-difference interval request (no predictor,
    /// score or level named); ask [`Self::expected_score_interval`] for a scoped one.
    ///
    /// # Errors
    /// Always `not_supported`.
    pub fn request_score_interval(
        &self,
    ) -> Result<std::convert::Infallible, PredictiveAssessmentRefusal> {
        self.report()
            .request_score_interval()
            .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error))
    }

    /// Refuse reading a predictive score as causal validity.
    ///
    /// # Errors
    /// Always `route_not_supported`.
    pub fn request_causal_validity(
        &self,
    ) -> Result<std::convert::Infallible, PredictiveAssessmentRefusal> {
        self.report()
            .request_causal_validity()
            .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error))
    }

    /// Refuse reading a model score as the probability that a claim holds.
    ///
    /// # Errors
    /// Always `route_not_supported`.
    pub fn request_score_as_probability(
        &self,
    ) -> Result<std::convert::Infallible, PredictiveAssessmentRefusal> {
        self.report()
            .request_score_as_probability()
            .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error))
    }
}

fn publish_predictive<T>(
    ctx: &ExecutionContext,
    cell: crate::planner::lowered::ProgramCell,
    entry: &'static str,
    inputs: &[&dyn std::fmt::Debug],
    value: Result<T, PredictiveAssessmentError>,
) -> Result<T, PredictiveAssessmentError> {
    let (_scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        cell,
        entry,
        crate::analysis::supplied_terminal::rendered_question(entry, inputs),
    )
    .map_err(|refusal| PredictiveAssessmentError {
        code: refusal.code(),
        detail: refusal.detail,
        message: refusal.message().to_owned(),
    })?;
    publication.finish(value)
}

/// CRPS of the Gaussian law `N(mean, sd^2)` at the realized `y`, published as
/// `design_based.predictive_proper_scores`.
///
/// # Errors
/// [`PredictiveAssessmentError`] when the release build refuses the unit, the law is not a law
/// (a non-finite mean or an sd that is not finite and positive: `invalid_law`) or `y` is not
/// finite (`invalid_observations`).
pub fn proper_score_crps_gaussian(
    mean: f64,
    sd: f64,
    y: f64,
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveProperScores,
        "proper_score_crps_gaussian",
        &[&mean, &sd, &y],
        antecedent_validate::predictive_assessment::score_case(
            ScoreKind::Crps,
            EnsembleCrpsForm::default(),
            &ForecastLaw::Gaussian { mean, sd },
            &Outcome::Real(y),
        ),
    )
}

/// Log score of the Gaussian law `N(mean, sd^2)` at the realized `y`, published as
/// `design_based.predictive_proper_scores`.
///
/// # Errors
/// [`PredictiveAssessmentError`] when the release build refuses the unit, the law is not a law
/// (a non-finite mean or an sd that is not finite and positive: `invalid_law`) or `y` is not
/// finite (`invalid_observations`).
pub fn proper_score_log_gaussian(
    mean: f64,
    sd: f64,
    y: f64,
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveProperScores,
        "proper_score_log_gaussian",
        &[&mean, &sd, &y],
        antecedent_validate::predictive_assessment::score_case(
            ScoreKind::Log,
            EnsembleCrpsForm::default(),
            &ForecastLaw::Gaussian { mean, sd },
            &Outcome::Real(y),
        ),
    )
}

/// Brier score of the Bernoulli law `P(Y = 1) = probability` at the realized outcome, published
/// as `design_based.predictive_proper_scores`.
///
/// # Errors
/// [`PredictiveAssessmentError`] when the release build refuses the unit or `probability` is
/// not a probability (outside `[0, 1]` or not finite: `invalid_law`).
pub fn proper_score_brier(
    probability: f64,
    outcome: bool,
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveProperScores,
        "proper_score_brier",
        &[&probability, &outcome],
        antecedent_validate::predictive_assessment::score_case(
            ScoreKind::Brier,
            EnsembleCrpsForm::default(),
            &ForecastLaw::Bernoulli { probability },
            &Outcome::Category(u32::from(outcome)),
        ),
    )
}

/// One case score, published as `design_based.predictive_proper_scores`.
///
/// # Errors
/// The scoring contract's refusal, or the support refusal.
pub fn proper_score_case(
    kind: ScoreKind,
    form: EnsembleCrpsForm,
    law: &ForecastLaw,
    outcome: &Outcome,
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveProperScores,
        "proper_score_case",
        &[&kind, &form, law, outcome],
        antecedent_validate::predictive_assessment::score_case(kind, form, law, outcome),
    )
}

/// Energy score of the finite joint law with `dimension`-vector atoms (row-major `atoms`) and
/// probabilities `weights` at the realized vector `y`, published as
/// `design_based.predictive_proper_scores`.
///
/// # Errors
/// [`PredictiveAssessmentError`] when the release build refuses the unit, the law is not a law
/// (a zero dimension, `atoms` not `weights.len() * dimension` finite reals, or `weights` not
/// non-negative and summing to one: `invalid_law`), or `y` is empty, not finite
/// (`invalid_observations`) or of another dimension.
pub fn proper_score_energy(
    atoms: &[f64],
    weights: &[f64],
    dimension: usize,
    y: &[f64],
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveProperScores,
        "proper_score_energy",
        &[&atoms, &weights, &dimension, &y],
        antecedent_validate::predictive_assessment::score_case(
            ScoreKind::Energy,
            EnsembleCrpsForm::default(),
            &ForecastLaw::JointFinite {
                dimension,
                atoms: atoms.to_vec(),
                probabilities: weights.to_vec(),
            },
            &Outcome::Vector(y.to_vec()),
        ),
    )
}

/// Variance of a mean under a declared dependence, published as
/// `design_based.predictive_score_differences`.
///
/// # Errors
/// The comparison contract's refusal, or the support refusal.
pub fn score_difference_variance(
    differences: &[f64],
    dependence: &DependenceDeclaration,
    cluster: Option<&[u32]>,
    ctx: &ExecutionContext,
) -> Result<f64, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveScoreDifferences,
        "score_difference_variance",
        &[&differences, dependence, &cluster],
        antecedent_validate::predictive_assessment::variance_of_mean(
            differences,
            dependence,
            cluster,
        ),
    )
}

/// Calibration diagnostics of one assessment, published as
/// `design_based.predictive_calibration_diagnostics`.
///
/// # Errors
/// The assessment contract's refusal, or the support refusal.
pub fn calibration_diagnostics(
    spec: &PredictiveAssessmentSpec,
    ctx: &ExecutionContext,
) -> Result<PredictiveAssessmentReport, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveCalibrationDiagnostics,
        "calibration_diagnostics",
        &[spec],
        antecedent_validate::predictive_assessment::assess_predictive_laws(spec, ctx),
    )
}

/// Distribution drift between two windows, published as
/// `design_based.predictive_distribution_drift`.
///
/// # Errors
/// The diagnostic contract's refusal, or the support refusal.
pub fn distribution_drift_diagnostic(
    reference: &[f64],
    comparison: &[f64],
    bins: usize,
    ctx: &ExecutionContext,
) -> Result<DistributionDrift, PredictiveAssessmentError> {
    publish_predictive(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveDistributionDrift,
        "distribution_drift_diagnostic",
        &[&reference, &comparison, &bins],
        antecedent_validate::predictive_assessment::distribution_drift(reference, comparison, bins),
    )
}

/// Consume a `predictive_assessment_v1` artifact by re-scoring every case.
///
/// `expected` is an identity the caller retained independently of the bytes: a
/// consistently resealed artifact of other laws or observations is refused.
///
/// # Errors
/// Corruption, another version, unsupported claims, a bound exceeded, a changed
/// identity or a stored value that does not replay.
pub fn consume_predictive_assessment_artifact(
    bytes: &[u8],
    expected: Option<&AssessmentIdentity>,
    limits: PredictiveAssessmentConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<PreparedPredictiveAssessment, PredictiveAssessmentRefusal> {
    PredictiveAssessmentArtifact::from_bytes_with_limits(bytes, expected, limits, ctx)
        .map(|artifact| PreparedPredictiveAssessment { artifact })
        .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))
}
