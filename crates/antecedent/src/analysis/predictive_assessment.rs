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

mod preparation;
pub use preparation::{
    CompiledCalibrationDiagnostics, CompiledCaseScore, CompiledDistributionDrift,
    CompiledPredictiveAssessment, CompiledScoreDifferenceVariance,
};

use antecedent_contract::evidence_ledger::{
    EffectiveObservations, EvidenceLedger, LedgerError, ObservationId, RefusalKind, SourceId,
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
    ProviderObjectIdentity, ProviderTrustLabel, RealizedObservations, ScoreDifference,
    ScoreInterval, ScoreIntervalQuery, ScoreIntervalRequest, ScoreKind, ValidationDesign,
    distribution_drift, exact_expected_score,
};
pub use antecedent_validate::predictive_assessment::{
    AssessmentUse, PredictorScope, ScopedAssessment, predictor_law_declaration,
    predictor_law_identity,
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
    fn rolling_shape(message: impl Into<String>) -> Self {
        Self::new(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::predictive_assessment::OVERLAP_UNKNOWN,
            message,
        )
    }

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

    /// A binding refusal keeps the registered code. A message that already names a
    /// `predictive_assessment` detail keeps that detail; the retained-artifact refusal does not,
    /// so it is recorded as an artifact the consumer cannot admit.
    fn from_binding(error: IoError) -> Self {
        match error {
            IoError::Refused { code, message } => {
                let (detail, rest) = message
                    .split_once(": ")
                    .filter(|(head, _)| head.starts_with("predictive_assessment."))
                    .unwrap_or((
                        antecedent_core::reason_details::predictive_assessment::INVALID_ARTIFACT,
                        message.as_str(),
                    ));
                Self { code, detail: detail.to_owned(), message: rest.to_owned() }
            }
            other => Self::new(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::predictive_assessment::INVALID_ARTIFACT,
                other.to_string(),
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
    Ok(FitDeclaration::FittedOn(antecedent_core::canonical_order::set(keys)))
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

/// Ordered observation keys and per-case fits from one registered rolling source.
#[derive(Clone, Debug)]
pub(crate) struct RollingCases {
    /// The test observation at each origin, in declared order.
    pub observations: Vec<ObservationKey>,
    /// The corresponding fit declarations.
    pub fit: FitDeclaration,
}

/// Resolve held-out cases from a rolling error source in the current evidence ledger.
///
/// # Errors
/// A refusal of the ledger's origin check or a test source that does not name one outcome.
pub(crate) fn rolling_cases_from_ledger(
    ledger: &EvidenceLedger,
    source: SourceId,
) -> Result<RollingCases, PredictiveAssessmentRefusal> {
    let origins = ledger.require_held_out_origins(source).map_err(rolling_refusal)?;
    let mut observations = Vec::with_capacity(origins.len());
    let mut fits = Vec::with_capacity(origins.len());
    for (index, origin) in origins.iter().enumerate() {
        let tests = observation_keys_from_ledger(ledger, origin.test)?;
        let [key] = tests.as_slice() else {
            return Err(PredictiveAssessmentRefusal::rolling_shape(format!(
                "rolling origin {index} must name one test observation for its outcome"
            )));
        };
        observations.push(*key);
        fits.push(fit_declaration_from_ledger(ledger, &[origin.training])?);
    }
    Ok(RollingCases { observations, fit: FitDeclaration::PerCase(fits) })
}

fn rolling_refusal(error: LedgerError) -> PredictiveAssessmentRefusal {
    use antecedent_core::reason_details::predictive_assessment as detail;
    let detail = match error.kind {
        RefusalKind::DoubleCounted => detail::IN_SAMPLE,
        _ => detail::OVERLAP_UNKNOWN,
    };
    PredictiveAssessmentRefusal::new(error.code, detail, error.message)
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
    // The replicates are the posterior predictive check's draws: a step of the enclosing program
    // under the check's own unit.
    let publication = crate::analysis::supplied_terminal::nested_family(
        Some(ctx),
        crate::planner::lowered::ProgramCell::PosteriorPredictiveCheck,
    )
    .map_err(CausalError::from)?;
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
    publication.returned();
    let retained = RetainedPredictiveReplicates {
        predictor,
        outcomes,
        rows: problem.design.row_selection.to_vec(),
    };
    Ok((retained, retention))
}

/// A sealed predictive assessment: the report, its identity, its artifact and the scope it
/// covers.
///
/// The scope ([`Self::scope`]) names, for each predictor, the identity of the laws assessed,
/// the population, horizon and quantity they are about and the scoring rules computed. An
/// assessment made by [`Self::assess`] is bound to those law identities, and so is one consumed
/// from an artifact that carries its scope. One consumed from an artifact written without a
/// scope is not: it attests nothing for a use that names a law until the consumer supplies the
/// scope record artifact ([`Self::bind_scope_record`]) or the scope digest it retained
/// ([`Self::bind_scope`]). Exporting the record does not bind it.
#[derive(Clone, Debug)]
pub struct PreparedPredictiveAssessment {
    artifact: PredictiveAssessmentArtifact,
    scope: ScopedAssessment,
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
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::PredictiveAssessmentSealedReport,
            "PreparedPredictiveAssessment::assess",
            spec_question("antecedent.predictive_assessment.sealed_report.v2", spec),
        )
        .map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        publication.finish(Self::seal(spec, &scoped))
    }

    fn seal(
        spec: &PredictiveAssessmentSpec,
        scoped: &ExecutionContext,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        PredictiveAssessmentArtifact::seal(spec, scoped)
            .map(|artifact| {
                let scope = ScopedAssessment::of_spec(artifact.spec(), artifact.identity());
                Self { artifact, scope }
            })
            .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))
    }

    /// Assess with a registered rolling source for each predictor, in predictor order.
    /// The registered test keys must match the spec's observation keys in order. Fit
    /// declarations come from the ledger, and the assessment retains the ordinary per-case
    /// fit and observation encoding.
    ///
    /// # Errors
    /// As [`Self::assess`], invalid rolling sources or an observation order mismatch.
    pub fn assess_rolling(
        mut spec: PredictiveAssessmentSpec,
        ledger: &EvidenceLedger,
        sources: &[SourceId],
        ctx: &ExecutionContext,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        preparation::bind_rolling(&mut spec, ledger, sources)?;
        Self::assess(&spec, ctx)
    }

    /// The scope this assessment covers: for each predictor the identity of its laws, the
    /// target and the scoring rules. See [`ScopedAssessment::attest`].
    #[must_use]
    pub fn scope(&self) -> &ScopedAssessment {
        &self.scope
    }

    /// The scope of predictor `predictor` when `claim` lies inside it.
    ///
    /// An assessment is evidence about the law it assessed, for the population, horizon,
    /// quantity and scoring rules it names, and about nothing else; a use outside that scope
    /// carries no calibration statement from it.
    ///
    /// # Errors
    /// A use for another law identity, population, horizon, quantity or scoring rule, and an
    /// assessment that carries no law identity (one consumed from an artifact and not bound).
    pub fn attest(
        &self,
        predictor: &str,
        claim: &AssessmentUse<'_>,
    ) -> Result<&PredictorScope, PredictiveAssessmentRefusal> {
        self.scope
            .attest(predictor, claim)
            .map_err(|error| PredictiveAssessmentRefusal::from_contract(&error))
    }

    /// Bind an assessment consumed from an artifact to the scope digest the consumer retained
    /// ([`ScopedAssessment::digest`]).
    ///
    /// The scope is rebuilt from the replayed laws, targets and scores and compared with the
    /// retained digest; only an equal one binds, so an artifact of other laws, another
    /// population or another horizon cannot take the retained record's place.
    ///
    /// # Errors
    /// A retained digest that is not the scope of this assessment.
    pub fn bind_scope(
        mut self,
        retained_digest: &str,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        let rebuilt = ScopedAssessment::of_spec(self.artifact.spec(), self.artifact.identity());
        if rebuilt.digest() != retained_digest {
            return Err(PredictiveAssessmentRefusal::new(
                antecedent_core::reason_code!("quantity_semantics_mismatch"),
                antecedent_validate::predictive_assessment::detail::SCOPE_LAW_MISMATCH,
                "the replayed assessment is not the one whose scope record was retained: its \
                 laws, population, horizon, quantity or scoring rules differ",
            ));
        }
        self.scope = rebuilt;
        Ok(self)
    }

    /// Seal the scope of the replayed laws as its own artifact.
    ///
    /// The assessment this is called on stays as it was: an unbound assessment stays unbound
    /// until [`Self::bind_scope_record`] is given the bytes.
    ///
    /// # Errors
    /// An empty id or an encoding failure.
    pub fn export_scope_record(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, PredictiveAssessmentRefusal> {
        self.artifact
            .export_scope_record(artifact_id)
            .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))
            .and_then(|bytes| {
                crate::analysis::family_container::wrap(SCOPE_KIND, &bytes)
                    .map_err(PredictiveAssessmentRefusal::from_binding)
            })
    }

    /// Bind the independently retained record, then verify its scope against this assessment.
    ///
    /// # Errors
    /// Refuses different bytes or any mismatch reported by [`Self::bind_scope_record`].
    pub fn bind_scope_record_expecting(
        self,
        bytes: &[u8],
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        crate::analysis::family_container::unwrap_expecting(bytes, SCOPE_KIND, retained)
            .map_err(PredictiveAssessmentRefusal::from_binding)?;
        self.bind_scope_record(bytes, ctx)
    }

    /// Bind an assessment consumed from an artifact to an explicit scope record.
    ///
    /// The record must be the scope of these replayed laws. A record for another law,
    /// population, horizon, quantity or scoring rule is refused, and this assessment stays
    /// unbound when it was unbound.
    ///
    /// # Errors
    /// A corrupt record, or a record that is not the scope of this assessment.
    pub fn bind_scope_record(
        mut self,
        bytes: &[u8],
        ctx: &ExecutionContext,
    ) -> Result<Self, PredictiveAssessmentRefusal> {
        let encoding = crate::analysis::family_container::unwrap(bytes, SCOPE_KIND)
            .map_err(PredictiveAssessmentRefusal::from_binding)?;
        let scope = self
            .artifact
            .bind_scope_record(&encoding, ctx)
            .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))?;
        self.scope = scope;
        Ok(self)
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
            .and_then(|bytes| {
                crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)
                    .map_err(PredictiveAssessmentRefusal::from_binding)
            })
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
    #[deprecated(
        since = "3.1.0",
        note = "use expected_score_interval_with_context; removed in 4.0"
    )]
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
        let question = score_interval_question(&self.artifact.identity().digest, query);
        let (scoped, publication) = match ctx {
            Some(ctx) => {
                crate::analysis::supplied_terminal::enter_family(ctx, cell, entry, question)
            }
            None => crate::analysis::supplied_terminal::enter_family_ambient(cell, entry, question),
        }
        .map_err(|error| {
            PredictiveAssessmentRefusal::new(error.code(), error.detail, error.message())
        })?;
        let interval = antecedent_core::numerical_admission::with_context(&scoped, || {
            antecedent_validate::predictive_assessment::expected_score_interval(
                self.spec(),
                self.report(),
                query,
            )
        })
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

// --- canonical identity of the declared inputs ----------------------------------------------

use crate::analysis::supplied_identity::{Canonical, Declaration, variant};
use antecedent_core::CanonicalWriter;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "predictive-assessment";

/// Kind of the study-container node that holds a scope record.
const SCOPE_KIND: &str = "predictive-assessment-scope";

/// A predictive law by its variant and every field.
struct LawIdentity<'a>(&'a ForecastLaw);

impl Canonical for LawIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            ForecastLaw::Gaussian { mean, sd } => {
                variant(out, "gaussian").real(*mean).real(*sd);
            }
            ForecastLaw::Bernoulli { probability } => {
                variant(out, "bernoulli").real(*probability);
            }
            ForecastLaw::Categorical { probabilities } => {
                variant(out, "categorical").reals(probabilities);
            }
            ForecastLaw::FiniteReal { support, probabilities } => {
                variant(out, "finite_real").reals(support).reals(probabilities);
            }
            ForecastLaw::EmpiricalSample { draws } => {
                variant(out, "empirical_sample").reals(draws);
            }
            ForecastLaw::PointEvaluated { log_density, cdf_below, cdf_at } => {
                variant(out, "point_evaluated")
                    .opt_real(*log_density)
                    .real(*cdf_below)
                    .real(*cdf_at);
            }
            ForecastLaw::JointFinite { dimension, atoms, probabilities } => {
                variant(out, "joint_finite")
                    .word(*dimension as u64)
                    .reals(atoms)
                    .reals(probabilities);
            }
            ForecastLaw::JointSample { dimension, draws } => {
                variant(out, "joint_sample").word(*dimension as u64).reals(draws);
            }
        }
    }
}

/// A realized outcome by its variant and value.
struct OutcomeIdentity<'a>(&'a Outcome);

impl Canonical for OutcomeIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            Outcome::Real(value) => {
                variant(out, "real").real(*value);
            }
            Outcome::Category(category) => {
                variant(out, "category").word(u64::from(*category));
            }
            Outcome::Vector(values) => {
                variant(out, "vector").reals(values);
            }
        }
    }
}

/// A declared dependence by its variant and every field, in case order.
struct DependenceIdentity<'a>(&'a DependenceDeclaration);

impl Canonical for DependenceIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        match self.0 {
            DependenceDeclaration::Iid => {
                variant(out, "iid");
            }
            DependenceDeclaration::Serial { time_index, truncation_lag } => {
                variant(out, "serial").words(time_index).word(u64::from(*truncation_lag));
            }
            DependenceDeclaration::Cluster { labels } => {
                variant(out, "cluster").u32s(labels);
            }
        }
    }
}

/// An assessment declaration: the identity digests of its observations, predictors, design and
/// configuration (the digests the sealed assessment carries), and the interval request it
/// declares. A declaration whose design does not resolve is identified by its refusal.
struct SpecIdentity<'a>(&'a PredictiveAssessmentSpec);

impl Canonical for SpecIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let spec = self.0;
        match antecedent_validate::predictive_assessment::legacy_assessment_identity(spec) {
            Ok(identity) => {
                variant(out, "resolved").text(&identity.digest);
            }
            Err(error) => {
                variant(out, "unresolved").text(error.code).text(error.detail);
            }
        }
        match &spec.score_interval {
            Some(request) => {
                out.presence(true).real(request.level).text(&request.method);
            }
            None => {
                out.presence(false);
            }
        }
    }
}

/// The question of one assessment entry under the family `tag`: the declaration.
fn spec_question(tag: &str, spec: &PredictiveAssessmentSpec) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("spec", &SpecIdentity(spec));
    declaration.finish()
}

/// The question of one interval read: the sealed assessment's identity digest and the query.
fn score_interval_question(assessment: &str, query: &ScoreIntervalQuery) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.predictive_assessment.score_interval.v2");
    declaration
        .field("assessment", assessment)
        .field("predictor", &query.predictor)
        .field("reference", &query.reference)
        .field("score", query.score.name())
        .field("level", &query.level);
    declaration.finish()
}

/// The question of a scalar scoring entry: its real inputs in order and its flag, if it has one.
fn scalar_question(entry: &str, values: &[f64], flag: Option<bool>) -> [u8; 32] {
    let mut declaration = Declaration::new(&format!("antecedent.predictive_assessment.{entry}.v2"));
    declaration.field("values", values).field("flag", &flag);
    declaration.finish()
}

/// The question of one case score: the score, the CRPS form, the law and the outcome.
fn case_question(
    kind: ScoreKind,
    form: EnsembleCrpsForm,
    law: &ForecastLaw,
    outcome: &Outcome,
) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.predictive_assessment.proper_score_case.v2");
    declaration
        .field("score", kind.name())
        .field("form", form.name())
        .field("law", &LawIdentity(law))
        .field("outcome", &OutcomeIdentity(outcome));
    declaration.finish()
}

/// The question of one energy score: the row-major atoms, their weights, the dimension and the
/// realized vector.
fn energy_question(atoms: &[f64], weights: &[f64], dimension: usize, y: &[f64]) -> [u8; 32] {
    let mut declaration =
        Declaration::new("antecedent.predictive_assessment.proper_score_energy.v2");
    declaration
        .field("atoms", atoms)
        .field("weights", weights)
        .field("dimension", &dimension)
        .field("y", y);
    declaration.finish()
}

/// The question of one variance of a mean: the differences in case order, the declared
/// dependence and the cluster labels, if any.
fn variance_question(
    differences: &[f64],
    dependence: &DependenceDeclaration,
    cluster: Option<&[u32]>,
) -> [u8; 32] {
    let mut declaration =
        Declaration::new("antecedent.predictive_assessment.score_difference_variance.v2");
    declaration
        .field("differences", differences)
        .field("dependence", &DependenceIdentity(dependence))
        .field("cluster", &cluster.map(<[u32]>::to_vec));
    declaration.finish()
}

/// The question of one drift diagnostic: both windows in order and the bin count.
fn drift_question(reference: &[f64], comparison: &[f64], bins: usize) -> [u8; 32] {
    let mut declaration =
        Declaration::new("antecedent.predictive_assessment.distribution_drift_diagnostic.v2");
    declaration.field("reference", reference).field("comparison", comparison).field("bins", &bins);
    declaration.finish()
}

fn publish_predictive<T>(
    ctx: &ExecutionContext,
    cell: crate::planner::lowered::ProgramCell,
    entry: &'static str,
    question: [u8; 32],
    value: Result<T, PredictiveAssessmentError>,
) -> Result<T, PredictiveAssessmentError> {
    let (_scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx, cell, entry, question,
    )
    .map_err(|refusal| PredictiveAssessmentError {
        code: refusal.code(),
        detail: refusal.detail,
        message: refusal.message().to_owned(),
    })?;
    publication.finish(value)
}

/// [`publish_predictive`] for a computation that reads the context scoped to the program.
fn publish_predictive_in<T>(
    ctx: &ExecutionContext,
    cell: crate::planner::lowered::ProgramCell,
    entry: &'static str,
    question: [u8; 32],
    compute: impl FnOnce(&ExecutionContext) -> Result<T, PredictiveAssessmentError>,
) -> Result<T, PredictiveAssessmentError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx, cell, entry, question,
    )
    .map_err(|refusal| PredictiveAssessmentError {
        code: refusal.code(),
        detail: refusal.detail,
        message: refusal.message().to_owned(),
    })?;
    publication.finish(compute(&scoped))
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
        scalar_question("proper_score_crps_gaussian", &[mean, sd, y], None),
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
        scalar_question("proper_score_log_gaussian", &[mean, sd, y], None),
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
        scalar_question("proper_score_brier", &[probability], Some(outcome)),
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
        case_question(kind, form, law, outcome),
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
        energy_question(atoms, weights, dimension, y),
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
        variance_question(differences, dependence, cluster),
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
    publish_predictive_in(
        ctx,
        crate::planner::lowered::ProgramCell::PredictiveCalibrationDiagnostics,
        "calibration_diagnostics",
        spec_question("antecedent.predictive_assessment.calibration_diagnostics.v2", spec),
        |scoped| antecedent_validate::predictive_assessment::assess_predictive_laws(spec, scoped),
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
        drift_question(reference, comparison, bins),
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
    let encoding = crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)
        .map_err(PredictiveAssessmentRefusal::from_binding)?;
    PredictiveAssessmentArtifact::from_bytes_with_limits(&encoding, expected, limits, ctx)
        .map(|artifact| {
            // An artifact that carries its scope attests for exactly the law, population,
            // horizon, quantity and scores it names. One written without a scope attests
            // nothing for a use that names a law. Replaying the laws does not supply a scope;
            // only an explicit scope record or a retained scope digest does.
            let scope = artifact
                .scope()
                .cloned()
                .unwrap_or_else(|| ScopedAssessment::unbound(artifact.spec(), artifact.identity()));
            PreparedPredictiveAssessment { artifact, scope }
        })
        .map_err(|error| PredictiveAssessmentRefusal::from_artifact(&error))
}

/// [`consume_predictive_assessment_artifact`], admitting only the artifact the consumer
/// retained: the bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`consume_predictive_assessment_artifact`], and `external_binding_mismatch` when the bytes
/// are not the retained artifact.
pub fn consume_predictive_assessment_artifact_expecting(
    bytes: &[u8],
    retained: &antecedent_io::RetainedArtifactIdentity,
    expected: Option<&AssessmentIdentity>,
    limits: PredictiveAssessmentConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<PreparedPredictiveAssessment, PredictiveAssessmentRefusal> {
    crate::analysis::family_container::unwrap_expecting(bytes, FAMILY_KIND, retained)
        .map_err(PredictiveAssessmentRefusal::from_binding)?;
    consume_predictive_assessment_artifact(bytes, expected, limits, ctx)
}

#[cfg(test)]
mod question_tests {
    use super::*;

    #[test]
    fn the_scoring_questions_read_every_input() {
        let base = scalar_question("proper_score_crps_gaussian", &[0.0, 1.0, 0.5], None);
        assert_eq!(base, scalar_question("proper_score_crps_gaussian", &[0.0, 1.0, 0.5], None));
        assert_ne!(base, scalar_question("proper_score_crps_gaussian", &[0.0, 1.0, 0.75], None));
        assert_ne!(base, scalar_question("proper_score_log_gaussian", &[0.0, 1.0, 0.5], None));
        assert_ne!(
            scalar_question("proper_score_brier", &[0.5], Some(true)),
            scalar_question("proper_score_brier", &[0.5], Some(false))
        );

        let law = ForecastLaw::Gaussian { mean: 0.0, sd: 1.0 };
        let case = case_question(
            ScoreKind::Crps,
            EnsembleCrpsForm::EmpiricalLaw,
            &law,
            &Outcome::Real(0.5),
        );
        assert_eq!(
            case,
            case_question(
                ScoreKind::Crps,
                EnsembleCrpsForm::EmpiricalLaw,
                &law,
                &Outcome::Real(0.5)
            )
        );
        assert_ne!(
            case,
            case_question(
                ScoreKind::Log,
                EnsembleCrpsForm::EmpiricalLaw,
                &law,
                &Outcome::Real(0.5)
            )
        );
        assert_ne!(
            case,
            case_question(ScoreKind::Crps, EnsembleCrpsForm::Fair, &law, &Outcome::Real(0.5))
        );
        assert_ne!(
            case,
            case_question(
                ScoreKind::Crps,
                EnsembleCrpsForm::EmpiricalLaw,
                &ForecastLaw::Gaussian { mean: 0.0, sd: 2.0 },
                &Outcome::Real(0.5)
            )
        );
        assert_ne!(
            case,
            case_question(
                ScoreKind::Crps,
                EnsembleCrpsForm::EmpiricalLaw,
                &law,
                &Outcome::Real(0.6)
            )
        );
    }

    #[test]
    fn the_vector_and_window_questions_read_every_input() {
        let energy = energy_question(&[0.0, 1.0], &[1.0], 2, &[0.5, 0.5]);
        assert_eq!(energy, energy_question(&[0.0, 1.0], &[1.0], 2, &[0.5, 0.5]));
        assert_ne!(energy, energy_question(&[0.0, 1.5], &[1.0], 2, &[0.5, 0.5]));
        assert_ne!(energy, energy_question(&[0.0, 1.0], &[1.0], 2, &[0.5, 0.6]));

        let variance = variance_question(&[0.1, 0.2], &DependenceDeclaration::Iid, None);
        assert_eq!(variance, variance_question(&[0.1, 0.2], &DependenceDeclaration::Iid, None));
        assert_ne!(variance, variance_question(&[0.1, 0.3], &DependenceDeclaration::Iid, None));
        assert_ne!(
            variance,
            variance_question(
                &[0.1, 0.2],
                &DependenceDeclaration::Cluster { labels: vec![0, 1] },
                None
            )
        );
        assert_ne!(
            variance,
            variance_question(&[0.1, 0.2], &DependenceDeclaration::Iid, Some(&[0, 1]))
        );

        let drift = drift_question(&[0.0, 1.0], &[0.5, 1.5], 4);
        assert_eq!(drift, drift_question(&[0.0, 1.0], &[0.5, 1.5], 4));
        assert_ne!(drift, drift_question(&[0.0, 1.0], &[0.5, 1.5], 5));
        assert_ne!(drift, drift_question(&[0.0, 1.0], &[0.5, 1.6], 4));
    }

    #[test]
    fn the_interval_question_reads_the_assessment_and_the_query() {
        let query = |level: f64| ScoreIntervalQuery {
            predictor: "a".to_owned(),
            reference: None,
            score: ScoreKind::Crps,
            level,
        };
        let base = score_interval_question("d1", &query(0.9));
        assert_eq!(base, score_interval_question("d1", &query(0.9)));
        assert_ne!(base, score_interval_question("d2", &query(0.9)));
        assert_ne!(base, score_interval_question("d1", &query(0.95)));
    }

    #[test]
    fn other_bytes_are_refused_before_the_assessment_artifact_is_read() {
        let bytes = b"not an assessment artifact";
        let ctx = ExecutionContext::for_tests(1);
        let limits = PredictiveAssessmentConsumeLimits::default();
        let other = antecedent_io::RetainedArtifactIdentity::of_bytes(b"other");
        let refused =
            consume_predictive_assessment_artifact_expecting(bytes, &other, None, limits, &ctx)
                .unwrap_err();
        assert_eq!(refused.code, "external_binding_mismatch");
        assert!(
            refused
                .message
                .contains(antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL),
            "{refused}"
        );

        let same = antecedent_io::RetainedArtifactIdentity::of_bytes(bytes);
        let decoded =
            consume_predictive_assessment_artifact_expecting(bytes, &same, None, limits, &ctx)
                .unwrap_err();
        assert_ne!(decoded.code, "external_binding_mismatch");
    }
}
