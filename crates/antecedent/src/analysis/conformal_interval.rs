//! Conformal intervals for a predictive law as a facade object: split and rolling calibration,
//! an adaptive variant for dependent sequences, weighted calibration with declared weights, and
//! conformalized quantiles, each stating the exchangeability or dependence premise it rests on.
//!
//! The interval arithmetic lives in [`antecedent_validate::conformal_interval`]; this module
//! routes a request through it and adds the evidence rules around it:
//!
//! * **Calibration observations are held out of the fit.** The calibration observations and
//!   what the law was fitted on come from the evidence ledger's row-level observation
//!   identities ([`crate::analysis::predictive_assessment::observation_keys_from_ledger`] and
//!   [`crate::analysis::predictive_assessment::fit_declaration_from_ledger`]). A shared
//!   observation is refused, and so is an overlap the ledger cannot decide: calibrating on
//!   fitting rows makes the interval too narrow with no signal in the result.
//! * **A fixed predictor.** The predictor is the mean (or the quantiles) a law declares; a law
//!   that retains draws and declares no mean is read through them, and the interval labels the
//!   predictor as empirical. A law that has neither is refused by name.
//! * **Admission by declaration.** The calibration laws and the test laws are
//!   [`DeclaredLaw`]s (the declared-law type of the result-law module, for native, provider and
//!   composed laws alike). They are admitted when their declarations agree on the quantity
//!   coordinate and on the predictor chain, not when they are one law. Where the population or
//!   the regime differs, or the predictor chains differ, the missing premise is an assumption:
//!   the refusal names it and [`declare_conformal_assumption`] declares it on the test laws, and
//!   the interval lists it as an obligation. A difference no assumption bridges (the variable,
//!   role, horizon, functional, units or conditioning) is refused with its premise and supply.
//! * **Standing from its own measurement only.** The interval is reported as `not_measured`
//!   unless a [`CoverageRecord`] at its own coordinate ([`coverage_coordinate`]) is supplied.
//!   A scoped assessment of the law, offered through [`AssessmentOffer`], is checked against the
//!   law, population and horizon it names and is recorded as an attestation about the law; it
//!   never sets or raises the standing of the interval.
//!
//! # Composition
//!
//! A law produced by another compiled route enters as the [`DeclaredLaw`] that route published,
//! with the origin it declares. The interval reads nothing else of the route that produced it.
//! The reading and the regime the test laws declare are the reading and the regime of the
//! interval, and the unit the variant publishes under is its [`measurement`]
//! ([`PreparedConformalInterval::measurement`]).
//!
//! [`measurement`]: PreparedConformalInterval::measurement
//!
//! # Artifact
//!
//! [`PreparedConformalInterval::export`] writes `conformal_interval_v1`;
//! [`consume_conformal_interval_artifact`] recalibrates from the stored values and refuses a
//! stored interval that does not replay, an overlap between the calibration and fitting
//! observations, and, when the consumer retained the identity independently, a consistently
//! resealed interval of another law or other observations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_contract::{CoverageRecord, ProviderObjectIdentity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::IoError;
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::conformal_interval_artifact::{
    ConformalIntervalArtifact, ConformalIntervalRecord,
};
use antecedent_stats::result_law::{OperationOrigin, Regime};
use antecedent_validate::conformal_admission::{
    Admission, ConformalAssumption, PredictorSource, admit, declare_assumption, premise_obligation,
};
use antecedent_validate::conformal_interval::{
    ConformalIntervalError, calibrate, check_calibration_disjoint, detail, law_values,
};
use antecedent_validate::predictive_assessment::{
    AssessmentUse, PredictiveAssessmentError, PredictorLaws, ScopedAssessment,
    forecast_law_to_result_law, predictor_law_declaration,
};

use crate::analysis::predictive_assessment::rolling_cases_from_ledger;
use crate::analysis::supplied_identity::Declaration;
use crate::analysis::supplied_terminal::{enter_family, family_measurement, family_unit};
use crate::planner::lowered::ProgramCell;

pub use antecedent_stats::conformal::{ConformalPremise, CoverageBound};
pub use antecedent_stats::result_law::{DeclaredLaw, LawDeclaration, ResultLaw};
pub use antecedent_validate::conformal_admission::{
    ConformalAssumption as ConformalIntervalAssumption, PredictorSource as ConformalPredictor,
};
pub use antecedent_validate::conformal_interval::{
    AdaptiveSummary, ConformalMethod, ConformalOutcome, ConformalVariant, IntervalBounds,
    IntervalShape, LawValues,
};
pub use antecedent_validate::predictive_assessment::{
    FitDeclaration, ObservationKey, PredictiveTarget, ProviderIdentity,
};

/// One refusal as plain data: registered reason code, namespaced detail and the explanation of
/// what was refused and what would support it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConformalIntervalRefusal {
    /// Registered runtime reason code.
    pub code: &'static str,
    /// Namespaced detail, `conformal_interval.<rule>` or `predictive_assessment.<rule>`.
    pub detail: String,
    /// What was refused and what would support it.
    pub message: String,
}

impl ConformalIntervalRefusal {
    fn from_interval(error: &ConformalIntervalError) -> Self {
        Self { code: error.code, detail: error.detail.to_owned(), message: error.message.clone() }
    }

    fn from_assessment(error: &PredictiveAssessmentError) -> Self {
        Self {
            code: error.reason_code(),
            detail: error.detail().to_owned(),
            message: error.message.clone(),
        }
    }

    fn from_io(error: &IoError) -> Self {
        match error {
            IoError::Refused { code, message } => {
                let (detail, rest) = message
                    .split_once(": ")
                    .filter(|(head, _)| head.starts_with("conformal_interval."))
                    .unwrap_or((detail::INVALID_ARTIFACT, message.as_str()));
                Self { code: *code, detail: detail.to_owned(), message: rest.to_owned() }
            }
            other => Self {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: detail::INVALID_ARTIFACT.to_owned(),
                message: other.to_string(),
            },
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::from_interval(&ConformalIntervalError::invalid(message))
    }
}

impl std::fmt::Display for ConformalIntervalRefusal {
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

impl std::error::Error for ConformalIntervalRefusal {}

impl From<ConformalIntervalError> for ConformalIntervalRefusal {
    fn from(error: ConformalIntervalError) -> Self {
        Self::from_interval(&error)
    }
}

impl From<PredictiveAssessmentError> for ConformalIntervalRefusal {
    fn from(error: PredictiveAssessmentError) -> Self {
        Self::from_assessment(&error)
    }
}

impl From<IoError> for ConformalIntervalRefusal {
    fn from(error: IoError) -> Self {
        Self::from_io(&error)
    }
}

impl From<ConformalIntervalRefusal> for IoError {
    fn from(refusal: ConformalIntervalRefusal) -> Self {
        Self::Refused {
            code: refusal.code,
            message: format!("{}: {}", refusal.detail, refusal.message),
        }
    }
}

impl From<ConformalIntervalRefusal> for crate::CausalError {
    fn from(refusal: ConformalIntervalRefusal) -> Self {
        Self::Serialization(refusal.into())
    }
}

// -- law inputs -----------------------------------------------------------------------------

/// The provider identity of the law-declaration module for a provider object declared through
/// the provider contract: the five identity fields, converted at the boundary, so one provider
/// object is named by one value whichever crate declared it.
#[must_use]
pub fn provider_identity_from_contract(identity: &ProviderObjectIdentity) -> ProviderIdentity {
    ProviderIdentity {
        provider_id: identity.provider_id.clone(),
        object_id: identity.object_id.clone(),
        version_id: identity.version_id.clone(),
        snapshot_id: identity.snapshot_id.clone(),
        request_id: identity.request_id.clone(),
    }
}

/// The provider digest a [`LawDeclaration`] carries for a provider object declared through the
/// provider contract.
#[must_use]
pub fn provider_digest_from_contract(identity: &ProviderObjectIdentity) -> SemanticDigest {
    provider_identity_from_contract(identity).digest()
}

/// The per-case laws of a native or provider predictor, each as the declared law of its case.
///
/// The declaration is read from what the predictor declares, so an assessment of the same
/// predictor is bound to the same identity, and the origin is the form the predictor's laws
/// have: each law declares the operations of its form.
///
/// # Errors
/// A predictor whose laws have no result-law form (unordered categorical, point-evaluated or
/// joint finite laws), a callback source and a malformed law.
pub fn declared_laws_of_predictor(
    predictor: &PredictorLaws,
) -> Result<Vec<DeclaredLaw>, ConformalIntervalRefusal> {
    let declaration = predictor_law_declaration(predictor)?;
    predictor
        .laws
        .iter()
        .map(|law| {
            let result = forecast_law_to_result_law(law)?;
            DeclaredLaw::new(result, declaration.clone(), OperationOrigin::Form)
                .map_err(|error| ConformalIntervalRefusal::invalid(error.to_string()))
        })
        .collect()
}

/// Declare an assumption on the test laws of an interval: each law is re-declared with a derived
/// identity and the obligation of the assumption, bound to the calibration laws. The interval
/// then lists the obligation with the premise of its variant.
///
/// # Errors
/// A law that cannot be re-declared (never for a law an interval admitted).
pub fn declare_conformal_assumption(
    assumption: ConformalAssumption,
    calibration: &[DeclaredLaw],
    test: &[DeclaredLaw],
) -> Result<Vec<DeclaredLaw>, ConformalIntervalRefusal> {
    declare_assumption(assumption, calibration, test)
        .map_err(|error| ConformalIntervalRefusal::invalid(error.to_string()))
}

// -- the request ----------------------------------------------------------------------------

/// A conformal interval as declared.
#[derive(Clone, Debug)]
pub struct ConformalIntervalSpec {
    /// The quantity, horizon, population and units the interval is about.
    pub target: PredictiveTarget,
    /// The laws of the calibration cases, fixed before their outcomes, in time order for the
    /// rolling, weighted and adaptive methods.
    pub calibration: Vec<DeclaredLaw>,
    /// The ledger identity of each calibration observation (see
    /// [`crate::analysis::predictive_assessment::observation_keys_from_ledger`]).
    pub calibration_keys: Vec<ObservationKey>,
    /// The realised outcome of each calibration observation, drawn from retained evidence.
    pub outcomes: Vec<f64>,
    /// What the law was fitted on (see
    /// [`crate::analysis::predictive_assessment::fit_declaration_from_ledger`]).
    pub fit: FitDeclaration,
    /// The laws of the cases an interval is wanted for. They need declarations compatible with
    /// those of the calibration laws, not the same identity (see [`ConformalAssumption`]).
    pub test: Vec<DeclaredLaw>,
    /// The method and its declared parameters.
    pub method: ConformalMethod,
    /// The miscoverage level, strictly inside `(0, 1)`; the interval is at level `1 - alpha`.
    pub alpha: f64,
}

/// An assessment offered for the law the interval applies to.
#[derive(Clone, Copy, Debug)]
pub struct AssessmentOffer<'a> {
    /// The scoped assessment record.
    pub record: &'a ScopedAssessment,
    /// The predictor of the record whose assessment is offered.
    pub predictor: &'a str,
}

/// What may annotate an interval: a coverage record and an assessment of the law.
#[derive(Clone, Copy, Debug, Default)]
pub struct IntervalAnnotations<'a> {
    /// A coverage record at the interval's own coordinate ([`coverage_coordinate`]). Without
    /// one the interval's calibration is `not_measured`.
    pub coverage_record: Option<&'a CoverageRecord>,
    /// A scoped assessment of the law. It is rejected unless it is bound to this law and names
    /// this population, horizon and quantity, and it never changes the standing.
    pub assessment: Option<AssessmentOffer<'a>>,
}

// -- standing -------------------------------------------------------------------------------

/// The measurement standing of an interval's coverage.
#[derive(Clone, Debug, PartialEq)]
pub enum IntervalStanding {
    /// No completed coverage record exists at the interval's coordinate.
    NotMeasured,
    /// A completed coverage record was measured at the interval's coordinate, construction and
    /// level.
    Measured {
        /// Identity of the record.
        record_id: String,
        /// The nominal level it was measured at.
        nominal_level: f64,
    },
    /// A completed record exists for this coordinate and construction at another level, so the
    /// interval lies outside what was measured.
    OutsideMeasuredScope {
        /// Identity of the record.
        record_id: String,
        /// The nominal level it was measured at.
        nominal_level: f64,
    },
}

impl IntervalStanding {
    /// Stable `snake_case` label.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::NotMeasured => "not_measured",
            Self::Measured { .. } => "measured",
            Self::OutsideMeasuredScope { .. } => "outside_measured_scope",
        }
    }
}

/// The coordinate at which an interval's coverage is a property: the construction and the
/// premise it rests on. A coverage record is about one coordinate and says nothing about
/// another.
#[must_use]
pub fn coverage_coordinate(variant: ConformalVariant, premise: ConformalPremise) -> String {
    format!("conformal_interval|{}|{}", variant.name(), premise.label())
}

/// The interval construction a coverage record is measured for.
#[must_use]
pub fn coverage_construction(variant: ConformalVariant) -> String {
    format!("conformal_interval.{}", variant.name())
}

/// Annotate an interval with the coverage record at its coordinate.
///
/// As for a composed interval, calibration annotates and never withholds: with no record, or a
/// wired but unmeasured one, the standing is `not_measured`. A record for another coordinate or
/// construction is a mismatched request and is refused.
fn annotate_standing(
    coordinate: &str,
    construction: &str,
    level: f64,
    record: Option<&CoverageRecord>,
) -> Result<IntervalStanding, ConformalIntervalRefusal> {
    let Some(record) = record else {
        return Ok(IntervalStanding::NotMeasured);
    };
    let code = antecedent_core::reason_code!("quantity_semantics_mismatch");
    if record.coordinate_id != coordinate {
        return Err(ConformalIntervalRefusal {
            code,
            detail: antecedent_core::reason_details::joint_law_propagation::COVERAGE_RECORD_COORDINATE_MISMATCH
                .to_owned(),
            message: format!(
                "coverage record `{}` was measured at coordinate `{}`, not `{coordinate}`; \
                 measure coverage at this coordinate, or report the interval as not measured",
                record.record_id, record.coordinate_id
            ),
        });
    }
    if record.construction != construction {
        return Err(ConformalIntervalRefusal {
            code,
            detail: antecedent_core::reason_details::joint_law_propagation::COVERAGE_RECORD_CONSTRUCTION_MISMATCH
                .to_owned(),
            message: format!(
                "coverage record `{}` was measured for construction `{}`, not `{construction}`",
                record.record_id, record.construction
            ),
        });
    }
    if !(record.nominal_level.is_finite()
        && 0.0 < record.nominal_level
        && record.nominal_level < 1.0)
    {
        return Err(ConformalIntervalRefusal::invalid(
            "the record's nominal level is a probability strictly between zero and one",
        ));
    }
    if !record.measured {
        return Ok(IntervalStanding::NotMeasured);
    }
    let stored = (record.record_id.clone(), record.nominal_level);
    if (record.nominal_level - level).abs() <= 1e-12 {
        Ok(IntervalStanding::Measured { record_id: stored.0, nominal_level: stored.1 })
    } else {
        Ok(IntervalStanding::OutsideMeasuredScope { record_id: stored.0, nominal_level: stored.1 })
    }
}

// -- the report -----------------------------------------------------------------------------

/// What a scoped assessment attested for the law an interval applies to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssessmentAttestation {
    /// The predictor whose assessment was offered.
    pub predictor: String,
    /// The identity digest of the assessment.
    pub assessment_digest: String,
    /// The digest of the scoped record.
    pub record_digest: String,
    /// The names of the scoring rules the assessment computed.
    pub scores: Vec<String>,
}

/// The intervals, the premise they rest on and their standing.
#[derive(Clone, Debug, PartialEq)]
pub struct ConformalIntervalReport {
    /// The calibrated result: the intervals, the premise, the calibration count and rank, and
    /// the coverage bounds the premise supports.
    pub outcome: ConformalOutcome,
    /// The quantity, horizon, population and units the intervals are about.
    pub target: PredictiveTarget,
    /// The identity of the law the intervals apply to: the identity of the test laws.
    pub law_identity: SemanticDigest,
    /// The identity of the calibration laws.
    pub calibration_identity: SemanticDigest,
    /// The fixed predictor every law was read through.
    pub predictor: PredictorSource,
    /// The reading the test laws declare, as its name.
    pub reading: String,
    /// The identity of the regime the test laws declare.
    pub regime: SemanticDigest,
    /// The obligations the interval stands on, as kind and digest: the premise of its variant
    /// and every assumption declared on the test laws.
    pub obligations: Vec<(String, SemanticDigest)>,
    /// The coverage level, `1 - alpha`.
    pub level: f64,
    /// The measurement standing of the coverage.
    pub standing: IntervalStanding,
    /// The coordinate at which a coverage record would measure this interval.
    pub coordinate: String,
    /// The construction a coverage record would be measured for.
    pub construction: String,
    /// The scoped assessment offered for the law, when one was and it attested.
    pub assessment: Option<AssessmentAttestation>,
}

impl ConformalIntervalReport {
    /// One interval per test law, in order.
    #[must_use]
    pub fn intervals(&self) -> &[IntervalBounds] {
        &self.outcome.intervals
    }

    /// The premise the intervals rest on, as a sentence, with the limit on what is claimed.
    #[must_use]
    pub fn assumption(&self) -> String {
        format!("{}; conditional coverage is not claimed", self.outcome.assumption())
    }
}

// -- the prepared interval ------------------------------------------------------------------

/// A calibrated conformal interval: the report, its identity and its replay artifact.
#[derive(Clone, Debug)]
pub struct PreparedConformalInterval {
    artifact: ConformalIntervalArtifact,
    report: ConformalIntervalReport,
}

impl PreparedConformalInterval {
    /// Calibrate the declared method on the calibration cases and build the intervals.
    ///
    /// # Errors
    /// Calibration and fitting observations that overlap or whose overlap cannot be decided; a
    /// law that does not declare the operation the method needs; calibration and test laws of
    /// different identities; an assessment offered for another law, population, horizon or
    /// quantity; a coverage record for another coordinate or construction; a method the
    /// request does not meet; an exceeded limit or a cancellation.
    pub fn calibrate(
        spec: &ConformalIntervalSpec,
        annotations: &IntervalAnnotations<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ConformalIntervalRefusal> {
        let rows = spec.calibration.len();
        if spec.outcomes.len() != rows || spec.calibration_keys.len() != rows {
            return Err(ConformalIntervalRefusal::invalid(format!(
                "{rows} calibration laws, {} outcomes and {} observation identities; one \
                 outcome and one identity per law is required",
                spec.outcomes.len(),
                spec.calibration_keys.len()
            )));
        }
        check_calibration_disjoint(&spec.fit, &spec.calibration_keys)?;
        let variant = spec.method.variant();
        let admission = admit(variant, &spec.calibration, &spec.test)
            .map_err(|refusal| ConformalIntervalRefusal::from_interval(&refusal.to_error()))?;
        let assessment = annotations
            .assessment
            .map(|offer| {
                let claim = AssessmentUse {
                    law_identity: &admission.test_identity,
                    target: &spec.target,
                    score: None,
                };
                offer.record.attest(offer.predictor, &claim).map(|scope| AssessmentAttestation {
                    predictor: scope.predictor.clone(),
                    assessment_digest: offer.record.assessment_digest().to_owned(),
                    record_digest: offer.record.digest(),
                    scores: scope.scores.iter().map(|score| score.name().to_owned()).collect(),
                })
            })
            .transpose()?;
        let mut record = declared_record(spec, &admission, annotations.coverage_record);
        let question = program_question(&record)?;
        let (scoped, publication) = enter_family(ctx, cell_of(variant), EVALUATOR, question)
            .map_err(|error| unit_gate(&error))?;
        let computed = (|| {
            record.calibration = law_values(&spec.calibration, &spec.method, &scoped)?;
            record.test = law_values(&spec.test, &spec.method, &scoped)?;
            let outcome = calibrate(
                &spec.method,
                spec.alpha,
                &record.calibration,
                &spec.outcomes,
                &record.test,
                &scoped,
            )?;
            Self::assemble(record, outcome, assessment, &admission)
        })();
        publication.finish(computed)
    }

    /// Calibrate using the training and test sources recorded for each rolling origin.
    /// Calibration keys must agree with the ledger in the declared order.
    ///
    /// # Errors
    /// As [`Self::calibrate`], an unusable rolling source or a calibration order mismatch.
    pub fn calibrate_rolling(
        mut spec: ConformalIntervalSpec,
        ledger: &EvidenceLedger,
        source: SourceId,
        annotations: &IntervalAnnotations<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ConformalIntervalRefusal> {
        let cases = rolling_cases_from_ledger(ledger, source).map_err(|error| {
            let detail = match error.code {
                "evidence_double_counted" => detail::CALIBRATION_OVERLAPS_FIT,
                "evidence_overlap_unknown" => detail::OVERLAP_UNDECIDED,
                _ => {
                    return ConformalIntervalRefusal {
                        code: error.code,
                        detail: error.detail,
                        message: error.message,
                    };
                }
            };
            ConformalIntervalRefusal {
                code: error.code,
                detail: detail.to_owned(),
                message: error.message,
            }
        })?;
        if spec.calibration_keys != cases.observations {
            return Err(ConformalIntervalRefusal::invalid(
                "calibration must follow the rolling source's test observation order",
            ));
        }
        spec.fit = cases.fit;
        Self::calibrate(&spec, annotations, ctx)
    }

    fn assemble(
        record: ConformalIntervalRecord,
        outcome: ConformalOutcome,
        assessment: Option<AssessmentAttestation>,
        admission: &Admission,
    ) -> Result<Self, ConformalIntervalRefusal> {
        let coordinate = coverage_coordinate(outcome.variant, outcome.premise);
        let construction = coverage_construction(outcome.variant);
        let level = 1.0 - record.alpha;
        let standing =
            annotate_standing(&coordinate, &construction, level, record.coverage_record.as_ref())?;
        let report = ConformalIntervalReport {
            outcome: outcome.clone(),
            target: record.target.clone(),
            law_identity: admission.test_identity,
            calibration_identity: admission.calibration_identity,
            predictor: admission.predictor,
            reading: record.reading.clone(),
            regime: record.regime,
            obligations: record.obligations.clone(),
            level,
            standing,
            coordinate,
            construction,
            assessment,
        };
        let artifact = ConformalIntervalArtifact::seal(record, outcome)
            .map_err(|error| ConformalIntervalRefusal::from_io(&error))?;
        Ok(Self { artifact, report })
    }

    /// What the measurement records say about the interval's variant: the interval is published
    /// under the unit of the variant it was calibrated by, and says nothing of another.
    #[must_use]
    pub fn measurement(&self) -> crate::support::Measurement {
        family_measurement(cell_of(self.report.outcome.variant))
    }

    /// The support unit the interval was published under.
    #[must_use]
    pub fn unit(&self) -> &'static str {
        family_unit(cell_of(self.report.outcome.variant)).as_str()
    }

    /// The intervals, their premise, count, rank and standing.
    #[must_use]
    pub fn report(&self) -> &ConformalIntervalReport {
        &self.report
    }

    /// What the interval was calibrated from.
    #[must_use]
    pub fn record(&self) -> &ConformalIntervalRecord {
        self.artifact.record()
    }

    /// The identity digest of the interval: the digest a consumer retains to bind a stored
    /// interval to the law and observations it was calibrated from.
    #[must_use]
    pub fn identity(&self) -> &str {
        self.artifact.identity()
    }

    /// Serialize the portable `conformal_interval_v1` artifact.
    ///
    /// # Errors
    /// An empty identifier or an encoding failure.
    pub fn export(&self, artifact_id: &str) -> Result<Vec<u8>, ConformalIntervalRefusal> {
        self.artifact
            .to_bytes(artifact_id)
            .map_err(|error| ConformalIntervalRefusal::from_io(&error))
    }
}

/// The cell of the program an interval of `variant` runs as: one unit per variant, because the
/// guarantee, the premise and the evidence of each differ.
#[must_use]
pub(crate) const fn cell_of(variant: ConformalVariant) -> ProgramCell {
    match variant {
        ConformalVariant::Split => ProgramCell::ConformalSplitInterval,
        ConformalVariant::Rolling => ProgramCell::ConformalRollingInterval,
        ConformalVariant::Weighted => ProgramCell::ConformalWeightedInterval,
        ConformalVariant::Adaptive => ProgramCell::ConformalAdaptiveInterval,
        ConformalVariant::ConformalizedQuantile => ProgramCell::ConformalizedQuantileInterval,
    }
}

/// The evaluator of the interval programs.
const EVALUATOR: &str = "conformal_interval::PreparedConformalInterval::calibrate";
/// The evaluator of the replay of a stored interval.
const REPLAY_EVALUATOR: &str = "conformal_interval::consume_conformal_interval_artifact";
/// The domain tag of the question of an interval program.
const QUESTION_TAG: &str = "antecedent.conformal_interval.program.v1";

fn unit_gate(error: &antecedent_core::NotSupported) -> ConformalIntervalRefusal {
    ConformalIntervalRefusal {
        code: error.code(),
        detail: detail::UNIT_NOT_SUPPORTED.to_owned(),
        message: error.to_string(),
    }
}

/// The question of the program: the declared inputs of the interval, read before any value.
fn program_question(
    record: &ConformalIntervalRecord,
) -> Result<[u8; 32], ConformalIntervalRefusal> {
    let inputs =
        record.program_question().map_err(|error| ConformalIntervalRefusal::from_io(&error))?;
    Ok(Declaration::new(QUESTION_TAG).field("inputs", &inputs).finish())
}

// The declared Gaussian convenience call publishes the same split program
// but returns only its bounds. No replay artifact leaves this entry point.
pub(super) fn fixed_split(
    law: &DeclaredLaw,
    target: PredictiveTarget,
    outcomes: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<ConformalOutcome, ConformalIntervalRefusal> {
    let record = fixed_split_record(law, target, outcomes, alpha)?;
    let question = program_question(&record)?;
    let (scoped, publication) =
        enter_family(ctx, cell_of(ConformalVariant::Split), EVALUATOR, question)
            .map_err(|error| unit_gate(&error))?;
    publication.finish(fixed_split_outcome(law, &record, &scoped).map_err(Into::into))
}

/// The record of a request before any value is read: its declared inputs and what admission
/// established.
fn declared_record(
    spec: &ConformalIntervalSpec,
    admission: &Admission,
    coverage_record: Option<&CoverageRecord>,
) -> ConformalIntervalRecord {
    let first = &spec.test[0];
    let declaration = first.declaration();
    let reading = declaration.reading().kind().name().to_owned();
    let regime = declaration
        .coordinates()
        .column(0)
        .map_or_else(|| Regime::observed().identity(), |column| column.regime().identity());
    let premise = match &spec.method {
        ConformalMethod::Split | ConformalMethod::ConformalizedQuantile { .. } => {
            ConformalPremise::ExchangeableFixedPredictor
        }
        ConformalMethod::Rolling { distances, .. }
        | ConformalMethod::Weighted { distances, .. } => {
            ConformalPremise::DeclaredWeights { distances_declared: distances.is_some() }
        }
        ConformalMethod::Adaptive { .. } => ConformalPremise::BoundedStepLongRunFrequency,
    };
    let mut obligations: Vec<(String, SemanticDigest)> =
        admission.assumed.iter().map(|o| (o.kind().to_owned(), *o.digest())).collect();
    let stated = premise_obligation(premise, &admission.calibration_identity);
    obligations.push((stated.kind().to_owned(), *stated.digest()));
    obligations.sort();
    obligations.dedup();
    ConformalIntervalRecord {
        method: spec.method.clone(),
        alpha: spec.alpha,
        law_identity: admission.test_identity,
        declaration: declaration_digest(declaration),
        calibration_identity: admission.calibration_identity,
        predictor: admission.predictor,
        reading,
        regime,
        obligations,
        target: spec.target.clone(),
        calibration: LawValues::Means(Vec::new()),
        outcomes: spec.outcomes.clone(),
        calibration_keys: spec.calibration_keys.clone(),
        fit: spec.fit.clone(),
        test: LawValues::Means(Vec::new()),
        calibration_law_digests: content_digests(&spec.calibration),
        test_law_digests: content_digests(&spec.test),
        coverage_record: coverage_record.cloned(),
    }
}

// Content is independent of the declaration. Match the bit framing used by
// ResultLaw::encode, including negative zero, before sharing a digest.
fn same_content(a: &DeclaredLaw, b: &DeclaredLaw) -> bool {
    fn bits(x: &[f64], y: &[f64]) -> bool {
        x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits())
    }
    match (a.law(), b.law()) {
        (ResultLaw::Gaussian(x), ResultLaw::Gaussian(y)) => {
            x.basis() == y.basis()
                && bits(x.mean(), y.mean())
                && bits(x.covariance(), y.covariance())
        }
        (ResultLaw::Moments(x), ResultLaw::Moments(y)) => {
            bits(x.mean(), y.mean()) && bits(x.covariance(), y.covariance())
        }
        (ResultLaw::Table(x), ResultLaw::Table(y)) => {
            bits(x.support(), y.support()) && bits(x.probabilities(), y.probabilities())
        }
        (ResultLaw::LocationScale(x), ResultLaw::LocationScale(y)) => {
            x.location().to_bits() == y.location().to_bits()
                && x.scale().to_bits() == y.scale().to_bits()
                && x.degrees_of_freedom().to_bits() == y.degrees_of_freedom().to_bits()
        }
        (ResultLaw::Draws(x), ResultLaw::Draws(y)) => {
            x.dimension() == y.dimension()
                && x.alignment() == y.alignment()
                && bits(x.values(), y.values())
                && match (x.weights(), y.weights()) {
                    (None, None) => true,
                    (Some(a), Some(b)) => bits(a, b),
                    _ => false,
                }
        }
        _ => false,
    }
}

fn content_digests(laws: &[DeclaredLaw]) -> Vec<SemanticDigest> {
    let mut digests = Vec::with_capacity(laws.len());
    for run in laws.chunk_by(same_content) {
        digests.extend(std::iter::repeat_n(run[0].content_digest(), run.len()));
    }
    digests
}

/// The digest of a law declaration: the value an artifact carries for it.
fn declaration_digest(declaration: &LawDeclaration) -> SemanticDigest {
    use antecedent_core::{CanonicalEncode, CanonicalWriter};
    let mut writer = CanonicalWriter::new("antecedent.conformal_interval.declaration.v1");
    declaration.encode(&mut writer);
    SemanticDigest::from_bytes(writer.finish())
}

// These synthetic identities depend only on the index and domain tag. Retain
// at most 16,384 keys, in lazily populated blocks. No observations, user
// keys, outcomes or laws are stored. Partial blocks use the scalar path.
fn fixed_split_keys(rows: usize) -> Vec<ObservationKey> {
    use std::sync::OnceLock;
    const BLOCK: usize = 64;
    static BLOCKS: [OnceLock<[ObservationKey; BLOCK]>; 256] = [const { OnceLock::new() }; 256];

    fn key(index: usize) -> ObservationKey {
        ObservationKey::from_bytes(
            antecedent_core::CanonicalWriter::new("antecedent.declared_law.calibration")
                .word(index as u64)
                .finish(),
        )
    }

    let mut keys = Vec::with_capacity(rows);
    for (i, slot) in BLOCKS.iter().take(rows / BLOCK).enumerate() {
        keys.extend_from_slice(slot.get_or_init(|| std::array::from_fn(|j| key(i * BLOCK + j))));
    }
    keys.extend((keys.len()..rows).map(key));
    keys
}

// Admission and the declared metadata depend on a single law. Expand only
// the ordered record fields used by the v1 program question.
fn fixed_split_record(
    law: &DeclaredLaw,
    target: PredictiveTarget,
    outcomes: &[f64],
    alpha: f64,
) -> Result<ConformalIntervalRecord, ConformalIntervalError> {
    let n = outcomes.len();
    let calibration_keys = fixed_split_keys(n);
    check_calibration_disjoint(&FitDeclaration::NotFitted, &calibration_keys)?;
    let test = std::slice::from_ref(law);
    let calibration = if n == 0 { &[][..] } else { test };
    let admission = admit(ConformalVariant::Split, calibration, test).map_err(|r| r.to_error())?;
    let template = ConformalIntervalSpec {
        target,
        calibration: Vec::new(),
        calibration_keys: Vec::new(),
        outcomes: Vec::new(),
        fit: FitDeclaration::NotFitted,
        test: test.to_vec(),
        method: ConformalMethod::Split,
        alpha,
    };
    let mut record = declared_record(&template, &admission, None);
    record.calibration_keys = calibration_keys;
    record.outcomes = outcomes.to_vec();
    record.calibration_law_digests = vec![record.test_law_digests[0]; n];
    Ok(record)
}

fn fixed_split_outcome(
    law: &DeclaredLaw,
    record: &ConformalIntervalRecord,
    ctx: &ExecutionContext,
) -> Result<ConformalOutcome, ConformalIntervalError> {
    let calibration = antecedent_validate::conformal_interval::fixed_split_values(
        law,
        record.outcomes.len(),
        ctx,
    )?;
    let test = law_values(std::slice::from_ref(law), &record.method, ctx)?;
    calibrate(&record.method, record.alpha, &calibration, &record.outcomes, &test, ctx)
}

/// Replay a decoded artifact as the program its declared inputs lower to, and publish it.
fn replay(
    bytes: &[u8],
    expected: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    // The bytes are decoded under the caller's context first, so the declared inputs are known
    // before the program is entered; the program then recalibrates under its own scope.
    let decoded = ConformalIntervalArtifact::from_bytes(bytes, expected, ctx)
        .map_err(|error| ConformalIntervalRefusal::from_io(&error))?;
    let variant = decoded.outcome().variant;
    let question = program_question(decoded.record())?;
    let (scoped, publication) = enter_family(ctx, cell_of(variant), REPLAY_EVALUATOR, question)
        .map_err(|error| unit_gate(&error))?;
    let replayed = ConformalIntervalArtifact::from_bytes(bytes, expected, &scoped)
        .map_err(|error| ConformalIntervalRefusal::from_io(&error))
        .and_then(report_of);
    publication.finish(replayed)
}

fn report_of(
    artifact: ConformalIntervalArtifact,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    let record = artifact.record().clone();
    let outcome = artifact.outcome().clone();
    let level = 1.0 - record.alpha;
    let coordinate = coverage_coordinate(outcome.variant, outcome.premise);
    let construction = coverage_construction(outcome.variant);
    let standing =
        annotate_standing(&coordinate, &construction, level, record.coverage_record.as_ref())?;
    let report = ConformalIntervalReport {
        outcome,
        target: record.target.clone(),
        law_identity: record.law_identity,
        calibration_identity: record.calibration_identity,
        predictor: record.predictor,
        reading: record.reading.clone(),
        regime: record.regime,
        obligations: record.obligations.clone(),
        level,
        standing,
        coordinate,
        construction,
        assessment: None,
    };
    Ok(PreparedConformalInterval { artifact, report })
}

/// Consume a `conformal_interval_v1` artifact by recalibrating from its stored values, as the
/// program of the variant it stores.
///
/// `expected` is an interval identity the caller retained independently of the bytes
/// ([`PreparedConformalInterval::identity`]): a consistently resealed artifact of another law or
/// other observations is refused. The coverage record stored with the interval is checked
/// against the interval's own coordinate again, and the standing is derived from it; an
/// assessment offered when the interval was made is not part of the artifact.
///
/// # Errors
/// Corruption, another version, a changed seal, calibration and fitting observations that
/// overlap, a changed identity, a stored interval that does not replay, a byte count above
/// the byte ceiling or memory limit of the context, and in a release build the support gate of
/// the variant's unit.
pub fn consume_conformal_interval_artifact(
    bytes: &[u8],
    expected: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    replay(bytes, expected, ctx)
}

/// [`consume_conformal_interval_artifact`], admitting only the artifact the consumer retained:
/// the bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`consume_conformal_interval_artifact`], and `external_binding_mismatch` when the bytes
/// are not the retained artifact.
pub fn consume_conformal_interval_artifact_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    antecedent_io::load_expecting(bytes, retained, |bytes| {
        consume_conformal_interval_artifact(bytes, None, ctx)
    })
}

/// [`consume_conformal_interval_artifact`], requiring the interval identity the consumer holds
/// independently of the bytes and admitting only the artifact the consumer retained.
///
/// # Errors
/// As [`consume_conformal_interval_artifact_expecting`], and a refusal when the identity is not
/// `expected`.
pub fn consume_conformal_interval_artifact_with_identity_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    expected: &str,
    ctx: &ExecutionContext,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    antecedent_io::load_expecting(bytes, retained, |bytes| {
        consume_conformal_interval_artifact(bytes, Some(expected), ctx)
    })
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConformalSplitInterval,
    states: "Over what range does the outcome of each test case lie with the stated coverage, from a split conformal calibration of declared laws? Estimand: One interval per test case: marginal coverage of at least one minus alpha over the calibration and test draw, finite sample, when the calibration and test scores are exchangeable and the predictor was fixed without the calibration rows; conditional coverage is not \
        claimed. Graph: Not applicable: the laws are declared, not derived. Scope: The \
        population, regime and horizon the test laws declare; the calibration laws need \
        declarations compatible with them (the same quantity coordinate and the same predictor \
        chain), and a difference of population, regime or predictor is carried as an obligation \
        the interval lists, with exchangeability of the scores (an assumption declared on the test laws when the populations differ). NOT inherited: any assessment of the laws, the standing \
        of the coverage (measured only from a coverage record at the interval's own \
        coordinate), conditional coverage, and a calibration that overlaps what the laws were \
        fitted on; a law with no declared or retained-draw predictor, a difference no \
        assumption bridges and an overlap with the fit each refuse. Publishes an interval; \
        nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::conformal_interval::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::conformal_interval::OPERATION_NOT_DECLARED,
        antecedent_core::reason_details::conformal_interval::LAW_NOT_SCALAR,
        antecedent_core::reason_details::conformal_interval::INVALID_REQUEST,
        antecedent_core::reason_details::conformal_interval::CALIBRATION_OVERLAPS_FIT,
        antecedent_core::reason_details::conformal_interval::OVERLAP_UNDECIDED,
        antecedent_core::reason_details::conformal_interval::LAW_IDENTITY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::REPLAY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT,
        antecedent_core::reason_details::conformal_interval::RESOURCE_LIMIT_EXCEEDED,
        antecedent_core::reason_details::conformal_interval::CANCELLED,
        antecedent_core::reason_details::conformal_interval::UNIT_NOT_SUPPORTED,
    ],
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConformalRollingInterval,
    states: "Over what range does the next outcome lie, from a conformal calibration of declared laws that weights the latest rows? Estimand: One interval per test case: marginal coverage up to a gap computed from the window weights and the declared distances, or not computed; conditional coverage is not \
        claimed. Graph: Not applicable: the laws are declared, not derived. Scope: The \
        population, regime and horizon the test laws declare; the calibration laws need \
        declarations compatible with them (the same quantity coordinate and the same predictor \
        chain), and a difference of population, regime or predictor is carried as an obligation \
        the interval lists, with the declared window weights. NOT inherited: any assessment of the laws, the standing \
        of the coverage (measured only from a coverage record at the interval's own \
        coordinate), conditional coverage, and a calibration that overlaps what the laws were \
        fitted on; a law with no declared or retained-draw predictor, a difference no \
        assumption bridges and an overlap with the fit each refuse. Publishes an interval; \
        nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::conformal_interval::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::conformal_interval::OPERATION_NOT_DECLARED,
        antecedent_core::reason_details::conformal_interval::LAW_NOT_SCALAR,
        antecedent_core::reason_details::conformal_interval::INVALID_REQUEST,
        antecedent_core::reason_details::conformal_interval::CALIBRATION_OVERLAPS_FIT,
        antecedent_core::reason_details::conformal_interval::OVERLAP_UNDECIDED,
        antecedent_core::reason_details::conformal_interval::LAW_IDENTITY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::REPLAY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT,
        antecedent_core::reason_details::conformal_interval::RESOURCE_LIMIT_EXCEEDED,
        antecedent_core::reason_details::conformal_interval::CANCELLED,
        antecedent_core::reason_details::conformal_interval::UNIT_NOT_SUPPORTED,
    ],
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConformalWeightedInterval,
    states: "Over what range does the outcome of each test case lie, from a conformal calibration of declared laws under declared weights that relate the calibration rows to the test population? Estimand: One interval per test case: marginal coverage up to a gap computed from the declared weights and distances, or not computed; conditional coverage is not \
        claimed. Graph: Not applicable: the laws are declared, not derived. Scope: The \
        population, regime and horizon the test laws declare; the calibration laws need \
        declarations compatible with them (the same quantity coordinate and the same predictor \
        chain), and a difference of population, regime or predictor is carried as an obligation \
        the interval lists, with the declared weights, which supply the difference of population. NOT inherited: any assessment of the laws, the standing \
        of the coverage (measured only from a coverage record at the interval's own \
        coordinate), conditional coverage, and a calibration that overlaps what the laws were \
        fitted on; a law with no declared or retained-draw predictor, a difference no \
        assumption bridges and an overlap with the fit each refuse. Publishes an interval; \
        nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::conformal_interval::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::conformal_interval::OPERATION_NOT_DECLARED,
        antecedent_core::reason_details::conformal_interval::LAW_NOT_SCALAR,
        antecedent_core::reason_details::conformal_interval::INVALID_REQUEST,
        antecedent_core::reason_details::conformal_interval::CALIBRATION_OVERLAPS_FIT,
        antecedent_core::reason_details::conformal_interval::OVERLAP_UNDECIDED,
        antecedent_core::reason_details::conformal_interval::LAW_IDENTITY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::REPLAY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT,
        antecedent_core::reason_details::conformal_interval::RESOURCE_LIMIT_EXCEEDED,
        antecedent_core::reason_details::conformal_interval::CANCELLED,
        antecedent_core::reason_details::conformal_interval::UNIT_NOT_SUPPORTED,
    ],
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConformalAdaptiveInterval,
    states: "Over what range does the next outcome of a dependent sequence lie, from an adaptive conformal calibration of declared laws? Estimand: One interval per test case: a long-run frequency of misses within a bound set by the step size, with no distributional assumption; conditional coverage is not \
        claimed. Graph: Not applicable: the laws are declared, not derived. Scope: The \
        population, regime and horizon the test laws declare; the calibration laws need \
        declarations compatible with them (the same quantity coordinate and the same predictor \
        chain), and a difference of population, regime or predictor is carried as an obligation \
        the interval lists, with a bounded step of the level over the sequence. NOT inherited: any assessment of the laws, the standing \
        of the coverage (measured only from a coverage record at the interval's own \
        coordinate), conditional coverage, and a calibration that overlaps what the laws were \
        fitted on; a law with no declared or retained-draw predictor, a difference no \
        assumption bridges and an overlap with the fit each refuse. Publishes an interval; \
        nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::conformal_interval::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::conformal_interval::OPERATION_NOT_DECLARED,
        antecedent_core::reason_details::conformal_interval::LAW_NOT_SCALAR,
        antecedent_core::reason_details::conformal_interval::INVALID_REQUEST,
        antecedent_core::reason_details::conformal_interval::CALIBRATION_OVERLAPS_FIT,
        antecedent_core::reason_details::conformal_interval::OVERLAP_UNDECIDED,
        antecedent_core::reason_details::conformal_interval::LAW_IDENTITY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::REPLAY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT,
        antecedent_core::reason_details::conformal_interval::RESOURCE_LIMIT_EXCEEDED,
        antecedent_core::reason_details::conformal_interval::CANCELLED,
        antecedent_core::reason_details::conformal_interval::UNIT_NOT_SUPPORTED,
    ],
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::ConformalizedQuantileInterval,
    states: "Over what range does the outcome of each test case lie, from the declared quantile band of a law widened by the conformal rank of its scores? Estimand: One interval per test case: marginal coverage of at least one minus alpha, finite sample, when the scores are exchangeable and the quantile predictor was fixed without the calibration rows; conditional coverage is not \
        claimed. Graph: Not applicable: the laws are declared, not derived. Scope: The \
        population, regime and horizon the test laws declare; the calibration laws need \
        declarations compatible with them (the same quantity coordinate and the same predictor \
        chain), and a difference of population, regime or predictor is carried as an obligation \
        the interval lists, with exchangeability of the scores (an assumption declared on the test laws when the populations differ). NOT inherited: any assessment of the laws, the standing \
        of the coverage (measured only from a coverage record at the interval's own \
        coordinate), conditional coverage, and a calibration that overlaps what the laws were \
        fitted on; a law with no declared or retained-draw predictor, a difference no \
        assumption bridges and an overlap with the fit each refuse. Publishes an interval; \
        nothing beyond the estimand and scope is claimed.",
    refuses: [
        antecedent_core::reason_details::conformal_interval::ASSUMPTION_REQUIRED,
        antecedent_core::reason_details::conformal_interval::OPERATION_NOT_DECLARED,
        antecedent_core::reason_details::conformal_interval::LAW_NOT_SCALAR,
        antecedent_core::reason_details::conformal_interval::INVALID_REQUEST,
        antecedent_core::reason_details::conformal_interval::CALIBRATION_OVERLAPS_FIT,
        antecedent_core::reason_details::conformal_interval::OVERLAP_UNDECIDED,
        antecedent_core::reason_details::conformal_interval::LAW_IDENTITY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::REPLAY_MISMATCH,
        antecedent_core::reason_details::conformal_interval::INVALID_ARTIFACT,
        antecedent_core::reason_details::conformal_interval::RESOURCE_LIMIT_EXCEEDED,
        antecedent_core::reason_details::conformal_interval::CANCELLED,
        antecedent_core::reason_details::conformal_interval::UNIT_NOT_SUPPORTED,
    ],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(level: f64, measured: bool, coordinate: &str) -> CoverageRecord {
        CoverageRecord {
            record_id: "coverage:split".to_owned(),
            coordinate_id: coordinate.to_owned(),
            construction: coverage_construction(ConformalVariant::Split),
            nominal_level: level,
            measured,
        }
    }

    fn coordinate() -> String {
        coverage_coordinate(ConformalVariant::Split, ConformalPremise::ExchangeableFixedPredictor)
    }

    #[test]
    fn no_record_and_an_unmeasured_record_leave_the_interval_not_measured() {
        let (c, k) = (coordinate(), coverage_construction(ConformalVariant::Split));
        assert_eq!(annotate_standing(&c, &k, 0.8, None).unwrap(), IntervalStanding::NotMeasured);
        let wired = record(0.8, false, &c);
        assert_eq!(
            annotate_standing(&c, &k, 0.8, Some(&wired)).unwrap(),
            IntervalStanding::NotMeasured
        );
    }

    #[test]
    fn a_measured_record_at_the_coordinate_and_level_is_measured_and_another_level_is_outside() {
        let (c, k) = (coordinate(), coverage_construction(ConformalVariant::Split));
        let measured = record(0.8, true, &c);
        assert_eq!(annotate_standing(&c, &k, 0.8, Some(&measured)).unwrap().label(), "measured");
        assert_eq!(
            annotate_standing(&c, &k, 0.9, Some(&measured)).unwrap().label(),
            "outside_measured_scope"
        );
    }

    #[test]
    fn a_record_for_another_coordinate_is_refused() {
        let (c, k) = (coordinate(), coverage_construction(ConformalVariant::Split));
        let other =
            record(0.8, true, "conformal_interval|adaptive|bounded_step_long_run_frequency");
        let refusal = annotate_standing(&c, &k, 0.8, Some(&other)).unwrap_err();
        assert_eq!(refusal.code, "quantity_semantics_mismatch");
    }
}
