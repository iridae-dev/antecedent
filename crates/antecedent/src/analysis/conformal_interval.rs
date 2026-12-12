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
//! * **Declared operations only.** A law that does not declare the mean (or the quantile) the
//!   method needs is refused by name; nothing is approximated from a sample or from another
//!   operation.
//! * **One law.** The calibration laws and the test laws are laws of one identity, read from a
//!   [`LawDeclaration`] (the identity type of the result-law module, for native and provider
//!   laws alike), and the interval reports that identity.
//! * **Standing from its own measurement only.** The interval is reported as `not_measured`
//!   unless a [`CoverageRecord`] at its own coordinate ([`coverage_coordinate`]) is supplied.
//!   A scoped assessment of the law, offered through [`AssessmentOffer`], is checked against the
//!   law, population and horizon it names and is recorded as an attestation about the law; it
//!   never sets or raises the standing of the interval.
//!
//! # Composition
//!
//! A law produced by another compiled route enters through [`ComposedLaw`]: its result law and
//! its declaration. [`CaseLaws::from_composed`] collects the laws of the calibration cases (or of
//! the test cases) and checks that they share one identity.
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

use antecedent_contract::{CoverageRecord, ProviderObjectIdentity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::IoError;
use antecedent_io::conformal_interval_artifact::{ConformalIntervalArtifact, ConformalIntervalRecord};
use antecedent_validate::conformal_interval::{
    ConformalIntervalError, calibrate, check_calibration_disjoint, detail, law_values,
};
use antecedent_validate::predictive_assessment::{
    AssessmentUse, PredictiveAssessmentError, PredictorLaws, ScopedAssessment,
    forecast_law_to_result_law, predictor_law_declaration,
};

pub use antecedent_stats::conformal::{ConformalPremise, CoverageBound};
pub use antecedent_stats::result_law::{LawDeclaration, ResultLaw};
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
        Self {
            code: error.code,
            detail: error.detail.to_owned(),
            message: error.message.clone(),
        }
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

/// A law produced by another compiled route, by its result law and its declaration.
///
/// The conformal route reads nothing else of the route that produced the law: a nowcast, a
/// reconciled or a stacked law enters through this trait and is given an interval from the
/// operations its result law declares. The declaration names the law's identity (its
/// coordinates, provider, intervention and the evidence it was fitted on), and a derived law
/// carries a declaration of its own.
pub trait ComposedLaw {
    /// The result law of one case.
    fn law(&self) -> &ResultLaw;

    /// The declaration the law's identity is read from.
    fn declaration(&self) -> &LawDeclaration;
}

/// A result law with its declaration.
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredLaw {
    law: ResultLaw,
    declaration: LawDeclaration,
}

impl DeclaredLaw {
    /// A law under its declaration.
    #[must_use]
    pub fn new(law: ResultLaw, declaration: LawDeclaration) -> Self {
        Self { law, declaration }
    }
}

impl ComposedLaw for DeclaredLaw {
    fn law(&self) -> &ResultLaw {
        &self.law
    }

    fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }
}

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

/// The laws of a set of cases, all of one identity.
#[derive(Clone, Debug)]
pub struct CaseLaws {
    declaration: LawDeclaration,
    identity: SemanticDigest,
    laws: Vec<ResultLaw>,
}

impl CaseLaws {
    /// Laws under one declaration.
    ///
    /// # Errors
    /// No laws.
    pub fn new(
        declaration: LawDeclaration,
        laws: Vec<ResultLaw>,
    ) -> Result<Self, ConformalIntervalRefusal> {
        let Some(first) = laws.first() else {
            return Err(ConformalIntervalRefusal::invalid("a set of cases needs at least one law"));
        };
        let identity = first.law_identity(&declaration);
        if laws.iter().any(|law| law.law_identity(&declaration) != identity) {
            return Err(identity_mismatch("the laws of the cases are not of one form"));
        }
        Ok(Self { declaration, identity, laws })
    }

    /// The laws of the cases of a composed route, one per case.
    ///
    /// # Errors
    /// No cases, or cases that are not laws of one identity.
    pub fn from_composed<L: ComposedLaw>(cases: &[L]) -> Result<Self, ConformalIntervalRefusal> {
        let Some(first) = cases.first() else {
            return Err(ConformalIntervalRefusal::invalid("a set of cases needs at least one law"));
        };
        let declaration = first.declaration().clone();
        let identity = first.law().law_identity(&declaration);
        let mut laws = Vec::with_capacity(cases.len());
        for (index, case) in cases.iter().enumerate() {
            if case.law().law_identity(case.declaration()) != identity {
                return Err(identity_mismatch(&format!(
                    "case {index} is a law of another identity than case 0"
                )));
            }
            laws.push(case.law().clone());
        }
        Ok(Self { declaration, identity, laws })
    }

    /// The per-case laws of a native or provider predictor, as result laws.
    ///
    /// The declaration is read from what the predictor declares, so an assessment of the same
    /// predictor is bound to the same identity.
    ///
    /// # Errors
    /// A predictor whose laws have no result-law form (unordered categorical, point-evaluated
    /// or joint finite laws), a callback source and a malformed law.
    pub fn from_predictor(predictor: &PredictorLaws) -> Result<Self, ConformalIntervalRefusal> {
        let declaration = predictor_law_declaration(predictor)?;
        let laws = predictor
            .laws
            .iter()
            .map(forecast_law_to_result_law)
            .collect::<Result<Vec<_>, _>>()?;
        Self::new(declaration, laws)
    }

    /// The identity of the laws.
    #[must_use]
    pub fn identity(&self) -> &SemanticDigest {
        &self.identity
    }

    /// The declaration the identity is read from.
    #[must_use]
    pub fn declaration(&self) -> &LawDeclaration {
        &self.declaration
    }

    /// The laws, one per case.
    #[must_use]
    pub fn laws(&self) -> &[ResultLaw] {
        &self.laws
    }

    /// The number of cases.
    #[must_use]
    pub fn len(&self) -> usize {
        self.laws.len()
    }

    /// Whether there are no cases (never true for a constructed set).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.laws.is_empty()
    }
}

fn identity_mismatch(message: &str) -> ConformalIntervalRefusal {
    ConformalIntervalRefusal::from_interval(&ConformalIntervalError::new(
        antecedent_core::reason_code!("quantity_semantics_mismatch"),
        detail::LAW_IDENTITY_MISMATCH,
        format!("{message}; an interval is calibrated and applied for one law"),
    ))
}

// -- the request ----------------------------------------------------------------------------

/// A conformal interval as declared.
#[derive(Clone, Debug)]
pub struct ConformalIntervalSpec {
    /// The quantity, horizon, population and units the interval is about.
    pub target: PredictiveTarget,
    /// The laws of the calibration cases, fixed before their outcomes, in time order for the
    /// rolling, weighted and adaptive methods.
    pub calibration: CaseLaws,
    /// The ledger identity of each calibration observation (see
    /// [`crate::analysis::predictive_assessment::observation_keys_from_ledger`]).
    pub calibration_keys: Vec<ObservationKey>,
    /// The realised outcome of each calibration observation, drawn from retained evidence.
    pub outcomes: Vec<f64>,
    /// What the law was fitted on (see
    /// [`crate::analysis::predictive_assessment::fit_declaration_from_ledger`]).
    pub fit: FitDeclaration,
    /// The laws of the cases an interval is wanted for, of the identity of the calibration laws.
    pub test: CaseLaws,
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
    if !(record.nominal_level.is_finite() && 0.0 < record.nominal_level && record.nominal_level < 1.0)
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
    /// The identity of the law the intervals apply to.
    pub law_identity: SemanticDigest,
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
        if spec.calibration.identity != spec.test.identity {
            return Err(identity_mismatch(
                "the calibration laws and the test laws are not laws of one identity",
            ));
        }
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
        let identity = spec.calibration.identity;
        let assessment = annotations
            .assessment
            .map(|offer| {
                let claim = AssessmentUse {
                    law_identity: &identity,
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
        let calibration = law_values(spec.calibration.laws(), &spec.method, ctx)?;
        let test = law_values(spec.test.laws(), &spec.method, ctx)?;
        let outcome = calibrate(&spec.method, spec.alpha, &calibration, &spec.outcomes, &test, ctx)?;
        let coordinate = coverage_coordinate(outcome.variant, outcome.premise);
        let construction = coverage_construction(outcome.variant);
        let level = 1.0 - spec.alpha;
        let standing =
            annotate_standing(&coordinate, &construction, level, annotations.coverage_record)?;
        let record = ConformalIntervalRecord {
            method: spec.method.clone(),
            alpha: spec.alpha,
            law_identity: identity,
            declaration: declaration_digest(&spec.calibration.declaration),
            target: spec.target.clone(),
            calibration,
            outcomes: spec.outcomes.clone(),
            calibration_keys: spec.calibration_keys.clone(),
            fit: spec.fit.clone(),
            test,
            calibration_law_digests: spec
                .calibration
                .laws()
                .iter()
                .map(ResultLaw::content_digest)
                .collect(),
            test_law_digests: spec.test.laws().iter().map(ResultLaw::content_digest).collect(),
            coverage_record: annotations.coverage_record.cloned(),
        };
        let report = ConformalIntervalReport {
            outcome: outcome.clone(),
            target: spec.target.clone(),
            law_identity: identity,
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

/// The digest of a law declaration: the value an artifact carries for it.
fn declaration_digest(declaration: &LawDeclaration) -> SemanticDigest {
    use antecedent_core::{CanonicalEncode, CanonicalWriter};
    let mut writer = CanonicalWriter::new("antecedent.conformal_interval.declaration.v1");
    declaration.encode(&mut writer);
    SemanticDigest::from_bytes(writer.finish())
}

/// Consume a `conformal_interval_v1` artifact by recalibrating from its stored values.
///
/// `expected` is an interval identity the caller retained independently of the bytes
/// ([`PreparedConformalInterval::identity`]): a consistently resealed artifact of another law or
/// other observations is refused. The coverage record stored with the interval is checked
/// against the interval's own coordinate again, and the standing is derived from it; an
/// assessment offered when the interval was made is not part of the artifact.
///
/// # Errors
/// Corruption, another version, a changed seal, calibration and fitting observations that
/// overlap, a changed identity, a stored interval that does not replay, or a byte count above
/// the byte ceiling or memory limit of the context.
pub fn consume_conformal_interval_artifact(
    bytes: &[u8],
    expected: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<PreparedConformalInterval, ConformalIntervalRefusal> {
    let artifact = ConformalIntervalArtifact::from_bytes(bytes, expected, ctx)
        .map_err(|error| ConformalIntervalRefusal::from_io(&error))?;
    let record = artifact.record();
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
        level,
        standing,
        coordinate,
        construction,
        assessment: None,
    };
    Ok(PreparedConformalInterval { artifact, report })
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
        assert_eq!(
            annotate_standing(&c, &k, 0.8, Some(&measured)).unwrap().label(),
            "measured"
        );
        assert_eq!(
            annotate_standing(&c, &k, 0.9, Some(&measured)).unwrap().label(),
            "outside_measured_scope"
        );
    }

    #[test]
    fn a_record_for_another_coordinate_is_refused() {
        let (c, k) = (coordinate(), coverage_construction(ConformalVariant::Split));
        let other = record(0.8, true, "conformal_interval|adaptive|bounded_step_long_run_frequency");
        let refusal = annotate_standing(&c, &k, 0.8, Some(&other)).unwrap_err();
        assert_eq!(refusal.code, "quantity_semantics_mismatch");
    }
}
