//! The scope an assessment covers, bound to the identity of the law it assessed.
//!
//! A calibration assessment of a law is evidence about that law, for the population, horizon,
//! quantity and scoring rules it names, and about nothing else. [`ScopedAssessment`] is that
//! statement: for each predictor it holds the law identity (the one identity type of the
//! result-law module, read from a [`LawDeclaration`]), the target the laws are about and the
//! scores and dependence design the assessment used. [`ScopedAssessment::attest`] is the check
//! a consumer runs: a use for another law identity, population, horizon or quantity is refused
//! with a typed registered refusal, and a use is never widened to a neighbouring horizon or a
//! sub-population.
//!
//! # Identity of a predictor's laws
//!
//! [`predictor_law_declaration`] builds the declaration from what the predictor says about
//! itself: its source (a native model label or the provider's object identity), the quantity,
//! population, horizon and units it predicts, the family of its laws and the observations it
//! was fitted on. A predictor states no regime, so its laws are declared as laws of outcomes in
//! the observed regime (the observational reading). The evidence is declared from the fit
//! declaration: an undeclared fit is undeclared evidence. No parameter and no draw enters the
//! identity, so redrawing or re-parameterising a law under one declaration keeps it, while a law
//! fitted on other evidence has another.
//!
//! # Which laws have a form
//!
//! [`forecast_law_to_result_law`] converts a per-case [`ForecastLaw`] to the result-law type:
//! a Gaussian law is a Gaussian form with a declared-model basis, a Bernoulli law is an ordered
//! two-point table, a finite real law is the ordered scalar table, and a sample or joint sample
//! is a draw set. Those arms are unchanged. An unordered categorical law declares mass and
//! sampling and no ordered CDF, and a joint finite law is a table of atom tuples; neither is
//! the ordered scalar table, so both stay case statements and this conversion refuses them. A
//! point-evaluated law stays on the scoring path: it states the density and the distribution
//! function at one observed outcome. An operation that needs a result law (a law identity, a
//! conformal interval) refuses those three, with a typed refusal.
//!
//! # Records from before a law identity was bound
//!
//! A record with no law identity ([`ScopedAssessment::unbound`]) attests nothing for a use that
//! names a law: the check refuses it as unbound and never reads it as matching.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, SemanticDigest, reason_code};
use antecedent_stats::result_law::{
    AlignmentKey, Basis, ColumnCoordinate, Coordinates, DrawsLaw, GaussianLaw, LawDeclaration,
    LawEvidence, LawParts, NormalityBasis, ProviderSource, QuantityCoordinates, Reading, Regime,
    ResultLaw, Subject, TableLaw,
};

use super::assess::PredictiveAssessmentSpec;
use super::design::dependence_label;
use super::identity::AssessmentIdentity;
use super::law::{
    ForecastLaw, Horizon, LawSource, PredictiveTarget, PredictorLaws, ProviderIdentity,
};
use super::overlap::FitDeclaration;
use super::refusal::{PredictiveAssessmentError, detail, invalid, refuse, unsupported};
use super::score::ScoreKind;

const DECLARATION_TAG: &str = "antecedent.predictive_assessment.law_declaration.v1";
const PART_TAG: &str = "antecedent.predictive_assessment.law_part.v1";
const PROVIDER_TAG: &str = "antecedent.predictive_assessment.provider_identity.v1";
const RECORD_TAG: &str = "antecedent.predictive_assessment.scope_record.v1";

fn part(field: &str, fill: impl FnOnce(&mut CanonicalWriter)) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(PART_TAG);
    writer.text(field);
    fill(&mut writer);
    SemanticDigest::from_bytes(writer.finish())
}

fn horizon_part(horizon: Horizon) -> SemanticDigest {
    part("horizon", |writer| {
        match horizon {
            Horizon::Contemporaneous => writer.word(0),
            Horizon::Steps(steps) => writer.word(1).word(u64::from(steps)),
        };
    })
}

impl ProviderIdentity {
    /// The digest of the five identity fields: the provider spelling every crate compares.
    ///
    /// This is the value a [`LawDeclaration`] carries as its provider, so a provider law is
    /// named by one digest whichever crate's type declared it. A type that declares the same
    /// five fields converts to [`ProviderIdentity`] at its boundary and gets the same digest.
    #[must_use]
    pub fn digest(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(PROVIDER_TAG);
        writer
            .text(&self.provider_id)
            .text(&self.object_id)
            .text(&self.version_id)
            .text(&self.snapshot_id)
            .text(&self.request_id);
        SemanticDigest::from_bytes(writer.finish())
    }
}

fn law_error(error: &antecedent_stats::result_law::ResultLawError) -> PredictiveAssessmentError {
    invalid(detail::INVALID_LAW, format!("the law has no valid result-law form: {error}"))
}

/// The result-law form of one per-case forecast law.
///
/// A Gaussian law becomes a Gaussian form whose normality basis is a declared model law; a
/// Bernoulli law becomes an ordered two-point table; an exact finite real law becomes the
/// ordered scalar table; an equally weighted sample and a joint sample become draw sets with
/// no alignment to any other set. Those results are unchanged.
///
/// An unordered categorical law and a joint finite law are refused here. The categorical law
/// declares mass and sampling and no ordered CDF or quantile, and the joint law is atom tuples
/// with their masses. The ordered scalar table is a different law, and this function does not
/// place either on it. A point-evaluated law is refused here and stays on the scoring path: it
/// states evaluations at one observed outcome.
///
/// # Errors
/// `invalid_argument` for a law that is not well formed, and `route_not_supported` with detail
/// `predictive_assessment.no_result_law_form` for a case this function does not convert.
#[doc(hidden)]
pub fn forecast_law_to_result_law(
    law: &ForecastLaw,
) -> Result<ResultLaw, PredictiveAssessmentError> {
    law.validate()?;
    match law {
        ForecastLaw::Gaussian { mean, sd } => {
            GaussianLaw::new(vec![*mean], &[sd * sd], NormalityBasis::DeclaredModelLaw)
                .map(ResultLaw::Gaussian)
                .map_err(|error| law_error(&error))
        }
        ForecastLaw::Bernoulli { probability } => {
            TableLaw::new(vec![0.0, 1.0], vec![1.0 - probability, *probability])
                .map(ResultLaw::Table)
                .map_err(|error| law_error(&error))
        }
        ForecastLaw::FiniteReal { support, probabilities } => {
            TableLaw::new(support.clone(), probabilities.clone())
                .map(ResultLaw::Table)
                .map_err(|error| law_error(&error))
        }
        ForecastLaw::EmpiricalSample { draws } => {
            DrawsLaw::new(draws.clone(), 1, None, AlignmentKey::Unaligned)
                .map(ResultLaw::Draws)
                .map_err(|error| law_error(&error))
        }
        ForecastLaw::JointSample { dimension, draws } => {
            DrawsLaw::new(draws.clone(), *dimension, None, AlignmentKey::Unaligned)
                .map(ResultLaw::Draws)
                .map_err(|error| law_error(&error))
        }
        ForecastLaw::Categorical { .. } => Err(unsupported(
            detail::NO_RESULT_LAW_FORM,
            "an unordered categorical law declares mass and sampling and no ordered CDF or \
             quantile; it is scored on that path, and it is not placed on the ordered scalar \
             table",
        )),
        ForecastLaw::JointFinite { .. } => Err(unsupported(
            detail::NO_RESULT_LAW_FORM,
            "a joint finite law is atom tuples and their masses, and its marginals are \
             projections of those tuples; the ordered scalar table has no tuples, so the law \
             stays on its scoring path",
        )),
        ForecastLaw::PointEvaluated { .. } => Err(unsupported(
            detail::NO_RESULT_LAW_FORM,
            "a point-evaluated law states the log density and the cumulative probabilities at \
             one observed outcome; it stays on the scoring path",
        )),
    }
}

/// The declaration of the laws one predictor supplies, read from what it declares.
///
/// # Errors
/// A callback source or an incomplete provider identity, a target with a blank field, and a
/// predictor with no laws.
pub fn predictor_law_declaration(
    predictor: &PredictorLaws,
) -> Result<LawDeclaration, PredictiveAssessmentError> {
    predictor.source.validate(&predictor.name)?;
    predictor.target.validate(&format!("predictor `{}`", predictor.name))?;
    let Some(first) = predictor.laws.first() else {
        return Err(invalid(
            detail::INVALID_LAW,
            format!("predictor `{}` supplies no laws, so it has no law identity", predictor.name),
        ));
    };
    let kind = first.kind();
    if predictor.laws.iter().any(|law| law.kind() != kind) {
        return Err(invalid(
            detail::INVALID_LAW,
            format!(
                "predictor `{}` mixes law families across cases; a law identity names one family",
                predictor.name
            ),
        ));
    }
    let target = &predictor.target;
    let coordinates = QuantityCoordinates {
        population: part("population", |w| {
            w.text(&target.population);
        }),
        // A predictor states no regime and no intervention: its laws are of outcomes in the
        // regime nature realised, and the declaration says so as the observational reading.
        regime: Regime::observed(),
        horizon: horizon_part(target.horizon),
        functional: part("functional", |w| {
            w.text(&target.quantity);
        }),
        units: part("units", |w| {
            w.text(&target.units);
        }),
    };
    let (provider, source) = match &predictor.source {
        LawSource::Native { model } => {
            let version = part("native_model", |w| {
                w.text(model);
            });
            (version, ProviderSource::Native { mechanism_version: version })
        }
        LawSource::Provider { identity, .. } => (
            identity.digest(),
            ProviderSource::Executed {
                declaration: part("provider_declaration", |w| {
                    w.text(&identity.provider_id)
                        .text(&identity.object_id)
                        .text(&identity.version_id);
                }),
                receipt: part("provider_receipt", |w| {
                    w.text(&identity.snapshot_id).text(&identity.request_id);
                }),
            },
        ),
        LawSource::Callback { .. } => {
            return Err(unsupported(
                detail::LAW_CALLBACK_NOT_BUILT,
                format!("predictor `{}` is a callback and has no law identity", predictor.name),
            ));
        }
    };
    let (fit_class, evidence) = fit_evidence(&predictor.fit);
    let mut declaration = CanonicalWriter::new(DECLARATION_TAG);
    declaration.text(predictor.source.class()).text(kind.name()).word(fit_class);
    LawDeclaration::new(LawParts {
        declaration: SemanticDigest::from_bytes(declaration.finish()),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(coordinates)),
        provider,
        source,
        reading: Reading::Observational,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence,
    })
    .map_err(|error| {
        invalid(
            detail::INVALID_LAW,
            format!("predictor `{}` has no consistent law declaration: {error}", predictor.name),
        )
    })
}

/// The class word of a fit declaration and the evidence it names: an undeclared fit is
/// undeclared evidence, not an empty set.
fn fit_evidence(fit: &FitDeclaration) -> (u64, LawEvidence) {
    let ledger = |keys: &[super::law::ObservationKey]| -> Vec<SemanticDigest> {
        keys.iter().map(|key| SemanticDigest::from_bytes(*key.as_bytes())).collect()
    };
    match fit {
        FitDeclaration::FittedOn(keys) => (1, LawEvidence::declared(ledger(keys))),
        FitDeclaration::NotFitted => (2, LawEvidence::none()),
        FitDeclaration::Undeclared { .. } => (3, LawEvidence::undeclared()),
        FitDeclaration::PerCase(cases) => {
            let mut all = Vec::new();
            for case in cases {
                match case {
                    FitDeclaration::FittedOn(keys) => all.extend(ledger(keys)),
                    FitDeclaration::Undeclared { .. } => return (4, LawEvidence::undeclared()),
                    FitDeclaration::NotFitted | FitDeclaration::PerCase(_) => {}
                }
            }
            (4, LawEvidence::declared(all))
        }
    }
}

/// The identity of the laws one predictor supplies: the result-law identity of the form of its
/// laws under [`predictor_law_declaration`].
///
/// # Errors
/// As [`predictor_law_declaration`], and the refusal of [`forecast_law_to_result_law`] for a
/// family with no result-law form.
pub fn predictor_law_identity(
    predictor: &PredictorLaws,
) -> Result<SemanticDigest, PredictiveAssessmentError> {
    let declaration = predictor_law_declaration(predictor)?;
    let first = predictor
        .laws
        .first()
        .ok_or_else(|| invalid(detail::INVALID_LAW, "a predictor with no laws has no identity"))?;
    Ok(forecast_law_to_result_law(first)?.law_identity(&declaration))
}

/// What one predictor's assessment covers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PredictorScope {
    /// The predictor's name.
    pub predictor: String,
    /// The identity of the laws assessed, or `None` when the record carries none (an
    /// unbound record, or laws with no result-law form).
    pub law_identity: Option<SemanticDigest>,
    /// The quantity, horizon, population and units the laws are about.
    pub target: PredictiveTarget,
    /// The scoring rules the assessment computed.
    pub scores: Vec<ScoreKind>,
    /// The declared dependence design of the cases (`undeclared` when none was declared).
    pub dependence: String,
}

/// A use of an assessment: the law it is offered for, the target it is offered for and,
/// optionally, the scoring rule relied on.
#[derive(Clone, Copy, Debug)]
pub struct AssessmentUse<'a> {
    /// The identity of the law the assessment is offered for.
    pub law_identity: &'a SemanticDigest,
    /// The population, horizon, quantity and units the use is about.
    pub target: &'a PredictiveTarget,
    /// The scoring rule the use relies on, when it relies on one.
    pub score: Option<ScoreKind>,
}

/// An assessment record bound to the laws it assessed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScopedAssessment {
    assessment: String,
    predictors: Vec<PredictorScope>,
    bound: bool,
}

impl ScopedAssessment {
    /// The scope an assessment spec covers, bound to the identity of each predictor's laws and
    /// to the assessment identity `identity`.
    ///
    /// A predictor whose laws have no result-law form is recorded with no law identity, and
    /// attests nothing for a law-bound use.
    #[must_use]
    pub fn of_spec(spec: &PredictiveAssessmentSpec, identity: &AssessmentIdentity) -> Self {
        let dependence = dependence_label(spec.dependence.as_ref()).to_owned();
        let predictors = spec
            .predictors
            .iter()
            .map(|predictor| PredictorScope {
                predictor: predictor.name.clone(),
                law_identity: predictor_law_identity(predictor).ok(),
                target: predictor.target.clone(),
                scores: spec.scores.clone(),
                dependence: dependence.clone(),
            })
            .collect();
        Self { assessment: identity.digest.clone(), predictors, bound: true }
    }

    /// The scope of an assessment that carries no law identity, such as an assessment
    /// artifact written before laws were identified. It names its predictors and targets and
    /// attests nothing for a use that names a law.
    #[must_use]
    pub fn unbound(spec: &PredictiveAssessmentSpec, identity: &AssessmentIdentity) -> Self {
        let mut record = Self::of_spec(spec, identity);
        for scope in &mut record.predictors {
            scope.law_identity = None;
        }
        record.bound = false;
        record
    }

    /// Rebuild a record from its stored parts, for a reader of a stored record.
    #[must_use]
    pub fn from_parts(assessment: String, predictors: Vec<PredictorScope>, bound: bool) -> Self {
        Self { assessment, predictors, bound }
    }

    /// The identity digest of the assessment this record covers.
    #[must_use]
    pub fn assessment_digest(&self) -> &str {
        &self.assessment
    }

    /// The scope of each predictor, in declaration order.
    #[must_use]
    pub fn predictors(&self) -> &[PredictorScope] {
        &self.predictors
    }

    /// Whether the record carries law identities.
    #[must_use]
    pub const fn is_bound(&self) -> bool {
        self.bound
    }

    /// The canonical digest of the record: the assessment identity and every predictor's scope.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut writer = CanonicalWriter::new(RECORD_TAG);
        writer.text(&self.assessment).presence(self.bound).word(self.predictors.len() as u64);
        for scope in &self.predictors {
            writer.text(&scope.predictor);
            match &scope.law_identity {
                Some(identity) => {
                    writer.presence(true).bytes(identity.as_bytes());
                }
                None => {
                    writer.presence(false);
                }
            }
            writer.text(&scope.target.quantity).text(&scope.target.population);
            writer.text(&scope.target.units);
            match scope.target.horizon {
                Horizon::Contemporaneous => writer.word(0),
                Horizon::Steps(steps) => writer.word(1).word(u64::from(steps)),
            };
            writer.word(scope.scores.len() as u64);
            for score in &scope.scores {
                writer.text(score.name());
            }
            writer.text(&scope.dependence);
        }
        writer.finish_hex()
    }

    /// The scope of predictor `predictor` when `claim` lies inside it.
    ///
    /// # Errors
    /// `quantity_semantics_mismatch` with detail `predictive_assessment.scope_law_mismatch`,
    /// `scope_population_mismatch`, `scope_horizon_mismatch` or `scope_quantity_mismatch` when
    /// the use is for another law identity, population, horizon, or quantity or units;
    /// `route_not_supported` with `scope_score_mismatch` for a scoring rule the assessment did
    /// not compute; `route_not_supported` with `scope_unbound` for a record with no law
    /// identity, and `invalid_argument` for a predictor the record does not hold.
    pub fn attest(
        &self,
        predictor: &str,
        claim: &AssessmentUse<'_>,
    ) -> Result<&PredictorScope, PredictiveAssessmentError> {
        let Some(scope) = self.predictors.iter().find(|scope| scope.predictor == predictor) else {
            return Err(invalid(
                detail::INVALID_LAW,
                format!("the assessment record holds no predictor named `{predictor}`"),
            ));
        };
        let Some(identity) = scope.law_identity.as_ref().filter(|_| self.bound) else {
            return Err(unsupported(
                detail::SCOPE_UNBOUND,
                format!(
                    "the assessment of predictor `{predictor}` carries no law identity, so it \
                     attests nothing for a use that names a law; assess the law again to obtain \
                     a record bound to its identity"
                ),
            ));
        };
        let mismatch = reason_code!("quantity_semantics_mismatch");
        if identity != claim.law_identity {
            return Err(refuse(
                mismatch,
                detail::SCOPE_LAW_MISMATCH,
                format!(
                    "the assessment of predictor `{predictor}` is bound to law {}; it is offered \
                     for law {}, and an assessment of one law says nothing about another",
                    identity.to_hex(),
                    claim.law_identity.to_hex()
                ),
            ));
        }
        let covered = &scope.target;
        let used = claim.target;
        if covered.population != used.population {
            return Err(refuse(
                mismatch,
                detail::SCOPE_POPULATION_MISMATCH,
                format!(
                    "the assessment covers population `{}` and is offered for `{}`; it is not \
                     widened to another population or a sub-population",
                    covered.population, used.population
                ),
            ));
        }
        if covered.horizon != used.horizon {
            return Err(refuse(
                mismatch,
                detail::SCOPE_HORIZON_MISMATCH,
                format!(
                    "the assessment covers {} and is offered for {}; calibration at one horizon \
                     says nothing about another",
                    covered.horizon.describe(),
                    used.horizon.describe()
                ),
            ));
        }
        if covered.quantity != used.quantity || covered.units != used.units {
            return Err(refuse(
                mismatch,
                detail::SCOPE_QUANTITY_MISMATCH,
                format!(
                    "the assessment covers quantity `{}` in `{}` and is offered for `{}` in `{}`",
                    covered.quantity, covered.units, used.quantity, used.units
                ),
            ));
        }
        if let Some(score) = claim.score
            && !scope.scores.contains(&score)
        {
            return Err(unsupported(
                detail::SCOPE_SCORE_MISMATCH,
                format!(
                    "the assessment of predictor `{predictor}` did not compute the {} rule it is \
                     offered for",
                    score.name()
                ),
            ));
        }
        Ok(scope)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predictive_assessment::{
        DependenceDeclaration, ObservationKey, Outcome, RealizedObservations, ValidationDesign,
        legacy_assessment_identity,
    };

    fn target(horizon: Horizon, population: &str) -> PredictiveTarget {
        PredictiveTarget::new("outcome", horizon, population, "units")
    }

    fn predictor(name: &str, laws: Vec<ForecastLaw>, target: PredictiveTarget) -> PredictorLaws {
        PredictorLaws {
            name: name.to_owned(),
            source: LawSource::Native { model: format!("{name}_model") },
            target,
            laws,
            fit: FitDeclaration::NotFitted,
        }
    }

    fn spec_of(predictors: Vec<PredictorLaws>) -> PredictiveAssessmentSpec {
        let n = predictors[0].laws.len();
        let ids = (0..n)
            .map(|i| {
                let ordinal = u8::try_from(i).expect("a scope fixture fits in one byte");
                ObservationKey::from_key("scope", &[ordinal])
            })
            .collect();
        let outcomes = (0..n).map(|i| Outcome::Real(i as f64 * 0.25)).collect();
        let observations =
            RealizedObservations { target: predictors[0].target.clone(), ids, outcomes };
        let mut spec = PredictiveAssessmentSpec::new(
            observations,
            predictors,
            ValidationDesign::HeldOutSplit,
            vec![ScoreKind::Crps],
        );
        spec.dependence = Some(DependenceDeclaration::Iid);
        spec
    }

    #[test]
    fn fa7_scope_digest_preserves_predictor_target_score_and_bound_roles() {
        let a = PredictorScope {
            predictor: "a".into(),
            law_identity: None,
            target: target(Horizon::Contemporaneous, "p"),
            scores: vec![ScoreKind::Crps],
            dependence: "iid".into(),
        };
        let mut b = a.clone();
        b.predictor = "b".into();
        b.target = target(Horizon::Steps(2), "q");
        let mut cases = vec![ScopedAssessment::from_parts(
            "assessment".into(),
            vec![a.clone(), b.clone()],
            true,
        )];
        cases.push(ScopedAssessment::from_parts(
            "assessment".into(),
            vec![b.clone(), a.clone()],
            true,
        ));
        cases.push(ScopedAssessment::from_parts(
            "assessment".into(),
            vec![a.clone(), b.clone()],
            false,
        ));
        cases.push(ScopedAssessment::from_parts(
            "assessment".into(),
            vec![a.clone(), a.clone(), b.clone()],
            true,
        ));
        let mut reassociated = a.clone();
        reassociated.target = b.target.clone();
        let mut other = b.clone();
        other.target = a.target.clone();
        cases.push(ScopedAssessment::from_parts(
            "assessment".into(),
            vec![reassociated, other],
            true,
        ));
        let mut repeat_score = a.clone();
        repeat_score.scores.push(ScoreKind::Crps);
        cases.push(ScopedAssessment::from_parts("assessment".into(), vec![repeat_score, b], true));
        for left in &cases {
            for right in &cases {
                assert_eq!(left.digest() == right.digest(), left == right);
            }
        }
    }

    #[test]
    fn a_gaussian_and_a_sample_have_forms_and_a_categorical_does_not() {
        let gaussian = forecast_law_to_result_law(&ForecastLaw::gaussian(1.0, 2.0)).unwrap();
        assert_eq!(gaussian.mean().unwrap(), vec![1.0]);
        let table = forecast_law_to_result_law(&ForecastLaw::bernoulli(0.25)).unwrap();
        assert_eq!(table.mean().unwrap(), vec![0.25]);
        let sample =
            forecast_law_to_result_law(&ForecastLaw::EmpiricalSample { draws: vec![1.0, 2.0] })
                .unwrap();
        assert_eq!(sample.dimension(), 1);
        let refusal =
            forecast_law_to_result_law(&ForecastLaw::Categorical { probabilities: vec![0.5, 0.5] })
                .unwrap_err();
        assert_eq!(refusal.detail, detail::NO_RESULT_LAW_FORM);
    }

    #[test]
    fn the_identity_ignores_parameters_and_reads_the_coordinates() {
        let t = target(Horizon::Contemporaneous, "cohort");
        let a = predictor("a", vec![ForecastLaw::gaussian(0.0, 1.0)], t.clone());
        let b = predictor("a", vec![ForecastLaw::gaussian(5.0, 3.0)], t.clone());
        assert_eq!(predictor_law_identity(&a).unwrap(), predictor_law_identity(&b).unwrap());
        let other_horizon = predictor(
            "a",
            vec![ForecastLaw::gaussian(0.0, 1.0)],
            target(Horizon::Steps(3), "cohort"),
        );
        assert_ne!(
            predictor_law_identity(&a).unwrap(),
            predictor_law_identity(&other_horizon).unwrap()
        );
    }

    #[test]
    fn an_assessment_is_rejected_for_another_law_population_or_horizon() {
        let t = target(Horizon::Steps(2), "cohort");
        let laws = vec![ForecastLaw::gaussian(0.0, 1.0); 3];
        let assessed = predictor("a", laws.clone(), t.clone());
        let spec = spec_of(vec![assessed.clone()]);
        let identity = legacy_assessment_identity(&spec).unwrap();
        let record = ScopedAssessment::of_spec(&spec, &identity);
        let own = predictor_law_identity(&assessed).unwrap();
        let ok = AssessmentUse { law_identity: &own, target: &t, score: Some(ScoreKind::Crps) };
        assert!(record.attest("a", &ok).is_ok());

        let other = predictor_law_identity(&predictor(
            "a",
            laws.clone(),
            target(Horizon::Steps(3), "cohort"),
        ))
        .unwrap();
        let law = AssessmentUse { law_identity: &other, target: &t, score: None };
        assert_eq!(record.attest("a", &law).unwrap_err().detail, detail::SCOPE_LAW_MISMATCH);

        let population = target(Horizon::Steps(2), "sub-cohort");
        let claim = AssessmentUse { law_identity: &own, target: &population, score: None };
        assert_eq!(
            record.attest("a", &claim).unwrap_err().detail,
            detail::SCOPE_POPULATION_MISMATCH
        );

        let horizon = target(Horizon::Steps(3), "cohort");
        let claim = AssessmentUse { law_identity: &own, target: &horizon, score: None };
        assert_eq!(record.attest("a", &claim).unwrap_err().detail, detail::SCOPE_HORIZON_MISMATCH);
    }

    #[test]
    fn a_record_with_no_law_identity_attests_nothing() {
        let t = target(Horizon::Contemporaneous, "cohort");
        let assessed = predictor("a", vec![ForecastLaw::gaussian(0.0, 1.0); 2], t.clone());
        let spec = spec_of(vec![assessed.clone()]);
        let identity = legacy_assessment_identity(&spec).unwrap();
        let record = ScopedAssessment::unbound(&spec, &identity);
        let own = predictor_law_identity(&assessed).unwrap();
        let claim = AssessmentUse { law_identity: &own, target: &t, score: None };
        assert_eq!(record.attest("a", &claim).unwrap_err().detail, detail::SCOPE_UNBOUND);
        assert!(!record.is_bound());
    }
}
