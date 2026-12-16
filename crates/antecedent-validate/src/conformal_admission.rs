//! Admission of the calibration and test laws of a conformal interval, by what they declare.
//!
//! The guarantee of a conformal interval needs the calibration cases and the test cases to be
//! passed through one fixed procedure, and the scores of the two to be exchangeable (or related
//! by declared weights, or a dependent sequence under a bounded step). It needs nothing of the
//! law beyond a fixed predictor: the mean or the quantiles the law declares, or the mean or
//! quantiles of its retained draws, labelled as an empirical predictor. It does not need the
//! calibration law and the test law to be one law.
//!
//! So admission reads declarations, with the same vocabulary as the other consumers of a
//! declared law ([`DeclaredLaw::requires`], [`Unmet`], [`Supply`]):
//!
//! * every law is a scalar and declares the operation its predictor needs (or retains draws);
//! * every law is passed through one predictor: the same provider and source, read through the
//!   same operation. Where they are not, the missing premise is an assumption
//!   ([`ConformalAssumption::CommonPredictor`]);
//! * the calibration and the test laws are of the same quantity coordinate. A difference of
//!   population is supplied by declared weights for the weighted variant and by an assumption of
//!   exchangeable scores otherwise ([`ConformalAssumption::ScoreExchangeability`]); a difference
//!   of regime by an assumption that the residual law is invariant across the regimes
//!   ([`ConformalAssumption::ResidualInvariance`]). A difference of variable, role, horizon,
//!   functional, units or conditioning is not bridged by any assumption an interval can carry.
//!
//! An assumption is declared on the test laws ([`declare_assumption`]): each is re-declared
//! with a derived identity and an obligation bound to the calibration laws and to the test
//! law's coordinates. Admission then finds the obligation on the declaration, and the interval
//! lists it with the premise of its variant ([`premise_obligation`]).
//!
//! This module is pure: it reads declarations and returns a typed outcome. It computes no score.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest, reason_code};
use antecedent_stats::conformal::ConformalPremise;
use antecedent_stats::result_law::{
    Component, Coordinates, DeclarationError, DeclaredLaw, ObligationRef, Operation, Premise,
    Supply, Unmet,
};

use crate::conformal_interval::{ConformalIntervalError, ConformalVariant, detail};

/// The domain tag of the identity of an assumption's obligation.
const ASSUMPTION_TAG: &str = "antecedent.conformal_interval.assumption.v1";
/// The domain tag of the lineage of a declared assumption.
const LINEAGE_TAG: &str = "antecedent.conformal_interval.assumption_lineage.v1";
/// The domain tag of the identity of a set of laws.
const SET_TAG: &str = "antecedent.conformal_interval.law_set.v1";
/// The domain tag of the obligation that states the premise of a variant.
const PREMISE_TAG: &str = "antecedent.conformal_interval.premise.v1";

/// The kind of the obligation that calibration and test scores are exchangeable.
pub const SCORE_EXCHANGEABILITY_KIND: &str = "conformal_score_exchangeability";
/// The kind of the obligation that the residual law is invariant across two regimes.
pub const RESIDUAL_INVARIANCE_KIND: &str = "conformal_residual_invariance_across_regimes";
/// The kind of the obligation that the laws are passed through one fixed predictor.
pub const COMMON_PREDICTOR_KIND: &str = "conformal_common_predictor";
/// The kind of the premise of the split and quantile variants.
pub const EXCHANGEABILITY_PREMISE_KIND: &str = "conformal_exchangeability";
/// The kind of the premise of the weighted and rolling variants.
pub const DECLARED_WEIGHTS_PREMISE_KIND: &str = "conformal_declared_weights";
/// The kind of the premise of the adaptive variant.
pub const BOUNDED_STEP_PREMISE_KIND: &str = "conformal_bounded_step_sequence";

/// Which fixed predictor a law is read through.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PredictorSource {
    /// The mean or the quantiles the law declares.
    Declared,
    /// The mean or the quantiles of the retained draws of the law: an empirical predictor. The
    /// guarantee needs a predictor fixed without the calibration rows, not the law's true mean.
    EmpiricalDraws,
}

impl PredictorSource {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Declared => "declared_operation",
            Self::EmpiricalDraws => "empirical_draws",
        }
    }

    /// The source a stored name denotes.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Declared, Self::EmpiricalDraws].into_iter().find(|source| source.name() == name)
    }
}

/// The predictor `variant` reads `law` through, or `None` when the law declares the operation
/// the variant needs and retains no draws to read it from.
///
/// Where the law declares the operation, the declared value is the predictor; a law that
/// retains draws and declares no mean (or quantile) is read through its draws.
#[must_use]
pub fn predictor_source(variant: ConformalVariant, law: &DeclaredLaw) -> Option<PredictorSource> {
    if law.declares(variant.operation()) {
        Some(PredictorSource::Declared)
    } else if law.law().as_draws().is_some() && law.declares(Operation::Sample) {
        Some(PredictorSource::EmpiricalDraws)
    } else {
        None
    }
}

/// An assumption that would supply a premise of the guarantee that the declarations do not.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum ConformalAssumption {
    /// The scores of the calibration cases and of the test cases are exchangeable although the
    /// laws are declared for different populations.
    ScoreExchangeability,
    /// The residual law is the same in the regime of the calibration cases and in the regime of
    /// the test cases.
    ResidualInvariance,
    /// The calibration and test laws are passed through one fixed predictor although they are
    /// declared by different providers or read through different operations.
    CommonPredictor,
}

impl ConformalAssumption {
    /// Every assumption.
    pub const ALL: [Self; 3] =
        [Self::ScoreExchangeability, Self::ResidualInvariance, Self::CommonPredictor];

    /// The kind tag of the obligation the assumption is carried as.
    #[must_use]
    pub const fn kind(self) -> &'static str {
        match self {
            Self::ScoreExchangeability => SCORE_EXCHANGEABILITY_KIND,
            Self::ResidualInvariance => RESIDUAL_INVARIANCE_KIND,
            Self::CommonPredictor => COMMON_PREDICTOR_KIND,
        }
    }

    /// The assumption of the obligation kind `kind`, when there is one.
    #[must_use]
    pub fn from_kind(kind: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|assumption| assumption.kind() == kind)
    }

    /// What the assumption states.
    #[must_use]
    pub const fn statement(self) -> &'static str {
        match self {
            Self::ScoreExchangeability => {
                "the scores of the calibration cases and of the test cases are exchangeable"
            }
            Self::ResidualInvariance => {
                "the residual law of the calibration regime is the residual law of the test regime"
            }
            Self::CommonPredictor => {
                "the calibration and test laws are passed through one fixed predictor"
            }
        }
    }

    /// The premise the assumption supplies.
    #[must_use]
    pub const fn premise(self) -> Premise {
        match self {
            Self::ScoreExchangeability => {
                Premise::Coordinate { column: 0, component: Component::Population }
            }
            Self::ResidualInvariance => {
                Premise::Coordinate { column: 0, component: Component::Regime }
            }
            Self::CommonPredictor => Premise::FixedPredictor,
        }
    }
}

/// Which set of laws a refusal is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LawRole {
    /// The laws of the calibration cases.
    Calibration,
    /// The laws of the test cases.
    Test,
}

impl LawRole {
    const fn name(self) -> &'static str {
        match self {
            Self::Calibration => "calibration",
            Self::Test => "test",
        }
    }
}

/// Why a set of calibration and test laws is not admitted.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AdmissionRefusal {
    /// A set holds no law.
    NoLaws {
        /// The set.
        role: LawRole,
    },
    /// A law has more than one coordinate.
    NotScalar {
        /// The set.
        role: LawRole,
        /// The position of the law.
        index: usize,
        /// Its number of coordinates.
        columns: usize,
    },
    /// A law declares neither the operation the variant needs nor retains draws to read it from.
    OperationUndeclared {
        /// The set.
        role: LawRole,
        /// The position of the law.
        index: usize,
        /// The variant.
        variant: ConformalVariant,
        /// The operation the variant needs.
        operation: Operation,
        /// The form of the law.
        form: String,
    },
    /// A premise is unmet and no assumption an interval can carry supplies it.
    Unmet {
        /// The set of the law that disagrees with the first calibration law.
        role: LawRole,
        /// The position of the law.
        index: usize,
        /// The premise and how it could be supplied.
        unmet: Unmet,
    },
    /// Premises are unmet that an assumption supplies, and no test law declares it.
    AssumptionRequired {
        /// Each assumption that would supply a premise, with the premise.
        assumptions: Vec<(ConformalAssumption, Unmet)>,
    },
}

impl AdmissionRefusal {
    /// The typed refusal: a registered reason code and a `conformal_interval.` detail.
    #[must_use]
    pub fn to_error(&self) -> ConformalIntervalError {
        match self {
            Self::NoLaws { role } => ConformalIntervalError::invalid(format!(
                "a set of {} cases needs at least one law",
                role.name()
            )),
            Self::NotScalar { role, index, columns } => ConformalIntervalError::new(
                reason_code!("invalid_argument"),
                detail::LAW_NOT_SCALAR,
                format!(
                    "{} law {index} has {columns} coordinates; an interval is for a scalar outcome",
                    role.name()
                ),
            ),
            Self::OperationUndeclared { role, index, variant, operation, form } => {
                ConformalIntervalError::new(
                    reason_code!("external_capability_missing"),
                    detail::OPERATION_NOT_DECLARED,
                    format!(
                        "{} law {index} is a {form} law and neither declares {operation} nor \
                         retains draws to read it from; a {} interval needs a fixed predictor, \
                         and nothing is approximated from another operation. Supply a law that \
                         declares it or retains draws",
                        role.name(),
                        variant.name()
                    ),
                )
            }
            Self::Unmet { role, index, unmet } => ConformalIntervalError::new(
                reason_code!("quantity_semantics_mismatch"),
                detail::LAW_IDENTITY_MISMATCH,
                format!(
                    "{} law {index} disagrees with the calibration laws: {unmet}; the guarantee \
                     needs the calibration and test cases to be of one quantity, and no \
                     assumption an interval carries supplies this premise",
                    role.name()
                ),
            ),
            Self::AssumptionRequired { assumptions } => {
                let named = assumptions
                    .iter()
                    .map(|(assumption, unmet)| format!("{} ({unmet})", assumption.statement()))
                    .collect::<Vec<_>>()
                    .join("; ");
                ConformalIntervalError::new(
                    reason_code!("bridge_assumption_missing"),
                    detail::ASSUMPTION_REQUIRED,
                    format!(
                        "the declarations do not meet the premises of the guarantee, and an \
                         assumption supplies each. Declare the assumption on the test laws: {named}"
                    ),
                )
            }
        }
    }
}

impl From<AdmissionRefusal> for ConformalIntervalError {
    fn from(refusal: AdmissionRefusal) -> Self {
        refusal.to_error()
    }
}

/// What admission established, for the interval to state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Admission {
    /// The predictor every law is read through.
    pub predictor: PredictorSource,
    /// The identity of the calibration laws.
    pub calibration_identity: SemanticDigest,
    /// The identity of the test laws: the law the interval applies to.
    pub test_identity: SemanticDigest,
    /// The obligations of the assumptions admission relied on, sorted and without repeats.
    pub assumed: Vec<ObligationRef>,
}

// Sufficient for equal DeclaredLaw::identity. Parameters and draws affect content,
// but only Gaussian and mixture bases enter ResultLaw::law_identity alongside
// the form, dimension and full declaration. Provider operations matter too.
fn same_identity_inputs(a: &DeclaredLaw, b: &DeclaredLaw) -> bool {
    use antecedent_stats::result_law::ResultLaw;
    a.operations() == b.operations()
        && a.law().form() == b.law().form()
        && a.law().dimension() == b.law().dimension()
        && a.declaration() == b.declaration()
        && match (a.law(), b.law()) {
            (ResultLaw::Gaussian(x), ResultLaw::Gaussian(y)) => x.basis() == y.basis(),
            (ResultLaw::Mixture(x), ResultLaw::Mixture(y)) => x.basis() == y.basis(),
            _ => true,
        }
}

/// The identity of a set of laws: the identity of the laws when they share one, otherwise the
/// digest of the set of their identities.
#[must_use]
pub fn set_identity(laws: &[DeclaredLaw]) -> SemanticDigest {
    // Set membership ignores multiplicity. Hash one representative per run
    // and leave non-adjacent duplicates to the canonical set encoder.
    let identities: Vec<SemanticDigest> =
        laws.chunk_by(same_identity_inputs).map(|run| run[0].identity()).collect();
    if let Some(first) = identities.first()
        && identities.iter().all(|identity| identity == first)
    {
        return *first;
    }
    let mut writer = CanonicalWriter::new(SET_TAG);
    writer.digest_set(identities.iter().map(|identity| *identity.as_bytes()).collect());
    SemanticDigest::from_bytes(writer.finish())
}

fn assumption_obligation(
    assumption: ConformalAssumption,
    calibration: &SemanticDigest,
    coordinates: &Coordinates,
) -> ObligationRef {
    let mut writer = CanonicalWriter::new(ASSUMPTION_TAG);
    writer.text(assumption.kind()).bytes(calibration.as_bytes());
    coordinates.encode(&mut writer);
    ObligationRef::new(SemanticDigest::from_bytes(writer.finish()), assumption.kind())
}

/// The kind of the obligation that states `premise`: exchangeability, declared weights or a
/// bounded-step sequence.
#[must_use]
pub const fn premise_kind(premise: ConformalPremise) -> &'static str {
    match premise {
        ConformalPremise::DeclaredWeights { .. } => DECLARED_WEIGHTS_PREMISE_KIND,
        ConformalPremise::BoundedStepLongRunFrequency => BOUNDED_STEP_PREMISE_KIND,
        _ => EXCHANGEABILITY_PREMISE_KIND,
    }
}

/// The obligation that states the premise of an interval whose calibration laws are
/// `calibration`.
#[must_use]
pub fn premise_obligation(
    premise: ConformalPremise,
    calibration: &SemanticDigest,
) -> ObligationRef {
    let mut writer = CanonicalWriter::new(PREMISE_TAG);
    writer.text(premise.label()).bytes(calibration.as_bytes());
    ObligationRef::new(SemanticDigest::from_bytes(writer.finish()), premise_kind(premise))
}

/// Declare `assumption` on the test laws: each is re-declared with a derived identity and the
/// obligation of the assumption, bound to the calibration laws and to the test law's own
/// coordinates. The coordinates, reading and regime of a test law do not change.
///
/// Declaring an assumption no premise needs adds an obligation and changes nothing else.
///
/// # Errors
/// A re-declaration the law's form does not admit (never for a law that was admitted).
pub fn declare_assumption(
    assumption: ConformalAssumption,
    calibration: &[DeclaredLaw],
    test: &[DeclaredLaw],
) -> Result<Vec<DeclaredLaw>, DeclarationError> {
    let calibration_identity = set_identity(calibration);
    let mut lineage = CanonicalWriter::new(LINEAGE_TAG);
    lineage.text(assumption.kind()).bytes(calibration_identity.as_bytes());
    let lineage = SemanticDigest::from_bytes(lineage.finish());
    test.iter()
        .map(|law| {
            let obligation = assumption_obligation(
                assumption,
                &calibration_identity,
                law.declaration().coordinates(),
            );
            DeclaredLaw::derived(
                law.law().clone(),
                &[law],
                &lineage,
                std::slice::from_ref(&obligation),
                law.origin().clone(),
            )
        })
        .collect()
}

/// The chain that produced a law: the provider and the source of its declaration.
fn chain(law: &DeclaredLaw) -> (SemanticDigest, &antecedent_stats::result_law::ProviderSource) {
    (*law.declaration().provider(), law.declaration().source())
}

/// Admit the calibration and test laws of an interval of `variant`.
///
/// # Errors
/// [`AdmissionRefusal`]: a set with no law, a law that is not a scalar, a law that declares the
/// operation the variant needs on no form it can be read through, a premise no assumption
/// supplies, and the assumptions the test laws do not yet declare.
pub fn admit(
    variant: ConformalVariant,
    calibration: &[DeclaredLaw],
    test: &[DeclaredLaw],
) -> Result<Admission, AdmissionRefusal> {
    // All admission checks depend only on declaration, operations, form,
    // basis and dimension. A uniform role has one possible refusal (at
    // index zero) and one set of obligations. Preserve the full slice on
    // any difference so mixed-role errors still name their original row.
    fn representatives(laws: &[DeclaredLaw]) -> &[DeclaredLaw] {
        if let Some((first, rest)) = laws.split_first()
            && rest.iter().all(|law| same_identity_inputs(first, law))
        {
            &laws[..1]
        } else {
            laws
        }
    }

    let calibration = representatives(calibration);
    let test = representatives(test);
    let mut sources = Vec::with_capacity(calibration.len() + test.len());
    for (role, laws) in [(LawRole::Calibration, calibration), (LawRole::Test, test)] {
        if laws.is_empty() {
            return Err(AdmissionRefusal::NoLaws { role });
        }
        for (index, law) in laws.iter().enumerate() {
            let columns = law.law().dimension();
            if columns != 1 {
                return Err(AdmissionRefusal::NotScalar { role, index, columns });
            }
            let Some(source) = predictor_source(variant, law) else {
                return Err(AdmissionRefusal::OperationUndeclared {
                    role,
                    index,
                    variant,
                    operation: variant.operation(),
                    form: law.law().form().to_string(),
                });
            };
            sources.push(source);
        }
    }
    let first = &calibration[0];
    let first_source = sources[0];
    let first_chain = chain(first);
    let mut required: Vec<ConformalAssumption> = Vec::new();
    let mut blocking: Option<(LawRole, usize, Unmet)> = None;
    let mut position = 0;
    for (role, laws) in [(LawRole::Calibration, calibration), (LawRole::Test, test)] {
        for (index, law) in laws.iter().enumerate() {
            let source = sources[position];
            position += 1;
            if source != first_source || chain(law) != first_chain {
                required.push(ConformalAssumption::CommonPredictor);
            }
            let Err(unmet) = first.same_coordinates(law) else {
                continue;
            };
            for unmet in unmet {
                match unmet.premise {
                    Premise::Coordinate { component: Component::Population, .. } => {
                        // Declared weights relate the calibration rows to the test case.
                        if variant != ConformalVariant::Weighted {
                            required.push(ConformalAssumption::ScoreExchangeability);
                        }
                    }
                    Premise::Coordinate { component: Component::Regime, .. } => {
                        required.push(ConformalAssumption::ResidualInvariance);
                    }
                    _ => {
                        blocking.get_or_insert((role, index, unmet));
                    }
                }
            }
        }
    }
    if let Some((role, index, unmet)) = blocking {
        return Err(AdmissionRefusal::Unmet { role, index, unmet });
    }
    required.sort_by_key(|assumption| assumption.kind());
    required.dedup();
    let calibration_identity = set_identity(calibration);
    let mut missing = Vec::new();
    let mut assumed = Vec::new();
    for assumption in required {
        let mut declared_everywhere = true;
        for law in test {
            let wanted = assumption_obligation(
                assumption,
                &calibration_identity,
                law.declaration().coordinates(),
            );
            if law.declaration().obligations().contains(&wanted) {
                assumed.push(wanted);
            } else {
                declared_everywhere = false;
            }
        }
        if !declared_everywhere {
            missing.push((
                assumption,
                Unmet { premise: assumption.premise(), supply: Supply::Assume },
            ));
        }
    }
    if !missing.is_empty() {
        return Err(AdmissionRefusal::AssumptionRequired { assumptions: missing });
    }
    assumed.sort();
    assumed.dedup();
    Ok(Admission {
        predictor: first_source,
        calibration_identity,
        test_identity: set_identity(test),
        assumed,
    })
}

#[cfg(test)]
mod tests {
    use antecedent_stats::result_law::{
        AlignmentKey, Basis, ColumnCoordinate, DrawsLaw, GaussianLaw, LawDeclaration, LawEvidence,
        LawParts, MomentsLaw, NormalityBasis, OperationOrigin, ProviderSource, QuantityCoordinates,
        Reading, Regime, ResultLaw, Subject,
    };

    use super::*;

    fn d(tag: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([tag; 32])
    }

    fn declaration(population: u8, regime: Regime) -> LawDeclaration {
        let quantity = QuantityCoordinates {
            population: d(population),
            regime,
            horizon: d(4),
            functional: d(5),
            units: d(6),
        };
        let reading =
            if regime.is_observed() { Reading::Observational } else { Reading::Interventional };
        LawDeclaration::new(LawParts {
            declaration: d(1),
            coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
            provider: d(7),
            source: ProviderSource::Native { mechanism_version: d(8) },
            reading,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: LawEvidence::none(),
        })
        .expect("a consistent declaration")
    }

    fn gaussian(population: u8, regime: Regime) -> DeclaredLaw {
        let law = ResultLaw::Gaussian(
            GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
        );
        DeclaredLaw::new(law, declaration(population, regime), OperationOrigin::Form).unwrap()
    }

    fn draws(population: u8) -> DeclaredLaw {
        let law = ResultLaw::Draws(
            DrawsLaw::new(vec![0.0, 1.0, 2.0], 1, None, AlignmentKey::Unaligned).unwrap(),
        );
        DeclaredLaw::new(law, declaration(population, Regime::observed()), OperationOrigin::Form)
            .unwrap()
    }

    #[test]
    fn fa7_law_set_identity_matches_bounded_distinct_membership() {
        let pool = [gaussian(2, Regime::observed()), gaussian(3, Regime::observed()), draws(2)];
        let mut cases = vec![vec![]];
        for a in 0..3 {
            cases.push(vec![a]);
            for b in 0..3 {
                cases.push(vec![a, b]);
                for c in 0..3 {
                    cases.push(vec![a, b, c]);
                }
            }
        }
        let actual: Vec<_> = cases
            .iter()
            .map(|case| set_identity(&case.iter().map(|&i| pool[i].clone()).collect::<Vec<_>>()))
            .collect();
        for (i, a) in cases.iter().enumerate() {
            for (j, b) in cases.iter().enumerate() {
                let same = (0..3).all(|member| a.contains(&member) == b.contains(&member));
                assert_eq!(actual[i] == actual[j], same);
            }
        }
        assert_eq!(actual[1], pool[0].identity());
    }

    #[test]
    fn identity_runs_preserve_basis_capabilities_and_refusal_index() {
        let base = gaussian(2, Regime::observed());
        let other_basis = DeclaredLaw::new(
            ResultLaw::Gaussian(
                GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::ExactConjugatePosterior)
                    .unwrap(),
            ),
            base.declaration().clone(),
            OperationOrigin::Form,
        )
        .unwrap();
        let restricted = DeclaredLaw::new(
            base.law().clone(),
            base.declaration().clone(),
            OperationOrigin::Provider { capabilities: vec![Operation::Variance] },
        )
        .unwrap();
        for other in [&other_basis, &restricted] {
            let mut reference = CanonicalWriter::new(SET_TAG);
            reference.digest_set(vec![*base.identity().as_bytes(), *other.identity().as_bytes()]);
            let laws = [base.clone(), base.clone(), other.clone(), base.clone()];
            assert_eq!(set_identity(&laws).as_bytes(), &reference.finish());
        }
        let mut test = vec![base.clone(); 17];
        test.push(restricted);
        assert!(matches!(
            admit(ConformalVariant::Split, &[base], &test),
            Err(AdmissionRefusal::OperationUndeclared { role: LawRole::Test, index: 17, .. })
        ));
    }

    #[test]
    fn laws_of_one_quantity_are_admitted_without_an_assumption() {
        let calibration = vec![gaussian(2, Regime::observed()); 3];
        let test = vec![gaussian(2, Regime::observed())];
        let admission = admit(ConformalVariant::Split, &calibration, &test).unwrap();
        assert_eq!(admission.predictor, PredictorSource::Declared);
        assert!(admission.assumed.is_empty());
    }

    #[test]
    fn a_test_population_that_differs_needs_exchangeability_and_is_admitted_once_declared() {
        let calibration = vec![gaussian(2, Regime::observed()); 3];
        let test = vec![gaussian(3, Regime::observed())];
        let refusal = admit(ConformalVariant::Split, &calibration, &test).unwrap_err();
        let AdmissionRefusal::AssumptionRequired { assumptions } = &refusal else {
            panic!("expected an assumption to be required, got {refusal:?}");
        };
        assert_eq!(assumptions.len(), 1);
        assert_eq!(assumptions[0].0, ConformalAssumption::ScoreExchangeability);
        assert_eq!(assumptions[0].1.supply, Supply::Assume);
        assert_eq!(refusal.to_error().detail, detail::ASSUMPTION_REQUIRED);

        let declared =
            declare_assumption(ConformalAssumption::ScoreExchangeability, &calibration, &test)
                .unwrap();
        let admission = admit(ConformalVariant::Split, &calibration, &declared).unwrap();
        assert_eq!(admission.assumed.len(), 1);
        assert_eq!(admission.assumed[0].kind(), SCORE_EXCHANGEABILITY_KIND);
        // Declared weights relate the calibration rows to the test case: the weighted variant
        // needs no assumption for a population that differs.
        assert!(admit(ConformalVariant::Weighted, &calibration, &test).is_ok());
    }

    #[test]
    fn a_regime_that_differs_needs_the_residual_invariance_and_never_the_weights() {
        let calibration = vec![gaussian(2, Regime::observed()); 3];
        let test = vec![gaussian(2, Regime::observed().labelled(d(9)))];
        for variant in [ConformalVariant::Split, ConformalVariant::Weighted] {
            let refusal = admit(variant, &calibration, &test).unwrap_err();
            assert!(matches!(
                &refusal,
                AdmissionRefusal::AssumptionRequired { assumptions }
                    if assumptions[0].0 == ConformalAssumption::ResidualInvariance
            ));
        }
    }

    #[test]
    fn a_difference_no_assumption_bridges_is_refused_with_its_supply() {
        let calibration = vec![gaussian(2, Regime::observed()); 3];
        let quantity = QuantityCoordinates {
            population: d(2),
            regime: Regime::observed(),
            horizon: d(4),
            functional: d(5),
            units: d(60),
        };
        let coordinates = Coordinates::uniform(ColumnCoordinate::new(quantity));
        let (law, declaration) = gaussian(2, Regime::observed()).into_parts();
        let other = DeclaredLaw::new(
            law,
            declaration.with_coordinates(coordinates).unwrap(),
            OperationOrigin::Form,
        )
        .unwrap();
        let refusal = admit(ConformalVariant::Split, &calibration, &[other]).unwrap_err();
        assert!(matches!(
            refusal,
            AdmissionRefusal::Unmet { role: LawRole::Test, unmet, .. }
                if unmet.premise == Premise::Coordinate { column: 0, component: Component::Units }
        ));
    }

    #[test]
    fn a_sample_only_law_is_read_through_its_draws_and_labelled_empirical() {
        let laws = vec![draws(2); 3];
        let admission = admit(ConformalVariant::Split, &laws, &laws[..1]).unwrap();
        assert_eq!(admission.predictor, PredictorSource::EmpiricalDraws);
        // A law that declares a moments only form has no quantile and no draws to read one from.
        let moments = DeclaredLaw::new(
            ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap()),
            declaration(2, Regime::observed()),
            OperationOrigin::Form,
        )
        .unwrap();
        let refusal = admit(
            ConformalVariant::ConformalizedQuantile,
            std::slice::from_ref(&moments),
            std::slice::from_ref(&moments),
        )
        .unwrap_err();
        assert!(matches!(refusal, AdmissionRefusal::OperationUndeclared { .. }));
    }

    #[test]
    fn laws_read_through_different_predictors_need_the_common_predictor_assumption() {
        let calibration = vec![gaussian(2, Regime::observed()); 2];
        let test = vec![draws(2)];
        let refusal = admit(ConformalVariant::Split, &calibration, &test).unwrap_err();
        assert!(matches!(
            &refusal,
            AdmissionRefusal::AssumptionRequired { assumptions }
                if assumptions[0].0 == ConformalAssumption::CommonPredictor
        ));
        let declared =
            declare_assumption(ConformalAssumption::CommonPredictor, &calibration, &test).unwrap();
        assert!(admit(ConformalVariant::Split, &calibration, &declared).is_ok());
    }
}
