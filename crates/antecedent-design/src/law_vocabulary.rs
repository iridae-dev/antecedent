//! The two vocabularies a decision meets: the scientific quantity a contract names and the
//! declaration a law carries.
//!
//! A contract names each input by a [`ScientificQuantity`] (identities as text); a declared law
//! names each column by a [`ColumnCoordinate`] (identities as digests) and says what it is
//! about by a reading, a subject and a basis. This module maps one onto the other with total
//! functions and typed refusals, and reads no text beyond the fields the types already carry.
//!
//! * [`coordinate_of`] digests a quantity into the coordinate it denotes. Digests do not run
//!   backwards, so the other direction is a check: [`named_by`] says whether a coordinate is
//!   the one a quantity denotes, and [`differing_components`] names where two coordinates part.
//! * [`meaning_of`] and [`facets_of`] map `(subject, basis, reading)` onto the
//!   [`DistributionMeaning`] of a stored draw set and back. A combination no meaning names is a
//!   [`NoArtifactMeaning`], never the nearest meaning.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    DistributionMeaning, OBSERVATIONAL_REGIME, QuantityCondition, QuantityRole, ScientificQuantity,
};
use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};
use antecedent_stats::result_law::{
    Basis, ColumnCoordinate, Component, Coordinates, DeclarationError, DeclaredLaw, LawDeclaration,
    LawEvidence, LawParts, OperationOrigin, ProviderSource, QuantityCoordinates, Reading,
    ReadingKind, Regime, ResultLaw, Subject, VariableRole,
};
use thiserror::Error;

const POPULATION_TAG: &str = "antecedent.law_vocabulary.population.v1";
const REGIME_TAG: &str = "antecedent.law_vocabulary.regime.v1";
const HORIZON_TAG: &str = "antecedent.law_vocabulary.horizon.v1";
const FUNCTIONAL_TAG: &str = "antecedent.law_vocabulary.functional.v1";
const UNITS_TAG: &str = "antecedent.law_vocabulary.units.v1";
const TRANSFORM_TAG: &str = "antecedent.law_vocabulary.transform.v1";
const CONDITION_TAG: &str = "antecedent.law_vocabulary.condition.v1";
const MEANING_TAG: &str = "antecedent.law_vocabulary.meaning.v1";
const DECLARED_TAG: &str = "antecedent.law_vocabulary.declared_law.v1";

/// The digest of one text identity under the domain `tag`.
pub(crate) fn text_digest(tag: &str, text: &str) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(tag);
    writer.text(text);
    SemanticDigest::from_bytes(writer.finish())
}

/// Why a quantity and a coordinate could not be mapped onto one another.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum CoordinateRefusal {
    /// The quantity's role has no counterpart among the roles a column declares.
    #[error("the role {role:?} of a quantity has no counterpart among the roles of a column")]
    RoleHasNoCoordinate {
        /// The role with no counterpart.
        role: QuantityRole,
    },
    /// The coordinate is not the one the quantity denotes.
    #[error("the coordinate differs from the quantity in its {component}")]
    NameDisagrees {
        /// The first component in which they differ.
        component: Component,
    },
}

/// The regime a regime identity denotes: the observed regime for the observational identity,
/// otherwise a regime whose intervention schedule is that identity.
#[must_use]
pub fn regime_of(regime_id: &str) -> Regime {
    if regime_id == OBSERVATIONAL_REGIME {
        Regime::observed()
    } else {
        Regime::with_schedule(text_digest(REGIME_TAG, regime_id))
    }
}

/// The role a column declares for a quantity role.
///
/// # Errors
/// [`CoordinateRefusal::RoleHasNoCoordinate`] for a mediator, a selection indicator or a
/// utility: a column has no role for them, and none is substituted.
pub const fn role_of(role: QuantityRole) -> Result<VariableRole, CoordinateRefusal> {
    match role {
        QuantityRole::Treatment => Ok(VariableRole::Treatment),
        QuantityRole::Outcome => Ok(VariableRole::Outcome),
        QuantityRole::Covariate => Ok(VariableRole::Covariate),
        QuantityRole::Mediator | QuantityRole::Selection | QuantityRole::Utility => {
            Err(CoordinateRefusal::RoleHasNoCoordinate { role })
        }
    }
}

fn horizon_digest(horizon: u32) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(HORIZON_TAG);
    writer.word(u64::from(horizon));
    SemanticDigest::from_bytes(writer.finish())
}

fn condition_digest(condition: &QuantityCondition) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(CONDITION_TAG);
    writer.text(&condition.variable_id).text(&condition.value_id);
    SemanticDigest::from_bytes(writer.finish())
}

/// The coordinate of the column a quantity denotes: its variable and role, its population,
/// regime, horizon, functional and units, its conditioning events and its transform.
///
/// The display label of the quantity is not part of the coordinate.
///
/// # Errors
/// [`CoordinateRefusal::RoleHasNoCoordinate`] when the role has no column counterpart.
pub fn coordinate_of(quantity: &ScientificQuantity) -> Result<ColumnCoordinate, CoordinateRefusal> {
    let role = role_of(quantity.role)?;
    let coordinates = QuantityCoordinates {
        population: text_digest(POPULATION_TAG, &quantity.population_id),
        regime: regime_of(&quantity.regime_id),
        horizon: horizon_digest(quantity.horizon),
        functional: text_digest(FUNCTIONAL_TAG, &quantity.functional_id),
        units: text_digest(UNITS_TAG, &quantity.units),
    };
    let mut column = ColumnCoordinate::new(coordinates)
        .with_variable(quantity.variable_id.clone())
        .with_role(role)
        .with_transform(text_digest(TRANSFORM_TAG, &quantity.transform_id));
    for condition in &quantity.conditioning {
        column = column.with_conditioning(condition_digest(condition));
    }
    Ok(column)
}

/// Why a law could not be declared on the quantities of a contract.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum DeclareLawError {
    /// A quantity has no column coordinate.
    #[error("column {column}: {reason}")]
    Coordinate {
        /// The column.
        column: usize,
        /// Why the quantity has no coordinate.
        reason: CoordinateRefusal,
    },
    /// The declaration was refused.
    #[error("declaration: {0}")]
    Declaration(#[from] DeclarationError),
}

/// Declare `law` on the quantities `names`, one per column, with the given reading, subject,
/// basis and evidence: the declared law a contract-side producer returns, without a model
/// behind it.
///
/// # Errors
/// [`DeclareLawError::Coordinate`] for a quantity with no column counterpart,
/// [`DeclareLawError::Declaration`] for a reading that contradicts a column's regime or a
/// number of quantities that is not the law's columns.
#[doc(hidden)]
pub fn declare_law(
    law: ResultLaw,
    names: &[ScientificQuantity],
    reading: Reading,
    subject: Subject,
    basis: Basis,
    evidence: LawEvidence,
) -> Result<DeclaredLaw, DeclareLawError> {
    let mut columns = Vec::with_capacity(names.len());
    for (column, name) in names.iter().enumerate() {
        columns.push(
            coordinate_of(name).map_err(|reason| DeclareLawError::Coordinate { column, reason })?,
        );
    }
    let coordinates = Coordinates::per_column(columns)?;
    let mut writer = CanonicalWriter::new(DECLARED_TAG);
    coordinates.encode(&mut writer);
    let declaration = LawDeclaration::new(LawParts {
        declaration: SemanticDigest::from_bytes(writer.finish()),
        coordinates,
        provider: text_digest(DECLARED_TAG, "provider"),
        source: ProviderSource::Native {
            mechanism_version: text_digest(DECLARED_TAG, "mechanism"),
        },
        reading,
        subject,
        basis,
        evidence,
    })?;
    Ok(DeclaredLaw::new(law, declaration, OperationOrigin::Form)?)
}

/// The components in which two columns disagree, in the order the declared law reports them.
#[must_use]
pub fn differing_components(a: &ColumnCoordinate, b: &ColumnCoordinate) -> Vec<Component> {
    let (qa, qb) = (a.quantity(), b.quantity());
    let checks = [
        (Component::Variable, a.variable() != b.variable()),
        (Component::Role, a.role() != b.role()),
        (Component::Population, qa.population != qb.population),
        (Component::Regime, qa.regime != qb.regime),
        (Component::Horizon, qa.horizon != qb.horizon),
        (Component::Functional, qa.functional != qb.functional),
        (Component::Units, qa.units != qb.units),
        (Component::Conditioning, a.conditioning() != b.conditioning()),
        (Component::Transform, a.transform() != b.transform()),
    ];
    checks.into_iter().filter(|(_, differs)| *differs).map(|(component, _)| component).collect()
}

/// Check that `column` is the coordinate `quantity` denotes.
///
/// # Errors
/// [`CoordinateRefusal::NameDisagrees`] naming the first differing component, or the refusal of
/// [`coordinate_of`].
pub fn named_by(
    column: &ColumnCoordinate,
    quantity: &ScientificQuantity,
) -> Result<(), CoordinateRefusal> {
    let denoted = coordinate_of(quantity)?;
    match differing_components(column, &denoted).first() {
        None => Ok(()),
        Some(component) => Err(CoordinateRefusal::NameDisagrees { component: *component }),
    }
}

/// What a distribution meaning states about the law behind it.
///
/// A meaning that does not state the subject or the reading of its quantity (the sampling
/// distribution of an estimator and a bootstrap are of whatever the estimand is) maps to the
/// weakest claim: a functional, read observationally. `subject_stated` and `reading_stated`
/// say which fields the meaning fixes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MeaningFacets {
    /// What the law is about.
    pub subject: Subject,
    /// What its randomness is a law of.
    pub basis: Basis,
    /// The class of world it lives in.
    pub reading: ReadingKind,
    /// Whether the meaning fixes the subject.
    pub subject_stated: bool,
    /// Whether the meaning fixes the reading.
    pub reading_stated: bool,
}

/// A subject, basis and reading no distribution meaning names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
#[error(
    "no distribution meaning is declared for subject {subject}, basis {basis} and reading \
     {reading}"
)]
pub struct NoArtifactMeaning {
    /// The subject.
    pub subject: Subject,
    /// The basis.
    pub basis: Basis,
    /// The reading class.
    pub reading: ReadingKind,
}

/// The distribution meaning of a law with this subject, basis and reading.
///
/// A parameter posterior has the one meaning whatever its reading; the sampling distribution
/// of an estimator and a bootstrap have theirs whatever the estimand's subject and reading are.
///
/// # Errors
/// [`NoArtifactMeaning`] for a combination no meaning names (a counterfactual predictive law,
/// an observational posterior of a functional, an innovation, enumerated scenarios, ...).
pub const fn meaning_of(
    subject: Subject,
    basis: Basis,
    reading: ReadingKind,
) -> Result<DistributionMeaning, NoArtifactMeaning> {
    match (subject, basis, reading) {
        (Subject::Parameter, Basis::Posterior, _) => Ok(DistributionMeaning::ParameterPosterior),
        (Subject::Functional, Basis::Posterior, ReadingKind::Interventional) => {
            Ok(DistributionMeaning::CausalFunctionalPosterior)
        }
        (Subject::Outcome, Basis::Predictive, ReadingKind::Observational) => {
            Ok(DistributionMeaning::PosteriorPredictive)
        }
        (Subject::Outcome, Basis::Predictive, ReadingKind::Interventional) => {
            Ok(DistributionMeaning::InterventionalPredictive)
        }
        (_, Basis::Sampling, _) => Ok(DistributionMeaning::EstimatorSampling),
        (_, Basis::Bootstrap, _) => Ok(DistributionMeaning::Bootstrap),
        (Subject::Outcome, Basis::Empirical, ReadingKind::Observational) => {
            Ok(DistributionMeaning::EmpiricalOutcome)
        }
        _ => Err(NoArtifactMeaning { subject, basis, reading }),
    }
}

/// The subject, basis and reading a distribution meaning states.
#[must_use]
pub const fn facets_of(meaning: DistributionMeaning) -> MeaningFacets {
    let (subject, basis, reading, subject_stated, reading_stated) = match meaning {
        DistributionMeaning::ParameterPosterior => {
            (Subject::Parameter, Basis::Posterior, ReadingKind::Observational, true, false)
        }
        DistributionMeaning::CausalFunctionalPosterior => {
            (Subject::Functional, Basis::Posterior, ReadingKind::Interventional, true, true)
        }
        DistributionMeaning::PosteriorPredictive => {
            (Subject::Outcome, Basis::Predictive, ReadingKind::Observational, true, true)
        }
        DistributionMeaning::InterventionalPredictive => {
            (Subject::Outcome, Basis::Predictive, ReadingKind::Interventional, true, true)
        }
        DistributionMeaning::EstimatorSampling => {
            (Subject::Functional, Basis::Sampling, ReadingKind::Observational, false, false)
        }
        DistributionMeaning::Bootstrap => {
            (Subject::Functional, Basis::Bootstrap, ReadingKind::Observational, false, false)
        }
        DistributionMeaning::EmpiricalOutcome => {
            (Subject::Outcome, Basis::Empirical, ReadingKind::Observational, true, true)
        }
    };
    MeaningFacets { subject, basis, reading, subject_stated, reading_stated }
}

/// A stable name of a meaning, for the digest of the declaration it maps to.
pub(crate) const fn meaning_name(meaning: DistributionMeaning) -> &'static str {
    match meaning {
        DistributionMeaning::ParameterPosterior => "parameter_posterior",
        DistributionMeaning::CausalFunctionalPosterior => "causal_functional_posterior",
        DistributionMeaning::PosteriorPredictive => "posterior_predictive",
        DistributionMeaning::InterventionalPredictive => "interventional_predictive",
        DistributionMeaning::EstimatorSampling => "estimator_sampling",
        DistributionMeaning::Bootstrap => "bootstrap",
        DistributionMeaning::EmpiricalOutcome => "empirical_outcome",
    }
}

/// The declaration a distribution meaning states, on placeholder coordinates.
///
/// Its subject, basis and reading are the meaning's; its one column is a placeholder whose
/// regime is consistent with the reading (a scheduled regime for an interventional reading,
/// the observed regime otherwise), so that admission, which reads the subject, basis and
/// reading class, can be asked of a stored draw set without its law.
///
/// # Errors
/// [`DeclarationError`] never occurs for the meanings that exist; the type is the
/// declaration's.
pub fn meaning_declaration(
    meaning: DistributionMeaning,
) -> Result<LawDeclaration, DeclarationError> {
    let facets = facets_of(meaning);
    let name = meaning_name(meaning);
    let (reading, regime) = match facets.reading {
        ReadingKind::Interventional => {
            (Reading::Interventional, Regime::with_schedule(text_digest(MEANING_TAG, name)))
        }
        _ => (Reading::Observational, Regime::observed()),
    };
    let quantity = QuantityCoordinates {
        population: text_digest(MEANING_TAG, "population"),
        regime,
        horizon: text_digest(MEANING_TAG, "horizon"),
        functional: text_digest(MEANING_TAG, "functional"),
        units: text_digest(MEANING_TAG, "units"),
    };
    LawDeclaration::new(LawParts {
        declaration: text_digest(MEANING_TAG, name),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
        provider: text_digest(MEANING_TAG, "provider"),
        source: ProviderSource::Native { mechanism_version: text_digest(MEANING_TAG, "mechanism") },
        reading,
        subject: facets.subject,
        basis: facets.basis,
        evidence: LawEvidence::undeclared(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantity(regime: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "schema:y".into(),
            variable_name: "label".into(),
            role: QuantityRole::Outcome,
            units: "mmHg".into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 2,
            functional_id: "outcome".into(),
            conditioning: vec![QuantityCondition {
                variable_id: "schema:z".into(),
                value_id: "high".into(),
            }],
            transform_id: "identity".into(),
        }
    }

    #[test]
    fn a_quantity_denotes_one_coordinate_and_the_label_is_not_part_of_it() {
        let a = quantity("do(a=1)");
        let mut relabelled = a.clone();
        relabelled.variable_name = "another label".into();
        assert_eq!(coordinate_of(&a), coordinate_of(&relabelled));
        let column = coordinate_of(&a).unwrap();
        assert_eq!(named_by(&column, &a), Ok(()));
        assert_eq!(column.variable(), Some("schema:y"));
        assert_eq!(column.role(), Some(VariableRole::Outcome));
        assert!(!column.regime().is_observed());
        assert!(coordinate_of(&quantity("observational")).unwrap().regime().is_observed());
        // Each component the quantity states is part of the coordinate.
        let mut other = a.clone();
        other.units = "kPa".into();
        assert_eq!(
            named_by(&column, &other),
            Err(CoordinateRefusal::NameDisagrees { component: Component::Units })
        );
        let mut other = a.clone();
        other.regime_id = "do(a=2)".into();
        assert_eq!(
            named_by(&column, &other),
            Err(CoordinateRefusal::NameDisagrees { component: Component::Regime })
        );
        let mut other = a.clone();
        other.conditioning.clear();
        assert_eq!(
            named_by(&column, &other),
            Err(CoordinateRefusal::NameDisagrees { component: Component::Conditioning })
        );
        let mut other = a.clone();
        other.horizon = 3;
        assert_eq!(
            differing_components(&column, &coordinate_of(&other).unwrap()),
            vec![Component::Horizon]
        );
    }

    #[test]
    fn a_role_with_no_column_counterpart_is_refused_not_substituted() {
        for role in [QuantityRole::Mediator, QuantityRole::Selection, QuantityRole::Utility] {
            let mut q = quantity("do(a=1)");
            q.role = role;
            assert_eq!(coordinate_of(&q), Err(CoordinateRefusal::RoleHasNoCoordinate { role }));
        }
    }

    #[test]
    fn every_meaning_maps_to_its_facets_and_back() {
        use DistributionMeaning as M;
        let all = [
            M::ParameterPosterior,
            M::CausalFunctionalPosterior,
            M::PosteriorPredictive,
            M::InterventionalPredictive,
            M::EstimatorSampling,
            M::Bootstrap,
            M::EmpiricalOutcome,
        ];
        for meaning in all {
            let facets = facets_of(meaning);
            assert_eq!(
                meaning_of(facets.subject, facets.basis, facets.reading),
                Ok(meaning),
                "{meaning:?}"
            );
        }
        // The record's rows.
        assert_eq!(
            facets_of(M::InterventionalPredictive),
            MeaningFacets {
                subject: Subject::Outcome,
                basis: Basis::Predictive,
                reading: ReadingKind::Interventional,
                subject_stated: true,
                reading_stated: true,
            }
        );
        assert_eq!(facets_of(M::PosteriorPredictive).reading, ReadingKind::Observational);
        assert_eq!(facets_of(M::CausalFunctionalPosterior).subject, Subject::Functional);
        assert_eq!(facets_of(M::ParameterPosterior).subject, Subject::Parameter);
        assert!(!facets_of(M::ParameterPosterior).reading_stated);
        assert_eq!(facets_of(M::EmpiricalOutcome).basis, Basis::Empirical);
        assert!(!facets_of(M::EstimatorSampling).subject_stated);
        // A parameter posterior, a sampling law and a bootstrap keep their meaning whatever the
        // reading or the estimand's subject is.
        for reading in [ReadingKind::Observational, ReadingKind::Interventional] {
            assert_eq!(
                meaning_of(Subject::Parameter, Basis::Posterior, reading),
                Ok(M::ParameterPosterior)
            );
            assert_eq!(
                meaning_of(Subject::Outcome, Basis::Sampling, reading),
                Ok(M::EstimatorSampling)
            );
            assert_eq!(
                meaning_of(Subject::Functional, Basis::Bootstrap, reading),
                Ok(M::Bootstrap)
            );
        }
    }

    #[test]
    fn a_combination_no_meaning_names_is_refused_naming_it() {
        let refused = [
            (Subject::Outcome, Basis::Predictive, ReadingKind::Counterfactual),
            (Subject::Functional, Basis::Posterior, ReadingKind::Observational),
            (Subject::Outcome, Basis::Empirical, ReadingKind::Interventional),
            (Subject::Outcome, Basis::Enumerated, ReadingKind::Observational),
            (Subject::Disturbance, Basis::Innovation, ReadingKind::Observational),
            (Subject::Outcome, Basis::FixedParameter, ReadingKind::Observational),
            (Subject::Outcome, Basis::WeightedBelief, ReadingKind::Interventional),
            (Subject::Parameter, Basis::Predictive, ReadingKind::Interventional),
        ];
        for (subject, basis, reading) in refused {
            assert_eq!(
                meaning_of(subject, basis, reading),
                Err(NoArtifactMeaning { subject, basis, reading })
            );
        }
        let text = NoArtifactMeaning {
            subject: Subject::Outcome,
            basis: Basis::Enumerated,
            reading: ReadingKind::Observational,
        }
        .to_string();
        assert!(text.contains("enumerated") && text.contains("observational"), "{text}");
    }

    #[test]
    fn the_declaration_of_a_meaning_states_the_meanings_facets() {
        for meaning in [
            DistributionMeaning::ParameterPosterior,
            DistributionMeaning::CausalFunctionalPosterior,
            DistributionMeaning::PosteriorPredictive,
            DistributionMeaning::InterventionalPredictive,
            DistributionMeaning::EstimatorSampling,
            DistributionMeaning::Bootstrap,
            DistributionMeaning::EmpiricalOutcome,
        ] {
            let declaration = meaning_declaration(meaning).unwrap();
            let facets = facets_of(meaning);
            assert_eq!(declaration.subject(), facets.subject);
            assert_eq!(declaration.basis(), facets.basis);
            assert_eq!(declaration.reading().kind(), facets.reading);
        }
    }
}
