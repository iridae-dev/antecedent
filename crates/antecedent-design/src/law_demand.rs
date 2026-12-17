//! A decision over declared laws.
//!
//! A result that carries a declared law is a valid input to a decision: [`LawDemand`] supplies
//! the coordinates of its columns, draws on request in bounded slices (an exact form is never
//! drawn whole), means where the form declares them, and joint rows only when the alignment of
//! the laws admits it.
//!
//! The guard of an outcome input is the predicate on the evidence, and it is one function:
//! [`admit_action_outcome`] ([`outcome_input_admission`] on a declaration,
//! [`ReadingRequirement::admits_facets`] on facets). The subject is an outcome, the basis is
//! predictive (it carries the disturbance, so a parameter posterior is not one), and the reading
//! is interventional in the regime the action names (counterfactual where the utility reads two
//! worlds of one unit). A regime label on a coordinate is not that reading. When the action names
//! a column, the same function checks that column's regime, population and other coordinates, the
//! decision's population, and, for a cross-world port, the disturbance coupling. Ignorability
//! without positivity does not supply an interventional reading. A stored chain record omits the
//! reading; its predictive carrier is the compatibility answer those identities replay, and the
//! regime text is not read. The stored-law source calls the predicate with the declaration of
//! its distribution meaning, the declared-law source with the declaration of each law, a mean
//! grid with no declaration, and the chain with its reading label.
//!
//! A refusal carries the unmet premise with how it could be supplied. Where an assumption could
//! supply it, [`RequiredAssumption`] names it; [`declare_ignorability`] declares the one that
//! turns an observational law into an interventional one, adds its obligations to the law and
//! re-declares it with the lineage, and the obligations are listed with the decision.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use antecedent_contract::propagation_chain::ChainReading;
use antecedent_contract::{
    DistributionMeaning, ExternalRefusal, QuantityMismatch, ScientificQuantity,
};
use antecedent_core::{
    CanonicalEncode, CanonicalWriter, CausalRng, ExecutionContext, SemanticDigest, derive_stream,
};
use antecedent_stats::result_law::{
    AlignmentKey, Basis, ColumnCoordinate, Component, Coordinates, DeclarationError, DeclaredLaw,
    DrawsLaw, LawDeclaration, LawFacets, ObligationRef, Operation, Premise, QuantityCoordinates,
    Reading, ReadingKind, ReadingRequirement, Regime, StandingEffect, Subject, Supply,
    TableOperation, Unmet, jointly_usable,
};
use thiserror::Error;

use crate::decision_contract::{DecisionAction, DecisionContract};
use crate::decision_eval::{DecisionEvalError, DecisionResult, MeanEstimate, SourceReceipt};
use crate::decision_evaluation::{
    DemandSource, DemandSourceError, EvaluationError, execute_source_admitted,
};
use crate::law_carriage::{CarriageRefusal, DrawPlan, OfferedLaw, obligations_id};
use crate::law_vocabulary::{
    CoordinateRefusal, coordinate_of, differing_components, meaning_declaration, named_by,
    regime_of, text_digest,
};
use crate::signal::RefusalBuilder;

/// The functional of a quantity that is an outcome law rather than a summary of one.
const OUTCOME_FUNCTIONAL: &str = "outcome";

/// The kind tag of the obligation that the outcome is ignorable given the law's conditioning set.
pub const IGNORABILITY_KIND: &str = "ignorability_given_conditioning";
/// The kind tag of the obligation that every stratum of the conditioning set has support.
pub const POSITIVITY_KIND: &str = "positivity";
/// The kind tag of the obligation that the columns of a law are the quantities a caller names.
pub const COORDINATE_MAP_KIND: &str = "declared_coordinate_map";

const ASSUMPTION_TAG: &str = "antecedent.law_demand.assumption.v1";
const MAP_TAG: &str = "antecedent.law_demand.coordinate_map.v1";
const RECEIPT_TAG: &str = "antecedent.law_demand.receipt.v1";

// --- the guard ---------------------------------------------------------------------------------

/// Which world an outcome input reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutcomeWorld {
    /// One world under an intervention: the regime the action names, or any when `None`.
    Interventional(Option<Regime>),
    /// Two worlds of one unit, with a declared coupling of the disturbances.
    Counterfactual,
}

/// What an outcome input requires of a law's reading, subject and basis.
///
/// An interventional world that names a regime is [`ReadingRequirement::outcome_input`]: the
/// regime is the intervention schedule, not a label on the coordinate.
#[must_use]
pub fn outcome_input_requirement(world: OutcomeWorld) -> ReadingRequirement {
    match world {
        OutcomeWorld::Interventional(Some(regime)) => ReadingRequirement::outcome_input(regime),
        OutcomeWorld::Interventional(None) => ReadingRequirement::interventional(None)
            .with_subject(Subject::Outcome)
            .with_bases([Basis::Predictive]),
        OutcomeWorld::Counterfactual => ReadingRequirement::counterfactual(None)
            .with_subject(Subject::Outcome)
            .with_bases([Basis::Predictive]),
    }
}

/// The requirement on the subject, basis and transport of an outcome input, in the reading the
/// law itself declares: what is left to say once the reading is granted.
fn own_reading_requirement(kind: ReadingKind) -> ReadingRequirement {
    let requirement = match kind {
        ReadingKind::Interventional => ReadingRequirement::interventional(None),
        ReadingKind::Counterfactual => ReadingRequirement::counterfactual(None),
        _ => ReadingRequirement::observational(),
    };
    requirement.with_subject(Subject::Outcome).with_bases([Basis::Predictive])
}

/// A parameter law becomes an outcome law by a predictive mapping with a declared innovation
/// law: the premise is one that can be derived, not one that only an analyst can state.
const fn refine(unmet: Unmet) -> Unmet {
    match unmet.premise {
        Premise::Subject { found: Subject::Parameter, .. } => {
            Unmet { supply: Supply::Derive, ..unmet }
        }
        _ => unmet,
    }
}

/// The reading entry of [`admit_action_outcome`]: whether the declaration is an outcome law in
/// the world `world` names, with ignorability not standing in for positivity.
///
/// The subject and basis are asked first, in the reading the law declares, so that a premise a
/// reading assumption cannot supply is never hidden behind one that it can. A parameter law is
/// refused with the supply that derives an outcome law from it. A column, a population and a
/// coupling are [`admit_action_outcome`].
///
/// # Errors
/// The unmet premise and how it could be supplied.
pub fn outcome_input_admission(
    declaration: &LawDeclaration,
    world: OutcomeWorld,
) -> Result<(), Unmet> {
    admit_action_outcome(ActionPort {
        evidence: OutcomeEvidence::Declaration(Some(declaration)),
        world,
        column: None,
        wanted: None,
        held: None,
        target_population: None,
        prior_coupling: None,
    })
}

/// Evidence a demand source can offer the outcome predicate.
///
/// A coordinate regime label is not a variant. Facets that omit the reading do not pass.
/// [`OutcomeEvidence::StoredChain`] is the compatibility entry for a chain record whose
/// vocabulary omits the reading: the stored identities keep the predictive-carrier answer,
/// and the regime text on an output coordinate is not read.
#[derive(Clone, Copy, Debug)]
pub enum OutcomeEvidence<'a> {
    /// A declared law, or none when the source is not a law (a mean grid).
    Declaration(Option<&'a LawDeclaration>),
    /// Subject, basis and reading, without coordinates.
    Facets(LawFacets),
    /// A stored chain record's reading label is the predictive carrier, or it is not.
    StoredChain {
        /// `reading` is the chain record's predictive carrier.
        predictive_carrier: bool,
    },
}

/// One action-outcome port: the evidence, the world, and the column the action names.
///
/// `column` and `wanted` are the declaration column and the quantity the action asks for.
/// `held` is that quantity as a carrier without a declaration states it (a chain output, a
/// retained artifact coordinate). `target_population` is the population the decision is about.
/// `prior_coupling` is the disturbance coupling an earlier input of the same action already
/// fixed. Fields left unset are not additional premises.
#[derive(Clone, Copy, Debug)]
pub struct ActionPort<'a> {
    /// The evidence offered to the port.
    pub evidence: OutcomeEvidence<'a>,
    /// The world the action reads.
    pub world: OutcomeWorld,
    /// The declaration column, when the evidence is a declaration.
    pub column: Option<usize>,
    /// The quantity the action asks for.
    pub wanted: Option<&'a ScientificQuantity>,
    /// The quantity the carrier states, when it has no declaration column.
    pub held: Option<&'a ScientificQuantity>,
    /// The population the decision is about.
    pub target_population: Option<&'a str>,
    /// The coupling already fixed for this action.
    pub prior_coupling: Option<&'a SemanticDigest>,
}

/// The one predicate of an action outcome.
///
/// Reading, subject and basis are the declaration or facet check. A named column must be the
/// asked quantity: regime, population and the other coordinates. A cross-world port must carry
/// one disturbance coupling. Ignorability without positivity does not make an observational law
/// interventional. A stored chain's predictive carrier is not a regime and not a coupling.
///
/// # Errors
/// The unmet premise and how it could be supplied.
pub fn admit_action_outcome(port: ActionPort<'_>) -> Result<(), Unmet> {
    match port.evidence {
        OutcomeEvidence::Declaration(None) => {
            Err(Unmet { premise: Premise::Unstated { facet: "reading" }, supply: Supply::None })
        }
        OutcomeEvidence::Declaration(Some(declaration)) => admit_declaration(declaration, &port),
        OutcomeEvidence::Facets(facets) => {
            outcome_input_requirement(port.world).admits_facets(&facets)?;
            if let (Some(held), Some(wanted)) = (port.held, port.wanted) {
                admit_named_quantities(port.column.unwrap_or(0), held, wanted)?;
            }
            admit_target_population(port.column.unwrap_or(0), port.wanted, port.target_population)?;
            match (port.world, facets.reading) {
                (OutcomeWorld::Counterfactual, Some(Reading::Counterfactual { coupling })) => {
                    if let Some(expected) = port.prior_coupling
                        && *expected != coupling
                    {
                        return Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume });
                    }
                    Ok(())
                }
                (OutcomeWorld::Counterfactual, _) => {
                    Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume })
                }
                _ => Ok(()),
            }
        }
        OutcomeEvidence::StoredChain { predictive_carrier } => {
            if let (Some(held), Some(wanted)) = (port.held, port.wanted) {
                admit_named_quantities(port.column.unwrap_or(0), held, wanted)?;
            }
            admit_target_population(port.column.unwrap_or(0), port.wanted, port.target_population)?;
            match port.world {
                OutcomeWorld::Interventional(Some(_)) | OutcomeWorld::Counterfactual => {
                    Err(Unmet {
                        premise: Premise::Reading {
                            required: match port.world {
                                OutcomeWorld::Counterfactual => ReadingKind::Counterfactual,
                                OutcomeWorld::Interventional(_) => ReadingKind::Interventional,
                            },
                            found: ReadingKind::Observational,
                        },
                        supply: Supply::Assume,
                    })
                }
                OutcomeWorld::Interventional(None) => {
                    if predictive_carrier {
                        Ok(())
                    } else {
                        Err(Unmet {
                            premise: Premise::Unstated { facet: "reading" },
                            supply: Supply::Assume,
                        })
                    }
                }
            }
        }
    }
}

fn admit_declaration(declaration: &LawDeclaration, port: &ActionPort<'_>) -> Result<(), Unmet> {
    let of_the_law = own_reading_requirement(declaration.reading().kind());
    declaration.reading_admits(&of_the_law).map_err(refine)?;
    declaration.reading_admits(&outcome_input_requirement(port.world))?;
    if declaration.obligations().iter().any(|o| o.kind() == IGNORABILITY_KIND)
        && !declaration.obligations().iter().any(|o| o.kind() == POSITIVITY_KIND)
    {
        return Err(Unmet {
            premise: Premise::Reading {
                required: ReadingKind::Interventional,
                found: declaration.reading().kind(),
            },
            supply: Supply::Assume,
        });
    }
    if let Some(wanted) = port.wanted {
        let width = declaration.coordinates().columns().len();
        let column = port.column.ok_or(Unmet {
            premise: Premise::Columns { required: width, found: 0 },
            supply: Supply::None,
        })?;
        let coordinate = declaration.coordinates().column(column).ok_or(Unmet {
            premise: Premise::Columns { required: width, found: column },
            supply: Supply::None,
        })?;
        admit_column(column, coordinate, wanted)?;
        admit_target_population(column, Some(wanted), port.target_population)?;
    }
    if let OutcomeWorld::Counterfactual = port.world
        && let Reading::Counterfactual { coupling } = declaration.reading()
        && let Some(expected) = port.prior_coupling
        && expected != coupling
    {
        return Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume });
    }
    Ok(())
}

fn admit_column(
    column: usize,
    coordinate: &ColumnCoordinate,
    wanted: &ScientificQuantity,
) -> Result<(), Unmet> {
    let denoted = coordinate_of(wanted).map_err(|_| Unmet {
        premise: Premise::Coordinate { column, component: Component::Role },
        supply: Supply::None,
    })?;
    if let Some(component) = differing_components(coordinate, &denoted).into_iter().next() {
        return Err(component_unmet(column, component));
    }
    Ok(())
}

fn admit_named_quantities(
    column: usize,
    held: &ScientificQuantity,
    wanted: &ScientificQuantity,
) -> Result<(), Unmet> {
    match held.require_same_coordinate(wanted) {
        Ok(()) => Ok(()),
        Err(mismatch) => Err(component_unmet(column, component_of(mismatch))),
    }
}

fn admit_target_population(
    column: usize,
    wanted: Option<&ScientificQuantity>,
    target_population: Option<&str>,
) -> Result<(), Unmet> {
    if let (Some(wanted), Some(target)) = (wanted, target_population)
        && wanted.population_id != target
    {
        return Err(component_unmet(column, Component::Population));
    }
    Ok(())
}

fn component_of(mismatch: QuantityMismatch) -> Component {
    match mismatch {
        QuantityMismatch::InvalidCoordinate | QuantityMismatch::Variable => Component::Variable,
        QuantityMismatch::Units => Component::Units,
        QuantityMismatch::Population => Component::Population,
        QuantityMismatch::Regime => Component::Regime,
        QuantityMismatch::Horizon => Component::Horizon,
        QuantityMismatch::Functional => Component::Functional,
        QuantityMismatch::Conditioning => Component::Conditioning,
        QuantityMismatch::Transform => Component::Transform,
    }
}

fn component_unmet(column: usize, component: Component) -> Unmet {
    let supply = component.supply();
    let premise = if component == Component::Regime {
        Premise::Regime
    } else {
        Premise::Coordinate { column, component }
    };
    Unmet { premise, supply }
}

/// Whether `held` and `wanted` are the same outcome coordinates.
///
/// This is [`admit_action_outcome`] for an interventional predictive reading with no further
/// premise: the comparison is the column's regime, population and other coordinates.
#[must_use]
pub fn outcome_coordinates_match(held: &ScientificQuantity, wanted: &ScientificQuantity) -> bool {
    admit_action_outcome(ActionPort {
        evidence: OutcomeEvidence::Facets(LawFacets {
            subject: Some(Subject::Outcome),
            basis: Some(Basis::Predictive),
            reading: Some(Reading::Interventional),
        }),
        world: OutcomeWorld::Interventional(None),
        column: Some(0),
        wanted: Some(wanted),
        held: Some(held),
        target_population: None,
        prior_coupling: None,
    })
    .is_ok()
}

/// Whether `evidence` answers an interventional outcome input.
///
/// This is [`admit_action_outcome`] with no named column. Declarations and facets are the
/// reading check. A stored chain record answers only as a predictive carrier. None of the three
/// reads a regime label.
#[must_use]
pub fn answers_outcome_input(evidence: OutcomeEvidence<'_>) -> bool {
    admit_action_outcome(ActionPort {
        evidence,
        world: OutcomeWorld::Interventional(None),
        column: None,
        wanted: None,
        held: None,
        target_population: None,
        prior_coupling: None,
    })
    .is_ok()
}

/// Standing a decision carries forward from `input_rank`.
///
/// The decide operation preserves standing. A break or an unmeasurable result carries the
/// floor. The result is never a higher rank than the input.
#[must_use]
pub fn carried_decision_standing(input_rank: u32) -> u32 {
    match TableOperation::Decide.specification().groups[0].effect.standing {
        StandingEffect::Preserves => input_rank,
        _ => 0,
    }
}

/// The stored-chain entry of [`answers_outcome_input`].
///
/// `reading` is the chain record's reading label. A predictive carrier stays one, so existing
/// chain identities replay. The label is not a regime, and it is not an interventional reading.
#[must_use]
pub fn stored_chain_answers_outcome(reading: &str) -> bool {
    answers_outcome_input(OutcomeEvidence::StoredChain {
        predictive_carrier: reading == ChainReading::Predictive.as_str(),
    })
}

/// Whether draws of a distribution meaning can answer an outcome input in one interventional
/// world: [`answers_outcome_input`] on the declaration the meaning states.
#[must_use]
pub fn meaning_answers_outcome_input(meaning: DistributionMeaning) -> bool {
    meaning_declaration(meaning).is_ok_and(|declaration| {
        answers_outcome_input(OutcomeEvidence::Declaration(Some(&declaration)))
    })
}

fn world_of(
    action: &DecisionAction,
    constraints: &[crate::decision_contract::HardConstraint],
) -> OutcomeWorld {
    let spans_regimes = |expr: &crate::decision_contract::UtilityExpr| {
        let used = expr.inputs_used();
        let mut regimes =
            used.iter().filter_map(|&index| action.inputs.get(index)).map(|input| &input.regime_id);
        regimes.next().is_some_and(|first| regimes.any(|regime| regime != first))
    };
    let cross_world_constraint = |constraint: &crate::decision_contract::HardConstraint| {
        (constraint.applies_to.is_empty() || constraint.applies_to.contains(&action.id))
            && spans_regimes(&constraint.expr)
    };
    if spans_regimes(&action.utility) || constraints.iter().any(cross_world_constraint) {
        OutcomeWorld::Counterfactual
    } else {
        OutcomeWorld::Interventional(None)
    }
}

// --- assumptions -------------------------------------------------------------------------------

/// An assumption that would supply a premise a decision input lacks.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RequiredAssumption {
    /// An observational law is the interventional law: the outcome is ignorable given the law's
    /// conditioning set, with positivity.
    IgnorabilityGivenConditioning {
        /// The conditioning events of the law's columns.
        conditioning: Vec<SemanticDigest>,
    },
    /// A law interventional in another regime stands for the regime the action names.
    RegimeEquivalence,
    /// A law of parameters becomes a law of outcomes under an observation model.
    ObservationModel,
    /// The worlds the utility reads share their disturbances by a declared coupling.
    DisturbanceCoupling,
}

impl RequiredAssumption {
    /// What the assumption states.
    #[must_use]
    pub const fn statement(&self) -> &'static str {
        match self {
            Self::IgnorabilityGivenConditioning { .. } => {
                "ignorability given the law's conditioning set, with positivity"
            }
            Self::RegimeEquivalence => "the law's regime stands for the regime the action names",
            Self::ObservationModel => {
                "an observation model that turns the law of parameters into a law of outcomes"
            }
            Self::DisturbanceCoupling => {
                "a declared coupling of the disturbances of the worlds the utility reads"
            }
        }
    }
}

/// The assumption that would supply `unmet` for a law with `declaration`, when one can.
#[must_use]
pub fn required_assumption(
    declaration: &LawDeclaration,
    unmet: &Unmet,
) -> Option<RequiredAssumption> {
    if unmet.supply != Supply::Assume {
        return None;
    }
    match unmet.premise {
        Premise::Reading {
            required: ReadingKind::Interventional,
            found: ReadingKind::Observational,
        }
        | Premise::Unstated { facet: "reading" } => {
            Some(RequiredAssumption::IgnorabilityGivenConditioning {
                conditioning: conditioning_of(declaration),
            })
        }
        Premise::Reading { required: ReadingKind::Counterfactual, .. } | Premise::Coupling => {
            Some(RequiredAssumption::DisturbanceCoupling)
        }
        Premise::Regime => Some(RequiredAssumption::RegimeEquivalence),
        Premise::Basis { .. } => Some(RequiredAssumption::ObservationModel),
        _ => None,
    }
}

fn conditioning_of(declaration: &LawDeclaration) -> Vec<SemanticDigest> {
    let mut events: Vec<SemanticDigest> = declaration
        .coordinates()
        .columns()
        .iter()
        .flat_map(|column| column.conditioning().iter().copied())
        .collect();
    events.sort();
    events.dedup();
    events
}

/// A declared law with the quantity each of its columns is, in the contract's vocabulary.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedLaw {
    /// The law.
    pub law: DeclaredLaw,
    /// One quantity per column, in column order.
    pub names: Vec<ScientificQuantity>,
}

/// A law as offered to a decision, with the quantity each of its columns is.
#[derive(Clone, Debug, PartialEq)]
pub struct OfferedLawInput {
    /// The law, a set of laws or a family indexed by an initial state.
    pub law: OfferedLaw,
    /// One quantity per column, in column order.
    pub names: Vec<ScientificQuantity>,
}

/// `derived` under `coordinates` and `reading`. The lineage, obligations, evidence and transport
/// stay the ones [`LawDeclaration::derived`] unioned.
fn redeclare(
    derived: &LawDeclaration,
    coordinates: Coordinates,
    reading: Reading,
) -> Result<LawDeclaration, DeclarationError> {
    derived.clone().with_coordinates_and_reading(coordinates, reading)
}

/// The column with its regime replaced.
fn with_regime(column: &ColumnCoordinate, regime: Regime) -> ColumnCoordinate {
    let mut rebuilt = ColumnCoordinate::new(QuantityCoordinates { regime, ..*column.quantity() });
    if let Some(variable) = column.variable() {
        rebuilt = rebuilt.with_variable(variable);
    }
    if let Some(role) = column.role() {
        rebuilt = rebuilt.with_role(role);
    }
    for event in column.conditioning() {
        rebuilt = rebuilt.with_conditioning(*event);
    }
    if let Some(transform) = column.transform() {
        rebuilt = rebuilt.with_transform(*transform);
    }
    rebuilt
}

/// Declare the law on the quantities `named` gives it.
///
/// A law whose columns already are the coordinates the quantities denote is returned as it is.
/// Otherwise the columns are re-declared as those coordinates (the caller's declared map of the
/// law's columns onto the contract's quantities): the law has a new identity derived from the
/// old one and carries the obligation that the map holds.
///
/// # Errors
/// [`LawDemandRefusal::NameCount`] or [`LawDemandRefusal::Coordinate`] for quantities that do
/// not name every column, and [`LawDemandRefusal::Declaration`] when the reading contradicts
/// the quantities' regimes (an interventional law named with the observational regime).
pub fn bind_quantities(named: &NamedLaw) -> Result<NamedLaw, LawDemandRefusal> {
    let declaration = named.law.declaration();
    let columns = named.law.law().dimension();
    if named.names.len() != columns {
        return Err(LawDemandRefusal::NameCount { names: named.names.len(), columns });
    }
    let mut wanted = Vec::with_capacity(columns);
    let mut consistent = true;
    for (column, name) in named.names.iter().enumerate() {
        let denoted = coordinate_of(name)
            .map_err(|reason| LawDemandRefusal::Coordinate { column, reason })?;
        if declaration.coordinates().column(column) != Some(&denoted) {
            consistent = false;
        }
        wanted.push(denoted);
    }
    if consistent {
        return Ok(named.clone());
    }
    let coordinates = Coordinates::per_column(wanted)?;
    let identity = named.law.identity();
    let mut map = CanonicalWriter::new(MAP_TAG);
    map.bytes(identity.as_bytes());
    declaration.coordinates().encode(&mut map);
    coordinates.encode(&mut map);
    let obligation =
        ObligationRef::new(SemanticDigest::from_bytes(map.finish()), COORDINATE_MAP_KIND);
    let lineage = text_digest(MAP_TAG, "bind_quantities");
    let derived = LawDeclaration::derived(
        (declaration, &identity),
        &[],
        &lineage,
        std::slice::from_ref(&obligation),
    );
    let redeclared = redeclare(&derived, coordinates, *declaration.reading())?;
    let law = DeclaredLaw::new(named.law.law().clone(), redeclared, named.law.origin().clone())?;
    Ok(NamedLaw { law, names: named.names.clone() })
}

/// Ignorability or positivity bound to the law that is being re-declared, the intervention
/// regimes, and the conditioning events of its columns.
fn assumption_obligation(
    parent: &SemanticDigest,
    kind: &str,
    regimes: &[Regime],
    conditioning: &[SemanticDigest],
) -> ObligationRef {
    let mut writer = CanonicalWriter::new(ASSUMPTION_TAG);
    writer.bytes(parent.as_bytes()).text(kind);
    writer.ordered_items(regimes, |writer, regime| {
        writer.bytes(regime.identity().as_bytes());
    });
    writer.digest_set(conditioning.iter().map(|event| *event.as_bytes()).collect());
    ObligationRef::new(SemanticDigest::from_bytes(writer.finish()), kind)
}

/// Declare that an observational law of outcomes is the interventional law of the regimes
/// `regime_ids` (one per column): the outcome is ignorable given the law's conditioning set,
/// with positivity.
///
/// The law is re-declared interventional with each column in its regime, carrying the two
/// obligations ([`IGNORABILITY_KIND`], [`POSITIVITY_KIND`]) beside those it already had, and a
/// declaration derived from the old one, so the new law has an identity of its own. The
/// quantities are renamed to the regimes. The obligations are listed with a decision that
/// rests on the law.
///
/// # Errors
/// [`LawDemandRefusal::AssumptionNotApplicable`] for a law that is not observational, a list of
/// regimes that is not one per column, or the observed regime named as an intervention;
/// [`LawDemandRefusal::Declaration`] from the re-declaration.
pub fn declare_ignorability(
    named: &NamedLaw,
    regime_ids: &[&str],
) -> Result<NamedLaw, LawDemandRefusal> {
    let declaration = named.law.declaration();
    let columns = named.law.law().dimension();
    if declaration.reading().kind() != ReadingKind::Observational {
        return Err(LawDemandRefusal::AssumptionNotApplicable {
            reason: "only an observational law is declared interventional under ignorability",
        });
    }
    if regime_ids.len() != columns || named.names.len() != columns {
        return Err(LawDemandRefusal::AssumptionNotApplicable {
            reason: "name the regime and the quantity of every column",
        });
    }
    let regimes: Vec<Regime> = regime_ids.iter().map(|id| regime_of(id)).collect();
    if regimes.iter().any(Regime::is_observed) {
        return Err(LawDemandRefusal::AssumptionNotApplicable {
            reason: "the observed regime is not an intervention",
        });
    }
    let mut replaced = Vec::with_capacity(columns);
    for (column, regime) in regimes.iter().enumerate() {
        let Some(old) = declaration.coordinates().column(column) else {
            return Err(LawDemandRefusal::NameCount { names: named.names.len(), columns });
        };
        replaced.push(with_regime(old, *regime));
    }
    let coordinates = Coordinates::per_column(replaced)?;
    let identity = named.law.identity();
    let conditioning = conditioning_of(declaration);
    let added = [
        assumption_obligation(&identity, IGNORABILITY_KIND, &regimes, &conditioning),
        assumption_obligation(&identity, POSITIVITY_KIND, &regimes, &conditioning),
    ];
    let mut lineage = CanonicalWriter::new(ASSUMPTION_TAG);
    lineage.text("declare_ignorability");
    // The regimes are the rest of the stream, each a digest of fixed width.
    for regime in antecedent_core::canonical_order::ordered(regimes.iter().collect::<Vec<_>>()) {
        lineage.bytes(regime.identity().as_bytes());
    }
    let lineage = SemanticDigest::from_bytes(lineage.finish());
    let derived = LawDeclaration::derived((declaration, &identity), &[], &lineage, &added);
    let redeclared = redeclare(&derived, coordinates, Reading::Interventional)?;
    let law = DeclaredLaw::new(named.law.law().clone(), redeclared, named.law.origin().clone())?;
    let names = named
        .names
        .iter()
        .zip(regime_ids)
        .map(|(name, regime_id)| {
            let mut renamed = name.clone();
            (*regime_id).clone_into(&mut renamed.regime_id);
            renamed
        })
        .collect();
    Ok(NamedLaw { law, names })
}

// --- refusals ----------------------------------------------------------------------------------

/// An outcome input that a law does not answer.
#[derive(Clone, Debug, PartialEq)]
pub struct OutcomeRefusal {
    /// The action that reads the input.
    pub action: String,
    /// The position of the input.
    pub input: usize,
    /// The premise that is unmet and how it could be supplied.
    pub unmet: Unmet,
    /// The assumption that would supply it, when an assumption can.
    pub assumption: Option<RequiredAssumption>,
}

impl fmt::Display for OutcomeRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "action {} input {}: {}", self.action, self.input, self.unmet)?;
        if let Some(assumption) = &self.assumption {
            write!(f, "; declare the assumption: {}", assumption.statement())?;
        }
        Ok(())
    }
}

impl std::error::Error for OutcomeRefusal {}

/// Why a decision over declared laws was refused.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum LawDemandRefusal {
    /// A law could not be carried or offered as a law.
    #[error("{0}")]
    Carriage(#[from] CarriageRefusal),
    /// No law was offered.
    #[error("no law was offered to the decision")]
    NoLaws,
    /// The quantities given are not as many as the columns of the law.
    #[error("{names} quantities name a law of {columns} columns; name every column")]
    NameCount {
        /// The quantities given.
        names: usize,
        /// The columns of the law.
        columns: usize,
    },
    /// A quantity has no coordinate, or denotes another coordinate than its column.
    #[error("column {column}: {reason}")]
    Coordinate {
        /// The column.
        column: usize,
        /// Why.
        reason: CoordinateRefusal,
    },
    /// A declaration was refused.
    #[error("declaration: {0}")]
    Declaration(#[from] DeclarationError),
    /// Stored draw sets of different counts cannot be rows of one decision.
    #[error("stored laws hold {first} and {other} draws; a decision reads one row count")]
    DrawCountsDisagree {
        /// One count.
        first: usize,
        /// Another.
        other: usize,
    },
    /// Weights belong to the rows of one law.
    #[error("weighted draws are read from one law; several laws have no common weights")]
    WeightsNeedOneLaw,
    /// An exact law needs a draw count.
    #[error("exact laws are read as draws: plan at least one draw")]
    NoDraws,
    /// An action's input names a quantity no offered law holds.
    #[error("action {action} input {input} names a quantity no offered law holds")]
    NoCoordinate {
        /// The action.
        action: String,
        /// The input position.
        input: usize,
    },
    /// An outcome input that its law does not answer.
    #[error("{0}")]
    OutcomeInput(OutcomeRefusal),
    /// The assumption cannot be declared on this law.
    #[error("{reason}")]
    AssumptionNotApplicable {
        /// Why not.
        reason: &'static str,
    },
    /// The demand executor refused.
    #[error("{0}")]
    Evaluation(EvaluationError),
}

impl LawDemandRefusal {
    /// The structured refusal: a registered reason code and a `law_demand.` detail.
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        let assumption = antecedent_core::reason_code!("bridge_assumption_missing");
        let substitution = antecedent_core::reason_code!("bridge_substitution_refused");
        let mismatch = antecedent_core::reason_code!("distribution_meaning_mismatch");
        let coordinate = antecedent_core::reason_code!("quantity_semantics_mismatch");
        let resource = antecedent_core::reason_code!("execution_resource_limit");
        let invalid = antecedent_core::reason_code!("invalid_argument");
        let build = |code: &'static str, detail: &str| {
            RefusalBuilder::new(code, "decide", detail).supplied(self.to_string())
        };
        match self {
            Self::OutcomeInput(refusal) => {
                let (code, detail) = if refusal.assumption.is_some() {
                    (assumption, antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED)
                } else if refusal.unmet.supply == Supply::Derive {
                    (
                        substitution,
                        antecedent_core::reason_details::law_demand::OUTCOME_INPUT_SUBSTITUTION,
                    )
                } else {
                    (mismatch, antecedent_core::reason_details::law_demand::OUTCOME_INPUT_UNMET)
                };
                build(code, detail)
                    .offending(format!("action {} input {}", refusal.action, refusal.input))
                    .expected("a predictive law of an outcome under the action's regime")
                    .build()
            }
            Self::Carriage(CarriageRefusal::Unmet(unmet)) => {
                if unmet.supply == Supply::Assume {
                    build(
                        assumption,
                        antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED,
                    )
                    .build()
                } else {
                    build(
                        antecedent_core::reason_code!("external_capability_missing"),
                        antecedent_core::reason_details::law_demand::OPERATION_UNDECLARED,
                    )
                    .build()
                }
            }
            Self::Carriage(
                CarriageRefusal::SetIsNotALaw { .. } | CarriageRefusal::StateLawRequired { .. },
            ) => {
                build(assumption, antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED)
                    .build()
            }
            Self::Carriage(CarriageRefusal::Meaning(_)) => {
                build(mismatch, antecedent_core::reason_details::law_demand::NO_ARTIFACT_MEANING)
                    .build()
            }
            Self::Carriage(CarriageRefusal::Admission(_)) => {
                build(resource, antecedent_core::reason_details::law_demand::RESOURCE).build()
            }
            Self::Carriage(
                CarriageRefusal::NameCount { .. } | CarriageRefusal::Coordinate { .. },
            )
            | Self::NameCount { .. }
            | Self::Coordinate { .. }
            | Self::NoCoordinate { .. } => {
                build(coordinate, antecedent_core::reason_details::law_demand::COORDINATE).build()
            }
            Self::Evaluation(
                EvaluationError::Admission { .. }
                | EvaluationError::ScratchTooSmall { .. }
                | EvaluationError::RetentionExceeded { .. }
                | EvaluationError::Cancelled { .. },
            ) => build(resource, antecedent_core::reason_details::law_demand::RESOURCE).build(),
            Self::Evaluation(EvaluationError::Evaluation(
                DecisionEvalError::JointLawRequired { .. },
            )) => build(
                antecedent_core::reason_code!("joint_law_required"),
                antecedent_core::reason_details::law_demand::JOINT_ROWS_REQUIRED,
            )
            .build(),
            Self::Evaluation(_) => build(
                antecedent_core::reason_code!("decision_contract_unsatisfied"),
                antecedent_core::reason_details::law_demand::EVALUATION,
            )
            .build(),
            Self::Carriage(_)
            | Self::NoLaws
            | Self::Declaration(_)
            | Self::DrawCountsDisagree { .. }
            | Self::WeightsNeedOneLaw
            | Self::NoDraws
            | Self::AssumptionNotApplicable { .. } => {
                build(invalid, antecedent_core::reason_details::law_demand::DECLARATION).build()
            }
        }
    }
}

// --- the source --------------------------------------------------------------------------------

/// The draws of one law inside the source.
struct Member {
    law: DeclaredLaw,
    first: usize,
    width: usize,
    seed: u64,
    rng: CausalRng,
    cursor: usize,
}

impl Member {
    fn fill(
        &mut self,
        start: usize,
        rows: usize,
        out: &mut [f64],
        total_width: usize,
        ctx: &ExecutionContext,
    ) -> Result<(), DemandSourceError> {
        if let Some(draws) = self.law.law().as_draws() {
            let width = draws.dimension();
            let values = draws.values();
            for row in 0..rows {
                let base = (start + row) * width;
                for column in 0..width {
                    out[row * total_width + self.first + column] = values[base + column];
                }
            }
            return Ok(());
        }
        if start == 0 {
            self.rng = CausalRng::from_seed(self.seed);
            self.cursor = 0;
        }
        if start != self.cursor {
            return Err(DemandSourceError::new(
                "an exact law is read in order from its stream: start at its next draw",
            ));
        }
        let drawn = self
            .law
            .law()
            .sample(rows, &mut self.rng, ctx)
            .map_err(|error| DemandSourceError::new(error.to_string()))?;
        let values = drawn.values();
        for row in 0..rows {
            for column in 0..self.width {
                out[row * total_width + self.first + column] = values[row * self.width + column];
            }
        }
        self.cursor += rows;
        Ok(())
    }
}

/// Declared laws offered as a demand source.
///
/// Each law is a block of columns named by quantities of the contract. A stored draw set is read
/// as it is, with its weights; an exact form is drawn on request, in the slices the executor's
/// budget allows, from one stream per law seeded by the plan, and is never materialised whole.
/// The source supplies means when every law declares them and no input is an outcome law (a
/// mean is not one). Its rows are paired when it is one law whose columns are paired, or
/// several stored laws under one alignment key; otherwise they are independent marginals.
pub struct LawDemand<'a> {
    ctx: &'a ExecutionContext,
    members: Vec<Member>,
    coordinates: Vec<ScientificQuantity>,
    total: usize,
    seed: u64,
    weights: Option<Vec<f64>>,
}

impl<'a> LawDemand<'a> {
    /// The source of `laws` under `plan`.
    ///
    /// Each law must declare its columns as the quantities it is named by (see
    /// [`bind_quantities`] for a law of another producer) and a sample. Stored draw sets fix the
    /// number of rows; otherwise `plan.draws` does.
    ///
    /// # Errors
    /// [`LawDemandRefusal`] for no law, quantities that do not name the columns, a law that
    /// declares no sample (the supply is named), stored sets of different counts, weights over
    /// several laws, or no draws.
    pub fn new(
        ctx: &'a ExecutionContext,
        laws: Vec<NamedLaw>,
        plan: DrawPlan,
    ) -> Result<Self, LawDemandRefusal> {
        if laws.is_empty() {
            return Err(LawDemandRefusal::NoLaws);
        }
        let stored: Vec<usize> =
            laws.iter().filter_map(|named| named.law.law().as_draws().map(DrawsLaw::len)).collect();
        let total = match stored.first() {
            Some(&first) => {
                if let Some(&other) = stored.iter().find(|count| **count != first) {
                    return Err(LawDemandRefusal::DrawCountsDisagree { first, other });
                }
                first
            }
            None => plan.draws,
        };
        if total == 0 {
            return Err(LawDemandRefusal::NoDraws);
        }
        let mut members = Vec::with_capacity(laws.len());
        let mut coordinates = Vec::new();
        let mut first = 0;
        for (index, named) in laws.into_iter().enumerate() {
            let width = named.law.law().dimension();
            if named.names.len() != width {
                return Err(LawDemandRefusal::NameCount {
                    names: named.names.len(),
                    columns: width,
                });
            }
            for (column, name) in named.names.iter().enumerate() {
                let Some(declared) = named.law.declaration().coordinates().column(column) else {
                    return Err(LawDemandRefusal::NameCount {
                        names: named.names.len(),
                        columns: width,
                    });
                };
                named_by(declared, name)
                    .map_err(|reason| LawDemandRefusal::Coordinate { column, reason })?;
            }
            named
                .law
                .requires(Operation::Sample)
                .map_err(|unmet| LawDemandRefusal::Carriage(CarriageRefusal::Unmet(unmet)))?;
            coordinates.extend(named.names.iter().cloned());
            let seed = derive_stream(plan.seed, index as u64);
            members.push(Member {
                law: named.law,
                first,
                width,
                seed,
                rng: CausalRng::from_seed(seed),
                cursor: 0,
            });
            first += width;
        }
        let weighted = |member: &Member| {
            member.law.law().as_draws().is_some_and(|draws| draws.weights().is_some())
        };
        let weights = if let [only] = members.as_slice() {
            only.law.law().as_draws().and_then(DrawsLaw::weights).map(|raw| {
                let sum: f64 = raw.iter().sum();
                raw.iter().map(|weight| weight / sum).collect::<Vec<f64>>()
            })
        } else if members.iter().any(weighted) {
            return Err(LawDemandRefusal::WeightsNeedOneLaw);
        } else {
            None
        };
        Ok(Self { ctx, members, coordinates, total, seed: plan.seed, weights })
    }

    fn locate(&self, column: usize) -> Option<(&Member, usize)> {
        self.members
            .iter()
            .find(|member| column >= member.first && column < member.first + member.width)
            .map(|member| (member, column - member.first))
    }

    /// The obligations the laws rest on, sorted and without repeats.
    #[must_use]
    pub fn obligations(&self) -> Vec<ObligationRef> {
        let mut all: Vec<ObligationRef> = self
            .members
            .iter()
            .flat_map(|member| member.law.declaration().obligations().iter().cloned())
            .collect();
        all.sort();
        all.dedup();
        all
    }

    /// The assumptions the decision stands on beyond the contract's: the obligations of the
    /// laws, and how the laws of separate inputs are read.
    #[must_use]
    pub fn listed_assumptions(&self) -> Vec<String> {
        let mut listed: Vec<String> = self
            .obligations()
            .iter()
            .map(|obligation| {
                format!(
                    "declared obligation {} ({})",
                    obligation.kind(),
                    obligation.digest().to_hex()
                )
            })
            .collect();
        if !self.joint() {
            listed.push(
                "the columns of the declared laws are not paired rows; the expected value of \
                 perfect information reads them as independent"
                    .into(),
            );
        }
        listed
    }

    fn guard_column(
        &self,
        column: usize,
        world: OutcomeWorld,
        wanted: &ScientificQuantity,
        target_population: Option<&str>,
        prior_coupling: Option<&SemanticDigest>,
    ) -> Result<(), Unmet> {
        let Some((member, local)) = self.locate(column) else {
            return Err(Unmet {
                premise: Premise::Columns { required: self.coordinates.len(), found: column },
                supply: Supply::None,
            });
        };
        admit_action_outcome(ActionPort {
            evidence: OutcomeEvidence::Declaration(Some(member.law.declaration())),
            world,
            column: Some(local),
            wanted: Some(wanted),
            held: None,
            target_population,
            prior_coupling,
        })
    }

    fn exact_column(&self, wanted: &ScientificQuantity) -> Option<usize> {
        self.coordinates.iter().position(|held| held.require_same_coordinate(wanted).is_ok())
    }

    /// Check every input of `contract` against the laws before anything is drawn.
    ///
    /// An input that is an outcome law must pass [`admit_action_outcome`] for the world its
    /// action reads, on the column of that quantity. A refusal names the unmet premise with its
    /// supply, and the assumption that would supply it when an assumption can.
    ///
    /// # Errors
    /// [`LawDemandRefusal::OutcomeInput`], [`LawDemandRefusal::NoCoordinate`] for an input no
    /// law holds, or the contract's own refusal.
    pub fn check_inputs(&self, contract: &DecisionContract) -> Result<(), LawDemandRefusal> {
        contract
            .validate()
            .map_err(|error| LawDemandRefusal::Evaluation(EvaluationError::Contract(error)))?;
        for action in &contract.actions {
            let world = world_of(action, &contract.constraints);
            let mut action_coupling = None;
            for (input, wanted) in action.inputs.iter().enumerate() {
                let missing =
                    || LawDemandRefusal::NoCoordinate { action: action.id.clone(), input };
                let outcome = wanted.functional_id == OUTCOME_FUNCTIONAL;
                let column = if let Some(column) = self.exact_column(wanted) {
                    column
                } else if outcome {
                    self.coordinates
                        .iter()
                        .position(|held| held.variable_id == wanted.variable_id)
                        .ok_or_else(missing)?
                } else {
                    return Err(missing());
                };
                if !outcome {
                    continue;
                }
                self.guard_column(
                    column,
                    world,
                    wanted,
                    Some(contract.target_population.as_str()),
                    action_coupling.as_ref(),
                )
                .map_err(|unmet| {
                    let assumption = self.locate(column).and_then(|(member, _)| {
                        required_assumption(member.law.declaration(), &unmet)
                    });
                    LawDemandRefusal::OutcomeInput(OutcomeRefusal {
                        action: action.id.clone(),
                        input,
                        unmet,
                        assumption,
                    })
                })?;
                if world == OutcomeWorld::Counterfactual
                    && let Some((member, _)) = self.locate(column)
                    && let Reading::Counterfactual { coupling } = member.law.declaration().reading()
                {
                    action_coupling = Some(*coupling);
                }
            }
        }
        Ok(())
    }
}

impl DemandSource for LawDemand<'_> {
    fn coordinates(&self) -> &[ScientificQuantity] {
        &self.coordinates
    }

    fn receipt(&self) -> SourceReceipt {
        let obligations = self.obligations();
        let snapshot = if let [only] = self.members.as_slice() {
            only.law.identity().to_hex()
        } else {
            let mut writer = CanonicalWriter::new(RECEIPT_TAG);
            // The members are the whole stream, each a digest of fixed width.
            for member in
                antecedent_core::canonical_order::ordered(self.members.iter().collect::<Vec<_>>())
            {
                writer.bytes(member.law.identity().as_bytes());
            }
            SemanticDigest::from_bytes(writer.finish()).to_hex()
        };
        let stored = self.members.iter().all(|member| member.law.law().as_draws().is_some());
        SourceReceipt {
            provider_id: "antecedent.declared_law".into(),
            snapshot_id: snapshot,
            rng_id: if stored {
                "stored_draws".into()
            } else {
                format!("splitmix64:seed={}", self.seed)
            },
            causal_contract_id: obligations_id(&obligations),
        }
    }

    fn mean_estimate(&self) -> MeanEstimate {
        if self.members.iter().all(|member| member.law.declaration().basis() == Basis::Posterior) {
            MeanEstimate::Posterior
        } else {
            MeanEstimate::Frequentist
        }
    }

    fn means(&mut self) -> Result<Vec<f64>, DemandSourceError> {
        let mut means = Vec::with_capacity(self.coordinates.len());
        for member in &self.members {
            let mean = member
                .law
                .law()
                .mean()
                .map_err(|error| DemandSourceError::new(error.to_string()))?;
            means.extend(mean);
        }
        Ok(means)
    }

    fn supplies_means(&self) -> bool {
        self.members.iter().all(|member| member.law.declares(Operation::Mean))
            && self.coordinates.iter().all(|held| held.functional_id != OUTCOME_FUNCTIONAL)
    }

    fn supplies_draws(&self) -> bool {
        true
    }

    fn joint(&self) -> bool {
        if let [only] = self.members.as_slice() {
            return only.law.law().as_draws().is_none_or(|draws| {
                draws.dimension() == 1 || !matches!(draws.alignment(), AlignmentKey::Unaligned)
            });
        }
        let mut keys =
            self.members.iter().map(|member| member.law.law().as_draws().map(DrawsLaw::alignment));
        match keys.next() {
            Some(Some(first)) => keys.all(|key| key.is_some_and(|key| jointly_usable(first, key))),
            _ => false,
        }
    }

    fn answers_outcome_law(&self) -> bool {
        self.members.iter().all(|member| {
            answers_outcome_input(OutcomeEvidence::Declaration(Some(member.law.declaration())))
        })
    }

    fn admits_outcome_input(&self, column: usize, action: &DecisionAction, input: usize) -> bool {
        action.inputs.get(input).is_some_and(|wanted| {
            self.guard_column(column, world_of(action, &[]), wanted, None, None).is_ok()
        })
    }

    fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    fn draw_count(&self) -> usize {
        self.total
    }

    fn fill_draws(
        &mut self,
        start: usize,
        rows: usize,
        out: &mut [f64],
    ) -> Result<(), DemandSourceError> {
        let width = self.coordinates.len();
        let expected = rows
            .checked_mul(width)
            .ok_or_else(|| DemandSourceError::new("the draw range is too large to represent"))?;
        let end = start
            .checked_add(rows)
            .ok_or_else(|| DemandSourceError::new("the draw range is too large to represent"))?;
        if out.len() != expected || end > self.total {
            return Err(DemandSourceError::new(
                "one cell per coordinate and draw is required, inside the draw count",
            ));
        }
        let ctx = self.ctx;
        for member in &mut self.members {
            member.fill(start, rows, out, width, ctx)?;
        }
        Ok(())
    }
}

// --- the decision ------------------------------------------------------------------------------

/// Decide `contract` over declared laws.
///
/// Every input is checked against its law first ([`LawDemand::check_inputs`]); the decision is
/// then scored through the demand executor under the context's budgets, and the obligations of
/// the laws, and how separate laws are read, are listed with the result.
///
/// # Errors
/// [`LawDemandRefusal`]: the unmet premise of an input with its supply, or the executor's
/// refusal (a memory limit, a joint law that is required and not offered, ...).
pub fn decide_over_laws(
    contract: &DecisionContract,
    laws: Vec<NamedLaw>,
    plan: DrawPlan,
    ctx: &ExecutionContext,
) -> Result<DecisionResult, LawDemandRefusal> {
    let mut source = LawDemand::new(ctx, laws, plan)?;
    source.check_inputs(contract)?;
    let executed = execute_source_admitted(contract, &mut source, ctx)
        .map_err(LawDemandRefusal::Evaluation)?;
    let mut decision = executed.decision;
    for assumption in source.listed_assumptions() {
        if !decision.assumptions.contains(&assumption) {
            decision.assumptions.push(assumption);
        }
    }
    Ok(decision)
}

/// [`decide_over_laws`] over laws as producers offer them: a set whose members agree collapses
/// to one law, a set whose members differ and a family indexed by a state are refused with
/// their supply, and every law is declared on the quantities it is named by.
///
/// # Errors
/// As [`decide_over_laws`], and [`LawDemandRefusal::Carriage`] for a set or a family.
pub fn decide_over_offered_laws(
    contract: &DecisionContract,
    inputs: Vec<OfferedLawInput>,
    plan: DrawPlan,
    ctx: &ExecutionContext,
) -> Result<DecisionResult, LawDemandRefusal> {
    let mut named = Vec::with_capacity(inputs.len());
    for input in inputs {
        let law = input.law.into_declared()?;
        named.push(bind_quantities(&NamedLaw { law, names: input.names })?);
    }
    decide_over_laws(contract, named, plan, ctx)
}

#[cfg(test)]
mod tests {
    use antecedent_contract::{QuantityCondition, QuantityRole};
    use antecedent_stats::result_law::{
        GaussianLaw, LawEvidence, LawParts, NormalityBasis, ResultLaw,
    };

    use super::*;
    use crate::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy, UtilityExpr};
    use crate::decision_eval::Verdict;
    use crate::law_carriage::{artifact_of_law, law_of_artifact};
    use crate::law_vocabulary::declare_law;

    fn quantity(variable: &str, regime: &str, functional: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: "mmHg".into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![QuantityCondition {
                variable_id: "schema:z".into(),
                value_id: "high".into(),
            }],
            transform_id: "identity".into(),
        }
    }

    fn gaussian(mean: Vec<f64>, covariance: &[f64]) -> ResultLaw {
        ResultLaw::Gaussian(
            GaussianLaw::new(mean, covariance, NormalityBasis::DeclaredModelLaw).unwrap(),
        )
    }

    fn declared(
        law: ResultLaw,
        names: &[ScientificQuantity],
        reading: Reading,
        subject: Subject,
        basis: Basis,
    ) -> NamedLaw {
        NamedLaw {
            law: declare_law(law, names, reading, subject, basis, LawEvidence::undeclared())
                .unwrap(),
            names: names.to_vec(),
        }
    }

    fn square() -> UtilityExpr {
        UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(0))
    }

    fn action(id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr) -> DecisionAction {
        DecisionAction { id: id.into(), kind: ActionKind::Intervention, inputs, utility }
    }

    fn contract(actions: Vec<DecisionAction>) -> DecisionContract {
        DecisionContract {
            actions,
            utility_units: "utility".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "target".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::ReportOnly,
        }
    }

    fn ctx() -> ExecutionContext {
        ExecutionContext::for_tests(3)
    }

    /// `n` draws of a mean of squares have standard error `sqrt(var / n)`; the bound is five.
    fn bound(variance: f64, n: usize) -> f64 {
        5.0 * (variance / n as f64).sqrt()
    }

    #[test]
    fn one_predicate_decides_a_stored_law_and_a_declared_law() {
        // The stored-law source asks the predicate of the facets of its meaning; only the
        // interventional predictive meaning answers an interventional outcome input, as the
        // meaning's own rule says.
        for meaning in [
            DistributionMeaning::ParameterPosterior,
            DistributionMeaning::CausalFunctionalPosterior,
            DistributionMeaning::PosteriorPredictive,
            DistributionMeaning::InterventionalPredictive,
            DistributionMeaning::EstimatorSampling,
            DistributionMeaning::Bootstrap,
            DistributionMeaning::EmpiricalOutcome,
        ] {
            assert_eq!(
                meaning_answers_outcome_input(meaning),
                meaning.answers_interventional_outcome_threshold(),
                "{meaning:?}"
            );
        }
    }

    #[test]
    fn an_observational_predictive_law_does_not_pass_because_its_regime_label_matches() {
        let held = [quantity("schema:y", "observational", "outcome")];
        let law = declared(
            gaussian(vec![0.0], &[1.0]),
            &held,
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
        );
        let same_label = quantity("schema:y", "observational", "outcome");
        let problem = contract(vec![
            action("A", vec![same_label.clone()], square()),
            action("B", vec![same_label], square()),
        ]);
        let context = ctx();
        let source = LawDemand::new(&context, vec![law], DrawPlan { draws: 4, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("a matching regime label is not an interventional reading");
        };
        assert_eq!(
            refusal.unmet,
            Unmet {
                premise: Premise::Reading {
                    required: ReadingKind::Interventional,
                    found: ReadingKind::Observational
                },
                supply: Supply::Assume
            }
        );
        assert!(matches!(
            refusal.assumption,
            Some(RequiredAssumption::IgnorabilityGivenConditioning { .. })
        ));

        let observed = LawFacets {
            subject: Some(Subject::Outcome),
            basis: Some(Basis::Predictive),
            reading: Some(Reading::Observational),
        };
        let named = ReadingRequirement::outcome_input(Regime::with_schedule(
            antecedent_core::SemanticDigest::from_bytes([9; 32]),
        ));
        assert_eq!(
            named.admits_facets(&observed).unwrap_err().premise,
            Premise::Reading {
                required: ReadingKind::Interventional,
                found: ReadingKind::Observational
            }
        );
        let unstated = LawFacets { reading: None, ..observed };
        assert_eq!(
            named.admits_facets(&unstated).unwrap_err().premise,
            Premise::Unstated { facet: "reading" }
        );
        let stated = LawFacets { reading: Some(Reading::Interventional), ..observed };
        assert_eq!(named.admits_facets(&stated).unwrap_err().premise, Premise::Regime);
        assert!(
            outcome_input_requirement(OutcomeWorld::Interventional(None))
                .admits_facets(&stated)
                .is_ok()
        );
        assert!(
            !answers_outcome_input(OutcomeEvidence::Facets(observed))
                && !answers_outcome_input(OutcomeEvidence::Facets(unstated))
        );
    }

    #[test]
    fn a_gaussian_law_reaches_a_two_action_decision_and_the_utilities_are_its_moments() {
        // Y0 ~ N(1, 1) under do(a=0) and Y1 ~ N(0, 4) under do(a=1), independent. With utility
        // y^2: E[Y0^2] = 1 + 1 = 2 and E[Y1^2] = 0 + 4 = 4. Var(Y^2) = 2 s^4 + 4 m^2 s^2 is
        // 2 + 4 = 6 and 2 * 16 = 32.
        let names = [
            quantity("schema:y0", "do(a=0)", "outcome"),
            quantity("schema:y1", "do(a=1)", "outcome"),
        ];
        let law = declared(
            gaussian(vec![1.0, 0.0], &[1.0, 0.0, 0.0, 4.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let problem = contract(vec![
            action("A", vec![names[0].clone()], square()),
            action("B", vec![names[1].clone()], square()),
        ]);
        let n = 40_000;
        let result =
            decide_over_laws(&problem, vec![law], DrawPlan { draws: n, seed: 9 }, &ctx()).unwrap();
        assert_eq!(result.n_draws, n);
        let a = result.actions[0].expected_utility;
        let b = result.actions[1].expected_utility;
        assert!((a - 2.0).abs() < bound(6.0, n), "A: {a}");
        assert!((b - 4.0).abs() < bound(32.0, n), "B: {b}");
        // The law's draws carry Monte Carlo error: nothing is exact.
        assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
    }

    #[test]
    fn an_exact_form_is_drawn_in_slices_from_one_stream_and_in_order() {
        let names = [quantity("schema:y", "do(a=1)", "outcome")];
        let named = declared(
            gaussian(vec![0.0], &[1.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let plan = DrawPlan { draws: 2_000, seed: 4 };
        let ctx = ctx();
        let mut whole = LawDemand::new(&ctx, vec![named.clone()], plan).unwrap();
        let mut all = vec![0.0; 2_000];
        whole.fill_draws(0, 2_000, &mut all).unwrap();
        let mut sliced = LawDemand::new(&ctx, vec![named], plan).unwrap();
        let (mut first, mut second) = (vec![0.0; 1_000], vec![0.0; 1_000]);
        sliced.fill_draws(0, 1_000, &mut first).unwrap();
        sliced.fill_draws(1_000, 1_000, &mut second).unwrap();
        assert_eq!([first, second].concat(), all);
        // A stream is read in order; a range past the draw count is refused.
        let mut out = vec![0.0; 10];
        assert!(sliced.fill_draws(5, 10, &mut out).is_err());
        assert!(sliced.fill_draws(1_995, 10, &mut out).is_err());
    }

    #[test]
    fn the_means_of_a_form_that_declares_them_answer_an_affine_utility_exactly() {
        // A causal-functional posterior N((1, 3), I) over the mean outcomes: a mean answers it.
        let names =
            [quantity("schema:y0", "do(a=0)", "mean"), quantity("schema:y1", "do(a=1)", "mean")];
        let law = declared(
            gaussian(vec![1.0, 3.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Functional,
            Basis::Posterior,
        );
        // 2 x - 1 on the means 1 and 3 is 1 and 5.
        let affine = || {
            UtilityExpr::difference(
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
                UtilityExpr::Const(1.0),
            )
        };
        let problem = contract(vec![
            action("A", vec![names[0].clone()], affine()),
            action("B", vec![names[1].clone()], affine()),
        ]);
        let result =
            decide_over_laws(&problem, vec![law], DrawPlan { draws: 10, seed: 1 }, &ctx()).unwrap();
        assert_eq!(result.n_draws, 0);
        assert!((result.actions[0].expected_utility - 1.0).abs() < 1e-12);
        assert!((result.actions[1].expected_utility - 5.0).abs() < 1e-12);
        assert_eq!(result.verdict, Verdict::UniquelyOptimal("B".into()));
    }

    fn observational_pair() -> (NamedLaw, DecisionContract) {
        let held = [
            quantity("schema:y0", "observational", "outcome"),
            quantity("schema:y1", "observational", "outcome"),
        ];
        let law = declared(
            gaussian(vec![0.0, 2.0], &[1.0, 0.0, 0.0, 1.0]),
            &held,
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
        );
        let problem = contract(vec![
            action("A", vec![quantity("schema:y1", "do(a=1)", "outcome")], square()),
            action("B", vec![quantity("schema:y0", "do(a=0)", "outcome")], square()),
        ]);
        (law, problem)
    }

    #[test]
    fn an_observational_law_at_an_outcome_input_is_refused_naming_the_assumption_then_accepted() {
        let (law, problem) = observational_pair();
        let ctx = ctx();
        let plan = DrawPlan { draws: 30_000, seed: 2 };
        let source = LawDemand::new(&ctx, vec![law.clone()], plan).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("an observational law must not answer an interventional outcome input");
        };
        assert_eq!(refusal.action, "A");
        assert_eq!(
            refusal.unmet,
            Unmet {
                premise: Premise::Reading {
                    required: ReadingKind::Interventional,
                    found: ReadingKind::Observational
                },
                supply: Supply::Assume
            }
        );
        let Some(RequiredAssumption::IgnorabilityGivenConditioning { conditioning }) =
            &refusal.assumption
        else {
            panic!("the refusal must name the assumption: {refusal}");
        };
        assert_eq!(conditioning.len(), 1);
        let registered = LawDemandRefusal::OutcomeInput(refusal.clone()).to_refusal();
        assert_eq!(registered.code, "bridge_assumption_missing");
        assert_eq!(
            registered.detail,
            antecedent_core::reason_details::law_demand::ASSUMPTION_REQUIRED
        );

        // The assumption cannot be declared for the wrong reading or regime.
        assert!(matches!(
            declare_ignorability(&law, &["observational", "do(a=1)"]),
            Err(LawDemandRefusal::AssumptionNotApplicable { .. })
        ));
        assert!(matches!(
            declare_ignorability(&law, &["do(a=0)"]),
            Err(LawDemandRefusal::AssumptionNotApplicable { .. })
        ));

        // Declared, the law is interventional in the regimes named and carries the obligations.
        let declared_law = declare_ignorability(&law, &["do(a=0)", "do(a=1)"]).unwrap();
        assert_ne!(declared_law.law.identity(), law.law.identity());
        assert_eq!(declared_law.law.declaration().reading(), &Reading::Interventional);
        let kinds: Vec<&str> =
            declared_law.law.declaration().obligations().iter().map(ObligationRef::kind).collect();
        assert!(kinds.contains(&IGNORABILITY_KIND) && kinds.contains(&POSITIVITY_KIND));
        assert!(matches!(
            declare_ignorability(&declared_law, &["do(a=0)", "do(a=1)"]),
            Err(LawDemandRefusal::AssumptionNotApplicable { .. })
        ));
        let n = plan.draws;
        let result = decide_over_laws(&problem, vec![declared_law], plan, &ctx).unwrap();
        // Y1 ~ N(2, 1): E[Y1^2] = 5, Var = 2 + 16 = 18; Y0 ~ N(0, 1): E[Y0^2] = 1, Var = 2.
        assert!((result.actions[0].expected_utility - 5.0).abs() < bound(18.0, n));
        assert!((result.actions[1].expected_utility - 1.0).abs() < bound(2.0, n));
        assert_eq!(result.verdict, Verdict::UniquelyOptimal("A".into()));
        // The obligations travel to the result's listed assumptions.
        for kind in [IGNORABILITY_KIND, POSITIVITY_KIND] {
            assert!(
                result.assumptions.iter().any(|note| note.contains(kind)),
                "{kind}: {:?}",
                result.assumptions
            );
        }
    }

    #[test]
    fn a_parameter_posterior_at_an_outcome_input_is_refused_with_the_supply_that_derives_it() {
        let names = [
            quantity("schema:y0", "do(a=0)", "outcome"),
            quantity("schema:y1", "do(a=1)", "outcome"),
        ];
        let law = declared(
            gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Parameter,
            Basis::Posterior,
        );
        let problem = contract(vec![
            action("A", vec![names[0].clone()], square()),
            action("B", vec![names[1].clone()], square()),
        ]);
        let ctx = ctx();
        let source = LawDemand::new(&ctx, vec![law], DrawPlan { draws: 10, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("a parameter posterior is not an outcome law");
        };
        assert_eq!(
            refusal.unmet,
            Unmet {
                premise: Premise::Subject { required: Subject::Outcome, found: Subject::Parameter },
                supply: Supply::Derive
            }
        );
        assert_eq!(refusal.assumption, None);
        // The same refusal under an observational reading: the subject is named, not the reading.
        let observed = declared(
            gaussian(vec![0.0], &[1.0]),
            &[quantity("schema:y0", "observational", "outcome")],
            Reading::Observational,
            Subject::Parameter,
            Basis::Posterior,
        );
        let one = contract(vec![
            action("A", vec![quantity("schema:y0", "do(a=0)", "outcome")], square()),
            action("B", vec![quantity("schema:y0", "do(a=1)", "outcome")], square()),
        ]);
        let source = LawDemand::new(&ctx, vec![observed], DrawPlan { draws: 10, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&one) else {
            panic!("a parameter posterior is not an outcome law");
        };
        assert_eq!(refusal.unmet.supply, Supply::Derive);
        assert_eq!(
            LawDemandRefusal::OutcomeInput(refusal).to_refusal().detail,
            antecedent_core::reason_details::law_demand::OUTCOME_INPUT_SUBSTITUTION
        );
    }

    #[test]
    fn marginals_where_a_utility_reads_two_columns_are_refused() {
        // Two unaligned columns are marginals: pairing their rows by index is not a joint law.
        let names = [
            quantity("schema:y", "do(a=1)", "outcome"),
            quantity("schema:w", "do(a=1)", "outcome"),
        ];
        let stored = ResultLaw::Draws(
            DrawsLaw::new(vec![1.0, 2.0, 3.0, 4.0], 2, None, AlignmentKey::Unaligned).unwrap(),
        );
        let law =
            declared(stored, &names, Reading::Interventional, Subject::Outcome, Basis::Predictive);
        let product = UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1));
        let problem = contract(vec![
            action("A", names.to_vec(), product),
            action("B", vec![names[0].clone()], UtilityExpr::Input(0)),
        ]);
        let refused =
            decide_over_laws(&problem, vec![law.clone()], DrawPlan { draws: 2, seed: 1 }, &ctx());
        let error = match refused {
            Err(error @ LawDemandRefusal::Evaluation(_)) => error,
            other => panic!("marginals must not answer a two-column utility: {other:?}"),
        };
        assert!(matches!(
            error,
            LawDemandRefusal::Evaluation(EvaluationError::Evaluation(
                DecisionEvalError::JointLawRequired { .. }
            ))
        ));
        assert_eq!(error.to_refusal().code, "joint_law_required");
        // Where each utility reads one column the marginals answer, and the independence the
        // expected value of perfect information reads is listed.
        let marginal = contract(vec![
            action("A", vec![names[0].clone()], UtilityExpr::Input(0)),
            action("B", vec![names[1].clone()], UtilityExpr::Input(0)),
        ]);
        let result =
            decide_over_laws(&marginal, vec![law], DrawPlan { draws: 2, seed: 1 }, &ctx()).unwrap();
        // The means of (1, 3) and (2, 4) are 2 and 3.
        assert!((result.actions[0].expected_utility - 2.0).abs() < 1e-12);
        assert!((result.actions[1].expected_utility - 3.0).abs() < 1e-12);
        assert!(result.assumptions.iter().any(|note| note.contains("independent")));
    }

    #[test]
    fn a_utility_reading_two_worlds_needs_a_declared_coupling() {
        let names = [
            quantity("schema:y", "do(a=0)", "outcome"),
            quantity("schema:y", "do(a=1)", "outcome"),
        ];
        let law = declared(
            gaussian(vec![0.0, 1.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let benefit = UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(0));
        let problem = contract(vec![
            action("effect", names.to_vec(), benefit),
            action("none", vec![names[0].clone()], UtilityExpr::Input(0)),
        ]);
        let ctx = ctx();
        let source = LawDemand::new(&ctx, vec![law], DrawPlan { draws: 10, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("two separate worlds are not a cross-world quantity");
        };
        assert_eq!(refusal.action, "effect");
        assert_eq!(refusal.unmet.supply, Supply::Assume);
        assert_eq!(refusal.assumption, Some(RequiredAssumption::DisturbanceCoupling));
    }

    #[test]
    fn a_constraint_reading_two_worlds_needs_a_declared_coupling() {
        let names = [
            quantity("schema:y", "do(a=0)", "outcome"),
            quantity("schema:y", "do(a=1)", "outcome"),
        ];
        let law = declared(
            gaussian(vec![0.0, 1.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let mut problem = contract(vec![
            action("effect", names.to_vec(), UtilityExpr::Input(0)),
            action("none", vec![names[0].clone()], UtilityExpr::Input(0)),
        ]);
        let ctx = ctx();
        let source = LawDemand::new(&ctx, vec![law], DrawPlan { draws: 10, seed: 1 }).unwrap();
        source.check_inputs(&problem).unwrap();
        problem.constraints.push(crate::decision_contract::HardConstraint {
            id: "limit".into(),
            expr: UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(0)),
            bound: 1.0,
            min_probability: 0.9,
            units: "mmHg".into(),
            applies_to: vec!["effect".into()],
        });
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("a cross-world constraint needs a declared coupling");
        };
        assert_eq!(refusal.assumption, Some(RequiredAssumption::DisturbanceCoupling));
    }

    #[test]
    fn a_cross_world_action_refuses_different_coupling_identities() {
        let names = [
            quantity("schema:y", "do(a=0)", "outcome"),
            quantity("schema:y", "do(a=1)", "outcome"),
        ];
        let laws = names
            .iter()
            .zip([1, 2])
            .map(|(name, tag)| {
                declared(
                    gaussian(vec![0.0], &[1.0]),
                    std::slice::from_ref(name),
                    Reading::Counterfactual { coupling: SemanticDigest::from_bytes([tag; 32]) },
                    Subject::Outcome,
                    Basis::Predictive,
                )
            })
            .collect();
        let benefit = UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(0));
        let problem = contract(vec![
            action("effect", names.to_vec(), benefit),
            action("none", vec![names[0].clone()], UtilityExpr::Input(0)),
        ]);
        let ctx = ctx();
        let source = LawDemand::new(&ctx, laws, DrawPlan { draws: 10, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("cross-world inputs need the same disturbance coupling");
        };
        assert_eq!(refusal.input, 1);
        assert_eq!(refusal.unmet.premise, Premise::Coupling);
    }

    #[test]
    fn a_moments_law_is_refused_with_the_assumption_that_supplies_a_sample() {
        use antecedent_stats::result_law::MomentsLaw;
        let names = [quantity("schema:y", "do(a=1)", "outcome")];
        let law = declared(
            ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap()),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let ctx = ctx();
        let refused = LawDemand::new(&ctx, vec![law], DrawPlan { draws: 10, seed: 1 });
        let Err(LawDemandRefusal::Carriage(CarriageRefusal::Unmet(unmet))) = refused else {
            panic!("moments declare no sample");
        };
        assert_eq!(unmet.supply, Supply::Assume);
    }

    #[test]
    fn a_law_of_another_producer_is_bound_to_the_contracts_quantities_with_the_map_declared() {
        // A law whose column digests are another producer's: a quantity does not denote them.
        let names = [quantity("schema:y", "do(a=1)", "outcome")];
        let foreign_coordinate = {
            let denoted = coordinate_of(&names[0]).unwrap();
            let quantity = QuantityCoordinates {
                units: text_digest("elsewhere", "units"),
                ..*denoted.quantity()
            };
            Coordinates::uniform(ColumnCoordinate::new(quantity))
        };
        let own = declared(
            gaussian(vec![0.0], &[1.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let declaration =
            own.law.declaration().clone().with_coordinates(foreign_coordinate).unwrap();
        let foreign = NamedLaw {
            law: DeclaredLaw::new(own.law.law().clone(), declaration, own.law.origin().clone())
                .unwrap(),
            names: names.to_vec(),
        };
        let ctx = ctx();
        assert!(matches!(
            LawDemand::new(&ctx, vec![foreign.clone()], DrawPlan { draws: 10, seed: 1 }),
            Err(LawDemandRefusal::Coordinate { column: 0, .. })
        ));
        let bound = bind_quantities(&foreign).unwrap();
        assert_ne!(bound.law.identity(), foreign.law.identity());
        assert!(
            bound
                .law
                .declaration()
                .obligations()
                .iter()
                .any(|obligation| obligation.kind() == COORDINATE_MAP_KIND)
        );
        assert!(LawDemand::new(&ctx, vec![bound.clone()], DrawPlan { draws: 10, seed: 1 }).is_ok());
        // A law that already is its quantities is returned as it is.
        assert_eq!(bind_quantities(&bound).unwrap(), bound);
        // A reading that contradicts the regime named is refused, not rewritten.
        let observed_name = [quantity("schema:y", "observational", "outcome")];
        let contradictory = NamedLaw { names: observed_name.to_vec(), ..foreign };
        assert!(matches!(
            bind_quantities(&contradictory),
            Err(LawDemandRefusal::Declaration(DeclarationError::ReadingRegime { .. }))
        ));
    }

    #[test]
    fn a_tiny_memory_limit_is_a_resource_refusal_not_a_decision() {
        let names = [
            quantity("schema:y0", "do(a=0)", "outcome"),
            quantity("schema:y1", "do(a=1)", "outcome"),
        ];
        let law = declared(
            gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let problem = contract(vec![
            action("A", vec![names[0].clone()], square()),
            action("B", vec![names[1].clone()], square()),
        ]);
        // 1000 draws of three utility columns need 3 * 1000 * 8 bytes; 64 bytes cannot hold them.
        let tight = ExecutionContext::for_tests(3).with_memory_limit(Some(64));
        let refused =
            decide_over_laws(&problem, vec![law], DrawPlan { draws: 1_000, seed: 1 }, &tight);
        let Err(error) = refused else {
            panic!("a decision must not be scored past the memory limit");
        };
        assert!(matches!(error, LawDemandRefusal::Evaluation(EvaluationError::Admission { .. })));
        assert_eq!(error.to_refusal().code, "execution_resource_limit");
    }

    fn port(
        evidence: OutcomeEvidence<'_>,
        world: OutcomeWorld,
        column: Option<usize>,
        wanted: Option<&ScientificQuantity>,
        held: Option<&ScientificQuantity>,
        target_population: Option<&str>,
        prior_coupling: Option<&SemanticDigest>,
    ) -> Result<(), Unmet> {
        admit_action_outcome(ActionPort {
            evidence,
            world,
            column,
            wanted,
            held,
            target_population,
            prior_coupling,
        })
    }

    /// Direct, composed, robust and retained presentations of one law.
    fn four_forms(
        law: &NamedLaw,
        wanted: &ScientificQuantity,
        world: OutcomeWorld,
        target_population: &str,
    ) -> [Result<(), Unmet>; 4] {
        let declaration = law.law.declaration();
        let composed = LawDeclaration::derived(
            (declaration, &law.law.identity()),
            &[],
            &super::text_digest("compose", "decision"),
            &[],
        );
        let artifact =
            artifact_of_law(&law.law, &law.names, DrawPlan { draws: 0, seed: 1 }, &ctx()).unwrap();
        let retained = law_of_artifact(&artifact.artifact).unwrap();
        let facets = LawFacets {
            subject: Some(declaration.subject()),
            basis: Some(declaration.basis()),
            reading: Some(*declaration.reading()),
        };
        [
            port(
                OutcomeEvidence::Declaration(Some(declaration)),
                world,
                Some(0),
                Some(wanted),
                None,
                Some(target_population),
                None,
            ),
            port(
                OutcomeEvidence::Declaration(Some(&composed)),
                world,
                Some(0),
                Some(wanted),
                None,
                Some(target_population),
                None,
            ),
            port(
                OutcomeEvidence::Facets(facets),
                world,
                Some(0),
                Some(wanted),
                Some(&law.names[0]),
                Some(target_population),
                None,
            ),
            port(
                OutcomeEvidence::Declaration(Some(retained.declaration())),
                world,
                Some(0),
                Some(wanted),
                None,
                Some(target_population),
                None,
            ),
        ]
    }

    fn draws(values: Vec<f64>, width: usize) -> ResultLaw {
        ResultLaw::Draws(DrawsLaw::new(values, width, None, AlignmentKey::Unaligned).unwrap())
    }

    #[test]
    fn direct_composed_robust_and_retained_ports_agree() {
        use antecedent_stats::result_law::Component;

        let matched = quantity("schema:y", "do(a=1)", "outcome");
        let law = declared(
            draws(vec![1.0, 2.0], 1),
            std::slice::from_ref(&matched),
            Reading::Interventional,
            Subject::Outcome,
            Basis::Predictive,
        );
        let agreed = four_forms(&law, &matched, OutcomeWorld::Interventional(None), "target");
        assert!(agreed.iter().all(Result::is_ok), "{agreed:?}");

        let mut population = matched.clone();
        population.population_id = "other".into();
        let population =
            four_forms(&law, &population, OutcomeWorld::Interventional(None), "target");
        assert!(population.iter().all(|result| {
            matches!(
                result,
                Err(Unmet {
                    premise: Premise::Coordinate { component: Component::Population, .. },
                    supply: Supply::Assume,
                })
            )
        }));

        let mut regime = matched.clone();
        regime.regime_id = "do(a=0)".into();
        let regime = four_forms(&law, &regime, OutcomeWorld::Interventional(None), "target");
        assert!(regime.iter().all(|result| {
            matches!(result, Err(Unmet { premise: Premise::Regime, supply: Supply::Assume }))
        }));

        let mut variable = matched.clone();
        variable.variable_id = "schema:w".into();
        let variable = four_forms(&law, &variable, OutcomeWorld::Interventional(None), "target");
        assert!(variable.iter().all(|result| {
            matches!(
                result,
                Err(Unmet {
                    premise: Premise::Coordinate { component: Component::Variable, .. },
                    ..
                })
            )
        }));

        let decision_population =
            four_forms(&law, &matched, OutcomeWorld::Interventional(None), "other");
        assert!(decision_population.iter().all(|result| {
            matches!(
                result,
                Err(Unmet {
                    premise: Premise::Coordinate { component: Component::Population, .. },
                    ..
                })
            )
        }));

        let observed_name = quantity("schema:y", "observational", "outcome");
        let observed = declared(
            draws(vec![1.0, 2.0], 1),
            std::slice::from_ref(&observed_name),
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
        );
        let observed =
            four_forms(&observed, &observed_name, OutcomeWorld::Interventional(None), "target");
        assert!(observed.iter().all(|result| {
            matches!(
                result,
                Err(Unmet {
                    premise: Premise::Reading {
                        required: ReadingKind::Interventional,
                        found: ReadingKind::Observational,
                    },
                    supply: Supply::Assume,
                })
            )
        }));
    }

    fn assert_decision_preserves_standing() {
        let rank = 4;
        assert_eq!(carried_decision_standing(rank), rank);
        assert!(carried_decision_standing(rank) <= rank);
        assert_eq!(
            TableOperation::Decide.specification().groups[0].effect.standing,
            StandingEffect::Preserves
        );
    }

    #[test]
    fn an_observational_law_is_not_an_interventional_outcome_and_standing_is_not_raised() {
        let held = [quantity("schema:y", "observational", "outcome")];
        let law = declared(
            gaussian(vec![0.0], &[1.0]),
            &held,
            Reading::Observational,
            Subject::Outcome,
            Basis::Predictive,
        );
        let asked = quantity("schema:y", "do(a=1)", "outcome");
        let problem = contract(vec![
            action("A", vec![asked.clone()], square()),
            action("B", vec![asked], square()),
        ]);
        let context = ctx();
        let source =
            LawDemand::new(&context, vec![law.clone()], DrawPlan { draws: 4, seed: 1 }).unwrap();
        let Err(LawDemandRefusal::OutcomeInput(refusal)) = source.check_inputs(&problem) else {
            panic!("an observational law is not an interventional outcome");
        };
        assert_eq!(
            refusal.unmet.premise,
            Premise::Reading {
                required: ReadingKind::Interventional,
                found: ReadingKind::Observational,
            }
        );
        assert!(matches!(
            refusal.assumption,
            Some(RequiredAssumption::IgnorabilityGivenConditioning { .. })
        ));

        assert_decision_preserves_standing();

        let parent = law.law.identity();
        let declared_law = declare_ignorability(&law, &["do(a=1)"]).unwrap();
        let regimes = [regime_of("do(a=1)")];
        let conditioning = super::conditioning_of(law.law.declaration());
        for kind in [IGNORABILITY_KIND, POSITIVITY_KIND] {
            let bound = super::assumption_obligation(&parent, kind, &regimes, &conditioning);
            assert!(
                declared_law.law.declaration().obligations().contains(&bound),
                "{kind} is not bound to the parent, regime and conditioning"
            );
        }
        let elsewhere = declare_ignorability(
            &declared(
                gaussian(vec![0.0], &[1.0]),
                &[quantity("schema:y", "observational", "outcome")],
                Reading::Observational,
                Subject::Outcome,
                Basis::Predictive,
            ),
            &["do(a=9)"],
        )
        .unwrap();
        assert_ne!(
            declared_law
                .law
                .declaration()
                .obligations()
                .iter()
                .find(|obligation| obligation.kind() == IGNORABILITY_KIND),
            elsewhere
                .law
                .declaration()
                .obligations()
                .iter()
                .find(|obligation| obligation.kind() == IGNORABILITY_KIND)
        );

        let source = declared_law.law.declaration();
        let one_sided = LawDeclaration::new(LawParts {
            declaration: *source.declaration(),
            coordinates: source.coordinates().clone(),
            provider: *source.provider(),
            source: *source.source(),
            reading: *source.reading(),
            subject: source.subject(),
            basis: source.basis(),
            evidence: source.evidence().clone(),
        })
        .unwrap()
        .with_obligation(
            source
                .obligations()
                .iter()
                .find(|obligation| obligation.kind() == IGNORABILITY_KIND)
                .unwrap()
                .clone(),
        );
        let refused = port(
            OutcomeEvidence::Declaration(Some(&one_sided)),
            OutcomeWorld::Interventional(None),
            None,
            None,
            None,
            None,
            None,
        );
        assert!(refused.is_err(), "ignorability without positivity is not a bridge");
    }

    #[test]
    fn a_cross_world_port_needs_one_declared_coupling() {
        let names = [
            quantity("schema:y", "do(a=0)", "outcome"),
            quantity("schema:y", "do(a=1)", "outcome"),
        ];
        let coupling = SemanticDigest::from_bytes([4; 32]);
        let law = declared(
            gaussian(vec![0.0, 1.0], &[1.0, 0.0, 0.0, 1.0]),
            &names,
            Reading::Counterfactual { coupling },
            Subject::Outcome,
            Basis::Predictive,
        );
        let composed = LawDeclaration::derived(
            (law.law.declaration(), &law.law.identity()),
            &[],
            &super::text_digest("compose", "coupling"),
            &[],
        );
        let world = OutcomeWorld::Counterfactual;
        for declaration in [law.law.declaration().clone(), composed] {
            assert!(
                port(
                    OutcomeEvidence::Declaration(Some(&declaration)),
                    world,
                    Some(0),
                    Some(&names[0]),
                    None,
                    Some("target"),
                    None,
                )
                .is_ok()
            );
            let other = SemanticDigest::from_bytes([5; 32]);
            assert_eq!(
                port(
                    OutcomeEvidence::Declaration(Some(&declaration)),
                    world,
                    Some(0),
                    Some(&names[0]),
                    None,
                    Some("target"),
                    Some(&other),
                )
                .unwrap_err()
                .premise,
                Premise::Coupling
            );
        }
        let facets = LawFacets {
            subject: Some(Subject::Outcome),
            basis: Some(Basis::Predictive),
            reading: Some(Reading::Counterfactual { coupling }),
        };
        assert!(
            port(
                OutcomeEvidence::Facets(facets),
                world,
                Some(0),
                Some(&names[0]),
                Some(&names[0]),
                Some("target"),
                None,
            )
            .is_ok()
        );
        let other = SemanticDigest::from_bytes([5; 32]);
        assert_eq!(
            port(
                OutcomeEvidence::Facets(facets),
                world,
                Some(0),
                Some(&names[0]),
                Some(&names[0]),
                Some("target"),
                Some(&other),
            )
            .unwrap_err()
            .premise,
            Premise::Coupling
        );
        let export = artifact_of_law(&law.law, &names, DrawPlan { draws: 1, seed: 1 }, &ctx());
        assert!(
            matches!(export, Err(CarriageRefusal::Meaning(_))),
            "a retained artifact has no counterfactual meaning, so it is not a weaker port"
        );
        let stored = OutcomeEvidence::StoredChain { predictive_carrier: true };
        assert_eq!(
            port(stored, world, None, Some(&names[0]), Some(&names[0]), Some("target"), None)
                .unwrap_err()
                .premise,
            Premise::Reading {
                required: ReadingKind::Counterfactual,
                found: ReadingKind::Observational,
            }
        );
    }

    #[test]
    fn assumption_obligation_counts_the_regimes_it_binds() {
        let parent = SemanticDigest::from_bytes([7; 32]);
        let regimes = [regime_of("do(a=1)"), regime_of("do(a=2)")];
        let conditioning = [SemanticDigest::from_bytes([9; 32])];
        let mut expected = CanonicalWriter::new(ASSUMPTION_TAG);
        expected.bytes(parent.as_bytes()).text(IGNORABILITY_KIND).word(2);
        for regime in &regimes {
            expected.bytes(regime.identity().as_bytes());
        }
        expected.digest_set(vec![*conditioning[0].as_bytes()]);
        assert_eq!(
            super::assumption_obligation(&parent, IGNORABILITY_KIND, &regimes, &conditioning),
            ObligationRef::new(SemanticDigest::from_bytes(expected.finish()), IGNORABILITY_KIND),
        );
    }
}
