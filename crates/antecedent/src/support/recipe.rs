//! The compile recipe of a support-matrix coordinate, decided without data.
//!
//! [`recipe`] answers, for one [`SupportCell`], whether the compiler can lower the
//! coordinate and with what: the route cell its program is compiled for and the estimators
//! whose declared target covers the coordinate's query, structure, inference mode and
//! validation suite. Otherwise it returns the typed [`RecipeRefusal`] that says why the
//! coordinate does not denote or has no honest recipe.
//!
//! This is the one runtime decision. The study builder projects a study onto its coordinate
//! and asks [`recipe`] whether the coordinate is supported and which estimators it admits;
//! `Study::route_input_classified`, the graph-posterior cell and the prepared handle ask
//! [`route_for_data`], the route stage of the same function read on the study's data, which
//! route cell the study runs, and only bind the study's data to it. No other table decides
//! either.
//!
//! The decision, in order:
//!
//! 1. denotation: whether the query is defined on the graph class and structure (the
//!    temporal attachment of `support::axis::query_axis`, and the tier-background rules),
//!    then whether a denoting combination is built yet (transport and interference on a
//!    temporal class, refuter suites on a tier background);
//! 2. the data modality the coordinate reads and its route cell;
//! 3. the validation suite's admission: the refuter states that would flag valid data on this
//!    target;
//! 4. estimator admissibility: every [`EstimatorId`] whose declared target
//!    ([`estimator_targets_cell`]) covers the coordinate, so an estimator that would silently
//!    ignore the inference mode or the requested suite is never part of a recipe.
//!
//! The items are hidden from the documented facade; they back the generated recipe file.
//!
//! Human text for each refusal lives in `contract/reason_details.toml` under the
//! `support_recipe` family; [`RecipeRefusal::detail`] names it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::reason_details::support_recipe as detail;

use crate::analysis::lowering::RouteCell;
use crate::analysis::lowering::{GraphPosteriorCell, PlanRoute};
use crate::strategy_table::{EstimatorId, estimator_targets_cell};

use super::cell::{
    SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportStructure,
    SupportValidation,
};

/// What the compiler lowers for a coordinate.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Recipe {
    route: RouteCell,
    estimators: Vec<EstimatorId>,
}

impl Recipe {
    /// The route the coordinate's program is compiled for.
    #[must_use]
    pub const fn route(&self) -> PlanRoute {
        self.route.plan_route()
    }

    /// The registered route cell.
    #[must_use]
    #[allow(dead_code, reason = "read by the in-crate tests; execution asks `route_of`")]
    pub(crate) const fn route_cell(&self) -> RouteCell {
        self.route
    }

    /// The estimators whose declared target covers the coordinate, in [`EstimatorId::ALL`]
    /// order. Never empty.
    #[must_use]
    pub fn estimators(&self) -> &[EstimatorId] {
        &self.estimators
    }
}

/// Why a coordinate has no recipe. Each variant has a stable detail id
/// ([`Self::detail`]); the not-applicable variants are typed impossibilities, the others
/// coordinates that denote but have no honest compile recipe.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum RecipeRefusal {
    /// A temporal contrast on a static graph class.
    TemporalContrastOnStaticGraph,
    /// A conditional or mediation effect on a plain temporal class.
    StaticQueryOnTemporalGraph,
    /// A query other than the average-effect envelope on an Unknown tier background.
    UnknownTierQuery,
    /// A query other than the average effect or joint response on a CoDetermined background.
    CoDeterminedTierQuery,
    /// A tier background supplied other than explicitly.
    TierStructureNotExplicit,
    /// A transport or interference query on a plain temporal class: not supported yet.
    StaticDesignOnTemporalGraph,
    /// A cheap or full suite on a tier background: not supported yet.
    TierRefuterSuite,
    /// The compiler has no route cell for the coordinate.
    NoRoute,
    /// Cheap or full validation of a change attribution.
    ChangeAttributionRefuters,
    /// Cheap or full validation of a counterfactual on PAGs.
    PagCounterfactualRefuters,
    /// The full suite of a natural direct effect over a posterior of DAG atoms.
    PosteriorNestedFullSuite,
    /// No estimator's declared target covers the coordinate.
    NoAdmissibleEstimator,
}

impl RecipeRefusal {
    /// Every refusal, in the order [`recipe`] checks them.
    pub const ALL: [Self; 12] = [
        Self::TemporalContrastOnStaticGraph,
        Self::StaticQueryOnTemporalGraph,
        Self::UnknownTierQuery,
        Self::CoDeterminedTierQuery,
        Self::TierStructureNotExplicit,
        Self::StaticDesignOnTemporalGraph,
        Self::TierRefuterSuite,
        Self::NoRoute,
        Self::ChangeAttributionRefuters,
        Self::PagCounterfactualRefuters,
        Self::PosteriorNestedFullSuite,
        Self::NoAdmissibleEstimator,
    ];

    /// The stable detail id (`support_recipe.<name>` in `contract/reason_details.toml`).
    #[must_use]
    pub const fn detail(self) -> &'static str {
        match self {
            Self::TemporalContrastOnStaticGraph => detail::TEMPORAL_CONTRAST_ON_STATIC_GRAPH,
            Self::StaticQueryOnTemporalGraph => detail::STATIC_QUERY_ON_TEMPORAL_GRAPH,
            Self::StaticDesignOnTemporalGraph => detail::STATIC_DESIGN_ON_TEMPORAL_GRAPH,
            Self::UnknownTierQuery => detail::UNKNOWN_TIER_QUERY,
            Self::CoDeterminedTierQuery => detail::CODETERMINED_TIER_QUERY,
            Self::TierStructureNotExplicit => detail::TIER_STRUCTURE_NOT_EXPLICIT,
            Self::TierRefuterSuite => detail::TIER_REFUTER_SUITE,
            Self::NoRoute => detail::NO_ROUTE,
            Self::ChangeAttributionRefuters => detail::CHANGE_ATTRIBUTION_REFUTERS,
            Self::PagCounterfactualRefuters => detail::PAG_COUNTERFACTUAL_REFUTERS,
            Self::PosteriorNestedFullSuite => detail::POSTERIOR_NESTED_FULL_SUITE,
            Self::NoAdmissibleEstimator => detail::NO_ADMISSIBLE_ESTIMATOR,
        }
    }

    /// Whether the coordinate does not denote (a typed impossibility) rather than denoting
    /// without an honest recipe.
    #[must_use]
    pub const fn is_not_applicable(self) -> bool {
        matches!(
            self,
            Self::TemporalContrastOnStaticGraph
                | Self::StaticQueryOnTemporalGraph
                | Self::UnknownTierQuery
                | Self::CoDeterminedTierQuery
                | Self::TierStructureNotExplicit
        )
    }
}

impl std::fmt::Display for RecipeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.detail())
    }
}

/// The compile recipe of `cell`, or why it has none. Reads no data and no evidence.
///
/// `cell` is a support-matrix coordinate ([`axis_product`]); a structure outside
/// [`SupportStructure::MATRIX`] has no matrix route, since its study is a graphless or
/// capability unit decided elsewhere.
///
/// # Errors
///
/// The first [`RecipeRefusal`] that applies, in [`RecipeRefusal::ALL`] order.
#[doc(hidden)]
pub fn recipe(cell: SupportCell) -> Result<Recipe, RecipeRefusal> {
    let route = route_of(cell)?;
    admit_validation(cell)?;
    let estimators: Vec<EstimatorId> = EstimatorId::ALL
        .iter()
        .copied()
        .filter(|estimator| estimator_targets_cell(cell, *estimator).is_ok())
        .collect();
    if estimators.is_empty() {
        return Err(RecipeRefusal::NoAdmissibleEstimator);
    }
    Ok(Recipe { route, estimators })
}

/// The route stage of [`recipe`]: the route cell the coordinate's study runs, before the
/// validation suite and the estimator are admitted. A coordinate whose recipe refuses only its
/// suite or every estimator still has this route; a development build runs it and reports what
/// a release build would refuse.
///
/// # Errors
///
/// The denotation, build and [`RecipeRefusal::NoRoute`] refusals of [`recipe`].
pub(crate) fn route_of(cell: SupportCell) -> Result<RouteCell, RecipeRefusal> {
    denotes(cell)?;
    built(cell)?;
    route_cell(cell).ok_or(RecipeRefusal::NoRoute)
}

/// The route cell a study of `cell` on `series` (or tabular) data runs: [`route_of`], read on
/// the data the study holds.
///
/// A temporal ADMG carries both readings, its lagged template on a series and its
/// contemporaneous projection on a table, and the coordinate's recipe admits estimators of
/// both. A study of a `TemporalAdmg` coordinate on the other modality from its recipe's runs
/// that reading's route under the same coordinate. Any other coordinate on the other modality
/// has no route.
///
/// # Errors
///
/// The refusals of [`route_of`], and [`RecipeRefusal::NoRoute`] when the data cannot carry the
/// coordinate.
pub(crate) fn route_for_data(cell: SupportCell, series: bool) -> Result<RouteCell, RecipeRefusal> {
    let route = route_of(cell)?;
    if series == reads_series(cell) {
        return Ok(route);
    }
    if cell.graph_class != SupportGraphClass::TemporalAdmg || is_temporal_contrast(cell.query) {
        return Err(RecipeRefusal::NoRoute);
    }
    route_cell_reading(cell, series).ok_or(RecipeRefusal::NoRoute)
}

/// Every support-matrix coordinate: the product of the query, graph-class, matrix-structure
/// ([`SupportStructure::MATRIX`]), inference and validation axes, in declaration order.
#[doc(hidden)]
pub fn axis_product() -> impl Iterator<Item = SupportCell> {
    SupportQuery::ALL.into_iter().flat_map(|query| {
        SupportGraphClass::ALL.into_iter().flat_map(move |graph_class| {
            SupportStructure::MATRIX.into_iter().flat_map(move |structure| {
                SupportInference::ALL.into_iter().flat_map(move |inference| {
                    SupportValidation::ALL.into_iter().map(move |validation| SupportCell {
                        query,
                        graph_class,
                        structure,
                        inference,
                        validation,
                    })
                })
            })
        })
    })
}

const fn is_temporal_contrast(query: SupportQuery) -> bool {
    matches!(
        query,
        SupportQuery::PulseEffect
            | SupportQuery::SustainedEffect
            | SupportQuery::TemporalConditionalPulse
            | SupportQuery::TemporalConditionalSustained
            | SupportQuery::TemporalMediationEffect
    )
}

const fn is_response(query: SupportQuery) -> bool {
    matches!(
        query,
        SupportQuery::ResponseCurve
            | SupportQuery::AverageDerivative
            | SupportQuery::PointDerivative
            | SupportQuery::SemiElasticity
            | SupportQuery::Elasticity
            | SupportQuery::DirectionalDerivative
            | SupportQuery::ResponseJacobian
            | SupportQuery::InterventionResponse
    )
}

/// A response read as a derivative: on a temporal ADMG it runs on the lagged template, while a
/// level curve or joint response reads the contemporaneous projection.
const fn is_derivative(query: SupportQuery) -> bool {
    is_response(query)
        && !matches!(query, SupportQuery::ResponseCurve | SupportQuery::InterventionResponse)
}

const fn is_plain_temporal(class: SupportGraphClass) -> bool {
    matches!(
        class,
        SupportGraphClass::TemporalDag
            | SupportGraphClass::TemporalCpdag
            | SupportGraphClass::TemporalPag
    )
}

const fn is_tier(class: SupportGraphClass) -> bool {
    matches!(class, SupportGraphClass::CoDetermined | SupportGraphClass::Unknown)
}

/// Whether the query is defined on the graph class and structure.
fn denotes(cell: SupportCell) -> Result<(), RecipeRefusal> {
    let class = cell.graph_class;
    let temporal_class = is_plain_temporal(class) || class == SupportGraphClass::TemporalAdmg;
    if is_temporal_contrast(cell.query) && !temporal_class {
        return Err(RecipeRefusal::TemporalContrastOnStaticGraph);
    }
    if is_plain_temporal(class)
        && matches!(cell.query, SupportQuery::ConditionalEffect | SupportQuery::MediationEffect)
    {
        return Err(RecipeRefusal::StaticQueryOnTemporalGraph);
    }
    if class == SupportGraphClass::Unknown && cell.query != SupportQuery::AverageEffect {
        return Err(RecipeRefusal::UnknownTierQuery);
    }
    if class == SupportGraphClass::CoDetermined
        && !matches!(cell.query, SupportQuery::AverageEffect | SupportQuery::InterventionResponse)
    {
        return Err(RecipeRefusal::CoDeterminedTierQuery);
    }
    if is_tier(class) && cell.structure != SupportStructure::Explicit {
        return Err(RecipeRefusal::TierStructureNotExplicit);
    }
    Ok(())
}

/// Coordinates that denote but whose route is not built yet.
fn built(cell: SupportCell) -> Result<(), RecipeRefusal> {
    if is_plain_temporal(cell.graph_class)
        && matches!(cell.query, SupportQuery::TransportQuery | SupportQuery::InterferenceQuery)
    {
        return Err(RecipeRefusal::StaticDesignOnTemporalGraph);
    }
    if is_tier(cell.graph_class) && cell.validation != SupportValidation::None {
        return Err(RecipeRefusal::TierRefuterSuite);
    }
    Ok(())
}

/// Whether the coordinate's study reads a series rather than a table. A temporal contrast, and
/// a query on a plain temporal class, reads a series; an average effect there is the lag-0
/// pulse. On a temporal ADMG of a fixed structure a derivative reads the lagged template, and an
/// anomaly or change attribution the noise blocks of the template unrolled over its longest
/// lag, both on a series; every other query reads the contemporaneous projection on a table. A
/// graph posterior over temporal ADMG atoms is read on a table.
fn reads_series(cell: SupportCell) -> bool {
    is_temporal_contrast(cell.query)
        || is_plain_temporal(cell.graph_class)
        || (cell.graph_class == SupportGraphClass::TemporalAdmg
            && cell.structure != SupportStructure::GraphPosterior
            && (is_derivative(cell.query)
                || matches!(
                    cell.query,
                    SupportQuery::AnomalyAttribution | SupportQuery::ChangeAttribution
                )))
}

/// The route cell the coordinate compiles as.
fn route_cell(cell: SupportCell) -> Option<RouteCell> {
    route_cell_reading(cell, reads_series(cell))
}

/// The route cell of the coordinate read on a series (`series`) or a table.
fn route_cell_reading(cell: SupportCell, series: bool) -> Option<RouteCell> {
    if !SupportStructure::MATRIX.contains(&cell.structure) {
        return None;
    }
    if cell.structure == SupportStructure::GraphPosterior {
        return posterior_cell(cell, series).map(RouteCell::GraphPosterior);
    }
    if series { series_cell(cell) } else { table_cell(cell) }
}

/// The graph-posterior cell of the coordinate.
fn posterior_cell(cell: SupportCell, series: bool) -> Option<GraphPosteriorCell> {
    use SupportQuery as Q;
    if is_tier(cell.graph_class) {
        return None;
    }
    let query = cell.query;
    Some(if series {
        match query {
            Q::PulseEffect
            | Q::SustainedEffect
            | Q::TemporalConditionalPulse
            | Q::TemporalConditionalSustained
            | Q::AverageEffect => GraphPosteriorCell::TemporalEffect,
            Q::TemporalMediationEffect => GraphPosteriorCell::TemporalMediation,
            Q::Counterfactual
            | Q::NestedCounterfactualEffect
            | Q::PathSpecificEffect
            | Q::InterventionalDistribution
            | Q::AnomalyAttribution
            | Q::ChangeAttribution => GraphPosteriorCell::CrossWorld,
            _ if is_response(query) => GraphPosteriorCell::TemporalResponse,
            _ => return None,
        }
    } else {
        match query {
            Q::AverageEffect => GraphPosteriorCell::AverageEffect,
            Q::ConditionalEffect => GraphPosteriorCell::ConditionalEffect,
            Q::TransportQuery => GraphPosteriorCell::Transport,
            Q::InterferenceQuery => GraphPosteriorCell::Interference,
            Q::MediationEffect
            | Q::Counterfactual
            | Q::NestedCounterfactualEffect
            | Q::PathSpecificEffect
            | Q::InterventionalDistribution
            | Q::AnomalyAttribution
            | Q::ChangeAttribution => GraphPosteriorCell::CrossWorld,
            _ if is_response(query) => GraphPosteriorCell::StaticResponse,
            _ => return None,
        }
    })
}

/// The table cells: static, mediation, transport, interference and fitted-mechanism routes. A CoDetermined background is its closure ADMG and an Unknown
/// background its two-scenario PAG envelope.
fn table_cell(cell: SupportCell) -> Option<RouteCell> {
    use SupportGraphClass as G;
    use SupportQuery as Q;
    let codetermined = cell.graph_class == G::CoDetermined;
    let class = match cell.graph_class {
        G::CoDetermined => G::Admg,
        G::Unknown => G::Pag,
        class => class,
    };
    Some(match (cell.query, class) {
        (Q::AverageEffect, G::Dag) => RouteCell::StaticAteDag,
        (Q::AverageEffect, G::Pag) => RouteCell::StaticAtePag,
        (Q::AverageEffect, G::Cpdag) => RouteCell::StaticAteCpdag,
        (Q::AverageEffect, G::Admg | G::TemporalAdmg) => RouteCell::StaticAteMixed,
        (Q::ConditionalEffect, G::Dag) => RouteCell::ConditionalDag,
        (Q::ConditionalEffect, G::Cpdag) => RouteCell::ConditionalCpdag,
        (Q::ConditionalEffect, G::Pag) => RouteCell::ConditionalPag,
        (Q::ConditionalEffect, G::Admg | G::TemporalAdmg) => RouteCell::ConditionalMixed,
        (query, G::Dag) if is_response(query) => RouteCell::StaticResponseDag,
        (query, G::Pag) if is_response(query) => RouteCell::StaticResponsePag,
        (query, G::Cpdag) if is_response(query) => RouteCell::StaticResponseCpdag,
        (query, G::Admg) if codetermined && is_response(query) => RouteCell::CodeterminedJoint,
        (query, G::Admg | G::TemporalAdmg) if is_response(query) => RouteCell::MixedAdmgResponse,
        (Q::InterventionalDistribution, G::Dag) => RouteCell::DistributionDag,
        (Q::InterventionalDistribution, G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag) => {
            RouteCell::DistributionMixed
        }
        (Q::PathSpecificEffect, G::Dag) => RouteCell::PathSpecificDag,
        (Q::MediationEffect | Q::NestedCounterfactualEffect, G::Dag) => {
            RouteCell::StaticMediationDag
        }
        (
            Q::PathSpecificEffect | Q::MediationEffect | Q::NestedCounterfactualEffect,
            G::Admg | G::TemporalAdmg,
        ) => RouteCell::PathSpecificMixed,
        (Q::PathSpecificEffect | Q::MediationEffect | Q::NestedCounterfactualEffect, G::Cpdag) => {
            RouteCell::PathSpecificCpdag
        }
        (Q::PathSpecificEffect | Q::MediationEffect | Q::NestedCounterfactualEffect, G::Pag) => {
            RouteCell::PathSpecificPag
        }
        (Q::Counterfactual | Q::AnomalyAttribution | Q::ChangeAttribution, G::Dag) => {
            RouteCell::GcmDag
        }
        (Q::Counterfactual, G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag) => {
            RouteCell::CounterfactualClass
        }
        (
            Q::AnomalyAttribution | Q::ChangeAttribution,
            G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag,
        ) => RouteCell::GcmClass,
        (Q::TransportQuery, G::Dag | G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag) => {
            RouteCell::TransportMixed
        }
        (Q::InterferenceQuery, G::Dag | G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag) => {
            RouteCell::InterferenceDag
        }
        _ => return None,
    })
}

/// The series cells: temporal effect, response, mediation, cross-world and fitted-mechanism
/// routes.
fn series_cell(cell: SupportCell) -> Option<RouteCell> {
    use SupportGraphClass as G;
    use SupportQuery as Q;
    Some(match (cell.query, cell.graph_class) {
        (
            Q::PulseEffect
            | Q::SustainedEffect
            | Q::TemporalConditionalPulse
            | Q::TemporalConditionalSustained
            | Q::AverageEffect,
            class,
        ) => match class {
            G::TemporalDag => RouteCell::TemporalEffectDag,
            G::TemporalCpdag | G::TemporalPag => RouteCell::TemporalEffectClass,
            G::TemporalAdmg => RouteCell::TemporalEffectAdmg,
            _ => return None,
        },
        (Q::TemporalMediationEffect, G::TemporalDag) => RouteCell::TemporalMediationDag,
        (Q::TemporalMediationEffect, G::TemporalCpdag) => RouteCell::TemporalMediationCpdag,
        (Q::TemporalMediationEffect, G::TemporalPag) => RouteCell::TemporalMediationPag,
        (Q::TemporalMediationEffect, G::TemporalAdmg) => RouteCell::TemporalMediationAdmg,
        (
            Q::Counterfactual
            | Q::NestedCounterfactualEffect
            | Q::PathSpecificEffect
            | Q::InterventionalDistribution,
            G::TemporalDag,
        ) => RouteCell::TemporalCrossWorldDag,
        (
            Q::Counterfactual
            | Q::NestedCounterfactualEffect
            | Q::PathSpecificEffect
            | Q::InterventionalDistribution,
            G::TemporalCpdag | G::TemporalPag,
        ) => RouteCell::TemporalCrossWorldClass,
        (Q::AnomalyAttribution | Q::ChangeAttribution, G::TemporalDag) => RouteCell::GcmTemporal,
        (
            Q::AnomalyAttribution | Q::ChangeAttribution,
            G::TemporalCpdag | G::TemporalPag | G::TemporalAdmg,
        ) => RouteCell::GcmTemporalClass,
        (query, G::TemporalDag) if is_response(query) => RouteCell::TemporalResponseDag,
        (query, G::TemporalCpdag | G::TemporalPag) if is_response(query) => {
            RouteCell::TemporalResponseClass
        }
        (query, G::TemporalAdmg) if is_response(query) => RouteCell::TemporalResponseAdmg,
        _ => return None,
    })
}

/// The validation suites whose refuter state would flag valid data on this target.
fn admit_validation(cell: SupportCell) -> Result<(), RecipeRefusal> {
    if cell.validation == SupportValidation::None {
        return Ok(());
    }
    match cell.query {
        SupportQuery::ChangeAttribution => Err(RecipeRefusal::ChangeAttributionRefuters),
        SupportQuery::Counterfactual if cell.graph_class == SupportGraphClass::Pag => {
            Err(RecipeRefusal::PagCounterfactualRefuters)
        }
        SupportQuery::NestedCounterfactualEffect
            if cell.graph_class == SupportGraphClass::Dag
                && cell.structure == SupportStructure::GraphPosterior
                && cell.validation == SupportValidation::Full =>
        {
            Err(RecipeRefusal::PosteriorNestedFullSuite)
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::{RecipeRefusal, axis_product, recipe};
    use crate::support::cell::{
        SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportStructure,
        SupportValidation,
    };

    // A new axis value fails to compile here until it is added to its axis's `ALL`.
    const fn query_listed(query: SupportQuery) -> bool {
        match query {
            SupportQuery::AverageEffect
            | SupportQuery::ConditionalEffect
            | SupportQuery::Counterfactual
            | SupportQuery::NestedCounterfactualEffect
            | SupportQuery::InterventionalDistribution
            | SupportQuery::PathSpecificEffect
            | SupportQuery::MediationEffect
            | SupportQuery::TemporalMediationEffect
            | SupportQuery::PulseEffect
            | SupportQuery::SustainedEffect
            | SupportQuery::TemporalConditionalPulse
            | SupportQuery::TemporalConditionalSustained
            | SupportQuery::ResponseCurve
            | SupportQuery::AverageDerivative
            | SupportQuery::PointDerivative
            | SupportQuery::SemiElasticity
            | SupportQuery::Elasticity
            | SupportQuery::DirectionalDerivative
            | SupportQuery::ResponseJacobian
            | SupportQuery::InterventionResponse
            | SupportQuery::TransportQuery
            | SupportQuery::InterferenceQuery
            | SupportQuery::AnomalyAttribution
            | SupportQuery::ChangeAttribution => true,
        }
    }

    const fn graph_class_listed(class: SupportGraphClass) -> bool {
        match class {
            SupportGraphClass::Dag
            | SupportGraphClass::Admg
            | SupportGraphClass::Cpdag
            | SupportGraphClass::Pag
            | SupportGraphClass::TemporalDag
            | SupportGraphClass::TemporalCpdag
            | SupportGraphClass::TemporalPag
            | SupportGraphClass::TemporalAdmg
            | SupportGraphClass::CoDetermined
            | SupportGraphClass::Unknown => true,
        }
    }

    const fn structure_listed(structure: SupportStructure) -> bool {
        match structure {
            SupportStructure::Explicit
            | SupportStructure::Accepted
            | SupportStructure::GraphPosterior
            | SupportStructure::RandomizedTrial
            | SupportStructure::Discovered => true,
        }
    }

    const fn inference_listed(inference: SupportInference) -> bool {
        match inference {
            SupportInference::Frequentist | SupportInference::Bayesian => true,
        }
    }

    const fn validation_listed(validation: SupportValidation) -> bool {
        match validation {
            SupportValidation::None | SupportValidation::Cheap | SupportValidation::Full => true,
        }
    }

    #[test]
    fn every_axis_value_is_enumerated_once() {
        fn distinct<T: Copy + Ord>(values: &[T]) -> bool {
            let mut sorted = values.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len() == values.len()
        }
        assert!(SupportQuery::ALL.iter().all(|value| query_listed(*value)));
        assert!(SupportGraphClass::ALL.iter().all(|value| graph_class_listed(*value)));
        assert!(SupportStructure::ALL.iter().all(|value| structure_listed(*value)));
        assert!(SupportInference::ALL.iter().all(|value| inference_listed(*value)));
        assert!(SupportValidation::ALL.iter().all(|value| validation_listed(*value)));
        assert!(distinct(&SupportQuery::ALL));
        assert!(distinct(&SupportGraphClass::ALL));
        assert!(distinct(&SupportStructure::ALL));
        assert!(distinct(&SupportInference::ALL));
        assert!(distinct(&SupportValidation::ALL));
        for query in SupportQuery::ALL {
            assert_eq!(SupportQuery::parse(query.as_str()), Some(query));
        }
        for class in SupportGraphClass::ALL {
            assert_eq!(SupportGraphClass::parse(class.as_str()), Some(class));
        }
        for structure in SupportStructure::ALL {
            assert_eq!(SupportStructure::parse(structure.as_str()), Some(structure));
        }
        assert_eq!(axis_product().count(), 24 * 10 * 3 * 2 * 3);
        assert!(axis_product().all(|cell| SupportStructure::MATRIX.contains(&cell.structure)));
    }

    #[test]
    fn an_estimator_reached_through_a_construction_is_in_no_recipe_and_its_construction_exists() {
        let constructions = super::super::construction_units();
        for estimator in crate::strategy_table::EstimatorId::ALL.iter().copied() {
            let Some(selection) = crate::strategy_table::construction_selection(estimator) else {
                continue;
            };
            assert!(
                axis_product()
                    .filter_map(|cell| recipe(cell).ok())
                    .all(|found| !found.estimators().contains(&estimator)),
                "{estimator:?} is in a recipe"
            );
            let suffix = format!("#{}", selection.construction.key());
            assert!(
                constructions.iter().any(|unit| unit.ends_with(&suffix)),
                "{estimator:?}: no construction unit {}",
                selection.construction.key()
            );
        }
    }

    #[test]
    fn every_refusal_names_a_registered_detail() {
        for refusal in RecipeRefusal::ALL {
            assert!(
                antecedent_core::reason_details::REASON_DETAILS.contains(&refusal.detail()),
                "{refusal:?}"
            );
            let codes = antecedent_core::reason_details::codes_of(refusal.detail()).unwrap();
            assert_eq!(
                codes.contains(&"cell_not_applicable"),
                refusal.is_not_applicable(),
                "{refusal:?}"
            );
        }
    }

    #[test]
    fn a_recipe_admits_only_estimators_that_honour_the_inference_axis() {
        for cell in axis_product() {
            let Ok(found) = recipe(cell) else { continue };
            assert!(!found.estimators().is_empty(), "{cell:?}");
            for estimator in found.estimators() {
                let target = estimator.target();
                let bayesian = cell.inference == SupportInference::Bayesian;
                assert!(
                    match target.inference {
                        crate::strategy_table::InferenceTarget::Frequentist => !bayesian,
                        crate::strategy_table::InferenceTarget::Bayesian => bayesian,
                        crate::strategy_table::InferenceTarget::Both => true,
                    },
                    "{cell:?} admits {estimator:?}"
                );
            }
        }
    }

    #[test]
    fn temporal_contrasts_and_tier_backgrounds_refuse_where_they_do_not_denote() {
        let cell = |query, graph_class, structure, validation| SupportCell {
            query,
            graph_class,
            structure,
            inference: SupportInference::Frequentist,
            validation,
        };
        assert_eq!(
            recipe(cell(
                SupportQuery::PulseEffect,
                SupportGraphClass::Dag,
                SupportStructure::Explicit,
                SupportValidation::None
            )),
            Err(RecipeRefusal::TemporalContrastOnStaticGraph)
        );
        assert_eq!(
            recipe(cell(
                SupportQuery::AverageEffect,
                SupportGraphClass::Unknown,
                SupportStructure::Accepted,
                SupportValidation::None
            )),
            Err(RecipeRefusal::TierStructureNotExplicit)
        );
        assert_eq!(
            recipe(cell(
                SupportQuery::ChangeAttribution,
                SupportGraphClass::Dag,
                SupportStructure::Explicit,
                SupportValidation::Cheap
            )),
            Err(RecipeRefusal::ChangeAttributionRefuters)
        );
        let average = recipe(cell(
            SupportQuery::AverageEffect,
            SupportGraphClass::Dag,
            SupportStructure::Explicit,
            SupportValidation::None,
        ))
        .unwrap();
        assert_eq!(average.route().as_str(), "StaticAteDag");
    }
}
