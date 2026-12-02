//! What the prepared handle admits off the support matrix, per query kind and data modality.
//!
//! A study on the support matrix (a coordinate of `support::axis_product`, on a table or a
//! series) is admitted by its coordinate's recipe (`support::route_for_data`), the decision the
//! builder and compile run; nothing here restates it. [`kind_support`] keeps the rules of what is
//! not a coordinate: the graphless designs, structure search, fitted-model attribution and
//! simulation, mechanism and unit change, and the panel and multi-environment temporal routes.
//! The questions the study builder and the prepared handle ask are answered from it:
//!
//! - [`graphless_design`] / [`is_graphless_design`]: whether the query is a design-based study
//!   whose structure is a graphless randomized trial rather than a supplied graph, and what
//!   preparation does for it;
//! - [`prepared_rule`]: the rule `Study::prepare` enforces off the matrix, with its refusal.
//!
//! The match in [`kind_support`] has no wildcard and is keyed by [`CausalQueryKind`], which
//! `antecedent-core` keeps exhaustive, so a query variant added there does not compile here
//! until its row is written.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalQuery, CausalQueryKind};

use super::execute::DataModality;
use crate::accepted::GraphClass;
use crate::error::CausalError;
use crate::support::StructureSource;

/// What `Study::prepare` enforces for one (query kind, modality) pair.
#[derive(Clone, Copy)]
pub(crate) struct PreparedRule {
    classes: &'static [GraphClass],
    graphless: Option<GraphlessDesign>,
    refusal: fn() -> CausalError,
}

/// The preparation facts of a design-based query: it has no graph to inspect
/// and the structure must be the graphless randomized-trial source.
#[derive(Clone, Copy)]
pub(crate) struct GraphlessDesign {
    /// Whether prepare identifies the design once and caches it. The designs
    /// that identify per click retain no identification at prepare.
    pub(crate) identified_at_prepare: bool,
}

impl PreparedRule {
    /// Whether `class` under `structure` is supported.
    pub(crate) fn admits(&self, class: GraphClass, structure: StructureSource) -> bool {
        self.classes.contains(&class)
            && (self.graphless.is_none() || structure == StructureSource::RandomizedTrial)
    }

    /// The refusal for an unsupported class or structure.
    pub(crate) fn refusal(&self) -> CausalError {
        (self.refusal)()
    }

    /// The design facts, for a graphless design.
    pub(crate) fn graphless(&self) -> Option<GraphlessDesign> {
        self.graphless
    }
}

/// The rules of one query kind, one slot per modality.
#[derive(Clone, Copy)]
struct KindSupport {
    tabular: Option<PreparedRule>,
    /// Temporal or event series.
    series: Option<PreparedRule>,
    panel: Option<PreparedRule>,
    multi_env: Option<PreparedRule>,
}

const UNSUPPORTED: KindSupport =
    KindSupport { tabular: None, series: None, panel: None, multi_env: None };

/// A query kind on the support matrix: its tabular and series studies are coordinates, admitted
/// by the coordinate's recipe before this table is read. Only its panel and multi-environment
/// routes, which are not coordinates, have rules here.
const ON_MATRIX: KindSupport = UNSUPPORTED;

const TEMPORAL_ENVELOPES: &[GraphClass] =
    &[GraphClass::TemporalDag, GraphClass::TemporalCpdag, GraphClass::TemporalPag];
const DAG: &[GraphClass] = &[GraphClass::Dag];
const TEMPORAL_DAG: &[GraphClass] = &[GraphClass::TemporalDag];
const RANDOMIZED: &[GraphClass] = &[GraphClass::RandomizedTrial];
/// The classes a static structure search answers with; CPDAG and PAG stay classes.
const STATIC_DISCOVERED: &[GraphClass] = &[GraphClass::Dag, GraphClass::Cpdag, GraphClass::Pag];
/// The classes a temporal structure search answers with.
const TEMPORAL_DISCOVERED: &[GraphClass] =
    &[GraphClass::TemporalDag, GraphClass::TemporalCpdag, GraphClass::TemporalPag];

fn discovery_refusal() -> CausalError {
    crate::unsupported_reason!(
        "data_modality_not_supported",
        "a static structure search runs on tabular data and a temporal one on series, panel or \
         multi-environment data"
    )
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "the table slots are options; the helper names a supported slot"
)]
const fn rule(
    classes: &'static [GraphClass],
    refusal: fn() -> CausalError,
) -> Option<PreparedRule> {
    Some(PreparedRule { classes, graphless: None, refusal })
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "the table slots are options; the helper names a supported slot"
)]
const fn design(identified_at_prepare: bool, refusal: fn() -> CausalError) -> Option<PreparedRule> {
    Some(PreparedRule {
        classes: RANDOMIZED,
        graphless: Some(GraphlessDesign { identified_at_prepare }),
        refusal,
    })
}

/// The refusal for a (query, modality) pair the prepared handle does not
/// support at all.
pub(crate) fn unsupported_combination() -> CausalError {
    crate::unsupported_reason!(
        "data_modality_not_supported",
        "PreparedStudy supports a support-matrix coordinate on the table or series its compile \
         recipe reads, the panel and multi-environment temporal routes, structure search, \
         fitted-model attribution and simulation, mechanism and unit change, and the graphless \
         designs"
    )
}

/// Every panel query that is not one of the supported pairs is refused with the
/// panel wording, whatever its kind.
const PANEL_REFUSED: PreparedRule =
    PreparedRule { classes: &[], graphless: None, refusal: panel_refusal };

fn panel_refusal() -> CausalError {
    crate::unsupported_reason!(
        "data_modality_not_supported",
        "PreparedStudy supports panel Pulse/Sustained and temporal response on \
         TemporalDag, TemporalCpdag, or TemporalPag"
    )
}

/// The one table. Exhaustive over [`CausalQueryKind`]: no wildcard arm.
#[allow(
    clippy::too_many_lines,
    reason = "the single exhaustive CausalQueryKind-to-KindSupport table the prepare-time support is read from: each arm owns its modality slots and refusal text, and the missing wildcard makes a new query kind a compile error here"
)]
fn kind_support(kind: CausalQueryKind) -> KindSupport {
    use CausalQueryKind as K;
    match kind {
        // On the support matrix: tabular and series studies are admitted by the recipe.
        K::AverageEffect
        | K::Counterfactual
        | K::NestedCounterfactual
        | K::AnomalyAttribution
        | K::ChangeAttribution
        | K::Mediation
        | K::ConditionalEffect
        | K::Distribution
        | K::PathSpecific
        | K::Transport
        | K::Interference => ON_MATRIX,
        K::TemporalEffect => KindSupport {
            panel: rule(TEMPORAL_ENVELOPES, panel_refusal),
            multi_env: rule(TEMPORAL_DAG, || {
                crate::unsupported_reason!(
                    "data_modality_not_supported",
                    "PreparedStudy supports multi-environment TemporalEffect on a TemporalDag"
                )
            }),
            ..ON_MATRIX
        },
        // Off the support matrix and without a coverage support; prepared on a
        // supplied or accepted Dag so the retained compiler path executes them.
        // On a time series the null law is a block permutation of the residuals, and under
        // Bayesian inference the answer is the posterior probability of a change under the
        // prior the query declares.
        K::MechanismChange => KindSupport {
            tabular: rule(DAG, || CausalError::Unsupported {
                message: "MechanismChange requires a supplied or accepted Dag, or a supplied \
                          TemporalDag over a time series",
            }),
            series: rule(TEMPORAL_DAG, || CausalError::Unsupported {
                message: "MechanismChange on a time series requires a supplied TemporalDag",
            }),
            ..UNSUPPORTED
        },
        // A unit change also runs on the lag-aligned unfolding of a supplied TemporalDag (the
        // fitted-model point answer; its uncertainty is the Attribute unit-change target's).
        K::UnitChange => KindSupport {
            tabular: rule(DAG, || CausalError::Unsupported {
                message: "UnitChange requires a supplied or accepted Dag, or a supplied \
                          TemporalDag over a time series",
            }),
            series: rule(TEMPORAL_DAG, || CausalError::Unsupported {
                message: "UnitChange on a time series requires a supplied TemporalDag",
            }),
            ..UNSUPPORTED
        },
        K::Discover => KindSupport {
            tabular: rule(STATIC_DISCOVERED, discovery_refusal),
            series: rule(TEMPORAL_DISCOVERED, discovery_refusal),
            panel: rule(TEMPORAL_DISCOVERED, discovery_refusal),
            multi_env: rule(TEMPORAL_DISCOVERED, discovery_refusal),
        },
        // The fitted-model attribution also runs on the lag-aligned unfolding of a supplied
        // TemporalDag, with block weights or block counts for its refits.
        K::Attribute => KindSupport {
            tabular: rule(DAG, || CausalError::Unsupported {
                message: "Attribute fits mechanisms on a supplied or accepted Dag, or on the \
                          lag-aligned unfolding of a supplied TemporalDag",
            }),
            series: rule(TEMPORAL_DAG, || CausalError::Unsupported {
                message: "Attribute on a time series requires a supplied TemporalDag",
            }),
            ..UNSUPPORTED
        },
        // On a time series the rollout of a fitted TemporalDag steps the dynamics forward from the
        // last rows of the series.
        K::Simulate => KindSupport {
            tabular: rule(DAG, || CausalError::Unsupported {
                message: "Simulate fits mechanisms on a supplied or accepted Dag, or rolls out \
                          the dynamics of a supplied TemporalDag",
            }),
            series: rule(TEMPORAL_DAG, || CausalError::Unsupported {
                message: "Simulate on a time series is a temporal rollout on a supplied \
                          TemporalDag",
            }),
            ..UNSUPPORTED
        },
        K::Response => KindSupport { panel: rule(TEMPORAL_ENVELOPES, panel_refusal), ..ON_MATRIX },
        K::RandomizedEffect => KindSupport {
            tabular: design(true, || {
                crate::unsupported_reason!(
                    "data_modality_not_supported",
                    "PreparedStudy supports randomized ITT only on a graphless Bernoulli trial"
                )
            }),
            ..UNSUPPORTED
        },
        K::PolicyValue => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "PolicyValue requires a graphless randomized trial",
            }),
            ..UNSUPPORTED
        },
        K::ContinuousDoseResponse => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "continuous-dose response requires a graphless fixed baseline-group \
                          design",
            }),
            ..UNSUPPORTED
        },
        K::PanelDid => KindSupport {
            tabular: design(true, || CausalError::Unsupported {
                message: "PanelDid requires a graphless two-period panel design",
            }),
            ..UNSUPPORTED
        },
        K::SyntheticControl => KindSupport {
            tabular: design(true, || CausalError::Unsupported {
                message: "SyntheticControl requires a graphless balanced-panel design",
            }),
            ..UNSUPPORTED
        },
        K::LocalPolynomialRatio => KindSupport {
            tabular: design(true, || CausalError::Unsupported {
                message: "LocalPolynomialRatio requires a graphless fixed-cutoff design",
            }),
            ..UNSUPPORTED
        },
        K::Survival => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "Survival requires a graphless randomized trial",
            }),
            ..UNSUPPORTED
        },
        K::LongitudinalRegime => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "LongitudinalRegime requires a graphless sequential randomized trial",
            }),
            ..UNSUPPORTED
        },
        K::HistoryMatch => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "HistoryMatch requires a graphless table of per-unit histories",
            }),
            ..UNSUPPORTED
        },
        K::SequentialContrast => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "SequentialContrast requires a graphless two-decision panel with \
                          declared sequential exchangeability",
            }),
            ..UNSUPPORTED
        },
        // Off the support matrix and without a coverage support: the recorded sequential
        // randomization (or, for regime survival, declared sequential exchangeability)
        // identifies the target, so the study is a graphless design on a unit-period table.
        K::TemporalDesign => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "TemporalDesign requires a graphless unit-period table with its recorded \
                          assignment design",
            }),
            ..UNSUPPORTED
        },
        // Off the support matrix and without a coverage support: a binary instrument that the
        // caller declares independent of the potential outcomes and excluded from the outcome
        // partially identifies the average effect, so the study is a graphless table of the
        // three coded columns and the answer is an identified set.
        K::IvBounds => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "IvBounds requires a graphless table of a binary instrument, a binary \
                          treatment and a binary outcome",
            }),
            ..UNSUPPORTED
        },
        // Off the support matrix and without a coverage support: a noncausal association states
        // no intervention and no graph, so the study is a graphless table of the outcome and
        // its predictors, or one graphless series of them.
        K::Association => KindSupport {
            tabular: design(false, || CausalError::Unsupported {
                message: "Association requires a graphless table of its outcome and predictors",
            }),
            series: design(false, || CausalError::Unsupported {
                message: "Association requires a graphless series of its outcome and predictors",
            }),
            ..UNSUPPORTED
        },
    }
}

/// The rule `Study::prepare` enforces for `query` on `modality` off the support matrix, or
/// `None` when the pair is not supported at all (refuse with [`unsupported_combination`]). A
/// study whose coordinate is on the matrix is admitted by its recipe before this is read.
pub(in crate::analysis) fn prepared_rule(
    query: &CausalQuery,
    modality: DataModality,
) -> Option<PreparedRule> {
    let support = kind_support(query.kind());
    match modality {
        DataModality::Tabular => match query {
            // A temporal response attached to tabular data has no static route.
            CausalQuery::Response(response) if response.is_temporal() => None,
            _ => support.tabular,
        },
        DataModality::TemporalOrEvent => match query {
            // A static response attached to series data has no temporal route.
            CausalQuery::Response(response) if !response.is_temporal() => None,
            _ => support.series,
        },
        DataModality::Panel => Some(support.panel.unwrap_or(PANEL_REFUSED)),
        DataModality::MultiEnv => support.multi_env,
    }
}

/// The graph classes `query` is supported on over `modality`; empty when the
/// pair is not supported.
#[cfg(test)]
pub(in crate::analysis) fn supported_graph_classes(
    query: &CausalQuery,
    modality: DataModality,
) -> &'static [GraphClass] {
    prepared_rule(query, modality).map_or(&[], |rule| rule.classes)
}

/// The design facts of `query` when it is a design-based study: it has no
/// supplied graph, and its structure is the graphless randomized-trial source
/// built from the schema.
pub(crate) fn graphless_design(query: &CausalQuery) -> Option<GraphlessDesign> {
    kind_support(query.kind()).tabular.and_then(|rule| rule.graphless())
}

/// Whether `query` is a design-based study; see [`graphless_design`].
pub(crate) fn is_graphless_design(query: &CausalQuery) -> bool {
    graphless_design(query).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{
        AverageEffectQuery, RandomizedEffectQuery, TemporalEffectQuery, VariableId,
    };

    fn ate() -> CausalQuery {
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)).into()
    }

    fn randomized() -> CausalQuery {
        RandomizedEffectQuery::bernoulli_itt(
            VariableId::from_raw(1),
            vec![true, false],
            vec![0.5, 0.5],
            Vec::<std::sync::Arc<str>>::new(),
            Vec::<std::sync::Arc<str>>::new(),
            ("treated", "control"),
        )
        .into()
    }

    #[test]
    fn support_classes_follow_the_query_kind_and_modality() {
        // A static average effect is a coordinate: its recipe admits it, not this table.
        assert!(supported_graph_classes(&ate(), DataModality::Tabular).is_empty());
        assert!(supported_graph_classes(&ate(), DataModality::TemporalOrEvent).is_empty());
        assert!(!is_graphless_design(&ate()));

        // A design is graphless and supported on the randomized trial only.
        let query = randomized();
        assert!(is_graphless_design(&query));
        assert_eq!(supported_graph_classes(&query, DataModality::Tabular), RANDOMIZED);
        assert!(supported_graph_classes(&query, DataModality::TemporalOrEvent).is_empty());
        let rule = prepared_rule(&query, DataModality::Tabular).unwrap();
        assert!(rule.admits(GraphClass::RandomizedTrial, StructureSource::RandomizedTrial));
        assert!(!rule.admits(GraphClass::RandomizedTrial, StructureSource::Explicit));
        assert!(!rule.admits(GraphClass::Dag, StructureSource::RandomizedTrial));

        // A panel supports the temporal effect and refuses every other query kind.
        let effect: CausalQuery =
            TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
                .into();
        assert_eq!(supported_graph_classes(&effect, DataModality::Panel), TEMPORAL_ENVELOPES);
        assert!(supported_graph_classes(&ate(), DataModality::Panel).is_empty());
        let refused = prepared_rule(&ate(), DataModality::Panel).unwrap();
        assert_eq!(refused.refusal().to_string(), panel_refusal().to_string());
    }
}
