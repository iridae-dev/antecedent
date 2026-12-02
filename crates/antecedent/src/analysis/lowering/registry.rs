//! Route cells and the table that maps each to its family's lowering.
//!
//! One row per `RouteInput` variant. The table generates the cell enum, the
//! classifier from a parsed route, the dispatch to a family lowering, and the
//! public [`PlanRoute`] a plan view names the cell by, with the cell's family. A
//! route added to `RouteInput` without a row here does not compile, and a row
//! always has a plan route. The plan routes of the program families that lower
//! outside this matrix come from the `program_families` table, joined to these
//! rows when the table is expanded.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CausalQuery;

use super::program_families::program_families;
use super::{
    LoweringContext, associational, design_based, discovery, graph_posterior, static_effect,
    static_response, structural, temporal,
};
use crate::Study;
use crate::analysis::builder::DataInput;
use crate::analysis::execute::{RouteInput, is_class_atom};
use crate::error::CausalError;
use crate::planner::lowered::LoweredProgram;
use crate::planner::plan_view::RouteFamily;

/// One compiled graph-posterior cell, mirroring the compile-time classification of
/// a study that carries a graph posterior instead of one graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GraphPosteriorCell {
    /// Static response curve or intervention response over the atoms.
    StaticResponse,
    /// Static average effect over the atoms.
    AverageEffect,
    /// Static conditional effect over the atoms.
    ConditionalEffect,
    /// Temporal pulse or sustained effect over the atoms.
    TemporalEffect,
    /// Temporal response over the atoms.
    TemporalResponse,
    /// Temporal mediation over the atoms.
    TemporalMediation,
    /// A cross-world or attribution query whose answer is a functional of the atoms' own
    /// mechanisms rather than of one observed contrast: over the atoms of a temporal class
    /// posterior, or a mediation, path-restricted, natural direct or attribution query over the
    /// atoms of a tabular posterior.
    CrossWorld,
    /// A trial-to-target transport over the atoms of a posterior, each a selection diagram.
    Transport,
    /// An exposure contrast over a fixed network, reported over the atoms of a posterior.
    Interference,
}

impl GraphPosteriorCell {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 9] = [
        Self::StaticResponse,
        Self::AverageEffect,
        Self::ConditionalEffect,
        Self::TemporalEffect,
        Self::TemporalResponse,
        Self::TemporalMediation,
        Self::CrossWorld,
        Self::Transport,
        Self::Interference,
    ];

    /// Stable name, written to the supported-route record.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StaticResponse => "GraphPosteriorStaticResponse",
            Self::AverageEffect => "GraphPosteriorAverageEffect",
            Self::ConditionalEffect => "GraphPosteriorConditionalEffect",
            Self::TemporalEffect => "GraphPosteriorTemporalEffect",
            Self::TemporalResponse => "GraphPosteriorTemporalResponse",
            Self::TemporalMediation => "GraphPosteriorTemporalMediation",
            Self::CrossWorld => "GraphPosteriorCrossWorld",
            Self::Transport => "GraphPosteriorTransport",
            Self::Interference => "GraphPosteriorInterference",
        }
    }

    /// The cell a graph-posterior study compiles as; `None` for a study without a
    /// graph posterior or a data and query pair graph-posterior compile refuses.
    pub(crate) fn classify(study: &Study) -> Option<Self> {
        let posterior = study.graph_posterior.as_ref()?;
        Some(match (&study.data, &study.query) {
            (DataInput::Tabular(_), CausalQuery::Response(_)) => Self::StaticResponse,
            (DataInput::Tabular(_), CausalQuery::AverageEffect(_)) => Self::AverageEffect,
            (DataInput::Tabular(_), CausalQuery::ConditionalEffect(_)) => Self::ConditionalEffect,
            (DataInput::Tabular(_), CausalQuery::Transport(_)) => Self::Transport,
            (DataInput::Tabular(_), CausalQuery::Interference(_)) => Self::Interference,
            (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::TemporalEffect(_)) => {
                Self::TemporalEffect
            }
            (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::Response(_)) => {
                Self::TemporalResponse
            }
            (DataInput::Temporal(_) | DataInput::Event(_), CausalQuery::Mediation(_)) => {
                Self::TemporalMediation
            }
            (
                DataInput::Temporal(_) | DataInput::Event(_),
                CausalQuery::NestedCounterfactual(_)
                | CausalQuery::PathSpecific(_)
                | CausalQuery::Counterfactual(_)
                | CausalQuery::Distribution(_),
            ) if is_class_atom(posterior.atom_kind())
                || crate::analysis::execute::dbn_atoms(posterior) =>
            {
                Self::CrossWorld
            }
            (
                DataInput::Tabular(_),
                CausalQuery::Mediation(_)
                | CausalQuery::NestedCounterfactual(_)
                | CausalQuery::PathSpecific(_)
                | CausalQuery::Counterfactual(_)
                | CausalQuery::Distribution(_)
                | CausalQuery::AnomalyAttribution(_)
                | CausalQuery::ChangeAttribution(_),
            )
            | (
                DataInput::Temporal(_) | DataInput::Event(_),
                CausalQuery::AnomalyAttribution(_) | CausalQuery::ChangeAttribution(_),
            ) => Self::CrossWorld,
            _ => return None,
        })
    }
}

/// Generate the route cells, the plan routes and the dispatch from the route-cell rows in
/// brackets followed by the program-family rows.
macro_rules! route_table {
    (
        [$($cell:ident => $family:ident as $kind:ident $(in $cell_unit:literal)?),+ $(,)?]
        $($(#[$program_doc:meta])* $program:ident => $program_kind:ident, unit $unit:literal;)+
    ) => {
        /// One compiled route cell: a `RouteInput` variant, or a graph-posterior cell.
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub(crate) enum RouteCell {
            $($cell,)+
            GraphPosterior(GraphPosteriorCell),
        }

        impl RouteCell {
            /// The cell a parsed route compiles as.
            pub(crate) fn of(input: &RouteInput<'_>) -> Self {
                match input {
                    $(RouteInput::$cell { .. } => Self::$cell,)+
                }
            }

            /// Stable name, written to the supported-route record.
            pub(crate) const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$cell => stringify!($cell),)+
                    Self::GraphPosterior(cell) => cell.as_str(),
                }
            }

            /// The family that lowers this cell.
            #[cfg(test)]
            #[allow(
                clippy::match_same_arms,
                reason = "one arm per route cell so the table reads cell by cell"
            )]
            pub(crate) const fn family(self) -> RouteFamily {
                match self {
                    $(Self::$cell => RouteFamily::$kind,)+
                    Self::GraphPosterior(_) => RouteFamily::GraphPosterior,
                }
            }

            /// The route a plan view names this cell by.
            pub(crate) const fn plan_route(self) -> PlanRoute {
                match self {
                    $(Self::$cell => PlanRoute::$cell,)+
                    Self::GraphPosterior(cell) => PlanRoute::GraphPosterior(cell),
                }
            }
        }

        /// One compiled route a plan view describes: every registered route cell,
        /// every graph-posterior cell, a cyclic family, a standalone experiment
        /// plan, a propagation chain and every program family. Generated from the
        /// route table and the program-family table, so a registered cell and a
        /// program family always have a route here.
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        #[non_exhaustive]
        pub enum PlanRoute {
            $(
                #[doc = concat!("The `", stringify!($cell), "` route cell.")]
                $cell,
            )+
            /// A graph-posterior cell.
            GraphPosterior(GraphPosteriorCell),
            /// A cyclic family, by its stable family name.
            CyclicFamily(&'static str),
            /// A standalone experiment plan, by its design name.
            Planning(&'static str),
            /// A chain of transformations, by the reading it answers.
            PropagationChain(&'static str),
            $(
                $(#[$program_doc])*
                $program,
            )+
        }

        impl PlanRoute {
            /// Stable name; for a route cell, the `lowering` column of the
            /// supported-route record.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$cell => stringify!($cell),)+
                    Self::GraphPosterior(cell) => cell.as_str(),
                    Self::CyclicFamily(_) => "CyclicFamily",
                    Self::Planning(_) => "ExperimentPlanning",
                    Self::PropagationChain(_) => "PropagationChain",
                    $(Self::$program => stringify!($program),)+
                }
            }

            /// The family that lowered the route.
            #[must_use]
            #[allow(
                clippy::match_same_arms,
                reason = "one arm per route cell so the table reads cell by cell"
            )]
            pub const fn family(self) -> RouteFamily {
                match self {
                    $(Self::$cell => RouteFamily::$kind,)+
                    Self::GraphPosterior(_) => RouteFamily::GraphPosterior,
                    Self::CyclicFamily(_) => RouteFamily::Cyclic,
                    Self::Planning(_) => RouteFamily::Planning,
                    Self::PropagationChain(_) => RouteFamily::PropagationChain,
                    $(Self::$program => RouteFamily::$program_kind,)+
                }
            }

            /// The capability unit the route runs under: the unit its lowering-registry row
            /// names. `None` for a support-matrix cell and a graph-posterior cell, whose unit is
            /// their support cell.
            #[must_use]
            pub(crate) const fn unit(self) -> Option<&'static str> {
                match self {
                    $(Self::$cell => cell_unit!($($cell_unit)?),)+
                    Self::GraphPosterior(_) => None,
                    Self::CyclicFamily(_) => Some(CYCLIC_FAMILY_UNIT),
                    Self::Planning(_) => Some(PLANNING_UNIT),
                    Self::PropagationChain(_) => Some(PROPAGATION_CHAIN_UNIT),
                    $(Self::$program => Some($unit),)+
                }
            }
        }

        /// Lower `cx` with the lowering its cell is registered to.
        #[allow(
            clippy::match_same_arms,
            reason = "one row per route cell so the table reads cell by cell; a family lowers several cells"
        )]
        pub(super) fn lower_cell(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
            match cx.cell {
                $(RouteCell::$cell => $family::lower(cx),)+
                RouteCell::GraphPosterior(_) => graph_posterior::lower(cx),
            }
        }

        /// Every registered route cell with the family that lowers it.
        #[cfg(test)]
        pub(crate) const REGISTERED: &[(RouteCell, &str)] =
            &[$((RouteCell::$cell, stringify!($family)),)+];

        /// Every program family's route name with the capability unit it runs under.
        pub(crate) const PROGRAM_UNITS: &[(&str, &str)] = &[$((stringify!($program), $unit),)+];

        /// Every route outside the support matrix that is not a program family, by its
        /// `PlanRoute::as_str` name, with the capability unit [`PlanRoute::unit`] names: the
        /// route cells whose row names a unit and the string-carrying routes.
        pub(crate) const ROUTE_CELL_UNITS: &[(&str, &str)] = &[
            $($((stringify!($cell), $cell_unit),)?)+
            ("CyclicFamily", CYCLIC_FAMILY_UNIT),
            ("ExperimentPlanning", PLANNING_UNIT),
            ("PropagationChain", PROPAGATION_CHAIN_UNIT),
        ];

        /// Every route outside the support matrix that runs under a capability unit, with the
        /// family that lowers it: the program families, the route cells whose row names a unit
        /// and the string-carrying routes. A unit's canonical id is derived from these two.
        pub(crate) const CAPABILITY_ROUTE_FAMILIES: &[(&str, RouteFamily)] = &[
            $((stringify!($program), RouteFamily::$program_kind),)+
            $($(unit_row!($cell_unit, (stringify!($cell), RouteFamily::$kind)),)?)+
            ("CyclicFamily", RouteFamily::Cyclic),
            ("ExperimentPlanning", RouteFamily::Planning),
            ("PropagationChain", RouteFamily::PropagationChain),
        ];
    };
}

/// The unit of a route-cell row: the literal its row names, or `None` for a support-matrix cell.
macro_rules! cell_unit {
    () => {
        None
    };
    ($unit:literal) => {
        Some($unit)
    };
}

/// A row of a table over the route cells that name a unit; the unit literal only selects them.
macro_rules! unit_row {
    ($unit:literal, $row:expr) => {
        $row
    };
}

/// The unit a cyclic family runs under.
const CYCLIC_FAMILY_UNIT: &str = "cyclic.general_systems";
/// The unit a standalone experiment plan runs under.
const PLANNING_UNIT: &str = "design.experiment_planning";
/// The unit a propagation chain runs under.
const PROPAGATION_CHAIN_UNIT: &str = "composition.propagation_chain";

/// Join the route-cell rows to the program-family table and generate both. A row is
/// `Cell => lowering as RouteFamily`, followed by `in "unit"` when the cell runs under a
/// capability unit rather than a support-matrix cell.
macro_rules! route_lowerings {
    ($($cell:ident => $family:ident as $kind:ident $(in $cell_unit:literal)?),+ $(,)?) => {
        program_families! { route_table [$($cell => $family as $kind $(in $cell_unit)?),+] }
    };
}

route_lowerings! {
    StaticAteDag => static_effect as StaticEffect,
    StaticAtePag => static_effect as StaticEffect,
    StaticAteCpdag => static_effect as StaticEffect,
    StaticAteMixed => static_effect as StaticEffect,
    ConditionalDag => static_effect as StaticEffect,
    ConditionalCpdag => static_effect as StaticEffect,
    ConditionalPag => static_effect as StaticEffect,
    ConditionalMixed => static_effect as StaticEffect,
    DistributionDag => static_effect as StaticEffect,
    DistributionMixed => static_effect as StaticEffect,
    PathSpecificDag => static_effect as StaticEffect,
    PathSpecificMixed => static_effect as StaticEffect,
    PathSpecificCpdag => static_effect as StaticEffect,
    CounterfactualClass => static_effect as StaticEffect,
    PathSpecificPag => static_effect as StaticEffect,
    StaticResponseDag => static_response as StaticResponse,
    StaticResponsePag => static_response as StaticResponse,
    StaticResponseCpdag => static_response as StaticResponse,
    CodeterminedJoint => static_response as StaticResponse,
    MixedAdmgResponse => static_response as StaticResponse,
    StaticMediationDag => structural as Structural,
    GcmDag => structural as Structural,
    GcmTemporal => structural as Structural,
    GcmClass => structural as Structural,
    GcmTemporalClass => structural as Structural,
    TemporalEffectDag => temporal as Temporal,
    TemporalEffectClass => temporal as Temporal,
    TemporalEffectAdmg => temporal as Temporal,
    TemporalResponseDag => temporal as Temporal,
    TemporalResponseClass => temporal as Temporal,
    TemporalResponseAdmg => temporal as Temporal,
    TemporalMediationDag => temporal as Temporal,
    TemporalMediationPag => temporal as Temporal,
    TemporalMediationCpdag => temporal as Temporal,
    TemporalMediationAdmg => temporal as Temporal,
    TemporalCrossWorldDag => temporal as Temporal,
    TemporalCrossWorldClass => temporal as Temporal,
    MultiEnvTemporalEffect => temporal as Temporal,
    PanelTemporalEffectDag => temporal as Temporal,
    PanelTemporalEffectClass => temporal as Temporal,
    PanelTemporalResponseDag => temporal as Temporal,
    PanelTemporalResponseClass => temporal as Temporal,
    TransportMixed => design_based as DesignBased,
    InterferenceDag => design_based as DesignBased,
    RandomizedEffect => design_based as DesignBased,
    PolicyValue => design_based as DesignBased,
    PanelDid => design_based as DesignBased,
    SyntheticControl => design_based as DesignBased,
    ContinuousDoseResponse => design_based as DesignBased,
    LocalPolynomialRatio => design_based as DesignBased,
    Survival => design_based as DesignBased,
    LongitudinalRegime => design_based as DesignBased,
    SequentialContrast => design_based as DesignBased,
    HistoryMatch => design_based as DesignBased,
    TemporalDesign => design_based as DesignBased,
    IvBounds => design_based as DesignBased,
    DiscoverStatic => discovery as Discovery in "discovery.structure_posterior",
    DiscoverTemporal => discovery as Discovery in "discovery.structure_posterior",
    GcmAttributeDag => structural as Structural in "gcm.attribute.mechanism_refit",
    GcmSimulateDag => structural as Structural in "gcm.simulate.mechanism_refit",
    AssociationStatic => associational as Associational,
    AssociationTemporal => associational as Associational,
}

/// Every compiled route that runs under a capability unit, with that unit: the program
/// families, then the route cells whose row names a unit and the string-carrying routes.
pub(crate) fn capability_route_units() -> impl Iterator<Item = (&'static str, &'static str)> {
    PROGRAM_UNITS.iter().chain(ROUTE_CELL_UNITS).copied()
}

/// The canonical unit id of a capability route: a function of the lowered program's route
/// alone, `<family>.<route>` with the route's stable name in `snake_case`. No author writes it,
/// and a route renamed or moved to another family is a different unit.
#[must_use]
pub(crate) fn canonical_capability_unit(route: &str, family: RouteFamily) -> String {
    let mut id = String::with_capacity(family.as_str().len() + 1 + route.len() * 2);
    id.push_str(family.as_str());
    id.push('.');
    for (index, ch) in route.char_indices() {
        if ch.is_ascii_uppercase() {
            if index > 0 {
                id.push('_');
            }
            id.push(ch.to_ascii_lowercase());
        } else {
            id.push(ch);
        }
    }
    id
}

/// Every capability route with its canonical unit id ([`canonical_capability_unit`]) and the
/// unit its registry row names today, in table order.
pub(crate) fn capability_route_identities()
-> impl Iterator<Item = (&'static str, String, &'static str)> {
    CAPABILITY_ROUTE_FAMILIES.iter().zip(capability_route_units()).map(
        |(&(route, family), (named, unit))| {
            debug_assert_eq!(route, named, "the identity and unit tables share one row order");
            (route, canonical_capability_unit(route, family), unit)
        },
    )
}
