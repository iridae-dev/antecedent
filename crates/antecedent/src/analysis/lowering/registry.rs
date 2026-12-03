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

    /// The cell a graph-posterior study compiles as: the route its coordinate's recipe decides
    /// on the study's data (`support::route_for_data`). `None` for a study without a graph
    /// posterior, a coordinate without a graph-posterior route on that data, or a series
    /// cross-world query over atoms that are neither class atoms nor DBN atoms.
    pub(crate) fn classify(study: &Study) -> Option<Self> {
        let posterior = study.graph_posterior.as_ref()?;
        let RouteCell::GraphPosterior(cell) = study.matrix_route()?.ok()? else {
            return None;
        };
        let series = matches!(&study.data, DataInput::Temporal(_) | DataInput::Event(_));
        let cross_world_contrast = matches!(
            &study.query,
            CausalQuery::NestedCounterfactual(_)
                | CausalQuery::PathSpecific(_)
                | CausalQuery::Counterfactual(_)
                | CausalQuery::Distribution(_)
        );
        if series
            && cross_world_contrast
            && !is_class_atom(posterior.atom_kind())
            && !crate::analysis::execute::dbn_atoms(posterior)
        {
            return None;
        }
        Some(cell)
    }
}

/// Generate the route cells, the plan routes and the dispatch from the route-cell rows in
/// brackets followed by the program-family rows.
macro_rules! route_table {
    (
        [$($cell:ident => $family:ident as $kind:ident $(in $cell_unit:ident)?),+ $(,)?]
        $($(#[$program_doc:meta])* $program:ident => $program_kind:ident;)+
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

            /// The capability unit the route runs under, derived from the route and its family
            /// ([`canonical_unit!`]). `None` for a support-matrix cell and a graph-posterior cell,
            /// whose unit is their support cell.
            #[must_use]
            pub(crate) const fn unit(self) -> Option<&'static str> {
                match self {
                    $(Self::$cell => cell_unit!($kind, $cell $(, $cell_unit)?),)+
                    Self::GraphPosterior(_) => None,
                    Self::CyclicFamily(_) => Some(CYCLIC_FAMILY_UNIT),
                    Self::Planning(_) => Some(PLANNING_UNIT),
                    Self::PropagationChain(_) => Some(PROPAGATION_CHAIN_UNIT),
                    $(Self::$program => Some(canonical_unit!(RouteFamily::$program_kind, stringify!($program))),)+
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
        pub(crate) const PROGRAM_UNITS: &[(&str, &str)] = &[$((
            stringify!($program),
            canonical_unit!(RouteFamily::$program_kind, stringify!($program)),
        ),)+];

        /// Every route outside the support matrix that is not a program family, by its
        /// `PlanRoute::as_str` name, with the capability unit [`PlanRoute::unit`] names: the
        /// route cells whose row names a unit and the string-carrying routes.
        pub(crate) const ROUTE_CELL_UNITS: &[(&str, &str)] = &[
            $($(unit_row!($cell_unit, (
                stringify!($cell),
                canonical_unit!(RouteFamily::$kind, stringify!($cell)),
            )),)?)+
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

/// The unit of a route-cell row: its canonical unit when the row is marked `in capability`, or
/// `None` for a support-matrix cell.
macro_rules! cell_unit {
    ($kind:ident, $cell:ident) => {
        None
    };
    ($kind:ident, $cell:ident, capability) => {
        Some(canonical_unit!(RouteFamily::$kind, stringify!($cell)))
    };
}

/// A row of a table over the route cells marked `in capability`; the marker only selects them.
macro_rules! unit_row {
    (capability, $row:expr) => {
        $row
    };
}

/// The canonical unit id of a capability route as a `&'static str`, computed at compile time:
/// [`canonical_capability_unit`] of the route name and its [`RouteFamily`]. No row writes a unit.
macro_rules! canonical_unit {
    ($family:expr, $route:expr) => {{
        const BYTES: [u8; $crate::analysis::lowering::canonical_unit_len(
            $family.as_str(),
            $route,
        )] = $crate::analysis::lowering::canonical_unit_bytes($family.as_str(), $route);
        const UNIT: &str = match ::core::str::from_utf8(&BYTES) {
            Ok(unit) => unit,
            Err(_) => panic!("a route name and a family name are ASCII"),
        };
        UNIT
    }};
}
pub(crate) use canonical_unit;

/// The byte length of [`canonical_capability_unit`]`(route, family)` for `family.as_str()`.
#[must_use]
pub(crate) const fn canonical_unit_len(family: &str, route: &str) -> usize {
    let route = route.as_bytes();
    let mut len = family.len() + 1 + route.len();
    let mut index = 1;
    while index < route.len() {
        if route[index].is_ascii_uppercase() {
            len += 1;
        }
        index += 1;
    }
    len
}

/// The bytes of [`canonical_capability_unit`]`(route, family)` for `family.as_str()`; `N` is
/// [`canonical_unit_len`].
#[must_use]
pub(crate) const fn canonical_unit_bytes<const N: usize>(family: &str, route: &str) -> [u8; N] {
    let mut out = [0_u8; N];
    let family = family.as_bytes();
    let route = route.as_bytes();
    let mut at = 0;
    let mut index = 0;
    while index < family.len() {
        out[at] = family[index];
        at += 1;
        index += 1;
    }
    out[at] = b'.';
    at += 1;
    index = 0;
    while index < route.len() {
        let byte = route[index];
        if byte.is_ascii_uppercase() {
            if index > 0 {
                out[at] = b'_';
                at += 1;
            }
            out[at] = byte.to_ascii_lowercase();
        } else {
            out[at] = byte;
        }
        at += 1;
        index += 1;
    }
    out
}

/// The unit a cyclic family runs under.
const CYCLIC_FAMILY_UNIT: &str = canonical_unit!(RouteFamily::Cyclic, "CyclicFamily");
/// The unit a standalone experiment plan runs under.
const PLANNING_UNIT: &str = canonical_unit!(RouteFamily::Planning, "ExperimentPlanning");
/// The unit a propagation chain runs under.
const PROPAGATION_CHAIN_UNIT: &str =
    canonical_unit!(RouteFamily::PropagationChain, "PropagationChain");

/// Join the route-cell rows to the program-family table and generate both. A row is
/// `Cell => lowering as RouteFamily`, followed by `in capability` when the cell runs under its
/// own capability unit rather than a support-matrix cell.
macro_rules! route_lowerings {
    ($($cell:ident => $family:ident as $kind:ident $(in $cell_unit:ident)?),+ $(,)?) => {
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
    DiscoverStatic => discovery as Discovery in capability,
    DiscoverTemporal => discovery as Discovery in capability,
    GcmAttributeDag => structural as Structural in capability,
    GcmSimulateDag => structural as Structural in capability,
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
