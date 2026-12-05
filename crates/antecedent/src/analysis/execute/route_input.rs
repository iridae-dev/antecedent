//! One parse of a study into the payload compile and one-shot dispatch share.
//!
//! [`Study::route_input`] runs admission once. The enum carries the data, query,
//! and graph the old `(route, class)` ladders then re-opened with `unreachable!`
//! and `expect`. Consumers match the variant; they do not classify again.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AnalysisRoute, CausalError, CausalQuery, DataClassification, DataInput, GraphClass, GraphRef,
    Study, classify_analysis_route,
};
use crate::analysis::lowering::RouteCell;
use crate::graph::{Admg, Cpdag, Dag, Pag, TemporalDag};
use antecedent_core::{
    AssociationQuery, AverageEffectQuery, ConditionalEffectQuery, ContinuousDoseResponseQuery,
    CounterfactualQuery, DiscoverQuery, HistoryMatchQuery, InterferenceQuery,
    InterventionalDistributionQuery, IvBoundsQuery, LocalPolynomialRatioQuery,
    LongitudinalRegimeQuery, MediationQuery, NestedCounterfactualQuery, PanelDidQuery,
    PathSpecificEffectQuery, PolicyValueQuery, RandomizedEffectQuery, ResponseQuery,
    SequentialContrastQuery, SurvivalQuery, SyntheticControlQuery, TemporalDesignQuery,
    TemporalEffectQuery, TransportQuery,
};
use antecedent_data::{MultiEnvironmentData, PanelData, TabularData, TimeSeriesData};
use antecedent_graph::TemporalAdmg;

/// Already-extracted inputs for one `(route, graph class)` cell.
///
/// `StaticAteMixed` is a physical-compile cell. [`Study::compile_logical`]
/// still refuses it, matching the logical ladder's previous catch-all.
#[derive(Clone, Copy)]
pub(crate) enum RouteInput<'a> {
    StaticResponseDag {
        data: &'a TabularData,
        query: &'a ResponseQuery,
        graph: &'a Dag,
    },
    StaticResponsePag {
        data: &'a TabularData,
        query: &'a ResponseQuery,
        pag: &'a Pag,
    },
    StaticResponseCpdag {
        data: &'a TabularData,
        query: &'a ResponseQuery,
        cpdag: &'a Cpdag,
    },
    CodeterminedJoint {
        data: &'a TabularData,
        query: &'a ResponseQuery,
        admg: &'a Admg,
    },
    MixedAdmgResponse {
        data: &'a TabularData,
        query: &'a ResponseQuery,
    },
    StaticAteDag {
        data: &'a TabularData,
        query: &'a AverageEffectQuery,
        graph: &'a Dag,
    },
    StaticAtePag {
        data: &'a TabularData,
        query: &'a AverageEffectQuery,
        pag: &'a Pag,
    },
    StaticAteCpdag {
        data: &'a TabularData,
        query: &'a AverageEffectQuery,
        cpdag: &'a Cpdag,
    },
    StaticAteMixed {
        data: &'a TabularData,
        query: &'a AverageEffectQuery,
    },
    DistributionDag {
        data: &'a TabularData,
        query: &'a InterventionalDistributionQuery,
        graph: &'a Dag,
    },
    DistributionMixed {
        data: &'a TabularData,
        query: &'a InterventionalDistributionQuery,
    },
    PathSpecificDag {
        data: &'a TabularData,
        query: &'a PathSpecificEffectQuery,
        graph: &'a Dag,
    },
    /// A path-restricted natural effect, or a natural direct effect, on a mixed graph:
    /// identified by the path-specific identifier over the ADMG (the district formula when
    /// latent confounding reaches the outcome's ancestors) and estimated on the table.
    PathSpecificMixed {
        data: &'a TabularData,
        source: PathSpecificMixedSource<'a>,
    },
    /// A path-restricted natural effect, or a natural direct effect, over the DAG completions
    /// of a supplied CPDAG: identified in each completion and read as an identified set.
    PathSpecificCpdag {
        data: &'a TabularData,
        source: PathSpecificMixedSource<'a>,
    },
    /// A path-restricted natural effect, or a natural direct effect, over a supplied PAG: read
    /// through the ADMGs that share the m-separation model of each MAG completion, since a
    /// MAG fixes the effect's graph only up to that model.
    PathSpecificPag {
        data: &'a TabularData,
        source: PathSpecificMixedSource<'a>,
    },
    ConditionalDag {
        data: &'a TabularData,
        query: &'a ConditionalEffectQuery,
        graph: &'a Dag,
    },
    ConditionalCpdag {
        data: &'a TabularData,
        query: &'a ConditionalEffectQuery,
        cpdag: &'a Cpdag,
    },
    ConditionalPag {
        data: &'a TabularData,
        query: &'a ConditionalEffectQuery,
        pag: &'a Pag,
    },
    /// A conditional effect on a mixed graph. The cell covers both mixed classes so that the
    /// temporal one reaches its typed refusal instead of the generic combination refusal.
    ConditionalMixed {
        data: &'a TabularData,
        query: &'a ConditionalEffectQuery,
    },
    TemporalEffectClass {
        data: &'a TimeSeriesData,
        query: &'a TemporalEffectQuery,
        classification: DataClassification,
    },
    TemporalEffectDag {
        data: &'a TimeSeriesData,
        query: &'a TemporalEffectQuery,
        graph: &'a TemporalDag,
        classification: DataClassification,
    },
    /// A pulse, sustained or conditional contrast on a temporal ADMG, identified by the complete
    /// ID algorithm on the unrolled window of the template and estimated on the window table.
    TemporalEffectAdmg {
        data: &'a TimeSeriesData,
        query: &'a TemporalEffectQuery,
        graph: &'a TemporalAdmg,
    },
    TemporalResponseDag {
        data: &'a TimeSeriesData,
        query: &'a ResponseQuery,
        graph: &'a TemporalDag,
    },
    TemporalResponseClass {
        data: &'a TimeSeriesData,
        query: &'a ResponseQuery,
    },
    /// A derivative at one horizon on a temporal ADMG, identified by an adjustment set of the
    /// unrolled window of the template and estimated by the lag-aligned slope regression.
    TemporalResponseAdmg {
        data: &'a TimeSeriesData,
        query: &'a ResponseQuery,
        graph: &'a TemporalAdmg,
    },
    MultiEnvTemporalEffect {
        multi: &'a MultiEnvironmentData,
        query: &'a TemporalEffectQuery,
        graph: &'a TemporalDag,
    },
    PanelTemporalResponseDag {
        panel: &'a PanelData,
        query: &'a ResponseQuery,
        graph: &'a TemporalDag,
    },
    PanelTemporalResponseClass {
        panel: &'a PanelData,
        query: &'a ResponseQuery,
    },
    PanelTemporalEffectClass {
        panel: &'a PanelData,
        query: &'a TemporalEffectQuery,
    },
    PanelTemporalEffectDag {
        panel: &'a PanelData,
        query: &'a TemporalEffectQuery,
        graph: &'a TemporalDag,
    },
    TemporalMediationDag {
        data: &'a TimeSeriesData,
        query: &'a MediationQuery,
        graph: &'a TemporalDag,
    },
    /// Natural mediation on one series under a temporal PAG, identified on the unfolded window
    /// of its template.
    TemporalMediationPag {
        data: &'a TimeSeriesData,
        query: &'a MediationQuery,
    },
    /// Natural mediation on one series under a temporal ADMG, identified on the unrolled
    /// window of its template.
    TemporalMediationAdmg {
        data: &'a TimeSeriesData,
        query: &'a MediationQuery,
    },
    TemporalMediationCpdag {
        data: &'a TimeSeriesData,
        query: &'a MediationQuery,
    },
    StaticMediationDag {
        data: &'a TabularData,
        graph: &'a Dag,
        source: StaticMediationSource<'a>,
    },
    TransportMixed {
        data: &'a TabularData,
        query: &'a TransportQuery,
        class: GraphClass,
    },
    /// An exposure contrast under a known assignment mechanism on a fixed network. The
    /// structure binds the unit schema and names the class the contrast is stated under; the
    /// design, not the structure, identifies the contrast.
    InterferenceDag {
        data: &'a TabularData,
        query: &'a InterferenceQuery,
        class: GraphClass,
    },
    RandomizedEffect {
        data: &'a TabularData,
        query: &'a RandomizedEffectQuery,
    },
    PolicyValue {
        data: &'a TabularData,
        query: &'a PolicyValueQuery,
    },
    PanelDid {
        data: &'a TabularData,
        query: &'a PanelDidQuery,
    },
    SyntheticControl {
        data: &'a TabularData,
        query: &'a SyntheticControlQuery,
    },
    ContinuousDoseResponse {
        data: &'a TabularData,
        query: &'a ContinuousDoseResponseQuery,
    },
    LocalPolynomialRatio {
        data: &'a TabularData,
        query: &'a LocalPolynomialRatioQuery,
    },
    Survival {
        data: &'a TabularData,
        query: &'a SurvivalQuery,
    },
    LongitudinalRegime {
        data: &'a TabularData,
        query: &'a LongitudinalRegimeQuery,
    },
    SequentialContrast {
        data: &'a TabularData,
        query: &'a SequentialContrastQuery,
    },
    HistoryMatch {
        data: &'a TabularData,
        query: &'a HistoryMatchQuery,
    },
    /// A sequentially randomized unit-period design or regime survival on a graphless table.
    TemporalDesign {
        data: &'a TabularData,
        query: &'a TemporalDesignQuery,
    },
    /// Bounds on the average effect under a binary instrument on a graphless table.
    IvBounds {
        data: &'a TabularData,
        query: &'a IvBoundsQuery,
    },
    /// A noncausal association over the rows of a table.
    AssociationStatic {
        data: &'a TabularData,
        query: &'a AssociationQuery,
    },
    /// A noncausal association over the points of one series.
    AssociationTemporal {
        data: &'a TimeSeriesData,
        query: &'a AssociationQuery,
    },
    /// A counterfactual on an ADMG, a temporal ADMG read as its contemporaneous projection, a PAG
    /// or a CPDAG: the population-level cross-world quantity identified by ID* over the ADMGs
    /// the structure stands for, or the per-unit counterfactual of every DAG completion.
    CounterfactualClass {
        data: &'a TabularData,
        query: &'a CounterfactualQuery,
    },
    GcmDag {
        data: &'a TabularData,
        route: AnalysisRoute,
        graph: &'a Dag,
    },
    GcmTemporal {
        data: &'a TimeSeriesData,
    },
    /// Anomaly or change attribution over a CPDAG, a PAG or a mixed graph: repeated over the
    /// members of the class, each attributed as a DAG or to its noise blocks.
    GcmClass {
        data: &'a TabularData,
    },
    /// The same over a temporal CPDAG, a temporal PAG or a temporal ADMG, on a series.
    GcmTemporalClass {
        data: &'a TimeSeriesData,
    },
    TemporalCrossWorldClass {
        data: &'a TimeSeriesData,
        class: GraphClass,
    },
    TemporalCrossWorldDag {
        data: &'a TimeSeriesData,
        graph: &'a TemporalDag,
    },
    /// A static structure search over tabular data.
    DiscoverStatic {
        query: &'a DiscoverQuery,
    },
    /// A temporal structure search over series, event, panel or multi-environment data.
    DiscoverTemporal {
        query: &'a DiscoverQuery,
        classification: DataClassification,
    },
    /// Attribution on mechanisms fitted on a supplied or accepted DAG.
    GcmAttributeDag {
        data: &'a TabularData,
        graph: &'a Dag,
    },
    /// Simulation on mechanisms fitted on a supplied or accepted DAG.
    GcmSimulateDag {
        data: &'a TabularData,
        graph: &'a Dag,
    },
}

/// Query of a path-specific mixed-graph cell already opened by
/// [`Study::route_input_classified`].
#[derive(Clone, Copy)]
pub(crate) enum PathSpecificMixedSource<'a> {
    PathSpecific(&'a PathSpecificEffectQuery),
    /// The natural direct effect, read as the effect along the edges that avoid the mediator.
    Nested(&'a NestedCounterfactualQuery),
    /// A mediation decomposition: the total, natural direct and natural indirect effects,
    /// each identified over the structure and estimated on the same rows.
    Mediation(&'a MediationQuery),
}

/// Static-mediation query already opened by [`Study::route_input_classified`].
#[derive(Clone, Copy)]
pub(crate) enum StaticMediationSource<'a> {
    Mediation(&'a MediationQuery),
    Nested(&'a NestedCounterfactualQuery),
}

impl Study {
    /// Admission plus the extracted route payload.
    ///
    /// # Errors
    ///
    /// The same modality, query, and combination failures as the previous
    /// `ensure_supported_combination` plus `(route, class)` catch-all.
    pub(super) fn route_input(&self) -> Result<RouteInput<'_>, CausalError> {
        self.ensure_supported_combination()?;
        self.route_input_classified()
            .ok_or(CausalError::Unsupported { message: "unsupported data/graph/query combination" })
    }

    /// Payload extraction without a second admission pass.
    ///
    /// A study on the support matrix runs the route cell its coordinate's recipe decides
    /// (`support::route_for_data`); this only opens that cell's payload. `None` when the coordinate
    /// has no route, or when the study's data cannot carry it. One-shot dispatch uses this so a
    /// sealed route is not refused early by compile admission.
    pub(crate) fn route_input_classified(&self) -> Option<RouteInput<'_>> {
        match self.matrix_route() {
            Some(route) => bind_route(self, route.ok()?),
            None => off_matrix_route_input(self),
        }
    }

    /// The payload one-shot dispatch offers its sealers: the study's own route payload, or, for a
    /// graph-posterior study, the payload of the route its atoms run.
    pub(crate) fn one_shot_route_input(&self) -> Option<RouteInput<'_>> {
        if self.graph_posterior.is_some() {
            return self.graph_posterior_atom_route_input();
        }
        self.route_input_classified()
    }

    /// The payload the one-shot sealers read for a graph-posterior study: the route its atoms
    /// run, which is the route of the same coordinate read on an explicit structure of the
    /// placeholder graph's class. The posterior coordinate's own route answers the mixture
    /// over atoms; the sealed operations open each atom's cell on the placeholder graph.
    fn graph_posterior_atom_route_input(&self) -> Option<RouteInput<'_>> {
        let series = matches!(&self.data, DataInput::Temporal(_) | DataInput::Event(_));
        let cell = crate::support::support_cell_named_for_data(
            &self.query,
            self.graph.class().as_str(),
            crate::support::StructureSource::Explicit,
            &self.settings.inference,
            self.settings.refute,
            series,
        )?;
        bind_route(self, crate::support::route_for_data(cell, series).ok()?)
    }

    /// The route cell this study runs when it is on the support matrix: its coordinate's
    /// recipe read on the study's data (`support::route_for_data`). `None` off the matrix.
    pub(crate) fn matrix_route(&self) -> Option<Result<RouteCell, crate::support::RecipeRefusal>> {
        let cell = self.route_coordinate()?;
        let series = matches!(&self.data, DataInput::Temporal(_) | DataInput::Event(_));
        Some(crate::support::route_for_data(cell, series))
    }

    /// The support-matrix coordinate whose recipe (`support::route_for_data`) decides the route this
    /// study runs: its query on the class its structure is read under (a tier background by its
    /// tier rule, every other structure by its own class, before the support cell's collapse of
    /// an ADMG without latent confounding, which runs the mixed route), on a table or a series.
    ///
    /// `None` for a study off the matrix, whose route is not a coordinate's: a graphless design,
    /// a structure search, a fitted-model attribution or simulation, a mechanism or unit change,
    /// and every panel or multi-environment study.
    pub(crate) fn route_coordinate(&self) -> Option<crate::support::SupportCell> {
        let series = match &self.data {
            DataInput::Tabular(_) => false,
            DataInput::Temporal(_) | DataInput::Event(_) => true,
            DataInput::Panel(_) | DataInput::MultiEnv(_) => return None,
        };
        let class = match self.declared.tiered.as_ref().map(|background| background.within_tier) {
            Some(antecedent_graph::WithinTier::CoDetermined) => "CoDetermined",
            Some(antecedent_graph::WithinTier::Unknown) => "Unknown",
            None => self.graph.class().as_str(),
        };
        crate::support::support_cell_named_for_data(
            &self.query,
            class,
            self.structure_source,
            &self.settings.inference,
            self.settings.refute,
            series,
        )
    }
}

/// Open the payload of the cell `support::route_for_data` decided for `study`. Binding decides
/// nothing: `None` only when the study's data or structure cannot carry the cell (a table under
/// a coordinate that reads a series, or the reverse).
#[allow(
    clippy::too_many_lines,
    reason = "one arm per route cell, each opening that cell's payload"
)]
fn bind_route(study: &Study, route: RouteCell) -> Option<RouteInput<'_>> {
    use RouteCell as C;
    macro_rules! query {
        ($variant:ident) => {
            match &study.query {
                CausalQuery::$variant(query) => query,
                _ => return None,
            }
        };
    }
    let graph = study.graph.graph_ref();
    let class = graph.class();
    let table = || match &study.data {
        DataInput::Tabular(data) => Some(data),
        _ => None,
    };
    let rows = || match &study.data {
        DataInput::Temporal(data) | DataInput::Event(data) => Some(data),
        _ => None,
    };
    let mixed = matches!(graph, GraphRef::Admg(_) | GraphRef::TemporalAdmg(_));
    let path_source = || match &study.query {
        CausalQuery::PathSpecific(query) => Some(PathSpecificMixedSource::PathSpecific(query)),
        CausalQuery::NestedCounterfactual(query) => Some(PathSpecificMixedSource::Nested(query)),
        CausalQuery::Mediation(query) => Some(PathSpecificMixedSource::Mediation(query)),
        _ => None,
    };
    Some(match (route, graph) {
        (C::StaticResponseDag, GraphRef::Dag(graph)) => {
            RouteInput::StaticResponseDag { data: table()?, query: query!(Response), graph }
        }
        (C::StaticResponsePag, GraphRef::Pag(pag)) => {
            RouteInput::StaticResponsePag { data: table()?, query: query!(Response), pag }
        }
        (C::StaticResponseCpdag, GraphRef::Cpdag(cpdag)) => {
            RouteInput::StaticResponseCpdag { data: table()?, query: query!(Response), cpdag }
        }
        (C::CodeterminedJoint, GraphRef::Admg(admg)) => {
            RouteInput::CodeterminedJoint { data: table()?, query: query!(Response), admg }
        }
        (C::MixedAdmgResponse, _) if mixed => {
            RouteInput::MixedAdmgResponse { data: table()?, query: query!(Response) }
        }
        (C::StaticAteDag, GraphRef::Dag(graph)) => {
            RouteInput::StaticAteDag { data: table()?, query: query!(AverageEffect), graph }
        }
        (C::StaticAtePag, GraphRef::Pag(pag)) => {
            RouteInput::StaticAtePag { data: table()?, query: query!(AverageEffect), pag }
        }
        (C::StaticAteCpdag, GraphRef::Cpdag(cpdag)) => {
            RouteInput::StaticAteCpdag { data: table()?, query: query!(AverageEffect), cpdag }
        }
        (C::StaticAteMixed, _) if mixed => {
            RouteInput::StaticAteMixed { data: table()?, query: query!(AverageEffect) }
        }
        (C::ConditionalDag, GraphRef::Dag(graph)) => {
            RouteInput::ConditionalDag { data: table()?, query: query!(ConditionalEffect), graph }
        }
        (C::ConditionalCpdag, GraphRef::Cpdag(cpdag)) => {
            RouteInput::ConditionalCpdag { data: table()?, query: query!(ConditionalEffect), cpdag }
        }
        (C::ConditionalPag, GraphRef::Pag(pag)) => {
            RouteInput::ConditionalPag { data: table()?, query: query!(ConditionalEffect), pag }
        }
        (C::ConditionalMixed, _) if mixed => {
            RouteInput::ConditionalMixed { data: table()?, query: query!(ConditionalEffect) }
        }
        (C::DistributionDag, GraphRef::Dag(graph)) => {
            RouteInput::DistributionDag { data: table()?, query: query!(Distribution), graph }
        }
        (C::DistributionMixed, _) => {
            RouteInput::DistributionMixed { data: table()?, query: query!(Distribution) }
        }
        (C::PathSpecificDag, GraphRef::Dag(graph)) => {
            RouteInput::PathSpecificDag { data: table()?, query: query!(PathSpecific), graph }
        }
        (C::PathSpecificMixed, _) if mixed => {
            RouteInput::PathSpecificMixed { data: table()?, source: path_source()? }
        }
        (C::PathSpecificCpdag, GraphRef::Cpdag(_)) => {
            RouteInput::PathSpecificCpdag { data: table()?, source: path_source()? }
        }
        (C::PathSpecificPag, GraphRef::Pag(_)) => {
            RouteInput::PathSpecificPag { data: table()?, source: path_source()? }
        }
        (C::StaticMediationDag, GraphRef::Dag(graph)) => RouteInput::StaticMediationDag {
            data: table()?,
            graph,
            source: match &study.query {
                CausalQuery::Mediation(query) => StaticMediationSource::Mediation(query),
                CausalQuery::NestedCounterfactual(query) => StaticMediationSource::Nested(query),
                _ => return None,
            },
        },
        (C::CounterfactualClass, _) => {
            RouteInput::CounterfactualClass { data: table()?, query: query!(Counterfactual) }
        }
        (C::GcmDag, GraphRef::Dag(graph)) => RouteInput::GcmDag {
            data: table()?,
            route: match &study.query {
                CausalQuery::Counterfactual(_) => AnalysisRoute::Counterfactual,
                CausalQuery::AnomalyAttribution(_) => AnalysisRoute::Anomaly,
                CausalQuery::ChangeAttribution(_) => AnalysisRoute::ChangeAttribution,
                _ => return None,
            },
            graph,
        },
        (C::GcmTemporal, GraphRef::TemporalDag(_)) => RouteInput::GcmTemporal { data: rows()? },
        (C::GcmClass, _) => RouteInput::GcmClass { data: table()? },
        (C::GcmTemporalClass, _) => RouteInput::GcmTemporalClass { data: rows()? },
        (C::TemporalEffectDag, GraphRef::TemporalDag(graph)) => RouteInput::TemporalEffectDag {
            data: rows()?,
            query: query!(TemporalEffect),
            graph,
            classification: series_classification(study),
        },
        (C::TemporalEffectClass, GraphRef::TemporalCpdag(_) | GraphRef::TemporalPag(_)) => {
            RouteInput::TemporalEffectClass {
                data: rows()?,
                query: query!(TemporalEffect),
                classification: series_classification(study),
            }
        }
        (C::TemporalEffectAdmg, GraphRef::TemporalAdmg(graph)) => {
            RouteInput::TemporalEffectAdmg { data: rows()?, query: query!(TemporalEffect), graph }
        }
        (C::TemporalResponseDag, GraphRef::TemporalDag(graph)) => {
            RouteInput::TemporalResponseDag { data: rows()?, query: query!(Response), graph }
        }
        (C::TemporalResponseClass, GraphRef::TemporalCpdag(_) | GraphRef::TemporalPag(_)) => {
            RouteInput::TemporalResponseClass { data: rows()?, query: query!(Response) }
        }
        (C::TemporalResponseAdmg, GraphRef::TemporalAdmg(graph)) => {
            RouteInput::TemporalResponseAdmg { data: rows()?, query: query!(Response), graph }
        }
        (C::TemporalMediationDag, GraphRef::TemporalDag(graph)) => {
            RouteInput::TemporalMediationDag { data: rows()?, query: query!(Mediation), graph }
        }
        (C::TemporalMediationCpdag, GraphRef::TemporalCpdag(_)) => {
            RouteInput::TemporalMediationCpdag { data: rows()?, query: query!(Mediation) }
        }
        (C::TemporalMediationPag, GraphRef::TemporalPag(_)) => {
            RouteInput::TemporalMediationPag { data: rows()?, query: query!(Mediation) }
        }
        (C::TemporalMediationAdmg, GraphRef::TemporalAdmg(_)) => {
            RouteInput::TemporalMediationAdmg { data: rows()?, query: query!(Mediation) }
        }
        (C::TemporalCrossWorldDag, GraphRef::TemporalDag(graph)) => {
            RouteInput::TemporalCrossWorldDag { data: rows()?, graph }
        }
        (C::TemporalCrossWorldClass, GraphRef::TemporalCpdag(_) | GraphRef::TemporalPag(_)) => {
            RouteInput::TemporalCrossWorldClass { data: rows()?, class }
        }
        (C::TransportMixed, _) => {
            RouteInput::TransportMixed { data: table()?, query: query!(Transport), class }
        }
        (C::InterferenceDag, _) => {
            RouteInput::InterferenceDag { data: table()?, query: query!(Interference), class }
        }
        _ => return None,
    })
}

/// The routes of studies off the matrix: graphless designs, structure search, fitted-model
/// attribution and simulation, mechanism and unit change, and the panel and multi-environment
/// temporal routes. None of them is a support-matrix coordinate; each is classified by its query
/// kind and data modality ([`classify_analysis_route`]).
fn off_matrix_route_input(study: &Study) -> Option<RouteInput<'_>> {
    let route = classify_analysis_route(&study.data, &study.query)?;
    let graph = study.graph.graph_ref();
    design_route_input(study, route, graph)
        .or_else(|| fitted_route_input(study, route, graph))
        .or_else(|| modality_route_input(study, route, graph))
        .or_else(|| structure_route_input(study, route, graph))
}

/// Structure-discovery cells and the fitted-model attribution and simulation cells.
fn structure_route_input<'a>(
    study: &'a Study,
    route: AnalysisRoute,
    graph: GraphRef<'a>,
) -> Option<RouteInput<'a>> {
    Some(match (route, graph, &study.query, &study.data) {
        (AnalysisRoute::Discover, _, CausalQuery::Discover(query), DataInput::Tabular(_)) => {
            RouteInput::DiscoverStatic { query }
        }
        (AnalysisRoute::Discover, _, CausalQuery::Discover(query), data) => {
            RouteInput::DiscoverTemporal {
                query,
                classification: match data {
                    DataInput::Event(_) => DataClassification::Event,
                    DataInput::Panel(_) => DataClassification::Panel,
                    DataInput::MultiEnv(_) => DataClassification::MultiEnvironment,
                    DataInput::Tabular(_) | DataInput::Temporal(_) => DataClassification::Temporal,
                },
            }
        }
        (
            AnalysisRoute::Attribute,
            GraphRef::Dag(graph),
            CausalQuery::Attribute(_),
            DataInput::Tabular(data),
        ) => RouteInput::GcmAttributeDag { data, graph },
        (
            AnalysisRoute::Simulate,
            GraphRef::Dag(graph),
            CausalQuery::Simulate(_),
            DataInput::Tabular(data),
        ) => RouteInput::GcmSimulateDag { data, graph },
        _ => return None,
    })
}

/// The panel and multi-environment temporal cells.
fn modality_route_input<'a>(
    study: &'a Study,
    route: AnalysisRoute,
    graph: GraphRef<'a>,
) -> Option<RouteInput<'a>> {
    Some(match (route, graph) {
        (AnalysisRoute::MultiEnvTemporalEffect, GraphRef::TemporalDag(temporal_dag)) => {
            RouteInput::MultiEnvTemporalEffect {
                multi: multi_env(study),
                query: temporal_effect(study),
                graph: temporal_dag,
            }
        }
        (AnalysisRoute::PanelTemporalResponse, GraphRef::TemporalDag(temporal_dag)) => {
            RouteInput::PanelTemporalResponseDag {
                panel: panel(study),
                query: response_query(study),
                graph: temporal_dag,
            }
        }
        (
            AnalysisRoute::PanelTemporalResponse,
            GraphRef::TemporalCpdag(_) | GraphRef::TemporalPag(_),
        ) => RouteInput::PanelTemporalResponseClass {
            panel: panel(study),
            query: response_query(study),
        },
        (
            AnalysisRoute::PanelTemporalEffect,
            GraphRef::TemporalCpdag(_) | GraphRef::TemporalPag(_),
        ) => RouteInput::PanelTemporalEffectClass {
            panel: panel(study),
            query: temporal_effect(study),
        },
        (AnalysisRoute::PanelTemporalEffect, GraphRef::TemporalDag(temporal_dag)) => {
            RouteInput::PanelTemporalEffectDag {
                panel: panel(study),
                query: temporal_effect(study),
                graph: temporal_dag,
            }
        }
        _ => return None,
    })
}

/// The design-based (randomized, quasi-experimental) cells.
fn design_route_input<'a>(
    study: &'a Study,
    route: AnalysisRoute,
    graph: GraphRef<'a>,
) -> Option<RouteInput<'a>> {
    if !matches!(graph, GraphRef::RandomizedTrial) {
        return None;
    }
    Some(match route {
        AnalysisRoute::RandomizedEffect => {
            RouteInput::RandomizedEffect { data: tabular(study), query: randomized_effect(study) }
        }
        AnalysisRoute::PolicyValue => {
            RouteInput::PolicyValue { data: tabular(study), query: policy_value(study) }
        }
        AnalysisRoute::PanelDid => {
            RouteInput::PanelDid { data: tabular(study), query: panel_did(study) }
        }
        AnalysisRoute::SyntheticControl => {
            RouteInput::SyntheticControl { data: tabular(study), query: synthetic_control(study) }
        }
        AnalysisRoute::ContinuousDoseResponse => RouteInput::ContinuousDoseResponse {
            data: tabular(study),
            query: continuous_dose(study),
        },
        AnalysisRoute::LocalPolynomialRatio => RouteInput::LocalPolynomialRatio {
            data: tabular(study),
            query: local_polynomial_ratio(study),
        },
        AnalysisRoute::Survival => {
            RouteInput::Survival { data: tabular(study), query: survival(study) }
        }
        AnalysisRoute::LongitudinalRegime => RouteInput::LongitudinalRegime {
            data: tabular(study),
            query: longitudinal_regime(study),
        },
        AnalysisRoute::HistoryMatch => {
            RouteInput::HistoryMatch { data: tabular(study), query: history_match(study) }
        }
        AnalysisRoute::SequentialContrast => RouteInput::SequentialContrast {
            data: tabular(study),
            query: sequential_contrast(study),
        },
        AnalysisRoute::TemporalDesign => {
            RouteInput::TemporalDesign { data: tabular(study), query: temporal_design(study) }
        }
        AnalysisRoute::IvBounds => {
            RouteInput::IvBounds { data: tabular(study), query: iv_bounds(study) }
        }
        AnalysisRoute::Association => match &study.data {
            DataInput::Tabular(data) => {
                RouteInput::AssociationStatic { data, query: association(study) }
            }
            DataInput::Temporal(data) | DataInput::Event(data) => {
                RouteInput::AssociationTemporal { data, query: association(study) }
            }
            DataInput::Panel(_) | DataInput::MultiEnv(_) => return None,
        },
        _ => return None,
    })
}

/// The mechanism- and unit-change studies and the fitted-model routes on a `TemporalDag`.
fn fitted_route_input<'a>(
    study: &'a Study,
    route: AnalysisRoute,
    graph: GraphRef<'a>,
) -> Option<RouteInput<'a>> {
    Some(match (route, graph, &study.data) {
        (
            AnalysisRoute::MechanismChange | AnalysisRoute::UnitChange,
            GraphRef::Dag(dag),
            DataInput::Tabular(data),
        ) => RouteInput::GcmDag { data, route, graph: dag },
        (
            AnalysisRoute::Attribute
            | AnalysisRoute::UnitChange
            | AnalysisRoute::MechanismChange
            | AnalysisRoute::Simulate,
            GraphRef::TemporalDag(_),
            DataInput::Temporal(data) | DataInput::Event(data),
        ) => RouteInput::GcmTemporal { data },
        _ => return None,
    })
}

fn tabular(study: &Study) -> &TabularData {
    let DataInput::Tabular(data) = &study.data else { unreachable!() };
    data
}

fn series_classification(study: &Study) -> DataClassification {
    match &study.data {
        DataInput::Event(_) => DataClassification::Event,
        _ => DataClassification::Temporal,
    }
}

fn panel(study: &Study) -> &PanelData {
    let DataInput::Panel(data) = &study.data else { unreachable!() };
    data
}

fn multi_env(study: &Study) -> &MultiEnvironmentData {
    let DataInput::MultiEnv(data) = &study.data else { unreachable!() };
    data
}

fn response_query(study: &Study) -> &ResponseQuery {
    let CausalQuery::Response(query) = &study.query else { unreachable!() };
    query
}

fn temporal_effect(study: &Study) -> &TemporalEffectQuery {
    let CausalQuery::TemporalEffect(query) = &study.query else { unreachable!() };
    query
}

fn randomized_effect(study: &Study) -> &RandomizedEffectQuery {
    let CausalQuery::RandomizedEffect(query) = &study.query else { unreachable!() };
    query
}

fn policy_value(study: &Study) -> &PolicyValueQuery {
    let CausalQuery::PolicyValue(query) = &study.query else { unreachable!() };
    query
}

fn panel_did(study: &Study) -> &PanelDidQuery {
    let CausalQuery::PanelDid(query) = &study.query else { unreachable!() };
    query
}

fn synthetic_control(study: &Study) -> &SyntheticControlQuery {
    let CausalQuery::SyntheticControl(query) = &study.query else { unreachable!() };
    query
}

fn continuous_dose(study: &Study) -> &ContinuousDoseResponseQuery {
    let CausalQuery::ContinuousDoseResponse(query) = &study.query else { unreachable!() };
    query
}

fn local_polynomial_ratio(study: &Study) -> &LocalPolynomialRatioQuery {
    let CausalQuery::LocalPolynomialRatio(query) = &study.query else { unreachable!() };
    query
}

fn survival(study: &Study) -> &SurvivalQuery {
    let CausalQuery::Survival(query) = &study.query else { unreachable!() };
    query
}

fn history_match(study: &Study) -> &HistoryMatchQuery {
    let CausalQuery::HistoryMatch(query) = &study.query else { unreachable!() };
    query
}

fn sequential_contrast(study: &Study) -> &SequentialContrastQuery {
    let CausalQuery::SequentialContrast(query) = &study.query else { unreachable!() };
    query
}

fn association(study: &Study) -> &AssociationQuery {
    let CausalQuery::Association(query) = &study.query else { unreachable!() };
    query
}

fn iv_bounds(study: &Study) -> &IvBoundsQuery {
    let CausalQuery::IvBounds(query) = &study.query else { unreachable!() };
    query
}

fn temporal_design(study: &Study) -> &TemporalDesignQuery {
    let CausalQuery::TemporalDesign(query) = &study.query else { unreachable!() };
    query
}

fn longitudinal_regime(study: &Study) -> &LongitudinalRegimeQuery {
    let CausalQuery::LongitudinalRegime(query) = &study.query else { unreachable!() };
    query
}
