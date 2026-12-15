//! Unified `Study` facade.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Builder types.

use std::sync::Arc;

use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalSchema, PopulationRegistry, TemporalEffectQuery,
    VariableId,
};
use antecedent_data::{
    DiscoveryEstimationSplit, EventData, MultiEnvironmentData, NetworkData, PanelData, TableView,
    TabularData, TimeSeriesData,
};
use antecedent_discovery::GraphPosterior;
use antecedent_estimate::{ContinuousResponseOptions, OverlapPolicy};
use antecedent_graph::{
    Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalCpdag, TemporalDag, TemporalPag,
};
use antecedent_validate::CustomEffectValidator;

use crate::accepted::{AcceptedGraph, GraphClass, GraphRef};
use crate::error::CausalError;
use crate::estimator_spec::EstimatorSpec;
use crate::inference::InferenceMode;
use crate::strategy_table::{EstimatorId, IdentifierId};

use super::execute::Study;
use super::latency::{ComputeBudget, LatencyMode};

mod admission;
mod finish;
pub(crate) use finish::construction_keys;
pub use finish::{ClassifiedSupport, SettledRefute, classify_support, settled_for_support};
mod policy_constraints;
mod randomized_adjustment;
mod routes;
mod settings;
mod stub_graph;
mod transport_nuisance;

pub(super) use stub_graph::{discovery_stub_class, discovery_stub_graph, stub_accepted_graph_for};

pub(super) use admission::{
    refuse_unsupported_draw_controls, refuse_unsupported_likelihood,
    refuse_unsupported_predictive_replicates, refuse_unsupported_temporal_instrument,
    refuse_unsupported_temporal_link, refuse_unsupported_white_innovation,
};

pub(crate) use routes::{panel_shared_regularity, refuse_unsupported_panel_route};
pub(super) use routes::{refuse_unsupported_interference, refuse_unsupported_transport};

use settings::{Declarations, ExecutionSettings, ExposureInputs, InferenceSettings};

/// Which refuters to run (static ATE path).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RefuteSuite {
    /// Skip refutation.
    None,
    /// Cheap interactive validators: overlap + E-value only.
    Cheap,
    /// Placebo + random common cause (linear backdoor only).
    PlaceboAndRcc,
    /// Full validation suite (applicable validators only; others `NotApplicable`).
    Full,
}

impl RefuteSuite {
    /// Wire id recorded on the logical plan (`None` when validation is skipped).
    #[must_use]
    pub const fn validation_suite_id(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Cheap => Some("overlap+evalue"),
            Self::PlaceboAndRcc => Some("placebo+rcc"),
            Self::Full => Some("validation.full"),
        }
    }

    /// Label for second-click refute diagnostics (`none` when the suite is skipped).
    #[must_use]
    pub const fn diagnostic_label(self) -> &'static str {
        match self.validation_suite_id() {
            Some(id) => id,
            None => "none",
        }
    }
}

// What each refuter suite states wherever a recipe runs it.

crate::support::statement! {
    operation: RefuteSuite::Cheap,
    states: "The cheap suite runs the interactive refuters of the result's own shape against the \
        published value: overlap and the E-value for an average-effect contrast (the E-value \
        passes only through the confidence limit, so a result without a standard error reports it \
        uninformative); support at the evaluation point and the finite difference of the \
        identified levels for a derivative; support of the published curve and a placebo \
        treatment for a curve; plugin-level overlap for an intervention level; the placebo \
        treatment and subset stability of the functional refuter state for an identified \
        functional or a counterfactual; the mediation-native suite (sequential-ignorability \
        sensitivity, a mediator placebo and subset stability of the components refitted together) \
        for a mediation; normalization and subset stability for a distribution; random-subset \
        refits for an attribution; and the transport-native and interference-native suites. Under \
        Bayesian inference it adds the prior and posterior predictive checks. A refuter of \
        another shape is reported as not applicable, never run against a different estimand, and \
        the verdicts speak to the estimator's behaviour under perturbation of the data it was \
        given, not to identification.",
}

crate::support::statement! {
    operation: RefuteSuite::Full,
    states: "The full suite runs every refuter applicable to the result's shape and reports the \
        others as not applicable: for an average-effect contrast the placebo treatment, dummy \
        outcome, random and unobserved common cause, bootstrap coverage, data subset, \
        drop-covariate graph, linear or partial-linear sensitivity, nonparametric and Riesz \
        sensitivity (binary treatment) and the overlap rule; for a functional, counterfactual, \
        curve, derivative, distribution or attribution the cheap checks plus the placebo outcome, \
        further subsets (a random 80% row subset, or a circular 80% window of a series, of which \
        the full-sample value must be a typical draw) and a whole-procedure bootstrap whose 95% \
        range must contain the published value; for a transported contrast a whole-procedure \
        bootstrap (rows, or circular blocks on one series) whose 95% percentile range must \
        contain the published value, replicates with no trial row, no target row or a single arm \
        failed and not counted; for an interference contrast a re-randomization test that the \
        contrast is unbiased around zero under the sharp null with the outcomes held fixed. Under \
        Bayesian inference it adds prior sensitivity: the prior in force is perturbed (a \
        variance-multiplier grid around a staged or transferred prior, an alpha grid for a \
        prior-bank compose, an isotropic scale grid only when no prior was supplied; the summary \
        records the family) and the prior predictive check simulates from that prior.",
}

/// Trial membership and known probabilities for a supported [`CausalQuery::Transport`] cell.
#[derive(Clone, Debug)]
pub struct TransportTrialSpec {
    /// Source-trial membership (`true` = source experiment row).
    pub trial: VariableId,
    /// P(S=1 | X) on every row, strictly inside (0, 1).
    pub selection_probability: VariableId,
    /// P(A=1 | X, S=1) on trial rows; unread on target rows.
    pub treatment_probability: VariableId,
}

/// Fixed network and realized assignment for a supported [`CausalQuery::Interference`] cell.
#[derive(Clone, Debug)]
pub struct InterferenceSpec {
    /// Unit table plus incoming exposure edges.
    pub network: NetworkData,
    /// Realized binary assignment in unit-row order.
    pub assignment: Arc<[bool]>,
}

impl InterferenceSpec {
    /// The same fixed network and realized assignment over `units`.
    ///
    /// The network's edges and the assignment are the design; the unit table is
    /// the data. A study binds its network to the unit table it executes, so a
    /// refresh or an estimate click on new outcomes executes on those outcomes
    /// and its data snapshot names them.
    ///
    /// # Errors
    ///
    /// The edges or the assignment do not fit `units`, or `units` and the declared unit table
    /// carry different unit keys. A unit table without a key inherits the declared one, so the
    /// identity survives every later replacement.
    pub(crate) fn bound_to(&self, units: &TabularData) -> Result<Self, CausalError> {
        let declared = self.network.units().unit_key();
        if let (Some(declared), Some(supplied)) = (declared, units.unit_key())
            && declared != supplied
        {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "{}: the replacement unit table belongs to other units than the declared \
                 network (other labels, or the same labels on other rows); the edges and the \
                 assignment describe the declared units",
                antecedent_core::reason_details::interference_design::UNITS_CHANGED
            ));
        }
        if self.network.units().storage().content_digest() == units.storage().content_digest() {
            return Ok(self.clone());
        }
        if self.assignment.len() != units.row_count() {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "{}: interference network, assignment, and unit table row counts must match",
                antecedent_core::reason_details::interference_design::ROW_COUNTS_MISMATCH
            ));
        }
        let units = match (declared, units.unit_key()) {
            (Some(declared), None) => units.clone().with_unit_key(declared.clone())?,
            _ => units.clone(),
        };
        Ok(Self {
            network: NetworkData::try_new(units, self.network.edges().to_vec())?,
            assignment: Arc::clone(&self.assignment),
        })
    }
}

#[derive(Clone)]
pub(crate) enum DataInput {
    Tabular(TabularData),
    Temporal(TimeSeriesData),
    /// Event data aligned onto a regular duration grid (stored as series).
    Event(TimeSeriesData),
    /// Multi-environment series.
    MultiEnv(MultiEnvironmentData),
    /// Multi-unit panel (stacked cluster-HAC estimate).
    Panel(PanelData),
}

impl std::fmt::Debug for DataInput {
    /// Shape only: a derived impl would print every column value.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, unit, count) = match self {
            Self::Tabular(data) => ("Tabular", "rows", data.row_count()),
            Self::Temporal(data) => ("Temporal", "rows", data.row_count()),
            Self::Event(data) => ("Event", "rows", data.row_count()),
            Self::MultiEnv(data) => ("MultiEnv", "environments", data.env_count()),
            Self::Panel(data) => ("Panel", "rows", data.total_rows()),
        };
        f.debug_struct(kind).field(unit, &count).finish_non_exhaustive()
    }
}

/// Running-variable configuration for the `rd.sharp` estimator; required when `rd.sharp` is
/// selected as the estimator (see [`StudyBuilder::rd_config`]).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RdConfig {
    /// Running (assignment) variable.
    pub running_variable: VariableId,
    /// Discontinuity cutoff.
    pub cutoff: f64,
    /// Symmetric bandwidth around the cutoff (`|R − cutoff| ≤ bandwidth` is retained).
    pub bandwidth: f64,
    /// Analytic SE kind for the jump coefficient. `Hc1` (default) and `Hc0`/`Hc2`/`Hc3`
    /// use the heteroskedasticity-robust residual sandwich; `Homoskedastic` is an
    /// explicit opt-in that assumes a constant outcome variance inside the window.
    /// Label-based kinds are refused at execute.
    pub se_kind: antecedent_estimate::AnalyticSeKind,
}

impl RdConfig {
    /// Construct an RD design configuration (HC1 analytic SE).
    #[must_use]
    pub const fn new(running_variable: VariableId, cutoff: f64, bandwidth: f64) -> Self {
        Self {
            running_variable,
            cutoff,
            bandwidth,
            se_kind: antecedent_estimate::AnalyticSeKind::Hc1,
        }
    }

    /// Select the analytic SE kind (e.g. [`antecedent_estimate::AnalyticSeKind::Homoskedastic`]
    /// to opt into the classical constant-variance formula).
    #[must_use]
    pub const fn with_se_kind(mut self, se_kind: antecedent_estimate::AnalyticSeKind) -> Self {
        self.se_kind = se_kind;
        self
    }
}

/// Marker: the study structure came from [`StudyBuilder::graph`].
#[derive(Clone, Copy, Debug)]
struct CallerGraph;

/// A setting named on both the builder and a configured estimator: the same conflict for
/// every setting, carrying the setting as the diagnosed subject.
pub(super) fn estimator_setting_conflict(what: &'static str) -> CausalError {
    const DETAIL: &str = "set on both the builder and the configured estimator; set it \
                          in one place (prefer the estimator)";
    CausalError::Conflict { what, detail: DETAIL }.diagnosed(antecedent_estimate::RefusalFields {
        stage: Some("study_build".to_string()),
        subject: Some(what.to_string()),
        reason: Some("set_on_builder_and_configured_estimator".to_string()),
        remedy: Some("set it in one place, preferably on the configured estimator".to_string()),
        ..antecedent_estimate::RefusalFields::default()
    })
}

/// A caller graph and a tier background both describe the study structure.
pub(super) fn tiered_graph_conflict() -> CausalError {
    CausalError::Conflict {
        what: "graph",
        detail: "both .graph(..) and .tiered_background(..) were set; the tier background \
                 materializes its own closure ADMG / PAG, so supply exactly one structure input",
    }
}

/// Borrow the schema backing `data`, regardless of modality.
pub(super) fn data_schema(data: &DataInput) -> &CausalSchema {
    match data {
        DataInput::Tabular(d) => d.schema(),
        DataInput::Temporal(d) | DataInput::Event(d) => d.schema(),
        DataInput::MultiEnv(d) => d.schema(),
        DataInput::Panel(d) => d.schema(),
    }
}

/// Node count of `graph`, for classes where a node is one variable.
///
/// `None` for the temporal classes: their nodes are (variable, lag) pairs, so
/// `node_count()` is a multiple of the variable count rather than equal to it, and
/// there is no accessor here that recovers the lag depth honestly. Static classes
/// (`Dag`, `Admg`, `Cpdag`, `Pag`) are positional — node `i` *is* variable `i` — so
/// their node count is directly comparable to a schema's variable count.
fn static_node_count(graph: &AcceptedGraph) -> Option<usize> {
    match graph.graph_ref() {
        GraphRef::Dag(g) => Some(g.node_count()),
        GraphRef::Admg(g) => Some(g.node_count()),
        GraphRef::Cpdag(g) => Some(g.node_count()),
        GraphRef::Pag(g) => Some(g.node_count()),
        GraphRef::TemporalDag(_)
        | GraphRef::TemporalCpdag(_)
        | GraphRef::TemporalPag(_)
        | GraphRef::TemporalAdmg(_)
        | GraphRef::RandomizedTrial => None,
    }
}

/// Refuse a `graph` whose node indices cannot possibly describe `schema`.
///
/// Static graph nodes are positional (`DenseNodeId(i)` is `VariableId(i)`) with no
/// stored record of which schema those indices meant — a structure built against one
/// schema is silently meaningless against another with the same shape. Two
/// independent checks guard against that:
///
/// - **Shape** (always, static classes only): the graph's node count must equal the
///   number of variables in `schema`. Temporal classes are exempt (see
///   [`static_node_count`]).
/// - **Names** (only when the graph was bound via [`AcceptedGraph::with_schema`]):
///   the bound variable names must match `schema`'s names, in order. This check
///   applies to every class, temporal included, because the bound name list is
///   variable-level, not node-level — comparing it needs no lag arithmetic.
///
/// # Errors
///
/// [`CausalError::SchemaMismatch`] on either disagreement.
pub(super) fn validate_schema_binding(
    graph: &AcceptedGraph,
    schema: &CausalSchema,
) -> Result<(), CausalError> {
    if let Some(node_count) = static_node_count(graph) {
        let n_vars = schema.len();
        if node_count != n_vars {
            return Err(CausalError::SchemaMismatch {
                detail: format!(
                    "graph has {node_count} nodes but data has {n_vars} variables; the \
                     structure does not describe this table"
                ),
            });
        }
    }

    if let Some(names) = graph.variable_names() {
        let data_vars = schema.variables();
        if names.len() != data_vars.len() {
            return Err(CausalError::SchemaMismatch {
                detail: format!(
                    "graph is bound to {} variables but data has {} variables; the structure \
                     does not describe this table",
                    names.len(),
                    data_vars.len()
                ),
            });
        }
        for (i, (bound_name, var)) in names.iter().zip(data_vars.iter()).enumerate() {
            if bound_name.as_ref() != var.name.as_ref() {
                return Err(CausalError::SchemaMismatch {
                    detail: format!(
                        "graph is bound to variable {i} `{bound_name}` but data has `{}` at \
                         that position; the structure was built against a different schema",
                        var.name
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Builder for static or temporal analysis.
#[derive(Clone, Debug)]
pub struct StudyBuilder {
    data_diagnostics: Option<crate::DataDiagnostics>,
    data: DataInput,
    graph: Option<AcceptedGraph>,
    /// Alternative to [`Self::graph`]: a posterior over structures rather than one
    /// accepted structure. Mutually exclusive with `graph` (checked at [`Self::build`]).
    graph_posterior: Option<GraphPosterior>,
    query: Option<CausalQuery>,
    /// Deferred typed refusal from the most recent discovery declaration.
    discovery_query_error: Option<antecedent_core::QueryError>,
    /// A requested bootstrap interval, set by [`Self::bootstrap_interval`].
    bootstrap_interval: Option<antecedent_estimate::IntervalRequest>,
    /// Set when [`Self::graph`] is called. A caller graph and a tier background
    /// are two sources of truth for one structure; build refuses the pair.
    caller_graph: Option<CallerGraph>,
    /// Structure, procedure and population declarations.
    declared: Declarations,
    /// A declared weighted target population, resolved against the table at build.
    weighted_target: Option<super::weighted_target::WeightedTargetDeclaration>,
    /// A declared outcome-nuisance prior whose discount is selected from the table at build.
    outcome_prior_selection: Option<super::alpha_selection::OutcomePriorSelection>,
    /// Transport trial and interference network inputs.
    exposure: ExposureInputs,
    /// Inference mode, validation suite and bootstrap budget.
    settings: InferenceSettings,
    /// Latency tier, compute budget and progressive result sink.
    execution: ExecutionSettings,
    /// Executable search of a structure-discovery query.
    discovery: Option<Arc<super::structure_route::DiscoverySpec>>,
    /// Mechanism fit of an attribution or simulation query.
    mechanisms: Option<Arc<super::structure_route::MechanismProgram>>,
    /// Lineage of the fitted mechanisms of a model-conditional study.
    mechanism_lineage: Option<Arc<antecedent_contract::mechanism_revision::MechanismLineage>>,
    mechanism_structure: Option<Arc<Vec<super::execute::LiveMechanismStructure>>>,
    /// Provenance of a graph posterior accepted from a compiled structure search.
    posterior_provenance: Option<Arc<crate::accepted::StructureProvenance>>,
    /// Bayesian declarations, kept so that either order with [`Self::inference`] applies them.
    bayesian_declarations: BayesianDeclarations,
    /// Whether [`Self::refute`] and [`Self::bootstrap_replicates`] were called, apart from any
    /// compute budget, so that replacing the budget retracts only what the budget declared.
    refute_declared: bool,
    bootstrap_declared: bool,
    /// The unit identifiers of the table's rows, set by [`Self::unit_key`].
    unit_key: Option<super::execute::UnitKey>,
    /// The table the rows were taken from, set by [`Self::row_provenance`].
    row_provenance: Option<super::execute::RowProvenance>,
}

/// Declarations about the Bayesian inference, made before or after the inference they configure.
#[derive(Clone, Debug, Default)]
struct BayesianDeclarations {
    white_innovation:
        Option<antecedent_estimate::white_innovation_posterior::InnovationWhitenessGate>,
    predictive_replicates: Option<crate::inference::PredictiveReplicateBounds>,
    design_model: Option<crate::DesignPosteriorModel>,
}

impl BayesianDeclarations {
    /// Declare on `config` what it does not declare itself: a configuration carrying its own
    /// value was declared after the builder method and keeps it.
    fn fill(&self, config: &mut crate::BayesianConfig) {
        if config.white_innovation.is_none() {
            config.white_innovation = self.white_innovation;
        }
        if config.predictive_replicates.is_none() {
            config.predictive_replicates = self.predictive_replicates;
        }
        if config.design_model.is_none() {
            config.design_model.clone_from(&self.design_model);
        }
    }
}

// The refusal removes a wrong label, not a capability: the estimator stays
// available under the inference mode it implements, and the message names
// both ways forward.
macro_rules! frequentist {
    ($name:literal) => {
        Err(CausalError::Unsupported {
            message: concat!(
                "reason",
                "=estimator_inference_mismatch: estimator ",
                $name,
                " is Frequentist, so it does not run under inference=Bayesian (it would \
                 report a sampling interval under a Bayesian label). Omit estimator= to use \
                 the Bayesian estimator, or use inference=Frequentist to run ",
                $name
            ),
        })
    };
}

/// Whether an omitted replicate count is a real resampling budget for this route.
///
/// Static response surfaces carry analytic or influence-function uncertainty,
/// Bayesian responses carry posterior intervals, and counterfactual unit
/// effects have no sampling uncertainty. Reporting [`StudyBuilder::OMITTED_BOOTSTRAP`]
/// replicates there would describe a budget that never runs, so the omitted
/// count is zero. An explicit count is never rewritten here.
/// Refuse an estimator that does not implement the requested inference mode.
///
/// Bayesian-only estimators never run under Frequentist inference, and the
/// Frequentist-only estimators below never run under Bayesian inference. The
/// remaining identifier-native estimators (`functional.*`, `mediation.linear`,
/// `gcm.fit`, the temporal and derivative estimators) apply the requested
/// mode at execution, and the query-specific pairings are checked where the
/// query's expected estimator is resolved. Without this refusal a Frequentist
/// estimator would run under a Bayesian request and be bound to the Bayesian
/// support coordinate and inference binding.
pub(super) fn refuse_estimator_inference_mismatch(
    query: &CausalQuery,
    estimator: EstimatorId,
    inference: &InferenceMode,
) -> Result<(), CausalError> {
    const _: () = assert!(
        crate::error::is_runtime_refusal_code("estimator_inference_mismatch"),
        "`estimator_inference_mismatch` is not a runtime_refusal code"
    );
    match inference {
        InferenceMode::Frequentist => refuse_bayesian_estimator_under_frequentist(estimator),
        InferenceMode::Bayesian(_) => refuse_frequentist_estimator_under_bayesian(query, estimator),
    }
}

/// Refuses a Bayesian-only estimator selected under Frequentist inference.
///
/// Which estimators are Bayesian-only is their declared target
/// ([`crate::strategy_table::EstimatorTarget::inference`]).
fn refuse_bayesian_estimator_under_frequentist(estimator: EstimatorId) -> Result<(), CausalError> {
    if estimator.target().inference == crate::strategy_table::InferenceTarget::Bayesian {
        return Err(crate::strategy_table::inference_mismatch(estimator, false).into());
    }
    Ok(())
}

/// Refuses a Frequentist-only estimator selected under Bayesian inference.
fn refuse_frequentist_estimator_under_bayesian(
    query: &CausalQuery,
    estimator: EstimatorId,
) -> Result<(), CausalError> {
    let average = matches!(query, CausalQuery::AverageEffect(_));
    match estimator {
        EstimatorId::LinearAdjustmentAte if average => {
            frequentist!("linear.adjustment.ate")
        }
        // Propensity draws are ancillary for the weighting effect, so a Bayesian
        // weighting estimator has no posterior to report: the typed boundary names
        // the missing outcome law and the posteriors that answer the same effect.
        EstimatorId::PropensityWeighting if average => Err(CausalError::Estimate(
            antecedent_estimate::penalized_propensity_posterior::weighting_effect_posterior_refusal(
            ),
        )),
        // A matching rule has no likelihood, so the mismatch is the typed boundary of a
        // matching posterior (premise and next attempt), not a mislabelled interval.
        EstimatorId::PropensityMatching | EstimatorId::DistanceMatching if average => {
            Err(super::matching_posterior_refusal::matching_posterior_refusal(
                super::matching_posterior_refusal::MatchingSetting::Static,
            ))
        }
        EstimatorId::PeriodHistoryMatching => {
            Err(super::matching_posterior_refusal::matching_posterior_refusal(
                super::matching_posterior_refusal::MatchingSetting::WithinPeriodHistory,
            ))
        }
        EstimatorId::PropensityStratification if average => {
            frequentist!("propensity.stratification")
        }
        EstimatorId::Aipw if average => frequentist!("aipw"),
        EstimatorId::RandomizedQuantile if average => frequentist!("randomized.quantile"),
        EstimatorId::Dml if average => frequentist!("dml"),
        EstimatorId::DrLearner if average => frequentist!("dr.learner"),
        EstimatorId::CausalForest if average => frequentist!("causal.forest"),
        EstimatorId::GlmAdjustment if average => frequentist!("glm.adjustment"),
        EstimatorId::FrontDoorTwoStage if average => {
            frequentist!("frontdoor.linear_two_stage")
        }
        EstimatorId::FrontDoorFunctional if average => frequentist!("frontdoor.functional"),
        EstimatorId::IvWald if average => frequentist!("iv.wald"),
        EstimatorId::Iv2Sls if average => frequentist!("iv.2sls"),
        EstimatorId::RdSharp if average => frequentist!("rd.sharp"),
        EstimatorId::ConditionalLinearAdjustment => {
            frequentist!("conditional.linear.adjustment")
        }
        EstimatorId::CellAipw => frequentist!("cell.aipw"),
        EstimatorId::TemporalGlmLinkContrast => frequentist!("temporal.glm_link_contrast"),
        EstimatorId::IvBoundsSharp => frequentist!("iv_bounds.balke_pearl"),
        EstimatorId::TemporalDesignExcursion => frequentist!("temporal_design.excursion"),
        EstimatorId::TemporalRegimeSurvival => frequentist!("temporal_design.regime_survival"),
        EstimatorId::TemporalLaggedInstrument => frequentist!("temporal.lagged_instrument"),
        EstimatorId::RandomizedSurvivalProductLimit => {
            frequentist!("randomized.survival_product_limit")
        }
        EstimatorId::ContinuousDoseKernel => {
            frequentist!("policy.triangular_kernel_inverse_density")
        }
        EstimatorId::TransportTrialIpw => frequentist!("transport.trial_ipw"),
        EstimatorId::InterferenceHtHajek => frequentist!("interference.ht_hajek"),
        EstimatorId::InterferenceClusterNeyman => {
            frequentist!("interference.cluster_neyman")
        }
        EstimatorId::InterferenceSaturationExact => {
            frequentist!("interference.saturation_exact")
        }
        EstimatorId::InterferenceObservationalIpw => {
            frequentist!("interference.observational_ipw")
        }
        EstimatorId::RandomizedHt
        | EstimatorId::RandomizedNeyman
        | EstimatorId::RandomizedSwitchbackHt
            if matches!(query, CausalQuery::RandomizedEffect(_)) =>
        {
            frequentist!("the design-based randomized estimator")
        }
        _ => Ok(()),
    }
}

pub(super) fn omitted_bootstrap_resamples(query: &CausalQuery, inference: &InferenceMode) -> bool {
    match query {
        CausalQuery::Response(q) => {
            q.is_temporal() && matches!(inference, InferenceMode::Frequentist)
        }
        // A Frequentist counterfactual or attribution interval is a whole-procedure
        // mechanism-refit bootstrap that runs only when a replicate count is requested.
        CausalQuery::Counterfactual(_)
        | CausalQuery::NestedCounterfactual(_)
        | CausalQuery::AnomalyAttribution(_)
        | CausalQuery::ChangeAttribution(_) => false,
        CausalQuery::Attribute(_) | CausalQuery::Simulate(_) => {
            !super::execute::attribute_bootstrap_supported(query)
        }
        _ => true,
    }
}

/// Whether an executor can estimate `query` in its declared target population.
///
/// The one owner of which query kinds take a population other than
/// [`antecedent_core::TargetPopulation::AllObserved`] at build time: only an
/// [`CausalQuery::AverageEffect`], whose estimators then accept or refuse the
/// specific target (ATT/ATC, predicate, custom distribution) themselves. Every
/// other population-scoped kind (temporal effects, mediation, interventional
/// distributions, path-specific effects, responses and derivatives, conditional
/// effects) has no estimator for another target, so a declared population is
/// refused here rather than dropped by a route that ignores it. A row-weight
/// target is produced by a retarget of frozen scores, never estimated from a
/// build.
pub(super) fn population_estimable(query: &CausalQuery) -> bool {
    match query.target_population() {
        None | Some(antecedent_core::TargetPopulation::AllObserved) => true,
        Some(_) => matches!(query, CausalQuery::AverageEffect(_)),
    }
}

/// Whether the executors for `query` run caller custom validators.
///
/// A custom validator refutes one scalar average effect. Function-valued
/// responses, distributions, path-specific and mediation contrasts,
/// counterfactual unit effects, and attribution have no such refutation
/// problem, panel class completions are mixed without a per-completion scalar
/// refuter, and a Bayesian graph-posterior response level is not refuted.
/// Supplying validators there is refused rather than skipped.
pub(super) fn custom_validators_apply(
    query: &CausalQuery,
    data: &DataInput,
    class: GraphClass,
    graph_posterior: bool,
    inference: &InferenceMode,
) -> bool {
    match query {
        CausalQuery::AverageEffect(_) | CausalQuery::ConditionalEffect(_) => true,
        CausalQuery::TemporalEffect(_) => {
            !(matches!(data, DataInput::Panel(_)) && class.is_incomplete_temporal())
        }
        CausalQuery::Response(q) => {
            !q.is_temporal()
                && matches!(class, GraphClass::Dag | GraphClass::Admg)
                && matches!(
                    q.functional,
                    antecedent_core::ResponseFunctional::InterventionResponse { .. }
                )
                && !(graph_posterior && matches!(inference, InferenceMode::Bayesian(_)))
        }
        _ => false,
    }
}

impl StudyBuilder {
    /// Replicate count used when the caller omits [`Self::bootstrap_replicates`]
    /// on a route that resamples. Language bindings read this value instead of
    /// keeping their own copy.
    ///
    /// The omitted tier *is* the Standard tier, so this is the Standard tier's
    /// replicate count by construction rather than a second copy of `199`.
    pub const OMITTED_BOOTSTRAP: u32 = super::latency::STANDARD_BOOTSTRAP;
    /// Validation suite used when the caller omits [`Self::refute`]. A cell
    /// that does not support this suite is downgraded at build.
    pub const OMITTED_REFUTE: RefuteSuite = RefuteSuite::PlaceboAndRcc;

    fn from_data(data: DataInput) -> Self {
        Self {
            data,
            graph: None,
            graph_posterior: None,
            query: None,
            discovery_query_error: None,
            bootstrap_interval: None,
            caller_graph: None,
            declared: Declarations::default(),
            weighted_target: None,
            outcome_prior_selection: None,
            exposure: ExposureInputs::default(),
            settings: InferenceSettings::omitted(Self::OMITTED_REFUTE, Self::OMITTED_BOOTSTRAP),
            execution: ExecutionSettings::default(),
            discovery: None,
            mechanisms: None,
            mechanism_lineage: None,
            mechanism_structure: None,
            posterior_provenance: None,
            bayesian_declarations: BayesianDeclarations::default(),
            refute_declared: false,
            bootstrap_declared: false,
            data_diagnostics: Some(crate::DataDiagnostics::default()),
            unit_key: None,
            row_provenance: None,
        }
    }

    /// Search for causal structure over `variables` with `spec`.
    ///
    /// Sets the study's query to the [`CausalQuery::Discover`] query `spec`
    /// states and retains the executable search. A discovery study takes no
    /// graph: the discovered structure (a DAG, a CPDAG or PAG that stays a
    /// class, a temporal class, one class per regime, or a structure
    /// posterior) is the answer. It reaches a downstream study only through
    /// [`crate::accept_discovered`].
    #[must_use]
    pub fn discovery(
        mut self,
        spec: super::structure_route::DiscoverySpec,
        variables: impl Into<Arc<[VariableId]>>,
    ) -> Self {
        match spec.query(variables) {
            Ok(query) => {
                self.query = Some(CausalQuery::Discover(query));
                self.discovery_query_error = None;
            }
            Err(error) => {
                self.query = None;
                self.discovery_query_error = Some(error);
            }
        }
        self.discovery = Some(Arc::new(spec));
        self
    }

    /// Fit the mechanisms of a [`CausalQuery::Attribute`] or
    /// [`CausalQuery::Simulate`] query with `program`. Without one the route
    /// fits the standard registry by best held-out score.
    #[must_use]
    pub fn mechanisms(mut self, program: super::structure_route::MechanismProgram) -> Self {
        self.mechanisms = Some(Arc::new(program));
        self
    }

    /// Declare the lineage of the fitted mechanisms this study rests on.
    ///
    /// The lineage identity enters the study's retention identity only when the study is
    /// identified conditional on fitted mechanisms, that is, when a mechanism program is also
    /// supplied with [`Self::mechanisms`]. A study identified from the graph alone has no
    /// mechanism program, so it keeps the identity it had and a revision never moves it.
    #[must_use]
    pub fn mechanism_lineage(
        mut self,
        lineage: antecedent_contract::mechanism_revision::MechanismLineage,
    ) -> Self {
        self.mechanism_lineage = Some(Arc::new(lineage));
        self
    }

    /// Declare the structure of the live mechanisms of a session the study rests on. The study
    /// is keyed by it only when it is also given a mechanism program, and is refused when the
    /// structure does not agree with the study's own graph.
    pub(crate) fn mechanism_structure(
        mut self,
        structure: Vec<super::execute::LiveMechanismStructure>,
    ) -> Self {
        self.mechanism_structure = Some(Arc::new(structure));
        self
    }

    /// Supply a structure posterior accepted from a compiled discovery as the
    /// study's graph posterior.
    ///
    /// Behaves as [`Self::graph_posterior`] with the posterior's atoms and
    /// weights, and the study's contract and program identity carry the
    /// search's [`crate::StructureProvenance`]. The identification digest does
    /// not: the same posterior supplied by hand identifies the same way.
    #[must_use]
    pub fn accepted_graph_posterior(
        mut self,
        accepted: super::structure_route::AcceptedPosterior,
    ) -> Self {
        let (posterior, provenance) = accepted.into_parts();
        self.graph_posterior = Some(posterior);
        self.posterior_provenance = Some(provenance);
        self
    }

    /// Declare the unit identifiers the table's rows observe, in a named identifier space.
    ///
    /// Separately estimated outcomes of different tables are judged for shared evidence by the
    /// units they share when both studies declare a key in the same space; the key never
    /// enters identification or estimation. It is checked against the table at build.
    #[must_use]
    pub fn unit_key(mut self, key: super::execute::UnitKey) -> Self {
        self.unit_key = Some(key);
        self
    }

    /// Declare the table the study's rows were taken from: its rows are then the same
    /// observations as the rows of any other study of that table. The provenance is carried
    /// beside the table, never in it: a column projection of a table keeps that table's
    /// provenance (`RowProvenance::of_table` of the source), and `RowProvenance::select_rows`
    /// returns selected rows with theirs. A study without a declaration is a study of its own
    /// table's rows. Checked against the table at build.
    #[must_use]
    pub fn row_provenance(mut self, provenance: super::execute::RowProvenance) -> Self {
        self.row_provenance = Some(provenance);
        self
    }

    /// Capability report without granting support.
    ///
    /// Missing graph or query is a binding report with no neighbors. Present
    /// coordinates classify through [`Self::inspect`] and do not identify.
    ///
    /// # Errors
    ///
    /// Schema mismatch or canonical-encoding failures after graph and query are
    /// supplied.
    pub fn capability(&self) -> Result<super::OperationReport, CausalError> {
        if self.graph.is_none() && self.graph_posterior.is_none() {
            return Ok(super::OperationReport::binding_missing(
                super::OperationKind::Inspect,
                "graph",
            ));
        }
        if self.query.is_none() {
            return Ok(super::OperationReport::binding_missing(
                super::OperationKind::Inspect,
                "query",
            ));
        }
        Ok(self.clone().inspect()?.capability())
    }

    /// Cheap structural inspection without requiring a supported cell.
    ///
    /// Closed, n/a, and refused coordinates still produce a contract: support
    /// status is recorded and identification stays unavailable. This does not
    /// authorize [`Study::prepare`] or execution — those still go through
    /// [`Self::build`].
    ///
    /// # Errors
    ///
    /// Missing graph / query, schema mismatch, or canonical-encoding failures.
    pub fn inspect(self) -> Result<super::CausalContract, CausalError> {
        self.finish(true)?.inspect()
    }

    /// Identify the query against the structure, reading no rows.
    ///
    /// Build the study over a table with a schema and no observations to identify before
    /// any data exist (the staged identify-then-estimate workflow): identification is a
    /// function of structure and query, so the answer is the one a study over the full table
    /// derives. The study is assembled as [`Self::inspect`] assembles it, so a coordinate the
    /// support matrix closes still identifies (its estimation stays refused at
    /// [`Self::build`]). Returns the point result of a DAG or ADMG, or the envelope over the
    /// completions of a CPDAG, PAG or temporal class.
    ///
    /// # Errors
    ///
    /// Missing graph or query, a schema mismatch, a graph-posterior study, an unsupported
    /// graph-class/query pair, or identification failure.
    pub fn identify_structure(self) -> Result<crate::Identification, CausalError> {
        self.finish(true)?.identify_structure()
    }

    /// Identify with the caller's execution context and temporal materialization limits.
    /// # Errors
    /// The same identification and resource refusals as `identify_structure`.
    pub fn identify_structure_within(
        self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<crate::Identification, CausalError> {
        self.finish(true)?.identify_structure_within(ctx)
    }

    /// Supply the causal structure.
    ///
    /// An [`AcceptedGraph`] is matrix-axis `accepted`. A bare
    /// [`antecedent_graph::Dag`], [`antecedent_graph::Admg`],
    /// [`antecedent_graph::Pag`], [`antecedent_graph::Cpdag`],
    /// [`antecedent_graph::TemporalDag`], [`antecedent_graph::TemporalCpdag`],
    /// [`antecedent_graph::TemporalPag`] or [`antecedent_graph::TemporalAdmg`] is
    /// `explicit`. A bare CPDAG or temporal CPDAG is not put through the conflict-mark
    /// review that [`AcceptedGraph::cpdag`] and [`AcceptedGraph::temporal_cpdag`] apply:
    /// conflict (`x-x`) marks are refused later, when identification enumerates the
    /// completions. Use the fallible constructors first to refuse them at the boundary.
    ///
    /// Mutually exclusive with [`Self::tiered_background`], which materializes
    /// its own structure: setting both, in either order, is refused
    /// ([`CausalError::Conflict`]).
    #[must_use]
    pub fn graph(mut self, structure: impl crate::IntoGraphInput) -> Self {
        let (graph, source) = structure.into_graph_input();
        self.graph = Some(graph);
        self.declared.structure_source = Some(source);
        self.caller_graph = Some(CallerGraph);
        self
    }

    /// Admit a finished compiled discovery as this study's graph.
    ///
    /// Calls [`crate::accept_discovered`] and checks the recorded snapshot
    /// against this builder's table. The table is not copied onto the graph.
    /// A live [`Self::discovery`] search is a different call.
    ///
    /// # Errors
    ///
    /// The refusals of [`crate::accept_discovered`], and a snapshot that is not
    /// this builder's table.
    pub fn admit_finished_discovery(
        self,
        execution: &super::structure_route::CompiledExecution,
        accept_marks: bool,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, CausalError> {
        let accepted = super::structure_route::admit_finished_discovery(
            execution,
            &self.data,
            accept_marks,
            ctx,
        )?;
        Ok(self.graph(accepted))
    }

    /// Declare a tier order over existing ADMG / PAG semantics.
    ///
    /// `CoDetermined` certifies the tier-closure set in `O(p)` as
    /// `generalized.adjustment`. Unknown keeps two canonical sets as an
    /// envelope. Materializes the background as the study graph.
    ///
    /// Mutually exclusive with [`Self::graph`]: the background *is* the study
    /// structure, so a caller graph set before or after it is refused rather
    /// than silently ignored by the tier route.
    ///
    /// # Errors
    ///
    /// Missing tabular schema, invalid tier geometry, or
    /// [`CausalError::Conflict`] when [`Self::graph`] was already called.
    pub fn tiered_background(
        mut self,
        background: antecedent_graph::TieredBackground,
    ) -> Result<Self, CausalError> {
        if self.caller_graph.is_some() {
            return Err(tiered_graph_conflict());
        }
        let schema = match &self.data {
            DataInput::Tabular(data) => data.schema().clone(),
            DataInput::Temporal(data) | DataInput::Event(data) => data.schema().clone(),
            _ => {
                return Err(CausalError::Unsupported {
                    message: "TieredBackground requires tabular or series data",
                });
            }
        };
        let graph = match background.within_tier {
            antecedent_graph::WithinTier::CoDetermined => {
                crate::AcceptedGraph::from(background.to_admg(&schema)?)
            }
            antecedent_graph::WithinTier::Unknown => {
                crate::AcceptedGraph::from(background.to_pag(&schema)?)
            }
        };
        self.graph = Some(graph);
        self.declared.structure_source = Some(crate::support::StructureSource::Explicit);
        self.declared.tiered = Some(background);
        Ok(self)
    }

    /// Supply a posterior over graph structures instead of a single accepted graph.
    ///
    /// The effect is estimated per graph and combined into an envelope; unidentified
    /// posterior mass is retained on the result rather than being renormalised away.
    /// Mutually exclusive with [`StudyBuilder::graph`] — setting both is refused at
    /// [`Self::build`] time ([`CausalError::Conflict`]). Requires
    /// [`crate::inference::InferenceMode::Bayesian`] (checked when the analysis is
    /// compiled, not here): a graph posterior is a mixture over structures, and only
    /// Bayesian inference can combine per-graph effect draws into an envelope.
    #[must_use]
    pub fn graph_posterior(mut self, posterior: GraphPosterior) -> Self {
        self.graph_posterior = Some(posterior);
        self
    }

    /// Supply mass over the members of a graph class.
    ///
    /// Over an incomplete temporal class it weighs the class's completions; a
    /// probability-weighted Bayesian mixture requires it, and without it the result is an
    /// identified set. Together with a [`Self::graph_posterior`] whose atoms are CPDAGs or
    /// PAGs it is the declared conditional measure over the members of every class atom,
    /// which a decision across the posterior's structures reads as member probabilities
    /// (atom weight times conditional mass); a posterior of other atoms refuses it. It is not
    /// a graph posterior and not completion enumeration.
    #[must_use]
    pub fn class_prior(mut self, prior: crate::ClassPrior) -> Self {
        self.declared.class_prior = Some(prior);
        self
    }

    /// Cap `TemporalCpdag` / `TemporalPag` completion search.
    ///
    /// A cap below the true class size cannot confer class-wide point
    /// identification (`full_mass_scope`, `truncated_atoms`).
    #[must_use]
    pub fn max_completions(mut self, n: usize) -> Self {
        self.declared.max_completions = Some(n);
        self
    }

    /// Average-effect query (static). Prefer [`Self::query`] with any [`CausalQuery`]-convertible type.
    #[must_use]
    pub fn average_effect(self, query: AverageEffectQuery) -> Self {
        self.query(query)
    }

    /// Set the causal query. Accepts [`CausalQuery`] or types that convert into it
    /// (e.g. [`AverageEffectQuery`], [`TemporalEffectQuery`]).
    #[must_use]
    pub fn query(mut self, query: impl Into<CausalQuery>) -> Self {
        let q = query.into();
        if self.declared.estimator_spec.is_none()
            && matches!(
                self.declared.estimator,
                Some(EstimatorId::BayesianGcomp | EstimatorId::BayesianBasisGcomp)
            )
        {
            // Only an average effect keeps the Bayesian g-computation
            // placeholder; a conditional effect resolves its own Bayesian
            // default, matching the query-then-inference call order.
            match &q {
                CausalQuery::AverageEffect(_) => {}
                CausalQuery::TemporalEffect(_) => {
                    self.declared.estimator = Some(EstimatorId::TemporalLinearAdjustment);
                }
                _ => {
                    // Remainder cells keep their identifier-native estimators.
                    self.declared.estimator = None;
                }
            }
        }
        self.query = Some(q);
        self.discovery_query_error = None;
        self
    }

    /// Temporal effect query (alias of [`Self::query`]).
    #[must_use]
    pub fn temporal_query(self, query: TemporalEffectQuery) -> Self {
        self.query(query)
    }

    /// Discovery / estimation temporal-gap split.
    #[must_use]
    pub fn split(mut self, split: DiscoveryEstimationSplit) -> Self {
        self.declared.split = Some(split);
        self
    }

    /// Configure refutation suite (static path).
    #[must_use]
    pub fn refute(mut self, suite: RefuteSuite) -> Self {
        self.settings.refute = suite;
        self.settings.refute_explicit = true;
        self.refute_declared = true;
        self
    }

    /// Bootstrap replicates for the primary estimate.
    #[must_use]
    pub fn bootstrap_replicates(mut self, n: u32) -> Self {
        self.settings.bootstrap_replicates = n;
        self.settings.bootstrap_explicit = true;
        self.bootstrap_declared = true;
        self
    }

    /// Replicates of the whole-procedure stability check the `full` refutation suite runs on a
    /// derivative, elasticity or Jacobian (`derivative.bootstrap_stability`). Each replicate
    /// resamples the rows and runs the procedure's point fit once. The count is the check's own,
    /// apart from [`Self::bootstrap_replicates`], which sizes the interval of the estimate.
    /// Defaults to 49; fewer than 2 is refused at [`Self::build`].
    #[must_use]
    pub fn stability_replicates(mut self, n: u32) -> Self {
        self.settings.stability_replicates = n;
        self
    }

    /// Re-randomizations of the `full` suite's sharp-null unbiasedness check of a design-based
    /// interference contrast (`interference.randomization_unbiasedness`), used only where the
    /// design's exposure law is not exact; with exact exposure probabilities the check computes
    /// the re-randomization mean exactly and draws nothing. The count is the check's own, apart
    /// from [`Self::bootstrap_replicates`]. Defaults to 199; fewer than 2 is refused at
    /// [`Self::build`].
    #[must_use]
    pub fn rerandomization_replicates(mut self, n: u32) -> Self {
        self.settings.rerandomization_replicates = n;
        self
    }

    /// Request a bootstrap interval produced by the complete resampling procedure: waves of
    /// replicates that stop once the request's Monte Carlo tolerances on the standard error and
    /// on the interval half-width are met, capped by [`Self::bootstrap_replicates`], which must
    /// be set explicitly as that cap. The result's diagnostics carry the interval, every wave,
    /// the Monte Carlo errors and the stop reason
    /// ([`antecedent_estimate::EstimateDiagnostics::resampling`]).
    ///
    /// The selected estimator must be linear adjustment, propensity weighting, propensity
    /// stratification, AIPW or GLM adjustment; a bare [`EstimatorId`] is built with the study's
    /// settings, a configured estimator takes the request. Anything else is refused at
    /// [`Self::build`] ([`CausalError::Conflict`]). The coverage of the stopping procedure is a
    /// measured property of the request, not asserted: the estimate's calibration key carries
    /// the procedure so a fixed-count calibration never binds to it.
    #[must_use]
    pub fn bootstrap_interval(mut self, request: antecedent_estimate::IntervalRequest) -> Self {
        self.bootstrap_interval = Some(request);
        self
    }

    /// Retain the joint replicates of a temporal response surface, so horizons can be composed
    /// from realizations coupled across them (see
    /// [`crate::analysis::horizon_composition`]).
    ///
    /// Under Frequentist inference the replicates are the joint circular-block bootstrap
    /// replicates of the whole dose-by-horizon surface and need `bootstrap_replicates`; under
    /// Bayesian inference they are the draws of the block-weight posterior over the surface
    /// (one Exp(1) weight per block of consecutive times shared by every horizon), which
    /// replaces the per-horizon conjugate fits, whose draws are independent marginals. The
    /// option changes the contract's inference binding, and a Bayesian run under it is
    /// unsupported.
    #[must_use]
    pub fn retain_joint_horizons(mut self, on: bool) -> Self {
        self.settings.retain_joint_horizons = on;
        self
    }

    /// Replicates of each perturbation the curve refuter runs (a permuted placebo treatment, a
    /// random 80% row subset and, where it applies, an added random common cause). Each replicate
    /// refits the whole curve. The count is the refuter's own, apart from
    /// [`Self::bootstrap_replicates`], which sizes the interval of the estimate. Defaults to the
    /// suite's own count (24 under `cheap`, 48 under `full`).
    #[must_use]
    pub fn curve_refutation_replicates(mut self, n: u32) -> Self {
        self.settings.curve_replicates = n;
        self
    }

    /// Latency tier (`Interactive` / `Standard` / `Report`).
    ///
    /// Maps to known-equivalent bootstrap / refute / draw budgets. Explicit
    /// [`Self::bootstrap_replicates`], [`Self::refute`], and [`Self::compute_budget`]
    /// field overrides always win.
    #[must_use]
    pub fn latency_mode(mut self, mode: LatencyMode) -> Self {
        self.execution.latency_mode = Some(mode);
        self
    }

    /// Field-level compute budget overrides (applied after latency mode mapping).
    ///
    /// [`ComputeBudget::wall_ms`] bounds each estimate or refute call: when it elapses the
    /// call's context is cancelled and the call refuses with a resource error. Bootstrap,
    /// draw, and refute overrides are applied. The caller's own cancellation token is a
    /// separate control and keeps its own error.
    #[must_use]
    pub fn compute_budget(mut self, budget: ComputeBudget) -> Self {
        // The budget replaces the previous one, so the declarations it carried go with it.
        self.settings.bootstrap_explicit = self.bootstrap_declared || budget.bootstrap.is_some();
        self.settings.refute_explicit = self.refute_declared || budget.validators.is_some();
        self.settings.n_draws_explicit = budget.n_draws.is_some();
        self.execution.compute_budget = budget;
        self
    }

    /// Select the identification strategy for the static ATE path.
    ///
    /// Defaults to [`IdentifierId::BackdoorAdjustment`] when unset. Wire strings such as
    /// `"backdoor.adjustment"` parse via `identifier.parse::<IdentifierId>()` (see its
    /// [`std::str::FromStr`] impl). `compile` refuses any identifier/estimator pair outside
    /// the allowlist. Ignored on the temporal path (which always uses
    /// [`IdentifierId::TemporalBackdoorUnfolded`]).
    #[must_use]
    pub fn identifier(mut self, id: IdentifierId) -> Self {
        self.declared.identifier = Some(id);
        self
    }

    /// Bound the Bayesian posterior draws behind the published interval.
    ///
    /// See [`crate::PosteriorDrawControls`]: the draw count must reach the backend's
    /// supported minimum, and the interval is refused when its endpoint Monte Carlo
    /// error is too large. Only a tabular `AverageEffect` on a fixed `Dag` under
    /// Bayesian g-computation enforces them; any other route refuses them at build.
    #[must_use]
    pub fn draw_controls(mut self, controls: crate::PosteriorDrawControls) -> Self {
        self.declared.draw_controls = Some(controls);
        self
    }

    /// Select the estimator for the static ATE path.
    ///
    /// Defaults to [`EstimatorId::LinearAdjustmentAte`] when unset. Wire strings such as
    /// `"linear.adjustment.ate"` parse via `estimator.parse::<EstimatorId>()` (see its
    /// [`std::str::FromStr`] impl). `compile` refuses any identifier/estimator pair outside
    /// the allowlist. Ignored on the temporal path (which always uses
    /// [`EstimatorId::TemporalLinearAdjustment`]).
    ///
    /// Request a coarsened continuous coordinate for cell-AIPW.
    ///
    /// Refused at [`Self::build`]: coarsening D is not a controlled direct
    /// effect at a point (`do(D=d0)`). Point CDE is unsupported.
    #[must_use]
    pub fn continuous_cell(
        mut self,
        variable: antecedent_core::VariableId,
        grid: impl Into<std::sync::Arc<[f64]>>,
    ) -> Self {
        self.declared.continuous_cell = Some((variable, grid.into()));
        self
    }

    /// Accepts either a bare [`EstimatorId`] (study fills bootstrap / overlap defaults, exactly
    /// as before) or a fully caller-configured estimator (e.g.
    /// `LinearAdjustmentAte::new().with_se_kind(..)`), via `impl Into<`[`EstimatorSpec`]`>`.
    /// Combining a configured estimator with an explicit [`Self::bootstrap_replicates`] or
    /// [`Self::overlap_policy`] is refused at [`Self::build`] time
    /// ([`CausalError::Conflict`]) rather than silently picking a winner.
    #[must_use]
    pub fn estimator(mut self, spec: impl Into<EstimatorSpec>) -> Self {
        let spec = spec.into();
        self.declared.estimator = Some(spec.id());
        self.declared.estimator_spec = Some(spec);
        self
    }

    /// Configure numerical and fixed-grid uncertainty options for response queries.
    ///
    /// A simultaneous band requires both `simultaneous_replicates` and an explicit
    /// bandwidth; the estimator refuses an implicit undersmoothing rule.
    #[must_use]
    pub fn response_options(mut self, options: ContinuousResponseOptions) -> Self {
        self.declared.response_options = Some(options);
        self
    }

    /// Explicit numerical options for the observation correction on response curves.
    #[must_use]
    pub fn observation_options(
        mut self,
        options: antecedent_estimate::ObservationEstimatorOptions,
    ) -> Self {
        self.declared.observation_options = options;
        self
    }

    /// Delayed-entry column for marginal right-censoring IPCW.
    #[must_use]
    pub fn observation_delayed_entry(mut self, variable: antecedent_core::VariableId) -> Self {
        self.declared.observation_delayed_entry = Some(variable);
        self
    }

    /// Selection-node targets for [`CausalQuery::Transport`] (empty = Direct formula).
    #[must_use]
    pub fn selection_targets(mut self, targets: impl Into<Arc<[VariableId]>>) -> Self {
        self.exposure.selection_targets = Some(targets.into());
        self
    }

    /// Trial membership and known probabilities for [`CausalQuery::Transport`].
    #[must_use]
    pub fn transport_trial(mut self, spec: TransportTrialSpec) -> Self {
        self.exposure.transport_trial = Some(spec);
        self
    }

    /// Fixed network and realized assignment for [`CausalQuery::Interference`].
    #[must_use]
    pub fn interference(mut self, spec: InterferenceSpec) -> Self {
        self.exposure.interference = Some(spec);
        self
    }

    /// Configure frequentist vs Bayesian inference.
    ///
    /// For static backdoor ATE, [`InferenceMode::Bayesian`] selects estimator
    /// [`EstimatorId::BayesianGcomp`]. Other staged queries keep the identifier-native
    /// estimator (`functional.effect`, `functional.distribution`, `mediation.linear`,
    /// `gcm.fit`, Riesz/point derivatives); Bayesian mode is applied at execute time.
    /// Temporal queries keep [`EstimatorId::TemporalLinearAdjustment`].
    #[must_use]
    pub fn inference(mut self, mode: InferenceMode) -> Self {
        if matches!(mode, InferenceMode::Bayesian(_))
            && self.declared.estimator_spec.is_none()
            && !matches!(self.declared.estimator, Some(EstimatorId::BayesianBasisGcomp))
        {
            match &self.query {
                None | Some(CausalQuery::AverageEffect(_)) => {
                    self.declared.estimator = Some(EstimatorId::BayesianGcomp);
                }
                Some(CausalQuery::TemporalEffect(_)) => {}
                Some(_) => {
                    if matches!(self.declared.estimator, Some(EstimatorId::BayesianGcomp)) {
                        self.declared.estimator = None;
                    }
                }
            }
        }
        if matches!(mode, InferenceMode::Frequentist)
            && self.declared.estimator_spec.is_none()
            && matches!(
                self.declared.estimator,
                Some(EstimatorId::BayesianGcomp | EstimatorId::BayesianBasisGcomp)
            )
        {
            self.declared.estimator = None;
        }
        let mut mode = mode;
        if let InferenceMode::Bayesian(cfg) = &mut mode {
            self.bayesian_declarations.fill(cfg);
        }
        self.settings.inference = mode;
        self
    }

    /// Declare serially independent innovations on the Bayesian inference, set before or after.
    ///
    /// Equivalent to [`crate::BayesianConfig::white_innovation`]; it leaves a frequentist
    /// study unchanged, and a route that does not read the premise refuses it at build.
    #[must_use]
    pub fn bayesian_white_innovation(
        mut self,
        gate: antecedent_estimate::white_innovation_posterior::InnovationWhitenessGate,
    ) -> Self {
        if let InferenceMode::Bayesian(cfg) = &mut self.settings.inference {
            cfg.white_innovation = Some(gate);
        }
        self.bayesian_declarations.white_innovation = Some(gate);
        self
    }

    /// Retain the posterior predictive replicates of the Bayesian fit, bounded by `n_sims`
    /// draws and `max_rows` design rows.
    ///
    /// The study builds one predictive sample law per design row at fit time, admitted
    /// against the Execution memory pool and returned on the result for predictive
    /// assessment ([`crate::StudyResult::predictive_replicates`]). It leaves a frequentist
    /// study unchanged; a route that does not retain them, a zero bound, or a design with
    /// more than `max_rows` rows is refused rather than silently unretained.
    #[must_use]
    pub fn bayesian_predictive_replicates(mut self, n_sims: u32, max_rows: u32) -> Self {
        let bounds = crate::inference::PredictiveReplicateBounds { n_sims, max_rows };
        if let InferenceMode::Bayesian(cfg) = &mut self.settings.inference {
            cfg.predictive_replicates = Some(bounds);
        }
        self.bayesian_declarations.predictive_replicates = Some(bounds);
        self
    }

    /// Declare the likelihood and prior of a randomized-design Bayesian estimator.
    ///
    /// Equivalent to [`crate::BayesianConfig::design_model`]; it leaves a frequentist study
    /// unchanged, and a route that does not read the declaration ignores nothing silently: the
    /// estimators that need it refuse its absence.
    #[must_use]
    pub fn bayesian_design_model(mut self, model: crate::DesignPosteriorModel) -> Self {
        if let InferenceMode::Bayesian(cfg) = &mut self.settings.inference {
            cfg.design_model = Some(model.clone());
        }
        self.bayesian_declarations.design_model = Some(model);
        self
    }

    /// Overlap / positivity policy for propensity and AIPW estimators.
    ///
    /// When unset, those estimators keep their built-in defaults (clip = 0.01, no trim).
    /// Ignored by estimators that require [`OverlapPolicy::ExplicitOverride`] (linear, GLM, IV,
    /// front-door, RD).
    #[must_use]
    pub fn overlap_policy(mut self, policy: OverlapPolicy) -> Self {
        self.declared.overlap_policy = Some(policy);
        self
    }

    /// Bind participant labels to the rows of the data. The binding enters the data-snapshot
    /// identity only when set; it labels rows and changes no estimate.
    #[must_use]
    pub fn participants(mut self, binding: antecedent_io::ParticipantBindingWire) -> Self {
        self.declared.participants = Some(binding);
        self
    }

    /// Declare how missing values are handled.
    ///
    /// Without a declaration, average-effect routes keep their complete-case selection and
    /// report the rows it dropped, while randomized, panel and temporal routes refuse any
    /// missing value. A declaration enters the data-snapshot identity only when a route
    /// would behave differently for it.
    #[must_use]
    pub fn missing(mut self, declaration: antecedent_data::MissingDeclaration) -> Self {
        self.declared.missing = Some(declaration);
        self
    }

    /// Declare how the rows were sampled, once for the whole study.
    ///
    /// Independent subject trajectories refuse a row-level bootstrap, a clustered panel is
    /// resampled and split by whole cluster, and a dependent time series is resampled in
    /// contiguous blocks and split with an embargo. Every estimator of the study that
    /// bootstraps or splits is held to the declared design, and a request the design does not
    /// allow is refused with a typed sampling-design error. The declaration enters the
    /// data-snapshot identity. Without it each estimator takes the design its grouping implies.
    ///
    /// A clustered panel or dependent time series must also be read by the selected estimator,
    /// which is resolved from its id first: matching, instrumental fits and the front-door
    /// functional read neither and are refused (`option_not_applicable`, naming a next attempt),
    /// and double ML, the DR-learner and the causal forest read a clustered panel only through a
    /// declared whole-cluster independence unit (`with_cluster_dml` with the cluster labels).
    #[must_use]
    pub fn sampling_design(mut self, design: antecedent_core::DeclaredSamplingDesign) -> Self {
        self.declared.sampling_design = Some(design);
        self
    }

    /// Declare the cluster labels or the serial kernel that the variance of a score-table
    /// route must read.
    ///
    /// The declaration pairs with [`Self::sampling_design`]: cluster labels (one per row of the
    /// table) go with a clustered panel and a Newey-West lag with a dependent time series, rows
    /// taken in table order as unit-spaced time. Only the joint-cell response reads it, as the
    /// cluster-robust or Newey-West variance of its influence values; any other route refuses it
    /// instead of ignoring it. It enters the data-snapshot identity.
    #[must_use]
    pub fn score_dependence(mut self, dependence: antecedent_estimate::ScoreDependence) -> Self {
        self.declared.score_dependence = Some(dependence);
        self
    }

    /// Bindings for named predicates and custom target-distribution weights.
    #[must_use]
    pub fn population_registry(mut self, registry: PopulationRegistry) -> Self {
        self.declared.population_registry = Some(registry);
        self
    }

    /// Declare the target population as row weights or a kernel over a covariate distance.
    ///
    /// At build the weights are read from the table, pass the overlap gate and are registered
    /// as the study's custom target distribution over the declared covariates, which the query
    /// then names. The study estimates the effect for that population through the estimators
    /// that take a custom target distribution. A query that is not population-scoped, or that
    /// already names a population, refuses the declaration; so does a table that is not
    /// tabular.
    #[must_use]
    pub fn weighted_target(
        mut self,
        declaration: super::weighted_target::WeightedTargetDeclaration,
    ) -> Self {
        self.weighted_target = Some(declaration);
        self
    }

    /// Declare the outcome-nuisance prior of a cross-fitted AIPW or DML estimator as external
    /// sources whose common power-prior discount is selected from the table the study analyses.
    ///
    /// At build the selection runs on that table (see
    /// [`super::alpha_selection::OutcomePriorSelection`]) and the composed prior at the
    /// selected discount becomes the estimator's outcome prior; the selection (criterion,
    /// discount, level and interval semantics) is recorded in the assumptions of the result and
    /// in the prior's identity. A study built on each completed table of an imputation selects
    /// on that table. Requires an `AipwAte` or `DmlAte` estimator declared without a prior, an
    /// average-effect query and a tabular table; anything else is refused at build.
    #[must_use]
    pub fn outcome_prior_selection(
        mut self,
        selection: super::alpha_selection::OutcomePriorSelection,
    ) -> Self {
        self.outcome_prior_selection = Some(selection);
        self
    }

    /// Append custom effect validators ( slow path).
    #[must_use]
    pub fn custom_validators(mut self, validators: Vec<Arc<dyn CustomEffectValidator>>) -> Self {
        self.declared.custom_validators = validators;
        self
    }
    /// Declare the caller's outcome-regression and propensity learners.
    ///
    /// The compiled static average-effect route over a declared DAG fits the configured
    /// `DmlAte`, `AipwAte`, `DrLearner` or `CausalForest` with these factories in place of its
    /// built-in nuisance learners, through the estimator's `fit_with_factories` (see
    /// [`crate::analysis::declared_learners`]). [`Self::build`] refuses the declaration on any
    /// other route, estimator or validation plan. Select the estimator with
    /// [`Self::estimator`] and disable refutation with `refute(RefuteSuite::None)`.
    /// For the Python learner selector `"dml"`, pass
    /// `DmlAte::new().with_score(DmlScore::PartiallyLinear)`.
    #[must_use]
    pub fn learner_factories(
        mut self,
        factories: crate::analysis::declared_learners::LearnerFactories,
    ) -> Self {
        self.declared.learner_factories = Some(factories);
        self
    }

    /// Configure the running variable / cutoff / bandwidth required by the `rd.sharp`
    /// estimator. `compile` refuses `rd.sharp` without this.
    #[must_use]
    pub fn rd_config(mut self, running_variable: VariableId, cutoff: f64, bandwidth: f64) -> Self {
        self.declared.rd = Some(RdConfig::new(running_variable, cutoff, bandwidth));
        self
    }

    /// Full `rd.sharp` design, including the analytic SE kind
    /// ([`RdConfig::with_se_kind`]). Replaces any earlier [`Self::rd_config`].
    #[must_use]
    pub fn rd_design(mut self, config: RdConfig) -> Self {
        self.declared.rd = Some(config);
        self
    }

    /// Stream intermediate stage payloads (identify → point → uncertainty → validate).
    ///
    /// Final [`super::execute::Study::run`] still returns the complete result.
    #[must_use]
    pub fn stage_sink(mut self, sink: Arc<dyn super::stage::StageResultSink>) -> Self {
        self.execution.stage_sink = Some(sink);
        self
    }

    /// Configure automatic fit-free diagnostics; `None` disables collection.
    #[must_use]
    pub fn data_diagnostics(mut self, policy: Option<crate::DataDiagnostics>) -> Self {
        self.data_diagnostics = policy;
        self
    }

    /// Build the analysis object.
    ///
    /// # Errors
    ///
    /// Missing graph / query, Interactive+HMC, [`CausalError::Conflict`] when both
    /// [`Self::graph`] and [`Self::graph_posterior`] were set (or when a configured
    /// [`Self::estimator`] and an explicit [`Self::bootstrap_replicates`] /
    /// [`Self::overlap_policy`] disagree about who owns that setting).
    /// [`CausalError::SchemaMismatch`] when a directly-supplied [`Self::graph`]'s node
    /// count does not match the data's variable count, or — when the graph was bound
    /// via [`AcceptedGraph::with_schema`] — its bound variable names do not match the
    /// data's, in order. Not checked for [`Self::graph_posterior`], which carries a
    /// placeholder graph.
    pub fn build(self) -> Result<Study, CausalError> {
        self.finish(false)
    }

    /// Hand a requested bootstrap interval to the selected estimator. An id-only estimator is
    /// built with the study's settings first, so those settings are then the estimator's own and
    /// the builder-level replicate and overlap settings no longer conflict with it.
    fn apply_bootstrap_interval(&mut self) -> Result<(), CausalError> {
        let Some(request) = self.bootstrap_interval.take() else {
            return Ok(());
        };
        let Some(spec) = self.declared.estimator_spec.take() else {
            return Err(CausalError::Conflict {
                what: "bootstrap_interval",
                detail: "name the estimator that produces the interval (estimator(..)); the \
                         default estimator is chosen from the graph and query at compile time",
            });
        };
        let was_default = !spec.is_configured();
        if was_default && !self.settings.bootstrap_explicit {
            return Err(CausalError::Conflict {
                what: "bootstrap_interval",
                detail: "set bootstrap_replicates(..) explicitly: it is the replicate cap of the \
                         requested interval",
            });
        }
        let defaults = crate::estimator_spec::BuildDefaults {
            bootstrap_replicates: self.settings.bootstrap_replicates,
            overlap_policy: self.declared.overlap_policy,
            population_registry: self.declared.population_registry.as_ref(),
            sampling_design: self.declared.sampling_design,
        };
        self.declared.estimator_spec = Some(spec.with_bootstrap_interval(request, defaults)?);
        if was_default {
            self.settings.bootstrap_explicit = false;
            self.declared.overlap_policy = None;
        }
        Ok(())
    }

    /// Resolve a declared weighted target against the table: gate its overlap, register its
    /// weights as a custom target distribution and point the query at it.
    fn resolve_weighted_target(&mut self) -> Result<(), CausalError> {
        let Some(declaration) = self.weighted_target.take() else {
            return Ok(());
        };
        let DataInput::Tabular(table) = &self.data else {
            return Err(crate::unsupported_reason!(
                "option_not_applicable",
                "a weighted target population is declared over the rows of one table"
            ));
        };
        if matches!(self.query, Some(CausalQuery::Transport(_))) {
            // A trial-to-target transport: the target is the non-participant rows reweighted
            // by the declaration, so the weights are kept for execution and gated against the
            // trial columns here, before anything is estimated.
            let Some(spec) = self.exposure.transport_trial.as_ref() else {
                return Err(crate::unsupported_reason!(
                    "required_option_missing",
                    "a weighted target on a TransportQuery reads the trial columns; declare \
                     transport_trial"
                ));
            };
            let resolved = declaration.resolve_declared_for_transport(
                table,
                spec.trial,
                spec.selection_probability,
            )?;
            let target = declaration.transport_target(&resolved.weights);
            if let Some(CausalQuery::Transport(query)) = self.query.as_mut() {
                // The target enters the query's own identity, wire and digest.
                *query = query
                    .clone()
                    .with_weighted_target(target)
                    .map_err(|error| CausalError::Compile { message: error.to_string() })?;
            }
            self.declared.weighted_transport =
                Some(Arc::new(super::weighted_target::WeightedTransportWeights {
                    weights: Arc::from(resolved.weights),
                    min_ess_fraction: declaration.min_ess_fraction(),
                }));
            self.declared.weighted_target = Some(Arc::new(resolved.report));
            return Ok(());
        }
        let resolved = declaration.resolve_declared(table)?;
        let Some(population) = self.query.as_mut().and_then(CausalQuery::target_population_mut)
        else {
            return Err(crate::unsupported_reason!(
                "population_not_estimable",
                "this query is not scoped to a target population; a weighted target applies to an average effect"
            ));
        };
        if *population != antecedent_core::TargetPopulation::AllObserved {
            return Err(CausalError::Conflict {
                what: "weighted_target",
                detail: "the query already names a target population; declare one",
            });
        }
        let id = resolved.report.distribution();
        let registry =
            self.declared.population_registry.get_or_insert_with(PopulationRegistry::new);
        if registry.distribution(id).is_some() {
            return Err(CausalError::Conflict {
                what: "weighted_target",
                detail: "the weighted target's derived distribution id is already registered; register custom distributions under other ids",
            });
        }
        registry.insert_distribution_with_dependence(
            id,
            resolved.weights,
            declaration.covariates().to_vec(),
        );
        *population = antecedent_core::TargetPopulation::CustomDistribution(id);
        self.declared.weighted_target = Some(Arc::new(resolved.report));
        // An explicitly configured estimator reads the target's weights from its own
        // registry: hand it the one the target was registered in.
        let registry = self.declared.population_registry.clone();
        match self.declared.estimator_spec.as_mut() {
            Some(EstimatorSpec::Aipw(cfg)) => cfg.population_registry.clone_from(&registry),
            Some(EstimatorSpec::PropensityWeighting(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            Some(EstimatorSpec::PropensityStratification(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            Some(EstimatorSpec::LinearAdjustmentAte(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            Some(EstimatorSpec::GlmAdjustment(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            Some(EstimatorSpec::PropensityMatching(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            Some(EstimatorSpec::DistanceMatching(cfg)) => {
                cfg.population_registry.clone_from(&registry);
            }
            _ => {}
        }
        Ok(())
    }

    /// Select the discount of a declared outcome-nuisance prior on the table and hand the
    /// composed prior to the estimator.
    fn resolve_outcome_prior_selection(&mut self) -> Result<(), CausalError> {
        let declared = match self.declared.estimator_spec.as_ref() {
            Some(EstimatorSpec::Aipw(cfg)) => {
                cfg.outcome_prior.as_ref().and_then(|prior| prior.selection.clone())
            }
            Some(EstimatorSpec::Dml(cfg)) => {
                cfg.outcome_prior.as_ref().and_then(|prior| prior.selection.clone())
            }
            _ => None,
        };
        let selection = match (self.outcome_prior_selection.take(), declared) {
            (None, None) => return Ok(()),
            (Some(_), Some(_)) => {
                return Err(CausalError::Conflict {
                    what: "outcome_prior_selection",
                    detail: "the estimator already declares an alpha selection as its prior",
                });
            }
            (Some(selection), None) => selection,
            (None, Some(request)) => {
                super::alpha_selection::OutcomePriorSelection::from_request(&request)?
            }
        };
        let DataInput::Tabular(table) = &self.data else {
            return Err(crate::unsupported_reason!(
                "option_not_applicable",
                "an outcome-prior selection reads the rows of one table"
            ));
        };
        let Some(CausalQuery::AverageEffect(query)) = &self.query else {
            return Err(crate::unsupported_reason!(
                "option_not_applicable",
                "an outcome-prior selection applies to an average effect"
            ));
        };
        let resolved = selection.resolve_for_fit(table, query.outcome)?;
        let refuse = || {
            crate::unsupported_reason!(
                "option_not_applicable",
                "an outcome-prior selection chooses the outcome prior of an AipwAte or DmlAte \
                 estimator declared without one"
            )
        };
        match self.declared.estimator_spec.as_mut() {
            Some(EstimatorSpec::Aipw(cfg)) => {
                if cfg.outcome_prior.as_ref().is_some_and(|prior| prior.selection.is_none()) {
                    return Err(refuse());
                }
                cfg.outcome_prior = Some(resolved.source);
            }
            Some(EstimatorSpec::Dml(cfg)) => {
                if cfg.outcome_prior.as_ref().is_some_and(|prior| prior.selection.is_none()) {
                    return Err(refuse());
                }
                cfg.outcome_prior = Some(resolved.source);
            }
            _ => return Err(refuse()),
        }
        Ok(())
    }

    fn finish(mut self, inspect_only: bool) -> Result<Study, CausalError> {
        if let Some(error) = self.discovery_query_error.take() {
            return Err(CausalError::from(error));
        }
        if let InferenceMode::Bayesian(cfg) = &self.settings.inference
            && let Some(policy) =
                cfg.external_compose.as_ref().and_then(|external| external.conflict_policy)
        {
            policy.validate().map_err(CausalError::from)?;
        }
        self.apply_bootstrap_interval()?;
        self.resolve_weighted_target()?;
        self.resolve_outcome_prior_selection()?;
        if let (Some(CausalQuery::SyntheticControl(query)), InferenceMode::Frequentist) =
            (self.query.as_mut(), &self.settings.inference)
        {
            // A declared serial or clustered design on the single treated unit is honoured by
            // the interval built for it, not ignored.
            query.honor_declared_dependence(self.declared.sampling_design);
        }
        let discovery = self.discovery.take();
        let mechanisms = self.mechanisms.take();
        let mechanism_lineage = self.mechanism_lineage.take();
        let mechanism_structure = self.mechanism_structure.take();
        let posterior_provenance = self.posterior_provenance.take();
        let evidence_rows = super::execute::EvidenceRows::declare(
            self.unit_key.take(),
            self.row_provenance.take(),
            &self.data,
        )?;
        super::declared_learners::apply_fold_assignment(
            &mut self.declared.estimator_spec,
            self.declared.learner_factories.as_ref(),
        )?;
        let mut study = finish::assemble(finish::FinishInput {
            inspect_only,
            data: self.data,
            graph: self.graph,
            graph_posterior: self.graph_posterior,
            query: self.query,
            caller_graph: self.caller_graph.is_some(),
            declared: self.declared,
            exposure: self.exposure,
            settings: self.settings,
            execution: self.execution,
        })?;
        super::declared_learners::admit(&study)?;
        super::binary_policy_constraints::admit(&study)?;
        super::randomized_adjustment::admit(&study)?;
        super::structure_route::attach_specifications(
            &mut study,
            discovery,
            mechanisms,
            inspect_only,
        )?;
        if let Some(lineage) = mechanism_lineage
            && study.config.mechanisms.is_some()
        {
            // Only a study identified conditional on fitted mechanisms rests on the lineage;
            // one identified from the graph alone has no mechanism program and keeps its
            // identity whatever lineage was declared.
            Arc::make_mut(&mut study.config).mechanism_lineage = Some(lineage);
        }
        if let Some(structure) = mechanism_structure
            && study.config.mechanisms.is_some()
        {
            // The mechanisms the session holds are the mechanisms of the graph the study
            // fits: a lineage of other parents is not what this study rests on.
            check_mechanism_structure(&study.graph, &structure)?;
            Arc::make_mut(&mut study.config).mechanism_structure = Some(structure);
        }
        if let Some(provenance) = posterior_provenance
            && study.graph_posterior.is_some()
        {
            Arc::make_mut(&mut study.config).posterior_provenance = Some(provenance);
        }
        Arc::make_mut(&mut study.config).data_diagnostics = self.data_diagnostics;
        if let Some(rows) = evidence_rows {
            Arc::make_mut(&mut study.config).evidence_rows = Some(Arc::new(rows));
        }
        Ok(study)
    }
}

impl Study {
    /// Matrix structure-source axis recorded at [`StudyBuilder::build`].
    #[must_use]
    pub const fn structure_source(&self) -> crate::support::StructureSource {
        self.structure_source
    }

    /// Evidence contract recorded at [`StudyBuilder::build`]: supported, or
    /// not supported. `None` when the query is not on the public
    /// matrix axis.
    ///
    /// A supported status counts only with the unit that earned it: a study classified
    /// supported without a unit reads as [`crate::support::CellStatus::NotSupported`].
    #[must_use]
    pub const fn support_status(&self) -> Option<crate::support::CellStatus> {
        match (self.support_status, &self.support_unit) {
            (Some(crate::support::CellStatus::Supported), None) => {
                Some(crate::support::CellStatus::NotSupported)
            }
            (status, _) => status,
        }
    }

    /// Start a builder over tabular data.
    #[must_use]
    pub fn tabular(data: TabularData) -> StudyBuilder {
        StudyBuilder::from_data(DataInput::Tabular(data))
    }

    /// Start a builder over temporal series data.
    #[must_use]
    pub fn series(data: TimeSeriesData) -> StudyBuilder {
        StudyBuilder::from_data(DataInput::Temporal(data))
    }

    /// Start a builder over multi-environment series (context-aware temporal analysis).
    #[must_use]
    pub fn series_multi(data: MultiEnvironmentData) -> StudyBuilder {
        StudyBuilder::from_data(DataInput::MultiEnv(data))
    }

    /// Start a builder over multi-unit panel data (stacked cluster-HAC estimate).
    #[must_use]
    pub fn panel(data: PanelData) -> StudyBuilder {
        StudyBuilder::from_data(DataInput::Panel(data))
    }

    /// Start a builder over irregular event data, aligned onto a regular duration grid
    /// immediately — eagerly, at the call site, rather than deferred to `build()`.
    /// Integer-lag algorithms then run on the aligned series; raw event indices are never
    /// treated as lags.
    ///
    /// # Errors
    ///
    /// Event alignment failure (`align_interval_ns` incompatible with the event stream).
    ///
    /// The grid's size is limited by memory alone; use [`Self::events_in`] to bound it by an
    /// execution's memory budget.
    pub fn events(data: &EventData, align_interval_ns: u64) -> Result<StudyBuilder, CausalError> {
        let aligned = data
            .align_to_grid(align_interval_ns)
            .map_err(|e| CausalError::Compile { message: format!("event align_to_grid: {e}") })?;
        Ok(StudyBuilder::from_data(DataInput::Event(aligned)))
    }

    /// [`Self::events`] with the grid admitted against `ctx`'s memory budget and cancellation.
    ///
    /// # Errors
    ///
    /// As [`Self::events`], plus cancellation or a refused memory budget.
    pub fn events_in(
        data: &EventData,
        align_interval_ns: u64,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<StudyBuilder, CausalError> {
        let aligned = data
            .align_to_grid_in(align_interval_ns, ctx)
            .map_err(|e| CausalError::Compile { message: format!("event align_to_grid: {e}") })?;
        Ok(StudyBuilder::from_data(DataInput::Event(aligned)))
    }
}

/// Refuse a session structure that is not the study graph's: every variable of the graph has a
/// live mechanism with exactly the graph's parents. A graph that is not one directed acyclic
/// graph over named variables is not compared.
fn check_mechanism_structure(
    graph: &crate::accepted::AcceptedGraph,
    structure: &[super::execute::LiveMechanismStructure],
) -> Result<(), CausalError> {
    let (Some(dag), Some(names)) = (graph.as_dag(), graph.variable_names()) else {
        return Ok(());
    };
    for (index, node) in dag.node_ids().enumerate() {
        let Some(name) = names.get(index) else { return Ok(()) };
        let mut parents: Vec<String> = dag
            .parents(node)
            .iter()
            .filter_map(|p| names.get(p.as_usize()).map(ToString::to_string))
            .collect();
        parents.sort();
        let agrees =
            structure.iter().find(|m| m.variable == **name).is_some_and(|m| m.parents == parents);
        if !agrees {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "the mechanism lineage does not describe the study's graph: `{name}` has no live \
                 mechanism with the parents the graph gives it"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod estimator_spec_conflict_tests {
    use antecedent_estimate::LinearAdjustmentAte;

    use super::*;

    /// Minimal valid tabular data. The conflict check in [`StudyBuilder::build`] runs
    /// before the graph / query presence checks, so these tests never need a real
    /// graph or query — only a builder that exists at all, which now requires data.
    fn toy_data() -> TabularData {
        use antecedent_core::{
            CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
        };
        use antecedent_data::{Float64Column, OwnedColumn, OwnedColumnarStorage, ValidityBitmap};

        let mut b = CausalSchemaBuilder::new();
        b.add_variable(
            "t",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        b.add_variable(
            "y",
            ValueType::Continuous,
            SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
        let schema = b.build().unwrap();
        let n = 4usize;
        let cols = vec![
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(0),
                    Arc::from(vec![0.0, 1.0, 0.0, 1.0]),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(1),
                    Arc::from(vec![1.0, 3.0, 1.1, 2.9]),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            ),
        ];
        let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
        TabularData::new(storage)
    }

    fn toy_builder() -> StudyBuilder {
        Study::tabular(toy_data())
    }

    fn bayesian_config(builder: &StudyBuilder) -> &crate::BayesianConfig {
        match &builder.settings.inference {
            InferenceMode::Bayesian(config) => config,
            InferenceMode::Frequentist => panic!("expected Bayesian inference"),
        }
    }

    #[test]
    fn a_replaced_compute_budget_retracts_the_declarations_it_carried() {
        let budget = ComputeBudget {
            bootstrap: Some(10),
            n_draws: Some(32),
            validators: Some(RefuteSuite::Cheap),
            ..ComputeBudget::default()
        };
        let carried = toy_builder().compute_budget(budget);
        assert!(carried.settings.bootstrap_explicit);
        assert!(carried.settings.refute_explicit);
        assert!(carried.settings.n_draws_explicit);
        let replaced = carried.compute_budget(ComputeBudget::default());
        assert!(!replaced.settings.bootstrap_explicit);
        assert!(!replaced.settings.refute_explicit);
        assert!(!replaced.settings.n_draws_explicit);
        // A direct declaration is the caller's own and survives the replacement.
        let direct = toy_builder()
            .bootstrap_replicates(5)
            .refute(RefuteSuite::None)
            .compute_budget(budget)
            .compute_budget(ComputeBudget::default());
        assert!(direct.settings.bootstrap_explicit);
        assert!(direct.settings.refute_explicit);
    }

    #[test]
    fn bayesian_declarations_apply_in_either_order_with_the_inference() {
        let config = || InferenceMode::Bayesian(crate::BayesianConfig::conjugate());
        let before = toy_builder().bayesian_predictive_replicates(8, 16).inference(config());
        let after = toy_builder().inference(config()).bayesian_predictive_replicates(8, 16);
        for builder in [&before, &after] {
            let bounds = bayesian_config(builder).predictive_replicates;
            assert_eq!(bounds.map(|b| (b.n_sims, b.max_rows)), Some((8, 16)));
        }
        // A configuration declared after the builder method keeps its own value.
        let mut own = crate::BayesianConfig::conjugate();
        own.predictive_replicates =
            Some(crate::inference::PredictiveReplicateBounds { n_sims: 2, max_rows: 4 });
        let overriding = toy_builder()
            .bayesian_predictive_replicates(8, 16)
            .inference(InferenceMode::Bayesian(own));
        let bounds = bayesian_config(&overriding).predictive_replicates;
        assert_eq!(bounds.map(|b| (b.n_sims, b.max_rows)), Some((2, 4)));
        // A frequentist study stays unchanged.
        let frequentist = toy_builder().bayesian_predictive_replicates(8, 16);
        assert!(matches!(frequentist.settings.inference, InferenceMode::Frequentist));
    }

    #[test]
    fn configured_estimator_plus_explicit_bootstrap_replicates_conflicts() {
        let result = toy_builder()
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(500))
            .bootstrap_replicates(100)
            .build();
        match result.map_err(CausalError::into_peeled) {
            Err(CausalError::Conflict { what, .. }) => assert_eq!(what, "bootstrap_replicates"),
            other => panic!("expected CausalError::Conflict, got {other:?}"),
        }
    }

    #[test]
    fn configured_estimator_plus_explicit_overlap_policy_conflicts() {
        let result = toy_builder()
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(500))
            .overlap_policy(OverlapPolicy::ExplicitOverride)
            .build();
        match result.map_err(CausalError::into_peeled) {
            Err(CausalError::Conflict { what, .. }) => assert_eq!(what, "overlap_policy"),
            other => panic!("expected CausalError::Conflict, got {other:?}"),
        }
    }

    #[test]
    fn configured_estimator_alone_does_not_conflict() {
        let result = toy_builder()
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(500))
            .build();
        assert!(!matches!(result, Err(CausalError::Conflict { .. })));
    }

    #[test]
    fn explicit_bootstrap_replicates_alone_does_not_conflict() {
        let result = toy_builder().bootstrap_replicates(100).build();
        assert!(!matches!(result, Err(CausalError::Conflict { .. })));
    }

    fn conflict_of(result: Result<Study, CausalError>) -> &'static str {
        match result.map_err(CausalError::into_peeled) {
            Err(CausalError::Conflict { what, .. }) => what,
            other => panic!("expected CausalError::Conflict, got {other:?}"),
        }
    }

    #[test]
    fn a_requested_interval_needs_a_named_estimator_and_an_explicit_replicate_cap() {
        use antecedent_estimate::IntervalRequest;
        let request = IntervalRequest::default();
        let unnamed = toy_builder().bootstrap_replicates(100).bootstrap_interval(request).build();
        assert_eq!(conflict_of(unnamed), "bootstrap_interval");
        let uncapped = toy_builder()
            .estimator(crate::strategy_table::EstimatorId::LinearAdjustmentAte)
            .bootstrap_interval(request)
            .build();
        assert_eq!(conflict_of(uncapped), "bootstrap_interval");
        // An estimator whose bootstrap is not the wave procedure refuses the request.
        let matching = toy_builder()
            .estimator(crate::strategy_table::EstimatorId::PropensityMatching)
            .bootstrap_replicates(100)
            .bootstrap_interval(request)
            .build();
        assert_eq!(conflict_of(matching), "bootstrap_interval");
        // A configured estimator takes the request; the builder's own replicate setting would
        // still conflict with it.
        let configured = toy_builder()
            .estimator(LinearAdjustmentAte::new().with_bootstrap_replicates(300))
            .bootstrap_interval(request)
            .build();
        assert!(!matches!(configured, Err(CausalError::Conflict { .. })));
        let doubled = toy_builder()
            .estimator(LinearAdjustmentAte::new().with_bootstrap_interval(request))
            .bootstrap_interval(IntervalRequest { level: 0.9, ..request })
            .build();
        assert_eq!(conflict_of(doubled), "bootstrap_interval");
    }

    #[test]
    fn a_requested_interval_on_a_named_estimator_becomes_that_estimators_own_setting() {
        use antecedent_estimate::IntervalRequest;
        let request = IntervalRequest { level: 0.9, ..IntervalRequest::default() };
        let spec = EstimatorSpec::Default(crate::strategy_table::EstimatorId::Aipw)
            .with_bootstrap_interval(
                request,
                crate::estimator_spec::BuildDefaults {
                    bootstrap_replicates: 150,
                    overlap_policy: None,
                    population_registry: None,
                    sampling_design: None,
                },
            )
            .unwrap();
        assert_eq!(spec.bootstrap_interval(), Some(request));
        assert_eq!(spec.bootstrap_replicates(), Some(150));
        assert_eq!(spec.bootstrap_interval_calibration_label(), Some("bootstrap=adaptive_waves"));
        // The request is part of the estimator's identity.
        let plain = EstimatorSpec::from(antecedent_estimate::AipwAte::new());
        assert_ne!(
            crate::analysis::contract_identity::estimator_spec_identity(&spec),
            crate::analysis::contract_identity::estimator_spec_identity(&plain)
        );
    }
}
