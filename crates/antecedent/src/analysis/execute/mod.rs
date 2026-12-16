//! Unified `Study` facade execution (split by modality for SRP).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub(super) use std::sync::Arc;
pub(super) use std::time::Instant;

pub(super) use super::latency::{
    INTERACTIVE_ENVELOPE_ATOM_BYTES, INTERACTIVE_MAX_ENVELOPE_GRAPHS, LatencyMode,
    interactive_admitted_envelope_atoms,
};
pub(super) use super::stage::elapsed_ns;
pub(super) use antecedent_contract::{DataClassification, ProvenanceGraph};
pub(super) use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalResponse, Diagnostic, DiagnosticKind,
    DiagnosticSeverity, ExecutionContext, Intervention, ObservationSpec, PopulationRegistry,
    ResponseFunctional, ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue,
    TemporalEffectQuery, VariableId,
};
pub(super) use antecedent_data::{
    DiscoveryEstimationSplit, PanelData, TableView, TabularData, TemporalIndexer, TimeIndex,
    TimeSeriesData,
};
pub(super) use antecedent_discovery::GraphPosterior;
pub(super) use antecedent_estimate::{
    AnalyticSeKind, BayesianGCompWorkspace, BayesianGComputationAte, BayesianTemporalGcomp,
    BootstrapAccounting, CausalPosterior, ConditionalLinearAdjustment, ContinuousResponseEstimator,
    EffectEstimate, EnvelopeOptions, EstimationWorkspace, FunctionalDistribution,
    FunctionalDistributionWorkspace, FunctionalEffect, GraphEffectDraws, LinearAdjustmentAte,
    ObservationMechanismEstimator, OverlapPolicy, PreparedBayesianProblem, RdWorkspace,
    SharpRegressionDiscontinuity, TemporalLinearAdjustment, TemporalMediationEstimate,
    TemporalMediationEstimator, TemporalResponseEstimator, aggregate_effect_envelope,
    functional_cell_unevaluable, nonidentified_with_prior, support_from_functional_eval,
};
pub(super) use antecedent_expr::{
    CausalExprArena, DerivationMeta, DomainRef, EstimandMethod, EvalError, ExprNode,
    IdentifiedEstimand, OutcomeExprId,
};
pub(super) use antecedent_graph::{Admg, Dag, DenseNodeId, Pag, TemporalDag};
pub(super) use antecedent_identify::{
    DerivationTrace, IdentificationEnvelope, IdentificationPerformanceRecord, IdentificationResult,
    IdentificationStatus, SharpRdConfig, SharpRdIdentifier, TemporalBackdoorIdentifier,
    TemporalMediationIdentifier,
};
pub(super) use antecedent_prob::{
    GraphIdentFlag, InferenceDiagnostics, PriorSet, WeightedGraphSamples,
};
pub(super) use antecedent_validate::{
    BayesianSuiteContext, PosteriorPredictiveCheck, PredictiveCheckReport, PriorPredictiveCheck,
    QueryRefutationPlan, TemporalRefitContext, ValidationSuite, ValidatorId, stack_panel_tabular,
    with_conflict_summary, with_prior_sensitivity,
};

pub(super) use crate::accepted::{AcceptedGraph, GraphClass, GraphRef};
pub(super) use crate::callback_plan::mark_python_callback_plan;
pub(super) use crate::error::CausalError;
pub(super) use crate::gcm::{
    anomaly_attribution_query_with, attribute_distribution_change, attribute_unit_change,
    fit_gcm_internal, map_mechanism_fit, mechanism_change_detection,
};
pub(super) use crate::inference::{
    BayesianConfig, InferenceMode, resolve_bayesian_prior_with_conflict,
};
pub(super) use crate::planner::{
    LogicalAnalysisPlan, PhysicalExecutionPlan, StaticAdmgPathSpecificCompileInput,
    StaticAteCompileInput, StaticCpdagPathSpecificCompileInput, StaticCpdagResponseCompileInput,
    StaticDistributionCompileInput, StaticPagAteCompileInput, StaticPagPathSpecificCompileInput,
    StaticPagResponseCompileInput, StaticPathSpecificCompileInput, StaticResponseCompileInput,
    TemporalClassEffectCompileInput, compile_logical_codetermined_joint,
    compile_logical_distribution, compile_logical_path_specific,
    compile_logical_path_specific_admg, compile_logical_path_specific_cpdag,
    compile_logical_path_specific_pag, compile_logical_static_ate,
    compile_logical_static_cpdag_ate, compile_logical_static_cpdag_response,
    compile_logical_static_pag_ate, compile_logical_static_pag_response,
    compile_logical_static_response, compile_logical_temporal_class_effect,
    compile_logical_temporal_effect, compile_logical_temporal_effect_classified,
    compile_logical_temporal_response, reject_dag_only_on_pag,
};
pub(super) use crate::result::StructuralAggregationPolicy;
pub(super) use crate::result::StudyResult;
pub(super) use crate::strategy_table::{
    DEFAULT_ADMG_ESTIMATOR_ID, DEFAULT_ADMG_IDENTIFIER_ID, DEFAULT_CONDITIONAL_ESTIMATOR_ID,
    DEFAULT_CONDITIONAL_IDENTIFIER_ID, DEFAULT_DISTRIBUTION_ESTIMATOR_ID,
    DEFAULT_DISTRIBUTION_IDENTIFIER_ID, DEFAULT_ESTIMATOR_ID, DEFAULT_IDENTIFIER_ID,
    DEFAULT_PAG_ESTIMATOR_ID, DEFAULT_PAG_IDENTIFIER_ID, DEFAULT_PATH_ESTIMATOR_ID,
    DEFAULT_PATH_IDENTIFIER_ID, DEFAULT_RESPONSE_IDENTIFIER_ID, EstimatorId, IdentifierId,
    StaticEstimateInput, StaticEstimateWorkspaces, estimate_provenance_step,
    estimate_static_effect, identify_admg, identify_admg_query, identify_provenance_step,
    identify_static_query, identify_static_query_in_context, identify_static_query_with_rd,
    identify_temporal_cpdag_configured, identify_temporal_pag_configured, require_identified,
    select_claim, select_estimand, validate_static_pair,
};

pub(super) use super::builder::{DataInput, RdConfig, RefuteSuite};
pub(super) use super::helpers::{
    AssembleArgs, RefutationRun, assemble_result, credible_scalar_uncertainty,
    effect_from_posterior, evaluate_bayesian_prior_sensitivity, overlap_diagnostic,
    overlap_limit_diagnostic, project_for_ate_estimate, projection_diagnostic, provenance_pair,
    push_conflict_diagnostics, validator_not_applicable_diagnostic,
    validator_not_applicable_diagnostics,
};

/// Build-time declarations no click rebinds.
///
/// A [`Study`] is cloned once per click and once per posterior atom; these
/// fields are identical in every such copy, so they are shared behind one
/// `Arc` and a clone costs a reference-count bump instead of a field-by-field
/// copy. Only build and prepare (never a click) write them, through
/// `Arc::make_mut` on the owning study.
// Hidden, but public: it is `Study`'s `Deref` target.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct StudyConfig {
    pub(crate) data_diagnostics: Option<crate::DataDiagnostics>,
    pub(super) mechanism_profile: Option<super::data_diagnostics::MechanismProfile>,
    /// Set at [`crate::StudyBuilder::build`] when the caller did not call
    /// `.refute(..)` explicitly and the default refute suite
    /// (`RefuteSuite::PlaceboAndRcc`) was silently downgraded to
    /// `RefuteSuite::None` because the requested cell was
    /// `NotApplicable`/`Refused` while the `RefuteSuite::None` cell for the
    /// same query was `Supported`. Holds the suite that was
    /// requested before the downgrade (always some suite other than
    /// `None`); `None` here means no downgrade happened. Surfaced to the
    /// caller as diagnostic `exec.refute.default_suite_unsupported`.
    pub(crate) refute_default_downgrade: Option<RefuteSuite>,
    /// `(tier_replicates, configured_replicates)` when a latency tier mapped a
    /// bootstrap budget but the configured estimator's own replicate count won.
    /// Surfaced as diagnostic `latency.bootstrap_not_applied`.
    pub(crate) latency_bootstrap_not_applied: Option<(u32, u32)>,
    /// Structured identity of [`Study::estimator_spec`], digested once at build
    /// so data-sized cluster / panel vectors are never rehashed per contract.
    pub(crate) estimator_spec_identity: Option<antecedent_io::EstimatorSpecWire>,
    pub(crate) response_options: Option<antecedent_estimate::ContinuousResponseOptions>,
    pub(crate) observation_options: antecedent_estimate::ObservationEstimatorOptions,
    pub(crate) draw_controls: Option<crate::PosteriorDrawControls>,
    pub(crate) observation_delayed_entry: Option<antecedent_core::VariableId>,
    pub(crate) rd: Option<RdConfig>,
    pub(crate) stage_sink: Option<Arc<dyn super::stage::StageResultSink>>,
    /// Wall-clock budget of one estimate or refute call, in milliseconds
    /// ([`ComputeBudget::wall_ms`](super::latency::ComputeBudget::wall_ms)).
    pub(crate) wall_ms: Option<u64>,
    /// Refused: coarsened continuous coordinate is not a point CDE.
    ///
    /// `StudyBuilder::build` refuses a study that declares one, so a built
    /// study always carries `None` and no identity layer binds it.
    pub(crate) continuous_cell: Option<(antecedent_core::VariableId, Arc<[f64]>)>,
    /// Selection diagram frozen for a transport query.
    pub(crate) selection_diagram: Option<antecedent_graph::SelectionDiagram>,
    /// Trial columns frozen for a transport query.
    pub(crate) transport_trial: Option<super::builder::TransportTrialSpec>,
    /// Executable search of a structure-discovery query.
    pub(crate) discovery: Option<Arc<super::structure_route::DiscoverySpec>>,
    /// Mechanism fit of an attribution or simulation query; `None` runs the
    /// standard registry.
    pub(crate) mechanisms: Option<Arc<super::structure_route::MechanismProgram>>,
    /// Lineage of the fitted mechanisms a model-conditional study rests on. Bound into the
    /// study's retention identity only together with a mechanism program; a study identified
    /// from the graph alone ignores it.
    pub(crate) mechanism_lineage:
        Option<Arc<antecedent_contract::mechanism_revision::MechanismLineage>>,
    /// The structure of the live mechanisms of the session a model-conditional study rests on,
    /// by variable: the parents and the structural identity of each. The retention identity of
    /// the study binds these and no fit, evidence or unrelated version, so a refit of the
    /// numbers leaves a retained identification as it was.
    pub(crate) mechanism_structure: Option<Arc<Vec<LiveMechanismStructure>>>,
    /// Provenance of a graph posterior accepted from a compiled structure search.
    pub(crate) posterior_provenance: Option<Arc<crate::accepted::StructureProvenance>>,
    /// The `AverageEffect` the caller asked for on series data under a `TemporalDag`,
    /// `TemporalCpdag` or `TemporalPag`, when the build compiled it as its lag-0 pulse contrast. The support
    /// cell is the `AverageEffect` cell; every result discloses the reading.
    pub(crate) lag_zero_average_effect: Option<antecedent_core::AverageEffectQuery>,
    /// What a development build ran although a release build would have refused it at build
    /// time. Not part of the study's identity; always empty in a release build.
    pub(crate) would_refuse: Vec<antecedent_core::WouldRefuse>,
    /// Where the rows of the study's table came from and the unit identifiers they observe,
    /// checked against the table at build. Read only when separately estimated outcomes are
    /// judged for shared evidence; never an input to identification or estimation.
    pub(crate) evidence_rows: Option<Arc<compile_preference::EvidenceRows>>,
}

/// The structure one live mechanism of a session declares.
#[doc(hidden)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveMechanismStructure {
    /// The mechanism's output variable.
    pub variable: String,
    /// Its parent variables, sorted.
    pub parents: Vec<String>,
    /// The structural identity of its declaration.
    pub identity: antecedent_core::SemanticDigest,
}

/// Prepared analysis (static or temporal).
///
/// Build-time declarations live in a shared [`StudyConfig`] reachable through
/// `Deref`. The fields below are the per-click overlay: everything a rebinding
/// (`click`, graph-posterior atom, refresh) may replace. Heavy members are
/// held behind an `Arc`, so cloning a `Study` never copies a graph, an
/// estimator specification, or a prepare-time identification cache.
#[derive(Clone, Debug)]
pub struct Study {
    pub(crate) config: Arc<StudyConfig>,
    /// Opaque identity for runtime declarations that have no portable encoding.
    pub(crate) live_binding: Arc<()>,
    pub(crate) data: DataInput,
    pub(crate) graph: Arc<AcceptedGraph>,
    /// Set instead of a single `graph` atom when [`crate::StudyBuilder::graph_posterior`]
    /// was used; `graph` then holds only a placeholder shape (variable count / modality
    /// only — never consulted for identification). Mutually exclusive with a "real" `graph`.
    pub(crate) graph_posterior: Option<GraphPosterior>,
    /// Matrix structure-source axis recorded at [`crate::StudyBuilder::build`].
    pub(crate) structure_source: crate::support::StructureSource,
    /// Supported vs not-supported evidence status recorded at build. `None` when
    /// the query is not on the public matrix axis.
    pub(crate) support_status: Option<crate::support::CellStatus>,
    /// The unit whose decision `support_status` is.
    pub(crate) support_unit: Option<crate::support::UnitRef>,
    pub(crate) query: CausalQuery,
    pub(crate) latency_mode: Option<super::latency::LatencyMode>,
    /// The identification product [`Study::prepare`] installed: the static contrast
    /// (including the general-ID result and functional estimand of a bidirected
    /// ADMG), a PAG or CPDAG envelope, the temporal backdoor by horizon, a temporal
    /// class envelope, a transport formula, or the per-atom products of a graph
    /// posterior. Identification depends solely on (identifier, graph, query, rd) —
    /// all frozen at prepare — so reusing it per estimate click is exact; `None`
    /// (every builder-constructed study) identifies on each run. The kinds are
    /// mutually exclusive; see the typed accessors in `identification_slot`.
    pub(crate) identification: Option<super::prepared::IdentificationCache>,
    /// Network + assignment of an interference query, rebound to each click's rows.
    pub(crate) interference: Option<super::builder::InterferenceSpec>,
    /// Shared fold assignment / covariate design when this study is part of a batch.
    pub(crate) shared_batch_design: Option<Arc<super::batch::SharedBatchDesign>>,
    /// Internal request to retain point-time class completion witnesses for checked refits.
    pub(crate) retain_response_witnesses: bool,
    /// Shared operational work budget of the checked temporal validation.
    pub(crate) temporal_validation_budget: Option<antecedent_core::TemporalBudget>,
    /// Mechanism selections a counterfactual refit on resampled rows conditions on.
    pub(crate) counterfactual_selection: Option<Arc<crate::gcm::SelectedFamilies>>,
    /// Per-click declarations a rebinding may replace.
    pub(crate) declared: StudyDeclarations,
    /// Inference, refutation and resampling choices of this analysis.
    pub(crate) settings: StudyInference,
}

/// The per-click declarations of a [`Study`], held together so a rebinding replaces them as one group.
#[derive(Clone, Debug)]
pub(crate) struct StudyDeclarations {
    /// Caller-supplied mass over incomplete-temporal class members.
    pub(crate) class_prior: Option<crate::ClassPrior>,
    /// Optional cap on `TemporalCpdag` / `TemporalPag` completion search.
    pub(crate) max_completions: Option<usize>,
    pub(crate) split: Option<DiscoveryEstimationSplit>,
    pub(crate) identifier: Option<IdentifierId>,
    pub(crate) estimator: Option<EstimatorId>,
    pub(crate) estimator_spec: Option<Arc<crate::estimator_spec::EstimatorSpec>>,
    pub(crate) overlap_policy: Option<OverlapPolicy>,
    pub(crate) population_registry: Option<PopulationRegistry>,
    /// The resolved weighted target population, when one was declared. Its weights are the
    /// registered custom distribution the query names, which carries the identity.
    pub(crate) weighted_target: Option<Arc<crate::analysis::weighted_target::WeightedTargetReport>>,
    /// The weights of a weighted target of a trial-to-target transport study.
    pub(crate) weighted_transport:
        Option<Arc<crate::analysis::weighted_target::WeightedTransportWeights>>,
    /// Caller-supplied trial outcome regressions of a trial-to-target transport study.
    pub(crate) transport_outcome_regressions:
        Option<crate::analysis::transport_supplied_nuisance::TransportOutcomeRegressions>,
    /// Digests of the participant labels bound to the rows of the data.
    pub(crate) participants: Option<antecedent_io::ParticipantBindingWire>,
    /// Declared handling of missing values, when the caller declared one.
    pub(crate) missing: Option<antecedent_data::MissingDeclaration>,
    /// Declared sampling design of the rows, held by every estimator that bootstraps or splits.
    pub(crate) sampling_design: Option<antecedent_core::DeclaredSamplingDesign>,
    /// Declared cluster labels or serial kernel, read by the joint-cell response's variance.
    pub(crate) score_dependence: Option<antecedent_estimate::ScoreDependence>,
    pub(crate) custom_validators: Vec<Arc<dyn antecedent_validate::CustomEffectValidator>>,
    /// Caller-supplied nuisance learners the compiled static route fits the configured
    /// cross-fitted estimator with (see [`crate::analysis::declared_learners`]).
    pub(crate) learner_factories: Option<crate::analysis::declared_learners::LearnerFactories>,
    /// Declared capacity, budget and availability limits of a fixed binary policy, checked by
    /// the net-value policy route (see [`crate::analysis::binary_policy_constraints`]).
    pub(crate) binary_policy_constraints:
        Option<crate::analysis::binary_policy_constraints::BinaryPolicyConstraints>,
    /// Declared covariate adjustment of a randomized-effect study's estimator (see
    /// [`crate::analysis::randomized_adjustment`]).
    pub(crate) randomized_adjustment:
        Option<crate::analysis::randomized_adjustment::RandomizedAdjustment>,
    /// Optional tier-rule background for O(p) closure certification.
    pub(crate) tiered: Option<antecedent_graph::TieredBackground>,
}

/// The inference, refutation and resampling choices of a [`Study`].
#[derive(Clone, Debug)]
pub(crate) struct StudyInference {
    pub(crate) refute: RefuteSuite,
    pub(crate) bootstrap_replicates: u32,
    /// Replicates of each perturbation of the curve refuter (zero: the suite default; see
    /// [`crate::StudyBuilder::curve_refutation_replicates`]).
    pub(crate) curve_replicates: u32,
    /// Retain the joint replicates of a temporal response surface (see
    /// [`crate::StudyBuilder::retain_joint_horizons`]).
    pub(crate) retain_joint_horizons: bool,
    /// Replicates of the whole-procedure stability check of the full suite (see
    /// [`crate::StudyBuilder::stability_replicates`]); the interval's replicates are
    /// `bootstrap_replicates`.
    pub(crate) stability_replicates: u32,
    /// Re-randomizations of the full suite's interference unbiasedness check where the design's
    /// exposure law is not exact (see [`crate::StudyBuilder::rerandomization_replicates`]).
    pub(crate) rerandomization_replicates: u32,
    pub(crate) inference: InferenceMode,
}

impl std::ops::Deref for Study {
    type Target = StudyConfig;

    fn deref(&self) -> &StudyConfig {
        &self.config
    }
}

mod admg_posterior;
mod admg_posterior_response;
mod attribution_path;
mod checked_attribution;
mod class_attribution;
mod identification_slot;
mod pulse_support;
mod temporal_admg_mediation;
mod temporal_attribution;
pub(crate) use temporal_admg_mediation::mediation_window_namespace;
pub(crate) use temporal_attribution::TemporalRowProvenance;
mod temporal_admg_posterior;
mod temporal_pag_mediation;
pub(crate) use attribution_path::{
    CheckedCounterfactualPlan, CounterfactualProcedure, mechanism_fit_diagnostics,
};
pub(crate) use checked_attribution::{
    CheckedAttributionOperation, attribute_bootstrap_supported, attribute_posterior_draws,
    attribute_posterior_supported, attribute_runs_checked, is_mechanism_change_query,
    mechanism_change_posterior_declared,
};
mod bayesian_basis_path;
mod checked_bayesian_basis_ate;
mod checked_bayesian_basis_cate;
mod checked_bayesian_robust_ate;
pub(crate) use checked_bayesian_basis_ate::CheckedBayesianBasisAteExecution;
pub(crate) use checked_bayesian_basis_cate::CheckedBayesianBasisCateExecution;
pub(crate) use checked_bayesian_robust_ate::CheckedBayesianRobustAteExecution;
mod checked_bayesian_dag_ate;
pub(crate) use checked_bayesian_dag_ate::{
    CheckedBayesianDagAteExecution, CheckedBayesianDagAteExecutionPremises,
};
mod bayesian_graph_posterior_atoms;
mod checked_bayesian_dag_conditional;
pub(crate) use bayesian_graph_posterior_atoms::{
    BayesianGraphPosteriorAtomFits, BayesianGraphPosteriorAtomInput,
    BayesianGraphPosteriorPriorAnchor,
};
mod checked_cell_aipw_response;
pub(crate) use checked_bayesian_dag_conditional::{
    CheckedBayesianConditionalOperation, CheckedBayesianConditionalOperationPremises,
};
mod bayesian_level_refutation;
pub(crate) use bayesian_level_refutation::prior_sensitivity_not_applicable;
mod bayesian_path;
mod bayesian_quantile_path;
mod bayesian_robust_ate_path;
mod bayesian_specialist_path;
mod checked_bayesian_static_mediation;
mod checked_continuous_dose;
mod checked_interference;
mod checked_local_polynomial_ratio;
mod checked_longitudinal_regime;
mod checked_panel_did;
mod checked_randomized;
mod class_derivative_refutation;
mod class_response_refutation;
mod curve_refutation;
mod derivative_refutation;
pub(crate) use derivative_refutation::DEFAULT_STABILITY_REPLICATES;
pub(crate) use interference_refutation::DEFAULT_RERANDOMIZATIONS;
mod front_door_derivative_refutation;
mod gcm_bootstrap;
mod posterior_witness_state;
mod randomized_fit;
mod randomized_quantile_path;
pub use randomized_quantile_path::{
    prepare_randomized_quantile_on_grid, published_randomized_quantile_on_grid,
};
mod randomized_trial;
mod rollout_finish;
mod structural_zero;
mod temporal_response_refutation;
mod transport_refutation;
use randomized_trial::{RandomizedTrialOperation, RandomizedTrialQuery};
mod checked_static_mediation;
mod checked_survival;
mod checked_synthetic_control;
#[path = "exec_checked_temporal_class_effect.rs"]
mod checked_temporal_class_effect;
#[path = "exec_checked_temporal_effect.rs"]
mod checked_temporal_effect;
mod checked_temporal_mediation;
pub(crate) use checked_bayesian_static_mediation::CheckedBayesianStaticMediationOperation;
pub use checked_cell_aipw_response::DagResponseOrigin;
pub(crate) use checked_cell_aipw_response::{
    CheckedCellAipwResponseOperation, CheckedCellAipwResponseOperationPremises,
};
pub(crate) use checked_continuous_dose::CheckedContinuousDoseOperation;
pub(crate) use checked_interference::CheckedInterferenceOperation;
pub(crate) use checked_local_polynomial_ratio::{
    CheckedLocalPolynomialRatioOperation, local_polynomial_ratio_identification,
};
pub(crate) use checked_longitudinal_regime::CheckedLongitudinalRegimeOperation;
mod checked_sequential_contrast;
pub(crate) use checked_sequential_contrast::CheckedSequentialContrastOperation;
mod checked_family_routes;
mod checked_history_match;
mod checked_route;
mod checked_static_cross_world;
pub(crate) use checked_family_routes::{
    CheckedClassAttributionOperation, CheckedTemporalAdmgOperation,
};
pub(crate) use checked_history_match::CheckedHistoryMatchOperation;
pub(crate) use checked_route::{
    CheckedAssociationOperation, CheckedDiscoveryOperation, CheckedRouteOperation,
    CheckedScientificRoute, finish_family_result,
};
pub(crate) use checked_static_cross_world::CheckedStaticCrossWorldOperation;
mod checked_association;
pub(crate) use checked_association::count_prior_of;
mod checked_iv_bounds;
mod checked_temporal_design;
pub(crate) use checked_iv_bounds::CheckedIvBoundsOperation;
pub(crate) use checked_panel_did::CheckedPanelDidOperation;
pub(crate) use checked_panel_did::panel_did_identification;
pub(crate) use checked_randomized::{
    CheckedPolicyValueOperation, CheckedRandomizedOperation, randomized_identification,
};
pub(crate) use checked_static_mediation::CheckedStaticMediationOperation;
pub(crate) use checked_survival::{CheckedSurvivalOperation, survival_identification};
pub(crate) use checked_synthetic_control::{
    CheckedSyntheticControlOperation, synthetic_control_identification,
};
pub(crate) use checked_temporal_design::CheckedTemporalDesignOperation;
pub(crate) use checked_temporal_mediation::CheckedTemporalMediationOperation;
mod atom_mix;
mod atom_route_posterior;
pub(crate) mod posterior_mass;
pub(crate) use atom_route_posterior::atom_route_response;
mod dbn_route_posterior;
pub(crate) use dbn_route_posterior::{dbn_atoms, dbn_route_query, dbn_route_window_namespace};
pub(crate) use temporal_admg_posterior::temporal_admg_posterior_window_namespace;
mod interference_posterior;
mod transport_class;
pub(crate) use transport_class::transport_temporal_dag;
mod transport_posterior;
pub(crate) use transport_posterior::ipw_estimable;
mod class_counterfactual;
mod class_distribution;
mod class_envelope_se;
mod class_path_specific;
mod class_posterior;
mod class_posterior_response;
mod completion_fit_memo;
mod cross_world_posterior;
pub(crate) use checked_temporal_effect::CheckedTemporalEffectExecution;
mod compile;
mod compile_decision;
mod compile_decision_program;
pub(crate) use compile_decision::require_carrier;
pub use compile_decision::{
    BAYESIAN_REALIZATION, DECISION_NEXT_ATTEMPTS, DISTRIBUTIONAL_CARRIER, DecisionCarrierError,
    DecisionCompileRequest, DecisionDemand, INTERVENTIONAL_LAW, MissingCarrier, PublishedCarriers,
    ROBUST_OVER_IDENTIFIED_SET, ScoredDecision, score_decision,
};
pub use compile_decision_program::{CompiledDecisionProgram, CompiledEvsiProgram};
mod compile_graph_posterior;
mod compile_planning;
pub(crate) use compile_planning::compile_planning;
pub use compile_planning::{PlannedExperiment, PlanningPlan, STANDALONE_PLANNING};
mod plan_id;
mod planning_simulation;
pub(crate) use compile::CheckedPanelBinding;
pub(super) use compile::compile_logical_admg_response;
mod route_input;
pub(crate) use route_input::{PathSpecificMixedSource, RouteInput, StaticMediationSource};
mod structural_route;
pub(crate) use structural_route::structure_search_identification;
mod dbn_mediation_frequentist;
mod mediation_streams;
use mediation_streams::{MediationRoute, mediation_block_stream, mediation_mechanism_seed};
mod checked_static_response;
mod dispatch;
mod identified_set_diagnostics;
mod interference_refutation;
mod mediation_mixed;
mod mediation_refutation;
mod multi_env_path;
mod pag_path;
mod panel_link_path;
mod panel_path;
mod response_path;
mod route_call;
mod temporal_iv_path;
pub(crate) use checked_static_response::{
    CheckedDerivativeResponseOperation, CheckedStaticDagResponseOperation,
    CheckedStaticDagResponseOperationPremises,
};
pub(crate) use checked_temporal_class_effect::CheckedTemporalClassEffectExecution;
pub(crate) use temporal_path::checked_temporal_response::CheckedTemporalResponseExecution;
mod bayesian_quasi_common;
mod checked_bayesian_specialist;
#[path = "exec_checked_bayesian_temporal_class_effect.rs"]
mod checked_bayesian_temporal_class_effect;
mod checked_graph_posterior_effect;
mod checked_graph_posterior_response;
mod checked_static;
mod checked_static_class_response;
mod checked_temporal_class_mediation;
#[path = "exec_checked_temporal_class_response.rs"]
mod checked_temporal_class_response;
#[path = "exec_checked_temporal_graph_posterior_effect.rs"]
mod checked_temporal_graph_posterior_effect;
#[path = "exec_checked_temporal_graph_posterior_response.rs"]
mod checked_temporal_graph_posterior_response;
mod checked_transport_trial;
mod sequential_validation;
mod series_weights;
mod static_missing;
mod static_path;
#[cfg(test)]
mod study_clone_tests;
mod temporal_admg_path;
mod temporal_class_effect_core;
mod temporal_class_mediation_posterior;
mod temporal_class_point;
#[cfg(feature = "fuzzing")]
pub use temporal_class_point::fuzz_temporal_class_point;
mod temporal_class_posterior;
mod temporal_class_posterior_response;
mod temporal_effect_core;
mod temporal_mediation_core;
mod temporal_path;
mod temporal_point_uncertainty;
mod temporal_posterior_response;
mod transport_interference_path;
mod transport_supplied;
mod tuple_bootstrap;
pub(crate) use checked_cell_aipw_response::CellAipwStructure;
pub(crate) use checked_graph_posterior_response::{
    CheckedGraphPosteriorResponse, CheckedGraphPosteriorResponsePremises,
};
pub(crate) use checked_static::CheckedStaticCommon;
pub(crate) use checked_static_class_response::{
    CheckedStaticClassResponse, CheckedStaticClassResponsePremises,
};
pub(crate) use checked_temporal_class_mediation::CheckedTemporalClassMediationOperation;
include!("execute_helpers_route.rs");
include!("execute_helpers_result.rs");
include!("execute_helpers_envelope.rs");
include!("execute_helpers_parametric.rs");

#[cfg(test)]
pub(super) use class_envelope_se::{
    BlockBootstrapPlan, circular_block_length, mixture_block_length,
    shared_circular_block_mixture_se_with_length,
};
pub(super) use class_envelope_se::{
    TemporalAtomDesign, envelope_shared_block_diagnostics, shared_block_mixture_message,
    shared_circular_block_mixture_se,
};
pub(super) use identified_set_diagnostics::{
    IDENTIFIED_SET_INTERVAL_LEVEL, completion_fit_seed, identified_set_interval_diagnostics,
    posterior_identified_set_interval, same_fit_inputs, same_fitted_mechanisms,
    same_fitted_problem,
};
pub(super) use tuple_bootstrap::{
    TupleObservationTarget, TupleReplicates, TupleSurface, tuple_block_observation_replicates,
};

pub(crate) use dispatch::discrete_outcome_kind;
pub(crate) use dispatch::push_gaussian_likelihood_disclosure;
pub(crate) use dispatch::push_lag_zero_average_effect_disclosure;
pub(crate) use dispatch::{
    ANOMALY_DIRICHLET_BACKEND, ATTRIBUTE_DIRICHLET_BACKEND, CHANGE_DIRICHLET_BACKEND,
    COUNTERFACTUAL_DIRICHLET_BACKEND, ROBUST_ATE_BOOTSTRAP_BACKEND,
};
pub(crate) use static_path::{CheckedUnknownTiered, DistributionGraph};
pub(crate) use transport_interference_path::live_transport_identification;

pub use checked_attribution::CheckedAttributionInfo;
pub use checked_bayesian_basis_ate::CheckedBayesianBasisAteInfo;
pub use checked_bayesian_dag_conditional::CheckedBayesianConditionalInfo;
pub use checked_bayesian_robust_ate::CheckedBayesianRobustAteInfo;
pub use checked_bayesian_specialist::CheckedBayesianSpecialistInfo;
pub(crate) use checked_bayesian_specialist::CheckedBayesianSpecialistOperation;
pub use checked_cell_aipw_response::CheckedCellAipwResponseInfo;
pub use checked_graph_posterior_response::CheckedGraphPosteriorResponseInfo;
pub use checked_interference::CheckedInterferenceInfo;
pub use checked_static_class_response::CheckedStaticClassResponseInfo;
pub use checked_static_mediation::CheckedStaticMediationInfo;
pub use checked_static_response::{CheckedDerivativeResponseInfo, CheckedStaticDagResponseInfo};
pub use checked_temporal_class_effect::CheckedTemporalClassEffectInfo;
pub use checked_temporal_class_mediation::{
    CheckedTemporalClassMediationInfo, CheckedTemporalMediationProofMass,
    CheckedTemporalMediationTargetInfo, TemporalMediationProofMassBasis,
};
pub use checked_temporal_effect::CheckedTemporalDagEffectInfo;
pub use checked_temporal_mediation::CheckedTemporalMediationInfo;
pub use checked_transport_trial::CheckedTransportTrialInfo;
pub(crate) use checked_transport_trial::CheckedTransportTrialOperation;
pub(crate) use response_path::{
    class_aware_response_supported, graph_posterior_response_supported, response_witness_ate,
};
pub use temporal_path::checked_temporal_response::CheckedTemporalDagResponseInfo;
pub(crate) use temporal_posterior_response::dbn_posterior_response_supported;

#[cfg(test)]
mod block_length_tests;

#[cfg(test)]
mod quasi_plan_self_check_tests;

#[cfg(test)]
mod tests;

mod compile_robust;
pub use compile_robust::CompiledRobustDecision;

mod compile_preference;
pub(crate) use compile_preference::EvidenceRows;
pub use compile_preference::{
    BoundPreferenceContract, CompiledDecision, CompiledPreferenceDecision,
    CompiledPreferenceEvaluation, CompiledStructure, DemandedQuantity, DesignBootstrap,
    OutcomeDependence, PreferenceDecisionExecution, PreferenceDecisionReceipt, PreferenceDemand,
    PreferenceRouteError, StructureIdentification, compile_contract_decision_across_studies,
    compile_preference_decision_across_studies,
};
pub use compile_preference::{
    CrossStudyCovariance, PreferenceJointLaw, SharedEvidence,
    compile_contract_decision_across_prepared_studies,
    compile_preference_decision_across_prepared_studies,
    compile_preference_decision_with_shared_evidence,
};
pub use compile_preference::{RowProvenance, UnitKey};

/// Whether the Bayesian posterior the study's route fits reads a prior, from the procedure that
/// fits it. None is read by:
/// - the functional-effect estimator ([`EstimatorId::FunctionalEffect`], named by the result's
///   logical plan), whose posterior is a Rubin Bayesian bootstrap of the identified functional
///   on the empirical law (`FunctionalEffect::estimate_bayesian` and its distribution form);
/// - a counterfactual's Dirichlet row-weight posterior ([`CounterfactualProcedure`]);
/// - a static response derivative's Rubin Bayesian bootstrap
///   ([`antecedent_estimate::ContinuousResponseEstimator::bayesian_reads_prior`]).
///
/// Prior sensitivity of a posterior that reads no prior is not applicable: every alternative
/// prior draws the same posterior.
pub(crate) fn bayesian_posterior_reads_prior(study: &Study, result: &StudyResult) -> bool {
    let estimator = result.logical_plan.estimator.as_deref().and_then(|id| id.parse().ok());
    if estimator.is_some_and(|id: EstimatorId| !id.bayesian_reads_prior()) {
        return false;
    }
    match &study.query {
        CausalQuery::Counterfactual(_) => {
            !CounterfactualProcedure::for_inference(&study.settings.inference)
                .is_ok_and(|procedure| !procedure.reads_prior())
        }
        CausalQuery::Response(query) if query.temporal.is_none() => {
            antecedent_estimate::ContinuousResponseEstimator::bayesian_reads_prior(
                &query.functional,
            )
        }
        _ => true,
    }
}
