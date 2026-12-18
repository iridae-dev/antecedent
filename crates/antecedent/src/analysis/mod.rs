//! The `Study` builder and the analysis routes it compiles to.
//!
//! [`crate::Study`] collects data, a structure, a query and options; it compiles to a plan,
//! prepares to a reusable [`crate::PreparedStudy`], or runs to a [`crate::StudyResult`]. Most
//! callers need only those crate-root re-exports. The submodules hold the declarations and
//! results of individual routes (transport, panel designs, decision evidence, adaptive
//! procedures and others) for callers who use those routes directly.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Reference getters on checked operations. The expansion is the function the
/// invocation writes: the same visibility, attributes, signature, and
/// `&self.field` body.
macro_rules! checked_ref {
    ($(
        $(#[$meta:meta])*
        $vis:vis fn $name:ident(&self) -> &$ty:ty { &self.$field:ident }
    )+) => {$(
        $(#[$meta])*
        $vis fn $name(&self) -> &$ty {
            &self.$field
        }
    )+};
}
pub(crate) use checked_ref;

/// Declare a fieldless enum with a stable string spelling per variant.
///
/// Generates the enum (attributes and variant docs pass through), `ALL`, `as_str`, a lookup
/// function named by `lookup = ...` returning `Option<Self>`, `Display` (the same spelling)
/// and `FromStr` (a `CausalError::Compile` naming the accepted spellings), so the spelling
/// is written once per variant and the four conversions cannot drift apart.
macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident, lookup = $lookup:ident {
            $(
                $(#[$vmeta:meta])*
                $variant:ident => $text:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        $vis enum $name {
            $(
                $(#[$vmeta])*
                $variant,
            )+
        }

        impl $name {
            /// Every variant, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Stable spelling.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $text,)+
                }
            }

            /// Variant with the stable spelling `name`.
            #[must_use]
            pub fn $lookup(name: &str) -> Option<Self> {
                match name {
                    $($text => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }

        impl ::std::fmt::Display for $name {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl ::std::str::FromStr for $name {
            type Err = $crate::error::CausalError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                Self::$lookup(s).ok_or_else(|| $crate::error::CausalError::Compile {
                    message: format!(
                        "unknown {} {s:?}; use {}",
                        stringify!($name),
                        [$($text),+].join("|"),
                    ),
                })
            }
        }
    };
}
pub(crate) use string_enum;

pub mod api;

#[doc(hidden)]
pub mod adaptive_arrival_adapter;
#[doc(hidden)]
pub mod adaptive_choice_arrival;
pub mod adaptive_inference;
pub mod adaptive_participant_procedure;
pub mod adaptive_procedure_declaration;
pub mod adaptive_procedure_report;
mod admg_conditional_transport;
mod alpha_selection;
pub mod array_fits;
pub mod association;
mod attached_decision;
mod batch;
mod batch_export;
mod batch_retarget;
pub mod bayesian_posterior_row;
pub mod binary_policy_constraints;
mod builder;
pub(crate) use builder::construction_keys;
#[cfg(test)]
mod calibration_fixture;
mod candidate_screen_units;
/// Scientifically closed categorical posterior compiler candidate.
pub mod categorical_posterior_candidate;
pub mod categorical_treatment;
/// Checked joins of arrived evidence and original decision contracts.
pub mod checked_arrival_decision;
mod checked_bayesian_class_conditional;
mod checked_bayesian_graph_posterior;
mod checked_bayesian_temporal_class_effect;
mod checked_bayesian_temporal_effect;
mod checked_class_graph_posterior_effect;
mod checked_conditional;
mod checked_graph_posterior;
mod checked_propensity;
mod checked_sealed_procedure;
mod checked_temporal_class_effect;
mod checked_temporal_class_response;
mod checked_temporal_effect;
mod checked_temporal_graph_posterior_effect;
mod checked_temporal_graph_posterior_response;
mod checked_temporal_response;
pub mod choice_inference;
pub mod choice_ranking;
pub mod claim_decision_programs;
pub mod cohort_decision;
pub mod compact_export;
pub mod compiled_adaptive_interval;
pub mod compiled_choice_interval;
pub mod compiled_cohort_interval;
pub mod compiled_count_fitted_interval;
pub mod compiled_discovered_temporal_transport;
pub mod compiled_discovered_transport;
pub mod compiled_dose_grid_bias_aware;
pub mod compiled_external_feedback;
pub mod compiled_joint_cells_learners;
pub mod compiled_linear;
pub mod compiled_measured_interval;
pub mod compiled_measurement_transport;
pub mod compiled_native_cohort_fit;
pub mod compiled_per_population_discovery;
mod compiled_point_program;
pub mod compiled_smoothed_dose_learners;
pub(crate) mod compiled_study;
pub mod compiled_temporal_interval;
pub mod compiled_transport_scenarios;
pub mod compiled_transported_cohort;
pub mod compiled_trial_aipw_learners;
pub mod composition;
pub mod composition_cohort_decision;
mod composition_counterfactual_transport;
pub mod composition_decision_terminal;
pub mod composition_integrated_schedule;
pub mod composition_ledger_decision;
pub mod composition_verification;
mod conditional_admg;
pub mod conditional_study_ranking;
pub mod conformal_interval;
pub mod continuous_measurement;
mod contract;
mod contract_identity;
mod cost;
pub mod count_fitted_observation;
mod counterfactual_transport;
mod cpdag_scenarios;
pub mod cross_world_execution;
pub mod cross_world_interval;
pub mod decision_claims;
mod decision_contract_facade;
pub mod decision_reliability;
pub mod decision_reliability_programs;
pub mod decision_result;
pub mod declared_learners;
mod derived_treatment;
pub mod descriptive_programs;
mod design_exports;
pub mod design_planning_programs;
pub mod design_ranking;
mod design_section_rows;
pub mod discovered_transport;
pub mod discovered_transport_estimate;
pub mod discovered_transport_temporal;
pub mod discovered_transport_trial;
pub mod discovery_validation;
pub mod discretized_composition;
pub mod dose_grid_functional;
pub mod effect_constancy;
pub mod effect_constancy_consumers;
mod estimator_swap;
pub mod evidence_ledger;
pub mod evidence_plan;
mod exact;
mod execute;
pub mod fallback;
pub(crate) mod family_container;
/// Fuzz-only entries into crate-private lowering and execution modules that no public item
/// names, so a fuzz target can drive them with inputs built from its bytes.
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing {
    pub use super::execute::fuzz_temporal_class_point;
    pub use super::lowering::{fuzz_design_based_lowering, fuzz_query_digest_identities};
}
#[cfg(feature = "file-source")]
pub mod file_table;
mod finite_discrete;
pub mod input_decision_programs;
pub mod portable_learner_fit;
pub mod scope_refusals;
pub(crate) mod supplied_identity;
pub mod supplied_sensitivity_programs;
pub(crate) mod supplied_terminal;
mod targeted_refit;
pub mod transport_response_grid;
pub mod transport_supplied_nuisance;
mod weighted_target;
pub mod winning_design;
pub mod z_transport_sensitivity_program;
pub use finite_discrete::{FiniteDiscreteContrast, finite_discrete_contrast};
pub(crate) mod four_way;
pub(crate) mod functional_sensitivity;
pub(crate) mod functional_validation;
pub mod graph_falsification;
pub mod graph_imputation;
pub mod graph_imputation_effect_decision;
pub mod graph_imputation_kernel_transport_decision;
pub mod graph_imputation_mar_transport_decision;
#[cfg(test)]
mod graph_imputation_mix;
#[cfg(test)]
mod graph_imputation_receipt;
pub mod graph_imputation_transport_decision;
pub mod horizon_composition;
mod imputed_graph_selection;
pub mod interface_contract;
mod inverse_outcome;
pub mod inverse_query;
pub mod inverse_sources;
mod joint_contrast_binding;
mod joint_interval_artifact;
pub mod joint_law_composed_basis;
pub mod joint_law_propagation;
mod joint_sensitivity;
mod joint_sensitivity_uncertainty;
pub mod joint_transport_effect_decision;
pub mod joint_transport_predictive_decision;
pub mod kernel_programs;
pub mod longitudinal_arrival_adapter;
pub mod longitudinal_joint_sensitivity;
pub mod model_operation;
pub mod tradeoff_decision_programs;
pub mod trial_ipw_predictive_decision;
pub mod trial_ipw_transport_decision;
pub use joint_interval_artifact::{
    JOINT_INTERVAL_ARTIFACT_VERSION, JointIntervalConsumeLimits, JointIntervalConsumption,
    JointIntervalNumerics, JointSensitivityIntervalArtifact,
};
pub mod declared_law;
pub mod dependent_policy;
pub mod events;
pub mod finite_joint_observation;
pub mod fitted_dependent_measurement;
pub mod joint_participant_inference;
pub mod latent_class_effects;
pub mod latent_soft_intervention;
pub mod law_plan;
mod learned_continuous;
pub mod learned_joint_scope;
mod learned_trial;
pub mod matching_posterior_refusal;
pub mod measured_exposure;
pub mod measurement_model;
pub mod mechanism_composition;
pub mod mechanism_discrepancy;
pub(crate) mod mechanism_exports;
pub mod mechanism_reuse;
pub mod mechanism_revision;
mod mediator_read;
mod missing_data;
mod missing_imputation;
mod missing_imputation_vector;
pub mod missing_support;
mod mixed_source;
pub mod mnar_fixed_shift;
pub mod mnar_sensitivity;
pub mod msm_sensitivity;
pub mod multi_level_treatment;
mod mz_transport;
pub mod native_claims;
pub mod nonlinear_mediation;
pub mod nowcast;
pub mod observation_evidence;
pub mod observation_posterior;
pub mod observation_query;
pub mod observational_policy;
pub mod observational_survival;
pub mod pag_identification;
pub mod per_population_discovery;
pub mod planning;
pub mod posterior_boundaries;
pub mod posterior_point;
mod prepared_calculation;
pub use prepared_calculation::PreparedCalculation;
pub mod predictive_assessment;
pub mod preference_decision;
pub mod preference_learning_programs;
mod preflight;
pub(crate) mod program_handle;
pub mod propagation_chain;
pub mod propagation_chain_decision;
pub mod propagation_chain_robust_decision;
pub mod provider_callbacks;
mod provider_law;
pub(crate) mod query_support;
pub mod randomized_adjustment;
pub mod randomized_missing;
mod rank_drop_estimate;
pub mod recalc_adjusted;
pub mod recalc_cell;
mod recalc_common;
pub mod recalc_design;
pub mod recalc_dr;
pub mod recalc_receipt;
pub mod recalc_temporal;
pub mod recalc_temporal_measured;
pub mod recipe_glm;
mod recovery;
pub mod recovery_chain;
pub mod repair;
pub mod repeated_measures_posterior_report;
mod resource_policy;
pub mod sample_split_analysis;
pub mod sample_split_effect;
pub mod sample_split_parent_set_effect;
pub mod scientific_bridge;
pub mod scientific_bridge_measurement;
pub mod selective_discovery;
pub mod sensitivity_decision;
pub mod sensitivity_range;
pub mod sequential_evaluation;
mod smoothed_dose;
pub mod staleness;
mod statistical;
pub mod structure_members;
pub mod structure_route;
mod structure_stability;
pub use execute::{prepare_randomized_quantile_on_grid, published_randomized_quantile_on_grid};
pub use structure_stability::{prepare_stability_frequencies, published_stability_frequencies};
pub mod target_validation;
pub mod temporal_counterfactual;
mod temporal_extensions;
#[doc(hidden)]
pub use temporal_extensions::temporal_dependent_interval_candidate;
pub mod compiled_local_cyclic;
pub mod compiled_transported_counterfactual;
mod temporal_transport;
mod tier_diagnostics;
pub mod transport_assumption_program;
mod transport_grid;
pub mod transport_handoff;
pub mod transport_receipt_projection;
pub use transport_receipt_projection::project_transported_response;
pub mod transport_revalidation;
mod transport_scenarios;
pub mod transport_sensitivity;
pub mod transported_cohort;
pub mod transported_constructors;
pub mod transported_counterfactual;
pub mod transported_measurement;
pub mod transported_mechanism;
pub mod typed_transported_mechanism;
pub mod vector_treatment;
mod z_transport;
mod z_transport_sensitivity_artifact;
pub use adaptive_inference::{
    AdaptiveInferenceOutcome, AdaptiveInferenceRefusal, AdaptiveInferenceSession,
    ConsumedAdaptiveResult, ConsumedMonitoringContract, consume_adaptive_inference_result_artifact,
    consume_adaptive_monitoring_contract_artifact,
};
pub use adaptive_participant_procedure::{
    ParticipantHistoryReport, ParticipantProcedure, ParticipantRunReport,
    ParticipantSimulationReport,
};
pub use adaptive_procedure_declaration::{AdaptiveProcedure, ProcedureElements, Retention};
pub use adaptive_procedure_report::{
    ProcedureLawReport, ProcedureReport, ProcedureReportBody, ProcedureReportRequest,
    ProcedureSimulationReport,
};
pub use admg_conditional_transport::{
    AdmgConditionalResult, PreparedAdmgConditionalTransport,
    consume_admg_conditional_obstruction_artifact, consume_admg_conditional_transport_artifact,
    export_admg_conditional_obstruction,
};
pub use antecedent_contract::{DisturbanceCoupling, ProviderLawDeclaration};
pub use antecedent_model::{LawExecutor, ProviderFailure};
pub(crate) use checked_bayesian_class_conditional::CheckedBayesianClassConditional;
pub(crate) use checked_bayesian_graph_posterior::{
    CheckedBayesianGraphPosteriorAte, CheckedBayesianGraphPosteriorAtePremises,
};
pub(crate) use checked_bayesian_temporal_class_effect::CheckedBayesianTemporalClassEffectOperation;
pub(crate) use checked_bayesian_temporal_effect::CheckedBayesianTemporalEffectOperation;
pub(crate) use checked_class_graph_posterior_effect::{
    CheckedClassGraphPosteriorEffect, CheckedClassGraphPosteriorEffectPremises,
};
pub(crate) use checked_conditional::{CheckedConditionalOperation, ConditionalProcedure};
pub(crate) use checked_graph_posterior::{
    CheckedAdmgGraphPosteriorResponse, CheckedGraphPosteriorEffect,
    CheckedGraphPosteriorEffectPremises, CheckedStaticClassEffect,
    CheckedStaticClassEffectPremises, StaticClassGraph, StaticClassIdentification,
};
pub(crate) use checked_temporal_class_effect::{
    CheckedTemporalClassEffectOperation, CheckedTemporalClassEffectOperationPremises,
};
pub(crate) use checked_temporal_class_response::{
    CheckedTemporalClassResponseOperation, CheckedTemporalClassResponseOperationPremises,
};
pub(crate) use checked_temporal_effect::{
    CheckedTemporalEffectOperation, CheckedTemporalEffectOperationPremises,
};
pub(crate) use checked_temporal_graph_posterior_effect::{
    CheckedTemporalGraphPosteriorEffect, CheckedTemporalGraphPosteriorEffectPremises,
    CheckedTemporalGraphPosteriorProof,
};
pub(crate) use checked_temporal_graph_posterior_response::{
    CheckedTemporalGraphPosteriorResponse, CheckedTemporalGraphPosteriorResponsePremises,
    TemporalPosteriorResponseProof,
};
pub use choice_inference::{
    ChoiceInferenceOutcome, ChoiceInferenceRefusal, ChoiceInferenceSession, ConsumedChoiceResult,
    consume_choice_inference_result_artifact, retained_source_from_artifact,
};
pub use composition_verification::{
    CompositionVerification, CompositionVerificationRefusal, ConsumedCompositionVerification,
    DecisionArtifact, DecisionAuthority, DecisionAuthorityBinding, FlagshipDependence,
    FlagshipError, FlagshipWorkflow, LoadedDecision, MixedDecision, PeriodReplay, PriorReplay,
    UtilityReplay, consume_composition_verification_artifact, load_decision, replay_decision,
};
pub use continuous_measurement::{ContinuousErrorInput, ContinuousMeasurementEstimate};
pub use cost::{
    BatchCostEstimate, CostEstimate, CostModel, CostModelError, InferenceDefault,
    JointCellCostEstimate, RetargetCostEstimate, estimate_joint_cell_cost,
};
pub use counterfactual_transport::{
    CounterfactualTransportConsumption, CounterfactualTransportObstructionReport,
    CounterfactualTransportOptions, CounterfactualTransportPreparation,
    CounterfactualTransportResult, PreparedCounterfactualTransport,
    consume_counterfactual_transport_artifact, prepare_counterfactual_transport,
};
pub use cpdag_scenarios::{
    CpdagEvaluation, PreparedCpdagCompletionScenarios, consume_cpdag_scenarios_artifact,
    consume_scenario_covariance_artifact, export_scenario_covariance,
};
pub use decision_reliability::{
    DecisionReliabilityInspection, DecisionReliabilityRefusal, PreparedDecisionReliability,
    consume_decision_reliability_artifact,
};
pub use derived_treatment::{
    ConstituentRole, DeclaredExclusion, DerivedTreatmentDeclaration, DerivedTreatmentPlan,
    ExclusionRule, InterventionMeaning, SourceColumn, TemporalPosition, Transformation,
    check_derived_treatment, estimate_derived_joint_cells,
};
pub use evidence_ledger::{
    BetweenStudy, BorrowingRequest, ConsumedEvidenceLedger, DependenceRangeRequest,
    EvidenceLedgerRefusal, EvidenceLedgerSession, LedgerExport, LedgerRefresh, ObservationAccount,
    PooledInterval, PoolingDeclaration, PoolingRequest, RevisionReport, SourceChange,
    SourcePairRelation, SourceRevision, StudyEstimate, StudySummary, SynthesisOutcome,
    SynthesisValue, consume_evidence_ledger_artifact,
};
pub use exact::{
    ExactFactorRequirement, ExactPreparedState, ExactStudyIdentities, ExactStudyInspection,
    ExactStudyResult,
};
pub use imputed_graph_selection::{
    GraphSelectionPerImputation, PreparedGraphSelectionPerImputation,
    estimate_with_graph_selection_per_imputation,
};
pub use interface_contract::{
    ConsumedInterfaceContract, CyclicComponentDeclaration, InterfaceContractExport,
    InterfaceContractRefusal, check_interface_composition, check_interface_composition_with_cyclic,
    check_interface_composition_with_ledger, check_interface_connection,
    consume_interface_contract_artifact, export_interface_contract,
    inspect_interface_contract_artifact,
};
#[allow(deprecated, reason = "the deprecated direct path stays reachable until its removal")]
pub use inverse_outcome::classify_inverse_outcome;
pub use inverse_outcome::{
    ActionConstraint, ActionOutcome, ActionReason, ActionSpec, ActionStatus,
    CompiledInverseOutcome, EnumeratedStatus, ForwardEvaluation, ForwardInterval,
    INVERSE_SCOPE_NOTE, IntervalMeta, IntervalScope, InverseOutcomeError, InverseOutcomeReport,
    InverseQuery, SupportBasis, TargetDirection, compile_inverse_outcome,
};
pub use joint_law_propagation::{
    ComposedInterval, CorrelationRangeSummary, ExceedanceQuery, JointLawPropagationRefusal,
    LinearDependence, MixtureComponent, MixtureDraws, MomentInput, PropagationClaim,
    PropagationDraws, alignment_identity, claim_from_artifact,
    consume_joint_law_propagation_artifact, input_alignment, propagate_aligned_functional,
    propagate_aligned_linear, propagate_aligned_linear_spread, propagate_composed_exceedance,
    propagate_correlation_range, propagate_dependence_envelope, propagate_linear_moments,
    propagate_linear_moments_spread, propagate_mixture, propagate_mixture_exceedance,
    propagate_spread, propagate_transported_spread, propagate_transported_spread_aligned,
};
pub use joint_sensitivity::{
    JOINT_SENSITIVITY_ARTIFACT_VERSION, JointFactorWire, JointOutcomeWire, JointPerturbationWire,
    JointProvenanceWire, JointReceiptWire, JointSensitivityArtifactWire, JointSensitivityBodyWire,
    JointSensitivityConsumeLimits, JointTippingWire,
};
pub use joint_sensitivity_uncertainty::JointSamplingWire;
pub use learned_continuous::{
    LearnedContinuousBootstrapInterval, LearnedContinuousResult, PreparedLearnedContinuous,
    consume_learned_continuous_artifact,
};
pub use learned_trial::{LearnedTrialResult, LearnedTrialState};
pub use measurement_model::{
    CategoricalTarget, ConsumedMeasurement, MeasurementAnalysisBinding, MeasurementDetail,
    MeasurementEstimate, MeasurementInput, MeasurementModelRefusal, MeasurementRefresh,
    PreparedMeasurementModel, consume_measurement_model_artifact,
};
pub use mechanism_composition::{
    ConsumedComposition, DependenceInput, FirstOrderInterval, MechanismCompositionExport,
    MechanismCompositionRefusal, MechanismCompositionRequest, MechanismInput, MechanismRefit,
    MechanismSource, PreparedMechanismComposition, PreparedProviderComposition,
    ProviderComposedSample, ProviderCompositionRequest, ProviderLawInput, ProviderLawOperation,
    ProviderLawOrigin, ProviderMonteCarloMean, consume_mechanism_composition_artifact,
};
pub use mechanism_revision::{
    DecisionArm, DiscoveredEdge, DiscoveredEndpoint, DiscoveredMark, DiscoveredStructureView,
    JointBetweenSpec, JointMemberSpec, JointPoolingSpec, JointWithinSpec, MechanismPoolingRequest,
    MechanismRevisionExport, MechanismRevisionReport, MechanismRevisionSession, OwnedDerivation,
    PooledMechanismSet, PoolingMemberSpec, ProposalKind, ProposalReport, ProposedChange,
    ProposedMechanism, RetainedDerivation, RevisionOptions, RevisionProposal, RevisionProposalId,
    RevisionVerification, StackCandidate, StackValidation, StackedMechanismComposition,
    StackingConfig, consume_mechanism_revision_artifact,
};
pub use missing_support::{
    MissingInference, MissingModality, MissingRouteCell, MissingRouteSupport,
    missing_support_table, route_missing_support,
};
pub use mixed_source::{MixedSourceResult, PreparedMixedSource, consume_mixed_source_artifact};
pub use mz_transport::{MzTransportResult, PreparedMzTransport, consume_mz_transport_artifact};
pub use predictive_assessment::{
    PredictiveAssessmentRefusal, PreparedPredictiveAssessment, RetainedPredictiveReplicates,
    consume_predictive_assessment_artifact, consume_predictive_assessment_artifact_expecting,
    fit_declaration_from_ledger, observation_keys_from_ledger, posterior_predictive_predictor,
};
pub use preflight::{
    ArmCount, ArmSpec, ArmWeightEss, BatchPreflightReport, ColumnMissingness, ColumnPriority,
    ColumnWeight, DependentColumn, DroppedColumn, DuplicateGroup, FindingSeverity,
    FittedPropensity, NuisanceFitDiagnostics, PreflightFinding, PreflightInput, PreflightReport,
    PropensityOutcome, RankDropPlan, RankDropPolicy, RankReport, ScoreQuantile, SpanCheck,
    fit_diagnostics_design, plan_rank_drop, preflight_design,
};
pub use propagation_chain::{
    ChainAuthority, FamilyDependence, FamilyEstimate, FamilyTable, PropagationChain,
    consume_propagation_chain, family_table, independent_product_table,
};
pub use propagation_chain_decision::{
    ChainDecisionError, ChainDecisionPlan, ChainDecisionResult, compile_chain_decision,
    consume_chain_decision,
};
#[allow(deprecated)]
pub use propagation_chain_decision::{
    compile_action_world_chain_decision, compile_transported_law_chain_decision,
};
pub use propagation_chain_robust_decision::{
    ChainRobustDecisionPlan, ChainRobustDecisionResult, RobustActionBound, RobustConstraintBound,
    compile_chain_robust_decision, consume_chain_robust_decision,
};
pub use provider_callbacks::{
    CallbackConnectionError, CallbackExecution, CallbackExecutionError, CallbackExecutionPolicy,
    CallbackRegistrationError, CallbackResume, CallbackSession, FnCallback, ProviderCallback,
    check_callback_connection, check_claim_to_callback, consume_callback_result,
    export_callback_result, forecast_law_from_sample, inspect_callback_result,
    predictive_law_source, refuse_identification_evidence, refuse_interval, refuse_joint_law,
    refuse_native_trust, refuse_posterior_guarantee, register_callback_source,
    supersede_callback_source, verification_holds,
};
pub use provider_law::{
    ProbePlan, ProviderClosedForm, VerifiedProviderLaw, closed_form_digest, verify_provider_law,
    verify_provider_law_with_closed_form,
};
pub use rank_drop_estimate::{RankDropEstimate, estimate_with_rank_drop};
pub use recovery::{
    ObservationRecoveryResult, PreparedObservationRecovery, RecoveryEvaluation,
    consume_observation_recovery_artifact,
};
pub use scientific_bridge::{
    BridgeChainCompileError, BridgeInspection, ConsumedScientificBridge,
    ConsumedScientificBridgeDistribution, DistributionBridgeInspection, PreparedScientificBridge,
    PreparedScientificBridgeDistribution, ScientificBridgeDistributionResult,
    ScientificBridgeExport, ScientificBridgeRefusal, ScientificBridgeResult,
    consume_scientific_bridge_artifact, consume_scientific_bridge_distribution_artifact,
    scientific_bridge_artifact_shape,
};
pub use smoothed_dose::{
    PreparedSmoothedDose, SmoothedDoseInterval, SmoothedDosePosteriorResult, SmoothedDoseResult,
    consume_smoothed_dose_artifact, consume_smoothed_dose_posterior_artifact,
    consume_smoothed_dose_posterior_artifact_with_context,
};
pub use statistical::{
    DeferredStatisticalTransport, StatisticalBindingView, StatisticalContrast,
    StatisticalPreparedState, StatisticalStudyInspection, StatisticalStudyResult,
};
#[allow(deprecated, reason = "the deprecated direct entry stays reachable at its 3.0.0 path")]
pub use temporal_extensions::temporal_dependent_interval;
pub use temporal_extensions::{
    IntervalEstimand, TemporalInitialState, TemporalWindow, consume_period_refresh_artifact,
    consume_temporal_initial_state_artifact, consume_temporal_refresh_artifact,
};
pub use temporal_transport::{
    PreparedTemporalTransport, SequenceEndpoints, consume_temporal_transport_artifact,
};
pub use tier_diagnostics::{
    TierDesign, TierDiagnostics, TierDiagnosticsError, TierEvalue, TierPointEvalue, TierScenario,
    tier_diagnostics,
};
pub use transport_common::EvidenceSearch;
pub use transport_grid::{
    DeferredTransportGrid, TransportGridData, TransportGridFailure, TransportGridPoint,
    TransportGridQuery, TransportGridResult, TransportGridState,
};
pub use transport_scenarios::{
    EmpiricalScenarioInput, PreparedTransportScenarios, consume_transport_scenarios_artifact,
};
pub use z_transport::{PreparedZTransport, ZTransportResult, consume_z_transport_artifact};
pub use z_transport_sensitivity_artifact::ZTransportSensitivityArtifactWire;
mod graph_posterior_target;
mod helpers;
mod identification_cache;
pub(crate) mod identification_seal;
mod latency;
pub(crate) mod lowering;
mod posterior_binding;
mod prepared;
pub(crate) mod proof_support;
mod route_guards;
mod stage;
pub(crate) mod streamed_route;
mod transport_common;
pub(crate) use graph_posterior_target::GraphPosteriorEffectTarget;
pub(crate) use prepared::IdentificationCache;

pub use antecedent_contract::{
    BlockedOperation, NextAction, OperationKind, OperationReadiness, OperationReport,
    PremiseChange, SemanticApplicability, SupportedNeighbor,
};
pub use batch::{
    BatchQuery, BatchStudy, CandidateProcedure, CandidateScreen, CandidateSelection,
    CellFamilyContrast, CompletedBatch, PreparedBatch, SharedBatchDesign, SharedCovariateDesign,
};
pub use batch_export::{TidyKind, TidyRow};
pub use batch_retarget::{
    BATCH_RETARGET_SCOPE_NOTE, BandMember, BatchRetargetError, BatchRetargetReport,
    BatchRetargetRequest, BatchScores, ClaimPoint, ClaimReport, ContrastPoint, ContrastReport,
    FamilyCovariance, MemberFailure, RetargetClaim, RetargetContrast, ScoreSource,
    SimultaneousBand, UncertaintyKind,
};
// Max-t evaluator entries kept for the calibration wiring (the published route is
// `BatchRetargetReport::simultaneous_interval`).
#[doc(hidden)]
pub use batch_retarget::max_t_critical_value;
pub use builder::{InterferenceSpec, RdConfig, RefuteSuite, StudyBuilder, TransportTrialSpec};
pub use candidate_screen_units::{ScreenSplitReceipt, ScreenUnits};
pub(crate) use contract::assumption_label;
pub use contract::{
    CausalContract, Needs, PreparedInspection, ReuseSection, association_reasoning,
    bind_graphless_reasoning, derive, operation_report, preview_obligation,
};
#[allow(deprecated, reason = "the deprecated direct path stays reachable until its removal")]
pub use decision_contract_facade::evaluate_transported_decision;
pub use decision_contract_facade::{
    ActionRobustness, AdaptedClaims, AdaptedDecision, AdapterError, AdmissibilityError,
    AdmissibilityRules, AdmissibleContractArtifact, AdmissibleDecisionContract, AtomSupport,
    BoundDecisionContract, BoundTransportedDecision, ClaimProbability, ClaimProfile,
    DecisionClaimKind, DecisionDeclaredExclusion, DecisionFacadeRefusal, DecisionSupportRule,
    DecisionUncertaintyKind, ExternalCallbackReceipt, ExternalTrustLimit, IdentifiedActionRange,
    IdentifiedSetDecision, IdentifiedUtility, IdentifiedVerdict, InputSupport, ReplayReceipt,
    RobustDecisionResult, RobustResultArtifact, RobustVerdict, RobustnessError, SuppliedClaim,
    SupportPolicy, SupportShortfall, TransportDeclaration, TransportReceipt, TransportedDecision,
    TransportedDecisionInspection, TransportedDemand, TransportedRefusal,
    TransportedRepresentation, TransportedResponse, TransportedRoute, TransportedValue,
    UncertaintyRequirement, adapt_finite_scenarios, adapt_graph_dependent_claims,
    adapt_point_claim, adapt_weighted_graph_atoms, assess_robustness, contract_needs_law,
    evaluate_adapted, evaluate_identified_sets, evaluate_robust, utility_interval,
};
pub use execute::DagResponseOrigin;
pub use execute::Study;
pub use execute::{
    BAYESIAN_REALIZATION, DECISION_NEXT_ATTEMPTS, DISTRIBUTIONAL_CARRIER, DecisionCarrierError,
    DecisionCompileRequest, DecisionDemand, INTERVENTIONAL_LAW, MissingCarrier, PublishedCarriers,
    ROBUST_OVER_IDENTIFIED_SET, ScoredDecision, score_decision,
};
pub use execute::{CompiledDecisionProgram, CompiledEvsiProgram};
pub use latency::{
    ComputeBudget, INTERACTIVE_BOOTSTRAP, INTERACTIVE_ENVELOPE_ATOM_BYTES,
    INTERACTIVE_MAX_ENVELOPE_GRAPHS, INTERACTIVE_N_DRAWS, LatencyMode, REPORT_BOOTSTRAP,
    REPORT_N_DRAWS, ResolvedLatencyBudget, STANDARD_BOOTSTRAP, STANDARD_N_DRAWS,
    interactive_admitted_envelope_atoms, refuse_non_report_hmc,
};
pub use prepared::{
    CachedTemporalIdentification, CheckedAdmgGraphPosteriorResponseInfo, CheckedAttributionInfo,
    CheckedBayesianBasisAteInfo, CheckedBayesianClassConditionalInfo,
    CheckedBayesianGraphPosteriorAteInfo, CheckedBayesianRobustAteInfo,
    CheckedBayesianTemporalDagEffectInfo, CheckedCellAipwResponseInfo,
    CheckedClassGraphPosteriorEffectInfo, CheckedConditionalEffectInfo,
    CheckedGraphPosteriorEffectInfo, CheckedGraphPosteriorResponseInfo, CheckedInterferenceInfo,
    CheckedStaticClassEffectInfo, CheckedStaticClassResponseInfo, CheckedStaticMediationInfo,
    CheckedTemporalClassEffectInfo, CheckedTemporalClassMediationInfo,
    CheckedTemporalDagEffectInfo, CheckedTemporalDagResponseInfo, CheckedTemporalMediationInfo,
    CheckedTemporalMediationProofMass, CheckedTemporalMediationTargetInfo,
    CheckedUnknownTieredAverageInfo, PreparedIdentificationView, PreparedStudy,
    TemporalMediationProofMassBasis,
};
pub use prepared::{
    CheckedBayesianTemporalClassEffectInfo, CheckedTemporalGraphPosteriorEffectInfo,
};
pub use prepared::{
    CheckedDerivativeResponseInfo, CheckedPropensityInfo, CheckedStaticDagResponseInfo,
    RetainedOperation,
};
pub use prepared::{CheckedTemporalClassResponseInfo, CheckedTemporalGraphPosteriorResponseInfo};
pub use stage::{StageEvent, StageResultSink};

pub(crate) use checked_temporal_response::{
    CheckedTemporalResponseOperation, TemporalResponseHorizonEvidence, temporal_response_is_direct,
};
pub use execute::{CheckedBayesianSpecialistInfo, CheckedTransportTrialInfo};
pub(crate) use execute::{
    parametric_scm_identification, parametric_scm_identification_over, response_witness_ate,
};

pub mod proposal_arrival;
pub mod recalc_attempt;
pub mod recalc_bayesian;
pub mod recalc_external;
pub mod recalc_joint_bayesian;
/// Shared finite static response and multi-source transport recalculation.
pub mod recalc_static;
/// Checked incremental update of a retained hierarchical or reweighted GLM likelihood state.
pub mod recalc_update;

/// Shared native response and two executing attested callback branches.
pub mod recalc_composite;

/// Conversion of a legacy posterior artifact into an aligned joint distribution.
pub mod legacy_posterior;
pub mod sensitivity_source;
/// Independently retained original source diagnostics and contributor mappings.
pub mod source_evidence;
pub mod source_projection;
mod temporal_admg_contrast;
mod temporal_iv_identification;
mod white_innovation_window;

#[doc(hidden)]
pub use temporal_extensions::validate_temporal_dependent_interval;

/// Retained nonlinear equilibrium programs and independent artifact replay.
pub use antecedent_io::cyclic_system_artifact::{
    CyclicExecutionReport, CyclicExecutionRequest, CyclicFitRequest, consume_cyclic_artifact,
    consume_cyclic_artifact_expecting,
};

/// Typed continuous-time and equation-system execution with independent replay.
pub use antecedent_io::cyclic_family_artifact::{
    CyclicFamilyAnswer, CyclicFamilyReport, CyclicFamilyRequest, CyclicInterventionWorld,
    CyclicWorldAnswer, CyclicWorldWire, RecoveredDrawOriginWire, consume_cyclic_family,
    consume_cyclic_family_expecting,
};

pub mod bridge_transport_decision;
pub mod bridge_transport_premise_assessment;
/// Cyclic specialization of the common retained prepared-analysis handle.
pub mod cyclic;
pub mod cyclic_action_world_decision;
pub mod cyclic_component_composition;
pub mod cyclic_evidence;
pub mod cyclic_posterior_action_decision;
pub mod cyclic_target_feedback_decision;
pub mod rpcmci_portable;
pub mod sampling_assumption_union;
pub mod sequential_policy_reliability;
pub mod temporal_linear_prediction;
pub mod temporal_path_transport;
pub mod transport_identification;
pub use cyclic_component_composition::{
    ComponentFeedbackError, ComponentFeedbackRequest, ComponentFeedbackWorld, FeedbackConnection,
    PreparedComponentFeedback, ScalarFeedbackComponent, VectorFeedbackComponent,
    VectorFeedbackConnection, VectorFeedbackOutput, VectorFeedbackRequest,
    prepare_component_feedback, prepare_component_feedback_with_ledger,
    prepare_vector_component_feedback, prepare_vector_component_feedback_with_ledger,
};

/// Checked nonlinear two-channel panel compiler and retained programs.
pub mod joint_panel;

pub use prepared::{JointResponseResult, PreparedJointResponse};

mod data_diagnostics;
pub use data_diagnostics::{
    DataDiagnosticCheck, DataDiagnosticColumn, DataDiagnosticContext, DataDiagnosticFinding,
    DataDiagnostics, DataDiagnosticsError, DataDiagnosticsReport, diagnose_data,
};

pub mod checked_claim_composition;

pub mod robust_decision;

#[cfg(test)]
#[path = "propagation_chain_decision_tests.rs"]
mod propagation_chain_decision_tests;

/// Bounded, non-inferential preparation of event histories.
pub mod temporal_panel;

#[cfg(test)]
macro_rules! assert_chain_fixture {
    ($name:literal, $fixture:expr, $identity:expr, $bytes:expr, $record:expr, $program:expr) => {{
        let bytes = $fixture;
        let (record, program) =
            $identity.trim_end().split_once('\n').expect("retained and lowered identities");
        let program = antecedent_core::SemanticDigest::from_bytes(
            antecedent_core::identity::digest_from_lower_hex(program).expect("lowered digest"),
        );
        assert_eq!($record, record, "{} retained identity", $name);
        assert_eq!($program, program, "{} lowered program identity", $name);
        assert_eq!($bytes, bytes, "{} artifact bytes", $name);
        (bytes.as_slice(), record, program)
    }};
}

#[cfg(test)]
use assert_chain_fixture;

/// Quantile effect returned by the declared-grid calculation.
pub use antecedent_estimate::randomized_quantile::RandomizedQuantileEffect;
