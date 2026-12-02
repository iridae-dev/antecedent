//! The capability unit constants of the compiled routes, generated from the units the
//! lowering registry rows name (crates/antecedent/src/analysis/lowering) by
//! `scripts/generate_compiled_units.py`. Do not edit.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "a unit constant is read once a module binds its route")]

use super::unit::UnitId;

pub(crate) const ADAPTIVE_INFERENCE_ADAPTIVE_WEIGHTING: UnitId =
    UnitId::new("adaptive_inference.adaptive_weighting");
pub(crate) const ADAPTIVE_INFERENCE_ANYTIME_VALID_SEQUENCE: UnitId =
    UnitId::new("adaptive_inference.anytime_valid_sequence");
pub(crate) const ADAPTIVE_INFERENCE_BAYESIAN_POSTERIOR: UnitId =
    UnitId::new("adaptive_inference.bayesian_posterior");
pub(crate) const ADAPTIVE_INFERENCE_DECISION_THEORETIC_STOPPING: UnitId =
    UnitId::new("adaptive_inference.decision_theoretic_stopping");
pub(crate) const ADAPTIVE_INFERENCE_GROUP_SEQUENTIAL: UnitId =
    UnitId::new("adaptive_inference.group_sequential");
pub(crate) const ADAPTIVE_INFERENCE_PARTICIPANT_FAMILY: UnitId =
    UnitId::new("adaptive_inference.participant_family");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_ANYTIME_EXCLUSION: UnitId =
    UnitId::new("adaptive_inference.procedure_anytime_exclusion");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_BAYESIAN_MARTINGALE_GAP: UnitId =
    UnitId::new("adaptive_inference.procedure_bayesian_martingale_gap");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_DECISION_REPORT: UnitId =
    UnitId::new("adaptive_inference.procedure_decision_report");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_LAW: UnitId =
    UnitId::new("adaptive_inference.procedure_law");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_ORDERED_P_VALUE: UnitId =
    UnitId::new("adaptive_inference.procedure_ordered_p_value");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_REPEATED_MEASURES: UnitId =
    UnitId::new("adaptive_inference.procedure_repeated_measures");
pub(crate) const ADAPTIVE_INFERENCE_PROCEDURE_WEIGHTING_SIMULATION: UnitId =
    UnitId::new("adaptive_inference.procedure_weighting_simulation");
pub(crate) const ADAPTIVE_INFERENCE_REPEATED_MEASURES_WEIGHTING: UnitId =
    UnitId::new("adaptive_inference.repeated_measures_weighting");
pub(crate) const ADAPTIVE_INFERENCE_UNSUPPORTED_GUARANTEES: UnitId =
    UnitId::new("adaptive_inference.unsupported_guarantees");
pub(crate) const ASSOCIATION_CONJUGATE_COUNT_POSTERIOR: UnitId =
    UnitId::new("association.conjugate_count_posterior");
pub(crate) const ATTRIBUTION_MECHANISM_CHANGE_DETECTION: UnitId =
    UnitId::new("attribution.mechanism_change_detection");
pub(crate) const ATTRIBUTION_UNIT_CHANGE: UnitId = UnitId::new("attribution.unit_change");
pub(crate) const CATEGORICAL_TREATMENT_COMPILED_CANDIDATE: UnitId =
    UnitId::new("categorical_treatment.compiled_candidate");
pub(crate) const CHOICE_INFERENCE_HIERARCHICAL_POSTERIOR: UnitId =
    UnitId::new("choice_inference.hierarchical_posterior");
pub(crate) const CHOICE_INFERENCE_HIERARCHICAL_STOPPING: UnitId =
    UnitId::new("choice_inference.hierarchical_stopping");
pub(crate) const CHOICE_INFERENCE_HIERARCHICAL_STUDY_RANKING: UnitId =
    UnitId::new("choice_inference.hierarchical_study_ranking");
pub(crate) const CHOICE_INFERENCE_INTERVAL_CANDIDATES: UnitId =
    UnitId::new("choice_inference.interval_candidates");
pub(crate) const CHOICE_INFERENCE_OPERATING_CHARACTERISTICS: UnitId =
    UnitId::new("choice_inference.operating_characteristics");
pub(crate) const CHOICE_INFERENCE_POOLED_POSTERIOR: UnitId =
    UnitId::new("choice_inference.pooled_posterior");
pub(crate) const CHOICE_INFERENCE_POOLED_STOPPING: UnitId =
    UnitId::new("choice_inference.pooled_stopping");
pub(crate) const CHOICE_INFERENCE_POOLED_STUDY_RANKING: UnitId =
    UnitId::new("choice_inference.pooled_study_ranking");
pub(crate) const COHORT_DECISION_DECLARED_SHIFT: UnitId =
    UnitId::new("cohort_decision.declared_shift");
pub(crate) const COHORT_DECISION_INTERVAL: UnitId = UnitId::new("cohort_decision.interval");
pub(crate) const COHORT_DECISION_MEAN_CONTRAST: UnitId =
    UnitId::new("cohort_decision.mean_contrast");
pub(crate) const COMPOSITION_BOUNDARY: UnitId = UnitId::new("composition.boundary");
pub(crate) const COMPOSITION_BUNDLE: UnitId = UnitId::new("composition.bundle");
pub(crate) const COMPOSITION_CHAIN_DECISION: UnitId = UnitId::new("composition.chain_decision");
pub(crate) const COMPOSITION_CHAIN_ROBUST_DECISION: UnitId =
    UnitId::new("composition.chain_robust_decision");
pub(crate) const COMPOSITION_CHECKED_STUDY_CLAIM: UnitId =
    UnitId::new("composition.checked_study_claim");
pub(crate) const COMPOSITION_FLAGSHIP_MIXED: UnitId = UnitId::new("composition.flagship_mixed");
pub(crate) const COMPOSITION_FLAGSHIP_PERIOD_UPDATE: UnitId =
    UnitId::new("composition.flagship_period_update");
pub(crate) const COMPOSITION_FLAGSHIP_PRIOR_UPDATE: UnitId =
    UnitId::new("composition.flagship_prior_update");
pub(crate) const COMPOSITION_FLAGSHIP_UTILITY_UPDATE: UnitId =
    UnitId::new("composition.flagship_utility_update");
pub(crate) const COMPOSITION_LANGUAGE_PARITY: UnitId = UnitId::new("composition.language_parity");
pub(crate) const COMPOSITION_MULTI_SOURCE: UnitId = UnitId::new("composition.multi_source");
pub(crate) const COMPOSITION_NATIVE_RESPONSE_CLAIMS: UnitId =
    UnitId::new("composition.native_response_claims");
pub(crate) const COMPOSITION_PROPAGATION_CHAIN: UnitId =
    UnitId::new("composition.propagation_chain");
pub(crate) const COMPOSITION_ROLLOUT_STATE: UnitId = UnitId::new("composition.rollout_state");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("composition.sampling_assumption_union");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_PANEL_BLOCK: UnitId =
    UnitId::new("composition.sampling_assumption_union.panel_block");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_STRATIFIED_CLUSTER: UnitId =
    UnitId::new("composition.sampling_assumption_union.stratified_cluster");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_STRATIFIED_MOVING_BLOCK: UnitId =
    UnitId::new("composition.sampling_assumption_union.stratified_moving_block");
pub(crate) const COMPOSITION_SOURCE_EVIDENCE: UnitId = UnitId::new("composition.source_evidence");
pub(crate) const COMPOSITION_VERIFIERS: UnitId = UnitId::new("composition.verifiers");
pub(crate) const COUNTERFACTUAL_ADMG_EXACT_EVALUATION: UnitId =
    UnitId::new("counterfactual.admg_exact_evaluation");
pub(crate) const COUNTERFACTUAL_DAG_EDGE_EFFECT: UnitId =
    UnitId::new("counterfactual.dag_edge_effect");
pub(crate) const COUNTERFACTUAL_GCM_CONTRAST_SET: UnitId =
    UnitId::new("counterfactual.gcm_contrast_set");
pub(crate) const COUNTERFACTUAL_TEMPORAL_FIXED_POPULATION: UnitId =
    UnitId::new("counterfactual.temporal_fixed_population");
pub(crate) const COUNTERFACTUAL_TRANSPORT_GENERAL: UnitId =
    UnitId::new("counterfactual.transport_general");
pub(crate) const COUNTERFACTUAL_TRANSPORT_SAMPLED: UnitId =
    UnitId::new("counterfactual.transport_sampled");
pub(crate) const COUNTERFACTUAL_TRANSPORT_SAMPLED_INTERVAL: UnitId =
    UnitId::new("counterfactual.transport_sampled_interval");
pub(crate) const COUNTERFACTUAL_TRANSPORTED_ADDITIVE: UnitId =
    UnitId::new("counterfactual.transported_additive");
pub(crate) const CROSS_WORLD_EXECUTION_FINITE_MARKOVIAN_SCM: UnitId =
    UnitId::new("cross_world_execution.finite_markovian_scm");
pub(crate) const CROSS_WORLD_EXECUTION_SAMPLED_AND_INTERVAL_READINGS: UnitId =
    UnitId::new("cross_world_execution.sampled_and_interval_readings");
pub(crate) const CROSS_WORLD_EXECUTION_TEMPORAL_SELECTIVE: UnitId =
    UnitId::new("cross_world_execution.temporal_selective");
pub(crate) const CROSS_WORLD_EXECUTION_WHOLE_PATH_SPREAD: UnitId =
    UnitId::new("cross_world_execution.whole_path_spread");
pub(crate) const CYCLIC_ACTION_WORLD_DECISIONS: UnitId =
    UnitId::new("cyclic.action_world_decisions");
pub(crate) const CYCLIC_COMPONENT_POSTERIOR_DECISIONS: UnitId =
    UnitId::new("cyclic.component_posterior_decisions");
pub(crate) const CYCLIC_CYCLIC_FAMILY: UnitId = UnitId::new("cyclic.cyclic_family");
pub(crate) const CYCLIC_EXTERNAL_MECHANISMS: UnitId = UnitId::new("cyclic.external_mechanisms");
pub(crate) const CYCLIC_GENERAL_SYSTEMS: UnitId = UnitId::new("cyclic.general_systems");
pub(crate) const DATA_DIAGNOSTICS: UnitId = UnitId::new("data.diagnostics");
pub(crate) const DATA_DIAGNOSTICS_BATCH: UnitId = UnitId::new("data.diagnostics_batch");
pub(crate) const DATA_DIAGNOSTICS_PREPARED: UnitId = UnitId::new("data.diagnostics_prepared");
pub(crate) const DATA_FILE_WEIGHTED_GAUSSIAN: UnitId = UnitId::new("data.file_weighted_gaussian");
pub(crate) const DECISION_COMPILED_JOINT_SCENARIOS: UnitId =
    UnitId::new("decision.compiled_joint_scenarios");
pub(crate) const DECISION_CONTRACT: UnitId = UnitId::new("decision.contract");
pub(crate) const DECISION_EXPERIMENTAL_MARGIN_INTERVAL_CANDIDATES: UnitId =
    UnitId::new("decision.experimental_margin.interval_candidates");
pub(crate) const DECISION_FINITE_ACTION_INVERSE: UnitId =
    UnitId::new("decision.finite_action_inverse");
pub(crate) const DECISION_FINITE_ACTION_INVERSE_BAYESIAN: UnitId =
    UnitId::new("decision.finite_action_inverse.bayesian");
pub(crate) const DECISION_FUNCTIONAL_INVERSE: UnitId = UnitId::new("decision.functional_inverse");
pub(crate) const DECISION_FUNCTIONAL_INVERSE_BAYESIAN: UnitId =
    UnitId::new("decision.functional_inverse.bayesian");
pub(crate) const DECISION_FUNCTIONALS: UnitId = UnitId::new("decision.functionals");
pub(crate) const DECISION_FUNCTIONALS_BAYESIAN: UnitId =
    UnitId::new("decision.functionals.bayesian");
pub(crate) const DECISION_ROBUST_VERDICTS: UnitId = UnitId::new("decision.robust_verdicts");
pub(crate) const DECISION_SCENARIO_CLAIMS: UnitId = UnitId::new("decision.scenario_claims");
pub(crate) const DECISION_SENSITIVITY_COMPOSITION: UnitId =
    UnitId::new("decision.sensitivity_composition");
pub(crate) const DECISION_STRUCTURAL_POLICY: UnitId = UnitId::new("decision.structural_policy");
pub(crate) const DECISION_STRUCTURAL_ROBUSTNESS: UnitId =
    UnitId::new("decision.structural_robustness");
pub(crate) const DECISION_TRANSPORTED_SOURCE: UnitId = UnitId::new("decision.transported_source");
pub(crate) const DECISION_EVIDENCE_ADAPTIVE_REGIME: UnitId =
    UnitId::new("decision_evidence.adaptive_regime");
pub(crate) const DECISION_EVIDENCE_CLUSTER: UnitId = UnitId::new("decision_evidence.cluster");
pub(crate) const DECISION_EVIDENCE_EXCURSION: UnitId = UnitId::new("decision_evidence.excursion");
pub(crate) const DECISION_EVIDENCE_EXCURSION_PANEL_BRIDGE: UnitId =
    UnitId::new("decision_evidence.excursion_panel_bridge");
pub(crate) const DECISION_EVIDENCE_JOINT_EXCURSION_PANEL_BRIDGE: UnitId =
    UnitId::new("decision_evidence.joint_excursion_panel_bridge");
pub(crate) const DECISION_EVIDENCE_MATCHED_PAIRS: UnitId =
    UnitId::new("decision_evidence.matched_pairs");
pub(crate) const DECISION_EVIDENCE_STATIC_REGIME: UnitId =
    UnitId::new("decision_evidence.static_regime");
pub(crate) const DECISION_EVIDENCE_STATIC_REGIME_BOOTSTRAP: UnitId =
    UnitId::new("decision_evidence.static_regime_bootstrap");
pub(crate) const DECISION_EVIDENCE_SWITCHBACK: UnitId = UnitId::new("decision_evidence.switchback");
pub(crate) const DECISION_RELIABILITY_DERIVED_NUMERICAL_INTERVAL: UnitId =
    UnitId::new("decision_reliability.derived_numerical_interval");
pub(crate) const DECISION_RELIABILITY_OPTIMALITY_CONFIDENCE_SET: UnitId =
    UnitId::new("decision_reliability.optimality_confidence_set");
pub(crate) const DECISION_RELIABILITY_RANKING_PROBABILITY_INTERVAL: UnitId =
    UnitId::new("decision_reliability.ranking_probability_interval");
pub(crate) const DECISION_RELIABILITY_RANKING_STATEMENT: UnitId =
    UnitId::new("decision_reliability.ranking_statement");
pub(crate) const DECISION_RELIABILITY_SAMPLED_DECISION: UnitId =
    UnitId::new("decision_reliability.sampled_decision");
pub(crate) const DECISION_RELIABILITY_SELECTION_AWARE_EVALUATION: UnitId =
    UnitId::new("decision_reliability.selection_aware_evaluation");
pub(crate) const DECISION_RELIABILITY_SELECTION_CORRECTED_INTERVAL: UnitId =
    UnitId::new("decision_reliability.selection_corrected_interval");
pub(crate) const DESIGN_ADAPTIVE_POLICY_SEARCH: UnitId =
    UnitId::new("design.adaptive_policy_search");
pub(crate) const DESIGN_CALLER_REPAIR_RANKING: UnitId = UnitId::new("design.caller_repair_ranking");
pub(crate) const DESIGN_CONDITIONAL_STUDY_RANKING: UnitId =
    UnitId::new("design.conditional_study_ranking");
pub(crate) const DESIGN_CONTRACT_BOUND_RANKING: UnitId =
    UnitId::new("design.contract_bound_ranking");
pub(crate) const DESIGN_EVIDENCE_OBLIGATIONS: UnitId = UnitId::new("design.evidence_obligations");
pub(crate) const DESIGN_EVIDENCE_PLAN: UnitId = UnitId::new("design.evidence_plan");
pub(crate) const DESIGN_EVSI: UnitId = UnitId::new("design.evsi");
pub(crate) const DESIGN_EXPERIMENT_PLANNING: UnitId = UnitId::new("design.experiment_planning");
pub(crate) const DESIGN_EXTERNAL_SIGNAL: UnitId = UnitId::new("design.external_signal");
pub(crate) const DESIGN_FALLBACK_EVIDENCE_NEEDS: UnitId =
    UnitId::new("design.fallback_evidence_needs");
pub(crate) const DESIGN_IDENTIFICATION_REPAIR: UnitId = UnitId::new("design.identification_repair");
pub(crate) const DESIGN_INTEGRATED_SCHEDULE_DECISION: UnitId =
    UnitId::new("design.integrated_schedule_decision");
pub(crate) const DESIGN_OBJECTIVE_RANKING: UnitId = UnitId::new("design.objective_ranking");
pub(crate) const DESIGN_PRIOR_SIGNAL_PLANNING: UnitId = UnitId::new("design.prior_signal_planning");
pub(crate) const DESIGN_PROPOSAL_ARRIVAL: UnitId = UnitId::new("design.proposal_arrival");
pub(crate) const DESIGN_PROPOSAL_RECEIPT: UnitId = UnitId::new("design.proposal_receipt");
pub(crate) const DESIGN_RANKING_ARTIFACT: UnitId = UnitId::new("design.ranking_artifact");
pub(crate) const DESIGN_REPAIR_BOUND_RANKING: UnitId = UnitId::new("design.repair_bound_ranking");
pub(crate) const DESIGN_REPAIR_SEARCH_RECEIPT: UnitId = UnitId::new("design.repair_search_receipt");
pub(crate) const DESIGN_STRUCTURE_IDENTIFICATION: UnitId =
    UnitId::new("design.structure_identification");
pub(crate) const DESIGN_STUDY_CANDIDATE: UnitId = UnitId::new("design.study_candidate");
pub(crate) const DESIGN_STUDY_PLANNING: UnitId = UnitId::new("design.study_planning");
pub(crate) const DISCOVERY_LEARNED_RPCMCI_REPLAY: UnitId =
    UnitId::new("discovery.learned_rpcmci_replay");
pub(crate) const DISCOVERY_PER_POPULATION: UnitId = UnitId::new("discovery.per_population");
pub(crate) const DISCOVERY_POOLED_IMPUTATION_POSTERIOR: UnitId =
    UnitId::new("discovery.pooled_imputation_posterior");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_ANALYSIS: UnitId =
    UnitId::new("discovery.sample_split_analysis");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_CLUSTER: UnitId =
    UnitId::new("discovery.sample_split_analysis_effect_cluster");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_HC1: UnitId =
    UnitId::new("discovery.sample_split_analysis_effect_hc1");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_ANALYSIS_EFFECT_HC3: UnitId =
    UnitId::new("discovery.sample_split_analysis_effect_hc3");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_EFFECT: UnitId =
    UnitId::new("discovery.sample_split_effect");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_PARENT_SET_EFFECT: UnitId =
    UnitId::new("discovery.sample_split_parent_set_effect");
pub(crate) const DISCOVERY_STRUCTURE_POSTERIOR: UnitId =
    UnitId::new("discovery.structure_posterior");
pub(crate) const DISTRIBUTION_ALIGNED_JOINT_DRAWS: UnitId =
    UnitId::new("distribution.aligned_joint_draws");
pub(crate) const DISTRIBUTION_JOINT_ALIGNMENT: UnitId = UnitId::new("distribution.joint_alignment");
pub(crate) const DISTRIBUTION_MAPPED_POSTERIOR_TRANSFER: UnitId =
    UnitId::new("distribution.mapped_posterior_transfer");
pub(crate) const DISTRIBUTION_MEANINGS: UnitId = UnitId::new("distribution.meanings");
pub(crate) const ESTIMATE_BATCH_JOINT_FAMILY: UnitId = UnitId::new("estimate.batch_joint_family");
pub(crate) const ESTIMATE_BATCH_RETARGET_COVARIANCE: UnitId =
    UnitId::new("estimate.batch_retarget_covariance");
pub(crate) const ESTIMATE_BATCH_RETARGET_COVARIANCE_BAYESIAN: UnitId =
    UnitId::new("estimate.batch_retarget_covariance.bayesian");
pub(crate) const ESTIMATE_CATEGORICAL_TREATMENT: UnitId =
    UnitId::new("estimate.categorical_treatment");
pub(crate) const ESTIMATE_CATEGORICAL_TREATMENT_BAYESIAN: UnitId =
    UnitId::new("estimate.categorical_treatment.bayesian");
pub(crate) const ESTIMATE_CLUSTERED_DML_AIPW: UnitId = UnitId::new("estimate.clustered_dml_aipw");
pub(crate) const ESTIMATE_CLUSTERED_DML_AIPW_BAYESIAN: UnitId =
    UnitId::new("estimate.clustered_dml_aipw.bayesian");
pub(crate) const ESTIMATE_COMPACT_RUNTIME_EXPORT: UnitId =
    UnitId::new("estimate.compact_runtime_export");
pub(crate) const ESTIMATE_DESCRIPTIVE_COMPARISON: UnitId =
    UnitId::new("estimate.descriptive_comparison");
pub(crate) const ESTIMATE_DML_SCORE_COVARIANCE: UnitId =
    UnitId::new("estimate.dml_score_covariance");
pub(crate) const ESTIMATE_DOSE_GRID_BIAS_AWARE: UnitId =
    UnitId::new("estimate.dose_grid_bias_aware");
pub(crate) const ESTIMATE_DOSE_GRID_FUNCTIONAL: UnitId =
    UnitId::new("estimate.dose_grid_functional");
pub(crate) const ESTIMATE_DOSE_GRID_FUNCTIONAL_BAYESIAN: UnitId =
    UnitId::new("estimate.dose_grid_functional.bayesian");
pub(crate) const ESTIMATE_DOSE_GRID_POSTERIOR: UnitId = UnitId::new("estimate.dose_grid_posterior");
pub(crate) const ESTIMATE_FACTORIZED_JOINT_CELLS: UnitId =
    UnitId::new("estimate.factorized_joint_cells");
pub(crate) const ESTIMATE_FINITE_DISCRETE_CONTRAST: UnitId =
    UnitId::new("estimate.finite_discrete_contrast");
pub(crate) const ESTIMATE_GENERALIZED_PROPENSITY_AIPW: UnitId =
    UnitId::new("estimate.generalized_propensity_aipw");
pub(crate) const ESTIMATE_GRAPH_SELECTION_PER_IMPUTATION: UnitId =
    UnitId::new("estimate.graph_selection_per_imputation");
pub(crate) const ESTIMATE_JOINT_CELLS_CALLER_LEARNERS: UnitId =
    UnitId::new("estimate.joint_cells_caller_learners");
pub(crate) const ESTIMATE_LATENT_CLASS_EFFECTS: UnitId =
    UnitId::new("estimate.latent_class_effects");
pub(crate) const ESTIMATE_LATENT_CLASS_EFFECTS_BAYESIAN: UnitId =
    UnitId::new("estimate.latent_class_effects.bayesian");
pub(crate) const ESTIMATE_LATENT_SOFT_INTERVENTION: UnitId =
    UnitId::new("estimate.latent_soft_intervention");
pub(crate) const ESTIMATE_MATCHED_CASE_CONTROL_ODDS_RATIO: UnitId =
    UnitId::new("estimate.matched_case_control_odds_ratio");
pub(crate) const ESTIMATE_NONLINEAR_MEDIATION: UnitId = UnitId::new("estimate.nonlinear_mediation");
pub(crate) const ESTIMATE_NONLINEAR_MEDIATION_BAYESIAN: UnitId =
    UnitId::new("estimate.nonlinear_mediation.bayesian");
pub(crate) const ESTIMATE_OBSERVATIONAL_POLICY_VALUE: UnitId =
    UnitId::new("estimate.observational_policy_value");
pub(crate) const ESTIMATE_OBSERVATIONAL_POLICY_VALUE_SUBSAMPLING: UnitId =
    UnitId::new("estimate.observational_policy_value.subsampling");
pub(crate) const ESTIMATE_OBSERVATIONAL_SURVIVAL_EFFECT: UnitId =
    UnitId::new("estimate.observational_survival_effect");
pub(crate) const ESTIMATE_OUTCOME_NUISANCE_PRIOR: UnitId =
    UnitId::new("estimate.outcome_nuisance_prior");
pub(crate) const ESTIMATE_PENALIZED_PROPENSITY_AIPW: UnitId =
    UnitId::new("estimate.penalized_propensity_aipw");
pub(crate) const ESTIMATE_PENALIZED_PROPENSITY_AIPW_BAYESIAN: UnitId =
    UnitId::new("estimate.penalized_propensity_aipw.bayesian");
pub(crate) const ESTIMATE_PREFLIGHT_RANK_DROP: UnitId = UnitId::new("estimate.preflight_rank_drop");
pub(crate) const ESTIMATE_QUADRATIC_DOSE: UnitId = UnitId::new("estimate.quadratic_dose");
pub(crate) const ESTIMATE_QUADRATIC_DOSE_BAYESIAN: UnitId =
    UnitId::new("estimate.quadratic_dose.bayesian");
pub(crate) const ESTIMATE_RANDOMIZED_MISSING_OUTCOMES: UnitId =
    UnitId::new("estimate.randomized_missing_outcomes");
pub(crate) const ESTIMATE_RANDOMIZED_QUANTILE: UnitId = UnitId::new("estimate.randomized_quantile");
pub(crate) const ESTIMATE_RECIPE_LOGISTIC_STANDARDIZATION: UnitId =
    UnitId::new("estimate.recipe_logistic_standardization");
pub(crate) const ESTIMATE_RESPONSE_GAM_DERIVATIVE: UnitId =
    UnitId::new("estimate.response_gam_derivative");
pub(crate) const ESTIMATE_SAMPLING_WEIGHTS: UnitId = UnitId::new("estimate.sampling_weights");
pub(crate) const ESTIMATE_TEMPORAL_LINEAR_PREDICTION: UnitId =
    UnitId::new("estimate.temporal_linear_prediction");
pub(crate) const ESTIMATE_TIER_DIAGNOSTICS: UnitId = UnitId::new("estimate.tier_diagnostics");
pub(crate) const ESTIMATE_TRAJECTORY_SURVIVAL: UnitId = UnitId::new("estimate.trajectory_survival");
pub(crate) const ESTIMATE_VECTOR_TREATMENT: UnitId = UnitId::new("estimate.vector_treatment");
pub(crate) const ESTIMATE_VECTOR_TREATMENT_BAYESIAN: UnitId =
    UnitId::new("estimate.vector_treatment.bayesian");
pub(crate) const ESTIMATE_WEIGHTED_TARGET_EFFECT: UnitId =
    UnitId::new("estimate.weighted_target_effect");
pub(crate) const EVIDENCE_LEDGER_DEPENDENCE_RANGE: UnitId =
    UnitId::new("evidence_ledger.dependence_range");
pub(crate) const EVIDENCE_LEDGER_EQUAL_STUDY_GAUSSIAN: UnitId =
    UnitId::new("evidence_ledger.equal_study_gaussian");
pub(crate) const EVIDENCE_LEDGER_HIERARCHICAL_BORROWING: UnitId =
    UnitId::new("evidence_ledger.hierarchical_borrowing");
pub(crate) const EVIDENCE_LEDGER_POOLED_INTERVAL: UnitId =
    UnitId::new("evidence_ledger.pooled_interval");
pub(crate) const EVIDENCE_LEDGER_RANDOM_EFFECTS: UnitId =
    UnitId::new("evidence_ledger.random_effects");
pub(crate) const EVIDENCE_LEDGER_STATISTICAL_POOLING: UnitId =
    UnitId::new("evidence_ledger.statistical_pooling");
pub(crate) const FORECAST_EVENT_COUNT_INTERVAL: UnitId =
    UnitId::new("forecast.event_count_interval");
pub(crate) const FORECAST_EVENT_PROCESS: UnitId = UnitId::new("forecast.event_process");
pub(crate) const FORECAST_HAWKES_EXCITATION: UnitId = UnitId::new("forecast.hawkes_excitation");
pub(crate) const FORECAST_HAWKES_PARAMETER_BRIDGE: UnitId =
    UnitId::new("forecast.hawkes_parameter_bridge");
pub(crate) const FORECAST_MARKED_EVENT_PROCESS: UnitId =
    UnitId::new("forecast.marked_event_process");
pub(crate) const GCM_ATTRIBUTE_MECHANISM_REFIT: UnitId =
    UnitId::new("gcm.attribute.mechanism_refit");
pub(crate) const GCM_ATTRIBUTION_INTRINSIC_INFLUENCE: UnitId =
    UnitId::new("gcm.attribution.intrinsic_influence");
pub(crate) const GCM_MODEL_GRAPH_FALSIFICATION: UnitId =
    UnitId::new("gcm.model.graph_falsification");
pub(crate) const GCM_MODEL_MECHANISM_SELECTION: UnitId =
    UnitId::new("gcm.model.mechanism_selection");
pub(crate) const GCM_PREPARED_POLICY_VALUE: UnitId = UnitId::new("gcm.prepared_policy_value");
pub(crate) const GCM_ROOT_CAUSE_RANKING: UnitId = UnitId::new("gcm.root_cause_ranking");
pub(crate) const GCM_SIMULATE_MECHANISM_REFIT: UnitId = UnitId::new("gcm.simulate.mechanism_refit");
pub(crate) const GRAPH_IMPUTATION_COMPILED_CANDIDATE: UnitId =
    UnitId::new("graph_imputation.compiled_candidate");
pub(crate) const GRAPH_IMPUTATION_COMPILED_DECISION: UnitId =
    UnitId::new("graph_imputation.compiled_decision");
pub(crate) const IDENTIFY_BINARY_NESTED_MARKOV: UnitId =
    UnitId::new("identify.binary_nested_markov");
pub(crate) const IDENTIFY_BINARY_NESTED_MARKOV_FISHER: UnitId =
    UnitId::new("identify.binary_nested_markov_fisher");
pub(crate) const IDENTIFY_MIXED_SOURCE_PROOF_SEARCH: UnitId =
    UnitId::new("identify.mixed_source_proof_search");
pub(crate) const IDENTIFY_PAG_DIRECT: UnitId = UnitId::new("identify.pag_direct");
pub(crate) const IDENTIFY_PATIENT_SURROGATE: UnitId = UnitId::new("identify.patient_surrogate");
pub(crate) const INVERSE_COHORT_FORWARD_SOURCE: UnitId =
    UnitId::new("inverse.cohort_forward_source");
pub(crate) const INVERSE_COMPOSED_FORWARD_SOURCE: UnitId =
    UnitId::new("inverse.composed_forward_source");
pub(crate) const INVERSE_OBSERVATIONAL_SCENARIOS: UnitId =
    UnitId::new("inverse.observational_scenarios");
pub(crate) const INVERSE_TRANSPORTED_FORWARD_SOURCE: UnitId =
    UnitId::new("inverse.transported_forward_source");
pub(crate) const JOINT_LAW_ALIGNED_NONLINEAR_FUNCTIONAL: UnitId =
    UnitId::new("joint_law.aligned_nonlinear_functional");
pub(crate) const JOINT_LAW_COMPOSED_EXCEEDANCE: UnitId =
    UnitId::new("joint_law.composed_exceedance");
pub(crate) const JOINT_LAW_COMPOSED_INTERVAL: UnitId = UnitId::new("joint_law.composed_interval");
pub(crate) const JOINT_LAW_COMPOSED_INTERVAL_CHECK: UnitId =
    UnitId::new("joint_law.composed_interval_check");
pub(crate) const JOINT_LAW_COMPOSED_SPREAD_ALIGNED_FUNCTIONAL: UnitId =
    UnitId::new("joint_law.composed_spread_aligned_functional");
pub(crate) const JOINT_LAW_COMPOSED_SPREAD_LINEAR: UnitId =
    UnitId::new("joint_law.composed_spread_linear");
pub(crate) const JOINT_LAW_COMPOSED_SPREAD_TRANSPORTED: UnitId =
    UnitId::new("joint_law.composed_spread_transported");
pub(crate) const JOINT_LAW_DEPENDENCE_ENVELOPE: UnitId =
    UnitId::new("joint_law.dependence_envelope");
pub(crate) const JOINT_LAW_KNOWN_WEIGHT_MIXTURE: UnitId =
    UnitId::new("joint_law.known_weight_mixture");
pub(crate) const JOINT_LAW_LEDGER_OVERLAP_AND_ROW_PAIRING: UnitId =
    UnitId::new("joint_law.ledger_overlap_and_row_pairing");
pub(crate) const JOINT_LAW_LINEAR_MOMENT_PROPAGATION: UnitId =
    UnitId::new("joint_law.linear_moment_propagation");
pub(crate) const JOINT_LAW_TRANSPORTED_COMPOSITION: UnitId =
    UnitId::new("joint_law.transported_composition");
pub(crate) const JOINT_RESPONSE_INTERVAL_READINGS: UnitId =
    UnitId::new("joint_response.interval_readings");
pub(crate) const MEASUREMENT_BINARY_MISCLASSIFICATION: UnitId =
    UnitId::new("measurement.binary_misclassification");
pub(crate) const MEASUREMENT_CLASSICAL_CONTINUOUS_ERROR: UnitId =
    UnitId::new("measurement.classical_continuous_error");
pub(crate) const MEASUREMENT_CONTINUOUS_OUTCOME_ERROR: UnitId =
    UnitId::new("measurement.continuous_outcome_error");
pub(crate) const MEASUREMENT_CONTINUOUS_REGRESSION_CALIBRATION: UnitId =
    UnitId::new("measurement.continuous_regression_calibration");
pub(crate) const MEASUREMENT_CONTINUOUS_SIMEX: UnitId = UnitId::new("measurement.continuous_simex");
pub(crate) const MEASUREMENT_DETECTION_DEPENDENT_PREVALENCE: UnitId =
    UnitId::new("measurement.detection_dependent_prevalence");
pub(crate) const MEASUREMENT_EXPOSURE_MISCLASSIFICATION: UnitId =
    UnitId::new("measurement.exposure_misclassification");
pub(crate) const MEASUREMENT_EXTERNAL_LATENT_POSTERIOR: UnitId =
    UnitId::new("measurement.external_latent_posterior");
pub(crate) const MEASUREMENT_MEASURED_EXPOSURE_EFFECT: UnitId =
    UnitId::new("measurement.measured_exposure_effect");
pub(crate) const MEASUREMENT_MEASURED_EXPOSURE_STRUCTURE_EFFECT: UnitId =
    UnitId::new("measurement.measured_exposure_structure_effect");
pub(crate) const MEASUREMENT_MODEL_CONTRACT: UnitId = UnitId::new("measurement.model_contract");
pub(crate) const MEASUREMENT_PROBABILISTIC_CATEGORICAL: UnitId =
    UnitId::new("measurement.probabilistic_categorical");
pub(crate) const MEASUREMENT_REPEAT_CODINGS_LATENT_CLASS: UnitId =
    UnitId::new("measurement.repeat_codings_latent_class");
pub(crate) const MEASUREMENT_REPEATED_MEASUREMENTS: UnitId =
    UnitId::new("measurement.repeated_measurements");
pub(crate) const MEASUREMENT_SOFT_EXPOSURE: UnitId = UnitId::new("measurement.soft_exposure");
pub(crate) const MECHANISM_COMPOSITION_ACYCLIC_JOINT_MODEL: UnitId =
    UnitId::new("mechanism_composition.acyclic_joint_model");
pub(crate) const MNAR_FIXED_SHIFT_COMPILED_CANDIDATE: UnitId =
    UnitId::new("mnar_fixed_shift.compiled_candidate");
pub(crate) const MODEL_DISCRETIZED_LINEAR_GAUSSIAN_SCM: UnitId =
    UnitId::new("model.discretized_linear_gaussian_scm");
pub(crate) const OBSERVATION_QUERY_CALIBRATED_PROBABILITY: UnitId =
    UnitId::new("observation_query.calibrated_probability");
pub(crate) const OBSERVATION_QUERY_EVIDENCE_REQUIREMENT: UnitId =
    UnitId::new("observation_query.evidence_requirement");
pub(crate) const OBSERVATION_QUERY_FINITE_LAW_CONDITIONING: UnitId =
    UnitId::new("observation_query.finite_law_conditioning");
pub(crate) const OBSERVATION_QUERY_POSTERIOR_UPDATE: UnitId =
    UnitId::new("observation_query.posterior_update");
pub(crate) const PREDICTIVE_ASSESSMENT_CALIBRATION_DIAGNOSTICS: UnitId =
    UnitId::new("predictive_assessment.calibration_diagnostics");
pub(crate) const PREDICTIVE_ASSESSMENT_DISTRIBUTION_DRIFT: UnitId =
    UnitId::new("predictive_assessment.distribution_drift");
pub(crate) const PREDICTIVE_ASSESSMENT_PROPER_SCORES: UnitId =
    UnitId::new("predictive_assessment.proper_scores");
pub(crate) const PREDICTIVE_ASSESSMENT_SCORE_DIFFERENCES: UnitId =
    UnitId::new("predictive_assessment.score_differences");
pub(crate) const PREDICTIVE_ASSESSMENT_SCORE_INTERVAL: UnitId =
    UnitId::new("predictive_assessment.score_interval");
pub(crate) const PREDICTIVE_ASSESSMENT_SEALED_REPORT: UnitId =
    UnitId::new("predictive_assessment.sealed_report");
pub(crate) const PREFERENCE_DECISION_CERTIFIED: UnitId =
    UnitId::new("preference_decision.certified");
pub(crate) const PREFERENCE_DECISION_EXACT: UnitId = UnitId::new("preference_decision.exact");
pub(crate) const PREFERENCE_LEARNING_CHOICE_MODEL: UnitId =
    UnitId::new("preference_learning.choice_model");
pub(crate) const PREFERENCE_LEARNING_COMPATIBLE_SET: UnitId =
    UnitId::new("preference_learning.compatible_set");
pub(crate) const PRIOR_COMPOSED_NAMED_COORDINATES: UnitId =
    UnitId::new("prior.composed_named_coordinates");
pub(crate) const PRIOR_EXTERNAL_COMPOSITION: UnitId = UnitId::new("prior.external_composition");
pub(crate) const PRIOR_OUTCOME_ALPHA_SELECTION: UnitId =
    UnitId::new("prior.outcome_alpha_selection");
pub(crate) const PROVIDER_CALLBACK_CONSUMERS: UnitId = UnitId::new("provider_callback.consumers");
pub(crate) const PROVIDER_CALLBACK_LAW_POSTERIOR_PROTOCOL: UnitId =
    UnitId::new("provider_callback.law_posterior_protocol");
pub(crate) const PROVIDER_CALLBACK_PORTABLE_RESULT: UnitId =
    UnitId::new("provider_callback.portable_result");
pub(crate) const PROVIDER_CALLBACK_REPLAY_POLICY: UnitId =
    UnitId::new("provider_callback.replay_policy");
pub(crate) const QUASI_SYNTHETIC_CONTROL: UnitId = UnitId::new("quasi.synthetic_control");
pub(crate) const RECALCULATION_ADJUSTED: UnitId = UnitId::new("recalculation.adjusted");
pub(crate) const RECALCULATION_BAYESIAN: UnitId = UnitId::new("recalculation.bayesian");
pub(crate) const RECALCULATION_COMPOSITE: UnitId = UnitId::new("recalculation.composite");
pub(crate) const RECALCULATION_DESIGN_SPECIFIC: UnitId =
    UnitId::new("recalculation.design_specific");
pub(crate) const RECALCULATION_DOUBLY_ROBUST: UnitId = UnitId::new("recalculation.doubly_robust");
pub(crate) const RECALCULATION_FROZEN_SCORES: UnitId = UnitId::new("recalculation.frozen_scores");
pub(crate) const RECALCULATION_FROZEN_SCORES_ARTIFACT: UnitId =
    UnitId::new("recalculation.frozen_scores_artifact");
pub(crate) const RECALCULATION_JOINT_BAYESIAN_CANDIDATE: UnitId =
    UnitId::new("recalculation.joint_bayesian_candidate");
pub(crate) const RECALCULATION_PREPARED_ADJUSTED: UnitId =
    UnitId::new("recalculation.prepared_adjusted");
pub(crate) const RECALCULATION_PREPARED_SCORE_RETARGET: UnitId =
    UnitId::new("recalculation.prepared_score_retarget");
pub(crate) const RECALCULATION_SELECTIVE: UnitId = UnitId::new("recalculation.selective");
pub(crate) const RECALCULATION_STATIC_RESPONSE: UnitId =
    UnitId::new("recalculation.static_response");
pub(crate) const RECALCULATION_TEMPORAL: UnitId = UnitId::new("recalculation.temporal");
pub(crate) const RECOVERY_BINARY_OBSERVATION: UnitId = UnitId::new("recovery.binary_observation");
pub(crate) const RECOVERY_BINARY_OBSERVATION_BAYESIAN: UnitId =
    UnitId::new("recovery.binary_observation.bayesian");
pub(crate) const RECOVERY_CHAIN_OBSERVATION: UnitId = UnitId::new("recovery.chain_observation");
pub(crate) const RECOVERY_CHAIN_OBSERVATION_BAYESIAN: UnitId =
    UnitId::new("recovery.chain_observation.bayesian");
pub(crate) const RECOVERY_SAMPLED_OBSERVATION: UnitId = UnitId::new("recovery.sampled_observation");
pub(crate) const RESPONSE_JOINT_LINEAR_WORLDS: UnitId = UnitId::new("response.joint_linear_worlds");
pub(crate) const SCIENTIFIC_BRIDGE_DISTRIBUTION_BRIDGES: UnitId =
    UnitId::new("scientific_bridge.distribution_bridges");
pub(crate) const SCIENTIFIC_BRIDGE_INTERVAL: UnitId = UnitId::new("scientific_bridge.interval");
pub(crate) const SCIENTIFIC_BRIDGE_TYPED_BRIDGES: UnitId =
    UnitId::new("scientific_bridge.typed_bridges");
pub(crate) const SENSITIVITY_FIXED_GRAPH_CONDITIONAL_MECHANISM: UnitId =
    UnitId::new("sensitivity.fixed_graph.conditional_mechanism");
pub(crate) const SENSITIVITY_FIXED_GRAPH_OUTCOME_KERNEL: UnitId =
    UnitId::new("sensitivity.fixed_graph.outcome_kernel");
pub(crate) const SENSITIVITY_FIXED_GRAPH_ROOT_MECHANISM: UnitId =
    UnitId::new("sensitivity.fixed_graph.root_mechanism");
pub(crate) const SENSITIVITY_FIXED_GRAPH_TREATMENT_LEVEL_KERNEL: UnitId =
    UnitId::new("sensitivity.fixed_graph.treatment_level_kernel");
pub(crate) const SENSITIVITY_JOINT_MECHANISM: UnitId = UnitId::new("sensitivity.joint_mechanism");
pub(crate) const SENSITIVITY_JOINT_UNCERTAINTY: UnitId =
    UnitId::new("sensitivity.joint_uncertainty");
pub(crate) const SENSITIVITY_LONGITUDINAL_JOINT: UnitId =
    UnitId::new("sensitivity.longitudinal_joint");
pub(crate) const SENSITIVITY_MARGINAL_STRUCTURAL_MODEL: UnitId =
    UnitId::new("sensitivity.marginal_structural_model");
pub(crate) const SENSITIVITY_MARGINAL_STRUCTURAL_MODEL_BAYESIAN: UnitId =
    UnitId::new("sensitivity.marginal_structural_model.bayesian");
pub(crate) const SENSITIVITY_MATCHED_HIDDEN_BIAS: UnitId =
    UnitId::new("sensitivity.matched_hidden_bias");
pub(crate) const SENSITIVITY_MECHANISM_DISCREPANCY: UnitId =
    UnitId::new("sensitivity.mechanism_discrepancy");
pub(crate) const SENSITIVITY_MECHANISM_DISCREPANCY_BAYESIAN: UnitId =
    UnitId::new("sensitivity.mechanism_discrepancy.bayesian");
pub(crate) const SENSITIVITY_MISSING_OUTCOME_DEPARTURE: UnitId =
    UnitId::new("sensitivity.missing_outcome_departure");
pub(crate) const SENSITIVITY_RETAINED_EMPIRICAL_MSM: UnitId =
    UnitId::new("sensitivity.retained_empirical_msm");
pub(crate) const SENSITIVITY_RETAINED_EVALUE: UnitId = UnitId::new("sensitivity.retained_evalue");
pub(crate) const SENSITIVITY_RETAINED_EVALUE_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_evalue_posterior");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_COMPONENT_EVALUE: UnitId =
    UnitId::new("sensitivity.retained_mediation_component_evalue");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_COMPONENT_EVALUE_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_mediation_component_evalue_posterior");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_COMPONENT_OVB: UnitId =
    UnitId::new("sensitivity.retained_mediation_component_ovb");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_COMPONENT_OVB_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_mediation_component_ovb_posterior");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_CORRELATION: UnitId =
    UnitId::new("sensitivity.retained_mediation_correlation");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_CORRELATION_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_mediation_correlation_posterior");
pub(crate) const SENSITIVITY_RETAINED_MEDIATION_PATH_OVB: UnitId =
    UnitId::new("sensitivity.retained_mediation_path_ovb");
pub(crate) const SENSITIVITY_RETAINED_MSM_PARAMETERS_EVALUE: UnitId =
    UnitId::new("sensitivity.retained_msm_parameters_evalue");
pub(crate) const SENSITIVITY_RETAINED_MSM_PARAMETERS_EVALUE_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_msm_parameters_evalue_posterior");
pub(crate) const SENSITIVITY_RETAINED_MSM_PARAMETERS_OVB: UnitId =
    UnitId::new("sensitivity.retained_msm_parameters_ovb");
pub(crate) const SENSITIVITY_RETAINED_MSM_PARAMETERS_OVB_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_msm_parameters_ovb_posterior");
pub(crate) const SENSITIVITY_RETAINED_MSM_PARAMETERS_REFIT_OVB: UnitId =
    UnitId::new("sensitivity.retained_msm_parameters_refit_ovb");
pub(crate) const SENSITIVITY_RETAINED_OMITTED_VARIABLE_BIAS: UnitId =
    UnitId::new("sensitivity.retained_omitted_variable_bias");
pub(crate) const SENSITIVITY_RETAINED_OMITTED_VARIABLE_BIAS_POSTERIOR: UnitId =
    UnitId::new("sensitivity.retained_omitted_variable_bias_posterior");
pub(crate) const SENSITIVITY_SUPPLIED_ESTIMATE_EVALUE: UnitId =
    UnitId::new("sensitivity.supplied_estimate_evalue");
pub(crate) const SEQUENTIAL_EVALUATION_POLICY_EVALUATION: UnitId =
    UnitId::new("sequential_evaluation.policy_evaluation");
pub(crate) const TEMPORAL_DEPENDENT_INTERVAL: UnitId = UnitId::new("temporal.dependent_interval");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY: UnitId = UnitId::new("temporal.effect_constancy");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY_BAYESIAN: UnitId =
    UnitId::new("temporal.effect_constancy.bayesian");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY_CONSUMERS: UnitId =
    UnitId::new("temporal.effect_constancy_consumers");
pub(crate) const TEMPORAL_NEW_PERIOD_REFRESH_BAYESIAN: UnitId =
    UnitId::new("temporal.new_period_refresh.bayesian");
pub(crate) const TEMPORAL_UNCERTAIN_INITIAL_STATE: UnitId =
    UnitId::new("temporal.uncertain_initial_state");
pub(crate) const TEMPORAL_UNCERTAIN_INITIAL_STATE_BAYESIAN: UnitId =
    UnitId::new("temporal.uncertain_initial_state.bayesian");
pub(crate) const TRANSPORT_ADAPTIVE_TRIAL_SOURCE: UnitId =
    UnitId::new("transport.adaptive_trial_source");
pub(crate) const TRANSPORT_ADMG_CONDITIONAL: UnitId = UnitId::new("transport.admg_conditional");
pub(crate) const TRANSPORT_ADMG_CONDITIONAL_BAYESIAN: UnitId =
    UnitId::new("transport.admg_conditional.bayesian");
pub(crate) const TRANSPORT_ASSUMPTION_RANGE: UnitId = UnitId::new("transport.assumption_range");
pub(crate) const TRANSPORT_AUGMENTED_RESPONSE_GRID: UnitId =
    UnitId::new("transport.augmented_response_grid");
pub(crate) const TRANSPORT_BRIDGE_DECISION: UnitId = UnitId::new("transport.bridge_decision");
pub(crate) const TRANSPORT_BRIDGE_DECISION_ASSESSED: UnitId =
    UnitId::new("transport.bridge_decision.assessed");
pub(crate) const TRANSPORT_BRIDGE_DECISION_POSTERIOR: UnitId =
    UnitId::new("transport.bridge_decision.posterior");
pub(crate) const TRANSPORT_BRIDGE_DECISION_ROBUST: UnitId =
    UnitId::new("transport.bridge_decision.robust");
pub(crate) const TRANSPORT_BRIDGE_PREMISE_ASSESSMENT: UnitId =
    UnitId::new("transport.bridge_premise_assessment");
pub(crate) const TRANSPORT_CLASSICAL_IDENTIFICATION: UnitId =
    UnitId::new("transport.classical_identification");
pub(crate) const TRANSPORT_COVARIATE_SHIFT_COHORT_EFFECT: UnitId =
    UnitId::new("transport.covariate_shift_cohort_effect");
pub(crate) const TRANSPORT_CPDAG_CLASS_ENVELOPE: UnitId =
    UnitId::new("transport.cpdag_class_envelope");
pub(crate) const TRANSPORT_CPDAG_COMPLETION: UnitId = UnitId::new("transport.cpdag_completion");
pub(crate) const TRANSPORT_DISCOVERED_STATIC_ESTIMATE: UnitId =
    UnitId::new("transport.discovered_static_estimate");
pub(crate) const TRANSPORT_DISCOVERED_TEMPORAL_ESTIMATE: UnitId =
    UnitId::new("transport.discovered_temporal_estimate");
pub(crate) const TRANSPORT_DISCOVERED_TRIAL_COMPATIBLE_ESTIMATE: UnitId =
    UnitId::new("transport.discovered_trial_compatible_estimate");
pub(crate) const TRANSPORT_DISCOVERED_TRIAL_CONFIDENCE_SET: UnitId =
    UnitId::new("transport.discovered_trial_confidence_set");
pub(crate) const TRANSPORT_EXACT_LAW: UnitId = UnitId::new("transport.exact_law");
pub(crate) const TRANSPORT_FINITE_SCENARIO_ENVELOPE: UnitId =
    UnitId::new("transport.finite_scenario_envelope");
pub(crate) const TRANSPORT_FITTED_LINEAR_GAUSSIAN_MECHANISM: UnitId =
    UnitId::new("transport.fitted_linear_gaussian_mechanism");
pub(crate) const TRANSPORT_FITTED_MECHANISM_QUERY: UnitId =
    UnitId::new("transport.fitted_mechanism_query");
pub(crate) const TRANSPORT_GRID_EMPIRICAL: UnitId = UnitId::new("transport.grid_empirical");
pub(crate) const TRANSPORT_GRID_EXACT: UnitId = UnitId::new("transport.grid_exact");
pub(crate) const TRANSPORT_JOINT_BAYESIAN: UnitId = UnitId::new("transport.joint_bayesian");
pub(crate) const TRANSPORT_JOINT_TRANSPORT_DECISION: UnitId =
    UnitId::new("transport.joint_transport_decision");
pub(crate) const TRANSPORT_LEARNED_CONTINUOUS_TRIAL: UnitId =
    UnitId::new("transport.learned_continuous_trial");
pub(crate) const TRANSPORT_LEARNED_CONTINUOUS_TRIAL_ANALYTIC_INTERVAL: UnitId =
    UnitId::new("transport.learned_continuous_trial.analytic_interval");
pub(crate) const TRANSPORT_LEARNED_CONTINUOUS_TRIAL_BAYESIAN: UnitId =
    UnitId::new("transport.learned_continuous_trial.bayesian");
pub(crate) const TRANSPORT_LEARNED_CONTINUOUS_TRIAL_BOOTSTRAP_INTERVAL: UnitId =
    UnitId::new("transport.learned_continuous_trial.bootstrap_interval");
pub(crate) const TRANSPORT_LEARNED_JOINT: UnitId = UnitId::new("transport.learned_joint");
pub(crate) const TRANSPORT_LEARNED_TRIAL_AIPW_BOOTSTRAP: UnitId =
    UnitId::new("transport.learned_trial_aipw.bootstrap");
pub(crate) const TRANSPORT_LEARNED_TRIAL_AIPW_POINT: UnitId =
    UnitId::new("transport.learned_trial_aipw.point");
pub(crate) const TRANSPORT_MEASUREMENT_MODEL: UnitId = UnitId::new("transport.measurement_model");
pub(crate) const TRANSPORT_MIXED_SOURCE_POINT: UnitId = UnitId::new("transport.mixed_source_point");
pub(crate) const TRANSPORT_MULTI_SOURCE_LIMITED_EXPERIMENT: UnitId =
    UnitId::new("transport.multi_source_limited_experiment");
pub(crate) const TRANSPORT_MULTI_SOURCE_LIMITED_EXPERIMENT_BAYESIAN: UnitId =
    UnitId::new("transport.multi_source_limited_experiment.bayesian");
pub(crate) const TRANSPORT_MZ_EMPIRICAL: UnitId = UnitId::new("transport.mz_empirical");
pub(crate) const TRANSPORT_MZ_EXACT_POINT: UnitId = UnitId::new("transport.mz_exact_point");
pub(crate) const TRANSPORT_PERIOD_SHIFT_POLICY: UnitId =
    UnitId::new("transport.period_shift_policy");
pub(crate) const TRANSPORT_POLICY_EVALUATION: UnitId = UnitId::new("transport.policy_evaluation");
pub(crate) const TRANSPORT_SCENARIO_INVARIANCE: UnitId =
    UnitId::new("transport.scenario_invariance");
pub(crate) const TRANSPORT_SHARED_SCENARIO_COVARIANCE: UnitId =
    UnitId::new("transport.shared_scenario_covariance");
pub(crate) const TRANSPORT_SHARED_SCENARIO_COVARIANCE_BAYESIAN: UnitId =
    UnitId::new("transport.shared_scenario_covariance.bayesian");
pub(crate) const TRANSPORT_SINGLE_SOURCE_Z_TRANSPORT: UnitId =
    UnitId::new("transport.single_source_z_transport");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_CALLER_LEARNERS: UnitId =
    UnitId::new("transport.smoothed_dose_caller_learners");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE: UnitId =
    UnitId::new("transport.smoothed_dose_response");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_BAYESIAN: UnitId =
    UnitId::new("transport.smoothed_dose_response.bayesian");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_CLUSTERED: UnitId =
    UnitId::new("transport.smoothed_dose_response.clustered");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_CLUSTERED_WEIGHTED: UnitId =
    UnitId::new("transport.smoothed_dose_response.clustered_weighted");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_OUTCOME_POSTERIOR: UnitId =
    UnitId::new("transport.smoothed_dose_response.outcome_posterior");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_SERIAL: UnitId =
    UnitId::new("transport.smoothed_dose_response.serial");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_SERIAL_WEIGHTED: UnitId =
    UnitId::new("transport.smoothed_dose_response.serial_weighted");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_RESPONSE_WEIGHTED: UnitId =
    UnitId::new("transport.smoothed_dose_response.weighted");
pub(crate) const TRANSPORT_STATISTICAL_EMPIRICAL_SUPPORT_POSTERIOR: UnitId =
    UnitId::new("transport.statistical_empirical_support_posterior");
pub(crate) const TRANSPORT_STATISTICAL_LEARNED_CATEGORICAL: UnitId =
    UnitId::new("transport.statistical_learned_categorical");
pub(crate) const TRANSPORT_STATISTICAL_PLUGIN: UnitId = UnitId::new("transport.statistical_plugin");
pub(crate) const TRANSPORT_STATISTICAL_STATE_SPACE_POSTERIOR: UnitId =
    UnitId::new("transport.statistical_state_space_posterior");
pub(crate) const TRANSPORT_SURROGATE_BRIDGE_PREMISE: UnitId =
    UnitId::new("transport.surrogate_bridge_premise");
pub(crate) const TRANSPORT_SYNTHESIS_BORROWING: UnitId =
    UnitId::new("transport.synthesis_borrowing");
pub(crate) const TRANSPORT_SYNTHESIS_POOLING: UnitId = UnitId::new("transport.synthesis_pooling");
pub(crate) const TRANSPORT_SYNTHESIS_TRANSPORTED_PRIOR: UnitId =
    UnitId::new("transport.synthesis_transported_prior");
pub(crate) const TRANSPORT_TEMPORAL_PATH_CONTINUOUS: UnitId =
    UnitId::new("transport.temporal_path_continuous");
pub(crate) const TRANSPORT_TEMPORAL_PATH_SAMPLED: UnitId =
    UnitId::new("transport.temporal_path_sampled");
pub(crate) const TRANSPORT_TEMPORAL_PATH_SPECIFIC: UnitId =
    UnitId::new("transport.temporal_path_specific");
pub(crate) const TRANSPORT_TRIAL_AIPW_CALLER_LEARNERS: UnitId =
    UnitId::new("transport.trial_aipw_caller_learners");
pub(crate) const TRANSPORT_TRIAL_IPW_DECISION: UnitId = UnitId::new("transport.trial_ipw_decision");
pub(crate) const TRANSPORT_TWO_STEP_TEMPORAL: UnitId = UnitId::new("transport.two_step_temporal");
pub(crate) const TRANSPORT_TWO_STEP_TEMPORAL_BAYESIAN: UnitId =
    UnitId::new("transport.two_step_temporal.bayesian");
pub(crate) const TRANSPORT_TYPED_MECHANISM_COMPOSITION: UnitId =
    UnitId::new("transport.typed_mechanism_composition");
pub(crate) const TRANSPORT_TYPED_MECHANISM_FIT: UnitId =
    UnitId::new("transport.typed_mechanism_fit");
pub(crate) const TRANSPORT_TYPED_MECHANISM_INTERVAL: UnitId =
    UnitId::new("transport.typed_mechanism_interval");
pub(crate) const TRANSPORT_TYPED_MECHANISM_POINT: UnitId =
    UnitId::new("transport.typed_mechanism_point");
pub(crate) const TRANSPORT_TYPED_MECHANISM_REFIT: UnitId =
    UnitId::new("transport.typed_mechanism_refit");
pub(crate) const TRANSPORT_TYPED_MECHANISM_UNCERTAINTY: UnitId =
    UnitId::new("transport.typed_mechanism_uncertainty");
pub(crate) const TRANSPORT_Z_IDENTIFICATION: UnitId = UnitId::new("transport.z_identification");
pub(crate) const TRANSPORT_Z_TRANSPORT_INDEPENDENT_COMPONENTS: UnitId =
    UnitId::new("transport.z_transport.independent_components");
pub(crate) const TRANSPORT_Z_TRANSPORT_INTERVENTION_FACTORIZED_COMPONENTS: UnitId =
    UnitId::new("transport.z_transport.intervention_factorized_components");
pub(crate) const VALIDATE_DISCOVERY_STABILITY: UnitId = UnitId::new("validate.discovery_stability");
pub(crate) const VALIDATE_STALENESS_ARTIFACT: UnitId = UnitId::new("validate.staleness_artifact");
pub(crate) const VALIDATE_STALENESS_BASELINE: UnitId = UnitId::new("validate.staleness_baseline");
pub(crate) const VALIDATE_STALENESS_PREPARED: UnitId = UnitId::new("validate.staleness_prepared");
pub(crate) const VALIDATE_TARGET_REFUTATION: UnitId = UnitId::new("validate.target_refutation");
pub(crate) const VALIDATE_TARGET_REFUTATION_RETAINED: UnitId =
    UnitId::new("validate.target_refutation_retained");

/// The unit whose support status gates the compiled route `route`, by its
/// `PlanRoute::as_str` name.
#[must_use]
pub(crate) fn unit_of(route: &str) -> Option<UnitId> {
    crate::analysis::lowering::capability_route_units()
        .find(|(name, _)| *name == route)
        .map(|(_, unit)| UnitId::new(unit))
}
