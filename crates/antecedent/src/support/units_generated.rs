//! The capability unit constants of the compiled routes, generated from the units the
//! lowering registry rows name (crates/antecedent/src/analysis/lowering) by
//! `scripts/generate_compiled_units.py`. Do not edit.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "a unit constant is read once a module binds its route")]

use super::unit::UnitId;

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
pub(crate) const ADAPTIVE_INFERENCE_UNSUPPORTED_GUARANTEES: UnitId =
    UnitId::new("adaptive_inference.unsupported_guarantees");
pub(crate) const ASSOCIATION_CONJUGATE_COUNT_POSTERIOR: UnitId =
    UnitId::new("association.conjugate_count_posterior");
pub(crate) const CATEGORICAL_TREATMENT_COMPILED_CANDIDATE: UnitId =
    UnitId::new("categorical_treatment.compiled_candidate");
pub(crate) const CHOICE_INFERENCE_INTERVAL_CANDIDATES: UnitId =
    UnitId::new("choice_inference.interval_candidates");
pub(crate) const COHORT_DECISION_INTERVAL: UnitId = UnitId::new("cohort_decision.interval");
pub(crate) const COHORT_DECISION_MEAN_CONTRAST: UnitId =
    UnitId::new("cohort_decision.mean_contrast");
pub(crate) const COMPOSITION_BOUNDARY: UnitId = UnitId::new("composition.boundary");
pub(crate) const COMPOSITION_BUNDLE: UnitId = UnitId::new("composition.bundle");
pub(crate) const COMPOSITION_PROPAGATION_CHAIN: UnitId =
    UnitId::new("composition.propagation_chain");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("composition.sampling_assumption_union");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_PANEL_BLOCK: UnitId =
    UnitId::new("composition.sampling_assumption_union.panel_block");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_STRATIFIED_CLUSTER: UnitId =
    UnitId::new("composition.sampling_assumption_union.stratified_cluster");
pub(crate) const COMPOSITION_SAMPLING_ASSUMPTION_UNION_STRATIFIED_MOVING_BLOCK: UnitId =
    UnitId::new("composition.sampling_assumption_union.stratified_moving_block");
pub(crate) const COUNTERFACTUAL_ADMG_EXACT_EVALUATION: UnitId =
    UnitId::new("counterfactual.admg_exact_evaluation");
pub(crate) const COUNTERFACTUAL_DAG_EDGE_EFFECT: UnitId =
    UnitId::new("counterfactual.dag_edge_effect");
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
pub(crate) const CYCLIC_ACTION_WORLD_DECISIONS: UnitId =
    UnitId::new("cyclic.action_world_decisions");
pub(crate) const CYCLIC_COMPONENT_POSTERIOR_DECISIONS: UnitId =
    UnitId::new("cyclic.component_posterior_decisions");
pub(crate) const CYCLIC_EXTERNAL_MECHANISMS: UnitId = UnitId::new("cyclic.external_mechanisms");
pub(crate) const CYCLIC_GENERAL_SYSTEMS: UnitId = UnitId::new("cyclic.general_systems");
pub(crate) const DECISION_COMPILED_JOINT_SCENARIOS: UnitId =
    UnitId::new("decision.compiled_joint_scenarios");
pub(crate) const DECISION_CONTRACT: UnitId = UnitId::new("decision.contract");
pub(crate) const DECISION_FINITE_ACTION_INVERSE: UnitId =
    UnitId::new("decision.finite_action_inverse");
pub(crate) const DECISION_FUNCTIONAL_INVERSE: UnitId = UnitId::new("decision.functional_inverse");
pub(crate) const DECISION_FUNCTIONALS: UnitId = UnitId::new("decision.functionals");
pub(crate) const DECISION_SENSITIVITY_COMPOSITION: UnitId =
    UnitId::new("decision.sensitivity_composition");
pub(crate) const DECISION_STRUCTURAL_ROBUSTNESS: UnitId =
    UnitId::new("decision.structural_robustness");
pub(crate) const DECISION_TRANSPORTED_SOURCE: UnitId = UnitId::new("decision.transported_source");
pub(crate) const DECISION_RELIABILITY_DERIVED_NUMERICAL_INTERVAL: UnitId =
    UnitId::new("decision_reliability.derived_numerical_interval");
pub(crate) const DECISION_RELIABILITY_RANKING_STATEMENT: UnitId =
    UnitId::new("decision_reliability.ranking_statement");
pub(crate) const DECISION_RELIABILITY_SAMPLED_DECISION: UnitId =
    UnitId::new("decision_reliability.sampled_decision");
pub(crate) const DESIGN_ADAPTIVE_POLICY_SEARCH: UnitId =
    UnitId::new("design.adaptive_policy_search");
pub(crate) const DESIGN_EVIDENCE_OBLIGATIONS: UnitId = UnitId::new("design.evidence_obligations");
pub(crate) const DESIGN_EVSI: UnitId = UnitId::new("design.evsi");
pub(crate) const DESIGN_EXPERIMENT_PLANNING: UnitId = UnitId::new("design.experiment_planning");
pub(crate) const DESIGN_IDENTIFICATION_REPAIR: UnitId = UnitId::new("design.identification_repair");
pub(crate) const DESIGN_INTEGRATED_SCHEDULE_DECISION: UnitId =
    UnitId::new("design.integrated_schedule_decision");
pub(crate) const DESIGN_OBJECTIVE_RANKING: UnitId = UnitId::new("design.objective_ranking");
pub(crate) const DESIGN_PRIOR_SIGNAL_PLANNING: UnitId = UnitId::new("design.prior_signal_planning");
pub(crate) const DESIGN_STRUCTURE_IDENTIFICATION: UnitId =
    UnitId::new("design.structure_identification");
pub(crate) const DESIGN_STUDY_PLANNING: UnitId = UnitId::new("design.study_planning");
pub(crate) const DISCOVERY_LEARNED_RPCMCI_REPLAY: UnitId =
    UnitId::new("discovery.learned_rpcmci_replay");
pub(crate) const DISCOVERY_PER_POPULATION: UnitId = UnitId::new("discovery.per_population");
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
pub(crate) const ESTIMATE_DESCRIPTIVE_COMPARISON: UnitId =
    UnitId::new("estimate.descriptive_comparison");
pub(crate) const ESTIMATE_DOSE_GRID_BIAS_AWARE: UnitId =
    UnitId::new("estimate.dose_grid_bias_aware");
pub(crate) const ESTIMATE_JOINT_CELLS_CALLER_LEARNERS: UnitId =
    UnitId::new("estimate.joint_cells_caller_learners");
pub(crate) const ESTIMATE_LATENT_SOFT_INTERVENTION: UnitId =
    UnitId::new("estimate.latent_soft_intervention");
pub(crate) const ESTIMATE_MATCHED_CASE_CONTROL_ODDS_RATIO: UnitId =
    UnitId::new("estimate.matched_case_control_odds_ratio");
pub(crate) const ESTIMATE_OBSERVATIONAL_POLICY_VALUE: UnitId =
    UnitId::new("estimate.observational_policy_value");
pub(crate) const ESTIMATE_OBSERVATIONAL_POLICY_VALUE_SUBSAMPLING: UnitId =
    UnitId::new("estimate.observational_policy_value.subsampling");
pub(crate) const ESTIMATE_TEMPORAL_LINEAR_PREDICTION: UnitId =
    UnitId::new("estimate.temporal_linear_prediction");
pub(crate) const FORECAST_EVENT_PROCESS: UnitId = UnitId::new("forecast.event_process");
pub(crate) const FORECAST_HAWKES_EXCITATION: UnitId = UnitId::new("forecast.hawkes_excitation");
pub(crate) const FORECAST_HAWKES_PARAMETER_BRIDGE: UnitId =
    UnitId::new("forecast.hawkes_parameter_bridge");
pub(crate) const FORECAST_MARKED_EVENT_PROCESS: UnitId =
    UnitId::new("forecast.marked_event_process");
pub(crate) const GCM_ATTRIBUTE_MECHANISM_REFIT: UnitId =
    UnitId::new("gcm.attribute.mechanism_refit");
pub(crate) const GCM_MODEL_GRAPH_FALSIFICATION: UnitId =
    UnitId::new("gcm.model.graph_falsification");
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
pub(crate) const JOINT_LAW_LINEAR_MOMENT_PROPAGATION: UnitId =
    UnitId::new("joint_law.linear_moment_propagation");
pub(crate) const JOINT_LAW_TRANSPORTED_COMPOSITION: UnitId =
    UnitId::new("joint_law.transported_composition");
pub(crate) const JOINT_RESPONSE_INTERVAL_READINGS: UnitId =
    UnitId::new("joint_response.interval_readings");
pub(crate) const MEASUREMENT_DETECTION_DEPENDENT_PREVALENCE: UnitId =
    UnitId::new("measurement.detection_dependent_prevalence");
pub(crate) const MEASUREMENT_EXPOSURE_MISCLASSIFICATION: UnitId =
    UnitId::new("measurement.exposure_misclassification");
pub(crate) const MEASUREMENT_MEASURED_EXPOSURE_EFFECT: UnitId =
    UnitId::new("measurement.measured_exposure_effect");
pub(crate) const MEASUREMENT_MODEL_CONTRACT: UnitId = UnitId::new("measurement.model_contract");
pub(crate) const MEASUREMENT_REPEAT_CODINGS_LATENT_CLASS: UnitId =
    UnitId::new("measurement.repeat_codings_latent_class");
pub(crate) const MEASUREMENT_SOFT_EXPOSURE: UnitId = UnitId::new("measurement.soft_exposure");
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
pub(crate) const RECOVERY_BINARY_OBSERVATION: UnitId = UnitId::new("recovery.binary_observation");
pub(crate) const RECOVERY_CHAIN_OBSERVATION: UnitId = UnitId::new("recovery.chain_observation");
pub(crate) const RECOVERY_SAMPLED_OBSERVATION: UnitId = UnitId::new("recovery.sampled_observation");
pub(crate) const SCIENTIFIC_BRIDGE_DISTRIBUTION_BRIDGES: UnitId =
    UnitId::new("scientific_bridge.distribution_bridges");
pub(crate) const SCIENTIFIC_BRIDGE_TYPED_BRIDGES: UnitId =
    UnitId::new("scientific_bridge.typed_bridges");
pub(crate) const SENSITIVITY_JOINT_MECHANISM: UnitId = UnitId::new("sensitivity.joint_mechanism");
pub(crate) const SENSITIVITY_JOINT_UNCERTAINTY: UnitId =
    UnitId::new("sensitivity.joint_uncertainty");
pub(crate) const SENSITIVITY_LONGITUDINAL_JOINT: UnitId =
    UnitId::new("sensitivity.longitudinal_joint");
pub(crate) const SENSITIVITY_MATCHED_HIDDEN_BIAS: UnitId =
    UnitId::new("sensitivity.matched_hidden_bias");
pub(crate) const SENSITIVITY_SUPPLIED_ESTIMATE_EVALUE: UnitId =
    UnitId::new("sensitivity.supplied_estimate_evalue");
pub(crate) const SEQUENTIAL_EVALUATION_POLICY_EVALUATION: UnitId =
    UnitId::new("sequential_evaluation.policy_evaluation");
pub(crate) const TEMPORAL_DEPENDENT_INTERVAL: UnitId = UnitId::new("temporal.dependent_interval");
pub(crate) const TRANSPORT_ADAPTIVE_TRIAL_SOURCE: UnitId =
    UnitId::new("transport.adaptive_trial_source");
pub(crate) const TRANSPORT_ADMG_CONDITIONAL: UnitId = UnitId::new("transport.admg_conditional");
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
pub(crate) const TRANSPORT_FINITE_SCENARIO_ENVELOPE: UnitId =
    UnitId::new("transport.finite_scenario_envelope");
pub(crate) const TRANSPORT_FITTED_LINEAR_GAUSSIAN_MECHANISM: UnitId =
    UnitId::new("transport.fitted_linear_gaussian_mechanism");
pub(crate) const TRANSPORT_JOINT_BAYESIAN: UnitId = UnitId::new("transport.joint_bayesian");
pub(crate) const TRANSPORT_JOINT_TRANSPORT_DECISION: UnitId =
    UnitId::new("transport.joint_transport_decision");
pub(crate) const TRANSPORT_LEARNED_JOINT: UnitId = UnitId::new("transport.learned_joint");
pub(crate) const TRANSPORT_MEASUREMENT_MODEL: UnitId = UnitId::new("transport.measurement_model");
pub(crate) const TRANSPORT_MULTI_SOURCE_LIMITED_EXPERIMENT: UnitId =
    UnitId::new("transport.multi_source_limited_experiment");
pub(crate) const TRANSPORT_PERIOD_SHIFT_POLICY: UnitId =
    UnitId::new("transport.period_shift_policy");
pub(crate) const TRANSPORT_POLICY_EVALUATION: UnitId = UnitId::new("transport.policy_evaluation");
pub(crate) const TRANSPORT_SHARED_SCENARIO_COVARIANCE: UnitId =
    UnitId::new("transport.shared_scenario_covariance");
pub(crate) const TRANSPORT_SINGLE_SOURCE_Z_TRANSPORT: UnitId =
    UnitId::new("transport.single_source_z_transport");
pub(crate) const TRANSPORT_SMOOTHED_DOSE_CALLER_LEARNERS: UnitId =
    UnitId::new("transport.smoothed_dose_caller_learners");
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
pub(crate) const VALIDATE_DISCOVERY_STABILITY: UnitId = UnitId::new("validate.discovery_stability");

/// The unit whose support status gates the compiled route `route`, by its
/// `PlanRoute::as_str` name.
#[must_use]
pub(crate) fn unit_of(route: &str) -> Option<UnitId> {
    crate::analysis::lowering::capability_route_units()
        .find(|(name, _)| *name == route)
        .map(|(_, unit)| UnitId::new(unit))
}
