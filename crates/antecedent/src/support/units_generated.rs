//! The capability unit constants of the compiled routes, generated from the units the
//! lowering registry rows name (crates/antecedent/src/analysis/lowering) by
//! `scripts/generate_compiled_units.py`. Do not edit.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(dead_code, reason = "a unit constant is read once a module binds its route")]

use super::unit::UnitId;

pub(crate) const ASSOCIATIONAL_ARTIFACT_STALENESS_REPORT: UnitId =
    UnitId::new("associational.artifact_staleness_report");
pub(crate) const ASSOCIATIONAL_BATCH_DATA_DIAGNOSTICS: UnitId =
    UnitId::new("associational.batch_data_diagnostics");
pub(crate) const ASSOCIATIONAL_DETECTION_DEPENDENT_PREVALENCE_CORRECTION: UnitId =
    UnitId::new("associational.detection_dependent_prevalence_correction");
pub(crate) const ASSOCIATIONAL_EXPOSURE_MISCLASSIFICATION_CORRECTION: UnitId =
    UnitId::new("associational.exposure_misclassification_correction");
pub(crate) const ASSOCIATIONAL_EXTERNAL_PRIOR_COMPOSITION: UnitId =
    UnitId::new("associational.external_prior_composition");
pub(crate) const ASSOCIATIONAL_EXTERNAL_PRIOR_TRANSPORT: UnitId =
    UnitId::new("associational.external_prior_transport");
pub(crate) const ASSOCIATIONAL_FILE_WEIGHTED_GAUSSIAN: UnitId =
    UnitId::new("associational.file_weighted_gaussian");
pub(crate) const ASSOCIATIONAL_OUTCOME_PRIOR_ALPHA_SELECTION: UnitId =
    UnitId::new("associational.outcome_prior_alpha_selection");
pub(crate) const ASSOCIATIONAL_POWER_PRIOR_BETA_SELECTION: UnitId =
    UnitId::new("associational.power_prior_beta_selection");
pub(crate) const ASSOCIATIONAL_POWER_PRIOR_GAMMA_SELECTION: UnitId =
    UnitId::new("associational.power_prior_gamma_selection");
pub(crate) const ASSOCIATIONAL_POWER_PRIOR_LINEAR_SELECTION: UnitId =
    UnitId::new("associational.power_prior_linear_selection");
pub(crate) const ASSOCIATIONAL_PREFERENCE_CHOICE_MODEL: UnitId =
    UnitId::new("associational.preference_choice_model");
pub(crate) const ASSOCIATIONAL_PREFERENCE_COMPATIBLE_SET: UnitId =
    UnitId::new("associational.preference_compatible_set");
pub(crate) const ASSOCIATIONAL_PREPARED_DATA_DIAGNOSTICS: UnitId =
    UnitId::new("associational.prepared_data_diagnostics");
pub(crate) const ASSOCIATIONAL_PREPARED_STALENESS_REPORT: UnitId =
    UnitId::new("associational.prepared_staleness_report");
pub(crate) const ASSOCIATIONAL_REPEAT_CODINGS_LATENT_CLASS: UnitId =
    UnitId::new("associational.repeat_codings_latent_class");
pub(crate) const ASSOCIATIONAL_RETAINED_DATA_DIAGNOSTICS: UnitId =
    UnitId::new("associational.retained_data_diagnostics");
pub(crate) const ASSOCIATIONAL_SOFT_EXPOSURE_CORRECTION: UnitId =
    UnitId::new("associational.soft_exposure_correction");
pub(crate) const ASSOCIATIONAL_STALENESS_BASELINE: UnitId =
    UnitId::new("associational.staleness_baseline");
pub(crate) const ASSOCIATIONAL_TEMPORAL_LINEAR_PREDICTION: UnitId =
    UnitId::new("associational.temporal_linear_prediction");
pub(crate) const CATEGORICAL_POSTERIOR_CANDIDATE_CATEGORICAL_POSTERIOR_CANDIDATE: UnitId =
    UnitId::new("categorical_posterior_candidate.categorical_posterior_candidate");
pub(crate) const CYCLIC_CYCLIC_ACTION_WORLD_DECISION: UnitId =
    UnitId::new("cyclic.cyclic_action_world_decision");
pub(crate) const CYCLIC_CYCLIC_FAMILY: UnitId = UnitId::new("cyclic.cyclic_family");
pub(crate) const CYCLIC_CYCLIC_POSTERIOR_ACTION_DECISION: UnitId =
    UnitId::new("cyclic.cyclic_posterior_action_decision");
pub(crate) const CYCLIC_CYCLIC_TARGET_FEEDBACK_DECISION: UnitId =
    UnitId::new("cyclic.cyclic_target_feedback_decision");
pub(crate) const CYCLIC_EXTERNAL_FEEDBACK_EQUILIBRIUM: UnitId =
    UnitId::new("cyclic.external_feedback_equilibrium");
pub(crate) const CYCLIC_EXTERNAL_FEEDBACK_FIT: UnitId = UnitId::new("cyclic.external_feedback_fit");
pub(crate) const CYCLIC_LOCAL_CYCLIC_CALLBACK: UnitId = UnitId::new("cyclic.local_cyclic_callback");
pub(crate) const DESIGN_BASED_ADAPTIVE_CHOICE_ARRIVAL: UnitId =
    UnitId::new("design_based.adaptive_choice_arrival");
pub(crate) const DESIGN_BASED_ADAPTIVE_REGIME_EVIDENCE: UnitId =
    UnitId::new("design_based.adaptive_regime_evidence");
pub(crate) const DESIGN_BASED_ADAPTIVE_RESULT_INTERVAL: UnitId =
    UnitId::new("design_based.adaptive_result_interval");
pub(crate) const DESIGN_BASED_ADMG_CONDITIONAL_TRANSPORT_IDENTIFICATION: UnitId =
    UnitId::new("design_based.admg_conditional_transport_identification");
pub(crate) const DESIGN_BASED_ALIGNED_ARRIVAL_POSTERIOR: UnitId =
    UnitId::new("design_based.aligned_arrival_posterior");
pub(crate) const DESIGN_BASED_BATCH_JOINT_FAMILY_INFERENCE: UnitId =
    UnitId::new("design_based.batch_joint_family_inference");
pub(crate) const DESIGN_BASED_BATCH_RETARGET_COVARIANCE: UnitId =
    UnitId::new("design_based.batch_retarget_covariance");
pub(crate) const DESIGN_BASED_BATCH_RETARGET_COVARIANCE_BAYESIAN: UnitId =
    UnitId::new("design_based.batch_retarget_covariance_bayesian");
pub(crate) const DESIGN_BASED_BINARY_OBSERVATION_RECOVERY_BAYESIAN: UnitId =
    UnitId::new("design_based.binary_observation_recovery_bayesian");
pub(crate) const DESIGN_BASED_CALLER_REPAIR_RANKING: UnitId =
    UnitId::new("design_based.caller_repair_ranking");
pub(crate) const DESIGN_BASED_CATEGORICAL_TREATMENT_BAYESIAN: UnitId =
    UnitId::new("design_based.categorical_treatment_bayesian");
pub(crate) const DESIGN_BASED_CATEGORICAL_TREATMENT_DECLARED: UnitId =
    UnitId::new("design_based.categorical_treatment_declared");
pub(crate) const DESIGN_BASED_CHAIN_OBSERVATION_RECOVERY_BAYESIAN: UnitId =
    UnitId::new("design_based.chain_observation_recovery_bayesian");
pub(crate) const DESIGN_BASED_CHAIN_RECOVERY_IDENTIFICATION: UnitId =
    UnitId::new("design_based.chain_recovery_identification");
pub(crate) const DESIGN_BASED_CHOICE_RESULT_INTERVAL: UnitId =
    UnitId::new("design_based.choice_result_interval");
pub(crate) const DESIGN_BASED_CLASSICAL_TRANSPORT_IDENTIFICATION: UnitId =
    UnitId::new("design_based.classical_transport_identification");
pub(crate) const DESIGN_BASED_CLUSTER_EVIDENCE: UnitId =
    UnitId::new("design_based.cluster_evidence");
pub(crate) const DESIGN_BASED_CLUSTERED_DML_AIPW: UnitId =
    UnitId::new("design_based.clustered_dml_aipw");
pub(crate) const DESIGN_BASED_CLUSTERED_DML_AIPW_BAYESIAN: UnitId =
    UnitId::new("design_based.clustered_dml_aipw_bayesian");
pub(crate) const DESIGN_BASED_COHORT_TRANSPORT_FROM_RESULT: UnitId =
    UnitId::new("design_based.cohort_transport_from_result");
pub(crate) const DESIGN_BASED_COMPACT_EXPORT_EVALUATION: UnitId =
    UnitId::new("design_based.compact_export_evaluation");
pub(crate) const DESIGN_BASED_CONTINUOUS_OUTCOME_ERROR: UnitId =
    UnitId::new("design_based.continuous_outcome_error");
pub(crate) const DESIGN_BASED_CONTINUOUS_REGRESSION_CALIBRATION: UnitId =
    UnitId::new("design_based.continuous_regression_calibration");
pub(crate) const DESIGN_BASED_CONTINUOUS_SIMEX: UnitId =
    UnitId::new("design_based.continuous_simex");
pub(crate) const DESIGN_BASED_COUNTERFACTUAL_TRANSPORT_EVALUATION: UnitId =
    UnitId::new("design_based.counterfactual_transport_evaluation");
pub(crate) const DESIGN_BASED_COUNTERFACTUAL_TRANSPORT_IDENTIFICATION: UnitId =
    UnitId::new("design_based.counterfactual_transport_identification");
pub(crate) const DESIGN_BASED_DECISION_RELIABILITY_SELECTION_AWARE_EVALUATION: UnitId =
    UnitId::new("design_based.decision_reliability_selection_aware_evaluation");
pub(crate) const DESIGN_BASED_DEPENDENT_POLICY_EVALUATION: UnitId =
    UnitId::new("design_based.dependent_policy_evaluation");
pub(crate) const DESIGN_BASED_DESCRIPTIVE_COMPARISON: UnitId =
    UnitId::new("design_based.descriptive_comparison");
pub(crate) const DESIGN_BASED_DETECTION_DEPENDENT_PREVALENCE_DRAWS: UnitId =
    UnitId::new("design_based.detection_dependent_prevalence_draws");
pub(crate) const DESIGN_BASED_DISCOVERED_CLASS_TRANSPORT: UnitId =
    UnitId::new("design_based.discovered_class_transport");
pub(crate) const DESIGN_BASED_DISCOVERED_STATIC_TRANSPORT_ESTIMATE: UnitId =
    UnitId::new("design_based.discovered_static_transport_estimate");
pub(crate) const DESIGN_BASED_DISCOVERED_TRIAL_COMPATIBLE_ESTIMATE: UnitId =
    UnitId::new("design_based.discovered_trial_compatible_estimate");
pub(crate) const DESIGN_BASED_DISCOVERED_TRIAL_CONFIDENCE_SET: UnitId =
    UnitId::new("design_based.discovered_trial_confidence_set");
pub(crate) const DESIGN_BASED_DML_SCORE_COVARIANCE: UnitId =
    UnitId::new("design_based.dml_score_covariance");
pub(crate) const DESIGN_BASED_DOSE_GRID_BIAS_AWARE: UnitId =
    UnitId::new("design_based.dose_grid_bias_aware");
pub(crate) const DESIGN_BASED_DOSE_GRID_FUNCTIONAL_BAYESIAN: UnitId =
    UnitId::new("design_based.dose_grid_functional_bayesian");
pub(crate) const DESIGN_BASED_DOSE_GRID_FUNCTIONAL_ESTIMATE: UnitId =
    UnitId::new("design_based.dose_grid_functional_estimate");
pub(crate) const DESIGN_BASED_DOSE_GRID_POSTERIOR_ROW: UnitId =
    UnitId::new("design_based.dose_grid_posterior_row");
pub(crate) const DESIGN_BASED_EXCURSION_PANEL_BRIDGE: UnitId =
    UnitId::new("design_based.excursion_panel_bridge");
pub(crate) const DESIGN_BASED_EXPOSURE_MISCLASSIFICATION_DRAWS: UnitId =
    UnitId::new("design_based.exposure_misclassification_draws");
pub(crate) const DESIGN_BASED_FACTORIZED_JOINT_CELLS: UnitId =
    UnitId::new("design_based.factorized_joint_cells");
pub(crate) const DESIGN_BASED_FIXED_GRAPH_CONDITIONAL_MECHANISM_SENSITIVITY: UnitId =
    UnitId::new("design_based.fixed_graph_conditional_mechanism_sensitivity");
pub(crate) const DESIGN_BASED_FIXED_GRAPH_OUTCOME_KERNEL_SENSITIVITY: UnitId =
    UnitId::new("design_based.fixed_graph_outcome_kernel_sensitivity");
pub(crate) const DESIGN_BASED_FIXED_GRAPH_ROOT_MECHANISM_SENSITIVITY: UnitId =
    UnitId::new("design_based.fixed_graph_root_mechanism_sensitivity");
pub(crate) const DESIGN_BASED_FIXED_GRAPH_TREATMENT_LEVEL_KERNEL_SENSITIVITY: UnitId =
    UnitId::new("design_based.fixed_graph_treatment_level_kernel_sensitivity");
pub(crate) const DESIGN_BASED_GENERALIZED_PROPENSITY_AIPW: UnitId =
    UnitId::new("design_based.generalized_propensity_aipw");
pub(crate) const DESIGN_BASED_JOINT_CELLS_LEARNER_FIT: UnitId =
    UnitId::new("design_based.joint_cells_learner_fit");
pub(crate) const DESIGN_BASED_JOINT_EXCURSION_EVIDENCE: UnitId =
    UnitId::new("design_based.joint_excursion_evidence");
pub(crate) const DESIGN_BASED_JOINT_EXCURSION_PANEL_BRIDGE: UnitId =
    UnitId::new("design_based.joint_excursion_panel_bridge");
pub(crate) const DESIGN_BASED_JOINT_STATIC_REGIME_BOOTSTRAP_EVIDENCE: UnitId =
    UnitId::new("design_based.joint_static_regime_bootstrap_evidence");
pub(crate) const DESIGN_BASED_JOINT_STATIC_REGIME_EVIDENCE: UnitId =
    UnitId::new("design_based.joint_static_regime_evidence");
pub(crate) const DESIGN_BASED_LATENT_CLASS_EFFECTS: UnitId =
    UnitId::new("design_based.latent_class_effects");
pub(crate) const DESIGN_BASED_LATENT_CLASS_EFFECTS_BAYESIAN: UnitId =
    UnitId::new("design_based.latent_class_effects_bayesian");
pub(crate) const DESIGN_BASED_LEARNED_CONTINUOUS_TRIAL_ANALYTIC: UnitId =
    UnitId::new("design_based.learned_continuous_trial_analytic");
pub(crate) const DESIGN_BASED_LEARNED_CONTINUOUS_TRIAL_BOOTSTRAP: UnitId =
    UnitId::new("design_based.learned_continuous_trial_bootstrap");
pub(crate) const DESIGN_BASED_LEARNED_CONTINUOUS_TRIAL_POINT: UnitId =
    UnitId::new("design_based.learned_continuous_trial_point");
pub(crate) const DESIGN_BASED_LEARNED_TRIAL_AIPW_BOOTSTRAP: UnitId =
    UnitId::new("design_based.learned_trial_aipw_bootstrap");
pub(crate) const DESIGN_BASED_LEARNED_TRIAL_AIPW_POINT: UnitId =
    UnitId::new("design_based.learned_trial_aipw_point");
pub(crate) const DESIGN_BASED_MARGINAL_STRUCTURAL_MODEL_BAYESIAN: UnitId =
    UnitId::new("design_based.marginal_structural_model_bayesian");
pub(crate) const DESIGN_BASED_MATCHED_CASE_CONTROL: UnitId =
    UnitId::new("design_based.matched_case_control");
pub(crate) const DESIGN_BASED_MATCHED_DESIGN_SENSITIVITY: UnitId =
    UnitId::new("design_based.matched_design_sensitivity");
pub(crate) const DESIGN_BASED_MATCHED_PAIR_EVIDENCE: UnitId =
    UnitId::new("design_based.matched_pair_evidence");
pub(crate) const DESIGN_BASED_MEASURED_EXPOSURE_EFFECT: UnitId =
    UnitId::new("design_based.measured_exposure_effect");
pub(crate) const DESIGN_BASED_MEASURED_EXPOSURE_STRUCTURE_EFFECT: UnitId =
    UnitId::new("design_based.measured_exposure_structure_effect");
pub(crate) const DESIGN_BASED_MECHANISM_DISCREPANCY_BAYESIAN: UnitId =
    UnitId::new("design_based.mechanism_discrepancy_bayesian");
pub(crate) const DESIGN_BASED_MISSING_OUTCOME_DEPARTURE_SENSITIVITY: UnitId =
    UnitId::new("design_based.missing_outcome_departure_sensitivity");
pub(crate) const DESIGN_BASED_MIXED_SOURCE_IDENTIFICATION: UnitId =
    UnitId::new("design_based.mixed_source_identification");
pub(crate) const DESIGN_BASED_MNAR_FIXED_SHIFT: UnitId =
    UnitId::new("design_based.mnar_fixed_shift");
pub(crate) const DESIGN_BASED_MSM_BOUNDS_ESTIMATE: UnitId =
    UnitId::new("design_based.msm_bounds_estimate");
pub(crate) const DESIGN_BASED_MZ_TRANSPORT_EMPIRICAL: UnitId =
    UnitId::new("design_based.mz_transport_empirical");
pub(crate) const DESIGN_BASED_MZ_TRANSPORT_IDENTIFICATION: UnitId =
    UnitId::new("design_based.mz_transport_identification");
pub(crate) const DESIGN_BASED_MZ_TRANSPORT_POINT: UnitId =
    UnitId::new("design_based.mz_transport_point");
pub(crate) const DESIGN_BASED_OBSERVATION_RECOVERY_ESTIMATE: UnitId =
    UnitId::new("design_based.observation_recovery_estimate");
pub(crate) const DESIGN_BASED_OBSERVATION_RECOVERY_IDENTIFICATION: UnitId =
    UnitId::new("design_based.observation_recovery_identification");
pub(crate) const DESIGN_BASED_OBSERVATIONAL_POLICY: UnitId =
    UnitId::new("design_based.observational_policy");
pub(crate) const DESIGN_BASED_OBSERVATIONAL_SURVIVAL_EFFECT: UnitId =
    UnitId::new("design_based.observational_survival_effect");
pub(crate) const DESIGN_BASED_OUTCOME_NUISANCE_PRIOR: UnitId =
    UnitId::new("design_based.outcome_nuisance_prior");
pub(crate) const DESIGN_BASED_PATIENT_SURROGATE_IDENTIFICATION: UnitId =
    UnitId::new("design_based.patient_surrogate_identification");
pub(crate) const DESIGN_BASED_PENALIZED_PROPENSITY_AIPW: UnitId =
    UnitId::new("design_based.penalized_propensity_aipw");
pub(crate) const DESIGN_BASED_PENALIZED_PROPENSITY_AIPW_BAYESIAN: UnitId =
    UnitId::new("design_based.penalized_propensity_aipw_bayesian");
pub(crate) const DESIGN_BASED_POLICY_SUBSAMPLING: UnitId =
    UnitId::new("design_based.policy_subsampling");
pub(crate) const DESIGN_BASED_POSTERIOR_PREDICTIVE_CHECK: UnitId =
    UnitId::new("design_based.posterior_predictive_check");
pub(crate) const DESIGN_BASED_PREDICTIVE_ASSESSMENT_SEALED_REPORT: UnitId =
    UnitId::new("design_based.predictive_assessment_sealed_report");
pub(crate) const DESIGN_BASED_PREDICTIVE_CALIBRATION_DIAGNOSTICS: UnitId =
    UnitId::new("design_based.predictive_calibration_diagnostics");
pub(crate) const DESIGN_BASED_PREDICTIVE_DISTRIBUTION_DRIFT: UnitId =
    UnitId::new("design_based.predictive_distribution_drift");
pub(crate) const DESIGN_BASED_PREDICTIVE_PROPER_SCORES: UnitId =
    UnitId::new("design_based.predictive_proper_scores");
pub(crate) const DESIGN_BASED_PREDICTIVE_SCORE_DIFFERENCES: UnitId =
    UnitId::new("design_based.predictive_score_differences");
pub(crate) const DESIGN_BASED_PREDICTIVE_SCORE_INTERVAL: UnitId =
    UnitId::new("design_based.predictive_score_interval");
pub(crate) const DESIGN_BASED_PREPARED_ADJUSTED_RECALCULATION: UnitId =
    UnitId::new("design_based.prepared_adjusted_recalculation");
pub(crate) const DESIGN_BASED_PREPARED_POLICY_VALUE: UnitId =
    UnitId::new("design_based.prepared_policy_value");
pub(crate) const DESIGN_BASED_PREPARED_SCORE_RETARGET: UnitId =
    UnitId::new("design_based.prepared_score_retarget");
pub(crate) const DESIGN_BASED_PRIOR_PREDICTIVE_CHECK: UnitId =
    UnitId::new("design_based.prior_predictive_check");
pub(crate) const DESIGN_BASED_PROPOSAL_ARRIVAL: UnitId =
    UnitId::new("design_based.proposal_arrival");
pub(crate) const DESIGN_BASED_QUADRATIC_DOSE_BAYESIAN: UnitId =
    UnitId::new("design_based.quadratic_dose_bayesian");
pub(crate) const DESIGN_BASED_QUADRATIC_DOSE_ESTIMATE: UnitId =
    UnitId::new("design_based.quadratic_dose_estimate");
pub(crate) const DESIGN_BASED_RANDOMIZED_MISSING_OUTCOMES_ITT: UnitId =
    UnitId::new("design_based.randomized_missing_outcomes_itt");
pub(crate) const DESIGN_BASED_RANDOMIZED_QUANTILE_GRID: UnitId =
    UnitId::new("design_based.randomized_quantile_grid");
pub(crate) const DESIGN_BASED_RECIPE_LOGISTIC_STANDARDIZATION: UnitId =
    UnitId::new("design_based.recipe_logistic_standardization");
pub(crate) const DESIGN_BASED_REPAIR_SEARCH_RECEIPT: UnitId =
    UnitId::new("design_based.repair_search_receipt");
pub(crate) const DESIGN_BASED_REPEAT_CODED_EXPOSURE_DRAWS: UnitId =
    UnitId::new("design_based.repeat_coded_exposure_draws");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_E_VALUE: UnitId =
    UnitId::new("design_based.retained_sensitivity_e_value");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_E_VALUE_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_e_value_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_EMPIRICAL_MSM: UnitId =
    UnitId::new("design_based.retained_sensitivity_empirical_msm");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MEDIATION_COMPONENT_E_VALUE_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_mediation_component_e_value_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MEDIATION_COMPONENT_OVB_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_mediation_component_ovb_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MEDIATION_CORRELATION: UnitId =
    UnitId::new("design_based.retained_sensitivity_mediation_correlation");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MEDIATION_CORRELATION_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_mediation_correlation_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MEDIATION_PATH_OVB: UnitId =
    UnitId::new("design_based.retained_sensitivity_mediation_path_ovb");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MSM_PARAMETERS_E_VALUE: UnitId =
    UnitId::new("design_based.retained_sensitivity_msm_parameters_e_value");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MSM_PARAMETERS_E_VALUE_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_msm_parameters_e_value_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MSM_PARAMETERS_OVB: UnitId =
    UnitId::new("design_based.retained_sensitivity_msm_parameters_ovb");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MSM_PARAMETERS_OVB_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_msm_parameters_ovb_posterior");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_MSM_PARAMETERS_REFIT_OVB: UnitId =
    UnitId::new("design_based.retained_sensitivity_msm_parameters_refit_ovb");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_OMITTED_VARIABLE_BIAS: UnitId =
    UnitId::new("design_based.retained_sensitivity_omitted_variable_bias");
pub(crate) const DESIGN_BASED_RETAINED_SENSITIVITY_OMITTED_VARIABLE_BIAS_POSTERIOR: UnitId =
    UnitId::new("design_based.retained_sensitivity_omitted_variable_bias_posterior");
pub(crate) const DESIGN_BASED_SAMPLE_SPLIT_EFFECT_CLUSTER: UnitId =
    UnitId::new("design_based.sample_split_effect_cluster");
pub(crate) const DESIGN_BASED_SAMPLE_SPLIT_EFFECT_HC1: UnitId =
    UnitId::new("design_based.sample_split_effect_hc1");
pub(crate) const DESIGN_BASED_SAMPLE_SPLIT_EFFECT_HC3: UnitId =
    UnitId::new("design_based.sample_split_effect_hc3");
pub(crate) const DESIGN_BASED_SAMPLING_WEIGHTS_ESTIMATE: UnitId =
    UnitId::new("design_based.sampling_weights_estimate");
pub(crate) const DESIGN_BASED_SEQUENTIAL_POLICY_RELIABILITY: UnitId =
    UnitId::new("design_based.sequential_policy_reliability");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_CLUSTERED: UnitId =
    UnitId::new("design_based.smoothed_dose_clustered");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_CLUSTERED_WEIGHTED: UnitId =
    UnitId::new("design_based.smoothed_dose_clustered_weighted");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_LEARNER_TRANSPORT: UnitId =
    UnitId::new("design_based.smoothed_dose_learner_transport");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_OUTCOME_POSTERIOR: UnitId =
    UnitId::new("design_based.smoothed_dose_outcome_posterior");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_RESPONSE: UnitId =
    UnitId::new("design_based.smoothed_dose_response");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_SERIAL: UnitId =
    UnitId::new("design_based.smoothed_dose_serial");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_SERIAL_WEIGHTED: UnitId =
    UnitId::new("design_based.smoothed_dose_serial_weighted");
pub(crate) const DESIGN_BASED_SMOOTHED_DOSE_WEIGHTED: UnitId =
    UnitId::new("design_based.smoothed_dose_weighted");
pub(crate) const DESIGN_BASED_SOFT_EXPOSURE_DRAWS: UnitId =
    UnitId::new("design_based.soft_exposure_draws");
pub(crate) const DESIGN_BASED_SPLIT_EFFECT_ESTIMATE: UnitId =
    UnitId::new("design_based.split_effect_estimate");
pub(crate) const DESIGN_BASED_SUPPLIED_MEDIATION_SENSITIVITY: UnitId =
    UnitId::new("design_based.supplied_mediation_sensitivity");
pub(crate) const DESIGN_BASED_SUPPLIED_MSM_PARAMETER_SENSITIVITY: UnitId =
    UnitId::new("design_based.supplied_msm_parameter_sensitivity");
pub(crate) const DESIGN_BASED_SUPPLIED_OMITTED_VARIABLE_BIAS: UnitId =
    UnitId::new("design_based.supplied_omitted_variable_bias");
pub(crate) const DESIGN_BASED_SUPPLIED_POSTERIOR_PREDICTIVE_TARGET: UnitId =
    UnitId::new("design_based.supplied_posterior_predictive_target");
pub(crate) const DESIGN_BASED_SUPPLIED_PRIOR_SENSITIVITY_TARGET: UnitId =
    UnitId::new("design_based.supplied_prior_sensitivity_target");
pub(crate) const DESIGN_BASED_SWITCHBACK_EVIDENCE: UnitId =
    UnitId::new("design_based.switchback_evidence");
pub(crate) const DESIGN_BASED_TARGET_REFUTATION: UnitId =
    UnitId::new("design_based.target_refutation");
pub(crate) const DESIGN_BASED_TARGET_REFUTATION_RETAINED: UnitId =
    UnitId::new("design_based.target_refutation_retained");
pub(crate) const DESIGN_BASED_TRAJECTORY_SURVIVAL_BOOTSTRAP: UnitId =
    UnitId::new("design_based.trajectory_survival_bootstrap");
pub(crate) const DESIGN_BASED_TRANSPORT_GRID_EMPIRICAL: UnitId =
    UnitId::new("design_based.transport_grid_empirical");
pub(crate) const DESIGN_BASED_TRANSPORT_GRID_EXACT: UnitId =
    UnitId::new("design_based.transport_grid_exact");
pub(crate) const DESIGN_BASED_TRIAL_AIPW_LEARNER_TRANSPORT: UnitId =
    UnitId::new("design_based.trial_aipw_learner_transport");
pub(crate) const DESIGN_BASED_VECTOR_TREATMENT_BAYESIAN: UnitId =
    UnitId::new("design_based.vector_treatment_bayesian");
pub(crate) const DESIGN_BASED_VECTOR_TREATMENT_FIT: UnitId =
    UnitId::new("design_based.vector_treatment_fit");
pub(crate) const DESIGN_BASED_WEIGHTED_TARGET_EFFECT: UnitId =
    UnitId::new("design_based.weighted_target_effect");
pub(crate) const DESIGN_BASED_Z_TRANSPORT_ESTIMATE: UnitId =
    UnitId::new("design_based.z_transport_estimate");
pub(crate) const DESIGN_BASED_Z_TRANSPORT_IDENTIFICATION: UnitId =
    UnitId::new("design_based.z_transport_identification");
pub(crate) const DISCOVERY_BINARY_NESTED_MARKOV_PILOT: UnitId =
    UnitId::new("discovery.binary_nested_markov_pilot");
pub(crate) const DISCOVERY_DISCOVER_STATIC: UnitId = UnitId::new("discovery.discover_static");
pub(crate) const DISCOVERY_DISCOVER_TEMPORAL: UnitId = UnitId::new("discovery.discover_temporal");
pub(crate) const DISCOVERY_DISCOVERY_VALIDATION: UnitId =
    UnitId::new("discovery.discovery_validation");
pub(crate) const DISCOVERY_GRAPH_SELECTION_PER_IMPUTATION: UnitId =
    UnitId::new("discovery.graph_selection_per_imputation");
pub(crate) const DISCOVERY_LEARNED_RPCMCI_DISCOVERY: UnitId =
    UnitId::new("discovery.learned_rpcmci_discovery");
pub(crate) const DISCOVERY_PER_POPULATION_STRUCTURE_SEARCH: UnitId =
    UnitId::new("discovery.per_population_structure_search");
pub(crate) const DISCOVERY_SAMPLE_SPLIT_DISCOVERY: UnitId =
    UnitId::new("discovery.sample_split_discovery");
pub(crate) const DISCOVERY_SCOPED_STATIC_SEARCH: UnitId =
    UnitId::new("discovery.scoped_static_search");
pub(crate) const DISCOVERY_STRUCTURE_STABILITY_FREQUENCIES: UnitId =
    UnitId::new("discovery.structure_stability_frequencies");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION: UnitId =
    UnitId::new("graph_imputation.graph_imputation");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_BERNOULLI_PREDICTIVE_CLUSTER_BOOTSTRAP_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_bernoulli_predictive_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_BERNOULLI_PREDICTIVE_WORLD_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_bernoulli_predictive_world_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_CONFOUNDED_KERNEL_TRANSPORT_CLUSTER_BOOTSTRAP_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_confounded_kernel_transport_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_CONFOUNDED_TRANSPORT_CLUSTER_BOOTSTRAP_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_confounded_transport_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_CONFOUNDED_TRANSPORT_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_confounded_transport_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_EFFECT_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_effect_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_GAUSSIAN_PREDICTIVE_CLUSTER_BOOTSTRAP_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_gaussian_predictive_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_GAUSSIAN_TARGET_PREDICTIVE_WORLD_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_gaussian_target_predictive_world_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_KERNEL_TRANSPORT_CLUSTER_BOOTSTRAP_DECISION:
    UnitId =
    UnitId::new("graph_imputation.graph_imputation_kernel_transport_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_KERNEL_TRANSPORT_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_kernel_transport_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_MAR_TRANSPORT_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_mar_transport_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_TRANSPORT_CLUSTER_BOOTSTRAP_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_transport_cluster_bootstrap_decision");
pub(crate) const GRAPH_IMPUTATION_GRAPH_IMPUTATION_TRANSPORT_DECISION: UnitId =
    UnitId::new("graph_imputation.graph_imputation_transport_decision");
pub(crate) const GRAPH_IMPUTATION_POOLED_IMPUTATION_POSTERIOR: UnitId =
    UnitId::new("graph_imputation.pooled_imputation_posterior");
pub(crate) const JOINT_PANEL_JOINT_DESIGN: UnitId = UnitId::new("joint_panel.joint_design");
pub(crate) const JOINT_PANEL_JOINT_PANEL_EXPERIMENT: UnitId =
    UnitId::new("joint_panel.joint_panel_experiment");
pub(crate) const JOINT_PANEL_JOINT_PANEL_IMPUTATION: UnitId =
    UnitId::new("joint_panel.joint_panel_imputation");
pub(crate) const JOINT_PANEL_JOINT_PANEL_PROGRAM_SEARCH: UnitId =
    UnitId::new("joint_panel.joint_panel_program_search");
pub(crate) const JOINT_PANEL_JOINT_PANEL_PROGRAM_SELECTION: UnitId =
    UnitId::new("joint_panel.joint_panel_program_selection");
pub(crate) const JOINT_PANEL_JOINT_PANEL_RESPONSE: UnitId =
    UnitId::new("joint_panel.joint_panel_response");
pub(crate) const JOINT_PANEL_JOINT_PANEL_TIME_VARYING: UnitId =
    UnitId::new("joint_panel.joint_panel_time_varying");
pub(crate) const PLANNING_ADAPTIVE_POLICY_SEARCH: UnitId =
    UnitId::new("planning.adaptive_policy_search");
pub(crate) const PLANNING_ALIGNED_POSTERIOR_DECISIONS: UnitId =
    UnitId::new("planning.aligned_posterior_decisions");
pub(crate) const PLANNING_CHOICE_STUDY_RANKING: UnitId =
    UnitId::new("planning.choice_study_ranking");
pub(crate) const PLANNING_CONDITIONAL_STUDY_RANKING: UnitId =
    UnitId::new("planning.conditional_study_ranking");
pub(crate) const PLANNING_CONTRACT_BOUND_DESIGN_RANKING: UnitId =
    UnitId::new("planning.contract_bound_design_ranking");
pub(crate) const PLANNING_DECISION_MARGIN_INTERVAL_CANDIDATES: UnitId =
    UnitId::new("planning.decision_margin_interval_candidates");
pub(crate) const PLANNING_DESIGN_CONSTRAINED_CONTINUOUS_SIGNAL: UnitId =
    UnitId::new("planning.design_constrained_continuous_signal");
pub(crate) const PLANNING_DESIGN_EXTERNAL_POSTERIOR_ROWS: UnitId =
    UnitId::new("planning.design_external_posterior_rows");
pub(crate) const PLANNING_DESIGN_EXTERNAL_SIGNAL: UnitId =
    UnitId::new("planning.design_external_signal");
pub(crate) const PLANNING_DESIGN_RANKING: UnitId = UnitId::new("planning.design_ranking");
pub(crate) const PLANNING_DESIGN_RANKING_EVALUATION: UnitId =
    UnitId::new("planning.design_ranking_evaluation");
pub(crate) const PLANNING_DESIGN_STUDY_CANDIDATE: UnitId =
    UnitId::new("planning.design_study_candidate");
pub(crate) const PLANNING_EVIDENCE_OBLIGATIONS: UnitId =
    UnitId::new("planning.evidence_obligations");
pub(crate) const PLANNING_EVIDENCE_PLAN_OVER_ROUTES: UnitId =
    UnitId::new("planning.evidence_plan_over_routes");
pub(crate) const PLANNING_EXPERIMENT_PLANNING: UnitId = UnitId::new("planning.experiment_planning");
pub(crate) const PLANNING_FALLBACK_EVIDENCE_NEEDS: UnitId =
    UnitId::new("planning.fallback_evidence_needs");
pub(crate) const PLANNING_IDENTIFICATION_REPAIR: UnitId =
    UnitId::new("planning.identification_repair");
pub(crate) const PLANNING_PRIOR_SIGNAL_ADAPTATION: UnitId =
    UnitId::new("planning.prior_signal_adaptation");
pub(crate) const PLANNING_PROPOSAL_RECEIPT_ARRIVAL: UnitId =
    UnitId::new("planning.proposal_receipt_arrival");
pub(crate) const PLANNING_REPAIR_BOUND_DESIGN_RANKING: UnitId =
    UnitId::new("planning.repair_bound_design_ranking");
pub(crate) const PLANNING_STRUCTURE_IDENTIFICATION: UnitId =
    UnitId::new("planning.structure_identification");
pub(crate) const PLANNING_STUDY_ADDITION_PLANNING: UnitId =
    UnitId::new("planning.study_addition_planning");
pub(crate) const PLANNING_Z_TRANSPORT_EVIDENCE_PLANNING: UnitId =
    UnitId::new("planning.z_transport_evidence_planning");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_ANYTIME_EXCLUSION: UnitId =
    UnitId::new("propagation_chain.adaptive_anytime_exclusion");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_BAYESIAN_MARTINGALE_GAP: UnitId =
    UnitId::new("propagation_chain.adaptive_bayesian_martingale_gap");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_DECISION_REPORT: UnitId =
    UnitId::new("propagation_chain.adaptive_decision_report");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_BAYESIAN_POSTERIOR: UnitId =
    UnitId::new("propagation_chain.adaptive_live_bayesian_posterior");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_CONFIDENCE_SEQUENCE: UnitId =
    UnitId::new("propagation_chain.adaptive_live_confidence_sequence");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_GROUP_SEQUENTIAL: UnitId =
    UnitId::new("propagation_chain.adaptive_live_group_sequential");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_REPEATED_MEASURES_WEIGHTING: UnitId =
    UnitId::new("propagation_chain.adaptive_live_repeated_measures_weighting");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_STOPPING: UnitId =
    UnitId::new("propagation_chain.adaptive_live_stopping");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_LIVE_WEIGHTING: UnitId =
    UnitId::new("propagation_chain.adaptive_live_weighting");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_ORDERED_P_VALUE: UnitId =
    UnitId::new("propagation_chain.adaptive_ordered_p_value");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_PARTICIPANT_PROCEDURE: UnitId =
    UnitId::new("propagation_chain.adaptive_participant_procedure");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_PROCEDURE_LAW: UnitId =
    UnitId::new("propagation_chain.adaptive_procedure_law");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_REPEATED_MEASURES: UnitId =
    UnitId::new("propagation_chain.adaptive_repeated_measures");
pub(crate) const PROPAGATION_CHAIN_ADAPTIVE_WEIGHTING_SIMULATION: UnitId =
    UnitId::new("propagation_chain.adaptive_weighting_simulation");
pub(crate) const PROPAGATION_CHAIN_ALIGNED_DRAW_MOMENTS: UnitId =
    UnitId::new("propagation_chain.aligned_draw_moments");
pub(crate) const PROPAGATION_CHAIN_ASSESSED_BRIDGE_POSTERIOR_NODE_DECISION_BUNDLE_RECOMPUTATION:
    UnitId =
    UnitId::new("propagation_chain.assessed_bridge_posterior_node_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_BINARY_MISCLASSIFICATION: UnitId =
    UnitId::new("propagation_chain.binary_misclassification");
pub(crate) const PROPAGATION_CHAIN_BOUNDED_COMPONENT_POSTERIOR_DECISION: UnitId =
    UnitId::new("propagation_chain.bounded_component_posterior_decision");
pub(crate) const PROPAGATION_CHAIN_BRIDGE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.bridge_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_BRIDGE_INTERVAL_THRESHOLD: UnitId =
    UnitId::new("propagation_chain.bridge_interval_threshold");
pub(crate) const PROPAGATION_CHAIN_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_CERTIFIED_PREFERENCE_ATTACHED_DECISION: UnitId =
    UnitId::new("propagation_chain.certified_preference_attached_decision");
pub(crate) const PROPAGATION_CHAIN_CHAIN_DECISION: UnitId =
    UnitId::new("propagation_chain.chain_decision");
pub(crate) const PROPAGATION_CHAIN_CHAIN_ROBUST_DECISION: UnitId =
    UnitId::new("propagation_chain.chain_robust_decision");
pub(crate) const PROPAGATION_CHAIN_CHECKED_STUDY_CLAIM_COMPOSITION: UnitId =
    UnitId::new("propagation_chain.checked_study_claim_composition");
pub(crate) const PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_POSTERIOR: UnitId =
    UnitId::new("propagation_chain.choice_hierarchical_posterior");
pub(crate) const PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_STOPPING: UnitId =
    UnitId::new("propagation_chain.choice_hierarchical_stopping");
pub(crate) const PROPAGATION_CHAIN_CHOICE_HIERARCHICAL_STUDY_RANKING: UnitId =
    UnitId::new("propagation_chain.choice_hierarchical_study_ranking");
pub(crate) const PROPAGATION_CHAIN_CHOICE_OPERATING_CHARACTERISTICS: UnitId =
    UnitId::new("propagation_chain.choice_operating_characteristics");
pub(crate) const PROPAGATION_CHAIN_CHOICE_POOLED_POSTERIOR: UnitId =
    UnitId::new("propagation_chain.choice_pooled_posterior");
pub(crate) const PROPAGATION_CHAIN_CHOICE_POOLED_STOPPING: UnitId =
    UnitId::new("propagation_chain.choice_pooled_stopping");
pub(crate) const PROPAGATION_CHAIN_CHOICE_POOLED_STUDY_RANKING: UnitId =
    UnitId::new("propagation_chain.choice_pooled_study_ranking");
pub(crate) const PROPAGATION_CHAIN_CLASSICAL_MEASUREMENT_ERROR: UnitId =
    UnitId::new("propagation_chain.classical_measurement_error");
pub(crate) const PROPAGATION_CHAIN_CLUSTER_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.cluster_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_COHORT_DECISION_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.cohort_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_COHORT_SOURCE_INVERSE: UnitId =
    UnitId::new("propagation_chain.cohort_source_inverse");
pub(crate) const PROPAGATION_CHAIN_COMPOSED_FORWARD_SOURCE: UnitId =
    UnitId::new("propagation_chain.composed_forward_source");
pub(crate) const PROPAGATION_CHAIN_COMPOSED_SOURCE_INVERSE: UnitId =
    UnitId::new("propagation_chain.composed_source_inverse");
pub(crate) const PROPAGATION_CHAIN_COMPOSITION_MULTI_SOURCE: UnitId =
    UnitId::new("propagation_chain.composition_multi_source");
pub(crate) const PROPAGATION_CHAIN_COMPOSITION_VERIFIERS: UnitId =
    UnitId::new("propagation_chain.composition_verifiers");
pub(crate) const PROPAGATION_CHAIN_CONFORMAL_ADAPTIVE_INTERVAL: UnitId =
    UnitId::new("propagation_chain.conformal_adaptive_interval");
pub(crate) const PROPAGATION_CHAIN_CONFORMAL_ROLLING_INTERVAL: UnitId =
    UnitId::new("propagation_chain.conformal_rolling_interval");
pub(crate) const PROPAGATION_CHAIN_CONFORMAL_SPLIT_INTERVAL: UnitId =
    UnitId::new("propagation_chain.conformal_split_interval");
pub(crate) const PROPAGATION_CHAIN_CONFORMAL_WEIGHTED_INTERVAL: UnitId =
    UnitId::new("propagation_chain.conformal_weighted_interval");
pub(crate) const PROPAGATION_CHAIN_CONFORMALIZED_QUANTILE_INTERVAL: UnitId =
    UnitId::new("propagation_chain.conformalized_quantile_interval");
pub(crate) const PROPAGATION_CHAIN_CONTRACT_ATTACHED_DECISION: UnitId =
    UnitId::new("propagation_chain.contract_attached_decision");
pub(crate) const PROPAGATION_CHAIN_CONTRACT_LAW_DECISION: UnitId =
    UnitId::new("propagation_chain.contract_law_decision");
pub(crate) const PROPAGATION_CHAIN_COUNTERFACTUAL_TRANSPORT_DECISION_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.counterfactual_transport_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_CYCLIC_EVIDENCE_JOINT_LAW: UnitId =
    UnitId::new("propagation_chain.cyclic_evidence_joint_law");
pub(crate) const PROPAGATION_CHAIN_CYCLIC_POSTERIOR_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.cyclic_posterior_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_CYCLIC_POSTERIOR_NODE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.cyclic_posterior_node_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_CYCLIC_TARGET_FEEDBACK_NODE_DECISION_BUNDLE_RECOMPUTATION:
    UnitId =
    UnitId::new("propagation_chain.cyclic_target_feedback_node_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_DECISION_DRAWS_RANKING: UnitId =
    UnitId::new("propagation_chain.decision_draws_ranking");
pub(crate) const PROPAGATION_CHAIN_DECISION_FUNCTIONAL_VALUE: UnitId =
    UnitId::new("propagation_chain.decision_functional_value");
pub(crate) const PROPAGATION_CHAIN_DECISION_FUNCTIONALS_BAYESIAN: UnitId =
    UnitId::new("propagation_chain.decision_functionals_bayesian");
pub(crate) const PROPAGATION_CHAIN_DECISION_RELIABILITY_ASSESSMENT: UnitId =
    UnitId::new("propagation_chain.decision_reliability_assessment");
pub(crate) const PROPAGATION_CHAIN_DECISION_RELIABILITY_DERIVATION: UnitId =
    UnitId::new("propagation_chain.decision_reliability_derivation");
pub(crate) const PROPAGATION_CHAIN_DECISION_RELIABILITY_OPTIMALITY_CONFIDENCE_SET: UnitId =
    UnitId::new("propagation_chain.decision_reliability_optimality_confidence_set");
pub(crate) const PROPAGATION_CHAIN_DECISION_RELIABILITY_RANKING_PROBABILITY_INTERVAL: UnitId =
    UnitId::new("propagation_chain.decision_reliability_ranking_probability_interval");
pub(crate) const PROPAGATION_CHAIN_DECISION_RELIABILITY_SELECTION_CORRECTED_INTERVAL: UnitId =
    UnitId::new("propagation_chain.decision_reliability_selection_corrected_interval");
pub(crate) const PROPAGATION_CHAIN_DECISION_ROBUST_VERDICTS: UnitId =
    UnitId::new("propagation_chain.decision_robust_verdicts");
pub(crate) const PROPAGATION_CHAIN_DECISION_SCENARIO_CLAIMS: UnitId =
    UnitId::new("propagation_chain.decision_scenario_claims");
pub(crate) const PROPAGATION_CHAIN_DECISION_STRUCTURAL_POLICY: UnitId =
    UnitId::new("propagation_chain.decision_structural_policy");
pub(crate) const PROPAGATION_CHAIN_DECLARED_LAW_AGGREGATE: UnitId =
    UnitId::new("propagation_chain.declared_law_aggregate");
pub(crate) const PROPAGATION_CHAIN_DECLARED_LAW_ATTRIBUTION: UnitId =
    UnitId::new("propagation_chain.declared_law_attribution");
pub(crate) const PROPAGATION_CHAIN_DECLARED_LAW_DECISION: UnitId =
    UnitId::new("propagation_chain.declared_law_decision");
pub(crate) const PROPAGATION_CHAIN_DECLARED_LAW_MODEL_INTERVAL: UnitId =
    UnitId::new("propagation_chain.declared_law_model_interval");
pub(crate) const PROPAGATION_CHAIN_DECLARED_LAW_STACKING: UnitId =
    UnitId::new("propagation_chain.declared_law_stacking");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_DEPENDENCE_RANGE: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_dependence_range");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_EQUAL_STUDY_GAUSSIAN: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_equal_study_gaussian");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_HIERARCHICAL_BORROWING: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_hierarchical_borrowing");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_POOLED_INTERVAL: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_pooled_interval");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_RANDOM_EFFECTS: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_random_effects");
pub(crate) const PROPAGATION_CHAIN_EVIDENCE_LEDGER_STATISTICAL_POOLING: UnitId =
    UnitId::new("propagation_chain.evidence_ledger_statistical_pooling");
pub(crate) const PROPAGATION_CHAIN_EVSI_ATTACHED_DECISION: UnitId =
    UnitId::new("propagation_chain.evsi_attached_decision");
pub(crate) const PROPAGATION_CHAIN_EXTERNAL_LATENT_POSTERIOR_MEASUREMENT: UnitId =
    UnitId::new("propagation_chain.external_latent_posterior_measurement");
pub(crate) const PROPAGATION_CHAIN_FINITE_ACTION_DECISION: UnitId =
    UnitId::new("propagation_chain.finite_action_decision");
pub(crate) const PROPAGATION_CHAIN_FINITE_ACTION_INVERSE: UnitId =
    UnitId::new("propagation_chain.finite_action_inverse");
pub(crate) const PROPAGATION_CHAIN_FINITE_ACTION_INVERSE_BAYESIAN: UnitId =
    UnitId::new("propagation_chain.finite_action_inverse_bayesian");
pub(crate) const PROPAGATION_CHAIN_FLAGSHIP_MIXED: UnitId =
    UnitId::new("propagation_chain.flagship_mixed");
pub(crate) const PROPAGATION_CHAIN_FLAGSHIP_PERIOD_UPDATE: UnitId =
    UnitId::new("propagation_chain.flagship_period_update");
pub(crate) const PROPAGATION_CHAIN_FLAGSHIP_PRIOR_UPDATE: UnitId =
    UnitId::new("propagation_chain.flagship_prior_update");
pub(crate) const PROPAGATION_CHAIN_FLAGSHIP_UTILITY_UPDATE: UnitId =
    UnitId::new("propagation_chain.flagship_utility_update");
pub(crate) const PROPAGATION_CHAIN_FUNCTIONAL_INVERSE_BAYESIAN: UnitId =
    UnitId::new("propagation_chain.functional_inverse_bayesian");
pub(crate) const PROPAGATION_CHAIN_GRAPH_IMPUTATION_PREDICTIVE_NODE_DECISION_BUNDLE_RECOMPUTATION:
    UnitId =
    UnitId::new("propagation_chain.graph_imputation_predictive_node_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_GRAPH_IMPUTATION_TRANSPORT_NODE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.graph_imputation_transport_node_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_HORIZON_COMPOSITION_FUNCTIONAL: UnitId =
    UnitId::new("propagation_chain.horizon_composition_functional");
pub(crate) const PROPAGATION_CHAIN_IDENTIFIED_SET_BRIDGE: UnitId =
    UnitId::new("propagation_chain.identified_set_bridge");
pub(crate) const PROPAGATION_CHAIN_IDENTIFIED_SET_DECISION: UnitId =
    UnitId::new("propagation_chain.identified_set_decision");
pub(crate) const PROPAGATION_CHAIN_IID_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.iid_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_INTEGRATED_SCHEDULE_DECISION: UnitId =
    UnitId::new("propagation_chain.integrated_schedule_decision");
pub(crate) const PROPAGATION_CHAIN_INTERVENTIONAL_PROBABILITY_ABOVE: UnitId =
    UnitId::new("propagation_chain.interventional_probability_above");
pub(crate) const PROPAGATION_CHAIN_INVERSE_QUERY_DECISION: UnitId =
    UnitId::new("propagation_chain.inverse_query_decision");
pub(crate) const PROPAGATION_CHAIN_JOINT_BAYESIAN_RECALCULATION: UnitId =
    UnitId::new("propagation_chain.joint_bayesian_recalculation");
pub(crate) const PROPAGATION_CHAIN_JOINT_COMPONENT_POSTERIOR_DECISION: UnitId =
    UnitId::new("propagation_chain.joint_component_posterior_decision");
pub(crate) const PROPAGATION_CHAIN_JOINT_DISTRIBUTION_MOMENTS: UnitId =
    UnitId::new("propagation_chain.joint_distribution_moments");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_ALIGNED_FUNCTIONAL: UnitId =
    UnitId::new("propagation_chain.joint_law_aligned_functional");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_COMPOSED_INTERVAL: UnitId =
    UnitId::new("propagation_chain.joint_law_composed_interval");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_COMPOSED_INTERVAL_CHECK: UnitId =
    UnitId::new("propagation_chain.joint_law_composed_interval_check");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_DEPENDENCE_ENVELOPE: UnitId =
    UnitId::new("propagation_chain.joint_law_dependence_envelope");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_EXCEEDANCE: UnitId =
    UnitId::new("propagation_chain.joint_law_exceedance");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_FUNCTIONAL_SPREAD: UnitId =
    UnitId::new("propagation_chain.joint_law_functional_spread");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_LINEAR_MOMENTS: UnitId =
    UnitId::new("propagation_chain.joint_law_linear_moments");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_LINEAR_SPREAD: UnitId =
    UnitId::new("propagation_chain.joint_law_linear_spread");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_MIXTURE: UnitId =
    UnitId::new("propagation_chain.joint_law_mixture");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_ROW_PAIRING: UnitId =
    UnitId::new("propagation_chain.joint_law_row_pairing");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_TRANSPORTED: UnitId =
    UnitId::new("propagation_chain.joint_law_transported");
pub(crate) const PROPAGATION_CHAIN_JOINT_LAW_TRANSPORTED_SPREAD: UnitId =
    UnitId::new("propagation_chain.joint_law_transported_spread");
pub(crate) const PROPAGATION_CHAIN_JOINT_OUTCOME_BRIDGE: UnitId =
    UnitId::new("propagation_chain.joint_outcome_bridge");
pub(crate) const PROPAGATION_CHAIN_JOINT_SCENARIO_ATTACHED_DECISION: UnitId =
    UnitId::new("propagation_chain.joint_scenario_attached_decision");
pub(crate) const PROPAGATION_CHAIN_JOINT_TRANSPORT_EFFECT_NODE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.joint_transport_effect_node_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_JOINT_TRANSPORT_PREDICTIVE_NODE_DECISION_BUNDLE_RECOMPUTATION:
    UnitId =
    UnitId::new("propagation_chain.joint_transport_predictive_node_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_LAW_RECONCILIATION: UnitId =
    UnitId::new("propagation_chain.law_reconciliation");
pub(crate) const PROPAGATION_CHAIN_LEDGER_POOLED_DECISION_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.ledger_pooled_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_LOADED_JOINT_MOMENTS: UnitId =
    UnitId::new("propagation_chain.loaded_joint_moments");
pub(crate) const PROPAGATION_CHAIN_LONGITUDINAL_JOINT_SENSITIVITY: UnitId =
    UnitId::new("propagation_chain.longitudinal_joint_sensitivity");
pub(crate) const PROPAGATION_CHAIN_MAPPED_POSTERIOR_TRANSFER: UnitId =
    UnitId::new("propagation_chain.mapped_posterior_transfer");
pub(crate) const PROPAGATION_CHAIN_MEASURED_EXPOSURE_IMPUTATION: UnitId =
    UnitId::new("propagation_chain.measured_exposure_imputation");
pub(crate) const PROPAGATION_CHAIN_MEASURED_EXPOSURE_POOLING: UnitId =
    UnitId::new("propagation_chain.measured_exposure_pooling");
pub(crate) const PROPAGATION_CHAIN_MECHANISM_DISCREPANCY_DIAGNOSTIC: UnitId =
    UnitId::new("propagation_chain.mechanism_discrepancy_diagnostic");
pub(crate) const PROPAGATION_CHAIN_MOVING_BLOCK_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.moving_block_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_NATIVE_RESPONSE_CLAIM_SOURCE: UnitId =
    UnitId::new("propagation_chain.native_response_claim_source");
pub(crate) const PROPAGATION_CHAIN_OBSERVATIONAL_SCENARIO_INVERSE: UnitId =
    UnitId::new("propagation_chain.observational_scenario_inverse");
pub(crate) const PROPAGATION_CHAIN_PANEL_BLOCK_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.panel_block_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_POSTERIOR_AFFINE_BRIDGE: UnitId =
    UnitId::new("propagation_chain.posterior_affine_bridge");
pub(crate) const PROPAGATION_CHAIN_POSTERIOR_DECISION_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.posterior_decision_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_POSTERIOR_INTERVAL_ALIGNED_DRAWS: UnitId =
    UnitId::new("propagation_chain.posterior_interval_aligned_draws");
pub(crate) const PROPAGATION_CHAIN_POSTERIOR_INTERVAL_MEANING: UnitId =
    UnitId::new("propagation_chain.posterior_interval_meaning");
pub(crate) const PROPAGATION_CHAIN_PREFERENCE_ATTACHED_DECISION: UnitId =
    UnitId::new("propagation_chain.preference_attached_decision");
pub(crate) const PROPAGATION_CHAIN_PROBABILISTIC_CATEGORICAL_MEASUREMENT: UnitId =
    UnitId::new("propagation_chain.probabilistic_categorical_measurement");
pub(crate) const PROPAGATION_CHAIN_PROPAGATION_CHAIN: UnitId =
    UnitId::new("propagation_chain.propagation_chain");
pub(crate) const PROPAGATION_CHAIN_PROVIDER_CALLBACK_CONSUMERS: UnitId =
    UnitId::new("propagation_chain.provider_callback_consumers");
pub(crate) const PROPAGATION_CHAIN_PROVIDER_CALLBACK_LAW_POSTERIOR_PROTOCOL: UnitId =
    UnitId::new("propagation_chain.provider_callback_law_posterior_protocol");
pub(crate) const PROPAGATION_CHAIN_PROVIDER_CALLBACK_PORTABLE_RESULT: UnitId =
    UnitId::new("propagation_chain.provider_callback_portable_result");
pub(crate) const PROPAGATION_CHAIN_PROVIDER_CALLBACK_REPLAY_POLICY: UnitId =
    UnitId::new("propagation_chain.provider_callback_replay_policy");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_ADJUSTED: UnitId =
    UnitId::new("propagation_chain.recalculation_adjusted");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_BAYESIAN: UnitId =
    UnitId::new("propagation_chain.recalculation_bayesian");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_COMPOSITE: UnitId =
    UnitId::new("propagation_chain.recalculation_composite");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_DESIGN_SPECIFIC: UnitId =
    UnitId::new("propagation_chain.recalculation_design_specific");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_DOUBLY_ROBUST: UnitId =
    UnitId::new("propagation_chain.recalculation_doubly_robust");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_FROZEN_SCORES: UnitId =
    UnitId::new("propagation_chain.recalculation_frozen_scores");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_FROZEN_SCORES_ARTIFACT: UnitId =
    UnitId::new("propagation_chain.recalculation_frozen_scores_artifact");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_HIERARCHICAL_UPDATE: UnitId =
    UnitId::new("propagation_chain.recalculation_hierarchical_update");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_REWEIGHTED_UPDATE: UnitId =
    UnitId::new("propagation_chain.recalculation_reweighted_update");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_SELECTIVE: UnitId =
    UnitId::new("propagation_chain.recalculation_selective");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_STATIC_RESPONSE: UnitId =
    UnitId::new("propagation_chain.recalculation_static_response");
pub(crate) const PROPAGATION_CHAIN_RECALCULATION_TEMPORAL: UnitId =
    UnitId::new("propagation_chain.recalculation_temporal");
pub(crate) const PROPAGATION_CHAIN_REPEATED_MEASUREMENT_ERROR: UnitId =
    UnitId::new("propagation_chain.repeated_measurement_error");
pub(crate) const PROPAGATION_CHAIN_RETAINED_E_VALUE_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_e_value_range");
pub(crate) const PROPAGATION_CHAIN_RETAINED_MEDIATION_COMPONENT_BIAS_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_mediation_component_bias_range");
pub(crate) const PROPAGATION_CHAIN_RETAINED_MEDIATION_COMPONENT_E_VALUE_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_mediation_component_e_value_range");
pub(crate) const PROPAGATION_CHAIN_RETAINED_MEDIATION_CORRELATION_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_mediation_correlation_range");
pub(crate) const PROPAGATION_CHAIN_RETAINED_MEDIATION_PATH_BIAS_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_mediation_path_bias_range");
pub(crate) const PROPAGATION_CHAIN_RETAINED_OMITTED_VARIABLE_BIAS_RANGE: UnitId =
    UnitId::new("propagation_chain.retained_omitted_variable_bias_range");
pub(crate) const PROPAGATION_CHAIN_ROLLOUT_STATE_CONSUMPTION: UnitId =
    UnitId::new("propagation_chain.rollout_state_consumption");
pub(crate) const PROPAGATION_CHAIN_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_SAMPLING_DISTRIBUTION_BRIDGE: UnitId =
    UnitId::new("propagation_chain.sampling_distribution_bridge");
pub(crate) const PROPAGATION_CHAIN_SCIENTIFIC_BRIDGE_CLAIM: UnitId =
    UnitId::new("propagation_chain.scientific_bridge_claim");
pub(crate) const PROPAGATION_CHAIN_SCIENTIFIC_BRIDGE_INTERVAL: UnitId =
    UnitId::new("propagation_chain.scientific_bridge_interval");
pub(crate) const PROPAGATION_CHAIN_SENSITIVITY_DECISION: UnitId =
    UnitId::new("propagation_chain.sensitivity_decision");
pub(crate) const PROPAGATION_CHAIN_SEQUENTIAL_POLICY_RELIABILITY_NODE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.sequential_policy_reliability_node_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_SOURCE_EVIDENCE_RESOLUTION: UnitId =
    UnitId::new("propagation_chain.source_evidence_resolution");
pub(crate) const PROPAGATION_CHAIN_STRATIFIED_CLUSTER_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.stratified_cluster_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_STRATIFIED_MOVING_BLOCK_SAMPLING_ASSUMPTION_UNION: UnitId =
    UnitId::new("propagation_chain.stratified_moving_block_sampling_assumption_union");
pub(crate) const PROPAGATION_CHAIN_SUPPLIED_CLAIM_DECISION: UnitId =
    UnitId::new("propagation_chain.supplied_claim_decision");
pub(crate) const PROPAGATION_CHAIN_SUPPLIED_ESTIMATE_E_VALUE: UnitId =
    UnitId::new("propagation_chain.supplied_estimate_e_value");
pub(crate) const PROPAGATION_CHAIN_SUPPORTED_INPUT_DECISION: UnitId =
    UnitId::new("propagation_chain.supported_input_decision");
pub(crate) const PROPAGATION_CHAIN_TRADEOFF_CERTIFIED_LAW_DECISION: UnitId =
    UnitId::new("propagation_chain.tradeoff_certified_law_decision");
pub(crate) const PROPAGATION_CHAIN_TRADEOFF_CERTIFIED_STRUCTURAL_DECISION: UnitId =
    UnitId::new("propagation_chain.tradeoff_certified_structural_decision");
pub(crate) const PROPAGATION_CHAIN_TRADEOFF_LAW_DECISION: UnitId =
    UnitId::new("propagation_chain.tradeoff_law_decision");
pub(crate) const PROPAGATION_CHAIN_TRADEOFF_STRUCTURAL_DECISION: UnitId =
    UnitId::new("propagation_chain.tradeoff_structural_decision");
pub(crate) const PROPAGATION_CHAIN_TRANSPORT_ASSUMPTION_RANGE: UnitId =
    UnitId::new("propagation_chain.transport_assumption_range");
pub(crate) const PROPAGATION_CHAIN_TRANSPORTED_SOURCE_DECISION: UnitId =
    UnitId::new("propagation_chain.transported_source_decision");
pub(crate) const PROPAGATION_CHAIN_TRANSPORTED_SOURCE_INVERSE: UnitId =
    UnitId::new("propagation_chain.transported_source_inverse");
pub(crate) const PROPAGATION_CHAIN_TRIAL_BRIDGE_PERCENTILE_INTERVAL: UnitId =
    UnitId::new("propagation_chain.trial_bridge_percentile_interval");
pub(crate) const PROPAGATION_CHAIN_TRIAL_IPW_NODE_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.trial_ipw_node_bundle_recomputation");
pub(crate) const PROPAGATION_CHAIN_TRIAL_IPW_PREDICTIVE_NODE_DECISION_BUNDLE_RECOMPUTATION: UnitId =
    UnitId::new("propagation_chain.trial_ipw_predictive_node_decision_bundle_recomputation");
pub(crate) const STATIC_EFFECT_FINITE_DISCRETE_CONTRAST_ESTIMATE: UnitId =
    UnitId::new("static_effect.finite_discrete_contrast_estimate");
pub(crate) const STATIC_EFFECT_RANK_DROP_ESTIMATE: UnitId =
    UnitId::new("static_effect.rank_drop_estimate");
pub(crate) const STATIC_EFFECT_RESPONSE_GAM_DERIVATIVE: UnitId =
    UnitId::new("static_effect.response_gam_derivative");
pub(crate) const STATIC_EFFECT_TIER_DIAGNOSTICS_READING: UnitId =
    UnitId::new("static_effect.tier_diagnostics_reading");
pub(crate) const STATIC_RESPONSE_JOINT_LINEAR_RESPONSE_WORLDS: UnitId =
    UnitId::new("static_response.joint_linear_response_worlds");
pub(crate) const STRUCTURAL_ADAPTIVE_TRIAL_TRANSPORT: UnitId =
    UnitId::new("structural.adaptive_trial_transport");
pub(crate) const STRUCTURAL_ADMG_CONDITIONAL_BAYESIAN: UnitId =
    UnitId::new("structural.admg_conditional_bayesian");
pub(crate) const STRUCTURAL_ADMG_CONDITIONAL_TRANSPORT: UnitId =
    UnitId::new("structural.admg_conditional_transport");
pub(crate) const STRUCTURAL_AGGREGATE_OBSERVATION: UnitId =
    UnitId::new("structural.aggregate_observation");
pub(crate) const STRUCTURAL_ASSESSED_BRIDGE_POSTERIOR_DECISION: UnitId =
    UnitId::new("structural.assessed_bridge_posterior_decision");
pub(crate) const STRUCTURAL_ASSESSED_BRIDGE_ROBUST_DECISION: UnitId =
    UnitId::new("structural.assessed_bridge_robust_decision");
pub(crate) const STRUCTURAL_ASSESSED_BRIDGE_TRANSPORT_DECISION: UnitId =
    UnitId::new("structural.assessed_bridge_transport_decision");
pub(crate) const STRUCTURAL_BRIDGE_TRANSPORT_DECISION: UnitId =
    UnitId::new("structural.bridge_transport_decision");
pub(crate) const STRUCTURAL_BRIDGE_TRANSPORT_PREMISE_ASSESSMENT: UnitId =
    UnitId::new("structural.bridge_transport_premise_assessment");
pub(crate) const STRUCTURAL_CHAIN_OBSERVATION_RECOVERY: UnitId =
    UnitId::new("structural.chain_observation_recovery");
pub(crate) const STRUCTURAL_COHORT_DECLARED_SHIFT: UnitId =
    UnitId::new("structural.cohort_declared_shift");
pub(crate) const STRUCTURAL_COHORT_MEAN_CONTRAST: UnitId =
    UnitId::new("structural.cohort_mean_contrast");
pub(crate) const STRUCTURAL_COHORT_MEAN_INTERVAL: UnitId =
    UnitId::new("structural.cohort_mean_interval");
pub(crate) const STRUCTURAL_COMPACT_MODEL_REFIT: UnitId =
    UnitId::new("structural.compact_model_refit");
pub(crate) const STRUCTURAL_COUNT_FITTED_INTERVAL: UnitId =
    UnitId::new("structural.count_fitted_interval");
pub(crate) const STRUCTURAL_COUNTERFACTUAL_ID_EVALUATION: UnitId =
    UnitId::new("structural.counterfactual_id_evaluation");
pub(crate) const STRUCTURAL_CPDAG_COMPLETION_ESTIMATE: UnitId =
    UnitId::new("structural.cpdag_completion_estimate");
pub(crate) const STRUCTURAL_CROSS_WORLD_EDGE_CONTRAST: UnitId =
    UnitId::new("structural.cross_world_edge_contrast");
pub(crate) const STRUCTURAL_CROSS_WORLD_FINITE_EXECUTION: UnitId =
    UnitId::new("structural.cross_world_finite_execution");
pub(crate) const STRUCTURAL_CROSS_WORLD_SAMPLED_AND_INTERVAL_READINGS: UnitId =
    UnitId::new("structural.cross_world_sampled_and_interval_readings");
pub(crate) const STRUCTURAL_DECLARED_OBSERVATION: UnitId =
    UnitId::new("structural.declared_observation");
pub(crate) const STRUCTURAL_DECLARED_SCENARIO_COVARIANCE: UnitId =
    UnitId::new("structural.declared_scenario_covariance");
pub(crate) const STRUCTURAL_DEPENDENT_MEASURED_OBSERVATION: UnitId =
    UnitId::new("structural.dependent_measured_observation");
pub(crate) const STRUCTURAL_DIRECT_PAG_IDENTIFICATION: UnitId =
    UnitId::new("structural.direct_pag_identification");
pub(crate) const STRUCTURAL_DISCOVERED_TRANSPORT_ENVELOPE: UnitId =
    UnitId::new("structural.discovered_transport_envelope");
pub(crate) const STRUCTURAL_DISCRETIZED_LINEAR_GAUSSIAN_BRIDGE: UnitId =
    UnitId::new("structural.discretized_linear_gaussian_bridge");
pub(crate) const STRUCTURAL_DISCRETIZED_LINEAR_GAUSSIAN_SCM: UnitId =
    UnitId::new("structural.discretized_linear_gaussian_scm");
pub(crate) const STRUCTURAL_EVENT_PROCESS: UnitId = UnitId::new("structural.event_process");
pub(crate) const STRUCTURAL_EXACT_LAW_TRANSPORT: UnitId =
    UnitId::new("structural.exact_law_transport");
pub(crate) const STRUCTURAL_FINITE_JOINT_OBSERVATION_DECISION: UnitId =
    UnitId::new("structural.finite_joint_observation_decision");
pub(crate) const STRUCTURAL_FITTED_DEPENDENT_MEASURED_OBSERVATION: UnitId =
    UnitId::new("structural.fitted_dependent_measured_observation");
pub(crate) const STRUCTURAL_FITTED_MECHANISM_QUERY: UnitId =
    UnitId::new("structural.fitted_mechanism_query");
pub(crate) const STRUCTURAL_FITTED_MECHANISM_TRANSPORT: UnitId =
    UnitId::new("structural.fitted_mechanism_transport");
pub(crate) const STRUCTURAL_FITTED_MODEL_ATTRIBUTION: UnitId =
    UnitId::new("structural.fitted_model_attribution");
pub(crate) const STRUCTURAL_FITTED_MODEL_SIMULATION: UnitId =
    UnitId::new("structural.fitted_model_simulation");
pub(crate) const STRUCTURAL_GCM_ATTRIBUTE_DAG: UnitId = UnitId::new("structural.gcm_attribute_dag");
pub(crate) const STRUCTURAL_GCM_CONTRAST_SET: UnitId = UnitId::new("structural.gcm_contrast_set");
pub(crate) const STRUCTURAL_GCM_MECHANISM_SELECTION: UnitId =
    UnitId::new("structural.gcm_mechanism_selection");
pub(crate) const STRUCTURAL_GCM_SIMULATE_DAG: UnitId = UnitId::new("structural.gcm_simulate_dag");
pub(crate) const STRUCTURAL_GRAPH_FALSIFICATION: UnitId =
    UnitId::new("structural.graph_falsification");
pub(crate) const STRUCTURAL_HAWKES_EXCITATION: UnitId = UnitId::new("structural.hawkes_excitation");
pub(crate) const STRUCTURAL_HAWKES_PARAMETER_BRIDGE: UnitId =
    UnitId::new("structural.hawkes_parameter_bridge");
pub(crate) const STRUCTURAL_INTRINSIC_INFLUENCE_ATTRIBUTION: UnitId =
    UnitId::new("structural.intrinsic_influence_attribution");
pub(crate) const STRUCTURAL_JOINT_BAYESIAN_TRANSPORT: UnitId =
    UnitId::new("structural.joint_bayesian_transport");
pub(crate) const STRUCTURAL_JOINT_MEASURED_OBSERVATION: UnitId =
    UnitId::new("structural.joint_measured_observation");
pub(crate) const STRUCTURAL_JOINT_PARTICIPANT_INFERENCE_DECISION: UnitId =
    UnitId::new("structural.joint_participant_inference_decision");
pub(crate) const STRUCTURAL_JOINT_TRANSPORT_EFFECT_DECISION: UnitId =
    UnitId::new("structural.joint_transport_effect_decision");
pub(crate) const STRUCTURAL_JOINT_TRANSPORT_PREDICTIVE_DECISION: UnitId =
    UnitId::new("structural.joint_transport_predictive_decision");
pub(crate) const STRUCTURAL_JOINT_Z_TRANSPORT_MECHANISM_SENSITIVITY: UnitId =
    UnitId::new("structural.joint_z_transport_mechanism_sensitivity");
pub(crate) const STRUCTURAL_JOINT_Z_TRANSPORT_SENSITIVITY_INTERVAL: UnitId =
    UnitId::new("structural.joint_z_transport_sensitivity_interval");
pub(crate) const STRUCTURAL_LATENT_SOFT_INTERVENTION: UnitId =
    UnitId::new("structural.latent_soft_intervention");
pub(crate) const STRUCTURAL_LEARNED_CONTINUOUS_TRIAL_BAYESIAN: UnitId =
    UnitId::new("structural.learned_continuous_trial_bayesian");
pub(crate) const STRUCTURAL_LEARNED_JOINT_TRANSPORT: UnitId =
    UnitId::new("structural.learned_joint_transport");
pub(crate) const STRUCTURAL_MARKED_EVENT_PROCESS: UnitId =
    UnitId::new("structural.marked_event_process");
pub(crate) const STRUCTURAL_MEASURED_SAMPLED_OBSERVATION_RECOVERY: UnitId =
    UnitId::new("structural.measured_sampled_observation_recovery");
pub(crate) const STRUCTURAL_MEASUREMENT_MODEL_TRANSPORT: UnitId =
    UnitId::new("structural.measurement_model_transport");
pub(crate) const STRUCTURAL_MEASUREMENT_MODEL_TRANSPORT_ESTIMATE: UnitId =
    UnitId::new("structural.measurement_model_transport_estimate");
pub(crate) const STRUCTURAL_MECHANISM_CHANGE_DETECTION: UnitId =
    UnitId::new("structural.mechanism_change_detection");
pub(crate) const STRUCTURAL_MECHANISM_COMPOSITION_ACYCLIC_JOINT_MODEL: UnitId =
    UnitId::new("structural.mechanism_composition_acyclic_joint_model");
pub(crate) const STRUCTURAL_MECHANISM_JOINT_PARTIAL_POOLING: UnitId =
    UnitId::new("structural.mechanism_joint_partial_pooling");
pub(crate) const STRUCTURAL_MECHANISM_PARTIAL_POOLING: UnitId =
    UnitId::new("structural.mechanism_partial_pooling");
pub(crate) const STRUCTURAL_MECHANISM_REVISION_DISCOVERY_PROPOSALS: UnitId =
    UnitId::new("structural.mechanism_revision_discovery_proposals");
pub(crate) const STRUCTURAL_MECHANISM_REVISION_INTERVENTIONAL_STACKING: UnitId =
    UnitId::new("structural.mechanism_revision_interventional_stacking");
pub(crate) const STRUCTURAL_MECHANISM_REVISION_STACKED_COMPOSITION: UnitId =
    UnitId::new("structural.mechanism_revision_stacked_composition");
pub(crate) const STRUCTURAL_MIXED_SOURCE_POINT: UnitId =
    UnitId::new("structural.mixed_source_point");
pub(crate) const STRUCTURAL_MULTI_SOURCE_LIMITED_EXPERIMENT_BAYESIAN: UnitId =
    UnitId::new("structural.multi_source_limited_experiment_bayesian");
pub(crate) const STRUCTURAL_NATIVE_COHORT_FIT: UnitId = UnitId::new("structural.native_cohort_fit");
pub(crate) const STRUCTURAL_NESTED_MARKOV_FISHER_INTERVAL: UnitId =
    UnitId::new("structural.nested_markov_fisher_interval");
pub(crate) const STRUCTURAL_NESTED_MARKOV_POSTERIOR: UnitId =
    UnitId::new("structural.nested_markov_posterior");
pub(crate) const STRUCTURAL_NONLINEAR_MEDIATION_BAYESIAN: UnitId =
    UnitId::new("structural.nonlinear_mediation_bayesian");
pub(crate) const STRUCTURAL_NONLINEAR_MEDIATION_ESTIMATE: UnitId =
    UnitId::new("structural.nonlinear_mediation_estimate");
pub(crate) const STRUCTURAL_OBSERVATION_EVIDENCE_REQUIREMENT: UnitId =
    UnitId::new("structural.observation_evidence_requirement");
pub(crate) const STRUCTURAL_OBSERVATION_POSTERIOR_UPDATE: UnitId =
    UnitId::new("structural.observation_posterior_update");
pub(crate) const STRUCTURAL_POOLED_DIFFERENTIAL_TRANSPORT: UnitId =
    UnitId::new("structural.pooled_differential_transport");
pub(crate) const STRUCTURAL_PROVIDER_COMPOSITION: UnitId =
    UnitId::new("structural.provider_composition");
pub(crate) const STRUCTURAL_PROVIDER_COMPOSITION_INTERVAL: UnitId =
    UnitId::new("structural.provider_composition_interval");
pub(crate) const STRUCTURAL_PROVIDER_LAW_VERIFICATION: UnitId =
    UnitId::new("structural.provider_law_verification");
pub(crate) const STRUCTURAL_ROOT_CAUSE_RANKING: UnitId =
    UnitId::new("structural.root_cause_ranking");
pub(crate) const STRUCTURAL_SAMPLE_SPLIT_EFFECT: UnitId =
    UnitId::new("structural.sample_split_effect");
pub(crate) const STRUCTURAL_SAMPLE_SPLIT_PARENT_SET_EFFECT: UnitId =
    UnitId::new("structural.sample_split_parent_set_effect");
pub(crate) const STRUCTURAL_SAMPLED_COUNTERFACTUAL_TRANSPORT: UnitId =
    UnitId::new("structural.sampled_counterfactual_transport");
pub(crate) const STRUCTURAL_SAMPLED_COUNTERFACTUAL_TRANSPORT_INTERVAL: UnitId =
    UnitId::new("structural.sampled_counterfactual_transport_interval");
pub(crate) const STRUCTURAL_SAMPLED_OBSERVATION_RECOVERY: UnitId =
    UnitId::new("structural.sampled_observation_recovery");
pub(crate) const STRUCTURAL_SCENARIO_ENVELOPE_ESTIMATE: UnitId =
    UnitId::new("structural.scenario_envelope_estimate");
pub(crate) const STRUCTURAL_SCENARIO_INVARIANCE_REPORT: UnitId =
    UnitId::new("structural.scenario_invariance_report");
pub(crate) const STRUCTURAL_SEQUENTIAL_POLICY_EVALUATION: UnitId =
    UnitId::new("structural.sequential_policy_evaluation");
pub(crate) const STRUCTURAL_SHARED_SCENARIO_COVARIANCE: UnitId =
    UnitId::new("structural.shared_scenario_covariance");
pub(crate) const STRUCTURAL_SHARED_SCENARIO_COVARIANCE_BAYESIAN: UnitId =
    UnitId::new("structural.shared_scenario_covariance_bayesian");
pub(crate) const STRUCTURAL_SMOOTHED_DOSE_RESPONSE_BAYESIAN: UnitId =
    UnitId::new("structural.smoothed_dose_response_bayesian");
pub(crate) const STRUCTURAL_STATISTICAL_EMPIRICAL_SUPPORT_POSTERIOR: UnitId =
    UnitId::new("structural.statistical_empirical_support_posterior");
pub(crate) const STRUCTURAL_STATISTICAL_LEARNED_CATEGORICAL: UnitId =
    UnitId::new("structural.statistical_learned_categorical");
pub(crate) const STRUCTURAL_STATISTICAL_PLUGIN: UnitId =
    UnitId::new("structural.statistical_plugin");
pub(crate) const STRUCTURAL_STATISTICAL_STATE_SPACE_POSTERIOR: UnitId =
    UnitId::new("structural.statistical_state_space_posterior");
pub(crate) const STRUCTURAL_SURROGATE_BRIDGE: UnitId = UnitId::new("structural.surrogate_bridge");
pub(crate) const STRUCTURAL_SYNTHESIS_BORROWING: UnitId =
    UnitId::new("structural.synthesis_borrowing");
pub(crate) const STRUCTURAL_SYNTHESIS_POOLING: UnitId = UnitId::new("structural.synthesis_pooling");
pub(crate) const STRUCTURAL_SYNTHESIS_TRANSPORTED_PRIOR: UnitId =
    UnitId::new("structural.synthesis_transported_prior");
pub(crate) const STRUCTURAL_TEMPORAL_POLICY_EVALUATION: UnitId =
    UnitId::new("structural.temporal_policy_evaluation");
pub(crate) const STRUCTURAL_TRANSPORT_RESPONSE_GRID: UnitId =
    UnitId::new("structural.transport_response_grid");
pub(crate) const STRUCTURAL_TRANSPORT_SCENARIO_SET: UnitId =
    UnitId::new("structural.transport_scenario_set");
pub(crate) const STRUCTURAL_TRANSPORTED_COHORT_EFFECT: UnitId =
    UnitId::new("structural.transported_cohort_effect");
pub(crate) const STRUCTURAL_TRANSPORTED_PATH_SPECIFIC: UnitId =
    UnitId::new("structural.transported_path_specific");
pub(crate) const STRUCTURAL_TRANSPORTED_POLICY_EVALUATION: UnitId =
    UnitId::new("structural.transported_policy_evaluation");
pub(crate) const STRUCTURAL_TRIAL_IPW_PREDICTIVE_DECISION: UnitId =
    UnitId::new("structural.trial_ipw_predictive_decision");
pub(crate) const STRUCTURAL_TRIAL_IPW_TRANSPORT_DECISION: UnitId =
    UnitId::new("structural.trial_ipw_transport_decision");
pub(crate) const STRUCTURAL_TWO_STEP_TEMPORAL_BAYESIAN: UnitId =
    UnitId::new("structural.two_step_temporal_bayesian");
pub(crate) const STRUCTURAL_TWO_STEP_TEMPORAL_ESTIMATE: UnitId =
    UnitId::new("structural.two_step_temporal_estimate");
pub(crate) const STRUCTURAL_TYPED_MECHANISM_FIT: UnitId =
    UnitId::new("structural.typed_mechanism_fit");
pub(crate) const STRUCTURAL_TYPED_MECHANISM_REFIT: UnitId =
    UnitId::new("structural.typed_mechanism_refit");
pub(crate) const STRUCTURAL_TYPED_MECHANISM_TRANSPORT: UnitId =
    UnitId::new("structural.typed_mechanism_transport");
pub(crate) const STRUCTURAL_TYPED_TRANSPORT_CONTRAST: UnitId =
    UnitId::new("structural.typed_transport_contrast");
pub(crate) const STRUCTURAL_TYPED_TRANSPORT_INTERVAL: UnitId =
    UnitId::new("structural.typed_transport_interval");
pub(crate) const STRUCTURAL_TYPED_TRANSPORT_UNCERTAINTY: UnitId =
    UnitId::new("structural.typed_transport_uncertainty");
pub(crate) const STRUCTURAL_UNIT_CHANGE_ATTRIBUTION: UnitId =
    UnitId::new("structural.unit_change_attribution");
pub(crate) const STRUCTURAL_Z_TRANSPORT_FACTORIZED_COMPONENTS: UnitId =
    UnitId::new("structural.z_transport_factorized_components");
pub(crate) const STRUCTURAL_Z_TRANSPORT_INDEPENDENT_COMPONENTS: UnitId =
    UnitId::new("structural.z_transport_independent_components");
pub(crate) const STRUCTURAL_Z_TRANSPORT_MECHANISM_SENSITIVITY: UnitId =
    UnitId::new("structural.z_transport_mechanism_sensitivity");
pub(crate) const TEMPORAL_CONTINUOUS_CHAIN_TRANSPORT: UnitId =
    UnitId::new("temporal.continuous_chain_transport");
pub(crate) const TEMPORAL_CROSS_WORLD_FINITE_SCM_RESUME: UnitId =
    UnitId::new("temporal.cross_world_finite_scm_resume");
pub(crate) const TEMPORAL_CROSS_WORLD_WHOLE_PATH_SPREAD: UnitId =
    UnitId::new("temporal.cross_world_whole_path_spread");
pub(crate) const TEMPORAL_DISCOVERED_TEMPORAL_CLASS_ENVELOPE: UnitId =
    UnitId::new("temporal.discovered_temporal_class_envelope");
pub(crate) const TEMPORAL_DISCOVERED_TEMPORAL_TRANSPORT_ESTIMATE: UnitId =
    UnitId::new("temporal.discovered_temporal_transport_estimate");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY_BAYESIAN: UnitId =
    UnitId::new("temporal.effect_constancy_bayesian");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY_CONSUMERS: UnitId =
    UnitId::new("temporal.effect_constancy_consumers");
pub(crate) const TEMPORAL_EFFECT_CONSTANCY_TEST: UnitId =
    UnitId::new("temporal.effect_constancy_test");
pub(crate) const TEMPORAL_EVENT_COUNT_INTERVAL: UnitId =
    UnitId::new("temporal.event_count_interval");
pub(crate) const TEMPORAL_GENERAL_TEMPORAL_COUNTERFACTUAL: UnitId =
    UnitId::new("temporal.general_temporal_counterfactual");
pub(crate) const TEMPORAL_NEW_PERIOD_REFRESH_BAYESIAN: UnitId =
    UnitId::new("temporal.new_period_refresh_bayesian");
pub(crate) const TEMPORAL_NOWCAST: UnitId = UnitId::new("temporal.nowcast");
pub(crate) const TEMPORAL_SAMPLED_TEMPORAL_PATH_TRANSPORT: UnitId =
    UnitId::new("temporal.sampled_temporal_path_transport");
pub(crate) const TEMPORAL_SYNTHETIC_CONTROL_POINT: UnitId =
    UnitId::new("temporal.synthetic_control_point");
pub(crate) const TEMPORAL_TEMPORAL_DEPENDENT_INTERVAL: UnitId =
    UnitId::new("temporal.temporal_dependent_interval");
pub(crate) const TEMPORAL_TEMPORAL_FIXED_POPULATION: UnitId =
    UnitId::new("temporal.temporal_fixed_population");
pub(crate) const TEMPORAL_TEMPORAL_PATH_TRANSPORT: UnitId =
    UnitId::new("temporal.temporal_path_transport");
pub(crate) const TEMPORAL_TEMPORAL_SELECTIVE_EXECUTION: UnitId =
    UnitId::new("temporal.temporal_selective_execution");
pub(crate) const TEMPORAL_TEMPORAL_UNCERTAIN_INITIAL_STATE: UnitId =
    UnitId::new("temporal.temporal_uncertain_initial_state");
pub(crate) const TEMPORAL_UNCERTAIN_INITIAL_STATE_BAYESIAN: UnitId =
    UnitId::new("temporal.uncertain_initial_state_bayesian");

/// The unit whose support status gates the compiled route `route`, by its
/// `PlanRoute::as_str` name.
#[must_use]
pub(crate) fn unit_of(route: &str) -> Option<UnitId> {
    crate::analysis::lowering::capability_route_units()
        .find(|(name, _)| *name == route)
        .map(|(_, unit)| UnitId::new(unit))
}
