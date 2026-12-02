//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "learned_joint_measurement_engineering.rs"]
mod learned_joint_measurement_engineering;
#[path = "learned_joint_transport_engineering.rs"]
mod learned_joint_transport_engineering;
#[path = "learned_joint_transport_reference.rs"]
mod learned_joint_transport_reference;
#[path = "linear_adjustment_reference.rs"]
mod linear_adjustment_reference;
#[path = "local_polynomial_ratio_measurement_engineering.rs"]
mod local_polynomial_ratio_measurement_engineering;
#[path = "local_ratio_row_weights.rs"]
mod local_ratio_row_weights;
#[path = "marginal_structural_model_reference.rs"]
mod marginal_structural_model_reference;
#[path = "marginal_structural_model_reference_engineering.rs"]
mod marginal_structural_model_reference_engineering;
#[path = "matched_case_control_engineering.rs"]
mod matched_case_control_engineering;
#[path = "matching_construction_identity.rs"]
mod matching_construction_identity;
#[path = "matching_ties.rs"]
mod matching_ties;
#[path = "measurement_exposure_reference.rs"]
mod measurement_exposure_reference;
#[path = "measurement_models_engineering.rs"]
mod measurement_models_engineering;
#[path = "mechanism_discrepancy_engineering.rs"]
mod mechanism_discrepancy_engineering;
#[path = "mechanism_discrepancy_measurement_engineering.rs"]
mod mechanism_discrepancy_measurement_engineering;
#[path = "mechanism_discrepancy_reference.rs"]
mod mechanism_discrepancy_reference;
#[path = "mechanism_ridge_exact_engineering.rs"]
mod mechanism_ridge_exact_engineering;
#[path = "multiple_imputation_dynamics.rs"]
mod multiple_imputation_dynamics;
#[path = "multiple_imputation_engineering.rs"]
mod multiple_imputation_engineering;
#[path = "multiple_imputation_vector.rs"]
mod multiple_imputation_vector;
#[path = "mz_transport_execution_engineering.rs"]
mod mz_transport_execution_engineering;
#[path = "mz_transport_interval_construction.rs"]
mod mz_transport_interval_construction;
#[path = "nested_markov_binary.rs"]
mod nested_markov_binary;
#[path = "nested_markov_fisher_reference.rs"]
mod nested_markov_fisher_reference;
#[path = "nested_markov_uncertainty_engineering.rs"]
mod nested_markov_uncertainty_engineering;
#[path = "neyman_randomization_enumeration.rs"]
mod neyman_randomization_enumeration;
#[path = "neyman_randomization_enumeration_engineering.rs"]
mod neyman_randomization_enumeration_engineering;
#[path = "nonlinear_mediation.rs"]
mod nonlinear_mediation;
#[path = "nonlinear_mediation_reference.rs"]
mod nonlinear_mediation_reference;
#[path = "observation_recovery_execution_engineering.rs"]
mod observation_recovery_execution_engineering;
#[path = "observational_policy_value.rs"]
mod observational_policy_value;
#[path = "observational_survival_effects.rs"]
mod observational_survival_effects;
#[path = "ordered_response_recovery_chain_truth_engineering.rs"]
mod ordered_response_recovery_chain_truth_engineering;
#[path = "overlap_reference.rs"]
mod overlap_reference;
#[path = "penalized_aipw_engineering.rs"]
mod penalized_aipw_engineering;
#[path = "policy_value_posterior_reference.rs"]
mod policy_value_posterior_reference;
#[path = "policy_value_reference.rs"]
mod policy_value_reference;
#[path = "policy_value_reference_engineering.rs"]
mod policy_value_reference_engineering;
#[path = "population_aipw.rs"]
mod population_aipw;
#[path = "posterior_mean_linear.rs"]
mod posterior_mean_linear;
#[path = "posterior_mean_reference.rs"]
mod posterior_mean_reference;
#[path = "product_limit_reference.rs"]
mod product_limit_reference;
#[path = "propensity_matching_reference.rs"]
mod propensity_matching_reference;
#[path = "propensity_posterior_reference.rs"]
mod propensity_posterior_reference;
#[path = "quadratic_dose_reproduction.rs"]
mod quadratic_dose_reproduction;
#[path = "quantile_inversion_reference.rs"]
mod quantile_inversion_reference;
#[path = "quantile_posterior_reference.rs"]
mod quantile_posterior_reference;
#[path = "randomized_design_enumeration.rs"]
mod randomized_design_enumeration;
#[path = "randomized_posterior.rs"]
mod randomized_posterior;
#[path = "randomized_posterior_reference.rs"]
mod randomized_posterior_reference;
#[path = "randomized_quantile_reference_engineering.rs"]
mod randomized_quantile_reference_engineering;
#[path = "randomized_scores_enumeration.rs"]
mod randomized_scores_enumeration;
#[path = "rd_reference.rs"]
mod rd_reference;
#[path = "recovery_chain_observation_reference.rs"]
mod recovery_chain_observation_reference;
#[path = "recovery_held_out_regimes_engineering.rs"]
mod recovery_held_out_regimes_engineering;
#[path = "recovery_sampled_engineering.rs"]
mod recovery_sampled_engineering;
#[path = "recovery_sampled_observation_reference.rs"]
mod recovery_sampled_observation_reference;
#[path = "recovery_whole_method_measurement_engineering.rs"]
mod recovery_whole_method_measurement_engineering;
#[path = "refusal_fields_existing_sites.rs"]
mod refusal_fields_existing_sites;
#[path = "responder_weighted_reference.rs"]
mod responder_weighted_reference;
#[path = "sampled_count_validation.rs"]
mod sampled_count_validation;
#[path = "sampling_weights_engineering.rs"]
mod sampling_weights_engineering;
#[path = "scenario_covariance_engineering.rs"]
mod scenario_covariance_engineering;
#[path = "scenario_invariance_report.rs"]
mod scenario_invariance_report;
#[path = "score_posterior_interval_known_truth.rs"]
mod score_posterior_interval_known_truth;
#[path = "score_posterior_interval_known_truth_engineering.rs"]
mod score_posterior_interval_known_truth_engineering;
#[path = "sequential_aipw_noisy_reference.rs"]
mod sequential_aipw_noisy_reference;
#[path = "sequential_contrast_reference.rs"]
mod sequential_contrast_reference;
#[path = "shared_scenario_covariance_reference_engineering.rs"]
mod shared_scenario_covariance_reference_engineering;
#[path = "smoothed_dose_declared_reference.rs"]
mod smoothed_dose_declared_reference;
#[path = "staggered_did_reference.rs"]
mod staggered_did_reference;
#[path = "stratification_reference.rs"]
mod stratification_reference;
#[path = "support_coordinate_ess_exact.rs"]
mod support_coordinate_ess_exact;
#[path = "support_coordinate_ess_exact_engineering.rs"]
mod support_coordinate_ess_exact_engineering;
#[path = "survival_posterior_reference.rs"]
mod survival_posterior_reference;
#[path = "switchback_measurement.rs"]
mod switchback_measurement;
#[path = "switchback_posterior.rs"]
mod switchback_posterior;
#[path = "switchback_posterior_reference.rs"]
mod switchback_posterior_reference;
#[path = "temporal_conditional_effect_reference.rs"]
mod temporal_conditional_effect_reference;
#[path = "temporal_dependent_interval_engineering.rs"]
mod temporal_dependent_interval_engineering;
#[path = "temporal_dependent_interval_reference.rs"]
mod temporal_dependent_interval_reference;
#[path = "temporal_design_dose_quantile_known_truth.rs"]
mod temporal_design_dose_quantile_known_truth;
#[path = "temporal_design_excursion_bayesian_bootstrap_reference.rs"]
mod temporal_design_excursion_bayesian_bootstrap_reference;
#[path = "temporal_design_excursion_bayesian_bootstrap_reference_engineering.rs"]
mod temporal_design_excursion_bayesian_bootstrap_reference_engineering;
#[path = "temporal_design_excursion_reference.rs"]
mod temporal_design_excursion_reference;
#[path = "temporal_initial_state_engineering.rs"]
mod temporal_initial_state_engineering;
#[path = "temporal_linear_adjustment_reference.rs"]
mod temporal_linear_adjustment_reference;
#[path = "temporal_linear_predictor_reference.rs"]
mod temporal_linear_predictor_reference;
#[path = "temporal_link_bayesian_reference.rs"]
mod temporal_link_bayesian_reference;
#[path = "temporal_link_reference.rs"]
mod temporal_link_reference;
#[path = "temporal_mediation_reference.rs"]
mod temporal_mediation_reference;
#[path = "temporal_observed_bayes_reference.rs"]
mod temporal_observed_bayes_reference;
#[path = "temporal_propensity_reference.rs"]
mod temporal_propensity_reference;
#[path = "temporal_refresh.rs"]
mod temporal_refresh;
#[path = "temporal_regime_survival_reference.rs"]
mod temporal_regime_survival_reference;
#[path = "temporal_response_gcomp_reference.rs"]
mod temporal_response_gcomp_reference;
#[path = "temporal_sequential_reference.rs"]
mod temporal_sequential_reference;
#[path = "temporal_transport_execution_engineering.rs"]
mod temporal_transport_execution_engineering;
#[path = "transport_design_reference.rs"]
mod transport_design_reference;
#[path = "transport_response_grid_reference.rs"]
mod transport_response_grid_reference;
#[path = "treatment_levels.rs"]
mod treatment_levels;
#[path = "trial_bayesian_bootstrap_reference.rs"]
mod trial_bayesian_bootstrap_reference;
#[path = "two_step_posterior_exact.rs"]
mod two_step_posterior_exact;
#[path = "vector_treatment.rs"]
mod vector_treatment;
#[path = "vector_treatment_reference.rs"]
mod vector_treatment_reference;
#[path = "white_innovation_ljung_box_reference.rs"]
mod white_innovation_ljung_box_reference;
#[path = "z_transport_c_factor_exchange.rs"]
mod z_transport_c_factor_exchange;
#[path = "z_transport_c_factor_exchange_engineering.rs"]
mod z_transport_c_factor_exchange_engineering;
#[path = "z_transport_cited_evidence_engineering.rs"]
mod z_transport_cited_evidence_engineering;
#[path = "z_transport_sequential_exchange.rs"]
mod z_transport_sequential_exchange;
#[path = "z_transport_sequential_exchange_engineering.rs"]
mod z_transport_sequential_exchange_engineering;
