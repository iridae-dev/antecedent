//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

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
#[path = "matched_case_control.rs"]
mod matched_case_control;
#[path = "matched_case_control_engineering.rs"]
mod matched_case_control_engineering;
#[path = "matching_construction_identity.rs"]
mod matching_construction_identity;
#[path = "matching_ties.rs"]
mod matching_ties;
#[path = "measurement_exposure_reference.rs"]
mod measurement_exposure_reference;
#[path = "measurement_models.rs"]
mod measurement_models;
#[path = "measurement_models_engineering.rs"]
mod measurement_models_engineering;
#[path = "mechanism_discrepancy.rs"]
mod mechanism_discrepancy;
#[path = "mechanism_discrepancy_measurement_engineering.rs"]
mod mechanism_discrepancy_measurement_engineering;
#[path = "mechanism_discrepancy_reference.rs"]
mod mechanism_discrepancy_reference;
#[path = "mechanism_ridge_exact.rs"]
mod mechanism_ridge_exact;
#[path = "mechanism_ridge_exact_engineering.rs"]
mod mechanism_ridge_exact_engineering;
#[path = "mediation_posterior_exact.rs"]
mod mediation_posterior_exact;
#[path = "multi_source_posterior_exact.rs"]
mod multi_source_posterior_exact;
#[path = "multiple_imputation_dynamics.rs"]
mod multiple_imputation_dynamics;
#[path = "multiple_imputation_engineering.rs"]
mod multiple_imputation_engineering;
#[path = "multiple_imputation_vector.rs"]
mod multiple_imputation_vector;
#[path = "mz_transport_execution.rs"]
mod mz_transport_execution;
#[path = "mz_transport_interval_construction.rs"]
mod mz_transport_interval_construction;
#[path = "nested_markov_binary.rs"]
mod nested_markov_binary;
#[path = "nested_markov_binary_reference.rs"]
mod nested_markov_binary_reference;
#[path = "nested_markov_fisher_reference.rs"]
mod nested_markov_fisher_reference;
#[path = "nested_markov_uncertainty_engineering.rs"]
mod nested_markov_uncertainty_engineering;
#[path = "neyman_randomization_enumeration.rs"]
mod neyman_randomization_enumeration;
#[path = "nonlinear_mediation.rs"]
mod nonlinear_mediation;
#[path = "nonlinear_mediation_reference.rs"]
mod nonlinear_mediation_reference;
#[path = "observation_recovery_execution.rs"]
mod observation_recovery_execution;
#[path = "observational_policy_reference.rs"]
mod observational_policy_reference;
#[path = "observational_policy_value.rs"]
mod observational_policy_value;
#[path = "observational_survival_effects.rs"]
mod observational_survival_effects;
#[path = "observational_survival_replicated.rs"]
mod observational_survival_replicated;
#[path = "ordered_response_recovery_chain_truth.rs"]
mod ordered_response_recovery_chain_truth;
#[path = "overlap_reference.rs"]
mod overlap_reference;
#[path = "penalized_aipw_engineering.rs"]
mod penalized_aipw_engineering;
#[path = "policy_value_posterior_reference.rs"]
mod policy_value_posterior_reference;
#[path = "policy_value_reference.rs"]
mod policy_value_reference;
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
#[path = "randomized_quantile_reference.rs"]
mod randomized_quantile_reference;
#[path = "randomized_quantile_reference_engineering.rs"]
mod randomized_quantile_reference_engineering;
#[path = "randomized_scores_enumeration.rs"]
mod randomized_scores_enumeration;
#[path = "rd_reference.rs"]
mod rd_reference;
#[path = "recovery_binary_posterior_exact.rs"]
mod recovery_binary_posterior_exact;
#[path = "recovery_chain_observation_reference.rs"]
mod recovery_chain_observation_reference;
#[path = "recovery_chain_posterior_exact.rs"]
mod recovery_chain_posterior_exact;
#[path = "recovery_held_out_regimes_engineering.rs"]
mod recovery_held_out_regimes_engineering;
