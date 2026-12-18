//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_anytime_exclusion_reference.rs"]
mod adaptive_anytime_exclusion_reference;
#[path = "adaptive_bayesian_martingale_gap_reference.rs"]
mod adaptive_bayesian_martingale_gap_reference;
#[path = "adaptive_decision_stopping_reference.rs"]
mod adaptive_decision_stopping_reference;
#[path = "adaptive_inference_oracle.rs"]
mod adaptive_inference_oracle;
#[path = "adaptive_inference_oracle_engineering.rs"]
mod adaptive_inference_oracle_engineering;
#[path = "adaptive_inversion_oracle.rs"]
mod adaptive_inversion_oracle;
#[path = "adaptive_inversion_oracle_engineering.rs"]
mod adaptive_inversion_oracle_engineering;
#[path = "adaptive_ordered_p_value_reference.rs"]
mod adaptive_ordered_p_value_reference;
#[path = "adaptive_participant_correlation_reference.rs"]
mod adaptive_participant_correlation_reference;
#[path = "adaptive_participant_exact_reference.rs"]
mod adaptive_participant_exact_reference;
#[path = "adaptive_participant_family_engineering.rs"]
mod adaptive_participant_family_engineering;
#[path = "adaptive_participant_posterior.rs"]
mod adaptive_participant_posterior;
#[path = "adaptive_participant_posterior_engineering.rs"]
mod adaptive_participant_posterior_engineering;
#[path = "adaptive_procedure_bounds.rs"]
mod adaptive_procedure_bounds;
#[path = "adaptive_procedure_capacity.rs"]
mod adaptive_procedure_capacity;
#[path = "adaptive_procedure_law_reference.rs"]
mod adaptive_procedure_law_reference;
#[path = "adaptive_procedure_uncertainty_oracle.rs"]
mod adaptive_procedure_uncertainty_oracle;
#[path = "adaptive_repeated_measures_oracle.rs"]
mod adaptive_repeated_measures_oracle;
#[path = "adaptive_repeated_measures_oracle_engineering.rs"]
mod adaptive_repeated_measures_oracle_engineering;
#[path = "adaptive_repeated_measures_reference.rs"]
mod adaptive_repeated_measures_reference;
#[path = "adaptive_weighting_reference.rs"]
mod adaptive_weighting_reference;
#[path = "adaptive_weighting_simulation_reference.rs"]
mod adaptive_weighting_simulation_reference;
#[path = "advanced_ci_oracle.rs"]
mod advanced_ci_oracle;
#[path = "advanced_ci_oracle_engineering.rs"]
mod advanced_ci_oracle_engineering;
#[path = "bayesian_ci_oracle.rs"]
mod bayesian_ci_oracle;
#[path = "bayesian_ci_oracle_engineering.rs"]
mod bayesian_ci_oracle_engineering;
#[path = "beta_bernoulli_reference.rs"]
mod beta_bernoulli_reference;
#[path = "choice_procedure_reference.rs"]
mod choice_procedure_reference;
#[path = "ci_exact_reference.rs"]
mod ci_exact_reference;
#[path = "claims_07_regression_ci_reference.rs"]
mod claims_07_regression_ci_reference;
#[path = "composition_acceptance_matrix.rs"]
mod composition_acceptance_matrix;
#[path = "conditional_logit.rs"]
mod conditional_logit;
#[path = "conditional_logit_engineering.rs"]
mod conditional_logit_engineering;
#[path = "conditional_logit_reference.rs"]
mod conditional_logit_reference;
#[path = "confidence_sequence_reference.rs"]
mod confidence_sequence_reference;
#[path = "continuous_null_reference.rs"]
mod continuous_null_reference;
#[path = "cox_ipcw_reference.rs"]
mod cox_ipcw_reference;
#[path = "dirichlet_choice_reference.rs"]
mod dirichlet_choice_reference;
