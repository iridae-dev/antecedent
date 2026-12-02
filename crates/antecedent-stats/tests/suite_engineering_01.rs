//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_anytime_exclusion_reference.rs"]
mod adaptive_anytime_exclusion_reference;
#[path = "adaptive_bayesian_martingale_gap_reference.rs"]
mod adaptive_bayesian_martingale_gap_reference;
#[path = "adaptive_decision_stopping_reference.rs"]
mod adaptive_decision_stopping_reference;
#[path = "adaptive_inference_oracle_engineering.rs"]
mod adaptive_inference_oracle_engineering;
#[path = "adaptive_inversion_oracle_engineering.rs"]
mod adaptive_inversion_oracle_engineering;
#[path = "adaptive_ordered_p_value_reference.rs"]
mod adaptive_ordered_p_value_reference;
#[path = "adaptive_participant_exact_reference.rs"]
mod adaptive_participant_exact_reference;
#[path = "adaptive_participant_family_engineering.rs"]
mod adaptive_participant_family_engineering;
#[path = "adaptive_participant_posterior_engineering.rs"]
mod adaptive_participant_posterior_engineering;
#[path = "adaptive_procedure_bounds.rs"]
mod adaptive_procedure_bounds;
#[path = "adaptive_procedure_capacity.rs"]
mod adaptive_procedure_capacity;
#[path = "adaptive_procedure_law_reference.rs"]
mod adaptive_procedure_law_reference;
#[path = "adaptive_procedure_uncertainty_oracle_engineering.rs"]
mod adaptive_procedure_uncertainty_oracle_engineering;
#[path = "adaptive_repeated_measures_oracle_engineering.rs"]
mod adaptive_repeated_measures_oracle_engineering;
#[path = "adaptive_repeated_measures_reference.rs"]
mod adaptive_repeated_measures_reference;
#[path = "adaptive_weighting_reference.rs"]
mod adaptive_weighting_reference;
#[path = "adaptive_weighting_simulation_reference.rs"]
mod adaptive_weighting_simulation_reference;
#[path = "advanced_ci_oracle_engineering.rs"]
mod advanced_ci_oracle_engineering;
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
#[path = "conditional_logit_engineering.rs"]
mod conditional_logit_engineering;
#[path = "confidence_sequence_reference.rs"]
mod confidence_sequence_reference;
#[path = "continuous_null_reference.rs"]
mod continuous_null_reference;
#[path = "cox_ipcw_reference.rs"]
mod cox_ipcw_reference;
#[path = "dirichlet_choice_reference.rs"]
mod dirichlet_choice_reference;
#[path = "divergence_reference.rs"]
mod divergence_reference;
#[path = "evidence_synthesis_reference.rs"]
mod evidence_synthesis_reference;
#[path = "foundations_oracle_engineering.rs"]
mod foundations_oracle_engineering;
#[path = "gam_reference.rs"]
mod gam_reference;
#[path = "gaussian_observation_reference.rs"]
mod gaussian_observation_reference;
#[path = "glm_reference.rs"]
mod glm_reference;
#[path = "graphless_g_formula_interval_known_truth.rs"]
mod graphless_g_formula_interval_known_truth;
#[path = "group_sequential_reference.rs"]
mod group_sequential_reference;
#[path = "hierarchical_choice_reference.rs"]
mod hierarchical_choice_reference;
#[path = "hierarchical_choice_reference_engineering.rs"]
mod hierarchical_choice_reference_engineering;
#[path = "identified_set_reference.rs"]
mod identified_set_reference;
#[path = "interference_enumeration.rs"]
mod interference_enumeration;
#[path = "joint_law_reference.rs"]
mod joint_law_reference;
#[path = "joint_law_transported_composition_reference.rs"]
mod joint_law_transported_composition_reference;
#[path = "linear_program_engineering.rs"]
mod linear_program_engineering;
#[path = "local_quadratic_precision_reference.rs"]
mod local_quadratic_precision_reference;
#[path = "local_quadratic_reference.rs"]
mod local_quadratic_reference;
#[path = "longitudinal_regime_reference.rs"]
mod longitudinal_regime_reference;
#[path = "measurement_continuous_reference_engineering.rs"]
mod measurement_continuous_reference_engineering;
#[path = "measurement_correction_reference.rs"]
mod measurement_correction_reference;
#[path = "multinomial_offset_reference.rs"]
mod multinomial_offset_reference;
#[path = "nonlinear_conditional_logit.rs"]
mod nonlinear_conditional_logit;
#[path = "observation_ipcw_reference.rs"]
mod observation_ipcw_reference;
#[path = "parcorr_variants_reference.rs"]
mod parcorr_variants_reference;
#[path = "regularized_reference.rs"]
mod regularized_reference;
#[path = "repeated_measures_posterior_engineering.rs"]
mod repeated_measures_posterior_engineering;
#[path = "repeated_measures_posterior_reference.rs"]
mod repeated_measures_posterior_reference;
#[path = "route_evidence_joint_law.rs"]
mod route_evidence_joint_law;
#[path = "sandwich_reference.rs"]
mod sandwich_reference;
#[path = "special_function_reference.rs"]
mod special_function_reference;
#[path = "symbolic_cmi_reference.rs"]
mod symbolic_cmi_reference;
#[path = "synthesis_oracle_engineering.rs"]
mod synthesis_oracle_engineering;
#[path = "transport_synthesis_reference.rs"]
mod transport_synthesis_reference;
#[path = "twosls_reference.rs"]
mod twosls_reference;
#[path = "uncertainty_routing_contract.rs"]
mod uncertainty_routing_contract;
