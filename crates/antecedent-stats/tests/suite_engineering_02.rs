//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "discovery_ci_stats.rs"]
mod discovery_ci_stats;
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
#[path = "identified_set_reference.rs"]
mod identified_set_reference;
#[path = "interference_enumeration.rs"]
mod interference_enumeration;
#[path = "joint_law_reference.rs"]
mod joint_law_reference;
#[path = "joint_law_transported_composition_reference.rs"]
mod joint_law_transported_composition_reference;
#[path = "linear_program.rs"]
mod linear_program;
#[path = "linear_program_engineering.rs"]
mod linear_program_engineering;
#[path = "linear_program_reference.rs"]
mod linear_program_reference;
#[path = "local_quadratic_precision_reference.rs"]
mod local_quadratic_precision_reference;
#[path = "local_quadratic_reference.rs"]
mod local_quadratic_reference;
#[path = "longitudinal_regime_reference.rs"]
mod longitudinal_regime_reference;
#[path = "measurement_continuous_reference.rs"]
mod measurement_continuous_reference;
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
#[path = "synthesis_oracle.rs"]
mod synthesis_oracle;
#[path = "synthesis_oracle_engineering.rs"]
mod synthesis_oracle_engineering;
#[path = "transport_synthesis_reference.rs"]
mod transport_synthesis_reference;
#[path = "twosls_reference.rs"]
mod twosls_reference;
#[path = "uncertainty_routing_contract.rs"]
mod uncertainty_routing_contract;
