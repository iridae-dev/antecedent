//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "recovery_sampled.rs"]
mod recovery_sampled;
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
#[path = "sampling_weights.rs"]
mod sampling_weights;
#[path = "sampling_weights_engineering.rs"]
mod sampling_weights_engineering;
#[path = "sampling_weights_reference.rs"]
mod sampling_weights_reference;
#[path = "scenario_covariance.rs"]
mod scenario_covariance;
#[path = "scenario_covariance_posterior_exact.rs"]
mod scenario_covariance_posterior_exact;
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
#[path = "shared_scenario_covariance_reference.rs"]
mod shared_scenario_covariance_reference;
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
#[path = "temporal_initial_state.rs"]
mod temporal_initial_state;
#[path = "temporal_initial_state_bayesian_exact.rs"]
mod temporal_initial_state_bayesian_exact;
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
#[path = "temporal_transport_execution.rs"]
mod temporal_transport_execution;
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
#[path = "z_transport_cited_evidence.rs"]
mod z_transport_cited_evidence;
#[path = "z_transport_cited_evidence_engineering.rs"]
mod z_transport_cited_evidence_engineering;
#[path = "z_transport_sequential_exchange.rs"]
mod z_transport_sequential_exchange;
#[path = "z_transport_sequential_exchange_engineering.rs"]
mod z_transport_sequential_exchange_engineering;
