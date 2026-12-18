//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "dose_posterior_reference.rs"]
mod dose_posterior_reference;
#[path = "dr_learner_reference.rs"]
mod dr_learner_reference;
#[path = "effect_constancy.rs"]
mod effect_constancy;
#[path = "effect_constancy_reference.rs"]
mod effect_constancy_reference;
#[path = "envelope_reference.rs"]
mod envelope_reference;
#[path = "estimate_association_reference.rs"]
mod estimate_association_reference;
#[path = "estimate_causal_forest_reference.rs"]
mod estimate_causal_forest_reference;
#[path = "estimate_policy_continuous_dose_reference.rs"]
mod estimate_policy_continuous_dose_reference;
#[path = "estimate_policy_continuous_dose_reference_engineering.rs"]
mod estimate_policy_continuous_dose_reference_engineering;
#[path = "estimate_response_bayesian_reference.rs"]
mod estimate_response_bayesian_reference;
#[path = "estimate_response_gam_derivative_reference.rs"]
mod estimate_response_gam_derivative_reference;
#[path = "estimate_response_gam_derivative_reference_engineering.rs"]
mod estimate_response_gam_derivative_reference_engineering;
#[path = "estimate_response_intervention_gcomp_reference.rs"]
mod estimate_response_intervention_gcomp_reference;
#[path = "estimate_response_kennedy_dr_reference.rs"]
mod estimate_response_kennedy_dr_reference;
#[path = "estimate_response_kennedy_dr_simultaneous_reference.rs"]
mod estimate_response_kennedy_dr_simultaneous_reference;
#[path = "estimate_response_observation_adjusted_reference.rs"]
mod estimate_response_observation_adjusted_reference;
#[path = "estimate_response_point_derivative_reference.rs"]
mod estimate_response_point_derivative_reference;
#[path = "estimate_response_riesz_ade_reference.rs"]
mod estimate_response_riesz_ade_reference;
#[path = "estimate_response_temporal_bayesian_reference.rs"]
mod estimate_response_temporal_bayesian_reference;
#[path = "estimator_degeneracy.rs"]
mod estimator_degeneracy;
#[path = "estimator_dependence_axes.rs"]
mod estimator_dependence_axes;
#[path = "frontdoor_functional_reference.rs"]
mod frontdoor_functional_reference;
#[path = "frontdoor_two_stage_reference.rs"]
mod frontdoor_two_stage_reference;
#[path = "functional_distribution_reference.rs"]
mod functional_distribution_reference;
#[path = "gam_derivative_band_construction.rs"]
mod gam_derivative_band_construction;
#[path = "generalized_propensity_aipw_reference.rs"]
mod generalized_propensity_aipw_reference;
#[path = "glm_adjustment_reference.rs"]
mod glm_adjustment_reference;
#[path = "graphless_interference_saturation_known_truth.rs"]
mod graphless_interference_saturation_known_truth;
#[path = "graphless_interference_saturation_known_truth_engineering.rs"]
mod graphless_interference_saturation_known_truth_engineering;
#[path = "graphless_local_polynomial_ratio_known_truth.rs"]
mod graphless_local_polynomial_ratio_known_truth;
#[path = "graphless_local_polynomial_ratio_known_truth_engineering.rs"]
mod graphless_local_polynomial_ratio_known_truth_engineering;
#[path = "graphless_published_intervals_known_truth.rs"]
mod graphless_published_intervals_known_truth;
#[path = "graphless_randomized_cuped_known_truth.rs"]
mod graphless_randomized_cuped_known_truth;
#[path = "graphless_randomized_cuped_known_truth_engineering.rs"]
mod graphless_randomized_cuped_known_truth_engineering;
#[path = "graphless_survival_bootstrap_known_truth.rs"]
mod graphless_survival_bootstrap_known_truth;
#[path = "history_match_variance_reference.rs"]
mod history_match_variance_reference;
#[path = "history_outcome_model_reference.rs"]
mod history_outcome_model_reference;
#[path = "influence_se_reference.rs"]
mod influence_se_reference;
#[path = "intervention_support.rs"]
mod intervention_support;
#[path = "ipw_weighting_reference.rs"]
mod ipw_weighting_reference;
#[path = "iv_bounds_interval_reference.rs"]
mod iv_bounds_interval_reference;
#[path = "iv_reference.rs"]
mod iv_reference;
#[path = "joint_bayesian_transport.rs"]
mod joint_bayesian_transport;
#[path = "joint_bayesian_transport_engineering.rs"]
mod joint_bayesian_transport_engineering;
#[path = "joint_bayesian_transport_measurement_engineering.rs"]
mod joint_bayesian_transport_measurement_engineering;
#[path = "joint_bayesian_transport_reference.rs"]
mod joint_bayesian_transport_reference;
#[path = "joint_cell_factorized.rs"]
mod joint_cell_factorized;
#[path = "joint_cell_factorized_engineering.rs"]
mod joint_cell_factorized_engineering;
#[path = "joint_design_reference.rs"]
mod joint_design_reference;
#[path = "joint_if_reference.rs"]
mod joint_if_reference;
#[path = "knn_distance_matching_reference.rs"]
mod knn_distance_matching_reference;
#[path = "knn_matching_measurement_engineering.rs"]
mod knn_matching_measurement_engineering;
#[path = "lagged_instrument_ratio_reference.rs"]
mod lagged_instrument_ratio_reference;
#[path = "lagged_instrument_wald_reference.rs"]
mod lagged_instrument_wald_reference;
#[path = "latent_class_effects.rs"]
mod latent_class_effects;
#[path = "latent_class_posterior_exact.rs"]
mod latent_class_posterior_exact;
#[path = "latent_class_reference.rs"]
mod latent_class_reference;
#[path = "learned_continuous_interval_construction.rs"]
mod learned_continuous_interval_construction;
#[path = "learned_joint_measurement_engineering.rs"]
mod learned_joint_measurement_engineering;
#[path = "learned_joint_transport.rs"]
mod learned_joint_transport;
#[path = "learned_joint_transport_engineering.rs"]
mod learned_joint_transport_engineering;
#[path = "learned_joint_transport_reference.rs"]
mod learned_joint_transport_reference;
