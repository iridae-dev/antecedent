//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_decision_stopping_posterior_reference.rs"]
mod adaptive_decision_stopping_posterior_reference;
#[path = "adaptive_inference_engineering.rs"]
mod adaptive_inference_engineering;
#[path = "adaptive_interval_exact_engineering.rs"]
mod adaptive_interval_exact_engineering;
#[path = "adaptive_repeated_measures_weighting_reference.rs"]
mod adaptive_repeated_measures_weighting_reference;
#[path = "adjusted_contrast_reference.rs"]
mod adjusted_contrast_reference;
#[path = "admg_conditional_transport_scm_engineering.rs"]
mod admg_conditional_transport_scm_engineering;
#[path = "aipw_reference.rs"]
mod aipw_reference;
#[path = "ancova_reference.rs"]
mod ancova_reference;
#[path = "augmented_did_reference.rs"]
mod augmented_did_reference;
#[path = "augmented_did_reference_engineering.rs"]
mod augmented_did_reference_engineering;
#[path = "bayesian_conditional_reference.rs"]
mod bayesian_conditional_reference;
#[path = "bayesian_event_study_reference.rs"]
mod bayesian_event_study_reference;
#[path = "bayesian_gaussian_gcomp_reference.rs"]
mod bayesian_gaussian_gcomp_reference;
#[path = "bayesian_glm_gcomp_posterior.rs"]
mod bayesian_glm_gcomp_posterior;
#[path = "bayesian_interference_reference.rs"]
mod bayesian_interference_reference;
#[path = "bayesian_iv_reference.rs"]
mod bayesian_iv_reference;
#[path = "bayesian_local_ratio_reference.rs"]
mod bayesian_local_ratio_reference;
#[path = "bayesian_mediation_reference.rs"]
mod bayesian_mediation_reference;
#[path = "bayesian_panel_did_reference.rs"]
mod bayesian_panel_did_reference;
#[path = "bayesian_panel_did_reference_engineering.rs"]
mod bayesian_panel_did_reference_engineering;
#[path = "bayesian_rd_reference.rs"]
mod bayesian_rd_reference;
#[path = "bayesian_robust_ate_reference.rs"]
mod bayesian_robust_ate_reference;
#[path = "bayesian_synthetic_control_reference.rs"]
mod bayesian_synthetic_control_reference;
#[path = "bayesian_temporal_regime_survival_reference.rs"]
mod bayesian_temporal_regime_survival_reference;
#[path = "bayesian_temporal_regime_survival_reference_engineering.rs"]
mod bayesian_temporal_regime_survival_reference_engineering;
#[path = "bootstrap_effect_precision_engineering.rs"]
mod bootstrap_effect_precision_engineering;
#[path = "cancellation_expansion_cells_engineering.rs"]
mod cancellation_expansion_cells_engineering;
#[path = "categorical_declared_reference.rs"]
mod categorical_declared_reference;
#[path = "categorical_regression_reference.rs"]
mod categorical_regression_reference;
#[path = "categorical_treatment.rs"]
mod categorical_treatment;
#[path = "categorical_treatment_posterior_engineering.rs"]
mod categorical_treatment_posterior_engineering;
#[path = "cells_01_staggered_serial_reference.rs"]
mod cells_01_staggered_serial_reference;
#[path = "cluster_dml_aipw_engineering.rs"]
mod cluster_dml_aipw_engineering;
#[path = "cluster_dml_known_truth_engineering.rs"]
mod cluster_dml_known_truth_engineering;
#[path = "cohort_linear_effect_engineering.rs"]
mod cohort_linear_effect_engineering;
#[path = "complier_posterior_reference.rs"]
mod complier_posterior_reference;
#[path = "conditional_reference.rs"]
mod conditional_reference;
#[path = "continuous_measurement_error.rs"]
mod continuous_measurement_error;
#[path = "count_fitted_posterior_reference.rs"]
mod count_fitted_posterior_reference;
#[path = "coverage_determinism.rs"]
mod coverage_determinism;
#[path = "cpdag_scenarios.rs"]
mod cpdag_scenarios;
#[path = "cyclic_general_systems_reference.rs"]
mod cyclic_general_systems_reference;
#[path = "dependence_aipw_hac.rs"]
mod dependence_aipw_hac;
#[path = "dependence_aware_interval_reference.rs"]
mod dependence_aware_interval_reference;
#[path = "dependence_aware_interval_reference_engineering.rs"]
mod dependence_aware_interval_reference_engineering;
#[path = "descriptive_comparison_engineering.rs"]
mod descriptive_comparison_engineering;
#[path = "discrete_treatment_contrast.rs"]
mod discrete_treatment_contrast;
#[path = "distance_matching_reference.rs"]
mod distance_matching_reference;
#[path = "dml_outcome_prior_reference_engineering.rs"]
mod dml_outcome_prior_reference_engineering;
#[path = "dml_reference.rs"]
mod dml_reference;
#[path = "dose_grid_declared_reference.rs"]
mod dose_grid_declared_reference;
#[path = "dose_grid_functional_bayesian_reference.rs"]
mod dose_grid_functional_bayesian_reference;
#[path = "dose_grid_functional_engineering.rs"]
mod dose_grid_functional_engineering;
#[path = "dose_grid_local_quadratic_reference.rs"]
mod dose_grid_local_quadratic_reference;
#[path = "dose_posterior_reference.rs"]
mod dose_posterior_reference;
#[path = "dose_posterior_reference_engineering.rs"]
mod dose_posterior_reference_engineering;
#[path = "dr_learner_reference.rs"]
mod dr_learner_reference;
#[path = "effect_constancy_engineering.rs"]
mod effect_constancy_engineering;
#[path = "effect_constancy_reference.rs"]
mod effect_constancy_reference;
#[path = "envelope_reference.rs"]
mod envelope_reference;
#[path = "estimate_association_reference.rs"]
mod estimate_association_reference;
#[path = "estimate_association_reference_engineering.rs"]
mod estimate_association_reference_engineering;
#[path = "estimate_causal_forest_reference.rs"]
mod estimate_causal_forest_reference;
#[path = "estimate_policy_continuous_dose_reference.rs"]
mod estimate_policy_continuous_dose_reference;
#[path = "estimate_policy_continuous_dose_reference_engineering.rs"]
mod estimate_policy_continuous_dose_reference_engineering;
#[path = "estimate_response_bayesian_reference.rs"]
mod estimate_response_bayesian_reference;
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
#[path = "generalized_propensity_aipw_reference_engineering.rs"]
mod generalized_propensity_aipw_reference_engineering;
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
#[path = "history_outcome_model_reference_engineering.rs"]
mod history_outcome_model_reference_engineering;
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
#[path = "joint_bayesian_transport_engineering.rs"]
mod joint_bayesian_transport_engineering;
#[path = "joint_bayesian_transport_measurement_engineering.rs"]
mod joint_bayesian_transport_measurement_engineering;
#[path = "joint_bayesian_transport_reference.rs"]
mod joint_bayesian_transport_reference;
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
#[path = "latent_class_reference.rs"]
mod latent_class_reference;
#[path = "learned_continuous_interval_construction.rs"]
mod learned_continuous_interval_construction;
