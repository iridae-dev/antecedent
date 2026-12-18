//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_decision_stopping_posterior_reference.rs"]
mod adaptive_decision_stopping_posterior_reference;
#[path = "adaptive_inference.rs"]
mod adaptive_inference;
#[path = "adaptive_inference_engineering.rs"]
mod adaptive_inference_engineering;
#[path = "adaptive_interval_exact.rs"]
mod adaptive_interval_exact;
#[path = "adaptive_interval_exact_engineering.rs"]
mod adaptive_interval_exact_engineering;
#[path = "adaptive_repeated_measures_weighting_reference.rs"]
mod adaptive_repeated_measures_weighting_reference;
#[path = "adjusted_contrast_reference.rs"]
mod adjusted_contrast_reference;
#[path = "admg_conditional_posterior_exact.rs"]
mod admg_conditional_posterior_exact;
#[path = "admg_conditional_transport_scm.rs"]
mod admg_conditional_transport_scm;
#[path = "aipw_reference.rs"]
mod aipw_reference;
#[path = "ancova_reference.rs"]
mod ancova_reference;
#[path = "augmented_did_reference.rs"]
mod augmented_did_reference;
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
#[path = "bayesian_rd_reference.rs"]
mod bayesian_rd_reference;
#[path = "bayesian_robust_ate_reference.rs"]
mod bayesian_robust_ate_reference;
#[path = "bayesian_route_exact.rs"]
mod bayesian_route_exact;
#[path = "bayesian_score_route_exact.rs"]
mod bayesian_score_route_exact;
#[path = "bayesian_synthetic_control_reference.rs"]
mod bayesian_synthetic_control_reference;
#[path = "bayesian_temporal_regime_survival_reference.rs"]
mod bayesian_temporal_regime_survival_reference;
#[path = "bootstrap_effect_precision_engineering.rs"]
mod bootstrap_effect_precision_engineering;
#[path = "cancellation_expansion_cells.rs"]
mod cancellation_expansion_cells;
#[path = "cancellation_expansion_cells_engineering.rs"]
mod cancellation_expansion_cells_engineering;
#[path = "categorical_declared_reference.rs"]
mod categorical_declared_reference;
#[path = "categorical_regression_reference.rs"]
mod categorical_regression_reference;
#[path = "categorical_treatment.rs"]
mod categorical_treatment;
#[path = "categorical_treatment_posterior.rs"]
mod categorical_treatment_posterior;
#[path = "categorical_treatment_posterior_engineering.rs"]
mod categorical_treatment_posterior_engineering;
#[path = "cells_01_staggered_serial_reference.rs"]
mod cells_01_staggered_serial_reference;
#[path = "choice_interval_construction.rs"]
mod choice_interval_construction;
#[path = "cluster_dml_aipw.rs"]
mod cluster_dml_aipw;
#[path = "cluster_dml_known_truth_engineering.rs"]
mod cluster_dml_known_truth_engineering;
#[path = "clustered_score_posterior_exact.rs"]
mod clustered_score_posterior_exact;
#[path = "cohort_linear_effect.rs"]
mod cohort_linear_effect;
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
#[path = "descriptive_comparison.rs"]
mod descriptive_comparison;
#[path = "descriptive_comparison_engineering.rs"]
mod descriptive_comparison_engineering;
#[path = "discrete_treatment_contrast.rs"]
mod discrete_treatment_contrast;
#[path = "distance_matching_reference.rs"]
mod distance_matching_reference;
#[path = "dml_outcome_prior_reference.rs"]
mod dml_outcome_prior_reference;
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
