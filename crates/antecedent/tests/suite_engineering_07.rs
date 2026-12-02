//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "interference_estimators_known_truth_engineering.rs"]
mod interference_estimators_known_truth_engineering;
#[path = "interference_graphless_facade_truth.rs"]
mod interference_graphless_facade_truth;
#[path = "interference_interval_route.rs"]
mod interference_interval_route;
#[path = "intervention_response_class_validation_truth_engineering.rs"]
mod intervention_response_class_validation_truth_engineering;
#[path = "interventional_distribution_class_route_evidence_engineering.rs"]
mod interventional_distribution_class_route_evidence_engineering;
#[path = "inverse_cohort_source_facade.rs"]
mod inverse_cohort_source_facade;
#[path = "inverse_composition_refusals_facade.rs"]
mod inverse_composition_refusals_facade;
#[path = "inverse_forward_sources_facade_engineering.rs"]
mod inverse_forward_sources_facade_engineering;
#[path = "iv_bounds_graphless_facade_truth.rs"]
mod iv_bounds_graphless_facade_truth;
#[path = "joint_class_response.rs"]
mod joint_class_response;
#[path = "joint_law_propagation_facade_engineering.rs"]
mod joint_law_propagation_facade_engineering;
#[path = "joint_panel_compiled.rs"]
mod joint_panel_compiled;
#[path = "joint_panel_workflow_engineering.rs"]
mod joint_panel_workflow_engineering;
#[path = "joint_response_measurement_engineering.rs"]
mod joint_response_measurement_engineering;
#[path = "joint_sensitivity_lifecycle_engineering.rs"]
mod joint_sensitivity_lifecycle_engineering;
#[path = "joint_sensitivity_measurement_engineering.rs"]
mod joint_sensitivity_measurement_engineering;
#[path = "joint_sensitivity_source_exact.rs"]
mod joint_sensitivity_source_exact;
#[path = "joint_sensitivity_source_exact_engineering.rs"]
mod joint_sensitivity_source_exact_engineering;
#[path = "joint_transport_decision_reference_engineering.rs"]
mod joint_transport_decision_reference_engineering;
#[path = "lag_zero_average_effect.rs"]
mod lag_zero_average_effect;
#[path = "lag_zero_average_effect_truth_engineering.rs"]
mod lag_zero_average_effect_truth_engineering;
#[path = "latency_tiers.rs"]
mod latency_tiers;
#[cfg(feature = "development")]
#[path = "latent_soft_intervention_engineering.rs"]
mod latent_soft_intervention_engineering;
#[path = "learned_continuous_bootstrap_measurement_engineering.rs"]
mod learned_continuous_bootstrap_measurement_engineering;
#[path = "learned_continuous_lifecycle_engineering.rs"]
mod learned_continuous_lifecycle_engineering;
#[path = "linear_adjustment_route_evidence.rs"]
mod linear_adjustment_route_evidence;
#[path = "local_design_support_routes_engineering.rs"]
mod local_design_support_routes_engineering;
#[path = "local_polynomial_ratio_graphless_facade_truth.rs"]
mod local_polynomial_ratio_graphless_facade_truth;
#[path = "local_polynomial_ratio_route.rs"]
mod local_polynomial_ratio_route;
#[path = "longitudinal_joint_sensitivity_engineering.rs"]
mod longitudinal_joint_sensitivity_engineering;
#[path = "longitudinal_regime_graphless_facade_truth.rs"]
mod longitudinal_regime_graphless_facade_truth;
#[path = "longitudinal_regime_route_engineering.rs"]
mod longitudinal_regime_route_engineering;
#[path = "lowered_dispatch.rs"]
mod lowered_dispatch;
#[path = "mag_visible_numeric.rs"]
mod mag_visible_numeric;
#[path = "manufacturing_temporal_engineering.rs"]
mod manufacturing_temporal_engineering;
#[path = "mapped_posterior_transfer_engineering.rs"]
mod mapped_posterior_transfer_engineering;
#[path = "mapped_posterior_transfer_reference.rs"]
mod mapped_posterior_transfer_reference;
#[path = "matrix_recipes.rs"]
mod matrix_recipes;
#[path = "measured_exposure_known_truth_engineering.rs"]
mod measured_exposure_known_truth_engineering;
#[path = "measurement_model_facade.rs"]
mod measurement_model_facade;
#[path = "mechanism_composition_facade.rs"]
mod mechanism_composition_facade;
#[path = "mechanism_composition_interval_measurement_engineering.rs"]
mod mechanism_composition_interval_measurement_engineering;
#[path = "mechanism_refit_bootstrap_construction_engineering.rs"]
mod mechanism_refit_bootstrap_construction_engineering;
#[path = "mediation_decomposition_validation_engineering.rs"]
mod mediation_decomposition_validation_engineering;
#[path = "mediation_mixed_graph.rs"]
mod mediation_mixed_graph;
#[path = "mediation_mixed_graph_route_evidence_engineering.rs"]
mod mediation_mixed_graph_route_evidence_engineering;
#[path = "missing_data_routes.rs"]
mod missing_data_routes;
#[path = "missing_imputation_aipw_weighting.rs"]
mod missing_imputation_aipw_weighting;
#[path = "missing_imputation_estimator_families_engineering.rs"]
mod missing_imputation_estimator_families_engineering;
#[path = "missing_imputation_routes.rs"]
mod missing_imputation_routes;
#[path = "missing_outcome_measurement_engineering.rs"]
mod missing_outcome_measurement_engineering;
#[path = "missing_policy_support.rs"]
mod missing_policy_support;
#[path = "missing_policy_unmodelled_routes.rs"]
mod missing_policy_unmodelled_routes;
#[path = "mixture_interval_measurement_engineering.rs"]
mod mixture_interval_measurement_engineering;
#[path = "mnar_sensitivity_facade.rs"]
mod mnar_sensitivity_facade;
#[path = "msm_sensitivity_decision.rs"]
mod msm_sensitivity_decision;
#[path = "multi_source_acceptance_engineering.rs"]
mod multi_source_acceptance_engineering;
