//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "acyclic_identity_regression.rs"]
mod acyclic_identity_regression;
#[path = "adaptive_inference_facade_engineering.rs"]
mod adaptive_inference_facade_engineering;
#[path = "adaptive_inference_facade_truth_engineering.rs"]
mod adaptive_inference_facade_truth_engineering;
#[path = "adaptive_participant_acceptance_engineering.rs"]
mod adaptive_participant_acceptance_engineering;
#[path = "adaptive_participant_facade_engineering.rs"]
mod adaptive_participant_facade_engineering;
#[path = "adaptive_policy_model_source.rs"]
mod adaptive_policy_model_source;
#[path = "adaptive_procedure_facade.rs"]
mod adaptive_procedure_facade;
#[path = "adaptive_repeated_measures_consumer.rs"]
mod adaptive_repeated_measures_consumer;
#[path = "adaptive_repeated_measures_facade.rs"]
mod adaptive_repeated_measures_facade;
#[path = "adaptive_whole_procedure_calibration_engineering.rs"]
mod adaptive_whole_procedure_calibration_engineering;
#[path = "admg_conditional_effect.rs"]
mod admg_conditional_effect;
#[path = "admg_conditional_transport_lifecycle.rs"]
mod admg_conditional_transport_lifecycle;
#[path = "admg_functional_effect_route_evidence.rs"]
mod admg_functional_effect_route_evidence;
#[path = "admg_intervention_response_route_evidence.rs"]
mod admg_intervention_response_route_evidence;
#[path = "admg_posterior_ate_engineering.rs"]
mod admg_posterior_ate_engineering;
#[path = "admg_posterior_response_engineering.rs"]
mod admg_posterior_response_engineering;
#[path = "admg_response_curve_route_evidence.rs"]
mod admg_response_curve_route_evidence;
#[path = "admg_response_known_truth.rs"]
mod admg_response_known_truth;
#[path = "aipw_ate_route_evidence.rs"]
mod aipw_ate_route_evidence;
#[path = "arrow_null_ingest.rs"]
mod arrow_null_ingest;
#[path = "artifact_compat_earlier_release.rs"]
mod artifact_compat_earlier_release;
#[path = "artifact_migrate.rs"]
mod artifact_migrate;
#[path = "association_count_conjugate_engineering.rs"]
mod association_count_conjugate_engineering;
#[path = "association_graphless_facade_truth.rs"]
mod association_graphless_facade_truth;
#[path = "association_route.rs"]
mod association_route;
#[path = "attribute_mechanism_posterior.rs"]
mod attribute_mechanism_posterior;
#[cfg(feature = "calibration-internal")]
#[path = "attribution.rs"]
mod attribution;
#[path = "attribution_refuter_known_truth_engineering.rs"]
mod attribution_refuter_known_truth_engineering;
#[path = "augmented_panel_did_bayesian.rs"]
mod augmented_panel_did_bayesian;
#[path = "augmented_panel_did_route.rs"]
mod augmented_panel_did_route;
#[path = "batch_analysis.rs"]
mod batch_analysis;
#[path = "batch_analyze_many_engineering.rs"]
mod batch_analyze_many_engineering;
#[path = "batch_retarget_calibration_engineering.rs"]
mod batch_retarget_calibration_engineering;
#[path = "batch_retarget_engineering.rs"]
mod batch_retarget_engineering;
#[path = "batch_retarget_known_truth_engineering.rs"]
mod batch_retarget_known_truth_engineering;
#[path = "bayesian_arm_effect_routes.rs"]
mod bayesian_arm_effect_routes;
#[path = "bayesian_design_posterior_routes.rs"]
mod bayesian_design_posterior_routes;
#[path = "bayesian_design_routes.rs"]
mod bayesian_design_routes;
#[path = "bayesian_design_support_rows.rs"]
mod bayesian_design_support_rows;
#[path = "bayesian_draw_controls.rs"]
mod bayesian_draw_controls;
#[path = "bayesian_engineering.rs"]
mod bayesian_engineering;
#[path = "bayesian_functional_routes_engineering.rs"]
mod bayesian_functional_routes_engineering;
#[path = "bayesian_intervention_level_refutation.rs"]
mod bayesian_intervention_level_refutation;
#[path = "bayesian_intervention_response_refuter_truth_engineering.rs"]
mod bayesian_intervention_response_refuter_truth_engineering;
#[path = "bayesian_iv_rd_staged_engineering.rs"]
mod bayesian_iv_rd_staged_engineering;
#[path = "bayesian_likelihood.rs"]
mod bayesian_likelihood;
#[path = "bayesian_policy_regime_routes.rs"]
mod bayesian_policy_regime_routes;
#[path = "bayesian_prior_in_force.rs"]
mod bayesian_prior_in_force;
#[path = "bayesian_randomized_calibration_engineering.rs"]
mod bayesian_randomized_calibration_engineering;
#[path = "bayesian_randomized_routes_engineering.rs"]
mod bayesian_randomized_routes_engineering;
#[path = "bayesian_rd_known_truth.rs"]
mod bayesian_rd_known_truth;
#[path = "bayesian_robust_ate.rs"]
mod bayesian_robust_ate;
#[path = "bayesian_static_known_truth.rs"]
mod bayesian_static_known_truth;
#[path = "bayesian_static_mediation_conjugate_truth.rs"]
mod bayesian_static_mediation_conjugate_truth;
#[path = "bayesian_temporal_engineering.rs"]
mod bayesian_temporal_engineering;
#[path = "bayesian_temporal_glm_link_contrast_known_truth.rs"]
mod bayesian_temporal_glm_link_contrast_known_truth;
#[path = "bayesian_temporal_lagged_instrument_known_truth.rs"]
mod bayesian_temporal_lagged_instrument_known_truth;
#[path = "bayesian_temporal_mediation_validation_targets.rs"]
mod bayesian_temporal_mediation_validation_targets;
