//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "static_mixture_calibration_engineering.rs"]
mod static_mixture_calibration_engineering;
#[path = "static_route_input_boundaries.rs"]
mod static_route_input_boundaries;
#[path = "static_route_table_weights.rs"]
mod static_route_table_weights;
#[path = "statistical_transport_numeric.rs"]
mod statistical_transport_numeric;
#[cfg(feature = "calibration-internal")]
#[path = "structure_compiler_routes.rs"]
mod structure_compiler_routes;
#[path = "structure_prior_routes_engineering.rs"]
mod structure_prior_routes_engineering;
#[path = "structure_uncertainty_routes.rs"]
mod structure_uncertainty_routes;
#[path = "study_ranking_verified_unlocks_engineering.rs"]
mod study_ranking_verified_unlocks_engineering;
#[path = "supported_static_cells_engineering.rs"]
mod supported_static_cells_engineering;
#[path = "survival_graphless_facade_truth.rs"]
mod survival_graphless_facade_truth;
#[path = "survival_route_engineering.rs"]
mod survival_route_engineering;
#[path = "switchback_interval_route.rs"]
mod switchback_interval_route;
#[path = "synthetic_control_graphless_facade_truth.rs"]
mod synthetic_control_graphless_facade_truth;
#[path = "synthetic_control_route.rs"]
mod synthetic_control_route;
#[path = "synthetic_did_randomization_route.rs"]
mod synthetic_did_randomization_route;
#[path = "target_constructed_refuters.rs"]
mod target_constructed_refuters;
#[path = "target_native_validation_engineering.rs"]
mod target_native_validation_engineering;
#[path = "target_refuter_extensions.rs"]
mod target_refuter_extensions;
#[path = "temporal_admg_derivative.rs"]
mod temporal_admg_derivative;
#[path = "temporal_admg_derivative_known_truth_engineering.rs"]
mod temporal_admg_derivative_known_truth_engineering;
#[path = "temporal_admg_posterior.rs"]
mod temporal_admg_posterior;
#[path = "temporal_admg_route_evidence_engineering.rs"]
mod temporal_admg_route_evidence_engineering;
#[path = "temporal_attribution_block_bootstrap.rs"]
mod temporal_attribution_block_bootstrap;
#[path = "temporal_attribution_route_evidence_engineering.rs"]
mod temporal_attribution_route_evidence_engineering;
#[path = "temporal_class_bayesian_envelope_engineering.rs"]
mod temporal_class_bayesian_envelope_engineering;
#[path = "temporal_class_calibration_engineering.rs"]
mod temporal_class_calibration_engineering;
#[path = "temporal_class_derivative_known_truth_engineering.rs"]
mod temporal_class_derivative_known_truth_engineering;
#[path = "temporal_class_envelope_numeric_pins_engineering.rs"]
mod temporal_class_envelope_numeric_pins_engineering;
#[path = "temporal_class_observation.rs"]
mod temporal_class_observation;
#[path = "temporal_class_point_queries_engineering.rs"]
mod temporal_class_point_queries_engineering;
#[path = "temporal_class_posterior_engineering.rs"]
mod temporal_class_posterior_engineering;
#[path = "temporal_class_sequence_policies.rs"]
mod temporal_class_sequence_policies;
#[path = "temporal_conditional_effect_engineering.rs"]
mod temporal_conditional_effect_engineering;
#[path = "temporal_conditional_validation_truth_engineering.rs"]
mod temporal_conditional_validation_truth_engineering;
#[path = "temporal_counterfactual_posterior.rs"]
mod temporal_counterfactual_posterior;
#[path = "temporal_cross_world_effect_engineering.rs"]
mod temporal_cross_world_effect_engineering;
#[path = "temporal_dag_adjustment_known_truth.rs"]
mod temporal_dag_adjustment_known_truth;
#[path = "temporal_derivative_effect_engineering.rs"]
mod temporal_derivative_effect_engineering;
#[path = "temporal_derivative_refuter_known_truth_engineering.rs"]
mod temporal_derivative_refuter_known_truth_engineering;
#[path = "temporal_design_calibration_engineering.rs"]
mod temporal_design_calibration_engineering;
#[path = "temporal_design_graphless_facade_truth_engineering.rs"]
mod temporal_design_graphless_facade_truth_engineering;
#[path = "temporal_design_routes_engineering.rs"]
mod temporal_design_routes_engineering;
#[path = "temporal_facade_truth_engineering.rs"]
mod temporal_facade_truth_engineering;
#[path = "temporal_frequentist_engineering.rs"]
mod temporal_frequentist_engineering;
#[path = "temporal_glm_link_contrast_known_truth.rs"]
mod temporal_glm_link_contrast_known_truth;
#[path = "temporal_graph_posterior_derivative_known_truth_engineering.rs"]
mod temporal_graph_posterior_derivative_known_truth_engineering;
#[path = "temporal_incomplete_structure_parity.rs"]
mod temporal_incomplete_structure_parity;
#[cfg(feature = "calibration-internal")]
#[path = "temporal_interval_activation.rs"]
mod temporal_interval_activation;
#[path = "temporal_lagged_instrument_known_truth.rs"]
mod temporal_lagged_instrument_known_truth;
#[path = "temporal_lagged_instrument_route.rs"]
mod temporal_lagged_instrument_route;
#[path = "temporal_linear_prediction_truth_engineering.rs"]
mod temporal_linear_prediction_truth_engineering;
#[path = "temporal_mag_numeric.rs"]
mod temporal_mag_numeric;
#[path = "temporal_mediation_horizons_engineering.rs"]
mod temporal_mediation_horizons_engineering;
#[path = "temporal_mediator_set.rs"]
mod temporal_mediator_set;
#[path = "temporal_observation.rs"]
mod temporal_observation;
#[path = "temporal_observed_bayesian.rs"]
mod temporal_observed_bayesian;
#[path = "temporal_pag_mediation_engineering.rs"]
mod temporal_pag_mediation_engineering;
