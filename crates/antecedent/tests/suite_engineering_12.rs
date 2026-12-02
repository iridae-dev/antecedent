//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "temporal_parent_adjustment.rs"]
mod temporal_parent_adjustment;
#[path = "temporal_point_uncertainty.rs"]
mod temporal_point_uncertainty;
#[path = "temporal_prior_transfer.rs"]
mod temporal_prior_transfer;
#[cfg(feature = "calibration-internal")]
#[path = "temporal_recalc_calibration_engineering.rs"]
mod temporal_recalc_calibration_engineering;
#[path = "temporal_response_calibration_engineering.rs"]
mod temporal_response_calibration_engineering;
#[path = "temporal_response_dose_identification.rs"]
mod temporal_response_dose_identification;
#[path = "temporal_response_facade_engineering.rs"]
mod temporal_response_facade_engineering;
#[path = "temporal_response_observation_adjusted_reference.rs"]
mod temporal_response_observation_adjusted_reference;
#[path = "temporal_response_redundancy.rs"]
mod temporal_response_redundancy;
#[path = "temporal_route_support_rows.rs"]
mod temporal_route_support_rows;
#[path = "temporal_routes_calibration_engineering.rs"]
mod temporal_routes_calibration_engineering;
#[path = "temporal_scenario_boundaries.rs"]
mod temporal_scenario_boundaries;
#[path = "temporal_sequential_gcomp_class_known_truth.rs"]
mod temporal_sequential_gcomp_class_known_truth;
#[path = "temporal_soft_mean_mechanisms.rs"]
mod temporal_soft_mean_mechanisms;
#[path = "temporal_treatment_score_product.rs"]
mod temporal_treatment_score_product;
#[path = "temporal_window_route_evidence_engineering.rs"]
mod temporal_window_route_evidence_engineering;
#[path = "tier_diagnostics.rs"]
mod tier_diagnostics;
#[path = "tier_diagnostics_exact_engineering.rs"]
mod tier_diagnostics_exact_engineering;
#[path = "tiered_bayesian.rs"]
mod tiered_bayesian;
#[path = "tiered_known_truth.rs"]
mod tiered_known_truth;
#[path = "transport_grid_missing_evidence_engineering.rs"]
mod transport_grid_missing_evidence_engineering;
#[path = "transport_interference_cell_evidence_engineering.rs"]
mod transport_interference_cell_evidence_engineering;
#[path = "transport_revalidation_facade.rs"]
mod transport_revalidation_facade;
#[path = "transport_revalidation_facade_engineering.rs"]
mod transport_revalidation_facade_engineering;
#[path = "transport_scenarios.rs"]
mod transport_scenarios;
#[path = "transport_scenarios_conditional_engineering.rs"]
mod transport_scenarios_conditional_engineering;
#[path = "transport_sensitivity_facade.rs"]
mod transport_sensitivity_facade;
#[path = "transport_standing_facade.rs"]
mod transport_standing_facade;
#[path = "transport_weighted_target.rs"]
mod transport_weighted_target;
#[path = "transport_weighted_target_calibration.rs"]
mod transport_weighted_target_calibration;
#[path = "transported_cohort_facade.rs"]
mod transported_cohort_facade;
#[path = "transported_constructors_facade.rs"]
mod transported_constructors_facade;
#[path = "transported_counterfactual_facade.rs"]
mod transported_counterfactual_facade;
#[path = "transported_decision_facade.rs"]
mod transported_decision_facade;
#[path = "transported_measurement_facade_engineering.rs"]
mod transported_measurement_facade_engineering;
#[path = "transported_mechanism_facade_engineering.rs"]
mod transported_mechanism_facade_engineering;
#[path = "treatment_score_product.rs"]
mod treatment_score_product;
#[path = "trial_ipw_decision_reference_engineering.rs"]
mod trial_ipw_decision_reference_engineering;
#[path = "typed_transported_mechanism_facade_engineering.rs"]
mod typed_transported_mechanism_facade_engineering;
#[path = "typed_transported_mechanism_interval_calibration_engineering.rs"]
mod typed_transported_mechanism_interval_calibration_engineering;
#[path = "unavailable_a_declarations_engineering.rs"]
mod unavailable_a_declarations_engineering;
#[path = "unavailable_b_measurement_route_declarations.rs"]
mod unavailable_b_measurement_route_declarations;
#[path = "unavailable_b_static_panel_refusals.rs"]
mod unavailable_b_static_panel_refusals;
#[path = "unavailable_b_static_temporal_refusals.rs"]
mod unavailable_b_static_temporal_refusals;
#[path = "unsupported_design_routes.rs"]
mod unsupported_design_routes;
#[path = "unsupported_refuter_states_and_mechanism_bootstrap.rs"]
mod unsupported_refuter_states_and_mechanism_bootstrap;
#[path = "weighted_interval_calibration_engineering.rs"]
mod weighted_interval_calibration_engineering;
#[path = "weighted_route_boundary.rs"]
mod weighted_route_boundary;
#[path = "weighted_target_effect_calibration_engineering.rs"]
mod weighted_target_effect_calibration_engineering;
#[path = "weighted_target_effect_engineering.rs"]
mod weighted_target_effect_engineering;
#[path = "weighted_target_transport_calibration_engineering.rs"]
mod weighted_target_transport_calibration_engineering;
#[path = "weighted_target_trial_transport_engineering.rs"]
mod weighted_target_trial_transport_engineering;
#[path = "white_innovation_route.rs"]
mod white_innovation_route;
#[path = "whole_path_account_facade_engineering.rs"]
mod whole_path_account_facade_engineering;
#[path = "workspace_invariants.rs"]
mod workspace_invariants;
#[path = "z_transport_known_truth_engineering.rs"]
mod z_transport_known_truth_engineering;
#[path = "z_transport_repair_engineering.rs"]
mod z_transport_repair_engineering;
