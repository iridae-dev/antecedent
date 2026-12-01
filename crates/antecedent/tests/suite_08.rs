//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "temporal_class_point_queries.rs"]
mod temporal_class_point_queries;
#[path = "temporal_class_posterior.rs"]
mod temporal_class_posterior;
#[path = "temporal_conditional_effect.rs"]
mod temporal_conditional_effect;
#[path = "temporal_cross_world_effect.rs"]
mod temporal_cross_world_effect;
#[path = "temporal_derivative_effect.rs"]
mod temporal_derivative_effect;
#[path = "temporal_linear_prediction_truth.rs"]
mod temporal_linear_prediction_truth;
#[path = "temporal_mediation_horizons.rs"]
mod temporal_mediation_horizons;
#[path = "transport_grid_missing_evidence.rs"]
mod transport_grid_missing_evidence;
#[path = "transport_revalidation_facade.rs"]
mod transport_revalidation_facade;
#[path = "transport_scenarios_conditional.rs"]
mod transport_scenarios_conditional;
#[path = "transported_measurement_facade.rs"]
mod transported_measurement_facade;
#[path = "transported_mechanism_facade.rs"]
mod transported_mechanism_facade;
#[path = "whole_path_account_facade.rs"]
mod whole_path_account_facade;
