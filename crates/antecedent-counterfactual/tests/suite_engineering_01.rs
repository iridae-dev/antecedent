//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "abduction_action_prediction_reference.rs"]
mod abduction_action_prediction_reference;
#[path = "capability_matrix_registry.rs"]
mod capability_matrix_registry;
#[path = "cross_world_execution_engineering.rs"]
mod cross_world_execution_engineering;
#[path = "cross_world_execution_sampled_and_interval_readings.rs"]
mod cross_world_execution_sampled_and_interval_readings;
#[path = "cross_world_execution_temporal_engineering.rs"]
mod cross_world_execution_temporal_engineering;
#[path = "cross_world_execution_transported_row.rs"]
mod cross_world_execution_transported_row;
#[path = "finite_scm_readings_reference.rs"]
mod finite_scm_readings_reference;
#[path = "finite_scm_reference.rs"]
mod finite_scm_reference;
#[path = "noise_replay_abduction.rs"]
mod noise_replay_abduction;
#[path = "policy_routes.rs"]
mod policy_routes;
#[path = "temporal_cross_world.rs"]
mod temporal_cross_world;
#[path = "temporal_fixed_population_reference.rs"]
mod temporal_fixed_population_reference;
#[path = "transported_additive_reference.rs"]
mod transported_additive_reference;
#[path = "transported_path_specific_engineering.rs"]
mod transported_path_specific_engineering;
#[path = "whole_path_uncertainty.rs"]
mod whole_path_uncertainty;
#[path = "whole_path_uncertainty_engineering.rs"]
mod whole_path_uncertainty_engineering;
