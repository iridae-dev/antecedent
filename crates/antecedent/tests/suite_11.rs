//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "continuous_measurement_facade.rs"]
mod continuous_measurement_facade;
#[path = "data_diagnostics.rs"]
mod data_diagnostics;
#[path = "descriptive_fallback.rs"]
mod descriptive_fallback;
#[path = "experiment_planning.rs"]
mod experiment_planning;
#[path = "flagship_shared_parameter.rs"]
mod flagship_shared_parameter;
#[path = "joint_horizon_block_weight_construction.rs"]
mod joint_horizon_block_weight_construction;
