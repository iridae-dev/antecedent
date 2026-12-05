//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "compiled_twins_randomized.rs"]
mod compiled_twins_randomized;
#[cfg(feature = "measurement-internal")]
#[path = "cross_world_edge_contrast.rs"]
mod cross_world_edge_contrast;
#[cfg(feature = "measurement-internal")]
#[path = "policy_python_parity.rs"]
mod policy_python_parity;
#[path = "posterior_boundaries_facade.rs"]
mod posterior_boundaries_facade;
#[path = "predictive_assessment_facade.rs"]
mod predictive_assessment_facade;
#[path = "provider_callbacks.rs"]
mod provider_callbacks;
#[path = "rank_drop_estimate.rs"]
mod rank_drop_estimate;
#[path = "recalc_adjusted.rs"]
mod recalc_adjusted;
#[path = "recalc_bayesian.rs"]
mod recalc_bayesian;
#[path = "recalc_design.rs"]
mod recalc_design;
#[path = "recalc_dr.rs"]
mod recalc_dr;
#[path = "recalc_static.rs"]
mod recalc_static;
#[path = "recalc_temporal.rs"]
mod recalc_temporal;
