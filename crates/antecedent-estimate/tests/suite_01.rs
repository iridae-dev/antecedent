//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "bayesian_robust_ate_measurement.rs"]
mod bayesian_robust_ate_measurement;
#[path = "cluster_dml_known_truth.rs"]
mod cluster_dml_known_truth;
