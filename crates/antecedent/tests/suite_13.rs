//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "declared_law_decision_reference.rs"]
mod declared_law_decision_reference;
#[path = "law_reconciliation_reference.rs"]
mod law_reconciliation_reference;
#[path = "nowcast_kalman_reference.rs"]
mod nowcast_kalman_reference;
#[path = "target_native_validation.rs"]
mod target_native_validation;
#[path = "two_step_posterior_reference.rs"]
mod two_step_posterior_reference;
#[path = "white_innovation_posterior_construction.rs"]
mod white_innovation_posterior_construction;
