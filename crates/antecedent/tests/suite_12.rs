//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "mechanism_refit_bootstrap_construction.rs"]
mod mechanism_refit_bootstrap_construction;
#[path = "missing_imputation_estimator_families.rs"]
mod missing_imputation_estimator_families;
#[path = "study_ranking_verified_unlocks.rs"]
mod study_ranking_verified_unlocks;
