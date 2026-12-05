//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "interference_observational_measurement.rs"]
mod interference_observational_measurement;
#[path = "interference_saturation_measurement.rs"]
mod interference_saturation_measurement;
#[path = "local_polynomial_ratio_measurement.rs"]
mod local_polynomial_ratio_measurement;
#[path = "longitudinal_g_formula_measurement.rs"]
mod longitudinal_g_formula_measurement;
#[path = "multiple_imputation.rs"]
mod multiple_imputation;
