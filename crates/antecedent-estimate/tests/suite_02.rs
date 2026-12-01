//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "interference_observational_calibration.rs"]
mod interference_observational_calibration;
#[path = "interference_saturation_calibration.rs"]
mod interference_saturation_calibration;
#[path = "local_polynomial_ratio_calibration.rs"]
mod local_polynomial_ratio_calibration;
#[path = "longitudinal_g_formula_calibration.rs"]
mod longitudinal_g_formula_calibration;
#[path = "multiple_imputation.rs"]
mod multiple_imputation;
