//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "choice_inference_result_artifact.rs"]
mod choice_inference_result_artifact;
#[path = "compact_export.rs"]
mod compact_export;
#[path = "cross_surface_joint_law.rs"]
mod cross_surface_joint_law;
#[path = "distribution_artifact.rs"]
mod distribution_artifact;
#[path = "distribution_meanings.rs"]
mod distribution_meanings;
