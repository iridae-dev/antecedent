//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "joint_law_propagation_artifact.rs"]
mod joint_law_propagation_artifact;
#[path = "transport_handoff_provider_trust.rs"]
mod transport_handoff_provider_trust;
