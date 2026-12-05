//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "predictive_score_interval_facade.rs"]
mod predictive_score_interval_facade;
#[path = "preference_decision_class_weighting.rs"]
mod preference_decision_class_weighting;
#[path = "preference_decision_compiled_chain_binding.rs"]
mod preference_decision_compiled_chain_binding;
#[path = "preference_decision_compiled_design.rs"]
mod preference_decision_compiled_design;
#[path = "preference_decision_compiled_joint_law.rs"]
mod preference_decision_compiled_joint_law;
#[path = "preference_decision_compiled_unit_keys.rs"]
mod preference_decision_compiled_unit_keys;
#[path = "z_transport_repair.rs"]
mod z_transport_repair;
#[path = "z_transport_surrogate_measurement.rs"]
mod z_transport_surrogate_measurement;
