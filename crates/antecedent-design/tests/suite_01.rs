//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "composition_verifiers.rs"]
mod composition_verifiers;
#[path = "decision_acceptance.rs"]
mod decision_acceptance;
#[path = "decision_adapters.rs"]
mod decision_adapters;
#[path = "decision_reliability.rs"]
mod decision_reliability;
#[path = "decision_reliability_intervals.rs"]
mod decision_reliability_intervals;
#[path = "decision_reliability_producers.rs"]
mod decision_reliability_producers;
#[path = "decision_transported_source.rs"]
mod decision_transported_source;
#[path = "design_oracle.rs"]
mod design_oracle;
#[path = "evsi.rs"]
mod evsi;
#[path = "inverse_forward_source.rs"]
mod inverse_forward_source;
#[path = "inverse_observational_scenarios.rs"]
mod inverse_observational_scenarios;
#[path = "inverse_query.rs"]
mod inverse_query;
