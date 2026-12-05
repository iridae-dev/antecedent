//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "conjugate_offset_reference.rs"]
mod conjugate_offset_reference;
#[path = "conjugate_refresh_oracle.rs"]
mod conjugate_refresh_oracle;
#[path = "incremental_ols_reference.rs"]
mod incremental_ols_reference;
#[path = "ols_refresh_contract.rs"]
mod ols_refresh_contract;
#[path = "ols_refresh_reference.rs"]
mod ols_refresh_reference;
#[path = "particle_filter_oracle.rs"]
mod particle_filter_oracle;
#[path = "refresh_families_oracle.rs"]
mod refresh_families_oracle;
#[path = "rolling_mechanism_oracle.rs"]
mod rolling_mechanism_oracle;
#[path = "scenario_refresh_designs.rs"]
mod scenario_refresh_designs;
#[path = "state_incremental_particle_graph_score_reference.rs"]
mod state_incremental_particle_graph_score_reference;
