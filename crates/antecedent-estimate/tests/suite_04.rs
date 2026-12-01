//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "z_transport_c_factor_exchange.rs"]
mod z_transport_c_factor_exchange;
#[path = "z_transport_sequential_exchange.rs"]
mod z_transport_sequential_exchange;
