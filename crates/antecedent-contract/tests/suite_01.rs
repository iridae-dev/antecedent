//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_design.rs"]
mod adaptive_design;
#[path = "callback_protocol.rs"]
mod callback_protocol;
#[path = "composition_verification.rs"]
mod composition_verification;
#[path = "interface_adapters.rs"]
mod interface_adapters;
#[path = "interface_contract.rs"]
mod interface_contract;
#[path = "scientific_bridge.rs"]
mod scientific_bridge;
#[path = "transport_revalidation.rs"]
mod transport_revalidation;
