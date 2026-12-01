//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "inverse_forward_sources_facade.rs"]
mod inverse_forward_sources_facade;
#[path = "joint_law_propagation_facade.rs"]
mod joint_law_propagation_facade;
#[path = "joint_sensitivity_lifecycle.rs"]
mod joint_sensitivity_lifecycle;
#[path = "learned_continuous_lifecycle.rs"]
mod learned_continuous_lifecycle;
#[path = "longitudinal_regime_route.rs"]
mod longitudinal_regime_route;
#[path = "manufacturing_temporal.rs"]
mod manufacturing_temporal;
#[path = "mapped_posterior_transfer.rs"]
mod mapped_posterior_transfer;
#[path = "multi_source_acceptance.rs"]
mod multi_source_acceptance;
#[path = "native_claims.rs"]
mod native_claims;
#[path = "nested_counterfactual_route_evidence.rs"]
mod nested_counterfactual_route_evidence;
#[path = "numeric_pins.rs"]
mod numeric_pins;
#[path = "observation_query_facade.rs"]
mod observation_query_facade;
#[path = "pag_admg_numeric_pins.rs"]
mod pag_admg_numeric_pins;
#[path = "pag_identified_envelope_numeric_pins.rs"]
mod pag_identified_envelope_numeric_pins;
#[path = "panel_did_interval_calibration.rs"]
mod panel_did_interval_calibration;
