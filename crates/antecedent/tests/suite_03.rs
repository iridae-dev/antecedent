//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "checked_temporal_graph_posterior_response_route_evidence.rs"]
mod checked_temporal_graph_posterior_response_route_evidence;
#[path = "checked_temporal_mediation_route_evidence.rs"]
mod checked_temporal_mediation_route_evidence;
#[path = "class_aware_conditional_numeric_pins.rs"]
mod class_aware_conditional_numeric_pins;
#[path = "class_posterior_ate.rs"]
mod class_posterior_ate;
#[path = "cluster_dml_retarget.rs"]
mod cluster_dml_retarget;
#[path = "composed_uncertainty_facade.rs"]
mod composed_uncertainty_facade;
#[path = "composition_facade.rs"]
mod composition_facade;
#[path = "composition_release_fixture.rs"]
mod composition_release_fixture;
#[path = "composition_verification_facade.rs"]
mod composition_verification_facade;
#[path = "cost_expansion_cells.rs"]
mod cost_expansion_cells;
#[path = "count_fitted_observation_facade.rs"]
mod count_fitted_observation_facade;
#[path = "counterfactual_id_lifecycle.rs"]
mod counterfactual_id_lifecycle;
#[path = "cpdag_ate_numeric_pins.rs"]
mod cpdag_ate_numeric_pins;
#[path = "data_modalities.rs"]
mod data_modalities;
