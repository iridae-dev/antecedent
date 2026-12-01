//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "rollout_artifact.rs"]
mod rollout_artifact;
#[path = "sample_split_analysis_facade.rs"]
mod sample_split_analysis_facade;
#[path = "sample_split_effect_facade.rs"]
mod sample_split_effect_facade;
#[path = "sample_split_parent_set_effect_facade.rs"]
mod sample_split_parent_set_effect_facade;
#[path = "scientific_artifact_facades.rs"]
mod scientific_artifact_facades;
#[path = "scientific_bridge_facade.rs"]
mod scientific_bridge_facade;
#[path = "scientific_bridge_interval_facade.rs"]
mod scientific_bridge_interval_facade;
#[path = "selective_discovery_facade.rs"]
mod selective_discovery_facade;
#[path = "short_series_measurement.rs"]
mod short_series_measurement;
#[path = "smoothed_dose_lifecycle.rs"]
mod smoothed_dose_lifecycle;
#[path = "smoothed_dose_posterior_facade.rs"]
mod smoothed_dose_posterior_facade;
#[path = "source_projection.rs"]
mod source_projection;
#[path = "specification_conformance.rs"]
mod specification_conformance;
#[path = "staged_attribution_transport_interference.rs"]
mod staged_attribution_transport_interference;
#[path = "survival_route.rs"]
mod survival_route;
#[path = "temporal_admg_route_evidence.rs"]
mod temporal_admg_route_evidence;
#[path = "temporal_attribution_route_evidence.rs"]
mod temporal_attribution_route_evidence;
#[path = "temporal_class_bayesian_envelope.rs"]
mod temporal_class_bayesian_envelope;
#[path = "temporal_class_envelope_numeric_pins.rs"]
mod temporal_class_envelope_numeric_pins;
