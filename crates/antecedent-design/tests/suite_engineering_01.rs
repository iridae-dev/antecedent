//! Engineering integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "accepted_preferences.rs"]
mod accepted_preferences;
#[path = "adaptive_policy_search.rs"]
mod adaptive_policy_search;
#[path = "adaptive_policy_search_engineering.rs"]
mod adaptive_policy_search_engineering;
#[path = "artifact_compat_inherited.rs"]
mod artifact_compat_inherited;
#[path = "artifact_compat_sequential_reliability_golden.rs"]
mod artifact_compat_sequential_reliability_golden;
#[path = "cells_01_finite_program_search.rs"]
mod cells_01_finite_program_search;
#[path = "certified_program_search_reference.rs"]
mod certified_program_search_reference;
#[path = "choice_record.rs"]
mod choice_record;
#[path = "cohort_decision_input.rs"]
mod cohort_decision_input;
#[path = "composition_boundary.rs"]
mod composition_boundary;
#[path = "composition_bridge_nodes.rs"]
mod composition_bridge_nodes;
#[path = "composition_bundle.rs"]
mod composition_bundle;
#[path = "composition_bundle_exact.rs"]
mod composition_bundle_exact;
#[path = "composition_bundle_exact_engineering.rs"]
mod composition_bundle_exact_engineering;
#[path = "composition_exact.rs"]
mod composition_exact;
#[path = "composition_exact_engineering.rs"]
mod composition_exact_engineering;
#[path = "coordinate_parity.rs"]
mod coordinate_parity;
#[path = "cross_surface_bundle.rs"]
mod cross_surface_bundle;
#[path = "cross_surface_decision.rs"]
mod cross_surface_decision;
#[path = "decision_adapters_engineering.rs"]
mod decision_adapters_engineering;
#[path = "decision_artifact.rs"]
mod decision_artifact;
#[path = "decision_contract_eval.rs"]
mod decision_contract_eval;
#[path = "decision_exact.rs"]
mod decision_exact;
#[path = "decision_exact_engineering.rs"]
mod decision_exact_engineering;
#[path = "decision_exact_reference.rs"]
mod decision_exact_reference;
#[path = "decision_mean_source.rs"]
mod decision_mean_source;
#[path = "decision_reliability_candidate_counts.rs"]
mod decision_reliability_candidate_counts;
#[path = "decision_reliability_engineering.rs"]
mod decision_reliability_engineering;
#[path = "decision_reliability_producers.rs"]
mod decision_reliability_producers;
#[path = "decision_reliability_reference.rs"]
mod decision_reliability_reference;
#[path = "decision_reliability_resources.rs"]
mod decision_reliability_resources;
#[path = "decision_robust_artifact.rs"]
mod decision_robust_artifact;
#[path = "decision_robustness.rs"]
mod decision_robustness;
