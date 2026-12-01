//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by scripts/consolidate_tests.py.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_policy_search.rs"]
mod adaptive_policy_search;
#[path = "choice_record_reference.rs"]
mod choice_record_reference;
#[path = "evidence_plan.rs"]
mod evidence_plan;
#[path = "preference_certified.rs"]
mod preference_certified;
#[path = "preference_choice_model.rs"]
mod preference_choice_model;
#[path = "preference_decision.rs"]
mod preference_decision;
#[path = "preference_decision_structural.rs"]
mod preference_decision_structural;
#[path = "preference_model_reference.rs"]
mod preference_model_reference;
#[path = "preference_set_learning.rs"]
mod preference_set_learning;
#[path = "preference_set_learning_reference.rs"]
mod preference_set_learning_reference;
#[path = "preference_shape_learning.rs"]
mod preference_shape_learning;
#[path = "prior_signal.rs"]
mod prior_signal;
#[path = "sensitivity_decision.rs"]
mod sensitivity_decision;
#[path = "sequential_evaluation.rs"]
mod sequential_evaluation;
#[path = "transport_sensitivity.rs"]
mod transport_sensitivity;
#[path = "transported_bridge.rs"]
mod transported_bridge;
#[path = "transported_evaluation.rs"]
mod transported_evaluation;
#[path = "transported_synthesis.rs"]
mod transported_synthesis;
