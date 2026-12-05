//! Consolidated integration tests: one binary for this group of files, each
//! included in place so its path, helpers and registry citations are unchanged.
//! Laid out by `scripts/consolidate_tests.py`.
#![allow(clippy::all, reason = "each included file carries its own lint scope")]
// consolidated-suite

#[path = "adaptive_inference_facade.rs"]
mod adaptive_inference_facade;
#[path = "adaptive_participant_acceptance.rs"]
mod adaptive_participant_acceptance;
#[path = "adaptive_participant_facade.rs"]
mod adaptive_participant_facade;
#[path = "admg_posterior_ate.rs"]
mod admg_posterior_ate;
#[path = "admg_posterior_response.rs"]
mod admg_posterior_response;
#[path = "batch_analyze_many.rs"]
mod batch_analyze_many;
#[path = "batch_retarget.rs"]
mod batch_retarget;
#[path = "batch_retarget_known_truth.rs"]
mod batch_retarget_known_truth;
#[path = "bayesian.rs"]
mod bayesian;
#[path = "bayesian_functional_routes.rs"]
mod bayesian_functional_routes;
#[path = "bayesian_iv_rd_staged.rs"]
mod bayesian_iv_rd_staged;
#[path = "bayesian_randomized_routes.rs"]
mod bayesian_randomized_routes;
#[path = "bayesian_trial_transport.rs"]
mod bayesian_trial_transport;
#[path = "joint_panel_workflow.rs"]
mod joint_panel_workflow;
#[path = "measurement_binding.rs"]
mod measurement_binding;
