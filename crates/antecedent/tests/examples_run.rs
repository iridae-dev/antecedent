//! Runs every `examples/rust` example as a test.
//!
//! Each example keeps a `pub fn run()` beside its `fn main()`; the test includes the file
//! and calls it, so an example that panics, or whose own assertion against the
//! simulation's truth fails, fails the suite instead of surviving until a reader runs it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/ate_quickstart.rs"]
mod ate_quickstart;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/feedback_three_questions.rs"]
mod feedback_three_questions;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/causal_state_workflow.rs"]
mod causal_state_workflow;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/class_preserving_cpdag.rs"]
mod class_preserving_cpdag;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/discover_then_estimate.rs"]
mod discover_then_estimate;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/gcm_do.rs"]
mod gcm_do;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/identify_only.rs"]
mod identify_only;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/manufacturing_temporal.rs"]
mod manufacturing_temporal;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/prior_bank_surveys.rs"]
mod prior_bank_surveys;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/propensity_weighting.rs"]
mod propensity_weighting;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/rank_designs.rs"]
mod rank_designs;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/shared_exogenous_counterfactual.rs"]
mod shared_exogenous_counterfactual;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/sales_spreadsheet_e2e.rs"]
mod sales_spreadsheet_e2e;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/sequential_bayes.rs"]
mod sequential_bayes;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/staged_static_kinds.rs"]
mod staged_static_kinds;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/temporal_response_curve.rs"]
mod temporal_response_curve;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/transport_exact.rs"]
mod transport_exact;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/transport_meta_grid.rs"]
mod transport_meta_grid;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/transport_statistical.rs"]
mod transport_statistical;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/intervention_programs.rs"]
mod intervention_programs;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[cfg(all(feature = "ml-gbdt", feature = "ml-forest"))]
#[path = "../../../examples/rust/mechanism_selection.rs"]
mod mechanism_selection;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/graph_falsification.rs"]
mod graph_falsification;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/noise_replay.rs"]
mod noise_replay;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/intrinsic_influence.rs"]
mod intrinsic_influence;

#[allow(
    dead_code,
    reason = "the example keeps its own `main`, which this test never calls; only `run` is used"
)]
#[path = "../../../examples/rust/reference_host.rs"]
mod reference_host;

#[test]
fn example_transport_exact_runs() {
    antecedent::evidence_unit!("capability", "structural.exact_law_transport");
    transport_exact::run().unwrap();
}

#[allow(dead_code, reason = "the example suite calls run directly")]
#[path = "../../../examples/rust/compare_intervention_schedules.rs"]
mod compare_intervention_schedules;

#[allow(dead_code, reason = "the example suite calls run directly")]
#[path = "../../../examples/rust/delayed_entry_incidence.rs"]
mod delayed_entry_incidence;
