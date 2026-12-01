//! Engineering tests of the surface `sequential_off_policy_interval_calibration.rs` covers. `sequential_off_policy_interval_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "bounded simulation sizes and small indices"
)]

#[path = "../../antecedent/tests/common/calibration.rs"]
mod calibration;

use antecedent_contract::evidence_ledger::EvidenceLedger;
use antecedent_core::ExecutionContext;
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    FiniteSequentialModel, HistoryKey, LoggedStep, LoggedTrajectory, evaluate_off_policy,
};

const LEFT: usize = 0;
const RIGHT: usize = 1;
const LOGGING_LEFT: f64 = 0.5;
const TARGET_LEFT: f64 = 0.8;
const LEFT_MEAN: f64 = 2.0;
const RIGHT_MEAN: f64 = 6.0;

/// The target policy's known value: `0.8 * 2 + 0.2 * 6`.
const TRUTH: f64 = TARGET_LEFT * LEFT_MEAN + (1.0 - TARGET_LEFT) * RIGHT_MEAN;

fn model() -> FiniteSequentialModel {
    let commit = |label: &str| ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: vec![0.0, 0.0],
        delayed: None,
    };
    FiniteSequentialModel {
        label: "two_commits".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: vec!["sound".into(), "faulty".into()],
        initial: vec![0.5, 0.5],
        horizon: 1,
        actions: vec![commit("left"), commit("right")],
        terminal_utility: vec![0.0, 0.0],
        censoring: CensoringRule::Refuse,
        resource_budget: None,
        stopping: Vec::new(),
        support: ActionSupport::everywhere(2),
    }
}

fn policy(version: &str, left: f64, right: f64) -> ContingentPolicy {
    ContingentPolicy::new(version)
        .decide_stochastic(HistoryKey::root(), vec![(LEFT, left), (RIGHT, right)])
        .unwrap()
}

fn trajectory(id: String, action: usize, outcome: f64) -> LoggedTrajectory {
    LoggedTrajectory {
        id,
        steps: vec![LoggedStep { action, observation: None, assignment_probability: LOGGING_LEFT }],
        outcome_utility: outcome,
    }
}

/// The interval limits of the off-policy evaluation of `log`, or `None` when it is refused or
/// publishes no interval.
fn evaluate(log: &[LoggedTrajectory], seed: u64) -> Option<(f64, Option<(f64, f64)>)> {
    let estimate = evaluate_off_policy(
        &model(),
        &policy("target_v1", TARGET_LEFT, 1.0 - TARGET_LEFT),
        &policy("logging_v1", LOGGING_LEFT, 1.0 - LOGGING_LEFT),
        log,
        &mut EvidenceLedger::new(),
        EvaluationLimits::default(),
        &ExecutionContext::for_tests(seed),
    )
    .ok()?;
    Some((estimate.ordinary, estimate.interval.map(|interval| (interval.lower, interval.upper))))
}

#[test]
fn the_known_value_is_the_importance_weighted_estimate_of_the_balanced_pair() {
    let log = [trajectory("a".into(), LEFT, LEFT_MEAN), trajectory("b".into(), RIGHT, RIGHT_MEAN)];
    let (estimate, _) = evaluate(&log, 1).expect("the evaluation runs");
    assert!((estimate - TRUTH).abs() < 1e-12, "{estimate} vs {TRUTH}");
    assert!((TRUTH - 2.8).abs() < 1e-12);
}

