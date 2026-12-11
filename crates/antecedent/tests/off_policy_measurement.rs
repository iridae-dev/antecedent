//! Fixed off-policy interval.
//!
//! Four logged returns, weights 8/5 and 2/5, have mean 4 and standard error
//! `sqrt(56/75)`. The published Wald limits match that hand interval.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::Study;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    EvidenceLedger, FiniteSequentialModel, HistoryKey, LoggedStep, LoggedTrajectory,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::contract_section::CalibrationStatus;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed, unit_uniform,
};

const LEVEL: f64 = 0.95;
const Z: f64 = 1.959_963_984_540_054;
const MEAN: f64 = 4.0;
const LOGGING_LEFT: f64 = 0.5;
const TARGET_LEFT: f64 = 0.8;
const LEFT_MEAN: f64 = 2.0;
const RIGHT_MEAN: f64 = 6.0;
const BASE_TRAJECTORIES: usize = 200;
const SEED_BASE: u64 = 0x0FFA_0001;

/// The target policy's known value: `0.8 * 2 + 0.2 * 6`.
const TRUTH: f64 = TARGET_LEFT * LEFT_MEAN + (1.0 - TARGET_LEFT) * RIGHT_MEAN;

fn commit(label: &str) -> ActionSpec {
    ActionSpec {
        label: label.into(),
        role: ActionRole::Commit,
        utility_cost: 0.0,
        resource_use: 0.0,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        channel: None,
        immediate_utility: vec![0.0, 0.0],
        delayed: None,
    }
}

fn model() -> FiniteSequentialModel {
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
        .decide_stochastic(HistoryKey::root(), vec![(0, left), (1, right)])
        .unwrap()
}

fn trajectory(id: &str, action: usize, outcome: f64) -> LoggedTrajectory {
    LoggedTrajectory {
        id: id.into(),
        steps: vec![LoggedStep { action, observation: None, assignment_probability: 0.5 }],
        outcome_utility: outcome,
    }
}

#[doc = "antecedent-measurement-group 2035 once"]
#[doc = "antecedent-measurement-assay capability:structural.sequential_policy_evaluation sequential_evaluation.policy_evaluation.off_policy.1 cov.sequential_off_policy.not_applicable.frequentist.none.l95.four_returns_match_the_wald_interval.v2_validation_not_applicable.weighted_returns"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn four_returns_match_the_wald_interval() {
    let test = "four_returns_match_the_wald_interval";
    let unit = "structural.sequential_policy_evaluation";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "four_logged_returns", interval: "none" },
        LEVEL,
    )
    .labelled("weighted_returns")
    .measures("capability", unit)
    .for_product("sequential_evaluation.policy_evaluation.off_policy.1");
    let construction = Construction {
        query: "SequentialOffPolicy".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 4,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let hand_se = (56.0_f64 / 75.0).sqrt();
    let lower = MEAN - Z * hand_se;
    let upper = MEAN + Z * hand_se;
    let ctx = ExecutionContext::for_tests(3);
    let log = vec![
        trajectory("l1", 0, 2.0),
        trajectory("l2", 0, 4.0),
        trajectory("r1", 1, 6.0),
        trajectory("r2", 1, 10.0),
    ];
    let estimate = Study::compile_evaluate_off_policy(
        model(),
        policy("target_v1", 0.8, 0.2),
        policy("logging_v1", 0.5, 0.5),
        log,
        EvaluationLimits::default(),
        &ctx,
    )
    .unwrap()
    .evaluate(&mut EvidenceLedger::new(), &ctx)
    .unwrap();
    let interval = estimate.interval.expect("an interval above one trajectory");
    let returned = vec![
        estimate.ordinary,
        estimate.uncalibrated_standard_error.unwrap(),
        interval.lower,
        interval.upper,
        f64::from(interval.calibration.status == CalibrationStatus::NotMeasured),
    ];
    let expected = [MEAN, hand_se, lower, upper, 1.0];
    let matched = returned.len() == expected.len()
        && returned.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
    assert!(matched, "wald interval: {returned:?} vs {expected:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("within_1e-12_of_the_hand_wald_interval");
}

/// One simulated log of `n` trajectories drawn from the logging policy.
fn simulated_log(n: usize, seed: u64) -> Vec<LoggedTrajectory> {
    let mut noise = gaussian(seed);
    (0..n as u64)
        .map(|i| {
            let left = unit_uniform(stream_seed(seed, i)) < LOGGING_LEFT;
            let (action, mean) = if left { (0, LEFT_MEAN) } else { (1, RIGHT_MEAN) };
            trajectory(&format!("traj-{i}"), action, mean + noise())
        })
        .collect()
}

/// The Wald limits the facade publishes for `log`, or `None` when it refuses or publishes no
/// interval.
fn published_limits(log: Vec<LoggedTrajectory>, seed: u64) -> Option<(f64, f64)> {
    let ctx = ExecutionContext::for_tests(seed);
    let estimate = Study::compile_evaluate_off_policy(
        model(),
        policy("target_v1", TARGET_LEFT, 1.0 - TARGET_LEFT),
        policy("logging_v1", LOGGING_LEFT, 1.0 - LOGGING_LEFT),
        log,
        EvaluationLimits::default(),
        &ctx,
    )
    .ok()?
    .evaluate(&mut EvidenceLedger::new(), &ctx)
    .ok()?;
    estimate.interval.map(|interval| (interval.lower, interval.upper))
}

/// Coverage of the published importance-weighted Wald interval of the target policy value.
///
/// Design: one decision between two commit actions, `left` and `right`. The logging policy
/// picks `left` with probability `1/2` and the target policy with probability `4/5`, both
/// declared in source; each logged step carries the logging probability `1/2`. A `left` return
/// is `N(2, 1)` and a `right` return is `N(6, 1)`. Each replicate logs `n` iid trajectories,
/// `n` on the three-point grid around 200, and `n_sim()` replicates are drawn.
///
/// Truth: the target policy's value is `0.8 * 2 + 0.2 * 6 = 2.8`. The importance weights are
/// `8/5` on `left` and `2/5` on `right`, so `E[w G] = 0.5 * 1.6 * 2 + 0.5 * 0.4 * 6 = 2.8`,
/// the expectation of the target policy under the logging law; the weighted returns have
/// finite variance, so the Wald interval is asymptotically exact.
///
/// Scored: whether the interval limits from `evaluate_off_policy`, reached through
/// `Study::compile_evaluate_off_policy`, cover `2.8`. A refusal or a missing interval is a
/// skip and counts as a miss, never a free pass.
#[doc = "antecedent-measurement-group 2733 grid"]
#[doc = "antecedent-measurement-assay capability:structural.sequential_policy_evaluation sequential_evaluation.policy_evaluation.off_policy.1 cov.sequential_off_policy.not_applicable.frequentist.wald_normal.l95.off_policy_wald_interval_covers_the_target_value.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn off_policy_wald_interval_covers_the_target_value() {
    let n = grid_n(BASE_TRAJECTORIES);
    let unit = "structural.sequential_policy_evaluation";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "off_policy_wald_interval_covers_the_target_value",
            dgp: "two_action_gaussian_returns_known_target_value",
            interval: "wald_normal",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("sequential_evaluation.policy_evaluation.off_policy.1");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(SEED_BASE + rep);
        published_limits(simulated_log(n, seed), seed)
    });
    for run in runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "SequentialOffPolicy".into(),
                graph_class: "NotApplicable".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Frequentist".into(),
                estimator: String::new(),
                interval_method: "wald_normal".into(),
                se_kind: String::new(),
                dependence: "iid".into(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".into(),
                reported_level: LEVEL,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(interval), TRUTH);
    }
    tally.assert();
}
