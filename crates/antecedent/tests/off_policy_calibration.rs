//! Fixed off-policy interval.
//!
//! Four logged returns, weights 8/5 and 2/5, have mean 4 and standard error
//! `sqrt(56/75)`. The published Wald limits match that hand interval.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::Study;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, EvaluationLimits,
    EvidenceLedger, FiniteSequentialModel, HistoryKey, LoggedStep, LoggedTrajectory,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::contract_section::CalibrationStatus;

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const Z: f64 = 1.959_963_984_540_054;
const MEAN: f64 = 4.0;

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

#[doc = "antecedent-calibration-group 2035 once"]
#[doc = "antecedent-calibration-assay capability:sequential_evaluation.policy_evaluation sequential_evaluation.policy_evaluation.off_policy.1 cov.sequential_off_policy.not_applicable.frequentist.none.l95.four_returns_match_the_wald_interval.v2_validation_not_applicable.weighted_returns"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn four_returns_match_the_wald_interval() {
    let test = "four_returns_match_the_wald_interval";
    let unit = "sequential_evaluation.policy_evaluation";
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
    for returned in map_replicates(n_sim(), |_| {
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
        vec![
            estimate.ordinary,
            estimate.uncalibrated_standard_error.unwrap(),
            interval.lower,
            interval.upper,
            f64::from(interval.calibration.status == CalibrationStatus::NotMeasured),
        ]
    }) {
        let expected = [MEAN, hand_se, lower, upper, 1.0];
        let matched = returned.len() == expected.len()
            && returned.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
        assert!(matched, "wald interval: {returned:?} vs {expected:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_1e-12_of_the_hand_wald_interval");
}
