//! Numerical agreement of the inspection-tree policy values with the hand enumeration.
//!
//! The ten policies and their values are the cases in
//! `sequential_evaluation.rs::exact_values_match_hand_computation_and_the_independent_oracle`.
//! The rollout record is the same tree, within five Monte Carlo standard errors of those
//! values, which is the tolerance that fixture already uses. Neither record is a coverage
//! study over a range of populations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;

use antecedent::analysis::Study;
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, DelayedOutcome,
    EvaluationLimits, FiniteSequentialModel, HistoryKey, HistoryStep, ObservationChannel,
    RolloutConfig, StoppingBoundary,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "sequential_policy_matches_the_fixture";
const WAIT: usize = 0;
const INSPECT: usize = 1;
const SHIP: usize = 2;
const REPAIR: usize = 3;
const PILOT: usize = 4;
const NEGATIVE: usize = 0;
const ALARM: usize = 1;
const IDENTITY: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

type History = Vec<(usize, usize)>;
type Table = BTreeMap<History, Vec<(usize, f64)>>;

fn score(
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> (Vec<f64>, Vec<(f64, f64)>) + Sync,
    criterion: &'static str,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", "structural.sequential_policy_evaluation")
            .for_product(product);
    let construction = Construction {
        query: query.into(),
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
        unit: Some("capability\tstructural.sequential_policy_evaluation".to_owned()),
    };
    let scope = ScopeFacts {
        row_count: 1,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let (returned, truth) = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(&truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture(criterion);
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn model() -> FiniteSequentialModel {
    let states = vec!["sound".to_owned(), "faulty".to_owned()];
    let inspect = ObservationChannel {
        measurement: MeasurementModel {
            model_id: "inspection_alarm".into(),
            route: MeasurementRoute::ProbabilisticCategorical,
            indicator: MeasurementVariable {
                id: "alarm".into(),
                kind: MeasurementKind::ProbabilisticFeatureAssignment,
                units: "category".into(),
            },
            construct: MeasurementVariable {
                id: "unit_condition".into(),
                kind: MeasurementKind::LatentScientific,
                units: "category".into(),
            },
            binding: MeasurementBinding {
                population_id: "plant_a".into(),
                regime_id: "operations".into(),
                arm: ArmBinding::AllArms,
            },
            structure: ErrorStructure::NonDifferential,
            parameters: MeasurementParameters::Categorical {
                levels: states.clone(),
                confusion: vec![0.75, 0.25, 0.25, 0.75],
                column_counts: None,
                max_condition: 100.0,
            },
            representation: RepresentationVersion {
                coordinate_system_id: "alarm_panel".into(),
                version: 1,
            },
            evidence: ParameterEvidence::Declared { declarer: "reliability_engineering".into() },
        },
    };
    let action = |label: &str,
                  commit: bool,
                  cost: f64,
                  res: f64,
                  transition: [[f64; 2]; 2],
                  immediate: [f64; 2],
                  delayed: Option<(usize, [f64; 2])>,
                  channel: Option<ObservationChannel>| {
        ActionSpec {
            label: label.into(),
            role: if commit { ActionRole::Commit } else { ActionRole::Continue },
            utility_cost: cost,
            resource_use: res,
            transition: transition.into_iter().flatten().collect(),
            channel,
            immediate_utility: immediate.to_vec(),
            delayed: delayed
                .map(|(delay, utility)| DelayedOutcome { delay, utility: utility.to_vec() }),
        }
    };
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states,
        initial: vec![0.5, 0.5],
        horizon: 3,
        actions: vec![
            action("wait", false, 0.0, 0.0, [[0.75, 0.25], [0.0, 1.0]], [0.0, 0.0], None, None),
            action("inspect", false, 0.25, 1.0, IDENTITY, [0.0, 0.0], None, Some(inspect)),
            action("ship", true, 0.0, 0.0, IDENTITY, [10.0, -10.0], None, None),
            action(
                "repair",
                true,
                4.0,
                0.0,
                [[1.0, 0.0], [0.5, 0.5]],
                [0.0, 0.0],
                Some((1, [10.0, -10.0])),
                None,
            ),
            action("pilot", false, 0.25, 0.0, IDENTITY, [0.0, 0.0], Some((2, [3.0, -1.0])), None),
        ],
        terminal_utility: vec![2.0, -2.0],
        censoring: CensoringRule::Refuse,
        resource_budget: Some(2.0),
        stopping: vec![
            StoppingBoundary {
                label: "boundary_0".into(),
                states: vec![1],
                upper: Some(0.85),
                lower: None,
                stop_action: REPAIR,
            },
            StoppingBoundary {
                label: "boundary_1".into(),
                states: vec![1],
                upper: None,
                lower: Some(0.15),
                stop_action: SHIP,
            },
        ],
        support: ActionSupport::everywhere(5),
    }
}

fn det(entries: &[(&[(usize, usize)], usize)]) -> Table {
    entries.iter().map(|(history, action)| (history.to_vec(), vec![(*action, 1.0)])).collect()
}

fn policy(version: &str, table: &Table) -> ContingentPolicy {
    let mut policy = ContingentPolicy::new(version);
    for (history, distribution) in table {
        policy = policy
            .decide_stochastic(
                HistoryKey::from_steps(
                    history
                        .iter()
                        .map(|&(action, observation)| HistoryStep { action, observation }),
                ),
                distribution.clone(),
            )
            .unwrap();
    }
    policy
}

fn value(table: &Table) -> f64 {
    Study::compile_sequential_evaluation_seal(
        model(),
        policy("v", table),
        None,
        None,
        EvaluationLimits::default(),
        &ctx(),
    )
    .unwrap()
    .seal(&ctx())
    .unwrap()
    .value()
}

#[doc = "antecedent-measurement-group 1997 once"]
#[doc = "antecedent-measurement-assay capability:structural.sequential_policy_evaluation sequential_evaluation.policy_evaluation.exact_value.1 cov.policy_value.not_applicable.frequentist.none.l95.sequential_policy_matches_the_fixture.v2_validation_not_applicable.values"]
#[doc = "antecedent-measurement-assay capability:structural.sequential_policy_evaluation sequential_evaluation.policy_evaluation.rollout.1 cov.policy_rollout.not_applicable.frequentist.none.l95.sequential_policy_matches_the_fixture.v2_validation_not_applicable.rollout"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sequential_policy_matches_the_fixture() {
    let cases = owned_cases();
    score(
        "values",
        "sequential_evaluation.policy_evaluation.exact_value.1",
        "inspection_tree_ten_policies",
        "PolicyValue",
        || {
            (
                cases.iter().map(|(table, _)| value(table)).collect(),
                cases.iter().map(|(_, hand)| (*hand, 1e-12)).collect(),
            )
        },
        "enumerated_value_within_1e-12_of_the_hand_computation",
    );

    let rolled = [cases[3].clone(), cases[4].clone()];
    score(
        "rollout",
        "sequential_evaluation.policy_evaluation.rollout.1",
        "inspection_tree_two_policies_seed_20260101",
        "PolicyRollout",
        || {
            let mut errors = Vec::new();
            let mut bands = Vec::new();
            for (table, hand) in &rolled {
                let artifact = Study::compile_sequential_evaluation_seal(
                    model(),
                    policy("v", table),
                    None,
                    Some(RolloutConfig { seed: 20_260_101, rollouts: 20_000 }),
                    EvaluationLimits::default(),
                    &ctx(),
                )
                .unwrap()
                .seal(&ctx())
                .unwrap();
                let rollout = artifact.body.rollout.as_ref().unwrap();
                errors.push((f64::from_bits(rollout.mean_bits) - hand).abs());
                bands.push((0.0, 5.0 * f64::from_bits(rollout.standard_error_bits)));
            }
            (errors, bands)
        },
        "rollout_mean_within_five_monte_carlo_standard_errors_of_the_enumeration",
    );
}

fn owned_cases() -> Vec<(Table, f64)> {
    let mut stochastic = det(&[(&[(INSPECT, NEGATIVE)], SHIP), (&[(INSPECT, ALARM)], REPAIR)]);
    stochastic.insert(Vec::new(), vec![(INSPECT, 0.5), (REPAIR, 0.5)]);
    vec![
        (det(&[(&[], SHIP)]), 0.0),
        (det(&[(&[], REPAIR)]), 1.0),
        (
            det(&[(&[], INSPECT), (&[(INSPECT, ALARM)], REPAIR), (&[(INSPECT, NEGATIVE)], SHIP)]),
            1.5,
        ),
        (
            det(&[
                (&[], INSPECT),
                (&[(INSPECT, ALARM)], INSPECT),
                (&[(INSPECT, NEGATIVE)], INSPECT),
                (&[(INSPECT, ALARM), (INSPECT, NEGATIVE)], REPAIR),
                (&[(INSPECT, NEGATIVE), (INSPECT, ALARM)], REPAIR),
            ]),
            1.4375,
        ),
        (
            det(&[
                (&[], PILOT),
                (&[(PILOT, 0)], INSPECT),
                (&[(PILOT, 0), (INSPECT, ALARM)], REPAIR),
                (&[(PILOT, 0), (INSPECT, NEGATIVE)], SHIP),
            ]),
            2.25,
        ),
        (det(&[(&[], PILOT), (&[(PILOT, 0)], SHIP)]), 0.75),
        (det(&[(&[], PILOT), (&[(PILOT, 0)], REPAIR)]), 2.75),
        (det(&[(&[], WAIT), (&[(WAIT, 0)], WAIT), (&[(WAIT, 0), (WAIT, 0)], WAIT)]), -1.15625),
        (det(&[(&[], WAIT), (&[(WAIT, 0)], REPAIR)]), -0.25),
        (stochastic, 1.25),
    ]
}
