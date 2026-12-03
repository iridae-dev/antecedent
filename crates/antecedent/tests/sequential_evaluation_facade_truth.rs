//! The compiled sequential policy evaluation publishes the hand-derived value of a fixed policy.
//!
//! The decision problem is the design crate's inspection tree with both stopping boundaries
//! (`base_spec(true)` in `crates/antecedent-design/tests/sequential_evaluation.rs`): a unit is
//! `sound` or `faulty` with prior one half; `inspect` raises an alarm w.p. 3/4 when faulty and
//! 1/4 when sound at cost 1/4; `ship` pays +10/-10; `repair` costs 4 and pays +10/-10 one decision
//! time later after a faulty unit is repaired w.p. 1/2; `P(faulty) >= 0.85` forces `repair` and
//! `P(faulty) <= 0.15` forces `ship`. The policy inspects twice and repairs on a mixed reading.
//!
//! The truth is that test's hand derivation: value `-0.5 + 0.3125 * (-3) + 0.3125 * 8 +
//! 0.375 * 1 = 1.4375`, two alarms reached w.p. 0.3125 with belief (0.1, 0.9) and a forced repair
//! worth -3, two negatives forced to ship worth 8, and a mixed reading reached w.p. 0.1875 with
//! belief one half. The route is `Study::compile_evaluate_policy`, bound to the unit
//! `structural.sequential_policy_evaluation`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::Study;
use antecedent::analysis::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, DelayedOutcome,
    EvaluationLimits, FiniteSequentialModel, HistoryKey, NodeKind, ObservationChannel,
    StoppingBoundary,
};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};

const UNIT: &str = "structural.sequential_policy_evaluation";
const INSPECT: usize = 1;
const SHIP: usize = 2;
const REPAIR: usize = 3;
const NEGATIVE: usize = 0;
const ALARM: usize = 1;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn channel(states: &[String]) -> ObservationChannel {
    ObservationChannel {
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
                levels: states.to_vec(),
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
    }
}

#[allow(clippy::too_many_arguments, reason = "one row of the hand-written action table")]
fn act(
    label: &str,
    role: ActionRole,
    utility_cost: f64,
    resource_use: f64,
    transition: [f64; 4],
    immediate: [f64; 2],
    delayed: Option<(usize, [f64; 2])>,
    observed: Option<ObservationChannel>,
) -> ActionSpec {
    ActionSpec {
        label: label.into(),
        role,
        utility_cost,
        resource_use,
        transition: transition.to_vec(),
        channel: observed,
        immediate_utility: immediate.to_vec(),
        delayed: delayed
            .map(|(delay, utility)| DelayedOutcome { delay, utility: utility.to_vec() }),
    }
}

/// The design crate's inspection tree with both stopping boundaries.
fn model() -> FiniteSequentialModel {
    let states: Vec<String> = vec!["sound".into(), "faulty".into()];
    let identity = [1.0, 0.0, 0.0, 1.0];
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: states.clone(),
        initial: vec![0.5, 0.5],
        horizon: 3,
        actions: vec![
            act(
                "wait",
                ActionRole::Continue,
                0.0,
                0.0,
                [0.75, 0.25, 0.0, 1.0],
                [0.0, 0.0],
                None,
                None,
            ),
            act(
                "inspect",
                ActionRole::Continue,
                0.25,
                1.0,
                identity,
                [0.0, 0.0],
                None,
                Some(channel(&states)),
            ),
            act("ship", ActionRole::Commit, 0.0, 0.0, identity, [10.0, -10.0], None, None),
            act(
                "repair",
                ActionRole::Commit,
                4.0,
                0.0,
                [1.0, 0.0, 0.5, 0.5],
                [0.0, 0.0],
                Some((1, [10.0, -10.0])),
                None,
            ),
            act(
                "pilot",
                ActionRole::Continue,
                0.25,
                0.0,
                identity,
                [0.0, 0.0],
                Some((2, [3.0, -1.0])),
                None,
            ),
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

fn key(history: &[(usize, usize)]) -> HistoryKey {
    history
        .iter()
        .fold(HistoryKey::root(), |key, &(action, observation)| key.extended(action, observation))
}

fn inspect_twice() -> ContingentPolicy {
    ContingentPolicy::new("inspect_twice_v1")
        .decide(key(&[]), INSPECT)
        .decide(key(&[(INSPECT, ALARM)]), INSPECT)
        .decide(key(&[(INSPECT, NEGATIVE)]), INSPECT)
        .decide(key(&[(INSPECT, ALARM), (INSPECT, NEGATIVE)]), REPAIR)
        .decide(key(&[(INSPECT, NEGATIVE), (INSPECT, ALARM)]), REPAIR)
}

#[test]
fn compiled_policy_evaluation_publishes_the_hand_derived_inspection_tree_value() {
    antecedent::evidence_unit!("capability", "structural.sequential_policy_evaluation");
    let ctx = ctx();
    let compiled =
        Study::compile_evaluate_policy(model(), inspect_twice(), EvaluationLimits::default(), &ctx)
            .unwrap();
    let view = compiled.plan_view();
    assert_eq!(view.route().as_str(), "SequentialPolicyEvaluation");
    let decision = view.unit_support().expect("the route is bound to a unit");
    assert_eq!(decision.unit(), UNIT);
    let evaluation = compiled.evaluate(&ctx).unwrap();

    assert_eq!(evaluation.policy_version, "inspect_twice_v1");
    assert_eq!(evaluation.inference, "point_only");
    // root, two after one inspection, four after two.
    assert_eq!(evaluation.histories.len(), 7);
    assert_eq!(evaluation.decisions.len(), 7);
    // The hand value -0.5 + 0.3125 * (-3) + 0.3125 * 8 + 0.375 * 1.
    assert!((evaluation.value - 1.4375).abs() < 1e-12, "{}", evaluation.value);
    let accounted: f64 =
        evaluation.histories.iter().map(|h| h.reach_probability * h.realized_utility).sum();
    assert!((accounted - 1.4375).abs() < 1e-12, "{accounted}");

    let find = |history: &[(usize, usize)]| {
        evaluation.histories.iter().find(|h| h.history == key(history)).unwrap()
    };
    let alarms = find(&[(INSPECT, ALARM), (INSPECT, ALARM)]);
    assert!((alarms.reach_probability - 0.3125).abs() < 1e-15);
    assert!((alarms.belief[0] - 0.1).abs() < 1e-12 && (alarms.belief[1] - 0.9).abs() < 1e-12);
    assert_eq!(alarms.kind, NodeKind::ForcedStop { boundary: 0 });
    assert!((alarms.continuation_value + 3.0).abs() < 1e-12);
    let negatives = find(&[(INSPECT, NEGATIVE), (INSPECT, NEGATIVE)]);
    assert_eq!(negatives.kind, NodeKind::ForcedStop { boundary: 1 });
    assert!((negatives.continuation_value - 8.0).abs() < 1e-12);
    let mixed = find(&[(INSPECT, ALARM), (INSPECT, NEGATIVE)]);
    assert_eq!(mixed.kind, NodeKind::Decision);
    assert!((mixed.reach_probability - 0.1875).abs() < 1e-15);
    assert!((mixed.belief[1] - 0.5).abs() < 1e-12);

    assert_eq!(evaluation.decisions.iter().filter(|d| d.forced_by.is_some()).count(), 2);
    assert_eq!(evaluation.decisions[0].actions, vec![(INSPECT, 1.0)]);
}
