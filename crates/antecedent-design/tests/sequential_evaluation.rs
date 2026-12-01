//! Sequential evaluation of a supplied policy against hand-computed values.
//!
//! The decision problem is a small inspection tree: a unit is `sound` or
//! `faulty` (prior one half each). Actions:
//!
//! | # | action  | role     | cost | notes |
//! |---|---------|----------|------|-------|
//! | 0 | wait    | continue | 0    | the unit may degrade: sound -> faulty w.p. 1/4 |
//! | 1 | inspect | continue | 1/4  | alarm w.p. 3/4 when faulty, 1/4 when sound; uses 1 resource |
//! | 2 | ship    | commit   | 0    | +10 if sound, -10 if faulty |
//! | 3 | repair  | commit   | 4    | outcome one decision time later: faulty is sound w.p. 1/2, then +10/-10 |
//! | 4 | pilot   | continue | 1/4  | an outcome [3, -1] two decision times later |
//!
//! Horizon three, terminal utility [2, -2], resource budget two, and two
//! declared stopping boundaries on `P(faulty)`: at least 0.85 forces `repair`,
//! at most 0.15 forces `ship`.
//!
//! Oracles (all written here, independent of the library):
//!
//! * hand values worked out in the comments of each test;
//! * a forward joint-probability enumeration (`oracle`) that never forms a
//!   conditional belief or a conditional expectation of a delayed outcome;
//! * a full logged-data generator (`log_under`) enumerating the latent state,
//!   the observations and the post-commit evolution under a logging policy.

#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::type_complexity,
    reason = "the test oracles index two-state arrays by state and compare exact dyadic constants"
)]

use std::collections::BTreeMap;

use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};
use antecedent_design::sequential_evaluation::{
    ActionRole, ActionSpec, ActionSupport, CensoringRule, ContingentPolicy, DelayedOutcome,
    EvaluationLimits, FiniteSequentialModel, HistoryKey, HistoryStep, NodeKind, ObservationChannel,
    StoppingBoundary, evaluate_policy,
};

const INSPECT: usize = 1;
const SHIP: usize = 2;
const REPAIR: usize = 3;
const NEGATIVE: usize = 0;
const ALARM: usize = 1;

type History = Vec<(usize, usize)>;
type Table = BTreeMap<History, Vec<(usize, f64)>>;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

// ---------------------------------------------------------------------------
// The problem, as plain arrays
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Act {
    name: &'static str,
    commit: bool,
    cost: f64,
    res: f64,
    trans: [[f64; 2]; 2],
    imm: [f64; 2],
    delayed: Option<(usize, [f64; 2])>,
    /// `lik[symbol][state]`.
    lik: Option<[[f64; 2]; 2]>,
}

#[derive(Clone)]
struct Boundary {
    states: Vec<usize>,
    upper: Option<f64>,
    lower: Option<f64>,
    stop: usize,
}

#[derive(Clone)]
struct Spec {
    init: [f64; 2],
    horizon: usize,
    acts: Vec<Act>,
    terminal: [f64; 2],
    budget: Option<f64>,
    boundaries: Vec<Boundary>,
    forfeit: bool,
    swapped: bool,
}

const IDENTITY: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

fn base_spec(with_boundaries: bool) -> Spec {
    let acts = vec![
        Act {
            name: "wait",
            commit: false,
            cost: 0.0,
            res: 0.0,
            trans: [[0.75, 0.25], [0.0, 1.0]],
            imm: [0.0, 0.0],
            delayed: None,
            lik: None,
        },
        Act {
            name: "inspect",
            commit: false,
            cost: 0.25,
            res: 1.0,
            trans: IDENTITY,
            imm: [0.0, 0.0],
            delayed: None,
            lik: Some([[0.75, 0.25], [0.25, 0.75]]),
        },
        Act {
            name: "ship",
            commit: true,
            cost: 0.0,
            res: 0.0,
            trans: IDENTITY,
            imm: [10.0, -10.0],
            delayed: None,
            lik: None,
        },
        Act {
            name: "repair",
            commit: true,
            cost: 4.0,
            res: 0.0,
            trans: [[1.0, 0.0], [0.5, 0.5]],
            imm: [0.0, 0.0],
            delayed: Some((1, [10.0, -10.0])),
            lik: None,
        },
        Act {
            name: "pilot",
            commit: false,
            cost: 0.25,
            res: 0.0,
            trans: IDENTITY,
            imm: [0.0, 0.0],
            delayed: Some((2, [3.0, -1.0])),
            lik: None,
        },
    ];
    let boundaries = if with_boundaries {
        vec![
            Boundary { states: vec![1], upper: Some(0.85), lower: None, stop: REPAIR },
            Boundary { states: vec![1], upper: None, lower: Some(0.15), stop: SHIP },
        ]
    } else {
        Vec::new()
    };
    Spec {
        init: [0.5, 0.5],
        horizon: 3,
        acts,
        terminal: [2.0, -2.0],
        budget: Some(2.0),
        boundaries,
        forfeit: false,
        swapped: false,
    }
}

fn state_names(swapped: bool) -> Vec<String> {
    if swapped {
        vec!["faulty".into(), "sound".into()]
    } else {
        vec!["sound".into(), "faulty".into()]
    }
}

fn measurement(
    route: MeasurementRoute,
    kind: MeasurementKind,
    parameters: MeasurementParameters,
) -> MeasurementModel {
    MeasurementModel {
        model_id: "inspection_alarm".into(),
        route,
        indicator: MeasurementVariable { id: "alarm".into(), kind, units: "category".into() },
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
        parameters,
        representation: RepresentationVersion {
            coordinate_system_id: "alarm_panel".into(),
            version: 1,
        },
        evidence: ParameterEvidence::Declared { declarer: "reliability_engineering".into() },
    }
}

fn confusion(lik: [[f64; 2]; 2], states: &[String]) -> MeasurementModel {
    measurement(
        MeasurementRoute::ProbabilisticCategorical,
        MeasurementKind::ProbabilisticFeatureAssignment,
        MeasurementParameters::Categorical {
            levels: states.to_vec(),
            confusion: vec![lik[0][0], lik[0][1], lik[1][0], lik[1][1]],
            column_counts: None,
            max_condition: 100.0,
        },
    )
}

fn build(spec: &Spec) -> FiniteSequentialModel {
    let states = state_names(spec.swapped);
    FiniteSequentialModel {
        label: "inspection".into(),
        population: "plant_a".into(),
        regime: "operations".into(),
        period: "2026".into(),
        state_variable: "unit_condition".into(),
        states: states.clone(),
        initial: spec.init.to_vec(),
        horizon: spec.horizon,
        actions: spec
            .acts
            .iter()
            .map(|act| ActionSpec {
                label: act.name.into(),
                role: if act.commit { ActionRole::Commit } else { ActionRole::Continue },
                utility_cost: act.cost,
                resource_use: act.res,
                transition: act.trans.iter().flatten().copied().collect(),
                channel: act
                    .lik
                    .map(|lik| ObservationChannel { measurement: confusion(lik, &states) }),
                immediate_utility: act.imm.to_vec(),
                delayed: act
                    .delayed
                    .map(|(delay, utility)| DelayedOutcome { delay, utility: utility.to_vec() }),
            })
            .collect(),
        terminal_utility: spec.terminal.to_vec(),
        censoring: if spec.forfeit { CensoringRule::Forfeit } else { CensoringRule::Refuse },
        resource_budget: spec.budget,
        stopping: spec
            .boundaries
            .iter()
            .enumerate()
            .map(|(i, b)| StoppingBoundary {
                label: format!("boundary_{i}"),
                states: b.states.clone(),
                upper: b.upper,
                lower: b.lower,
                stop_action: b.stop,
            })
            .collect(),
        support: ActionSupport::everywhere(spec.acts.len()),
    }
}

// ---------------------------------------------------------------------------
// Policies as plain tables
// ---------------------------------------------------------------------------

fn det(entries: &[(&[(usize, usize)], usize)]) -> Table {
    entries.iter().map(|(history, action)| (history.to_vec(), vec![(*action, 1.0)])).collect()
}

fn key(history: &[(usize, usize)]) -> HistoryKey {
    HistoryKey::from_steps(
        history.iter().map(|&(action, observation)| HistoryStep { action, observation }),
    )
}

fn policy_of(version: &str, table: &Table) -> ContingentPolicy {
    let mut policy = ContingentPolicy::new(version);
    for (history, distribution) in table {
        policy = policy.decide_stochastic(key(history), distribution.clone()).unwrap();
    }
    policy
}

fn inspect_twice() -> Table {
    det(&[
        (&[], INSPECT),
        (&[(INSPECT, ALARM)], INSPECT),
        (&[(INSPECT, NEGATIVE)], INSPECT),
        (&[(INSPECT, ALARM), (INSPECT, NEGATIVE)], REPAIR),
        (&[(INSPECT, NEGATIVE), (INSPECT, ALARM)], REPAIR),
    ])
}

// ---------------------------------------------------------------------------
// Independent oracle: forward joint-probability enumeration
// ---------------------------------------------------------------------------

/// Expected total utility, accumulating `joint probability x realized utility`
/// over every observed history. `joint[s]` is `P(history, state = s)`.
fn walk(
    spec: &Spec,
    table: &Table,
    hist: &History,
    joint: [f64; 2],
    pending: &[(usize, usize)],
) -> f64 {
    let t = hist.len();
    let mass = joint[0] + joint[1];
    let mut total = 0.0;
    for &(a, due) in pending {
        if due == t {
            let u = spec.acts[a].delayed.unwrap().1;
            total += joint[0] * u[0] + joint[1] * u[1];
        }
    }
    let remaining: Vec<(usize, usize)> =
        pending.iter().copied().filter(|&(_, due)| due != t).collect();
    if t == spec.horizon {
        assert!(remaining.is_empty() || spec.forfeit, "an outcome is censored by the horizon");
        return total + joint[0] * spec.terminal[0] + joint[1] * spec.terminal[1];
    }
    let post = [joint[0] / mass, joint[1] / mass];
    let mut forced = None;
    for b in &spec.boundaries {
        let m: f64 = b.states.iter().map(|&s| post[s]).sum();
        if b.upper.is_some_and(|u| m >= u) || b.lower.is_some_and(|l| m <= l) {
            forced = Some(vec![(b.stop, 1.0)]);
            break;
        }
    }
    let distribution = forced.unwrap_or_else(|| {
        table.get(hist).unwrap_or_else(|| panic!("no decision for {hist:?}")).clone()
    });
    for (a, pi) in distribution {
        let act = &spec.acts[a];
        let mut branch = joint[0] * act.imm[0] + joint[1] * act.imm[1] - mass * act.cost;
        if act.commit {
            let mut items = remaining.clone();
            if let Some((delay, _)) = act.delayed {
                items.push((a, t + delay));
            }
            let last = items.iter().map(|&(_, due)| due).max().unwrap_or(t);
            let mut state = joint;
            for step in (t + 1)..=last {
                let mut next = [0.0; 2];
                for from in 0..2 {
                    for to in 0..2 {
                        next[to] += state[from] * act.trans[from][to];
                    }
                }
                state = next;
                for &(ia, due) in &items {
                    if due == step {
                        let u = spec.acts[ia].delayed.unwrap().1;
                        branch += state[0] * u[0] + state[1] * u[1];
                    }
                }
            }
        } else {
            let mut next_pending = remaining.clone();
            if let Some((delay, _)) = act.delayed {
                next_pending.push((a, t + delay));
            }
            let symbols = if act.lik.is_some() { 2 } else { 1 };
            for symbol in 0..symbols {
                let mut next = [0.0; 2];
                for from in 0..2 {
                    for to in 0..2 {
                        let lik = act.lik.map_or(1.0, |l| l[symbol][to]);
                        next[to] += joint[from] * act.trans[from][to] * lik;
                    }
                }
                if next[0] + next[1] > 0.0 {
                    let mut child = hist.clone();
                    child.push((a, symbol));
                    branch += walk(spec, table, &child, next, &next_pending);
                }
            }
        }
        total += pi * branch;
    }
    total
}

fn oracle(spec: &Spec, table: &Table) -> f64 {
    walk(spec, table, &Vec::new(), spec.init, &[])
}

// ---------------------------------------------------------------------------
// Exact values
// ---------------------------------------------------------------------------

#[test]
fn history_and_decision_receipts_account_for_the_value() {
    let spec = base_spec(true);
    let evaluation = evaluate_policy(
        &build(&spec),
        &policy_of("inspect_twice_v1", &inspect_twice()),
        EvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(evaluation.policy_version, "inspect_twice_v1");
    assert_eq!(evaluation.inference, "point_only");
    // root, two after one inspection, four after two.
    assert_eq!(evaluation.histories.len(), 7);
    assert_eq!(evaluation.decisions.len(), 7);
    let accounted: f64 =
        evaluation.histories.iter().map(|h| h.reach_probability * h.realized_utility).sum();
    assert!((accounted - evaluation.value).abs() < 1e-12);
    assert!(evaluation.accounting_residual < 1e-12);
    // The accounted value is the hand value (-0.5 + 0.3125 * (-3) + 0.3125 * 8 + 0.375 * 1)
    // and the forward joint-probability enumeration, not only the sum of its own receipts.
    assert!((evaluation.value - 1.4375).abs() < 1e-12, "{}", evaluation.value);
    assert!((evaluation.value - oracle(&spec, &inspect_twice())).abs() < 1e-12);

    let find = |history: &[(usize, usize)]| {
        evaluation.histories.iter().find(|h| h.history == key(history)).unwrap()
    };
    let aa = find(&[(INSPECT, ALARM), (INSPECT, ALARM)]);
    assert!((aa.reach_probability - 0.3125).abs() < 1e-15);
    assert!((aa.belief[1] - 0.9).abs() < 1e-12 && (aa.belief[0] - 0.1).abs() < 1e-12);
    assert_eq!(aa.kind, NodeKind::ForcedStop { boundary: 0 });
    // forced repair at P(faulty) = 0.9: -3
    assert!((aa.continuation_value + 3.0).abs() < 1e-12);
    let nn = find(&[(INSPECT, NEGATIVE), (INSPECT, NEGATIVE)]);
    assert_eq!(nn.kind, NodeKind::ForcedStop { boundary: 1 });
    assert!((nn.continuation_value - 8.0).abs() < 1e-12);
    let mixed = find(&[(INSPECT, ALARM), (INSPECT, NEGATIVE)]);
    assert_eq!(mixed.kind, NodeKind::Decision);
    assert!((mixed.reach_probability - 0.1875).abs() < 1e-15);
    assert!((mixed.belief[1] - 0.5).abs() < 1e-12);

    let forced: Vec<_> = evaluation.decisions.iter().filter(|d| d.forced_by.is_some()).collect();
    assert_eq!(forced.len(), 2);
    let root = &evaluation.decisions[0];
    assert!(root.history.is_empty() && root.forced_by.is_none());
    assert_eq!(root.actions, vec![(INSPECT, 1.0)]);
    // the channel's measurement identity is bound
    assert_eq!(evaluation.measurement_identities.len(), 1);
    assert_eq!(evaluation.measurement_identities[0].0, INSPECT);
    assert_eq!(evaluation.measurement_identities[0].1.len(), 64);
}

// ---------------------------------------------------------------------------
// Refusals
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Belief updates and the once-only record
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Comparisons and the value of collecting evidence
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Rollouts on common random streams
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Off-policy evaluation from logged finite data
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// The replayable artifact
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------
