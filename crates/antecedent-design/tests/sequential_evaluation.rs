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

use antecedent_contract::evidence_ledger::EvidenceLedger;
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
use antecedent_design::sequential_evaluation::{LoggedStep, LoggedTrajectory, evaluate_off_policy};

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

const WAIT: usize = 0;

const PILOT: usize = 4;

fn act_now_ship() -> Table {
    det(&[(&[], SHIP)])
}

fn act_now_repair() -> Table {
    det(&[(&[], REPAIR)])
}

fn inspect_then_act() -> Table {
    det(&[(&[], INSPECT), (&[(INSPECT, ALARM)], REPAIR), (&[(INSPECT, NEGATIVE)], SHIP)])
}

fn pilot_inspect_act() -> Table {
    det(&[
        (&[], PILOT),
        (&[(PILOT, 0)], INSPECT),
        (&[(PILOT, 0), (INSPECT, ALARM)], REPAIR),
        (&[(PILOT, 0), (INSPECT, NEGATIVE)], SHIP),
    ])
}

fn wait_three() -> Table {
    det(&[(&[], WAIT), (&[(WAIT, 0)], WAIT), (&[(WAIT, 0), (WAIT, 0)], WAIT)])
}

fn stochastic_root() -> Table {
    let mut table = det(&[(&[(INSPECT, NEGATIVE)], SHIP), (&[(INSPECT, ALARM)], REPAIR)]);
    table.insert(Vec::new(), vec![(INSPECT, 0.5), (REPAIR, 0.5)]);
    table
}

fn value(spec: &Spec, table: &Table) -> f64 {
    evaluate_policy(&build(spec), &policy_of("v", table), EvaluationLimits::default(), &ctx())
        .unwrap()
        .value
}

// ---------------------------------------------------------------------------
// Exact values
// ---------------------------------------------------------------------------

#[test]
fn exact_values_match_hand_computation_and_the_independent_oracle() {
    let spec = base_spec(true);
    // (policy, hand value, how it was worked out)
    let cases: Vec<(&str, Table, f64)> = vec![
        // ship now: 0.5 * 10 + 0.5 * (-10)
        ("act_now_ship", act_now_ship(), 0.0),
        // repair now: sound 10 - 4 = 6, faulty (0.5*10 + 0.5*(-10)) - 4 = -4: 0.5*6 + 0.5*(-4)
        ("act_now_repair", act_now_repair(), 1.0),
        // inspect (cost 1/4), then repair after an alarm (P(faulty) = 3/4:
        // 6/4 - 4*3/4 = -1.5) and ship after no alarm (P(faulty) = 1/4:
        // 10*3/4 - 10/4 = 5): -0.25 + 0.5 * (-1.5) + 0.5 * 5
        ("inspect_then_act", inspect_then_act(), 1.5),
        // two inspections (cost 1/2). AA: P = 0.3125, P(faulty) = 0.9 -> forced
        // repair 6*0.1 - 4*0.9 = -3. NN: P = 0.3125, P(faulty) = 0.1 -> forced
        // ship 10*0.9 - 10*0.1 = 8. Mixed: P = 0.375, P(faulty) = 0.5 -> repair 1.
        // -0.5 + 0.3125*(-3) + 0.3125*8 + 0.375*1
        ("inspect_twice", inspect_twice(), 1.4375),
        // pilot (1/4), inspect (1/4), the pilot outcome falls due at time two:
        // 3 - 4 P(faulty): 0 after an alarm, 2 after none -> expected 1; then
        // repair after an alarm (-1.5) / ship after none (5): expected 1.75.
        ("pilot_inspect_act", pilot_inspect_act(), 2.25),
        // pilot, then ship before the outcome is due: ship is worth 0 and the
        // pending outcome is evolved one step under ship's transition (the
        // identity): 3*0.5 - 0.5 = 1. -0.25 + 0 + 1
        ("pilot_then_ship", det(&[(&[], PILOT), (&[(PILOT, 0)], SHIP)]), 0.75),
        // pilot, then repair: step -4, own outcome one step later: belief
        // (0.75, 0.25) -> 10*0.75 - 10*0.25 = 5; the pending outcome one step
        // later: 3*0.75 - 0.25 = 2. -0.25 + (-4 + 5 + 2)
        ("pilot_then_repair", det(&[(&[], PILOT), (&[(PILOT, 0)], REPAIR)]), 2.75),
        // wait to the horizon: P(faulty) 0.5 -> 0.625 -> 0.71875 -> 0.7890625,
        // terminal 2 - 4 * 0.7890625
        ("wait_three", wait_three(), -1.15625),
        // wait once, then repair at P(faulty) = 0.625: 6*0.375 - 4*0.625
        ("wait_then_repair", det(&[(&[], WAIT), (&[(WAIT, 0)], REPAIR)]), -0.25),
        // a coin between inspect-then-act (1.5) and repair now (1.0)
        ("stochastic_root", stochastic_root(), 1.25),
    ];
    for (name, table, hand) in cases {
        let library = value(&spec, &table);
        let independent = oracle(&spec, &table);
        assert!((library - hand).abs() < 1e-12, "{name}: library {library} vs hand {hand}");
        assert!((independent - hand).abs() < 1e-12, "{name}: oracle {independent} vs hand {hand}");
        assert!((library - independent).abs() < 1e-12, "{name}: library vs oracle");
    }
}

// ---------------------------------------------------------------------------
// Off-policy evaluation from logged finite data
// ---------------------------------------------------------------------------

fn mu(history: &History) -> Vec<(usize, f64)> {
    let inspections = history.iter().filter(|(a, _)| *a == INSPECT).count();
    if inspections >= 2 {
        vec![(SHIP, 0.5), (REPAIR, 0.5)]
    } else {
        vec![(INSPECT, 0.5), (SHIP, 0.25), (REPAIR, 0.25)]
    }
}

/// Unnormalized `P(history, state)` by the forward recursion.
fn forward(spec: &Spec, hist: &History) -> [f64; 2] {
    let mut joint = spec.init;
    for &(a, symbol) in hist {
        let act = &spec.acts[a];
        let mut next = [0.0; 2];
        for from in 0..2 {
            for to in 0..2 {
                let lik = act.lik.map_or(1.0, |l| l[symbol][to]);
                next[to] += joint[from] * act.trans[from][to] * lik;
            }
        }
        joint = next;
    }
    joint
}

type Step = (usize, Option<usize>, f64);

#[allow(clippy::too_many_arguments, reason = "an explicit recursion state for the data generator")]
fn emit(
    spec: &Spec,
    hist: &History,
    state: usize,
    steps: &[Step],
    prob: f64,
    outcome: f64,
    pending: &[(usize, usize)],
    out: &mut Vec<(Vec<Step>, f64, f64)>,
) {
    let t = hist.len();
    let mut outcome = outcome;
    let mut remaining = Vec::new();
    for &(a, due) in pending {
        if due == t {
            outcome += spec.acts[a].delayed.unwrap().1[state];
        } else {
            remaining.push((a, due));
        }
    }
    if t == spec.horizon {
        out.push((steps.to_vec(), outcome + spec.terminal[state], prob));
        return;
    }
    let joint = forward(spec, hist);
    let mass = joint[0] + joint[1];
    let post = [joint[0] / mass, joint[1] / mass];
    let mut distribution = mu(hist);
    for b in &spec.boundaries {
        let m: f64 = b.states.iter().map(|&s| post[s]).sum();
        if b.upper.is_some_and(|u| m >= u) || b.lower.is_some_and(|l| m <= l) {
            distribution = vec![(b.stop, 1.0)];
            break;
        }
    }
    for (a, p) in distribution {
        let act = &spec.acts[a];
        let here = outcome + act.imm[state];
        if act.commit {
            let mut items = remaining.clone();
            if let Some((delay, _)) = act.delayed {
                items.push((a, t + delay));
            }
            let last = items.iter().map(|&(_, due)| due).max().unwrap_or(t);
            let mut extended = steps.to_vec();
            extended.push((a, None, p));
            expand(spec, act, state, t, last, &items, prob * p, here, &extended, out);
        } else {
            let mut next_pending = remaining.clone();
            if let Some((delay, _)) = act.delayed {
                next_pending.push((a, t + delay));
            }
            let symbols = if act.lik.is_some() { 2 } else { 1 };
            for to in 0..2 {
                for symbol in 0..symbols {
                    let lik = act.lik.map_or(1.0, |l| l[symbol][to]);
                    let pl = act.trans[state][to] * lik;
                    if pl <= 0.0 {
                        continue;
                    }
                    let mut child = hist.clone();
                    child.push((a, symbol));
                    let mut extended = steps.to_vec();
                    extended.push((a, Some(symbol), p));
                    emit(spec, &child, to, &extended, prob * p * pl, here, &next_pending, out);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, reason = "an explicit recursion state for the data generator")]
fn expand(
    spec: &Spec,
    act: &Act,
    state: usize,
    step: usize,
    last: usize,
    items: &[(usize, usize)],
    prob: f64,
    outcome: f64,
    steps: &[Step],
    out: &mut Vec<(Vec<Step>, f64, f64)>,
) {
    if step == last {
        out.push((steps.to_vec(), outcome, prob));
        return;
    }
    for to in 0..2 {
        let pt = act.trans[state][to];
        if pt <= 0.0 {
            continue;
        }
        let mut o = outcome;
        for &(ia, due) in items {
            if due == step + 1 {
                o += spec.acts[ia].delayed.unwrap().1[to];
            }
        }
        expand(spec, act, to, step + 1, last, items, prob * pt, o, steps, out);
    }
}

const LOG_SIZE: f64 = 65_536.0;

/// The full finite population of trajectories under the logging policy, with
/// each distinct (history, outcome) repeated in proportion to its exact
/// probability. Every probability here is a dyadic rational.
fn log_under(spec: &Spec) -> Vec<LoggedTrajectory> {
    let mut leaves = Vec::new();
    for state in 0..2 {
        emit(spec, &Vec::new(), state, &[], spec.init[state], 0.0, &[], &mut leaves);
    }
    let mut groups: BTreeMap<String, (Vec<Step>, f64, f64)> = BTreeMap::new();
    for (steps, outcome, prob) in leaves {
        let id = format!("{steps:?}|{}", outcome.to_bits());
        groups.entry(id).or_insert((steps, outcome, 0.0)).2 += prob;
    }
    let mut log = Vec::new();
    for (group, (steps, outcome, prob)) in groups.values().enumerate() {
        let count = prob * LOG_SIZE;
        assert!((count - count.round()).abs() < 1e-9, "non-dyadic group probability {prob}");
        for copy in 0..(count.round() as usize) {
            log.push(LoggedTrajectory {
                id: format!("t{group:04}-{copy:05}"),
                steps: steps
                    .iter()
                    .map(|&(action, observation, p)| LoggedStep {
                        action,
                        observation,
                        assignment_probability: p,
                    })
                    .collect(),
                outcome_utility: *outcome,
            });
        }
    }
    log
}

fn behaviour_policy() -> ContingentPolicy {
    let mut table: Table = BTreeMap::new();
    let mut frontier: Vec<History> = vec![Vec::new()];
    while let Some(history) = frontier.pop() {
        let distribution = mu(&history);
        table.insert(history.clone(), distribution.clone());
        for (action, _) in distribution {
            if action == INSPECT && history.iter().filter(|(a, _)| *a == INSPECT).count() < 2 {
                for symbol in [NEGATIVE, ALARM] {
                    let mut child = history.clone();
                    child.push((INSPECT, symbol));
                    frontier.push(child);
                }
            }
        }
    }
    policy_of("logging_v1", &table)
}

#[test]
fn off_policy_weighting_recovers_the_enumerated_value_and_the_log_is_counted_once() {
    let spec = base_spec(true);
    let model = build(&spec);
    let log = log_under(&spec);
    assert_eq!(log.len(), 65_536);
    let target = policy_of("inspect_then_act_v1", &inspect_then_act());
    let behaviour = behaviour_policy();
    let mut ledger = EvidenceLedger::new();
    let estimate = evaluate_off_policy(
        &model,
        &target,
        &behaviour,
        &log,
        &mut ledger,
        EvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    // The log is the whole population, so the importance-weighted mean is the
    // g-formula value (hand value 1.5) up to rounding.
    assert!((estimate.ordinary - 1.5).abs() < 1e-9, "{}", estimate.ordinary);
    assert!((estimate.self_normalized - 1.5).abs() < 1e-9);
    assert!((estimate.ordinary - oracle(&spec, &inspect_then_act())).abs() < 1e-9);
    // weights are 8 on the consistent quarter... mass: P(inspect then the
    // targeted commit) = 0.5 * 0.25 = 1/8, so a fraction 1/8 of trajectories
    // carry weight 8: ESS = N/8.
    assert!((estimate.max_weight - 8.0).abs() < 1e-12);
    assert!((estimate.effective_sample_size - LOG_SIZE / 8.0).abs() < 1e-6);
    assert_eq!(estimate.inference, "point_only");
    assert!(estimate.uncalibrated_standard_error.unwrap() > 0.0);
    let interval = estimate.interval.as_ref().expect("an interval above one trajectory");
    assert_eq!(interval.level, 0.95);
    assert!(interval.lower < estimate.ordinary && estimate.ordinary < interval.upper);
    assert_eq!(
        interval.calibration.status,
        antecedent_io_core::contract_section::CalibrationStatus::NotMeasured
    );
    assert_eq!(estimate.trajectories, 65_536);
    assert!(!estimate.reused_recorded_log);
    assert!(estimate.records_counted > 65_536);

    // evaluating the same log again re-uses the recorded observations
    let state = ledger.state_digest();
    let again = evaluate_off_policy(
        &model,
        &policy_of("another_policy", &act_now_ship()),
        &behaviour,
        &log,
        &mut ledger,
        EvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert!(again.reused_recorded_log);
    assert_eq!(ledger.state_digest(), state);
    // ship now: the log's own value of "ship at the root" is 0
    assert!((again.ordinary - 0.0).abs() < 1e-9);

    // permutation invariance: a reversed log is the same estimate, bit for bit
    let mut reversed = log.clone();
    reversed.reverse();
    let mut fresh = EvidenceLedger::new();
    let permuted = evaluate_off_policy(
        &model,
        &target,
        &behaviour,
        &reversed,
        &mut fresh,
        EvaluationLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(permuted.ordinary.to_bits(), estimate.ordinary.to_bits());
    assert_eq!(permuted.ledger_state, estimate.ledger_state);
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
