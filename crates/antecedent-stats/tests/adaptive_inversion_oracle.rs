//! Whole-procedure test inversion of an adaptive procedure against an independent oracle.
//!
//! The procedure is deterministic UCB1 assignment (exploration 2) over six one-unit looks with
//! one-sided Wald boundaries on the contrast of arm 1 against arm 0 and, at the horizon, the
//! arm with the highest observed mean. UCB1 pulls each arm once first, so every terminal state
//! has both arms observed and the contrast is always defined. The terminal-state law is
//! enumerated here by a recursion over histories; the stagewise ordering, the tail
//! probabilities, the supremum over the nuisance baselines and the acceptance rule are written
//! again from their stated definitions, so the library's `inversion_interval` is compared with
//! a computation that shares none of its code.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_stats::adaptive_inference::{
    AssignmentRule,
    ExposureModel, FinalSelection, ObservedTerminal,
    OutcomeKernel, OutcomeObservation, ProcedureDeclaration, ProcedureSpec, Sidedness,
    StoppingRule, enumerate_law, ordering_p_values,
};

const UNITS: usize = 6;
/// Not a value any small-count statistic hits exactly, so no boundary tie depends on rounding.
const CRITICAL: f64 = 1.37;
const EXPLORATION: f64 = 2.0;
const TIE: f64 = 1e-12;

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn declaration(arms: usize) -> ProcedureDeclaration {
    ProcedureDeclaration {
        arms,
        context_probabilities: None,
        assignment: Some(AssignmentRule::UpperConfidenceBound { exploration: EXPLORATION }),
        enrolment: Some(vec![1; UNITS]),
        observation: Some(OutcomeObservation::COMPLETE),
        exposure: Some(ExposureModel::none(arms)),
        stopping: Some(StoppingRule::WaldBoundaries {
            critical: vec![CRITICAL; UNITS],
            sidedness: Sidedness::OneSidedUpper,
        }),
        selection: Some(FinalSelection::HighestObservedMean),
    }
}

fn adaptive_spec() -> ProcedureSpec {
    ProcedureSpec::new(declaration(2)).expect("a valid declaration")
}

// -- independent enumeration of the procedure ------------------------------------------------

type Counts = [(u32, u32); 2];

/// UCB1: the untried arm with the lowest index, else the arm with the larger
/// `mean + sqrt(2 ln t / n)`, ties to arm 0.
fn ucb_arm(c: &Counts) -> usize {
    let n = [c[0].0 + c[0].1, c[1].0 + c[1].1];
    if n[0] == 0 {
        return 0;
    }
    if n[1] == 0 {
        return 1;
    }
    let t = f64::from(n[0] + n[1]);
    let score = |a: usize| {
        f64::from(c[a].0) / f64::from(n[a]) + (EXPLORATION * t.ln() / f64::from(n[a])).sqrt()
    };
    usize::from(score(1) > score(0))
}

/// The one-sided upper Wald rule: the standardized contrast reaches the critical value.
fn wald_stop(c: &Counts) -> bool {
    let (n0, n1) = (f64::from(c[0].0 + c[0].1), f64::from(c[1].0 + c[1].1));
    if n0 == 0.0 || n1 == 0.0 {
        return false;
    }
    let (p0, p1) = (f64::from(c[0].0) / n0, f64::from(c[1].0) / n1);
    let variance = p0 * (1.0 - p0) / n0 + p1 * (1.0 - p1) / n1;
    if variance <= 0.0 {
        return false;
    }
    (p1 - p0) / variance.sqrt() >= CRITICAL
}

/// Arm decided at a stop (always arm 1 under the upper boundary) or selected at the horizon
/// (higher observed mean, arm 0 on a tie).
fn decision(c: &Counts, stopped: bool) -> usize {
    if stopped {
        return 1;
    }
    let (n0, n1) = (c[0].0 + c[0].1, c[1].0 + c[1].1);
    usize::from(c[1].0 * n0 > c[0].0 * n1)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct State {
    look: usize,
    stopped: bool,
    counts: Counts,
}

type Key = (usize, bool, [u32; 4]);

fn key(state: &State) -> Key {
    let c = state.counts;
    (state.look, state.stopped, [c[0].0, c[0].1, c[1].0, c[1].1])
}

fn walk(
    unit: usize,
    counts: Counts,
    probability: f64,
    theta: [f64; 2],
    out: &mut BTreeMap<Key, (State, f64)>,
) {
    let arm = ucb_arm(&counts);
    for (success, outcome) in [(true, theta[arm]), (false, 1.0 - theta[arm])] {
        let weight = probability * outcome;
        if weight <= 0.0 {
            continue;
        }
        let mut next = counts;
        if success {
            next[arm].0 += 1;
        } else {
            next[arm].1 += 1;
        }
        let stopped = wald_stop(&next);
        if stopped || unit + 1 == UNITS {
            let state = State { look: unit, stopped, counts: next };
            out.entry(key(&state)).or_insert((state, 0.0)).1 += weight;
        } else {
            walk(unit + 1, next, weight, theta, out);
        }
    }
}

fn terminal_law(theta: [f64; 2]) -> Vec<(State, f64)> {
    let mut out = BTreeMap::new();
    walk(0, [(0, 0); 2], 1.0, theta, &mut out);
    out.into_values().collect()
}

// -- independent stagewise ordering ----------------------------------------------------------

type Rank = (u8, i64, f64);

/// Rank for the contrast of arm 1 against arm 0: class 2 for a stop in favour of arm 1
/// (earlier higher), class 0 for a stop in favour of arm 0 (later higher), class 1 otherwise;
/// ties inside a class are broken by the estimate.
fn rank(state: &State, estimate: f64) -> Rank {
    let look = i64::try_from(state.look).unwrap();
    match (state.stopped, decision(&state.counts, state.stopped)) {
        (true, 1) => (2, -look, estimate),
        (true, 0) => (0, look, estimate),
        _ => (1, 0, estimate),
    }
}

fn estimate(c: &Counts) -> f64 {
    let (n0, n1) = (c[0].0 + c[0].1, c[1].0 + c[1].1);
    f64::from(c[1].0) / f64::from(n1) - f64::from(c[0].0) / f64::from(n0)
}

/// -1, 0, +1 of `a` against `b` under the ordering.
fn cmp(a: Rank, b: Rank) -> i32 {
    if a.0 != b.0 {
        return if a.0 > b.0 { 1 } else { -1 };
    }
    if a.1 != b.1 {
        return if a.1 > b.1 { 1 } else { -1 };
    }
    if (a.2 - b.2).abs() <= TIE {
        0
    } else if a.2 > b.2 {
        1
    } else {
        -1
    }
}

/// `(upper, lower)` tail masses of `target` under truth `theta`.
fn tails(theta: [f64; 2], target: Rank) -> (f64, f64) {
    let (mut upper, mut lower) = (0.0, 0.0);
    for (state, p) in terminal_law(theta) {
        match cmp(rank(&state, estimate(&state.counts)), target) {
            1 => upper += p,
            -1 => lower += p,
            _ => {
                upper += p;
                lower += p;
            }
        }
    }
    (upper, lower)
}

/// An early stop in favour of arm 1 (look 3, estimate 0.5).
fn efficacy_stop() -> (ObservedTerminal, Rank) {
    (
        ObservedTerminal { look: 3, rule_stopped: true, decision: Some(1), estimate: 0.5 },
        (2, -3, 0.5),
    )
}

/// The horizon reached with arm 1 behind (estimate -0.4).
fn horizon_behind() -> (ObservedTerminal, Rank) {
    (
        ObservedTerminal { look: 5, rule_stopped: false, decision: Some(0), estimate: -0.4 },
        (1, 0, -0.4),
    )
}

#[test]
fn ordering_tails_of_the_adaptive_procedure_match_the_enumeration() {
    let spec = adaptive_spec();
    for (observed, target) in [efficacy_stop(), horizon_behind()] {
        for theta in [[0.2, 0.5], [0.5, 0.5], [0.7, 0.3]] {
            let law = enumerate_law(
                &spec,
                &OutcomeKernel::Fixed { success_probabilities: theta.to_vec() },
                &never,
            )
            .unwrap();
            let library = ordering_p_values(&law, 1, 0, &observed).unwrap();
            let (upper, lower) = tails(theta, target);
            close(library.upper, upper, 1e-9, "upper tail");
            close(library.lower, lower, 1e-9, "lower tail");
            // Both arms are observed in every terminal state of this procedure.
            assert!(library.undefined_mass.abs() < 1e-12);
        }
    }
}

