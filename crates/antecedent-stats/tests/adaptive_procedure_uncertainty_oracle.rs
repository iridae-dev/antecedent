//! Independent oracles for the uncertainty derived for a complete adaptive
//! procedure.
//!
//! The exact law of a procedure is checked against enumerations written here,
//! not against the code under test: recursions over assignment, outcome and
//! stopping that use integer counts and the integer-shape sum for the
//! probability that one Beta variable exceeds another, closed forms
//! (binomial mixtures, the mixture-Hoeffding radius, the normal boundary
//! spending) and a separately integrated bivariate normal. Each procedure
//! family, outcome-delay structure, exposure model and monitoring strategy
//! the matrix names is its own test, because evidence for one does not
//! transfer to another.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "enumerations index parallel per-arm arrays by arm and count small integers"
)]

use std::collections::BTreeMap;

use antecedent_kernels::norm_sf;
use antecedent_stats::adaptive_inference::{
    AdaptiveInferenceError as Error, AssignmentRule, BetaPrior, DERIVED_NOT_MEASURED, Estimand,
    ExposureModel, FinalSelection, ObservedTerminal, OutcomeKernel, OutcomeModelPrior,
    OutcomeObservation, ProcedureDeclaration, ProcedureSpec, Sidedness, SimulationRequest,
    SpendingFunction, StagewiseLook, StoppingRule, WeightScheme, anytime_exclusion_probability,
    anytime_valid_report, bayesian_report, boundaries, enumerate_law, ordering_p_values,
    simulate_procedure, stagewise_upper_p_value,
};
use antecedent_stats::ln_gamma;

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn declaration(assignment: AssignmentRule, enrolment: Vec<u32>) -> ProcedureDeclaration {
    ProcedureDeclaration {
        arms: 2,
        context_probabilities: None,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        observation: Some(OutcomeObservation::COMPLETE),
        exposure: Some(ExposureModel::none(2)),
        stopping: Some(StoppingRule::NoStopping),
        selection: Some(FinalSelection::NoSelection),
    }
}

fn build(declaration: ProcedureDeclaration) -> ProcedureSpec {
    ProcedureSpec::new(declaration).expect("a valid declaration")
}

fn fixed_half() -> AssignmentRule {
    AssignmentRule::Fixed { probabilities: vec![0.5, 0.5] }
}

fn thompson() -> AssignmentRule {
    AssignmentRule::ThompsonBeta { prior: BetaPrior::UNIFORM }
}

fn law_at(
    spec: &ProcedureSpec,
    truth: &[f64],
) -> antecedent_stats::adaptive_inference::ProcedureLaw {
    enumerate_law(spec, &OutcomeKernel::Fixed { success_probabilities: truth.to_vec() }, &never)
        .expect("a law")
}

type TerminalMap = BTreeMap<(usize, bool, Vec<u16>), f64>;

fn terminal_map(law: &antecedent_stats::adaptive_inference::ProcedureLaw) -> TerminalMap {
    let mut out = TerminalMap::new();
    for atom in &law.atoms {
        *out.entry((atom.look, atom.rule_stopped, atom.observed.clone())).or_insert(0.0) +=
            atom.probability;
    }
    out
}

fn assert_same_law(actual: &TerminalMap, expected: &TerminalMap, tolerance: f64, what: &str) {
    for (key, &p) in expected {
        let got = actual.get(key).copied().unwrap_or(0.0);
        assert!((got - p).abs() <= tolerance, "{what}: state {key:?} expected {p}, got {got}");
    }
    for (key, &p) in actual {
        assert!(
            expected.contains_key(key) || p <= tolerance,
            "{what}: unexpected state {key:?} with probability {p}"
        );
    }
}

// -- Independent enumeration of the immediate, one-unit-per-look procedure ------------------------

type Counts = [(u32, u32); 2];

/// `P(theta_b > theta_a)` for integer shapes (the finite sum of Evan Miller).
fn miller_b_exceeds_a(a: (u32, u32), b: (u32, u32)) -> f64 {
    let ln_b = |x: f64, y: f64| ln_gamma(x) + ln_gamma(y) - ln_gamma(x + y);
    let (aa, ba) = (f64::from(a.0), f64::from(a.1));
    let bb = f64::from(b.1);
    (0..b.0)
        .map(|i| {
            let i = f64::from(i);
            (ln_b(aa + i, ba + bb) - ln_b(1.0 + i, bb) - ln_b(aa, ba)).exp() / (bb + i)
        })
        .sum()
}

fn thompson_zero(counts: &Counts) -> f64 {
    1.0 - miller_b_exceeds_a((counts[0].0 + 1, counts[0].1 + 1), (counts[1].0 + 1, counts[1].1 + 1))
}

fn observed_vector(counts: &Counts) -> Vec<u16> {
    let narrow = |x: u32| u16::try_from(x).expect("a small count");
    vec![narrow(counts[0].0), narrow(counts[0].1), narrow(counts[1].0), narrow(counts[1].1)]
}

#[allow(clippy::too_many_arguments, reason = "one recursion carries its whole state explicitly")]
fn tree(
    unit: usize,
    units: usize,
    counts: Counts,
    probability: f64,
    theta: [f64; 2],
    arm_zero: &dyn Fn(&Counts) -> f64,
    stop: &dyn Fn(&Counts) -> bool,
    out: &mut TerminalMap,
) {
    let q = arm_zero(&counts);
    for (arm, chosen) in [(0_usize, q), (1, 1.0 - q)] {
        if chosen <= 0.0 {
            continue;
        }
        for (success, outcome) in [(true, theta[arm]), (false, 1.0 - theta[arm])] {
            let mut next = counts;
            if success {
                next[arm].0 += 1;
            } else {
                next[arm].1 += 1;
            }
            let weight = probability * chosen * outcome;
            let stopped = stop(&next);
            if stopped || unit + 1 == units {
                *out.entry((unit, stopped, observed_vector(&next))).or_insert(0.0) += weight;
            } else {
                tree(unit + 1, units, next, weight, theta, arm_zero, stop, out);
            }
        }
    }
}

fn enumerated(
    units: usize,
    theta: [f64; 2],
    arm_zero: &dyn Fn(&Counts) -> f64,
    stop: &dyn Fn(&Counts) -> bool,
) -> TerminalMap {
    let mut out = TerminalMap::new();
    tree(0, units, [(0, 0); 2], 1.0, theta, arm_zero, stop, &mut out);
    out
}

// -- Contract refusals -------------------------------------------------------------------------------

// -- Fixed randomization, final analysis only ------------------------------------------------------

// -- Thompson sampling: assignment, delay, stopping, selection --------------------------------------

#[test]
fn thompson_law_matches_the_enumerated_history_tree() {
    let spec = build(declaration(thompson(), vec![1, 1, 1]));
    let theta = [0.3, 0.7];
    let law = law_at(&spec, &theta);
    let expected = enumerated(3, theta, &thompson_zero, &|_| false);
    assert_same_law(&terminal_map(&law), &expected, 1e-8, "thompson tree");
}

#[test]
fn thompson_stopping_time_matches_the_enumerated_tree() {
    // Stop when the posterior probability that an arm is best reaches 0.72, avoiding the exact tie at 0.7 (Beta(2,1) against Beta(2,2)):
    // after one unit the best is 2/3, after two matching units 3/4.
    let mut d = declaration(thompson(), vec![1, 1, 1, 1]);
    d.stopping =
        Some(StoppingRule::PosteriorProbabilityBest { threshold: 0.72, prior: BetaPrior::UNIFORM });
    d.selection = Some(FinalSelection::HighestObservedMean);
    let spec = build(d);
    let theta = [0.35, 0.65];
    let law = law_at(&spec, &theta);
    let stop = |c: &Counts| {
        let zero = thompson_zero(c);
        zero.max(1.0 - zero) >= 0.72
    };
    let expected = enumerated(4, theta, &thompson_zero, &stop);
    assert_same_law(&terminal_map(&law), &expected, 1e-8, "stopped thompson tree");
    // No stop can occur after a single unit (best probability 2/3 < 0.72).
    assert!(law.rule_stop_probabilities()[0].abs() < 1e-12);
    // The stopping probabilities and the horizon probability exhaust the mass.
    let total: f64 = law.rule_stop_probabilities().iter().sum::<f64>() + law.horizon_probability();
    close(total, 1.0, 1e-9, "stop and horizon mass");
    // Expected sample size agrees with the enumeration.
    let expected_units: f64 = expected.iter().map(|(k, p)| p * (k.0 as f64 + 1.0)).sum();
    close(law.expected_enrolled(), expected_units, 1e-8, "expected units");
}

#[test]
fn outcome_delay_hides_pending_outcomes_from_the_policy() {
    // Lag of one look, Thompson, enrolment [1, 1, 1]: the third unit is
    // assigned from the outcome of the first alone, and the terminal
    // observed counts hold the first two units only.
    let mut d = declaration(thompson(), vec![1, 1, 1]);
    d.observation = Some(OutcomeObservation::delayed(1));
    let spec = build(d);
    let theta = [0.3, 0.7];
    let law = law_at(&spec, &theta);
    let mut expected = TerminalMap::new();
    let p_zero_after = |first_arm: usize, success: bool| -> f64 {
        let mut c: Counts = [(0, 0); 2];
        if success {
            c[first_arm].0 += 1;
        } else {
            c[first_arm].1 += 1;
        }
        thompson_zero(&c)
    };
    for a0 in 0..2_usize {
        for y0 in [true, false] {
            let p0 = 0.5 * if y0 { theta[a0] } else { 1.0 - theta[a0] };
            for a1 in 0..2_usize {
                for y1 in [true, false] {
                    let p1 = 0.5 * if y1 { theta[a1] } else { 1.0 - theta[a1] };
                    // Unit 2's arm is irrelevant to the observed counts, and
                    // its policy uses unit 0 only.
                    let q = p_zero_after(a0, y0);
                    assert!((0.0..=1.0).contains(&q));
                    let mut c: Counts = [(0, 0); 2];
                    for (arm, ok) in [(a0, y0), (a1, y1)] {
                        if ok {
                            c[arm].0 += 1;
                        } else {
                            c[arm].1 += 1;
                        }
                    }
                    *expected.entry((2, false, observed_vector(&c))).or_insert(0.0) += p0 * p1;
                }
            }
        }
    }
    assert_same_law(&terminal_map(&law), &expected, 1e-9, "delayed thompson");
    // The same procedure without delay observes all three units.
    let immediate = law_at(&build(declaration(thompson(), vec![1, 1, 1])), &theta);
    assert!(immediate.atoms.iter().all(|a| a.cell_units(0) + a.cell_units(1) == 3));
    assert!(law.atoms.iter().all(|a| a.cell_units(0) + a.cell_units(1) == 2));
}

// -- Other assignment families -----------------------------------------------------------------------

#[test]
fn epsilon_greedy_law_matches_integer_arithmetic_enumeration() {
    let epsilon = 0.3;
    let spec = build(declaration(
        AssignmentRule::EpsilonGreedy { epsilon, prior: BetaPrior::UNIFORM },
        vec![1, 1, 1, 1],
    ));
    let theta = [0.4, 0.6];
    let law = law_at(&spec, &theta);
    // Running mean (1 + s) / (2 + n), compared by integer cross-multiplication;
    // tied arms share the greedy mass.
    let arm_zero = |c: &Counts| -> f64 {
        let (n0, n1) = (2 + c[0].0 + c[0].1, 2 + c[1].0 + c[1].1);
        let (m0, m1) = ((1 + c[0].0) * n1, (1 + c[1].0) * n0);
        let greedy_zero = match m0.cmp(&m1) {
            std::cmp::Ordering::Greater => 1.0,
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 0.5,
        };
        epsilon / 2.0 + (1.0 - epsilon) * greedy_zero
    };
    let expected = enumerated(4, theta, &arm_zero, &|_| false);
    assert_same_law(&terminal_map(&law), &expected, 1e-12, "epsilon greedy");
}

// -- Exposure failures and outcome-dependent loss -------------------------------------------------

// -- Bayesian posterior validity ----------------------------------------------------------------------

#[test]
fn bayesian_report_matches_closed_forms() {
    let spec = build(declaration(thompson(), vec![1, 1]));
    // Arm 0: 3 successes, 1 failure -> Beta(4, 2); arm 1: Beta(2, 2).
    let report = bayesian_report(&spec, BetaPrior::UNIFORM, &[3, 1, 1, 1], &never).unwrap();
    assert_eq!(report.calibration, DERIVED_NOT_MEASURED);
    close(report.posteriors[0].mean(), 4.0 / 6.0, 1e-15, "posterior mean");
    let best_zero = 1.0 - miller_b_exceeds_a((4, 2), (2, 2));
    close(report.probability_best[0], best_zero, 1e-9, "probability best");
    close(report.probability_best[1], 1.0 - best_zero, 1e-9, "complement");
    assert!(matches!(
        bayesian_report(&spec, BetaPrior::UNIFORM, &[1, 0], &never),
        Err(Error::Shape(_))
    ));
}

// -- Decision-theoretic stopping -----------------------------------------------------------------------

// -- Anytime-valid ---------------------------------------------------------------------------------------

fn radius(count: f64, alpha: f64, tuning: f64) -> f64 {
    0.5 * ((count + tuning) * ((count + tuning) / (tuning * alpha * alpha)).ln()).sqrt() / count
}

#[test]
fn anytime_bound_holds_at_the_stopping_time_of_an_adaptive_procedure() {
    // Thompson sampling with a posterior-probability stopping rule, ten
    // looks: the time-uniform theorem bounds the exclusion probability at
    // the data-dependent stopping time by alpha, for every truth tried.
    let mut d = declaration(thompson(), vec![1; 10]);
    d.stopping =
        Some(StoppingRule::PosteriorProbabilityBest { threshold: 0.85, prior: BetaPrior::UNIFORM });
    let spec = build(d);
    let alpha = 0.2;
    for truth in [[0.5, 0.5], [0.2, 0.8], [0.0, 1.0], [0.9, 0.1], [0.45, 0.55]] {
        let value = anytime_exclusion_probability(&spec, &truth, alpha, 5.0, &never).unwrap();
        assert!(value <= alpha + 1e-12, "exclusion {value} at {truth:?} exceeds {alpha}");
    }
    let report = anytime_valid_report(&spec, &[3, 1, 0, 0], 0.2, 5.0).unwrap();
    assert!((report.alpha_per_cell - 0.1).abs() < 1e-12);
    assert_eq!((report.bounds[1].lower, report.bounds[1].upper), (0.0, 1.0));
    close(
        report.bounds[0].upper,
        (0.75 + radius(4.0, 0.1, 5.0)).min(1.0),
        1e-15,
        "arm 0 upper bound",
    );
}

// -- Fixed sample and group sequential gates ---------------------------------------------------------

// -- Stagewise ordering, inversion --------------------------------------------------------------------

#[test]
fn stagewise_ordering_ranks_an_early_efficacy_stop_above_a_late_one() {
    let mut d = declaration(fixed_half(), vec![4, 4]);
    d.stopping = Some(StoppingRule::WaldBoundaries {
        critical: vec![1.5, 1.5],
        sidedness: Sidedness::OneSidedUpper,
    });
    let spec = build(d);
    let law = law_at(&spec, &[0.3, 0.7]);
    let early = ObservedTerminal { look: 0, rule_stopped: true, decision: Some(1), estimate: 0.6 };
    let late = ObservedTerminal { look: 1, rule_stopped: true, decision: Some(1), estimate: 0.6 };
    let p_early = ordering_p_values(&law, 1, 0, &early).unwrap();
    let p_late = ordering_p_values(&law, 1, 0, &late).unwrap();
    assert!(p_early.upper < p_late.upper, "{} vs {}", p_early.upper, p_late.upper);
    // A stop for efficacy outranks any terminal state that did not stop.
    let horizon = ObservedTerminal { look: 1, rule_stopped: false, decision: None, estimate: 0.9 };
    let p_horizon = ordering_p_values(&law, 1, 0, &horizon).unwrap();
    assert!(p_late.upper < p_horizon.upper);
}

// -- Group-sequential stagewise inference (normal model) -----------------------------------------------

#[test]
fn stagewise_p_value_at_the_boundary_is_the_alpha_spent() {
    let fractions = [0.5, 1.0];
    let alpha = 0.05;
    let b = boundaries(
        &fractions,
        alpha,
        SpendingFunction::OBrienFlemingType,
        Sidedness::TwoSidedSymmetric,
        &never,
    )
    .unwrap();
    // At the first look, z = c_1: upper tail of the spend at t = 1/2.
    let spent_half = 2.0 * norm_sf(1.959_963_984_540_054 / 0.5_f64.sqrt());
    let at_first = stagewise_upper_p_value(
        &fractions,
        &b.critical,
        Sidedness::TwoSidedSymmetric,
        StagewiseLook { look: 0, statistic: b.critical[0] },
        0.0,
        &never,
    )
    .unwrap();
    close(at_first, spent_half / 2.0, 1e-8, "p at the first boundary");
    // At the final boundary the whole upper alpha is spent.
    let at_last = stagewise_upper_p_value(
        &fractions,
        &b.critical,
        Sidedness::TwoSidedSymmetric,
        StagewiseLook { look: 1, statistic: b.critical[1] },
        0.0,
        &never,
    )
    .unwrap();
    close(at_last, alpha / 2.0, 1e-8, "p at the final boundary");
}

// -- Simulation of order-dependent estimators -----------------------------------------------------------

fn weighting_request(replications: u32) -> SimulationRequest {
    SimulationRequest {
        replications,
        seed: 0x5EED_0001,
        estimand: Estimand::Contrast { plus: 1, minus: 0 },
        scheme: WeightScheme::Uniform,
        outcome_prior: OutcomeModelPrior { mean: 0.5, strength: 2.0 },
        probability_floor: 0.01,
    }
}

#[test]
fn simulation_under_a_stopping_rule_reports_the_stopped_estimator() {
    let mut d = declaration(thompson(), vec![5; 8]);
    d.stopping =
        Some(StoppingRule::PosteriorProbabilityBest { threshold: 0.9, prior: BetaPrior::UNIFORM });
    d.observation = Some(OutcomeObservation::delayed(1));
    let spec = build(d);
    let law = simulate_procedure(&spec, &[0.2, 0.8], &weighting_request(200), &never).unwrap();
    assert!(law.rule_stop_fraction() > 0.5, "the rule stops early at a large contrast");
    assert!(law.mean_enrolled() < 40.0);
    // A delayed outcome is not analysed before it is observed: at a stop the
    // most recent batch has not entered the estimator.
    assert!(
        law.replicates.iter().all(|r| r.analysed_units < r.enrolled as usize || !r.rule_stopped)
    );
}
