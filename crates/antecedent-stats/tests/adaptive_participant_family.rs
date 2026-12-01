//! Independent oracles for the participant-level adaptive family: three or four arms,
//! participant-level randomization, three or six binary responses per participant, historical
//! informative priors, Thompson allocation with a minimum exploration probability, and
//! expected-loss, futility and recruitment-cap decisions at completed-participant batch
//! boundaries, with a posterior claim and an anytime-valid claim read at every look.
//!
//! Nothing here checks the code against itself. The beta-binomial mass function is compared with
//! the gamma-function form of the same law; the posterior update is compared with a dense
//! quadrature of the exact likelihood; the confidence-sequence readings with a hand-rolled running
//! intersection of the closed-form mixture radius; and the whole-procedure simulation with an
//! exhaustive enumeration of a small procedure's terminal states.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::needless_range_loop,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    reason = "the oracles index per-arm and per-count columns and count small integers"
)]

use std::collections::BTreeMap;

use antecedent_stats::adaptive_inference::{
    AnytimeSettings, BetaPrior, BorrowingPlan, DERIVED_NOT_MEASURED, DecisionRules, ExactPosterior, ParticipantDeclaration,
    ParticipantHistory, ParticipantSimulationRequest, ParticipantSpec, SequenceKind,
    apply_exploration_floor, beta_binomial_pmf, design_effect, simulate_participant_history,
    simulate_participant_procedure,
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

/// A valid three-arm declaration; `edit` changes what a test is about.
fn declaration(edit: impl FnOnce(&mut ParticipantDeclaration)) -> ParticipantDeclaration {
    let mut d = ParticipantDeclaration {
        arms: 3,
        responses: Some(3),
        correlation: Some(0.2),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(3, BetaPrior::UNIFORM)),
        enrolment: Some(vec![40, 40, 40, 40]),
        lag_looks: 0,
        min_exploration: Some(0.1),
        // The posterior expected loss of arms within a tenth of one another stays far above
        // this at every size used here, so this threshold never ends a run.
        decisions: Some(DecisionRules {
            loss_threshold: 1e-12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 30.0 }),
    };
    edit(&mut d);
    d
}

fn spec(edit: impl FnOnce(&mut ParticipantDeclaration)) -> ParticipantSpec {
    ParticipantSpec::new(declaration(edit)).expect("a valid declaration")
}

// -- The beta-binomial law -------------------------------------------------------------------------

/// `ln B(x, y)`.
fn ln_beta(x: f64, y: f64) -> f64 {
    ln_gamma(x) + ln_gamma(y) - ln_gamma(x + y)
}

/// `ln C(m, s)`.
fn ln_choose(m: u32, s: u32) -> f64 {
    ln_gamma(f64::from(m) + 1.0) - ln_gamma(f64::from(s) + 1.0) - ln_gamma(f64::from(m - s) + 1.0)
}

/// The beta-binomial mass function through gamma functions, from the shapes `mu kappa` and
/// `(1 - mu) kappa` with `kappa = (1 - rho) / rho`.
fn gamma_form_pmf(m: u32, mu: f64, rho: f64) -> Vec<f64> {
    if rho == 0.0 {
        return (0..=m)
            .map(|s| {
                (ln_choose(m, s) + f64::from(s) * mu.ln() + f64::from(m - s) * (1.0 - mu).ln())
                    .exp()
            })
            .collect();
    }
    let kappa = (1.0 - rho) / rho;
    let (a, b) = (mu * kappa, (1.0 - mu) * kappa);
    (0..=m)
        .map(|s| {
            (ln_choose(m, s) + ln_beta(f64::from(s) + a, f64::from(m - s) + b) - ln_beta(a, b))
                .exp()
        })
        .collect()
}

#[test]
fn the_beta_binomial_mass_function_matches_its_gamma_function_form() {
    for (m, mu, rho) in [(3, 0.4, 1.0 / 6.0), (6, 0.25, 1.0 / 7.0), (6, 0.5, 0.4), (3, 0.9, 0.05)] {
        let product = beta_binomial_pmf(m, mu, rho);
        let gamma = gamma_form_pmf(m, mu, rho);
        assert_eq!(product.len(), m as usize + 1);
        for (s, (p, g)) in product.iter().zip(&gamma).enumerate() {
            close(*p, *g, 1e-11, &format!("m={m} mu={mu} rho={rho} s={s}"));
        }
        close(product.iter().sum::<f64>(), 1.0, 1e-12, "mass sums to one");
        // Mean m mu and variance m mu (1 - mu) (1 + (m - 1) rho).
        let mean: f64 = product.iter().enumerate().map(|(s, p)| s as f64 * p).sum();
        let variance: f64 =
            product.iter().enumerate().map(|(s, p)| (s as f64 - mean).powi(2) * p).sum();
        close(mean, f64::from(m) * mu, 1e-11, "mean");
        close(
            variance,
            f64::from(m) * mu * (1.0 - mu) * design_effect(m, rho),
            1e-10,
            "variance is the binomial variance times the design effect",
        );
    }
    // Zero correlation is the binomial.
    let binomial = beta_binomial_pmf(6, 0.3, 0.0);
    let expected: Vec<f64> = (0..=6)
        .map(|s| {
            (ln_choose(6, s) + f64::from(s) * 0.3_f64.ln() + f64::from(6 - s) * 0.7_f64.ln()).exp()
        })
        .collect();
    for (p, e) in binomial.iter().zip(&expected) {
        close(*p, *e, 1e-12, "binomial");
    }
    close(design_effect(6, 0.0), 1.0, 0.0, "independent responses have no design effect");
    close(design_effect(6, 0.4), 3.0, 1e-12, "1 + 5 * 0.4");
}

// -- The posterior update --------------------------------------------------------------------------

/// Mean and standard deviation of the exact posterior of an arm mean under the beta-binomial
/// likelihood, by midpoint quadrature of the gamma-function mass function on a dense grid.
fn exact_posterior(m: u32, rho: f64, histogram: &[u32], prior: (f64, f64)) -> (f64, f64) {
    let grid = 200_000_usize;
    let mut log_weight = Vec::with_capacity(grid);
    for g in 0..grid {
        let mu = (g as f64 + 0.5) / grid as f64;
        let pmf = gamma_form_pmf(m, mu, rho);
        let log_likelihood: f64 =
            histogram.iter().zip(&pmf).map(|(&count, p)| f64::from(count) * p.ln()).sum();
        log_weight
            .push(log_likelihood + (prior.0 - 1.0) * mu.ln() + (prior.1 - 1.0) * (1.0 - mu).ln());
    }
    let peak = log_weight.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_weight.iter().map(|w| (w - peak).exp()).collect();
    let total: f64 = weights.iter().sum();
    let mean: f64 =
        weights.iter().enumerate().map(|(g, w)| w * (g as f64 + 0.5) / grid as f64).sum::<f64>()
            / total;
    let variance: f64 = weights
        .iter()
        .enumerate()
        .map(|(g, w)| w * ((g as f64 + 0.5) / grid as f64 - mean).powi(2))
        .sum::<f64>()
        / total;
    (mean, variance.sqrt())
}

/// The library's posterior of arm 0 given its success-count histogram (other arms empty).
fn posterior_of(spec: &ParticipantSpec, histogram: &[u32]) -> (f64, f64) {
    let mut counts = vec![vec![0_u64; spec.responses() as usize + 1]; spec.arms()];
    counts[0] = histogram.iter().map(|&c| u64::from(c)).collect();
    let posterior = spec.posterior(&counts, None, &never).expect("a posterior");
    (posterior.mean[0], posterior.sd[0])
}

#[test]
fn at_zero_correlation_the_posterior_is_the_conjugate_beta() {
    // Independent responses: the posterior of 12 participants' 36 responses under a Beta(2.5, 4)
    // prior is Beta(2.5 + 16, 4 + 20); the dense quadrature of the binomial likelihood agrees.
    let s = spec(|d| {
        d.responses = Some(3);
        d.correlation = Some(0.0);
        d.borrowing = Some(BorrowingPlan::uniform(3, BetaPrior { alpha: 2.5, beta: 4.0 }));
    });
    let histogram = [3_u32, 4, 3, 2];
    let (mean, sd) = posterior_of(&s, &histogram);
    let (a, b) = (18.5_f64, 24.0_f64);
    close(mean, a / (a + b), 1e-9, "conjugate mean");
    close(sd, (a * b / ((a + b).powi(2) * (a + b + 1.0))).sqrt(), 1e-9, "conjugate sd");
    let (dense_mean, dense_sd) = exact_posterior(3, 0.0, &histogram, (2.5, 4.0));
    close(mean, dense_mean, 1e-5, "mean");
    close(sd, dense_sd, 1e-5, "standard deviation");
}

#[test]
fn with_correlation_the_posterior_is_the_exact_beta_binomial_posterior() {
    // (responses, correlation, histogram of success counts, prior). The reference is the dense
    // quadrature of the gamma-function beta-binomial likelihood. The design-effect Beta update
    // differs from it by up to a fifth of a standard deviation in the centre and a few percent in
    // the width, so this is a statement the update could not pass.
    type Case = (u32, f64, Vec<u32>, (f64, f64));
    let cases: [Case; 5] = [
        (3, 0.3, vec![3, 4, 3, 2], (1.0, 1.0)),
        (3, 0.3, vec![30, 40, 30, 20], (1.0, 1.0)),
        (6, 0.4, vec![1, 1, 2, 3, 1, 1, 1], (1.0, 1.0)),
        (6, 0.4, vec![10, 10, 20, 30, 10, 10, 10], (1.0, 1.0)),
        (6, 0.2, vec![0, 0, 1, 3, 4, 2, 1], (2.5, 4.0)),
    ];
    for (responses, rho, histogram, prior) in cases {
        let s = spec(|d| {
            d.responses = Some(responses);
            d.correlation = Some(rho);
            d.borrowing =
                Some(BorrowingPlan::uniform(3, BetaPrior { alpha: prior.0, beta: prior.1 }));
        });
        let (mean, sd) = posterior_of(&s, &histogram);
        let (dense_mean, dense_sd) = exact_posterior(responses, rho, &histogram, prior);
        let what = format!("m={responses} rho={rho} n={}", histogram.iter().sum::<u32>());
        close(mean, dense_mean, 2e-6, &format!("{what}: mean"));
        close(sd, dense_sd, 2e-6, &format!("{what}: standard deviation"));
    }
}

// -- Historical priors and their effective sample size ---------------------------------------------

// -- The minimum exploration probability -----------------------------------------------------------

#[test]
fn the_exploration_floor_clamps_and_renormalizes_to_a_valid_distribution() {
    let rows: [Vec<f64>; 7] = [
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.97, 0.02, 0.01, 0.0],
        vec![0.5, 0.5, 0.0, 0.0],
        vec![0.25; 4],
        vec![0.6, 0.3, 0.07, 0.03],
        vec![0.0, 1.0, 0.0],
        vec![0.999_9, 0.000_1],
    ];
    for floor in [0.05, 0.1, 0.2] {
        for row in &rows {
            if floor * row.len() as f64 > 1.0 {
                continue;
            }
            let mut clamped = row.clone();
            apply_exploration_floor(&mut clamped, floor);
            let what = format!("floor {floor} row {row:?} -> {clamped:?}");
            close(clamped.iter().sum::<f64>(), 1.0, 1e-12, &what);
            assert!(clamped.iter().all(|&p| p >= floor - 1e-15), "{what}");
            // Order is preserved, and a second application changes nothing.
            for i in 0..row.len() {
                for j in 0..row.len() {
                    if row[i] > row[j] {
                        assert!(clamped[i] >= clamped[j] - 1e-15, "{what}");
                    }
                }
            }
            let mut again = clamped.clone();
            apply_exploration_floor(&mut again, floor);
            for (x, y) in clamped.iter().zip(&again) {
                close(*x, *y, 1e-12, "idempotent");
            }
        }
    }
    // Closed forms. [1, 0, 0, 0] at 0.1: the three zero arms sit on the floor and the leader
    // takes the rest, 0.7. [0.6, 0.3, 0.07, 0.03] at 0.1: one pass of clamping would leave the
    // last two at 0.1 and push the second arm to 0.3 / 0.9 * 0.8; the exact result pins them and
    // rescales the rest in proportion, 0.8 * (0.6, 0.3) / 0.9.
    let mut leader = vec![1.0, 0.0, 0.0, 0.0];
    apply_exploration_floor(&mut leader, 0.1);
    for (got, want) in leader.iter().zip([0.7, 0.1, 0.1, 0.1]) {
        close(*got, want, 1e-15, "leader");
    }
    let mut mixed = vec![0.6, 0.3, 0.07, 0.03];
    apply_exploration_floor(&mut mixed, 0.1);
    for (got, want) in mixed.iter().zip([0.8 * 0.6 / 0.9, 0.8 * 0.3 / 0.9, 0.1, 0.1]) {
        close(*got, want, 1e-12, "mixed");
    }
    // A floor of 1 / arms is equal randomization.
    let mut equal = vec![0.9, 0.05, 0.05];
    apply_exploration_floor(&mut equal, 1.0 / 3.0);
    for p in equal {
        close(p, 1.0 / 3.0, 1e-12, "equal randomization");
    }
}

fn history_of(s: &ParticipantSpec, truth: &[f64], seed: u64) -> ParticipantHistory {
    simulate_participant_history(s, truth, None, seed, &never).expect("a history")
}

// -- Decisions at batch boundaries -----------------------------------------------------------------

fn request(replications: u32, seed: u64) -> ParticipantSimulationRequest {
    ParticipantSimulationRequest { replications, seed, true_correlation: None }
}

// -- Confidence sequences at every look ------------------------------------------------------------

/// The running-intersection predictable plug-in empirical Bernstein sequence of `values` (in pull
/// order), written out from Waudby-Smith and Ramdas (2024): tilt
/// `min(sqrt(2 ln(2/alpha) / (var_{t-1} t ln(1+t))), 3/4)` with `mu_t = (1/2 + sum) / (t + 1)`
/// and `var_t = (1/4 + sum (x - mu)^2) / (t + 1)`, centre `sum lambda x / sum lambda` and radius
/// `(ln(2/alpha) + sum 4 (x - mu_{t-1})^2 psi(lambda)) / sum lambda`.
fn plug_in_intersection(values: &[f64], alpha: f64) -> (f64, f64) {
    let (mut lower, mut upper) = (0.0_f64, 1.0_f64);
    let (mut sum, mut squares, mut tilts, mut tilted, mut penalty) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let log_term = (2.0 / alpha).ln();
    for (index, &x) in values.iter().enumerate() {
        let t = index as f64 + 1.0;
        let previous_mean = (0.5 + sum) / t;
        let previous_variance = (0.25 + squares) / t;
        let lambda = (2.0 * log_term / (previous_variance * t * (1.0 + t).ln())).sqrt().min(0.75);
        tilts += lambda;
        tilted += lambda * x;
        penalty += 4.0 * (x - previous_mean).powi(2) * (-(1.0 - lambda).ln() - lambda) / 4.0;
        sum += x;
        squares += (x - (0.5 + sum) / (t + 1.0)).powi(2);
        let (centre, radius) = (tilted / tilts, (log_term + penalty) / tilts);
        lower = lower.max(centre - radius);
        upper = upper.min(centre + radius);
    }
    (lower, upper)
}

#[test]
fn confidence_sequence_readings_at_every_look_match_an_independent_computation() {
    let s = spec(|d| {
        d.lag_looks = 1;
        d.enrolment = Some(vec![40; 5]);
        d.anytime = Some(AnytimeSettings { alpha: 0.06, tuning_samples: 25.0 });
    });
    assert_eq!(s.sequence_kind(), SequenceKind::PredictablePlugInBernstein);
    // Per-arm level: alpha over the K = 3 arms; a comparison spends its two arms'.
    check_sequence_readings(&s, 0.06 / 3.0, 0.04, &|v| plug_in_intersection(v, 0.02));
}

fn check_sequence_readings(
    s: &ParticipantSpec,
    alpha_arm: f64,
    alpha_comparison: f64,
    interval: &dyn Fn(&[f64]) -> (f64, f64),
) {
    let history = history_of(s, &[0.3, 0.4, 0.5], 31);
    let readings = s.read_history(&history, &never).unwrap();
    assert_eq!(readings.len(), history.batches.len(), "a reading at every performed look");
    assert!(readings.len() >= 3, "the run has several looks");
    let m = f64::from(s.responses());
    for (look, reading) in readings.iter().enumerate() {
        assert_eq!(reading.look, look);
        assert_eq!(reading.posterior.paradigm, "bayesian_posterior");
        let f = &reading.frequentist;
        assert_eq!(f.paradigm, "anytime_valid_frequentist");
        assert_eq!(f.calibration, DERIVED_NOT_MEASURED);
        close(f.alpha, 0.06, 0.0, "family alpha");
        close(f.alpha_per_comparison, alpha_comparison, 1e-15, "alpha per comparison");
        assert_eq!(f.sequence, s.sequence_kind().label());
        close(f.alpha_per_arm, alpha_arm, 1e-15, "alpha per arm");
        // Participants whose follow-up completed by this look, in enrolment order.
        let completed_batches = look; // lag of one look
        let end: usize = history.batches[..completed_batches].iter().map(|&n| n as usize).sum();
        for arm in 0..3 {
            let proportions: Vec<f64> = (0..end)
                .filter(|&i| history.arms[i] == arm)
                .map(|i| f64::from(history.successes[i].unwrap()) / m)
                .collect();
            assert_eq!(f.arms[arm].count as usize, proportions.len());
            assert_eq!(reading.completed[arm] as usize, proportions.len());
            let (lower, upper) = interval(&proportions);
            close(f.arms[arm].lower, lower, 1e-12, &format!("look {look} arm {arm} lower"));
            close(f.arms[arm].upper, upper, 1e-12, &format!("look {look} arm {arm} upper"));
            match f.arms[arm].mean {
                Some(mean) => {
                    close(
                        mean,
                        proportions.iter().sum::<f64>() / proportions.len() as f64,
                        1e-12,
                        "mean",
                    );
                }
                None => assert!(proportions.is_empty()),
            }
        }
        // The comparisons against the control are the differences of the arm sequences.
        assert_eq!(f.comparisons.len(), 2);
        for comparison in &f.comparisons {
            close(comparison.lower, f.arms[comparison.arm].lower - f.arms[0].upper, 1e-15, "lower");
            close(comparison.upper, f.arms[comparison.arm].upper - f.arms[0].lower, 1e-15, "upper");
        }
        // The data-selected best treatment is the non-control arm with the highest posterior mean,
        // and its comparison is the matching member of the simultaneous family.
        let means = &reading.posterior.mean;
        let best = if means[2] > means[1] { 2 } else { 1 };
        assert_eq!(f.best_treatment, best);
        assert_eq!(f.best_treatment_comparison, f.comparisons[best - 1]);
    }
}

#[test]
fn the_simultaneous_family_covers_the_data_selected_best_treatment() {
    // Equal arms: the "best" treatment is selected from noise, which would make a naive interval
    // for it miss often. The family holds every treatment at once, so the selected contrast is
    // covered at every look and at the stopping time.
    let s = spec(|d| d.enrolment = Some(vec![40; 5]));
    let simulation =
        simulate_participant_procedure(&s, &[0.4, 0.4, 0.4], &request(200, 77), &never).unwrap();
    let summary = simulation.summarize(3).unwrap();
    assert!(summary.covered_every_look >= 0.98, "{}", summary.covered_every_look);
    assert!(summary.covered_at_stop >= 0.98, "{}", summary.covered_at_stop);
    assert!(summary.contrast_covered_at_stop >= 0.98, "{}", summary.contrast_covered_at_stop);
}

// -- Replay of a retained history ------------------------------------------------------------------

// -- The whole-procedure simulation against an exhaustive enumeration ------------------------------

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Tally {
    /// `counts[arm][s]`: completed participants of the arm with `s` successes (three responses).
    counts: [[u64; 4]; 2],
}

/// Everything the control flow of a two-arm, no-delay procedure does, enumerated: every
/// allocation and every success count of every participant, merged by the tally they lead to,
/// with the library's own posterior, allocation and loss kernels (checked above) but none of its
/// driver.
struct Enumeration<'a> {
    spec: &'a ParticipantSpec,
    pmfs: [Vec<f64>; 2],
}

type Outcomes = BTreeMap<(usize, &'static str, usize), f64>;

impl Enumeration<'_> {
    fn posterior(&self, tally: &Tally) -> ExactPosterior {
        let counts: Vec<Vec<u64>> = tally.counts.iter().map(|c| c.to_vec()).collect();
        self.spec.posterior(&counts, None, &never).unwrap()
    }

    fn row(&self, tally: &Tally) -> Vec<f64> {
        let best = self.posterior(tally).probability_best;
        let total: f64 = best.iter().map(|p| p.max(0.0)).sum();
        let mut row: Vec<f64> = best.iter().map(|p| p.max(0.0) / total).collect();
        apply_exploration_floor(&mut row, self.spec.min_exploration());
        row
    }

    fn terminal_states(&self) -> Outcomes {
        let looks = self.spec.enrolment().len();
        let mut outcomes = Outcomes::new();
        let mut live: BTreeMap<Tally, f64> = BTreeMap::from([(Tally::default(), 1.0)]);
        for look in 0..looks {
            let mut enrolled: BTreeMap<Tally, f64> = BTreeMap::new();
            for (tally, probability) in live {
                // The batch is randomized under the allocation from the tally before it.
                let row = self.row(&tally);
                let mut stage = BTreeMap::from([(tally, probability)]);
                for _ in 0..self.spec.enrolment()[look] {
                    let mut after: BTreeMap<Tally, f64> = BTreeMap::new();
                    for (t, q) in stage {
                        for arm in 0..2 {
                            for s in 0..=self.spec.responses() {
                                let p = q * row[arm] * self.pmfs[arm][s as usize];
                                if p > 0.0 {
                                    let mut next = t;
                                    next.counts[arm][s as usize] += 1;
                                    *after.entry(next).or_insert(0.0) += p;
                                }
                            }
                        }
                    }
                    stage = after;
                }
                for (t, q) in stage {
                    *enrolled.entry(t).or_insert(0.0) += q;
                }
            }
            // No delay: the batch has completed. Decide.
            let mut continuing: BTreeMap<Tally, f64> = BTreeMap::new();
            for (tally, probability) in enrolled {
                let posterior = self.posterior(&tally);
                let losses = posterior.expected_loss.clone();
                let cheapest = usize::from(losses[1] < losses[0]);
                if losses[cheapest] < self.spec.decisions().loss_threshold {
                    *outcomes.entry((look, "expected_loss", cheapest)).or_insert(0.0) +=
                        probability;
                } else if look + 1 == looks {
                    let selected = usize::from(posterior.mean[1] > posterior.mean[0]);
                    *outcomes.entry((look, "horizon", selected)).or_insert(0.0) += probability;
                } else {
                    continuing.insert(tally, probability);
                }
            }
            live = continuing;
        }
        outcomes
    }
}

#[test]
fn the_simulation_matches_an_exhaustive_enumeration_of_a_small_procedure() {
    let s = ParticipantSpec::new(ParticipantDeclaration {
        arms: 2,
        responses: Some(3),
        correlation: Some(0.3),
        correlation_prior: None,
        borrowing: Some(BorrowingPlan::uniform(2, BetaPrior::UNIFORM)),
        enrolment: Some(vec![2, 2, 2]),
        lag_looks: 0,
        min_exploration: Some(0.2),
        decisions: Some(DecisionRules {
            loss_threshold: 0.12,
            futility: None,
            participant_cap: None,
        }),
        anytime: Some(AnytimeSettings { alpha: 0.05, tuning_samples: 10.0 }),
    })
    .unwrap();
    let truth = [0.3, 0.7];
    let enumeration = Enumeration {
        spec: &s,
        pmfs: [beta_binomial_pmf(3, truth[0], 0.3), beta_binomial_pmf(3, truth[1], 0.3)],
    };
    let exact = enumeration.terminal_states();
    close(exact.values().sum::<f64>(), 1.0, 1e-9, "the enumeration is a distribution");
    assert!(exact.len() >= 3, "the procedure has a spread of terminal states: {exact:?}");

    let replications = 8_000_u32;
    let simulation =
        simulate_participant_procedure(&s, &truth, &request(replications, 2024), &never).unwrap();
    let mut observed: BTreeMap<(usize, &'static str, usize), f64> = BTreeMap::new();
    for r in &simulation.replicates {
        *observed.entry((r.look, r.reason.as_str(), r.decision)).or_insert(0.0) +=
            1.0 / f64::from(replications);
    }
    let keys: std::collections::BTreeSet<_> =
        exact.keys().chain(observed.keys()).copied().collect();
    for key in keys {
        let p = exact.get(&key).copied().unwrap_or(0.0);
        let q = observed.get(&key).copied().unwrap_or(0.0);
        let tolerance = 4.0 * (p * (1.0 - p) / f64::from(replications)).sqrt() + 1e-3;
        assert!(
            (p - q).abs() <= tolerance,
            "{key:?}: exact {p}, simulated {q} (tolerance {tolerance})"
        );
    }
}

// -- Declaration -----------------------------------------------------------------------------------

// -- An estimated correlation ----------------------------------------------------------------------

// -- Acceptance cases: the likelihood and the borrowing receipt ------------------------------------

