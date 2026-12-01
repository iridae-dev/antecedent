//! Conditional odds ratio from matched case-control sets, against hand-enumerated
//! closed forms and an independent brute-force profile likelihood, plus the typed refusals.

#![allow(clippy::float_cmp, reason = "rows are coded exactly 0.0 or 1.0")]

use antecedent_core::ExecutionContext;
use antecedent_estimate::{
    EstimationError, conditional_odds_ratio,
};

#[path = "common/checks.rs"]
mod checks;

/// `(case, exposed)` members of one matched set.
type Set = Vec<(f64, f64)>;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

/// Flatten labelled sets into the parallel rows the estimator takes.
fn rows(sets: &[Set]) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let mut stratum = Vec::new();
    let (mut case, mut exposed) = (Vec::new(), Vec::new());
    for (i, set) in sets.iter().enumerate() {
        for &(y, x) in set {
            stratum.push(format!("set{i}"));
            case.push(y);
            exposed.push(x);
        }
    }
    (stratum, case, exposed)
}

fn fit(sets: &[Set]) -> Result<antecedent_estimate::ConditionalOddsRatio, EstimationError> {
    let (stratum, case, exposed) = rows(sets);
    conditional_odds_ratio(&stratum, &case, &exposed, &ctx())
}

fn repeat(set: &[(f64, f64)], times: usize) -> Vec<Set> {
    vec![set.to_vec(); times]
}

/// Independent oracle: the conditional log likelihood written as the probability of the
/// observed case subset among every same-size subset of the set (bitmask enumeration),
/// maximized by ternary search. It shares no code with the hypergeometric-weight solver.
fn brute_force_log_odds(sets: &[Set]) -> f64 {
    let loglik = |beta: f64| -> f64 {
        sets.iter()
            .map(|set| {
                let n = set.len();
                let k = set.iter().filter(|m| m.0 == 1.0).count();
                let observed: f64 = set.iter().filter(|m| m.0 == 1.0).map(|m| m.1).sum();
                let denominator: f64 = (0_u32..(1 << n))
                    .filter(|mask| mask.count_ones() as usize == k)
                    .map(|mask| {
                        let exposed: f64 =
                            (0..n).filter(|j| ((mask >> j) & 1) == 1).map(|j| set[j].1).sum();
                        (beta * exposed).exp()
                    })
                    .sum();
                beta * observed - denominator.ln()
            })
            .sum()
    };
    let (mut lo, mut hi) = (-8.0_f64, 8.0_f64);
    for _ in 0..200 {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if loglik(a) < loglik(b) {
            lo = a;
        } else {
            hi = b;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn one_to_one_matching_reduces_to_the_discordant_pair_ratio() {
    // b = 7 pairs with the case exposed, c = 3 with the control exposed.
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 0.0)], 7);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0)], 3));
    // Concordant pairs (both exposed, both unexposed) carry no information.
    sets.extend(repeat(&[(1.0, 1.0), (0.0, 1.0)], 4));
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 0.0)], 5));
    // A set of one member and a set with no case are outcome-degenerate.
    sets.push(vec![(1.0, 1.0)]);
    sets.push(vec![(0.0, 1.0), (0.0, 0.0)]);
    let fitted = fit(&sets).unwrap();
    assert!((fitted.odds_ratio - 7.0 / 3.0).abs() < 1e-9, "{}", fitted.odds_ratio);
    assert!((fitted.log_odds_ratio - (7.0_f64 / 3.0).ln()).abs() < 1e-9);
    let counts = fitted.counts;
    assert_eq!(counts.total, 21);
    assert_eq!(counts.informative, 10);
    assert_eq!(counts.exposure_concordant, 9);
    assert_eq!(counts.outcome_degenerate, 2);
    assert_eq!(counts.singleton, 1);
    assert_eq!(
        counts.informative + counts.exposure_concordant + counts.outcome_degenerate,
        counts.total
    );
}

#[test]
fn one_to_two_sets_of_one_type_have_a_closed_form() {
    // One type (n = 3, k = 1, t = 1): P(case exposed) = theta / (theta + 2), so the
    // conditional MLE from `a` of `m` sets with the case exposed is theta = 2a / (m - a).
    for (a, m, truth) in [(3_usize, 5_usize, 3.0_f64), (1, 4, 2.0 / 3.0), (4, 6, 4.0)] {
        let mut sets = repeat(&[(1.0, 1.0), (0.0, 0.0), (0.0, 0.0)], a);
        sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], m - a));
        let fitted = fit(&sets).unwrap();
        assert!((fitted.odds_ratio - truth).abs() < 1e-8, "a {a} m {m}: {}", fitted.odds_ratio);
    }
}

#[test]
fn mixed_one_to_m_and_k_to_m_sets_match_the_brute_force_profile_likelihood() {
    let mut sets = repeat(&[(1.0, 1.0), (0.0, 0.0), (0.0, 0.0)], 3);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)], 2));
    sets.extend(repeat(&[(1.0, 1.0), (0.0, 1.0), (0.0, 0.0)], 2));
    sets.push(vec![(1.0, 1.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
    sets.extend(repeat(&[(1.0, 0.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)], 2));
    sets.push(vec![(1.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 0.0)]);
    sets.push(vec![(1.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
    sets.push(vec![(1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]);
    sets.push(vec![(1.0, 1.0), (1.0, 1.0), (0.0, 0.0), (0.0, 1.0)]);
    // Sets that contribute nothing, including a singleton and an all-case set.
    sets.push(vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]);
    sets.push(vec![(1.0, 1.0), (0.0, 1.0)]);
    sets.push(vec![(0.0, 1.0), (0.0, 0.0)]);
    sets.push(vec![(1.0, 1.0)]);
    let fitted = fit(&sets).unwrap();
    let oracle = brute_force_log_odds(&sets);
    assert!(
        (fitted.log_odds_ratio - oracle).abs() < 1e-6,
        "solver {} vs brute force {oracle}",
        fitted.log_odds_ratio
    );
    assert_eq!(fitted.counts.informative, 14);
    assert_eq!(fitted.counts.outcome_degenerate, 2);
    assert_eq!(fitted.counts.exposure_concordant, 2);
    assert_eq!(fitted.counts.singleton, 1);
}

