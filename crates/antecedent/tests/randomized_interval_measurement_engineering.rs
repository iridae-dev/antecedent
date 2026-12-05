//! Engineering tests of the surface `randomized_interval_measurement.rs` covers. `randomized_interval_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::randomized_adjustment::RandomizedAdjustment;
use antecedent::{RandomizedEffectQuery, Study, StudyResult};
use antecedent_core::{ExecutionContext, RandomizationDesign, StreamDomain, VariableId};
use antecedent_data::TabularData;
use common::measurement::{Construction, REPORTED_LEVEL, ScopeFacts};
use common::measurement_bind::{constructions, keep_exact_publisher};

const INTERVAL: &str = "analytic_se";
const OUTCOME: VariableId = VariableId::from_raw(0);
const BASELINE_A: VariableId = VariableId::from_raw(1);
const BASELINE_B: VariableId = VariableId::from_raw(2);

/// How the interval under test adjusts the outcome.
#[allow(
    dead_code,
    reason = "a shape shared with randomized_interval_measurement.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
enum Adjustment {
    /// The independent-assignment inverse-probability score contrast.
    Score,
    /// ANCOVA on both baseline covariates with the HC0 variance.
    Ancova,
    /// CUPED with the outcome's baseline coefficient on `x1`, fixed outside the trial.
    FixedCuped,
    /// CUPED with the pooled slope of `x1` estimated from the same rows.
    EstimatedCuped,
}

/// How a replicate assigns the units.
#[derive(Clone, Copy)]
enum Assignment {
    /// Independent Bernoulli assignment with this treatment probability.
    Bernoulli(f64),
    /// Complete randomization of exactly this many treated units.
    Complete(usize),
    /// A trial that declares independent assignment with this probability and realizes exactly
    /// `treated` treated units: the allocation a weak arm leaves.
    DeclaredBernoulli { probability: f64, treated: usize },
    /// A smaller arm of exactly this many treated units: a complete randomization for the score
    /// contrast, a Bernoulli trial declaring `treated / n` for the ANCOVA.
    WeakArm { treated: usize },
}

/// The simulated units: baseline covariates and the known average effect.
struct Units {
    x1: Vec<f64>,
    x2: Vec<f64>,
    effect: f64,
}

fn units(n: usize) -> Units {
    let x1 = (0..n).map(|i| (0.17 * i as f64).sin()).collect::<Vec<_>>();
    let x2 = (0..n).map(|i| (0.11 * i as f64).cos()).collect::<Vec<_>>();
    let effect = x1.iter().map(|x| 1.4 + 0.2 * x).sum::<f64>() / n as f64;
    Units { x1, x2, effect }
}

/// Draw the assignment of one replicate.
fn assign(n: usize, assignment: Assignment, seed: u64) -> Vec<bool> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0x5201);
    match assignment {
        Assignment::Bernoulli(probability) => {
            (0..n).map(|_| rng.next_f64() < probability).collect()
        }
        Assignment::Complete(treated)
        | Assignment::DeclaredBernoulli { treated, .. }
        | Assignment::WeakArm { treated } => {
            let keys = (0..n).map(|_| rng.next_f64()).collect::<Vec<_>>();
            let mut order = (0..n).collect::<Vec<_>>();
            order.sort_by(|&a, &b| keys[a].total_cmp(&keys[b]));
            let mut assigned = vec![false; n];
            for &unit in &order[..treated] {
                assigned[unit] = true;
            }
            assigned
        }
    }
}

/// The prepared study and result of one simulated trial and the known average effect; a hard
/// refusal is a bug in the design and panics.
fn run_trial(
    n: usize,
    adjustment: Adjustment,
    assignment: Assignment,
    seed: u64,
) -> (Study, StudyResult, f64) {
    let units = units(n);
    let assignment = match (assignment, adjustment) {
        (Assignment::WeakArm { treated }, Adjustment::Score) => Assignment::Complete(treated),
        (Assignment::WeakArm { treated }, Adjustment::Ancova) => {
            Assignment::DeclaredBernoulli { probability: treated as f64 / n as f64, treated }
        }
        (other, _) => other,
    };
    let assigned = assign(n, assignment, seed);
    let outcome = (0..n)
        .map(|i| {
            2.0 + 1.2 * units.x1[i] - 0.7 * units.x2[i]
                + 0.5 * (0.29 * i as f64).sin()
                + f64::from(assigned[i]) * (1.4 + 0.2 * units.x1[i])
        })
        .collect::<Vec<_>>();
    let data = TabularData::from_f64_columns([
        ("outcome", outcome.as_slice()),
        ("baseline_a", units.x1.as_slice()),
        ("baseline_b", units.x2.as_slice()),
    ])
    .expect("the simulated columns are finite and aligned");
    let ids = (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect::<Vec<_>>();
    let rows = (0..n).map(|i| Arc::<str>::from(format!("row-{i}"))).collect::<Vec<_>>();
    let query = match assignment {
        Assignment::Bernoulli(probability) | Assignment::DeclaredBernoulli { probability, .. } => {
            RandomizedEffectQuery::bernoulli_itt(
                OUTCOME,
                assigned,
                vec![probability; n],
                ids,
                rows,
                ("control", "treated"),
            )
        }
        Assignment::Complete(treated) | Assignment::WeakArm { treated } => {
            RandomizedEffectQuery::with_design(
                RandomizationDesign::Complete { treated_units: treated },
                OUTCOME,
                assigned,
                vec![treated as f64 / n as f64; n],
                ids,
                rows,
                ("control", "treated"),
            )
        }
    };
    let query = match adjustment {
        Adjustment::Score | Adjustment::EstimatedCuped => query,
        Adjustment::Ancova => query.with_ancova(vec![BASELINE_A, BASELINE_B]),
        Adjustment::FixedCuped => query.with_fixed_cuped(BASELINE_A, 1.2),
    };
    let built = Study::tabular(data).query(query);
    let built = match adjustment {
        Adjustment::EstimatedCuped => built
            .randomized_adjustment(RandomizedAdjustment::EstimatedCuped { covariate: BASELINE_A }),
        _ => built,
    };
    let study = built.build().expect("the trial declares a valid design");
    let result = study
        .run(&ExecutionContext::for_tests(seed))
        .expect("the route runs on the simulated trial");
    (study, result, units.effect)
}

fn construction(estimator: &str, se_kind: &str) -> Construction {
    Construction {
        query: "RandomizedEffect".into(),
        graph_class: "RandomizedTrial".into(),
        structure: "design".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: estimator.into(),
        interval_method: INTERVAL.into(),
        se_kind: se_kind.into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "randomized_itt".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

/// The simulated trial's outcomes and assignment, rebuilt from the generating equations
/// (independent of the route).
fn simulated(
    n: usize,
    adjustment: Adjustment,
    assignment: Assignment,
    seed: u64,
) -> (Vec<bool>, Vec<f64>) {
    let units = units(n);
    let assignment = match (assignment, adjustment) {
        (Assignment::WeakArm { treated }, Adjustment::Score) => Assignment::Complete(treated),
        (Assignment::WeakArm { treated }, Adjustment::Ancova) => {
            Assignment::DeclaredBernoulli { probability: treated as f64 / n as f64, treated }
        }
        (other, _) => other,
    };
    let assigned = assign(n, assignment, seed);
    let outcome = (0..n)
        .map(|i| {
            2.0 + 1.2 * units.x1[i] - 0.7 * units.x2[i]
                + 0.5 * (0.29 * i as f64).sin()
                + f64::from(assigned[i]) * (1.4 + 0.2 * units.x1[i])
        })
        .collect();
    (assigned, outcome)
}

/// Arm means and unbiased arm variances `(treated mean, control mean, treated var, control var,
/// treated n, control n)`.
fn arm_summary(assigned: &[bool], y: &[f64]) -> (f64, f64, f64, f64, f64, f64) {
    let side = |flag: bool| {
        let values: Vec<f64> =
            assigned.iter().zip(y).filter(|(a, _)| **a == flag).map(|(_, v)| *v).collect();
        let m = values.len() as f64;
        let mean = values.iter().sum::<f64>() / m;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0);
        (mean, var, m)
    };
    let (m1, v1, n1) = side(true);
    let (m0, v0, n0) = side(false);
    (m1, m0, v1, v0, n1, n0)
}

/// OLS of `y` on `[1, assigned, x1, x2]` by Gauss-Jordan inversion of the normal matrix:
/// the treatment coefficient, its HC0 standard error and its HC2 standard error.
fn ancova_oracle(assigned: &[bool], y: &[f64]) -> (f64, f64, f64) {
    let n = y.len();
    let u = units(n);
    let rows: Vec<[f64; 4]> =
        (0..n).map(|i| [1.0, f64::from(assigned[i]), u.x1[i], u.x2[i]]).collect();
    let mut aug = [[0.0_f64; 8]; 4];
    for r in &rows {
        for i in 0..4 {
            for j in 0..4 {
                aug[i][j] += r[i] * r[j];
            }
        }
    }
    for (i, row) in aug.iter_mut().enumerate() {
        row[4 + i] = 1.0;
    }
    for col in 0..4 {
        let pivot =
            (col..4).max_by(|&a, &b| aug[a][col].abs().total_cmp(&aug[b][col].abs())).unwrap();
        aug.swap(col, pivot);
        let d = aug[col][col];
        for v in &mut aug[col] {
            *v /= d;
        }
        for r in 0..4 {
            if r != col {
                let f = aug[r][col];
                let pivot_row = aug[col];
                for (v, p) in aug[r].iter_mut().zip(pivot_row) {
                    *v -= f * p;
                }
            }
        }
    }
    let inv: Vec<Vec<f64>> = (0..4).map(|i| aug[i][4..].to_vec()).collect();
    let xty: Vec<f64> =
        (0..4).map(|i| rows.iter().zip(y).map(|(r, v)| r[i] * v).sum::<f64>()).collect();
    let beta: Vec<f64> = (0..4).map(|i| (0..4).map(|j| inv[i][j] * xty[j]).sum()).collect();
    let (mut meat0, mut meat2) = (0.0, 0.0);
    for (r, v) in rows.iter().zip(y) {
        let residual = v - (0..4).map(|k| beta[k] * r[k]).sum::<f64>();
        let leverage: f64 =
            (0..4).map(|i| (0..4).map(|j| r[i] * inv[i][j] * r[j]).sum::<f64>()).sum();
        let weight: f64 = (0..4).map(|i| inv[1][i] * r[i]).sum();
        meat0 += (weight * residual).powi(2);
        meat2 += (weight * residual).powi(2) / (1.0 - leverage);
    }
    (beta[1], meat0.sqrt(), meat2.sqrt())
}

/// The 97.5th percentile of the standard normal.
const Z975: f64 = 1.959_963_984_540_054;

/// Student-t quantile by bisection on the integrated density (`ln_gamma` normalization).
fn student_quantile_975(df: f64) -> f64 {
    let ln_norm = antecedent_stats::ln_gamma(f64::midpoint(df, 1.0))
        - antecedent_stats::ln_gamma(df / 2.0)
        - 0.5 * (df * std::f64::consts::PI).ln();
    let pdf = |t: f64| (ln_norm - f64::midpoint(df, 1.0) * (1.0 + t * t / df).ln()).exp();
    // P(0 < T < x) by Simpson's rule; the target is 0.475.
    let half_mass = |x: f64| {
        let steps = 4000;
        let h = x / f64::from(steps);
        let mut sum = pdf(0.0) + pdf(x);
        for k in 1..steps {
            sum += pdf(h * f64::from(k)) * if k % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * h / 3.0
    };
    let (mut lo, mut hi) = (0.0_f64, 10.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if half_mass(mid) < 0.475 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Each published interval is the estimator a reader would write down: the difference in means
/// with Neyman's variance and the normal 1.96 for a complete randomization, the
/// Horvitz-Thompson score contrast for independent assignment, ANCOVA with the HC0 sandwich, and
/// Welch-type Student intervals for a weak arm. Each is recomputed here from the generating
/// equations, so a wrong divisor, weighting, variance or reference quantile is caught to the
/// last digits, not by a band around the known effect.
#[test]
fn the_scored_intervals_equal_their_hand_computed_constructions() {
    let n = 300;
    let nf = n as f64;

    // Complete randomization, 150 treated: difference in means, Neyman variance, z = 1.96.
    let (assigned, y) = simulated(n, Adjustment::Score, Assignment::Complete(150), 7);
    let (m1, m0, v1, v0, n1, n0) = arm_summary(&assigned, &y);
    let (_, result, _) = run_trial(n, Adjustment::Score, Assignment::Complete(150), 7);
    let fit = result.randomized_effect().expect("a randomized effect result");
    let se = (v1 / n1 + v0 / n0).sqrt();
    assert!((fit.effect - (m1 - m0)).abs() < 1e-12, "{} vs {}", fit.effect, m1 - m0);
    assert!((fit.standard_error.unwrap() - se).abs() < 1e-12, "{:?} vs {se}", fit.standard_error);
    let [lower, upper] = fit.interval_95.expect("a complete randomization publishes an interval");
    assert!(
        (lower - (m1 - m0 - Z975 * se)).abs() < 1e-12
            && (upper - (m1 - m0 + Z975 * se)).abs() < 1e-12
    );
    // Coverage of the truth by this interval is measured by `complete_randomization_neyman_interval`.

    // Independent assignment, p = 1/2: the Horvitz-Thompson contrast and the standard error of
    // its per-unit scores.
    let (assigned, y) = simulated(n, Adjustment::Score, Assignment::Bernoulli(0.5), 7);
    let scores: Vec<f64> =
        (0..n).map(|i| if assigned[i] { y[i] / 0.5 } else { -y[i] / 0.5 }).collect();
    let effect = scores.iter().sum::<f64>() / nf;
    let spread = scores.iter().map(|s| (s - effect).powi(2)).sum::<f64>();
    let (_, result, _) = run_trial(n, Adjustment::Score, Assignment::Bernoulli(0.5), 7);
    let fit = result.randomized_effect().unwrap();
    let se = (spread / (nf * (nf - 1.0))).sqrt();
    assert!((fit.effect - effect).abs() < 1e-12, "{} vs {effect}", fit.effect);
    assert!((fit.standard_error.unwrap() - se).abs() < 1e-12, "{:?} vs {se}", fit.standard_error);
    let [lower, upper] = fit.interval_95.unwrap();
    assert!(
        (lower - (effect - Z975 * se)).abs() < 1e-12
            && (upper - (effect + Z975 * se)).abs() < 1e-12
    );

    // ANCOVA on both baselines with the HC0 sandwich, normal reference.
    let (assigned, y) = simulated(n, Adjustment::Ancova, Assignment::Bernoulli(0.5), 7);
    let (beta, hc0, _) = ancova_oracle(&assigned, &y);
    let (_, result, _) = run_trial(n, Adjustment::Ancova, Assignment::Bernoulli(0.5), 7);
    let fit = result.randomized_effect().unwrap();
    assert!((fit.effect - beta).abs() < 1e-9, "{} vs {beta}", fit.effect);
    assert!((fit.standard_error.unwrap() - hc0).abs() < 1e-9, "{:?} vs {hc0}", fit.standard_error);
    let [lower, upper] = fit.interval_95.unwrap();
    assert!(
        (lower - (beta - Z975 * hc0)).abs() < 1e-9 && (upper - (beta + Z975 * hc0)).abs() < 1e-9
    );
    // Coverage by this interval is measured by `randomized_ancova_balanced_interval`.

    // Weak arm, 20 treated of 300, difference in means: Neyman's standard error and a Student
    // reference near Welch's (the Bell-McCaffrey degrees of freedom are within a unit of
    // Welch's here), far from the normal 1.96.
    let (assigned, y) = simulated(n, Adjustment::Score, Assignment::WeakArm { treated: 20 }, 7);
    let (m1, m0, v1, v0, n1, n0) = arm_summary(&assigned, &y);
    let (a, b) = (v1 / n1, v0 / n0);
    let welch = (a + b).powi(2) / (a * a / (n1 - 1.0) + b * b / (n0 - 1.0));
    let (_, result, _) = run_trial(n, Adjustment::Score, Assignment::WeakArm { treated: 20 }, 7);
    let fit = result.randomized_effect().unwrap();
    assert!((fit.effect - (m1 - m0)).abs() < 1e-12);
    assert!((fit.standard_error.unwrap() - (a + b).sqrt()).abs() < 1e-12);
    let [lower, upper] = fit.interval_95.unwrap();
    let ratio = (upper - lower) / (2.0 * fit.standard_error.unwrap());
    assert!((f64::midpoint(upper, lower) - (m1 - m0)).abs() < 1e-12);
    assert!(
        (ratio - student_quantile_975(welch)).abs() < 0.01,
        "reference {ratio} vs Welch t {} at {welch} degrees of freedom",
        student_quantile_975(welch)
    );
    // Coverage by the small-arm intervals is measured by `weak_arm_difference_in_means_hc2_student_interval`
    // and `weak_arm_ancova_hc2_student_interval`.

    // The same arm under ANCOVA: the HC2 standard error and a Student reference.
    let (assigned, y) = simulated(n, Adjustment::Ancova, Assignment::WeakArm { treated: 20 }, 7);
    let (beta, _, hc2) = ancova_oracle(&assigned, &y);
    let (_, result, _) = run_trial(n, Adjustment::Ancova, Assignment::WeakArm { treated: 20 }, 7);
    let fit = result.randomized_effect().unwrap();
    assert!((fit.effect - beta).abs() < 1e-9, "{} vs {beta}", fit.effect);
    assert!((fit.standard_error.unwrap() - hc2).abs() < 1e-9, "{:?} vs {hc2}", fit.standard_error);
    let [lower, upper] = fit.interval_95.unwrap();
    let ratio = (upper - lower) / (2.0 * hc2);
    assert!((ratio - student_quantile_975(welch)).abs() < 0.02, "reference {ratio}");
}

fn weak_arm_uncertainty(adjustment: Adjustment) -> &'static str {
    match adjustment {
        Adjustment::Score | Adjustment::FixedCuped | Adjustment::EstimatedCuped => {
            "complete_difference_in_means_hc2_bell_mccaffrey_student_interval"
        }
        Adjustment::Ancova => "bernoulli_ancova_hc2_bell_mccaffrey_student_interval",
    }
}

#[test]
fn an_assay_keeps_only_the_exact_publisher_of_the_scored_bounds() {
    let mut base = construction("randomized.ancova_itt", "hc2");
    let owner = "capability\tfixture.interval";
    base.unit = Some(owner.into());
    let scope = ScopeFacts {
        row_count: 300,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let scored = (base, scope, "not_applicable");
    let reported = std::slice::from_ref(&scored);
    let bind = |claim, published| keep_exact_publisher(reported, claim, published).0.unit;
    assert_eq!(bind(scored.clone(), true).as_deref(), Some(owner));
    assert_eq!(bind(scored.clone(), false), None);

    let mut other_method = scored.clone();
    other_method.0.interval_method = "percentile_bootstrap".into();
    let mut other_level = scored.clone();
    other_level.0.reported_level = 0.90;
    let mut other_basis = scored.clone();
    other_basis.0.functional = "another_functional".into();
    let mut other_scope = scored.clone();
    other_scope.1.row_count -= 1;
    let mut other_validation = scored.clone();
    other_validation.2 = "unknown";
    for changed in [other_method, other_level, other_basis, other_scope, other_validation] {
        assert_eq!(bind(changed, true), None);
    }
    let ambiguous = [scored.clone(), scored.clone()];
    assert_eq!(keep_exact_publisher(&ambiguous, scored, true).0.unit, None);
}

/// Fixed-seed check of the small-arm routes: a published interval, its own construction label,
/// the Student reference (wider than the normal), and a calibration key apart from the normal
/// interval's.
#[test]
fn the_small_arm_interval_is_published_under_its_own_construction() {
    for adjustment in [Adjustment::Score, Adjustment::Ancova] {
        let (study, result, _) =
            run_trial(300, adjustment, Assignment::WeakArm { treated: 20 }, 7);
        let fit = result.randomized_effect().expect("a randomized effect result");
        let [lower, upper] = fit.interval_95.expect("a 20-participant arm publishes an interval");
        assert_eq!(fit.uncertainty.as_ref(), weak_arm_uncertainty(adjustment));
        assert!(lower < upper);
        let standard_error = fit.standard_error.expect("the interval carries its standard error");
        assert!(
            (upper - lower) / (2.0 * standard_error) > 1.96,
            "a Student reference, not the normal"
        );
        let (construction, _, _) = constructions(&study.inspect().expect("inspect"), &result)
            .into_iter()
            .find(|(construction, _, _)| construction.interval_method == INTERVAL)
            .expect("an analytic interval is reported");
        assert_eq!(construction.se_kind, "hc2");
    }
}
