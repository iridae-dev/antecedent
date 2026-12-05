//! The temporal-design support rows through the public study flow, against the independent
//! truths of their kernel checks.
//!
//! Every test runs `Study::tabular(..).query(CausalQuery::TemporalDesign(..))` on a panel that
//! meets its support row, asserts the result names that row's unit, and compares the published
//! section with a value worked out here from the panel alone:
//!
//! * the frequentist arm and dose designs against the Horvitz-Thompson (or inverse-density
//!   kernel) cluster ratio and its linearised cluster-robust sandwich
//!   `sqrt(G / (G - 1) sum_g (S_g - theta n_g)^2) / n`, summed row by row as in the exact-rational
//!   reference and the hand-kernel check, and the local-quadratic level against a weighted least
//!   squares solved by Cramer's rule with the sandwich of its smoother weights;
//! * the cluster Bayesian bootstraps on panels of two unit types (every unit of a type has the
//!   same decisions and outcomes, and the same number of pairs): a draw is then
//!   `W theta_1 + (1 - W) theta_2` with `W`, the Dirichlet(1, ..., 1) mass of the first type,
//!   distributed `Beta(n_1, n_2)`. Its mean and spread are closed forms and its distribution
//!   function is the binomial tail `I_w(a, b) = P(Binomial(a + b - 1, w) >= a)`; the published
//!   endpoints must sit at the 2.5% and 97.5% points of that law within five binomial standard
//!   errors of the draw count. This is the two-cluster uniform law of the kernel checks with
//!   the units replicated to the row's size;
//! * the misclassification-corrected two-arm routes on binary panels with validation counts:
//!   the normal interval against the hand ratio and sandwich inverted through the Youden index
//!   with the delta-method validation terms written out, and the posterior of identical units
//!   (whose draws vary only through the Beta sensitivity and specificity draws) against the
//!   moments and distribution function of that law by quadrature;
//! * the weighted median on two unit types whose median switches at half the mass, so the
//!   bootstrap and the posterior put all their mass on two known values with known
//!   probabilities;
//! * regime survival on the multiprecision g-formula reference's uncensored design with every
//!   subject replicated ten times: the maximum-likelihood fits and the smallest
//!   regime-consistent probability are unchanged by replication, and the g-formula average over
//!   more innovation paths is held to the reference within the reference's own Monte Carlo
//!   tolerance;
//! * the simultaneous band and the Holm-adjusted p-values of the frequentist designs on noisy
//!   panels: the band's critical value against the exact 95% point of the largest absolute
//!   coordinate of a normal vector with the hand sandwich correlation (by quadrature), within
//!   four Monte Carlo standard errors of the route's multiplier replicates, its envelope against
//!   the hand estimate and standard error, and each Holm-adjusted p-value against Holm's
//!   step-down over the two-sided normal p-values of the hand estimates.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "small counts convert exactly; a fixture and its truth read as one sequence"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult, TemporalDesignEstimate};
use antecedent_core::{
    CausalQuery, OutcomeMisclassification, TemporalAssignment, TemporalDesignFunctional,
    TemporalDesignQuery, TemporalDoseTarget, VariableId,
};
use antecedent_data::TabularData;

/// The 97.5% point of the standard normal law.
const Z: f64 = 1.959_963_984_540_054;
/// Posterior draws of every exact-law check.
const DRAWS: usize = 4000;
/// Units of the first and second type in the arm and dose panels.
const FIRST: usize = 80;
const SECOND: usize = 80;

const RATIO_NORMAL: &str = "cluster_robust_ratio_normal";
const UNIT_POSTERIOR: &str = "bayesian_bootstrap_over_clusters";
const NORMAL_CLAIM: &str = "pointwise_95_normal_interval";
const POSTERIOR_CLAIM: &str = "pointwise_95_posterior_quantiles";

// ------------------------------------------------------------------ the public route

fn labels(values: &[String]) -> Arc<[Arc<str>]> {
    values.iter().map(|value| Arc::<str>::from(value.as_str())).collect::<Vec<_>>().into()
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

fn run(
    data: &TabularData,
    query: TemporalDesignQuery,
    inference: InferenceMode,
    replicates: u32,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(11);
    let mut builder =
        Study::tabular(data.clone()).query(CausalQuery::TemporalDesign(query)).inference(inference);
    if replicates > 0 {
        builder = builder.bootstrap_replicates(replicates);
    }
    builder.build().unwrap().run(&ctx).unwrap()
}

fn section(result: &StudyResult) -> &TemporalDesignEstimate {
    result.temporal_design().expect("a temporal design section")
}

/// The result states its support row and names that row's unit.
fn assert_unit(result: &StudyResult, design: &str, method: &str, claim: &str) {
    assert!(result.states_section_row(), "{design} {method}: the panel meets the row");
    let id = format!("temporal_design:{design}:{method}:{claim}");
    assert_eq!(result.unit().map(UnitRef::record_id).as_deref(), Some(id.as_str()));
    assert_eq!(&*section(result).uncertainty, method);
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {actual} vs {expected}"
    );
}

// ------------------------------------------------------------------ independent truths

/// A unit-period panel: one row per decision, paired at lag zero with its own outcome.
#[derive(Default)]
struct Panel {
    units: Vec<String>,
    periods: Vec<i64>,
    outcome: Vec<f64>,
    /// Independent cluster of each row.
    cluster: Vec<usize>,
    /// Whether each cluster is of the first type.
    first_type: Vec<bool>,
}

impl Panel {
    fn push(&mut self, unit: String, period: i64, outcome: f64, cluster: usize) {
        self.units.push(unit);
        self.periods.push(period);
        self.outcome.push(outcome);
        self.cluster.push(cluster);
    }

    fn data(&self) -> TabularData {
        TabularData::from_f64_columns([("y", self.outcome.as_slice())]).unwrap()
    }

    fn clusters(&self) -> usize {
        self.first_type.len()
    }
}

/// Per-cluster score sums and pair counts of row-major per-pair scores.
fn accumulate(scores: &[Vec<f64>], panel: &Panel) -> (Vec<Vec<f64>>, Vec<f64>) {
    let k = scores[0].len();
    let mut sums = vec![vec![0.0; k]; panel.clusters()];
    let mut counts = vec![0.0; panel.clusters()];
    for (score, g) in scores.iter().zip(&panel.cluster) {
        for (sum, value) in sums[*g].iter_mut().zip(score) {
            *sum += value;
        }
        counts[*g] += 1.0;
    }
    (sums, counts)
}

/// `(estimate, standard error)` of every coordinate: the cluster ratio `sum S_g / sum n_g` and
/// `sqrt(G / (G - 1) sum_g (S_g - theta n_g)^2) / n`.
fn ratio_normal(sums: &[Vec<f64>], counts: &[f64]) -> Vec<(f64, f64)> {
    let g = sums.len() as f64;
    let n: f64 = counts.iter().sum();
    (0..sums[0].len())
        .map(|j| {
            let theta = sums.iter().map(|s| s[j]).sum::<f64>() / n;
            let squares: f64 =
                sums.iter().zip(counts).map(|(s, c)| (s[j] - theta * c).powi(2)).sum();
            (theta, (g / (g - 1.0) * squares).sqrt() / n)
        })
        .collect()
}

/// The published normal interval equals the hand ratio and sandwich.
fn assert_normal_section(fit: &TemporalDesignEstimate, expected: &[(f64, f64)]) {
    assert_eq!(fit.estimate.len(), expected.len());
    for (j, (theta, se)) in expected.iter().enumerate() {
        let name = &fit.coordinates[j];
        assert!(*se > 0.0, "{name}: the two unit types differ");
        close(fit.estimate[j], *theta, 1e-10, &format!("{name} estimate"));
        close(fit.standard_error[j], *se, 1e-9, &format!("{name} se"));
        close(fit.lower[j], theta - Z * se, 1e-9, &format!("{name} lower"));
        close(fit.upper[j], theta + Z * se, 1e-9, &format!("{name} upper"));
    }
}

/// `I_x(a, b)` for integer `a, b`: `P(Binomial(a + b - 1, x) >= a)`.
fn beta_cdf(x: f64, a: usize, b: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let m = a + b - 1;
    let (log_x, log_rest) = (x.ln(), (-x).ln_1p());
    let mut log_choose = 0.0;
    let mut total = 0.0;
    for j in 0..=m {
        if j > 0 {
            log_choose += ((m - j + 1) as f64 / j as f64).ln();
        }
        if j >= a {
            total += (log_choose + j as f64 * log_x + (m - j) as f64 * log_rest).exp();
        }
    }
    total.min(1.0)
}

/// The law of `W first + (1 - W) second` with `W ~ Beta(n_first, n_second)`, per coordinate.
struct TwoTypeLaw {
    first: Vec<f64>,
    second: Vec<f64>,
    n_first: usize,
    n_second: usize,
}

impl TwoTypeLaw {
    /// From per-cluster sums: every cluster of a type has the same ratio and every cluster the
    /// same pair count, so the Dirichlet-weighted ratio is the weighted mean of the two.
    fn from_clusters(sums: &[Vec<f64>], counts: &[f64], first_type: &[bool]) -> Self {
        let ratio = |g: usize| -> Vec<f64> { sums[g].iter().map(|s| s / counts[g]).collect() };
        let a = first_type.iter().position(|t| *t).unwrap();
        let b = first_type.iter().position(|t| !*t).unwrap();
        let (first, second) = (ratio(a), ratio(b));
        for (g, is_first) in first_type.iter().enumerate() {
            assert!((counts[g] - counts[a]).abs() < 1e-12, "equal pairs per cluster");
            let own = if *is_first { &first } else { &second };
            for (got, want) in ratio(g).iter().zip(own) {
                assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "one value per type");
            }
        }
        let n_first = first_type.iter().filter(|t| **t).count();
        Self { first, second, n_first, n_second: first_type.len() - n_first }
    }

    /// Share of the law at or below `x` in coordinate `j`.
    fn share_below(&self, j: usize, x: f64) -> f64 {
        let (a, b) = (self.first[j], self.second[j]);
        let w = (x - b) / (a - b);
        let below = beta_cdf(w, self.n_first, self.n_second);
        if a > b { below } else { 1.0 - below }
    }

    /// The posterior mean, spread and both endpoints of every coordinate match the law.
    fn assert_matches(&self, fit: &TemporalDesignEstimate, draws: usize) {
        assert_eq!(fit.draws, Some(draws as u64));
        assert_eq!(fit.estimate.len(), self.first.len());
        let (na, nb) = (self.n_first as f64, self.n_second as f64);
        let n = na + nb;
        let d = draws as f64;
        for j in 0..self.first.len() {
            let name = &fit.coordinates[j];
            let (a, b) = (self.first[j], self.second[j]);
            assert!((a - b).abs() > 1e-6 * a.abs().max(1.0), "{name}: the types differ");
            let mean = (na * a + nb * b) / n;
            let sd = (a - b).abs() * (na * nb / (n * n * (n + 1.0))).sqrt();
            assert!(
                (fit.estimate[j] - mean).abs() <= 5.0 * sd / d.sqrt(),
                "{name}: posterior mean {} vs {mean}",
                fit.estimate[j]
            );
            assert!(
                (fit.standard_error[j] - sd).abs() <= 0.05 * sd,
                "{name}: posterior sd {} vs {sd}",
                fit.standard_error[j]
            );
            for (endpoint, nominal) in [(fit.lower[j], 0.025), (fit.upper[j], 0.975)] {
                let share = self.share_below(j, endpoint);
                let slack = 5.0 * (nominal * (1.0 - nominal) / d).sqrt() + 1.0 / d;
                assert!(
                    (share - nominal).abs() <= slack,
                    "{name}: {endpoint} holds {share} of the law, not {nominal}"
                );
            }
        }
    }
}

// ------------------------------------------------------------------ the arm designs

/// Two-arm panel: 80 + 80 units of ten decisions at probability 0.5, treated at even periods.
/// First type `y = 1 + 0.1 t + 2 A`, second `y = 2 + 0.3 t + 0.5 A`.
fn two_arm_panel() -> (Panel, Vec<bool>, Vec<f64>) {
    let mut panel = Panel::default();
    let (mut assignment, mut probability) = (Vec::new(), Vec::new());
    for g in 0..FIRST + SECOND {
        let first = g < FIRST;
        panel.first_type.push(first);
        for t in 0..10_i64 {
            let a = t % 2 == 0;
            let (tf, af) = (t as f64, f64::from(u8::from(a)));
            let y = if first { 1.0 + 0.1 * tf + 2.0 * af } else { 2.0 + 0.3 * tf + 0.5 * af };
            panel.push(format!("u{g}"), t, y, g);
            assignment.push(a);
            probability.push(0.5);
        }
    }
    (panel, assignment, probability)
}

fn two_arm_query(panel: &Panel, assignment: &[bool], probability: &[f64]) -> TemporalDesignQuery {
    TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&panel.units),
        periods: panel.periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::TwoArm {
            assignment: assignment.into(),
            probability: probability.into(),
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: None,
    }
}

/// `[effect, treated mean, control mean]` scores `[A Y / p - (1 - A) Y / (1 - p), ...]`.
fn two_arm_scores(panel: &Panel, assignment: &[bool], probability: &[f64]) -> Vec<Vec<f64>> {
    panel
        .outcome
        .iter()
        .zip(assignment.iter().zip(probability))
        .map(|(y, (a, p))| {
            let treated = if *a { y / p } else { 0.0 };
            let control = if *a { 0.0 } else { y / (1.0 - p) };
            vec![treated - control, treated, control]
        })
        .collect()
}

fn assert_two_arm_names(fit: &TemporalDesignEstimate) {
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, ["excursion_effect", "treated_mean", "control_mean"]);
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn two_arm_interval_equals_the_hand_cluster_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:two_arm:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    let (panel, assignment, probability) = two_arm_panel();
    let query = two_arm_query(&panel, &assignment, &probability);
    let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
    assert_unit(&result, "two_arm", RATIO_NORMAL, NORMAL_CLAIM);
    let fit = section(&result);
    assert_two_arm_names(fit);
    assert_eq!((fit.clusters, fit.pairs), (160, 1600));
    let (sums, counts) = accumulate(&two_arm_scores(&panel, &assignment, &probability), &panel);
    assert_normal_section(fit, &ratio_normal(&sums, &counts));
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn two_arm_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:two_arm:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    let (panel, assignment, probability) = two_arm_panel();
    let query = two_arm_query(&panel, &assignment, &probability);
    let result = run(&panel.data(), query, bayesian(DRAWS), 0);
    assert_unit(&result, "two_arm", UNIT_POSTERIOR, POSTERIOR_CLAIM);
    let fit = section(&result);
    assert_two_arm_names(fit);
    let (sums, counts) = accumulate(&two_arm_scores(&panel, &assignment, &probability), &panel);
    TwoTypeLaw::from_clusters(&sums, &counts, &panel.first_type).assert_matches(fit, DRAWS);
}

// ------------------------------------------------------------------ validation-corrected two arm

const CORRECTED_NORMAL: &str = "cluster_robust_ratio_normal_with_validation_delta";
const CORRECTED_POSTERIOR: &str = "bayesian_bootstrap_with_beta_validation_draws";
/// Validation counts `(true positive, false negative, true negative, false positive)`:
/// sensitivity 0.9 and specificity 0.85 on 100 + 100 validated records.
const VALIDATION: [u64; 4] = [90, 10, 85, 15];
/// The shift of each two-arm coordinate: the effect is a contrast, the arm means are means.
const TWO_ARM_OFFSET: [f64; 3] = [0.0, 1.0, 1.0];

fn misclassified(mut query: TemporalDesignQuery) -> TemporalDesignQuery {
    let [true_positive, false_negative, true_negative, false_positive] = VALIDATION;
    query.outcome_misclassification = Some(OutcomeMisclassification {
        true_positive,
        false_negative,
        true_negative,
        false_positive,
    });
    query
}

/// Binary two-arm panel of `units` units of ten decisions at probability 0.5, treated at even
/// periods. A unit of the first type records a positive at treated periods below
/// `first.0` and control periods below `first.1`; a unit of the second type likewise with
/// `second`; the first `first_units` units are of the first type.
fn binary_two_arm_panel(
    units: usize,
    first_units: usize,
    first: (i64, i64),
    second: (i64, i64),
) -> (Panel, Vec<bool>, Vec<f64>) {
    let mut panel = Panel::default();
    let (mut assignment, mut probability) = (Vec::new(), Vec::new());
    for g in 0..units {
        let is_first = g < first_units;
        panel.first_type.push(is_first);
        let (treated_below, control_below) = if is_first { first } else { second };
        for t in 0..10_i64 {
            let a = t % 2 == 0;
            let positive = if a { t < treated_below } else { t < control_below };
            panel.push(format!("u{g}"), t, f64::from(u8::from(positive)), g);
            assignment.push(a);
            probability.push(0.5);
        }
    }
    (panel, assignment, probability)
}

/// Two-type binary panel with validation counts; published corrected estimates, standard
/// errors and normal interval against the hand cluster ratio and sandwich of the recorded
/// outcome, inverted through `(theta* - o (1 - sp)) / J` (`J = se + sp - 1`, `o` one for an arm
/// mean and zero for the contrast), with the variance written out as the delta method:
/// `(V_panel + c^2 Var(se) + (o - c)^2 Var(sp)) / J^2`, `Var(se) = se (1 - se) / n_pos` and
/// `Var(sp) = sp (1 - sp) / n_neg` from the independent validation sample.
#[test]
fn validation_corrected_two_arm_interval_equals_the_hand_delta_method() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:two_arm:cluster_robust_ratio_normal_with_validation_delta:pointwise_95_normal_interval"
    );
    // 80 units record positives at treated periods 0, 2, 4 and control period 1; 80 at treated
    // periods 0, 2 and control periods 1, 3, 5. Horvitz-Thompson recorded means: treated
    // 2 (3 + 2) / 20 = 0.5, control 2 (1 + 3) / 20 = 0.4, contrast 0.1.
    let (panel, assignment, probability) = binary_two_arm_panel(160, 80, (6, 2), (4, 6));
    let query = misclassified(two_arm_query(&panel, &assignment, &probability));
    let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
    assert_unit(&result, "two_arm", CORRECTED_NORMAL, NORMAL_CLAIM);
    let fit = section(&result);
    assert_two_arm_names(fit);
    assert_eq!((fit.clusters, fit.pairs), (160, 1600));
    let (sums, counts) = accumulate(&two_arm_scores(&panel, &assignment, &probability), &panel);
    let recorded = ratio_normal(&sums, &counts);

    let [tp, fneg, tn, fpos] = VALIDATION.map(|count| count as f64);
    let se = tp / (tp + fneg);
    let sp = tn / (tn + fpos);
    let (var_se, var_sp) = (se * (1.0 - se) / (tp + fneg), sp * (1.0 - sp) / (tn + fpos));
    let youden = se + sp - 1.0;
    // Corrected means (0.5 - 0.15) / 0.75 = 7/15 and (0.4 - 0.15) / 0.75 = 1/3, contrast 2/15.
    let literal = [2.0 / 15.0, 7.0 / 15.0, 1.0 / 3.0];
    for (j, ((theta, panel_se), offset)) in recorded.iter().zip(TWO_ARM_OFFSET).enumerate() {
        let name = &fit.coordinates[j];
        assert!(*panel_se > 0.0, "{name}: the two unit types differ");
        let corrected = (theta - offset * (1.0 - sp)) / youden;
        close(corrected, literal[j], 1e-12, &format!("{name} hand inversion"));
        let variance = (panel_se * panel_se
            + corrected * corrected * var_se
            + (offset - corrected).powi(2) * var_sp)
            / (youden * youden);
        let standard_error = variance.sqrt();
        close(fit.estimate[j], corrected, 1e-10, &format!("{name} estimate"));
        close(fit.standard_error[j], standard_error, 1e-9, &format!("{name} se"));
        close(fit.lower[j], corrected - Z * standard_error, 1e-9, &format!("{name} lower"));
        close(fit.upper[j], corrected + Z * standard_error, 1e-9, &format!("{name} upper"));
        // The validation terms widen the interval beyond the rescaled panel sandwich.
        assert!(standard_error > panel_se / youden, "{name}: the validation term is carried");
    }
}

/// Beta density at `x` for integer parameters `a, b >= 1`.
fn beta_density(x: f64, a: usize, b: usize) -> f64 {
    if x <= 0.0 || x >= 1.0 {
        return 0.0;
    }
    let ln_factorial = |m: usize| (2..=m).map(|i| (i as f64).ln()).sum::<f64>();
    let ln_norm = ln_factorial(a + b - 1) - ln_factorial(a - 1) - ln_factorial(b - 1);
    (ln_norm + (a - 1) as f64 * x.ln() + (b - 1) as f64 * (-x).ln_1p()).exp()
}

/// The law of `(m - o (1 - sp)) / (se + sp - 1)` per coordinate, with `se ~ Beta(tp + 1, fn +
/// 1)` and `sp ~ Beta(tn + 1, fp + 1)` independent: the posterior of a panel whose clusters are
/// all identical, so every Dirichlet weighting leaves the recorded estimate `m` fixed.
struct ValidationLaw {
    recorded: Vec<f64>,
    sensitivity: (usize, usize),
    specificity: (usize, usize),
}

impl ValidationLaw {
    fn new(recorded: Vec<f64>) -> Self {
        let [tp, fneg, tn, fpos] = VALIDATION.map(|count| usize::try_from(count).unwrap());
        Self { recorded, sensitivity: (tp + 1, fneg + 1), specificity: (tn + 1, fpos + 1) }
    }

    /// `P(value <= x)` for `x > 0`: given `sp = s`, the value is at most `x` exactly when
    /// `se >= (m - o (1 - s) + x (1 - s)) / x`, integrated against the specificity density.
    fn share_below(&self, j: usize, x: f64) -> f64 {
        assert!(x > 0.0);
        let (m, o) = (self.recorded[j], TWO_ARM_OFFSET[j]);
        let (a, b) = self.sensitivity;
        let (c, d) = self.specificity;
        simpson(0.0, 1.0, 4000, |s| {
            let threshold = (m - o * (1.0 - s) + x * (1.0 - s)) / x;
            beta_density(s, c, d) * (1.0 - beta_cdf(threshold, a, b))
        })
    }

    /// `(mass, mean, standard deviation)` of coordinate `j` by product Simpson over
    /// `[0.55, 1]^2`, where `se + sp - 1 >= 0.1`; both Beta laws put at most about `1e-10` below
    /// 0.55 (more than eight of their standard deviations below their means).
    fn moments(&self, j: usize) -> (f64, f64, f64) {
        let (m, o) = (self.recorded[j], TWO_ARM_OFFSET[j]);
        let (a, b) = self.sensitivity;
        let (c, d) = self.specificity;
        let integral = |power: i32| {
            simpson(0.55, 1.0, 600, |se| {
                beta_density(se, a, b)
                    * simpson(0.55, 1.0, 600, |sp| {
                        beta_density(sp, c, d)
                            * ((m - o * (1.0 - sp)) / (se + sp - 1.0)).powi(power)
                    })
            })
        };
        let mass = integral(0);
        let mean = integral(1) / mass;
        let second = integral(2) / mass;
        (mass, mean, (second - mean * mean).sqrt())
    }
}

/// One hundred identical binary units with validation counts: every Dirichlet weighting leaves
/// the recorded means at 0.6 (treated) and 0.4 (control), so each posterior draw is the
/// inversion at one Beta(91, 11) sensitivity and Beta(86, 16) specificity draw. Published
/// posterior mean and spread against the exact law's moments, and the 2.5/97.5 endpoints
/// against its distribution function, both by quadrature of the two independent Beta laws:
/// mean within five Monte Carlo standard errors, spread within 5% (about six standard errors of
/// a sample standard deviation at 4000 draws), endpoints within five binomial standard errors.
#[test]
fn validation_corrected_two_arm_posterior_follows_the_exact_beta_validation_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:two_arm:bayesian_bootstrap_with_beta_validation_draws:pointwise_95_posterior_quantiles"
    );
    // Positives at treated periods 0, 2, 4 and control periods 1, 3: recorded means
    // 2 * 3 / 10 = 0.6 and 2 * 2 / 10 = 0.4.
    let (panel, assignment, probability) = binary_two_arm_panel(100, 100, (6, 4), (6, 4));
    let query = misclassified(two_arm_query(&panel, &assignment, &probability));
    let result = run(&panel.data(), query, bayesian(DRAWS), 0);
    assert_unit(&result, "two_arm", CORRECTED_POSTERIOR, POSTERIOR_CLAIM);
    let fit = section(&result);
    assert_two_arm_names(fit);
    assert_eq!((fit.clusters, fit.pairs), (100, 1000));
    assert_eq!(fit.draws, Some(DRAWS as u64));
    let (sums, counts) = accumulate(&two_arm_scores(&panel, &assignment, &probability), &panel);
    let recorded: Vec<f64> = ratio_normal(&sums, &counts).iter().map(|(theta, _)| *theta).collect();
    for (got, want) in recorded.iter().zip([0.2, 0.6, 0.4]) {
        close(*got, want, 1e-12, "recorded mean");
    }
    let law = ValidationLaw::new(recorded);
    let d = DRAWS as f64;
    for j in 0..3 {
        let name = &fit.coordinates[j];
        let (mass, mean, sd) = law.moments(j);
        assert!((mass - 1.0).abs() < 1e-8, "{name}: quadrature mass {mass}");
        assert!(sd > 0.01, "{name}: the validation draws spread the posterior");
        assert!(
            (fit.estimate[j] - mean).abs() <= 5.0 * sd / d.sqrt(),
            "{name}: posterior mean {} vs {mean}",
            fit.estimate[j]
        );
        assert!(
            (fit.standard_error[j] - sd).abs() <= 0.05 * sd,
            "{name}: posterior sd {} vs {sd}",
            fit.standard_error[j]
        );
        for (endpoint, nominal) in [(fit.lower[j], 0.025), (fit.upper[j], 0.975)] {
            let share = law.share_below(j, endpoint);
            let slack = 5.0 * (nominal * (1.0 - nominal) / d).sqrt() + 1.0 / d;
            assert!(
                (share - nominal).abs() <= slack,
                "{name}: {endpoint} holds {share} of the law, not {nominal}"
            );
        }
    }
}

const ARMS: [&str; 3] = ["low", "mid", "high"];
const ARM_PROBABILITIES: [f64; 3] = [0.4, 0.3, 0.3];

/// Three arms at probabilities 0.4, 0.3, 0.3: 65 + 65 units of six decisions realizing arms
/// low, mid, high, low, mid, high. First type `y = (1, 2, 4)[arm] + 0.1 t`, second
/// `y = (2, 2.5, 6)[arm] - 0.05 t`.
fn multi_arm_panel() -> (Panel, Vec<usize>) {
    let mut panel = Panel::default();
    let mut assignment = Vec::new();
    for g in 0..130 {
        let first = g < 65;
        panel.first_type.push(first);
        for t in 0..6_i64 {
            let arm = usize::try_from(t % 3).unwrap();
            let tf = t as f64;
            let y = if first {
                [1.0, 2.0, 4.0][arm] + 0.1 * tf
            } else {
                [2.0, 2.5, 6.0][arm] - 0.05 * tf
            };
            panel.push(format!("u{g}"), t, y, g);
            assignment.push(arm);
        }
    }
    (panel, assignment)
}

fn multi_arm_query(panel: &Panel, assignment: &[usize], categorical: bool) -> TemporalDesignQuery {
    let rows = panel.outcome.len();
    TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&panel.units),
        periods: panel.periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::MultiArm {
            assignment: assignment.into(),
            probabilities: vec![ARM_PROBABILITIES.to_vec(); rows].into(),
            arms: labels(&ARMS.map(str::to_owned)),
            categorical,
            ordered: categorical,
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.1,
        outcome_misclassification: None,
    }
}

/// Contrasts against the first arm, the adjacent steps when ordered, then the arm means, each
/// from the arm-mean score `1{A = a} Y / P(A = a)`.
fn multi_arm_scores(panel: &Panel, assignment: &[usize], ordered: bool) -> Vec<Vec<f64>> {
    panel
        .outcome
        .iter()
        .zip(assignment)
        .map(|(y, arm)| {
            let mut means = [0.0; 3];
            means[*arm] = y / ARM_PROBABILITIES[*arm];
            let mut scores = vec![means[1] - means[0], means[2] - means[0]];
            if ordered {
                scores.push(means[2] - means[1]);
            }
            scores.extend_from_slice(&means);
            scores
        })
        .collect()
}

fn assert_multi_arm_names(fit: &TemporalDesignEstimate, ordered: bool) {
    let mut expected = vec!["contrast:mid-low", "contrast:high-low"];
    if ordered {
        expected.push("step:high-mid");
    }
    expected.extend(["mean:low", "mean:mid", "mean:high"]);
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, expected);
}

fn check_multi_arm(categorical: bool, posterior: bool) {
    let design = if categorical { "categorical" } else { "multi_arm" };
    let (panel, assignment) = multi_arm_panel();
    let query = multi_arm_query(&panel, &assignment, categorical);
    let inference = if posterior { bayesian(DRAWS) } else { InferenceMode::Frequentist };
    let result = run(&panel.data(), query, inference, 0);
    let fit = section(&result);
    assert_eq!(&*fit.design, design);
    assert_multi_arm_names(fit, categorical);
    let (sums, counts) = accumulate(&multi_arm_scores(&panel, &assignment, categorical), &panel);
    if posterior {
        assert_unit(&result, design, UNIT_POSTERIOR, POSTERIOR_CLAIM);
        TwoTypeLaw::from_clusters(&sums, &counts, &panel.first_type).assert_matches(fit, DRAWS);
    } else {
        assert_unit(&result, design, RATIO_NORMAL, NORMAL_CLAIM);
        assert_eq!((fit.clusters, fit.pairs), (130, 780));
        assert_normal_section(fit, &ratio_normal(&sums, &counts));
    }
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn multi_arm_interval_equals_the_hand_cluster_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:multi_arm:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_multi_arm(false, false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn multi_arm_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:multi_arm:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_multi_arm(false, true);
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn categorical_interval_equals_the_hand_cluster_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:categorical:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_multi_arm(true, false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn categorical_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:categorical:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_multi_arm(true, true);
}

/// Two factors each at probability 0.5 (every cell 0.25): 80 + 80 units of five decisions in
/// cells 00, 10, 01, 11, 00. First type `y = 1 + a + 0.5 b + 0.4 ab + 0.1 t`, second
/// `y = 2.2 + 0.2 a + 1.5 b - 0.3 ab - 0.1 t`.
fn factorial_panel() -> (Panel, Vec<bool>, Vec<bool>) {
    let cells = [(false, false), (true, false), (false, true), (true, true), (false, false)];
    let mut panel = Panel::default();
    let (mut first_factor, mut second_factor) = (Vec::new(), Vec::new());
    for g in 0..FIRST + SECOND {
        let first = g < FIRST;
        panel.first_type.push(first);
        for (t, (a, b)) in (0_i64..).zip(cells) {
            let (tf, af, bf) = (t as f64, f64::from(u8::from(a)), f64::from(u8::from(b)));
            let y = if first {
                1.0 + af + 0.5 * bf + 0.4 * af * bf + 0.1 * tf
            } else {
                2.2 + 0.2 * af + 1.5 * bf - 0.3 * af * bf - 0.1 * tf
            };
            panel.push(format!("u{g}"), t, y, g);
            first_factor.push(a);
            second_factor.push(b);
        }
    }
    (panel, first_factor, second_factor)
}

/// Main effects, interaction, then the cell means `00, 10, 01, 11` of `1{cell} Y / 0.25`.
fn factorial_scores(panel: &Panel, first: &[bool], second: &[bool]) -> Vec<Vec<f64>> {
    panel
        .outcome
        .iter()
        .zip(first.iter().zip(second))
        .map(|(y, (a, b))| {
            let mut mu = [0.0; 4];
            mu[usize::from(*a) + 2 * usize::from(*b)] = y / 0.25;
            let mut scores = vec![
                0.5 * ((mu[1] - mu[0]) + (mu[3] - mu[2])),
                0.5 * ((mu[2] - mu[0]) + (mu[3] - mu[1])),
                mu[3] - mu[1] - mu[2] + mu[0],
            ];
            scores.extend_from_slice(&mu);
            scores
        })
        .collect()
}

fn check_factorial(posterior: bool) {
    let (panel, first, second) = factorial_panel();
    let rows = panel.outcome.len();
    let query = TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&panel.units),
        periods: panel.periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::Factorial {
            first: first.as_slice().into(),
            first_probability: vec![0.5; rows].into(),
            second: second.as_slice().into(),
            second_probability: vec![0.5; rows].into(),
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: None,
    };
    let inference = if posterior { bayesian(DRAWS) } else { InferenceMode::Frequentist };
    let result = run(&panel.data(), query, inference, 0);
    let fit = section(&result);
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(
        names,
        [
            "main_effect:first",
            "main_effect:second",
            "interaction",
            "mean:cell:00",
            "mean:cell:10",
            "mean:cell:01",
            "mean:cell:11"
        ]
    );
    let (sums, counts) = accumulate(&factorial_scores(&panel, &first, &second), &panel);
    if posterior {
        assert_unit(&result, "factorial", UNIT_POSTERIOR, POSTERIOR_CLAIM);
        TwoTypeLaw::from_clusters(&sums, &counts, &panel.first_type).assert_matches(fit, DRAWS);
    } else {
        assert_unit(&result, "factorial", RATIO_NORMAL, NORMAL_CLAIM);
        assert_eq!((fit.clusters, fit.pairs), (160, 800));
        assert_normal_section(fit, &ratio_normal(&sums, &counts));
    }
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn factorial_interval_equals_the_hand_cluster_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:factorial:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_factorial(false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn factorial_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:factorial:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_factorial(true);
}

/// Interference clusters of two members over four periods, each member assigned with
/// probability 0.5 (every exposure 0.5 * 0.5): (member 0, member 1) treated as (1, 0), (0, 1),
/// (1, 1), (0, 0). 80 + 80 clusters; first type `y = 1 + own + 0.6 peer + 0.1 t + 0.2 m`,
/// second `y = 0.5 + 0.3 own + 1.2 peer - 0.1 t`.
fn interference_panel() -> (Panel, Vec<bool>, Vec<String>) {
    let pattern = [[true, false], [false, true], [true, true], [false, false]];
    let mut panel = Panel::default();
    let (mut assignment, mut groups) = (Vec::new(), Vec::new());
    for g in 0..FIRST + SECOND {
        let first = g < FIRST;
        panel.first_type.push(first);
        for (t, treated) in (0_i64..).zip(pattern) {
            for member in 0..2_usize {
                let own = f64::from(u8::from(treated[member]));
                let peer = f64::from(u8::from(treated[1 - member]));
                let (tf, mf) = (t as f64, member as f64);
                let y = if first {
                    1.0 + own + 0.6 * peer + 0.1 * tf + 0.2 * mf
                } else {
                    0.5 + 0.3 * own + 1.2 * peer - 0.1 * tf
                };
                panel.push(format!("g{g}m{member}"), t, y, g);
                assignment.push(treated[member]);
                groups.push(format!("g{g}"));
            }
        }
    }
    (panel, assignment, groups)
}

/// Direct, spillover and total effects, then the exposure means `(own, peers)` in the order
/// `(0,0), (1,0), (0,1), (1,1)` of `1{exposure} Y / (P(own) P(peers))`, here `Y / 0.25`.
fn interference_scores(panel: &Panel, assignment: &[bool]) -> Vec<Vec<f64>> {
    (0..panel.outcome.len())
        .map(|row| {
            // Rows alternate member 0, member 1 within a cluster-period.
            let peer = if row % 2 == 0 { row + 1 } else { row - 1 };
            let exposure = usize::from(assignment[row]) + 2 * usize::from(assignment[peer]);
            let mut mu = [0.0; 4];
            mu[exposure] = panel.outcome[row] / (0.5 * 0.5);
            let mut scores = vec![mu[1] - mu[0], mu[2] - mu[0], mu[3] - mu[0]];
            scores.extend_from_slice(&mu);
            scores
        })
        .collect()
}

fn check_interference(posterior: bool) {
    let (panel, assignment, groups) = interference_panel();
    let rows = panel.outcome.len();
    let query = TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&panel.units),
        periods: panel.periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::Interference {
            assignment: assignment.as_slice().into(),
            probability: vec![0.5; rows].into(),
            clusters: labels(&groups),
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: None,
    };
    let inference = if posterior { bayesian(DRAWS) } else { InferenceMode::Frequentist };
    let result = run(&panel.data(), query, inference, 0);
    let fit = section(&result);
    assert_eq!(&*fit.design, "interference");
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(
        names,
        [
            "direct_effect",
            "spillover_effect",
            "total_effect",
            "mean:own0_peers0",
            "mean:own1_peers0",
            "mean:own0_peers1",
            "mean:own1_peers1"
        ]
    );
    let (sums, counts) = accumulate(&interference_scores(&panel, &assignment), &panel);
    if posterior {
        assert_unit(&result, "interference", UNIT_POSTERIOR, POSTERIOR_CLAIM);
        TwoTypeLaw::from_clusters(&sums, &counts, &panel.first_type).assert_matches(fit, DRAWS);
    } else {
        assert_unit(&result, "interference", RATIO_NORMAL, NORMAL_CLAIM);
        assert_eq!((fit.clusters, fit.pairs), (160, 1280));
        assert_normal_section(fit, &ratio_normal(&sums, &counts));
    }
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn interference_interval_equals_the_hand_cluster_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:interference:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_interference(false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn interference_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:interference:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_interference(true);
}

// ------------------------------------------------------------------ the dose designs

const BANDWIDTH: f64 = 0.4;
const DENSITY: f64 = 0.5;
const GRID: [f64; 3] = [0.8, 1.0, 1.2];

fn quadratic(d: f64) -> f64 {
    1.0 + d + 0.5 * d * d
}

fn other_quadratic(d: f64) -> f64 {
    3.0 - d + 2.0 * d * d
}

/// 80 + 80 units sharing ten doses 0.55 to 1.45 at recorded density 0.5; the first type's
/// outcomes lie on [`quadratic`], the second's on [`other_quadratic`].
fn dose_panel() -> (Panel, Vec<f64>) {
    let mut panel = Panel::default();
    let mut dose = Vec::new();
    for g in 0..FIRST + SECOND {
        let first = g < FIRST;
        panel.first_type.push(first);
        for i in 0..10_i64 {
            let d = 0.55 + 0.1 * i as f64;
            let y = if first { quadratic(d) } else { other_quadratic(d) };
            panel.push(format!("u{g}"), i, y, g);
            dose.push(d);
        }
    }
    (panel, dose)
}

fn dose_query(panel: &Panel, dose: &[f64], target: TemporalDoseTarget) -> TemporalDesignQuery {
    TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&panel.units),
        periods: panel.periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::Dose {
            dose: dose.into(),
            density: vec![DENSITY; dose.len()].into(),
            bandwidth: BANDWIDTH,
            target,
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: None,
    }
}

/// Gaussian density with standard deviation `h` at `u`.
fn kernel_density(u: f64, h: f64) -> f64 {
    let z = u / h;
    (-0.5 * z * z).exp() / (h * (2.0 * std::f64::consts::PI).sqrt())
}

/// Inverse-density kernel score `K_h(d - at) Y / density` of every decision at each dose.
fn kernel_scores(panel: &Panel, dose: &[f64], at: &[f64]) -> Vec<Vec<f64>> {
    panel
        .outcome
        .iter()
        .zip(dose)
        .map(|(y, d)| at.iter().map(|a| kernel_density(d - a, BANDWIDTH) * y / DENSITY).collect())
        .collect()
}

/// `[s(1.2) - s(0.8), s(1.2), s(0.8)]` of the smoothed contrast.
fn contrast_scores(panel: &Panel, dose: &[f64]) -> Vec<Vec<f64>> {
    kernel_scores(panel, dose, &[1.2, 0.8])
        .into_iter()
        .map(|s| vec![s[0] - s[1], s[0], s[1]])
        .collect()
}

fn check_smoothed(curve: bool, posterior: bool) {
    let design = if curve { "smoothed_dose" } else { "continuous_dose" };
    let (panel, dose) = dose_panel();
    let target = if curve {
        TemporalDoseTarget::SmoothedCurve { grid: Arc::from(GRID) }
    } else {
        TemporalDoseTarget::SmoothedContrast { active: 1.2, control: 0.8 }
    };
    let inference = if posterior { bayesian(DRAWS) } else { InferenceMode::Frequentist };
    let result = run(&panel.data(), dose_query(&panel, &dose, target), inference, 0);
    let fit = section(&result);
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    if curve {
        assert_eq!(
            names,
            ["smoothed_response@0.8", "smoothed_response@1", "smoothed_response@1.2"]
        );
    } else {
        assert_eq!(
            names,
            ["smoothed_contrast:1.2-0.8", "smoothed_response@1.2", "smoothed_response@0.8"]
        );
    }
    let scores =
        if curve { kernel_scores(&panel, &dose, &GRID) } else { contrast_scores(&panel, &dose) };
    let (sums, counts) = accumulate(&scores, &panel);
    if posterior {
        assert_unit(&result, design, UNIT_POSTERIOR, POSTERIOR_CLAIM);
        TwoTypeLaw::from_clusters(&sums, &counts, &panel.first_type).assert_matches(fit, DRAWS);
    } else {
        assert_unit(&result, design, RATIO_NORMAL, NORMAL_CLAIM);
        assert_eq!((fit.clusters, fit.pairs), (160, 1600));
        assert!(fit.smoothing_bias_bound.is_none());
        assert_normal_section(fit, &ratio_normal(&sums, &counts));
    }
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn continuous_dose_interval_equals_the_hand_kernel_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:continuous_dose:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_smoothed(false, false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn continuous_dose_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:continuous_dose:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_smoothed(false, true);
}

/// Panel run through Study `TemporalDesign`; published estimates, standard errors and normal
/// interval against the hand ratio and linearised cluster sandwich.
#[test]
fn smoothed_dose_interval_equals_the_hand_kernel_ratio_and_sandwich() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:smoothed_dose:cluster_robust_ratio_normal:pointwise_95_normal_interval"
    );
    check_smoothed(true, false);
}

/// Two-unit-type panel; published posterior mean, spread and 2.5/97.5 endpoints against the exact
/// Beta(n1,n2) mixture law.
#[test]
fn smoothed_dose_posterior_follows_the_exact_two_type_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:smoothed_dose:bayesian_bootstrap_over_clusters:pointwise_95_posterior_quantiles"
    );
    check_smoothed(true, true);
}

fn determinant(a: &[[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Solve the symmetric 3 x 3 system `m x = rhs` by Cramer's rule.
fn cramer(m: &[[f64; 3]; 3], rhs: [f64; 3]) -> [f64; 3] {
    let whole = determinant(m);
    let mut solution = [0.0; 3];
    for (column, value) in solution.iter_mut().enumerate() {
        let mut replaced = *m;
        for (row, entry) in replaced.iter_mut().zip(rhs) {
            row[column] = entry;
        }
        *value = determinant(&replaced) / whole;
    }
    solution
}

/// Inverse-density kernel-weighted least squares of the outcome on `[1, u, u^2]`, `u` the dose
/// minus `at`: the fitted level and its cluster-robust standard error
/// `sqrt(G / (G - 1) sum_g (sum_{p in g} l_p r_p)^2)` from the smoother weights `l_p` of the
/// level and the residuals `r_p`.
fn hand_local_level(panel: &Panel, dose: &[f64], at: f64) -> (f64, f64) {
    let (level, residual) = hand_local_fit(panel, dose, at);
    let g = panel.clusters() as f64;
    (level, (g / (g - 1.0) * residual.iter().map(|r| r * r).sum::<f64>()).sqrt())
}

/// [`hand_local_level`]'s fitted level and per-cluster smoother residual sums
/// `sum_{p in g} l_p r_p`.
fn hand_local_fit(panel: &Panel, dose: &[f64], at: f64) -> (f64, Vec<f64>) {
    let n = dose.len();
    let u: Vec<f64> = dose.iter().map(|d| d - at).collect();
    let omega: Vec<f64> = u.iter().map(|v| kernel_density(*v, BANDWIDTH) / DENSITY).collect();
    let moment = |power: i32| -> f64 { (0..n).map(|p| omega[p] * u[p].powi(power)).sum() };
    let cross = |power: i32| -> f64 {
        (0..n).map(|p| omega[p] * u[p].powi(power) * panel.outcome[p]).sum()
    };
    let m = [
        [moment(0), moment(1), moment(2)],
        [moment(1), moment(2), moment(3)],
        [moment(2), moment(3), moment(4)],
    ];
    let beta = cramer(&m, [cross(0), cross(1), cross(2)]);
    let level_row = cramer(&m, [1.0, 0.0, 0.0]);
    let mut residual = vec![0.0; panel.clusters()];
    for p in 0..n {
        let basis = [1.0, u[p], u[p] * u[p]];
        let smoother: f64 =
            omega[p] * basis.iter().zip(&level_row).map(|(x, r)| x * r).sum::<f64>();
        let fitted: f64 = basis.iter().zip(&beta).map(|(x, b)| x * b).sum();
        residual[panel.cluster[p]] += smoother * (panel.outcome[p] - fitted);
    }
    (beta[0], residual)
}

fn local_quadratic() -> TemporalDoseTarget {
    TemporalDoseTarget::LocalQuadratic {
        grid: Arc::from(GRID),
        derivative: false,
        curvature_bound: Some(0.0),
    }
}

/// Independent weighted least squares with Cramer solve; estimate, SE and interval equal.
#[test]
fn dose_grid_level_interval_equals_an_independent_weighted_least_squares() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:dose_grid:cluster_robust_local_quadratic_bias_aware:pointwise_95_normal_interval"
    );
    let (panel, dose) = dose_panel();
    let query = dose_query(&panel, &dose, local_quadratic());
    let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
    assert_unit(&result, "dose_grid", "cluster_robust_local_quadratic_bias_aware", NORMAL_CLAIM);
    let fit = section(&result);
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, ["level@0.8", "level@1", "level@1.2"]);
    // A zero curvature bound declares no smoothing bias: the interval is the normal interval.
    assert_eq!(fit.smoothing_bias_bound.as_deref(), Some(&[0.0, 0.0, 0.0][..]));
    for (j, at) in GRID.iter().enumerate() {
        let name = &fit.coordinates[j];
        let (level, se) = hand_local_level(&panel, &dose, *at);
        assert!(se > 0.0, "{name}");
        // The pooled fit of the two curves at shared doses is their equal-weight mean.
        close(level, 0.5 * (quadratic(*at) + other_quadratic(*at)), 1e-9, name);
        close(fit.estimate[j], level, 1e-8, name);
        close(fit.standard_error[j], se, 1e-7, name);
        assert!((fit.lower[j] - (level - Z * se)).abs() <= 1e-5 * se + 1e-8, "{name} lower");
        assert!((fit.upper[j] - (level + Z * se)).abs() <= 1e-5 * se + 1e-8, "{name} upper");
    }
}

/// Two-curve panel; posterior against the exact W q1+(1-W) q2 Beta law.
#[test]
fn dose_grid_level_posterior_follows_the_exact_two_curve_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:dose_grid:bayesian_bootstrap_local_quadratic_projection:pointwise_95_posterior_quantiles"
    );
    // Each unit's outcomes lie on its type's quadratic at shared doses, so a Dirichlet-weighted
    // local quadratic returns `W q_1 + (1 - W) q_2` at every grid dose.
    let (panel, dose) = dose_panel();
    let query = dose_query(&panel, &dose, local_quadratic());
    let result = run(&panel.data(), query, bayesian(DRAWS), 0);
    assert_unit(
        &result,
        "dose_grid",
        "bayesian_bootstrap_local_quadratic_projection",
        POSTERIOR_CLAIM,
    );
    let fit = section(&result);
    let law = TwoTypeLaw {
        first: GRID.iter().map(|at| quadratic(*at)).collect(),
        second: GRID.iter().map(|at| other_quadratic(*at)).collect(),
        n_first: FIRST,
        n_second: SECOND,
    };
    law.assert_matches(fit, DRAWS);
}

// ------------------------------------------------------------------ the quantile functional

/// Units of the first and second type of the quantile panel: an odd total, so the first type
/// holds just over half of the unweighted mass and no resample splits it exactly.
const QUANTILE_FIRST: usize = 51;
const QUANTILE_SECOND: usize = 50;

/// 51 + 50 units of six decisions at probability 0.5, treated at even periods. The first type's
/// treated outcomes are 10 and its control outcomes 1; the second's 20 and 5. Every unit carries
/// the same treated and control weight, so with `W` the first type's share of the unit weights
/// the treated median is 10 when `W >= 1/2` and 20 otherwise, and the control median 1 or 5:
/// the effect is 9 or 15.
fn quantile_panel() -> (TabularData, TemporalDesignQuery) {
    let mut panel = Panel::default();
    let (mut assignment, mut probability) = (Vec::new(), Vec::new());
    for g in 0..QUANTILE_FIRST + QUANTILE_SECOND {
        let first = g < QUANTILE_FIRST;
        panel.first_type.push(first);
        for t in 0..6_i64 {
            let a = t % 2 == 0;
            let y = match (first, a) {
                (true, true) => 10.0,
                (true, false) => 1.0,
                (false, true) => 20.0,
                (false, false) => 5.0,
            };
            panel.push(format!("u{g}"), t, y, g);
            assignment.push(a);
            probability.push(0.5);
        }
    }
    let mut query = two_arm_query(&panel, &assignment, &probability);
    query.functional = TemporalDesignFunctional::Quantile { level: 0.5 };
    (panel.data(), query)
}

/// The three coordinates when the first type holds at least half the mass, and otherwise.
const AT_LEAST_HALF: [f64; 3] = [9.0, 10.0, 1.0];
const BELOW_HALF: [f64; 3] = [15.0, 20.0, 5.0];

fn exactly(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-9
}

/// Two-type weighted median; bootstrap interval ends and spread against the exact binomial
/// resampling law.
#[test]
fn quantile_effect_bootstrap_interval_matches_the_exact_two_type_resampling_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:quantile:whole_procedure_cluster_bootstrap_percentile:pointwise_95_percentile_interval"
    );
    let (data, query) = quantile_panel();
    let result = run(&data, query, InferenceMode::Frequentist, 99);
    assert_unit(
        &result,
        "quantile",
        "whole_procedure_cluster_bootstrap_percentile",
        "pointwise_95_percentile_interval",
    );
    let fit = section(&result);
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, ["quantile_effect", "treated_quantile", "control_quantile"]);
    assert_eq!(fit.replicates, Some((99, 0)));
    // 51 of 101 units: the point holds the first type's values.
    for (j, want) in AT_LEAST_HALF.iter().enumerate() {
        assert!(exactly(fit.estimate[j], *want), "{} estimate {}", names[j], fit.estimate[j]);
    }
    // A resample draws K ~ Binomial(101, 51/101) first-type units; it keeps the first type's
    // values when K >= 51. That probability, `P(K >= 51) = I_{51/101}(51, 51)`, is about 0.54,
    // so each value carries far more than 2.5% of the replicates and the percentile interval is
    // the two values.
    let n = QUANTILE_FIRST + QUANTILE_SECOND;
    let share = QUANTILE_FIRST as f64 / n as f64;
    let q = beta_cdf(share, QUANTILE_FIRST, n - QUANTILE_FIRST + 1);
    assert!((0.5..0.6).contains(&q), "{q}");
    for (j, (low, high)) in AT_LEAST_HALF.iter().zip(BELOW_HALF).enumerate() {
        assert!(exactly(fit.lower[j], *low), "{} lower {}", names[j], fit.lower[j]);
        assert!(exactly(fit.upper[j], high), "{} upper {}", names[j], fit.upper[j]);
        // The exact resampling spread of a two-point law, held to 10% as in the kernel check.
        let sd = (high - low) * (q * (1.0 - q)).sqrt();
        let spread = fit.standard_error[j];
        assert!((spread - sd).abs() <= 0.1 * sd, "{} spread {spread} vs {sd}", names[j]);
    }
}

/// Weighted-median posterior against the exact Beta(51,50) switching law.
#[test]
fn quantile_effect_posterior_matches_the_exact_dirichlet_law() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:quantile:bayesian_bootstrap_over_units_weighted_quantile:pointwise_95_posterior_quantiles"
    );
    let (data, query) = quantile_panel();
    let result = run(&data, query, bayesian(DRAWS), 0);
    assert_unit(
        &result,
        "quantile",
        "bayesian_bootstrap_over_units_weighted_quantile",
        POSTERIOR_CLAIM,
    );
    let fit = section(&result);
    assert_eq!(fit.draws, Some(DRAWS as u64));
    // W ~ Beta(51, 50): the first type's values carry P(W >= 1/2).
    let p = 1.0 - beta_cdf(0.5, QUANTILE_FIRST, QUANTILE_SECOND);
    assert!((0.5..0.6).contains(&p), "{p}");
    let d = DRAWS as f64;
    for (j, (low, high)) in AT_LEAST_HALF.iter().zip(BELOW_HALF).enumerate() {
        let name = &fit.coordinates[j];
        let mean = low * p + high * (1.0 - p);
        let sd = (high - low) * (p * (1.0 - p)).sqrt();
        assert!((fit.estimate[j] - mean).abs() <= 5.0 * sd / d.sqrt(), "{name} mean");
        assert!((fit.standard_error[j] - sd).abs() <= 0.05 * sd, "{name} sd");
        // Each value carries about half the mass: the equal-tailed ends are the two values.
        assert!(exactly(fit.lower[j], *low), "{name} lower {}", fit.lower[j]);
        assert!(exactly(fit.upper[j], high), "{name} upper {}", fit.upper[j]);
    }
}

// ------------------------------------------------------------------ regime survival

/// The multiprecision g-formula reference's uncensored design (60 subjects, horizon 3) with
/// every subject replicated `copies` times.
fn replicated_survival_reference(copies: usize) -> (TabularData, TemporalDesignQuery, Vec<f64>) {
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/temporal_regime_survival_reference.json"
    ))
    .unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "no_censoring")
        .expect("the uncensored reference design");
    assert_eq!(case["horizon"].as_u64(), Some(3));
    let rows = case["rows"].as_array().unwrap();
    let (mut units, mut periods) = (Vec::new(), Vec::new());
    let (mut event, mut treated, mut censored, mut confounder) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let flag =
        |row: &serde_json::Value, key: &str| f64::from(u8::from(row[key].as_bool().unwrap()));
    // The row requires every person-period it is given to be analysed; the fit analyses only
    // the periods before the horizon (the reference's `person_periods`), so the person-periods
    // past it are left out of the panel. The estimate reads none of them.
    let horizon = case["horizon"].as_i64().unwrap();
    for copy in 0..copies {
        for row in rows.iter().filter(|row| row["period"].as_i64().unwrap() < horizon) {
            units.push(format!("c{copy}s{}", row["unit"].as_u64().unwrap()));
            periods.push(row["period"].as_i64().unwrap());
            event.push(flag(row, "event"));
            treated.push(flag(row, "treatment"));
            censored.push(flag(row, "censored"));
            confounder.push(row["L"].as_f64().unwrap());
        }
    }
    let data = TabularData::from_f64_columns([
        ("event", event.as_slice()),
        ("treated", treated.as_slice()),
        ("censored", censored.as_slice()),
        ("confounder", confounder.as_slice()),
    ])
    .unwrap();
    let query = TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&units),
        periods: periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::RegimeSurvival {
            treatment: VariableId::from_raw(1),
            censored: VariableId::from_raw(2),
            confounders: Arc::from([VariableId::from_raw(3)]),
            horizon: 3,
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: case["floor"].as_f64().unwrap(),
        outcome_misclassification: None,
    };
    let floats = |key: &str| -> Vec<f64> {
        case[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let mut expected = floats("estimate");
    expected.extend(floats("monte_carlo_tolerance"));
    expected.push(case["minimum_regime_probability"].as_f64().unwrap());
    assert_eq!(case["subjects"].as_u64(), Some(60));
    assert_eq!(
        u64::try_from(event.len()).ok(),
        case["person_periods"].as_u64().map(|per_copy| per_copy * u64::try_from(copies).unwrap())
    );
    (data, query, expected)
}

/// Replicated multiprecision g-formula reference design; published values held to the frozen
/// reference within its MC tolerance.
#[test]
fn regime_survival_bootstrap_interval_matches_the_multiprecision_g_formula_on_replicated_subjects()
{
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:regime_survival:whole_procedure_subject_bootstrap_refitting_hazard_and_confounder_transition_models:pointwise_95_percentile_interval"
    );
    let (data, query, expected) = replicated_survival_reference(10);
    let result = run(&data, query, InferenceMode::Frequentist, 99);
    assert_unit(
        &result,
        "regime_survival",
        "whole_procedure_subject_bootstrap_refitting_hazard_and_confounder_transition_models",
        "pointwise_95_percentile_interval",
    );
    let fit = section(&result);
    assert_eq!((fit.clusters, fit.pairs, fit.unpaired), (600, 1550, 0));
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, ["survival_difference", "always_treat_survival", "never_treat_survival"]);
    // Replication leaves the maximum-likelihood hazard, transition and treatment fits and the
    // empirical baseline law unchanged; the g-formula average then runs over ten times the
    // innovation paths, so the reference's Monte Carlo tolerance for 60 subjects still bounds it.
    for j in 0..3 {
        let (want, allowed) = (expected[j], expected[3 + j]);
        assert!(
            (fit.estimate[j] - want).abs() <= allowed,
            "{}: {} vs {want} (Monte Carlo tolerance {allowed})",
            names[j],
            fit.estimate[j]
        );
        assert!(fit.lower[j] <= fit.upper[j] && fit.lower[j] >= -1.0 && fit.upper[j] <= 1.0);
    }
    close(fit.minimum_probability, expected[6], 1e-6, "smallest regime probability");
    let (ok, failed) = fit.replicates.expect("a bootstrap interval");
    assert_eq!(ok + failed, 99);
}

/// Posterior draws of the regime survival check.
const SURVIVAL_DRAWS: usize = 40_000;
/// Half-width, in standard errors, of every statistical band of the regime survival check.
const SIGMAS: f64 = 5.0;

/// Reference distribution function at `x`, by linear interpolation of a stored quantile grid.
fn reference_cdf(levels: &[f64], grid: &[f64], x: f64) -> f64 {
    if x <= grid[0] {
        return levels[0];
    }
    if x >= grid[grid.len() - 1] {
        return levels[levels.len() - 1];
    }
    let hi = grid.partition_point(|g| *g < x);
    let (a, b) = (grid[hi - 1], grid[hi]);
    levels[hi - 1] + (levels[hi] - levels[hi - 1]) * (x - a) / (b - a)
}

/// The joint-likelihood g-formula posterior on 600 subjects over two periods against
/// `oracle_data/bayesian_regime_survival_six_hundred_subjects_reference.py` (frozen in the JSON
/// beside it). The kernel check's designs have 16 to 20 subjects, and replicating them would
/// change the balance of prior and likelihood, so the script simulates a design of the row's
/// size and computes the stated posterior from the definition: the 50-digit Laplace hazard law
/// and conjugate confounder law, the exact posterior mean of each survival (a Gauss-Hermite and
/// Student-t quadrature, the Dirichlet weights having mean 1/n), and an independent Monte Carlo
/// of a million whole draws for the spread and the distribution function. As in the kernel
/// check, the published mean is held to the exact mean, the spread to the reference spread, and
/// each published endpoint to its nominal tail level under the reference distribution function,
/// all within five standard errors of the iid sampling of both sides.
#[test]
fn regime_survival_posterior_matches_the_exact_g_formula_on_six_hundred_subjects() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:regime_survival:joint_likelihood_parametric_g_formula_posterior:pointwise_95_posterior_quantiles"
    );
    let case: serde_json::Value = serde_json::from_str(include_str!(
        "oracle_data/bayesian_regime_survival_six_hundred_subjects_reference.json"
    ))
    .unwrap();
    let floats = |value: &serde_json::Value| -> Vec<f64> {
        value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let flags = |key: &str| -> Vec<f64> {
        case[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| f64::from(u8::from(v.as_bool().unwrap())))
            .collect()
    };
    let units: Vec<String> = case["unit"]
        .as_array()
        .unwrap()
        .iter()
        .map(|unit| format!("s{}", unit.as_u64().unwrap()))
        .collect();
    let periods: Vec<i64> =
        case["period"].as_array().unwrap().iter().map(|p| p.as_i64().unwrap()).collect();
    let (event, treated, censored) = (flags("event"), flags("treatment"), flags("censored"));
    let confounder = floats(&case["L"]);
    let data = TabularData::from_f64_columns([
        ("event", event.as_slice()),
        ("treated", treated.as_slice()),
        ("censored", censored.as_slice()),
        ("confounder", confounder.as_slice()),
    ])
    .unwrap();
    let horizon = u32::try_from(case["horizon"].as_u64().unwrap()).unwrap();
    let query = TemporalDesignQuery {
        outcome: VariableId::from_raw(0),
        units: labels(&units),
        periods: periods.as_slice().into(),
        lag: 0,
        assignment: TemporalAssignment::RegimeSurvival {
            treatment: VariableId::from_raw(1),
            censored: VariableId::from_raw(2),
            confounders: Arc::from([VariableId::from_raw(3)]),
            horizon,
        },
        functional: TemporalDesignFunctional::Mean,
        min_probability: 0.05,
        outcome_misclassification: None,
    };
    let scale = case["prior_scale"].as_f64().unwrap();
    let inference = InferenceMode::Bayesian(
        BayesianConfig::conjugate().n_draws(SURVIVAL_DRAWS).prior_scale(scale),
    );
    let result = run(&data, query, inference, 0);
    assert_unit(
        &result,
        "regime_survival",
        "joint_likelihood_parametric_g_formula_posterior",
        POSTERIOR_CLAIM,
    );
    let fit = section(&result);
    assert_eq!(fit.clusters, case["subjects"].as_u64().unwrap());
    assert_eq!(fit.pairs, case["person_periods"].as_u64().unwrap());
    assert_eq!(fit.draws, Some(SURVIVAL_DRAWS as u64));
    let names: Vec<&str> = fit.coordinates.iter().map(|name| &**name).collect();
    assert_eq!(names, ["survival_difference", "always_treat_survival", "never_treat_survival"]);

    let mc = &case["mc"];
    let (n, n_ref) = (SURVIVAL_DRAWS as f64, mc["n"].as_f64().unwrap());
    let exact = floats(&case["exact_mean"]);
    let (sd_ref, kurtosis) = (floats(&mc["sd"]), floats(&mc["kurtosis"]));
    let levels = floats(&mc["cdf_levels"]);
    for (j, name) in names.iter().enumerate() {
        // Mean: the product's draws are iid, so its sample mean has standard error sd/sqrt(N);
        // the exact reference adds 1e-5 of quadrature slack.
        let band = SIGMAS * sd_ref[j] / n.sqrt() + 1e-5;
        assert!(
            (fit.estimate[j] - exact[j]).abs() <= band,
            "{name} mean {} vs {} (band {band})",
            fit.estimate[j],
            exact[j]
        );
        // Spread: se(s) = s sqrt((kappa - 1) / (4 N)) on each side, added in quadrature.
        let se = |count: f64| sd_ref[j] * ((kurtosis[j] - 1.0) / (4.0 * count)).sqrt();
        let band = SIGMAS * (se(n).powi(2) + se(n_ref).powi(2)).sqrt();
        assert!(
            (fit.standard_error[j] - sd_ref[j]).abs() <= band,
            "{name} sd {} vs {} (band {band})",
            fit.standard_error[j],
            sd_ref[j]
        );
        // Endpoints: the reference distribution function at each published endpoint is the
        // nominal tail level within the binomial error of both order statistics.
        let grid = floats(&mc["cdf_grid"][j]);
        for (value, tail) in [(fit.lower[j], 0.025), (fit.upper[j], 0.975)] {
            let cdf = reference_cdf(&levels, &grid, value);
            let band = SIGMAS * (tail * (1.0 - tail) * (1.0 / n + 1.0 / n_ref)).sqrt() + 5e-4;
            assert!((cdf - tail).abs() <= band, "{name} endpoint {value}: cdf {cdf} vs {tail}");
        }
    }
}

// ------------------------------------------------------------------ the band and Holm statements

/// Shift of the first family coordinate's arm on the statement panels, about two and a half
/// standard errors of that contrast, so the Holm step-down meets one small raw p-value.
const STATEMENT_SHIFT: f64 = 0.08;

const HOLM_CLAIM: &str = "holm_family_wise_error_control";

/// A frequentist design that publishes a simultaneous band and, unless it is a dose design,
/// Holm-adjusted p-values.
#[allow(
    dead_code,
    reason = "a shape shared with temporal_design_graphless_facade_truth.rs, whose tests use the rest"
)]
#[derive(Clone, Copy, Debug)]
enum Statements {
    MultiArm,
    Categorical,
    Factorial,
    Interference,
    SmoothedDose,
    DoseGrid,
}

/// One frequentist statement fit with its hand truth: every coordinate's estimate and the
/// cluster-robust covariance across coordinates, worked out from the panel alone.
struct StatementFit {
    result: StudyResult,
    design: &'static str,
    method: &'static str,
    /// Band coordinates, which are also the Holm family of the arm designs.
    family: Vec<usize>,
    estimate: Vec<f64>,
    covariance: Vec<Vec<f64>>,
}

/// A uniform on `(-1/2, 1/2)` from the `SplitMix64` finalizer of `key`.
fn pseudo_uniform(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
}

/// Replace every outcome by `mean(row)` plus row noise and half a unit-level noise, so the
/// cluster scores differ between every pair of clusters and the coordinates are correlated
/// neither perfectly nor not at all.
fn with_noise(panel: &mut Panel, mean: impl Fn(usize) -> f64) {
    for row in 0..panel.outcome.len() {
        let unit = u64::try_from(panel.cluster[row]).unwrap();
        panel.outcome[row] = mean(row)
            + pseudo_uniform(u64::try_from(row).unwrap())
            + 0.5 * pseudo_uniform(1_000_003 + unit);
    }
}

/// `(estimate, covariance)` of the cluster ratio: `theta_j = sum S_gj / n` and
/// `G / (G - 1) sum_g (S_gj - theta_j n_g)(S_gk - theta_k n_g) / n^2`.
fn ratio_covariance(sums: &[Vec<f64>], counts: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let g = sums.len() as f64;
    let n: f64 = counts.iter().sum();
    let k = sums[0].len();
    let theta: Vec<f64> = (0..k).map(|j| sums.iter().map(|s| s[j]).sum::<f64>() / n).collect();
    let residual = |cluster: usize, j: usize| sums[cluster][j] - theta[j] * counts[cluster];
    let covariance = (0..k)
        .map(|a| {
            (0..k)
                .map(|b| {
                    let cross: f64 = (0..sums.len()).map(|c| residual(c, a) * residual(c, b)).sum();
                    g / (g - 1.0) * cross / (n * n)
                })
                .collect()
        })
        .collect();
    (theta, covariance)
}

/// Fit `which` on its noisy panel through the public route, with the hand estimate and
/// covariance of every coordinate.
fn statement_fit(which: Statements) -> StatementFit {
    let ratio = |result: StudyResult,
                 design: &'static str,
                 scores: &[Vec<f64>],
                 panel: &Panel,
                 k: usize| {
        let (sums, counts) = accumulate(scores, panel);
        assert_normal_section(section(&result), &ratio_normal(&sums, &counts));
        let (estimate, covariance) = ratio_covariance(&sums, &counts);
        StatementFit {
            result,
            design,
            method: RATIO_NORMAL,
            family: (0..k).collect(),
            estimate,
            covariance,
        }
    };
    match which {
        Statements::MultiArm | Statements::Categorical => {
            let categorical = matches!(which, Statements::Categorical);
            let (mut panel, assignment) = multi_arm_panel();
            with_noise(&mut panel, |row| {
                STATEMENT_SHIFT * f64::from(u8::from(assignment[row] == 1))
            });
            let query = multi_arm_query(&panel, &assignment, categorical);
            let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
            let scores = multi_arm_scores(&panel, &assignment, categorical);
            let design = if categorical { "categorical" } else { "multi_arm" };
            ratio(result, design, &scores, &panel, 2)
        }
        Statements::Factorial => {
            let (mut panel, first, second) = factorial_panel();
            with_noise(&mut panel, |row| STATEMENT_SHIFT * f64::from(u8::from(first[row])));
            let rows = panel.outcome.len();
            let query = TemporalDesignQuery {
                outcome: VariableId::from_raw(0),
                units: labels(&panel.units),
                periods: panel.periods.as_slice().into(),
                lag: 0,
                assignment: TemporalAssignment::Factorial {
                    first: first.as_slice().into(),
                    first_probability: vec![0.5; rows].into(),
                    second: second.as_slice().into(),
                    second_probability: vec![0.5; rows].into(),
                },
                functional: TemporalDesignFunctional::Mean,
                min_probability: 0.05,
                outcome_misclassification: None,
            };
            let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
            let scores = factorial_scores(&panel, &first, &second);
            ratio(result, "factorial", &scores, &panel, 3)
        }
        Statements::Interference => {
            let (mut panel, assignment, groups) = interference_panel();
            with_noise(&mut panel, |row| STATEMENT_SHIFT * f64::from(u8::from(assignment[row])));
            let rows = panel.outcome.len();
            let query = TemporalDesignQuery {
                outcome: VariableId::from_raw(0),
                units: labels(&panel.units),
                periods: panel.periods.as_slice().into(),
                lag: 0,
                assignment: TemporalAssignment::Interference {
                    assignment: assignment.as_slice().into(),
                    probability: vec![0.5; rows].into(),
                    clusters: labels(&groups),
                },
                functional: TemporalDesignFunctional::Mean,
                min_probability: 0.05,
                outcome_misclassification: None,
            };
            let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
            let scores = interference_scores(&panel, &assignment);
            ratio(result, "interference", &scores, &panel, 3)
        }
        Statements::SmoothedDose => {
            let (mut panel, dose) = dose_panel();
            with_noise(&mut panel, |row| quadratic(dose[row]));
            let target = TemporalDoseTarget::SmoothedCurve { grid: Arc::from(GRID) };
            let result = run(
                &panel.data(),
                dose_query(&panel, &dose, target),
                InferenceMode::Frequentist,
                0,
            );
            let scores = kernel_scores(&panel, &dose, &GRID);
            ratio(result, "smoothed_dose", &scores, &panel, GRID.len())
        }
        Statements::DoseGrid => {
            let (mut panel, dose) = dose_panel();
            with_noise(&mut panel, |row| quadratic(dose[row]));
            let query = dose_query(&panel, &dose, local_quadratic());
            let result = run(&panel.data(), query, InferenceMode::Frequentist, 0);
            let fits: Vec<(f64, Vec<f64>)> =
                GRID.iter().map(|at| hand_local_fit(&panel, &dose, *at)).collect();
            let g = panel.clusters() as f64;
            let covariance = (0..GRID.len())
                .map(|a| {
                    (0..GRID.len())
                        .map(|b| {
                            let cross: f64 =
                                fits[a].1.iter().zip(&fits[b].1).map(|(x, y)| x * y).sum();
                            g / (g - 1.0) * cross
                        })
                        .collect()
                })
                .collect();
            let estimate: Vec<f64> = fits.iter().map(|(level, _)| *level).collect();
            let fit = section(&result);
            for (j, level) in estimate.iter().enumerate() {
                close(fit.estimate[j], *level, 1e-8, &fit.coordinates[j]);
            }
            StatementFit {
                result,
                design: "dose_grid",
                method: "cluster_robust_local_quadratic_bias_aware",
                family: (0..GRID.len()).collect(),
                estimate,
                covariance,
            }
        }
    }
}

impl StatementFit {
    /// The result names the pointwise row as its unit and the statement row `claim` among its
    /// statement units, and this test backs that statement unit.
    fn assert_statement_unit(&self, claim: &str) {
        assert_unit(&self.result, self.design, self.method, NORMAL_CLAIM);
        let id = format!("temporal_design:{}:{}:{claim}", self.design, self.method);
        let units: Vec<String> =
            self.result.statement_units().iter().map(UnitRef::record_id).collect();
        assert!(units.contains(&id), "{id} is not among the statement units {units:?}");
        antecedent::evidence_unit!("graphless", &id);
    }

    /// Correlations of the band coordinates from the hand covariance.
    fn correlation(&self) -> Vec<Vec<f64>> {
        let sd = |j: usize| self.covariance[j][j].sqrt();
        self.family
            .iter()
            .map(|&a| {
                self.family.iter().map(|&b| self.covariance[a][b] / (sd(a) * sd(b))).collect()
            })
            .collect()
    }
}

/// `erfc(x)`: below 3 the positive series `erf(x) = 2 / sqrt(pi) e^{-x^2} sum_n 2^n x^{2n+1} /
/// (2n + 1)!!`, which has no cancellation; from 3 the Laplace continued fraction
/// `e^{-x^2} / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...))))`.
fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    let root_pi = std::f64::consts::PI.sqrt();
    if x < 3.0 {
        let (mut term, mut sum, mut n) = (x, x, 0.0);
        loop {
            n += 1.0;
            term *= 2.0 * x * x / (2.0 * n + 1.0);
            sum += term;
            if term < 1e-17 * sum {
                break;
            }
        }
        1.0 - 2.0 / root_pi * (-x * x).exp() * sum
    } else {
        let mut tail = x;
        for k in (1..=80).rev() {
            tail = x + f64::from(k) / 2.0 / tail;
        }
        (-x * x).exp() / root_pi / tail
    }
}

fn check_holm(which: Statements) {
    let fit = statement_fit(which);
    fit.assert_statement_unit(HOLM_CLAIM);
    let published = section(&fit.result).holm_adjusted_p.as_deref().expect("Holm p-values");
    let m = fit.family.len();
    assert_eq!(published.len(), m);
    let raw: Vec<f64> = fit
        .family
        .iter()
        .map(|&j| {
            erfc((fit.estimate[j] / fit.covariance[j][j].sqrt()).abs() / std::f64::consts::SQRT_2)
        })
        .collect();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|a, b| raw[*a].total_cmp(&raw[*b]));
    // Holm's adjusted p-value of the contrast ranked i: the largest of min(1, (m - l) p_(l))
    // over the ranks l up to i.
    let mut expected = vec![0.0; m];
    for (rank, &index) in order.iter().enumerate() {
        expected[index] = order[..=rank]
            .iter()
            .enumerate()
            .map(|(l, &earlier)| ((m - l) as f64 * raw[earlier]).min(1.0))
            .fold(0.0_f64, f64::max);
    }
    assert!(
        expected.iter().any(|p| *p < 1.0) && raw.iter().all(|p| *p > 1e-12),
        "{which:?}: the panel exercises the step-down (raw {raw:?})"
    );
    for (j, (got, want)) in published.iter().zip(&expected).enumerate() {
        // The published estimate and standard error equal the hand sums to 1e-9 relative
        // (summation order); that moves a p-value of these sizes by far less than 1e-7 of it.
        assert!(
            (got - want).abs() <= 1e-7 * want + 1e-12,
            "{which:?} family member {j}: Holm p-value {got} vs {want} (raw {raw:?})"
        );
    }
}

/// Noisy panel; published Holm-adjusted p-values against Holm step-down over the hand normal
/// p-values.
#[test]
fn multi_arm_holm_p_values_equal_the_hand_step_down() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:multi_arm:cluster_robust_ratio_normal:holm_family_wise_error_control"
    );
    check_holm(Statements::MultiArm);
}

/// Noisy panel; published Holm-adjusted p-values against Holm step-down over the hand normal
/// p-values.
#[test]
fn categorical_holm_p_values_equal_the_hand_step_down() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:categorical:cluster_robust_ratio_normal:holm_family_wise_error_control"
    );
    check_holm(Statements::Categorical);
}

/// Noisy panel; published Holm-adjusted p-values against Holm step-down over the hand normal
/// p-values.
#[test]
fn factorial_holm_p_values_equal_the_hand_step_down() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:factorial:cluster_robust_ratio_normal:holm_family_wise_error_control"
    );
    check_holm(Statements::Factorial);
}

/// Noisy panel; published Holm-adjusted p-values against Holm step-down over the hand normal
/// p-values.
#[test]
fn interference_holm_p_values_equal_the_hand_step_down() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:interference:cluster_robust_ratio_normal:holm_family_wise_error_control"
    );
    check_holm(Statements::Interference);
}

// ------------------------------------------------------------------ the simultaneous band

const BAND_CLAIM: &str = "simultaneous_95_sup_t_band";

fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

fn normal_density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// Composite Simpson rule of `f` over `[a, b]` with `n` (even) intervals.
fn simpson(a: f64, b: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (b - a) / n as f64;
    let inner: f64 = (1..n).map(|i| if i % 2 == 1 { 4.0 } else { 2.0 } * f(a + i as f64 * h)).sum();
    h / 3.0 * (f(a) + inner + f(b))
}

/// Simpson intervals per dimension: the integrands are smooth on the scale of the smallest
/// conditional standard deviation, far wider than the step.
const QUADRATURE: usize = 400;

/// `P(max_j |Z_j| <= c)` for `Z ~ N(0, R)` with two or three coordinates: the first coordinate
/// integrated against the conditional law of the rest, the last in closed form.
fn joint_inside(r: &[Vec<f64>], c: f64) -> f64 {
    let inside = |mean: f64, sd: f64| normal_cdf((c - mean) / sd) - normal_cdf((-c - mean) / sd);
    match r.len() {
        2 => {
            let rho = r[0][1];
            let sd = (1.0 - rho * rho).sqrt();
            simpson(-c, c, QUADRATURE, |z| normal_density(z) * inside(rho * z, sd))
        }
        3 => {
            let (r12, r13, r23) = (r[0][1], r[0][2], r[1][2]);
            // (Z2, Z3) given Z1 = z: mean (r12 z, r13 z), covariance below; Z3 given Z2 too.
            let (v22, v33, v23) = (1.0 - r12 * r12, 1.0 - r13 * r13, r23 - r12 * r13);
            let (sd2, slope) = (v22.sqrt(), v23 / v22);
            let sd3 = (v33 - v23 * v23 / v22).sqrt();
            simpson(-c, c, QUADRATURE, |z1| {
                let (m2, m3) = (r12 * z1, r13 * z1);
                normal_density(z1)
                    * simpson(-c, c, QUADRATURE, |z2| {
                        normal_density((z2 - m2) / sd2) / sd2 * inside(m3 + slope * (z2 - m2), sd3)
                    })
            })
        }
        k => panic!("{k} band coordinates"),
    }
}

/// The 95% point `c` of `max_j |Z_j|` for `Z ~ N(0, R)`, by bisection, and the density of that
/// maximum at `c`.
fn sup_t_quantile(r: &[Vec<f64>]) -> (f64, f64) {
    let (mut low, mut high) = (Z, 5.0);
    for _ in 0..40 {
        let middle = 0.5 * (low + high);
        if joint_inside(r, middle) < 0.95 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let c = 0.5 * (low + high);
    let h = 1e-3;
    (c, (joint_inside(r, c + h) - joint_inside(r, c - h)) / (2.0 * h))
}

fn check_band(which: Statements) {
    let fit = statement_fit(which);
    fit.assert_statement_unit(BAND_CLAIM);
    let published = section(&fit.result);
    assert_eq!(&*published.band_coordinates, fit.family.as_slice());
    let critical = published.band_critical_value.expect("a band");
    let lower = published.band_lower.as_deref().expect("a lower envelope");
    let upper = published.band_upper.as_deref().expect("an upper envelope");
    let r = fit.correlation();
    let largest = (0..r.len())
        .flat_map(|a| (0..a).map(move |b| (a, b)))
        .map(|(a, b)| r[a][b].abs())
        .fold(0.0_f64, f64::max);
    assert!(largest < 0.999, "{which:?}: the band coordinates are not collinear ({largest})");
    let (exact, density) = sup_t_quantile(&r);
    // The joint law moves the quantile well off the pointwise one, so the check separates them.
    assert!(exact > Z + 0.05, "{which:?}: sup-t quantile {exact}");
    // The route's critical value is the empirical 95% point of its multiplier replicates; that
    // quantile's Monte Carlo standard error is sqrt(0.95 * 0.05 / B) over the density of the
    // maximum at the exact point. Four of them.
    let replicates = antecedent_estimate::temporal_design::DEFAULT_BAND_REPLICATES as f64;
    let mcse = (0.95 * 0.05 / replicates).sqrt() / density;
    assert!(
        (critical - exact).abs() <= 4.0 * mcse,
        "{which:?}: critical value {critical} vs the exact sup-t quantile {exact} (mcse {mcse})"
    );
    for (slot, &j) in fit.family.iter().enumerate() {
        let se = fit.covariance[j][j].sqrt();
        let name = &published.coordinates[j];
        close(lower[slot], fit.estimate[j] - critical * se, 1e-8, &format!("{name} band lower"));
        close(upper[slot], fit.estimate[j] + critical * se, 1e-8, &format!("{name} band upper"));
    }
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:multi_arm:cluster_robust_ratio_normal:simultaneous_95_sup_t_band`; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn multi_arm_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:multi_arm:cluster_robust_ratio_normal:simultaneous_95_sup_t_band"
    );
    check_band(Statements::MultiArm);
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:categorical:cluster_robust_ratio_normal:simultaneous_95_sup_t_band`; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn categorical_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:categorical:cluster_robust_ratio_normal:simultaneous_95_sup_t_band"
    );
    check_band(Statements::Categorical);
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:factorial:cluster_robust_ratio_normal:simultaneous_95_sup_t_band`; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn factorial_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:factorial:cluster_robust_ratio_normal:simultaneous_95_sup_t_band"
    );
    check_band(Statements::Factorial);
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:interference:cluster_robust_ratio_normal:simultaneous_95_sup_t_band`; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn interference_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:interference:cluster_robust_ratio_normal:simultaneous_95_sup_t_band"
    );
    check_band(Statements::Interference);
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:smoothed_dose:cluster_robust_ratio_normal:simultaneous_95_sup_t_band`; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn smoothed_dose_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:smoothed_dose:cluster_robust_ratio_normal:simultaneous_95_sup_t_band"
    );
    check_band(Statements::SmoothedDose);
}

/// Independent check previously cited by the claim of graphless
/// `temporal_design:dose_grid:cluster_robust_local_quadratic_bias_aware:simultaneous_95_sup_t_band`;
/// kept a scientific row after the per-unit citation fields were removed.
#[test]
fn dose_grid_level_band_matches_the_exact_sup_t_quantile() {
    antecedent::evidence_unit!(
        "graphless",
        "temporal_design:dose_grid:cluster_robust_local_quadratic_bias_aware:simultaneous_95_sup_t_band"
    );
    check_band(Statements::DoseGrid);
}
