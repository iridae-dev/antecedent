//! The synthetic-control support rows through the public study flow, against the independent
//! truths of their kernel checks.
//!
//! * Conformal sets. The kernel check solves the two-donor simplex fit in closed form (one
//!   weight in `[0, 1]`) and ranks the cyclically shifted residual statistic; the published set
//!   ends sit where that p-value crosses 5%. Here the ten donors the row needs are five exact
//!   copies of each of two series: a simplex fit then reaches exactly the fitted values of the
//!   two-donor fit, whatever split it takes inside each group, so the same closed form gives the
//!   p-value of every tested effect.
//! * The donor-weight posterior and its predictive path. The kernel check's exact case is a
//!   donor pool identical before the intervention: the likelihood does not depend on the weights
//!   and their posterior is the Dirichlet prior. Here ten donors (per-donor concentration
//!   `min(1, 10 / 10) = 1`) share one pre-period path, five take one post-period path and five
//!   another, and the treated unit tracks the shared path to within 1e-3: the effect of a post
//!   period is `y_t - (W a_t + (1 - W) b_t)` minus an error of standard deviation near 0.008,
//!   with `W ~ Beta(5, 5)` the first group's weight. The posterior mean, spread and endpoints of
//!   every period and of the average are held to that law, within Monte Carlo bounds set from
//!   the sampler's own effective sample size as in the kernel check.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "small counts and period indices convert exactly"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{SyntheticControlQuery, VariableId};
use antecedent_data::TabularData;

const OUTCOME: VariableId = VariableId::from_raw(0);

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        (antecedent_core::splitmix64(&mut self.0) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn run(
    data: &TabularData,
    query: SyntheticControlQuery,
    inference: Option<InferenceMode>,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(13);
    let study = match inference {
        Some(mode) => Study::tabular(data.clone()).query(query).inference(mode).build(),
        None => Study::tabular(data.clone()).query(query).build(),
    }
    .unwrap();
    study.run(&ctx).unwrap()
}

fn assert_unit(result: &StudyResult, design: &str, method: &str, claim: &str) {
    let id = format!("synthetic_control:{design}:{method}:{claim}");
    assert_eq!(result.unit().map(UnitRef::record_id).as_deref(), Some(id.as_str()));
}

// ------------------------------------------------------------------ conformal sets

/// The two-donor closed form of the kernel check: the simplex weight of `first` is
/// `clamp(sum (y - s)(f - s) / sum (f - s)^2, 0, 1)`, and the p-value is the share of cyclic
/// shifts whose absolute-residual sum over the last `post` positions is at least the observed.
fn two_donor_p(target: &[f64], first: &[f64], second: &[f64], post: usize) -> f64 {
    let n = target.len();
    let (mut cross, mut square) = (0.0, 0.0);
    for t in 0..n {
        let gap = first[t] - second[t];
        cross += (target[t] - second[t]) * gap;
        square += gap * gap;
    }
    let weight = (cross / square).clamp(0.0, 1.0);
    let residual: Vec<f64> = (0..n)
        .map(|t| (target[t] - weight * first[t] - (1.0 - weight) * second[t]).abs())
        .collect();
    let statistic =
        |shift: usize| -> f64 { (n - post..n).map(|at| residual[(at + n - shift) % n]).sum() };
    let observed = statistic(0);
    (0..n).filter(|shift| statistic(*shift) >= observed - 1e-12).count() as f64 / n as f64
}

/// Each end of a published set sits where the closed-form p-value crosses 5%.
fn assert_set_ends(interval: Option<[f64; 2]>, p_at: impl Fn(f64) -> f64, what: &str) {
    let [lower, upper] = interval.unwrap_or_else(|| panic!("{what}: a bounded set"));
    assert!(lower < upper, "{what}");
    let step = 1e-4;
    assert!(p_at(lower + step) > 0.05 && p_at(upper - step) > 0.05, "{what}: inside the set");
    assert!(p_at(lower - step) <= 0.05 && p_at(upper + step) <= 0.05, "{what}: outside the set");
}

/// Two-donor closed-form p-values; set ends sit where p crosses 5%.
#[test]
fn conformal_sets_match_the_two_donor_closed_form_through_the_facade() {
    antecedent::evidence_unit!(
        "graphless",
        "synthetic_control:single_treated_unit:simplex_donor_weights_conformal_test_inversion:per_period_and_constant_effect_95_conformal_sets"
    );
    let (pre, post) = (39_usize, 2_usize);
    let mut rng = Rng(41);
    let first: Vec<f64> = (0..pre + post).map(|_| 1.0 + rng.normal()).collect();
    let second: Vec<f64> = (0..pre + post).map(|_| 3.0 + rng.normal()).collect();
    let target: Vec<f64> = (0..pre + post)
        .map(|t| {
            0.7 * first[t] + 0.3 * second[t] + 0.4 * rng.normal() + if t >= pre { 2.0 } else { 0.0 }
        })
        .collect();
    let (mut y, mut units, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..pre + post {
        for copy in 0..5 {
            for (group, series) in [("a", &first), ("b", &second)] {
                y.push(series[t]);
                units.push(Arc::<str>::from(format!("{group}{copy}")));
                periods.push(t as i64 + 1);
            }
        }
        y.push(target[t]);
        units.push(Arc::<str>::from("treated"));
        periods.push(t as i64 + 1);
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let query = SyntheticControlQuery::new(
        OUTCOME,
        units,
        periods,
        Arc::<str>::from("treated"),
        pre as i64 + 1,
    )
    .with_conformal_intervals();
    let result = run(&data, query, None);
    assert_unit(
        &result,
        "single_treated_unit",
        "simplex_donor_weights_conformal_test_inversion",
        "per_period_and_constant_effect_95_conformal_sets",
    );
    let rollout = result.quasi_rollout().expect("a rollout section");
    assert!(rollout.supported);

    // A post period is tested on the pre-periods and itself, its value moved by theta.
    let mut tested = 0;
    for effect in rollout.effects.iter().filter(|effect| effect.period.is_some()) {
        let s = usize::try_from(effect.period.unwrap() - 1).unwrap();
        assert!(s >= pre, "a post period");
        let pick = |series: &[f64]| -> Vec<f64> {
            series[..pre].iter().copied().chain(std::iter::once(series[s])).collect()
        };
        let p_at = |theta: f64| -> f64 {
            let mut adjusted = pick(&target);
            adjusted[pre] -= theta;
            two_donor_p(&adjusted, &pick(&first), &pick(&second), 1)
        };
        assert_set_ends(effect.interval, p_at, &format!("period {}", s + 1));
        tested += 1;
    }
    assert_eq!(tested, post);
    // The constant effect is tested on every period, the post block moved by theta.
    let overall = rollout.overall().expect("the constant-effect set");
    let p_all = |theta: f64| -> f64 {
        let adjusted: Vec<f64> =
            target.iter().enumerate().map(|(t, v)| if t >= pre { v - theta } else { *v }).collect();
        two_donor_p(&adjusted, &first, &second, post)
    };
    assert_set_ends(overall.interval, p_all, "constant effect");
}

// ------------------------------------------------------------------ donor-weight posterior

const PRE: usize = 30;
const POST: usize = 5;

/// Post-period paths of the two donor groups and of the treated unit.
fn post_paths(k: usize) -> (f64, f64, f64) {
    let k = k as f64;
    (4.0 + 0.5 * k, 14.0 - 0.3 * k, 20.0 + 0.2 * k)
}

/// Ten donors sharing the pre-period path `5 + sin(0.7 t)`; five follow `a_k` and five `b_k`
/// after the intervention. The treated unit is the shared path plus at most 2e-3 before it and
/// `y_k` after.
fn identical_pre_panel() -> (TabularData, SyntheticControlQuery) {
    let (mut y, mut units, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    for t in 1..=PRE + POST {
        let shared = 5.0 + (0.7 * t as f64).sin();
        let (a, b, treated) =
            if t > PRE { post_paths(t - PRE - 1) } else { (shared, shared, shared) };
        for copy in 0..5 {
            for (group, value) in [("a", a), ("b", b)] {
                y.push(value);
                units.push(Arc::<str>::from(format!("{group}{copy}")));
                periods.push(t as i64);
            }
        }
        let noise = if t > PRE { 0.0 } else { 1e-3 * (((7 * t) % 5) as f64 - 2.0) };
        y.push(treated + noise);
        units.push(Arc::<str>::from("treated"));
        periods.push(t as i64);
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let query = SyntheticControlQuery::new(
        OUTCOME,
        units,
        periods,
        Arc::<str>::from("treated"),
        PRE as i64 + 1,
    );
    (data, query)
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

fn beta_quantile(p: f64, a: usize, b: usize) -> f64 {
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (low + high);
        if beta_cdf(mid, a, b) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// The law `(y - b) + W (b - a)`, `W ~ Beta(5, 5)`, of one effect column: its draws' mean,
/// spread and tail shares, and the published equal-tailed endpoints, within Monte Carlo bounds
/// of the effective sample size `ess`.
fn assert_weight_law(
    draws: &[f64],
    published: (f64, f64, f64, f64),
    (a, b, y): (f64, f64, f64),
    ess: f64,
    what: &str,
) {
    let (low, width) = (y - b, b - a);
    let mean = y - 0.5 * (a + b);
    let sd = width * (25.0 / (100.0 * 11.0_f64)).sqrt();
    let (published_mean, published_sd, q025, q975) = published;
    assert!(
        (published_mean - mean).abs() < 6.0 * sd / ess.sqrt() + 1e-3,
        "{what}: mean {published_mean} vs {mean}"
    );
    let spread_slack = 0.05_f64.max(5.0 / (2.0 * ess).sqrt());
    assert!((published_sd / sd - 1.0).abs() < spread_slack, "{what}: sd {published_sd} vs {sd}");
    let n = draws.len() as f64;
    for p in [0.025, 0.5, 0.975] {
        let cut = low + width * beta_quantile(p, 5, 5);
        let below = draws.iter().filter(|draw| **draw <= cut).count() as f64 / n;
        let slack = 5.0 * (p * (1.0 - p) / ess).sqrt();
        assert!((below - p).abs() <= slack, "{what}: {below} of the draws below the {p} point");
    }
    for (endpoint, p) in [(q025, 0.025), (q975, 0.975)] {
        let share = beta_cdf((endpoint - low) / width, 5, 5);
        let slack = 5.0 * (p * (1.0 - p) / ess).sqrt();
        assert!((share - p).abs() <= slack, "{what}: endpoint {endpoint} holds {share}, not {p}");
    }
}

/// Effective sample size the sampler reports (its gate is 100), at most the draw count.
fn effective_draws(result: &StudyResult, draws: usize) -> f64 {
    let posterior = result.posterior.as_ref().expect("a posterior");
    posterior.diagnostics.ess_bulk_min.unwrap_or(100.0).clamp(100.0, draws as f64)
}

const POSTERIOR_DRAWS: usize = 8000;

fn bayes(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

/// Identical-pre-period pool; posterior against the exact Beta(5,5) law.
#[test]
fn donor_weight_posterior_follows_the_exact_dirichlet_law_of_an_identical_pre_period_pool() {
    antecedent::evidence_unit!(
        "graphless",
        "synthetic_control:single_treated_unit:simplex_dirichlet_donor_weight_posterior:average_effect_pointwise_95_posterior_quantiles"
    );
    let (data, query) = identical_pre_panel();
    let result = run(&data, query, Some(bayes(POSTERIOR_DRAWS)));
    assert_unit(
        &result,
        "single_treated_unit",
        "simplex_dirichlet_donor_weight_posterior",
        "average_effect_pointwise_95_posterior_quantiles",
    );
    let ess = effective_draws(&result, POSTERIOR_DRAWS);
    let posterior = result.posterior.as_ref().unwrap();
    let column = posterior.effect_column().expect("the average effect");
    let draws = posterior.draws.column(column).unwrap();
    assert_eq!(draws.len(), POSTERIOR_DRAWS);
    let average = |pick: fn((f64, f64, f64)) -> f64| -> f64 {
        (0..POST).map(|k| pick(post_paths(k))).sum::<f64>() / POST as f64
    };
    let law = (average(|p| p.0), average(|p| p.1), average(|p| p.2));
    let summaries = &posterior.summaries;
    assert_weight_law(
        draws,
        (
            summaries.mean[column],
            summaries.sd[column],
            summaries.q025[column],
            summaries.q975[column],
        ),
        law,
        ess,
        "average effect",
    );
}

/// Per-period and average predictive columns against the exact Beta(5,5) law.
#[test]
fn predictive_path_follows_the_exact_dirichlet_law_of_an_identical_pre_period_pool() {
    antecedent::evidence_unit!(
        "graphless",
        "synthetic_control:single_treated_unit:simplex_dirichlet_posterior_predictive_path:per_period_and_average_95_posterior_predictive_intervals"
    );
    let (data, query) = identical_pre_panel();
    let result = run(&data, query.with_conformal_intervals(), Some(bayes(POSTERIOR_DRAWS)));
    assert_unit(
        &result,
        "single_treated_unit",
        "simplex_dirichlet_posterior_predictive_path",
        "per_period_and_average_95_posterior_predictive_intervals",
    );
    let ess = effective_draws(&result, POSTERIOR_DRAWS);
    let posterior = result.posterior.as_ref().unwrap();
    let summaries = &posterior.summaries;
    let published = |column: usize| {
        (
            summaries.mean[column],
            summaries.sd[column],
            summaries.q025[column],
            summaries.q975[column],
        )
    };
    let average_column = posterior.effect_column().expect("the average effect");
    let periods: Vec<usize> =
        (0..posterior.draws.n_quantities()).filter(|column| *column != average_column).collect();
    assert_eq!(periods.len(), POST, "one predictive column per post period");
    for (k, column) in periods.iter().enumerate() {
        let draws = posterior.draws.column(*column).unwrap();
        assert_weight_law(draws, published(*column), post_paths(k), ess, &format!("period {k}"));
    }
    let average = |pick: fn((f64, f64, f64)) -> f64| -> f64 {
        (0..POST).map(|k| pick(post_paths(k))).sum::<f64>() / POST as f64
    };
    let draws = posterior.draws.column(average_column).unwrap();
    assert_weight_law(
        draws,
        published(average_column),
        (average(|p| p.0), average(|p| p.1), average(|p| p.2)),
        ess,
        "average effect",
    );
}

// ------------------------------------------------------------------ placebo variance

const ADOPTIONS: [i64; 3] = [21, 24, 27];
const DONORS: usize = 15;
const PERIODS: i64 = 30;
const PLACEBO_REPLICATES: u32 = 10_000;

/// Common path of every unit.
fn common(t: i64) -> f64 {
    2.0 + 0.3 * t as f64 + (t as f64).sin()
}

/// Donor `k`: the common path, a spike of 1.5 at period `k + 1`, and a shift `c_k` from period
/// 27 on (inside every adoption's post-period, outside every pre-period).
fn donor_value(k: usize, t: i64) -> f64 {
    let shift = 0.5 * k as f64 + 0.25 * (k % 3) as f64;
    common(t) + if t == k as i64 + 1 { 1.5 } else { 0.0 } + if t >= 27 { shift } else { 0.0 }
}

/// Adopter `i`: the common path, a spike of 1.5 at period `16 + i`, and the effect `tau_i`
/// from its adoption period on.
fn adopter_value(i: usize, t: i64) -> f64 {
    let tau = [2.0, 1.0, 3.0][i];
    common(t)
        + if t == 16 + i as i64 { 1.5 } else { 0.0 }
        + if t >= ADOPTIONS[i] { tau } else { 0.0 }
}

/// Mean of a unit's values from `adoption` to the last period.
fn post_mean(value: impl Fn(i64) -> f64, adoption: i64) -> f64 {
    (adoption..=PERIODS).map(value).sum::<f64>() / (PERIODS - adoption + 1) as f64
}

/// The post-weighted average of the unit effects `post_mean(unit) - mean over pool of
/// post_mean(donor)`, the effect of each simplex fit with uniform weights.
fn post_weighted_average(units: &[(f64, i64)], pool: &[usize]) -> f64 {
    let (mut total, mut posts) = (0.0, 0.0);
    for &(treated_post, adoption) in units {
        let synthetic =
            pool.iter().map(|k| post_mean(|t| donor_value(*k, t), adoption)).sum::<f64>()
                / pool.len() as f64;
        let count = (PERIODS - adoption + 1) as f64;
        total += count * (treated_post - synthetic);
        posts += count;
    }
    total / posts
}

/// Three adopters (periods 21, 24 and 27 of 30) and 15 never-treated donors whose deviations
/// from a common path are spikes of equal height at distinct periods 1 to 18, before every
/// adoption; the donors differ after period 27 by their shifts. The kernel check enumerates the
/// placebo refits of one adopter and three donors; here the row's size is reached with a design
/// whose every simplex fit has a closed form. Against any pool of donors the misfit of a unit is
/// `1.5^2 (1 + sum_k w_k^2)` (the common path cancels because the weights sum to one, and the
/// spikes are orthogonal with equal norm in every pre-period window), so the unique weights are
/// uniform and each effect is the unit's post mean less the pool's average post mean. The point
/// effects are then exact, and the placebo law is enumerated over all 2,730 ordered draws of
/// three donors (each placebo refit fits them on the other twelve). The published standard error
/// is the spread of the route's random placebo draws, so it is held to the enumerated spread
/// within five Monte Carlo standard errors of a standard deviation over that many draws (from
/// the enumerated kurtosis), and the interval to the normal interval of the published error.
#[test]
fn placebo_interval_matches_the_enumerated_placebo_law_of_orthogonal_donors() {
    antecedent::evidence_unit!(
        "graphless",
        "synthetic_control:staggered_multi_unit:simplex_donor_weights_placebo_variance:post_weighted_average_pointwise_95_normal_interval"
    );
    let (mut y, mut units, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    for t in 1..=PERIODS {
        for k in 0..DONORS {
            y.push(donor_value(k, t));
            units.push(Arc::<str>::from(format!("d{k:02}")));
            periods.push(t);
        }
        for i in 0..3 {
            y.push(adopter_value(i, t));
            units.push(Arc::<str>::from(format!("t{i}")));
            periods.push(t);
        }
    }
    let adoptions: Vec<(Arc<str>, i64)> =
        (0..3).map(|i| (Arc::<str>::from(format!("t{i}")), ADOPTIONS[i])).collect();
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let query =
        SyntheticControlQuery::new(OUTCOME, units, periods, Arc::<str>::from("t0"), ADOPTIONS[0])
            .with_staggered_adoptions(adoptions, PLACEBO_REPLICATES);
    let result = run(&data, query, None);
    assert_unit(
        &result,
        "staggered_multi_unit",
        "simplex_donor_weights_placebo_variance",
        "post_weighted_average_pointwise_95_normal_interval",
    );
    let rollout = result.quasi_rollout().expect("a rollout section");
    assert!(rollout.supported);
    assert_eq!(rollout.replicates_ok, PLACEBO_REPLICATES);

    // Point effects: every adopter against all fifteen donors with uniform weights.
    let all: Vec<usize> = (0..DONORS).collect();
    let adopters: Vec<(f64, i64)> =
        (0..3).map(|i| (post_mean(|t| adopter_value(i, t), ADOPTIONS[i]), ADOPTIONS[i])).collect();
    let overall = rollout.overall().expect("the overall effect");
    let tolerance = 1e-7;
    let want = post_weighted_average(&adopters, &all);
    assert!((overall.estimate - want).abs() < tolerance, "overall {} vs {want}", overall.estimate);
    for (i, effect) in rollout.effects[1..].iter().enumerate() {
        let want = post_weighted_average(&adopters[i..=i], &all);
        assert!(
            (effect.estimate - want).abs() < tolerance,
            "unit {i}: {} vs {want}",
            effect.estimate
        );
    }

    // The placebo law: each ordered draw of three donors takes the adoptions in order.
    let mut placebo = Vec::new();
    for a in 0..DONORS {
        for b in (0..DONORS).filter(|b| *b != a) {
            for c in (0..DONORS).filter(|c| *c != a && *c != b) {
                let pool: Vec<usize> = (0..DONORS).filter(|k| ![a, b, c].contains(k)).collect();
                let fake: Vec<(f64, i64)> = [a, b, c]
                    .iter()
                    .zip(ADOPTIONS)
                    .map(|(k, adoption)| (post_mean(|t| donor_value(*k, t), adoption), adoption))
                    .collect();
                placebo.push(post_weighted_average(&fake, &pool));
            }
        }
    }
    assert_eq!(placebo.len(), 2_730);
    let count = placebo.len() as f64;
    let center = placebo.iter().sum::<f64>() / count;
    let variance = placebo.iter().map(|v| (v - center).powi(2)).sum::<f64>() / count;
    let fourth = placebo.iter().map(|v| (v - center).powi(4)).sum::<f64>() / count;
    let spread = variance.sqrt();
    let kurtosis = fourth / (variance * variance);
    let se = overall.standard_error.expect("a placebo standard error");
    let band = 5.0 * ((kurtosis - 1.0) / (4.0 * f64::from(PLACEBO_REPLICATES))).sqrt();
    assert!((se / spread - 1.0).abs() <= band, "placebo se {se} against {spread} (band {band})");
    let [lower, upper] = overall.interval.expect("a normal interval");
    let z = 1.959_963_984_540_054;
    assert!((lower - (overall.estimate - z * se)).abs() < 1e-12);
    assert!((upper - (overall.estimate + z * se)).abs() < 1e-12);
}

// ------------------------------------------------------------------ point-only synthetic control

/// A treated unit that is exactly `0.6 d1 + 0.4 d2` before the intervention and that plus 7
/// after it. The three donor pre-period paths are linearly independent, so `(0.6, 0.4, 0)` is
/// the unique simplex point with zero pre-period gap, and the average post-period
/// treated-minus-synthetic gap is the planted 7. The tolerance is the simplex solver's
/// convergence tolerance, as in the route's own check.
#[test]
fn the_point_only_synthetic_control_recovers_the_planted_gap_of_a_convex_donor_combination() {
    antecedent::evidence_unit!("capability", "temporal.synthetic_control_point");
    let donors: [(&str, [f64; 6]); 3] = [
        ("d1", [1.0, 2.0, 3.0, 5.0, 6.0, 7.0]),
        ("d2", [4.0, 1.0, 0.0, 2.0, 3.0, 1.0]),
        ("d3", [2.0, 5.0, 1.0, 3.0, 2.0, 4.0]),
    ];
    let pre = 4_usize;
    let (mut y, mut units, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    for t in 0..6 {
        for (name, path) in &donors {
            y.push(path[t]);
            units.push(Arc::<str>::from(*name));
            periods.push(t as i64 + 1);
        }
        let synthetic = 0.6 * donors[0].1[t] + 0.4 * donors[1].1[t];
        y.push(synthetic + if t >= pre { 7.0 } else { 0.0 });
        units.push(Arc::<str>::from("treated"));
        periods.push(t as i64 + 1);
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let query = SyntheticControlQuery::new(
        OUTCOME,
        units,
        periods,
        Arc::<str>::from("treated"),
        pre as i64 + 1,
    );
    let result = run(&data, query, None);
    let fit = result.synthetic_control().expect("a synthetic-control payload");
    assert!((fit.effect - 7.0).abs() < 1e-5, "{}", fit.effect);
    assert!(fit.pre_treatment_rmse < 1e-5, "{}", fit.pre_treatment_rmse);
    for (name, want) in [("d1", 0.6), ("d2", 0.4), ("d3", 0.0)] {
        let got = fit
            .donor_weights
            .iter()
            .find(|(unit, _)| unit.as_ref() == name)
            .map_or(0.0, |(_, weight)| *weight);
        assert!((got - want).abs() < 1e-4, "{name}: {got} vs {want}");
    }
    assert_eq!((fit.n_pre_periods, fit.n_post_periods), (4, 2));
}
