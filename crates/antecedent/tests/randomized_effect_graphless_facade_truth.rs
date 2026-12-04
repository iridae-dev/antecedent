//! Known truth for the graphless `randomized_effect` rows, through the study facade.
//!
//! Each test runs the public `RandomizedEffect` route (`Study::tabular(..).query(..)`) on the
//! fixture of the row's kernel check and asserts what the route publishes against the same
//! independent truth: exact enumeration of the randomization law (Neyman's identities for
//! complete, blocked, cluster and factorial designs; probability-weighted enumeration of
//! independent assignment for the Horvitz-Thompson scores), a hand computation of a published
//! interval, or the frozen exact references the kernel checks read.
//!
//! The enumeration fixtures are below the rows' support thresholds, so their results carry no
//! unit; the route still decides the row on every run (a refusal is traced too), and each such
//! test declares the row it asserts with `evidence_unit!`. Where the kernel check also has a
//! fixture at the row's support, the published result is asserted to name the row.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::precedence,
    clippy::too_many_lines,
    reason = "the fixtures are small exact counts and the enumerations read in one place"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{
    BayesianConfig, DesignPosteriorModel, EstimatorId, InferenceMode, RandomizedEffectQuery, Study,
    StudyResult,
};
use antecedent_core::{RandomizationDesign, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::randomized_posterior::{ArmBetaPrior, ArmNormalPrior, ArmOutcomeModel};
use serde_json::Value;

const Z975: f64 = 1.959_963_984_540_054;

const BERNOULLI_HT: &str =
    "randomized_effect:bernoulli:independent_action_ht_score:pointwise_95_normal_interval";
const BERNOULLI_ANCOVA: &str =
    "randomized_effect:bernoulli:ancova_hc0:pointwise_95_normal_interval";
const BERNOULLI_FIXED_CUPED: &str =
    "randomized_effect:bernoulli:fixed_cuped_ht_score:pointwise_95_normal_interval";
const BERNOULLI_ESTIMATED_CUPED: &str =
    "randomized_effect:bernoulli:estimated_cuped_ht_score:pointwise_95_normal_interval";
const FACTORIAL_BERNOULLI: &str = "randomized_effect:factorial_2x2_bernoulli:independent_factor_ht_young_bound_contrasts:three_pointwise_95_normal_intervals";
const COMPLETE_NEYMAN: &str =
    "randomized_effect:complete:neyman_difference_in_means:pointwise_95_normal_interval";
const CLUSTER_NEYMAN: &str =
    "randomized_effect:cluster:neyman_unit_weighted_cluster_totals:pointwise_95_normal_interval";
const CLUSTER_FIXED_CUPED: &str =
    "randomized_effect:cluster:fixed_cuped_cluster_totals:pointwise_95_normal_interval";
const CLUSTER_ESTIMATED_CUPED: &str =
    "randomized_effect:cluster:estimated_cuped_cluster_totals:pointwise_95_normal_interval";
const STRATIFIED_NEYMAN: &str =
    "randomized_effect:stratified:blocked_neyman_difference_in_means:pointwise_95_normal_interval";
const FACTORIAL_NEYMAN: &str = "randomized_effect:factorial_2x2:fixed_cell_neyman_contrasts:three_pointwise_95_normal_intervals";
const MULTI_ARM_HT: &str = "randomized_effect:multi_arm:independent_action_ht_scores:all_action_pointwise_95_normal_intervals";
const SWITCHBACK_HT: &str =
    "randomized_effect:switchback:independent_sequence_ht_score:pointwise_95_student_interval";
const GAUSSIAN_FINITE_POSTERIOR: &str = "randomized_effect:complete:gaussian_arm_finite_population_posterior:pointwise_95_posterior_quantiles";
const GAUSSIAN_SUPER_POSTERIOR: &str = "randomized_effect:complete:gaussian_arm_superpopulation_posterior:pointwise_95_posterior_quantiles";
const BERNOULLI_SUPER_POSTERIOR: &str = "randomized_effect:complete:bernoulli_arm_superpopulation_posterior:pointwise_95_posterior_quantiles";

// ------------------------------------------------------------------------------ helpers

fn labels(n: usize, prefix: &str) -> Vec<Arc<str>> {
    (0..n).map(|i| Arc::<str>::from(format!("{prefix}-{i}"))).collect()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x00FA_CADE)
}

/// Run the public randomized route on `columns` (the outcome is column 0).
fn run(
    query: RandomizedEffectQuery,
    columns: &[(&str, &[f64])],
    ctx: &ExecutionContext,
) -> StudyResult {
    let data = TabularData::from_f64_columns(columns.iter().copied()).unwrap();
    Study::tabular(data).query(query).build().unwrap().run(ctx).unwrap()
}

/// The record id of the unit a result carries.
fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(antecedent::support::UnitRef::record_id)
}

/// The facade evaluates the kernel's estimator, possibly in another summation order.
fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-10 * (1.0 + got.abs().max(want.abs())),
        "{what}: {got} vs {want}"
    );
}

fn combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    fn rec(start: usize, n: usize, k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        for i in start..n {
            cur.push(i);
            rec(i + 1, n, k, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    rec(0, n, k, &mut Vec::new(), &mut out);
    out
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Finite-population variance with divisor `N - 1`.
fn pop_var(values: &[f64]) -> f64 {
    let m = mean(values);
    values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64
}

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn bernoulli_query(assignment: Vec<bool>, probabilities: Vec<f64>) -> RandomizedEffectQuery {
    let n = assignment.len();
    RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assignment,
        probabilities,
        labels(n, "unit"),
        labels(n, "row"),
        ("control", "treated"),
    )
}

/// Mean score and its sandwich variance `sum (s - mean)^2 / (n (n - 1))`.
fn score_moments(scores: &[f64]) -> (f64, f64) {
    let n = scores.len() as f64;
    let effect = scores.iter().sum::<f64>() / n;
    (effect, scores.iter().map(|s| (s - effect).powi(2)).sum::<f64>() / (n * (n - 1.0)))
}

// ------------------------------------------------------------- Bernoulli Horvitz-Thompson

const HT_Y0: [f64; 10] = [0.0, 1.0, 3.0, 2.5, 0.0, 4.0, 1.5, 2.0, 7.0, 0.5];
const HT_TAU: [f64; 10] = [2.0, -0.5, 0.0, 3.5, -1.0, 0.5, -1.5, 2.5, 4.0, -3.0];
const HT_P1: [f64; 10] = [0.5, 0.3, 0.7, 0.4, 0.5, 0.6, 0.25, 0.5, 0.35, 0.8];

/// Enumerate every Bernoulli assignment of the ten-row fixture (adjusted by the fixed
/// coefficient `cuped`, if any), check each facade contrast against the hand Horvitz-Thompson
/// contrast, and check the hand law: unbiased for the unadjusted ITT, and the mean sandwich
/// variance is the exact variance plus the between-row effect variation.
fn enumerate_bernoulli(cuped: Option<(f64, [f64; 10])>) {
    let ctx = ctx();
    let n = 10;
    let nf = n as f64;
    let (mut mean_effect, mut mean_sq, mut mean_v, mut matched): (f64, f64, f64, f64) =
        (0.0, 0.0, 0.0, 0.0);
    for mask in 0_u32..(1 << n) {
        let mut weight = 1.0;
        let (mut raw, mut assignment, mut scores) = (vec![], vec![], vec![]);
        for i in 0..n {
            let treated = (mask >> i) & 1 == 1;
            weight *= if treated { HT_P1[i] } else { 1.0 - HT_P1[i] };
            let y = if treated { HT_Y0[i] + HT_TAU[i] } else { HT_Y0[i] };
            let adjusted = cuped.map_or(y, |(c, x)| y - c * x[i]);
            raw.push(y);
            assignment.push(treated);
            scores.push(if treated { adjusted / HT_P1[i] } else { -adjusted / (1.0 - HT_P1[i]) });
        }
        let (effect, variance) = score_moments(&scores);
        mean_effect += weight * effect;
        mean_sq += weight * effect * effect;
        mean_v += weight * variance;
        if mask == 0 || mask == (1 << n) - 1 {
            continue; // an empty arm is refused by the route, as by the kernel
        }
        let mut query = bernoulli_query(assignment, HT_P1.to_vec());
        let result = if let Some((c, x)) = cuped {
            query = query.with_fixed_cuped(VariableId::from_raw(1), c);
            run(query, &[("outcome", &raw[..]), ("baseline", &x[..])], &ctx)
        } else {
            run(query, &[("outcome", &raw[..])], &ctx)
        };
        close(result.randomized_effect().unwrap().effect, effect, "Horvitz-Thompson contrast");
        matched += weight;
    }
    assert!(matched > 0.99);
    let tau_mean = HT_TAU.iter().sum::<f64>() / nf;
    close(mean_effect, tau_mean, "unbiased for the average effect");
    let slack = HT_TAU.iter().map(|t| (t - tau_mean).powi(2)).sum::<f64>() / (nf * (nf - 1.0));
    close(mean_v, mean_sq - mean_effect * mean_effect + slack, "E[variance] = variance + slack");
}

/// The published normal interval of a supported Bernoulli score contrast: effect -/+ z times the
/// root of the hand sandwich variance, and the result names `row`.
fn assert_published_score_interval(result: &StudyResult, scores: &[f64], row: &str) {
    let fit = result.randomized_effect().unwrap();
    let (effect, variance) = score_moments(scores);
    close(fit.effect, effect, "published effect");
    close(fit.standard_error.expect("a published standard error").powi(2), variance, "variance");
    let [lo, hi] = fit.interval_95.expect("the supported fixture publishes an interval");
    close(lo, effect - Z975 * variance.sqrt(), "interval lower");
    close(hi, effect + Z975 * variance.sqrt(), "interval upper");
    assert_eq!(unit_of(result).as_deref(), Some(row));
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`bernoulli_score_contrast_is_unbiased_over_every_assignment_and_publishes_the_hand_interval`)
#[test]
fn bernoulli_score_contrast_is_unbiased_over_every_assignment_and_publishes_the_hand_interval() {
    antecedent::evidence_unit!("graphless", BERNOULLI_HT);
    enumerate_bernoulli(None);

    // 80 rows at probability one half, 40 per arm: the row's support.
    let m = 80_usize;
    let assignment: Vec<bool> = (0..m).map(|i| i % 4 < 2).collect();
    let outcomes: Vec<f64> =
        (0..m).map(|i| 2.0 + 1.8 * f64::from(assignment[i]) + (0.53 * i as f64).cos()).collect();
    let scores: Vec<f64> = (0..m)
        .map(|i| if assignment[i] { outcomes[i] / 0.5 } else { -outcomes[i] / 0.5 })
        .collect();
    let result =
        run(bernoulli_query(assignment, vec![0.5; m]), &[("outcome", &outcomes[..])], &ctx());
    assert_published_score_interval(&result, &scores, BERNOULLI_HT);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`fixed_coefficient_cuped_is_unbiased_over_every_assignment_and_publishes_the_hand_interval`)
#[test]
fn fixed_coefficient_cuped_is_unbiased_over_every_assignment_and_publishes_the_hand_interval() {
    antecedent::evidence_unit!("graphless", BERNOULLI_FIXED_CUPED);
    let c = 1.25;
    let x = [0.3, -1.2, 0.8, 2.0, -0.5, 1.1, -2.2, 0.0, 1.7, -0.9];
    enumerate_bernoulli(Some((c, x)));

    // 80 rows, probability 0.5, the kernel's spread-drawn assignment.
    let m = 80_usize;
    let assignment: Vec<bool> = (0..m).map(|i| spread(300 + i as u64) < 0.5).collect();
    let treated = assignment.iter().filter(|a| **a).count();
    assert!(treated >= 30 && m - treated >= 30);
    let covariate: Vec<f64> = (0..m).map(|i| (0.19 * i as f64).sin()).collect();
    let raw: Vec<f64> = (0..m)
        .map(|i| {
            2.0 + c * covariate[i]
                + 0.4 * (spread(700 + i as u64) - 0.5)
                + 1.8 * f64::from(assignment[i])
        })
        .collect();
    let scores: Vec<f64> = (0..m)
        .map(|i| {
            let adjusted = raw[i] - c * covariate[i];
            if assignment[i] { adjusted / 0.5 } else { -adjusted / 0.5 }
        })
        .collect();
    let query =
        bernoulli_query(assignment, vec![0.5; m]).with_fixed_cuped(VariableId::from_raw(1), c);
    let result = run(query, &[("outcome", &raw[..]), ("baseline", &covariate[..])], &ctx());
    assert_published_score_interval(&result, &scores, BERNOULLI_FIXED_CUPED);
}

// ---------------------------------------------------------------------------------- ANCOVA

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

/// The ANCOVA effect and HC0 variance the route publishes match the exact rational fit frozen
/// in the kernel check's reference, at the kernel check's tolerances. The reference's
/// difference-in-means case has no covariate, which the route answers with the Horvitz-Thompson
/// contrast, so it is not an ANCOVA case here.
#[test]
fn ancova_effect_and_hc0_variance_match_the_exact_rational_fit() {
    antecedent::evidence_unit!("graphless", BERNOULLI_ANCOVA);
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/ancova_reference.json"
    ))
    .unwrap();
    let ctx = ctx();
    let mut checked = 0;
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let y = floats(&case["y"]);
        let t: Vec<bool> =
            case["t"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
        let x: Vec<Vec<f64>> = case["x"].as_array().unwrap().iter().map(floats).collect();
        if x.is_empty() {
            continue;
        }
        let rel = if name.contains("offset") {
            1e-5
        } else if name.contains("collinear") {
            1e-6
        } else {
            1e-9
        };
        let n = y.len();
        let names: Vec<String> = (0..x.len()).map(|k| format!("x{k}")).collect();
        let mut columns: Vec<(&str, &[f64])> = vec![("outcome", y.as_slice())];
        columns.extend(names.iter().map(String::as_str).zip(x.iter().map(Vec::as_slice)));
        let covariates: Vec<VariableId> =
            (1..=x.len()).map(|k| VariableId::from_raw(k as u32)).collect();
        let query = bernoulli_query(t, vec![0.5; n]).with_ancova(covariates);
        let result = run(query, &columns, &ctx);
        let fit = result.randomized_effect().unwrap();
        let (effect, hc0) = (case["effect"].as_f64().unwrap(), case["hc0"].as_f64().unwrap());
        assert!(
            (fit.effect - effect).abs() <= rel * effect.abs(),
            "{name}: {} vs {effect}",
            fit.effect
        );
        assert!(
            (fit.variance_upper_bound - hc0).abs() <= rel * hc0.abs(),
            "{name}: {} vs {hc0}",
            fit.variance_upper_bound
        );
        checked += 1;
    }
    assert_eq!(checked, 6);
}

// ----------------------------------------------------------------------- complete Neyman

const NEYMAN_Y0: [f64; 9] = [0.0, 1.0, 1.0, 2.0, 2.5, 3.0, 7.0, 0.5, 12.0];
const NEYMAN_TAU: [f64; 9] = [1.0, -2.0, 0.5, 4.0, 0.0, 3.0, -1.5, 6.0, -4.0];

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`complete_randomization_is_unbiased_with_the_neyman_variance_and_exact_slack`)
#[test]
fn complete_randomization_is_unbiased_with_the_neyman_variance_and_exact_slack() {
    antecedent::evidence_unit!("graphless", COMPLETE_NEYMAN);
    let ctx = ctx();
    let y1: Vec<f64> = NEYMAN_Y0.iter().zip(&NEYMAN_TAU).map(|(a, b)| a + b).collect();
    for n1 in [2_usize, 3, 4, 7] {
        let n0 = 9 - n1;
        let (mut sum, mut sum_sq, mut bound, mut count): (f64, f64, f64, f64) =
            (0.0, 0.0, 0.0, 0.0);
        for treated in combinations(9, n1) {
            let assignment: Vec<bool> = (0..9).map(|i| treated.contains(&i)).collect();
            let outcomes: Vec<f64> =
                (0..9).map(|i| if assignment[i] { y1[i] } else { NEYMAN_Y0[i] }).collect();
            let query = RandomizedEffectQuery::with_design(
                RandomizationDesign::Complete { treated_units: n1 },
                VariableId::from_raw(0),
                assignment,
                vec![n1 as f64 / 9.0; 9],
                labels(9, "unit"),
                labels(9, "row"),
                ("control", "treated"),
            );
            let result = run(query, &[("outcome", &outcomes[..])], &ctx);
            let fit = result.randomized_effect().unwrap();
            sum += fit.effect;
            sum_sq += fit.effect * fit.effect;
            bound += fit.variance_upper_bound;
            count += 1.0;
        }
        let (s1, s0, st) = (pop_var(&y1), pop_var(&NEYMAN_Y0), pop_var(&NEYMAN_TAU));
        close(sum / count, mean(&NEYMAN_TAU), "unbiased");
        let true_var = s1 / n1 as f64 + s0 / n0 as f64 - st / 9.0;
        close(sum_sq / count - (sum / count).powi(2), true_var, "Neyman variance");
        close(bound / count, s1 / n1 as f64 + s0 / n0 as f64, "mean of the bound");
    }
}

// ---------------------------------------------------------------------- blocked Neyman

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`blocked_randomization_matches_the_independent_block_law`)
#[test]
fn blocked_randomization_matches_the_independent_block_law() {
    antecedent::evidence_unit!("graphless", STRATIFIED_NEYMAN);
    let ctx = ctx();
    // Blocks of 5 (2 treated) and 6 (3 treated), randomized independently.
    let y0 = [0.0, 1.0, 4.0, 2.0, 9.0, 1.0, 3.0, 3.5, 0.0, 6.0, 2.0];
    let tau = [2.0, -1.0, 0.5, 3.0, -3.0, 1.0, 1.0, 0.0, 5.0, -2.0, 2.5];
    let y1: Vec<f64> = y0.iter().zip(&tau).map(|(a, b)| a + b).collect();
    let blocks = [(0_usize..5, 2_usize), (5..11, 3)];
    let block_of: Vec<Arc<str>> =
        (0..11).map(|i| Arc::<str>::from(if i < 5 { "block-a" } else { "block-b" })).collect();
    let treated_per_row: Vec<usize> = (0..11).map(|i| if i < 5 { 2 } else { 3 }).collect();
    let probabilities: Vec<f64> = (0..11).map(|i| if i < 5 { 0.4 } else { 0.5 }).collect();
    let (mut sum, mut sum_sq, mut bound, mut count): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
    for a in combinations(5, 2) {
        for b in combinations(6, 3) {
            let assignment: Vec<bool> = (0..11)
                .map(|i| if i < 5 { a.contains(&i) } else { b.contains(&(i - 5)) })
                .collect();
            let outcomes: Vec<f64> =
                (0..11).map(|i| if assignment[i] { y1[i] } else { y0[i] }).collect();
            let query = RandomizedEffectQuery::with_design(
                RandomizationDesign::Stratified {
                    blocks: Arc::from(block_of.clone()),
                    treated_per_row: Arc::from(treated_per_row.clone()),
                },
                VariableId::from_raw(0),
                assignment,
                probabilities.clone(),
                labels(11, "unit"),
                labels(11, "row"),
                ("control", "treated"),
            );
            let result = run(query, &[("outcome", &outcomes[..])], &ctx);
            let fit = result.randomized_effect().unwrap();
            sum += fit.effect;
            sum_sq += fit.effect * fit.effect;
            bound += fit.variance_upper_bound;
            count += 1.0;
        }
    }
    assert!((count - 200.0).abs() < 1e-12);
    close(sum / count, mean(&tau), "blocked unbiased");
    let (mut true_var, mut bound_mean) = (0.0, 0.0);
    for (range, treated) in &blocks {
        let size = range.len() as f64;
        let w = size / 11.0;
        let (b1, b0, bt) = (&y1[range.clone()], &y0[range.clone()], &tau[range.clone()]);
        let (n1, n0) = (*treated as f64, size - *treated as f64);
        true_var += w * w * (pop_var(b1) / n1 + pop_var(b0) / n0 - pop_var(bt) / size);
        bound_mean += w * w * (pop_var(b1) / n1 + pop_var(b0) / n0);
    }
    close(sum_sq / count - (sum / count).powi(2), true_var, "blocked variance");
    close(bound / count, bound_mean, "blocked mean bound");
}

// ------------------------------------------------------------------------ cluster totals

/// A cluster-randomized query whose rows carry each cluster's total on its first row and zero
/// on the rest, so the route's cluster totals are the fixture's totals.
fn cluster_rows(
    sizes: &[usize],
    treated_clusters: &[usize],
    totals: impl Fn(usize, bool) -> f64,
    covariate: Option<&[f64]>,
) -> (RandomizedEffectQuery, Vec<f64>, Vec<f64>) {
    let k = sizes.len();
    let rows: usize = sizes.iter().sum();
    let (mut assignment, mut outcomes, mut baseline, mut clusters) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (c, &size) in sizes.iter().enumerate() {
        let treated = treated_clusters.contains(&c);
        for r in 0..size {
            assignment.push(treated);
            outcomes.push(if r == 0 { totals(c, treated) } else { 0.0 });
            baseline.push(match (r, covariate) {
                (0, Some(x)) => x[c],
                _ => 0.0,
            });
            clusters.push(Arc::<str>::from(format!("cluster-{c}")));
        }
    }
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Cluster { treated_clusters: treated_clusters.len() },
        VariableId::from_raw(0),
        assignment,
        vec![treated_clusters.len() as f64 / k as f64; rows],
        clusters,
        labels(rows, "row"),
        ("control", "treated"),
    );
    (query, outcomes, baseline)
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`cluster_totals_estimate_the_per_row_effect_with_the_cluster_neyman_variance`)
#[test]
fn cluster_totals_estimate_the_per_row_effect_with_the_cluster_neyman_variance() {
    antecedent::evidence_unit!("graphless", CLUSTER_NEYMAN);
    let ctx = ctx();
    let sizes = [3_usize, 1, 4, 2, 6, 2, 5];
    let t0 = [4.0, 1.5, 7.0, 2.0, 11.0, 2.5, 9.0];
    let tau = [1.0, 2.0, -3.0, 0.5, 4.0, 1.0, -2.0];
    let t1: Vec<f64> = t0.iter().zip(&tau).map(|(a, b)| a + b).collect();
    let total_rows = sizes.iter().sum::<usize>() as f64;
    let (j, n1) = (7_usize, 3_usize);
    let scale = j as f64 / total_rows;
    let (mut sum, mut sum_sq, mut bound, mut count): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
    for treated in combinations(j, n1) {
        let (query, outcomes, _) =
            cluster_rows(&sizes, &treated, |c, arm| if arm { t1[c] } else { t0[c] }, None);
        let result = run(query, &[("outcome", &outcomes[..])], &ctx);
        let fit = result.randomized_effect().unwrap();
        sum += fit.effect;
        sum_sq += fit.effect * fit.effect;
        bound += fit.variance_upper_bound;
        count += 1.0;
    }
    close(sum / count, tau.iter().sum::<f64>() / total_rows, "cluster unbiased");
    let (s1, s0, st) = (pop_var(&t1), pop_var(&t0), pop_var(&tau));
    let n0 = (j - n1) as f64;
    close(
        sum_sq / count - (sum / count).powi(2),
        scale * scale * (s1 / n1 as f64 + s0 / n0 - st / j as f64),
        "cluster variance",
    );
    close(bound / count, scale * scale * (s1 / n1 as f64 + s0 / n0), "cluster mean bound");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`covariate_adjusted_cluster_totals_have_the_exact_neyman_mean_and_variance`)
#[test]
fn covariate_adjusted_cluster_totals_have_the_exact_neyman_mean_and_variance() {
    antecedent::evidence_unit!("graphless", CLUSTER_FIXED_CUPED);
    let ctx = ctx();
    let sizes = [2_usize, 3, 2, 4, 3, 2, 3, 3];
    let covariate = [1.5, 2.0, 0.5, 3.5, 2.5, 1.0, 3.0, 2.0];
    let control = [3.0, 5.5, 1.0, 9.0, 6.0, 2.5, 7.5, 5.0];
    let effect = [1.0, 2.5, 0.5, 4.0, 2.0, 0.0, 3.5, 1.5];
    let treated: Vec<f64> = control.iter().zip(&effect).map(|(c, e)| c + e).collect();
    let k = sizes.len();
    let rows: usize = sizes.iter().sum();
    let scale = k as f64 / rows as f64;
    let truth = effect.iter().sum::<f64>() / rows as f64;
    for theta in [0.0, 0.7, -1.3, 2.4] {
        let adj1: Vec<f64> = treated.iter().zip(&covariate).map(|(y, x)| y - theta * x).collect();
        let adj0: Vec<f64> = control.iter().zip(&covariate).map(|(y, x)| y - theta * x).collect();
        let (mut count, mut mean_effect, mut mean_square, mut mean_bound): (f64, f64, f64, f64) =
            (0.0, 0.0, 0.0, 0.0);
        for picked in combinations(k, 4) {
            let (query, outcomes, baseline) = cluster_rows(
                &sizes,
                &picked,
                |c, arm| if arm { treated[c] } else { control[c] },
                Some(&covariate[..]),
            );
            let query = query.with_fixed_cuped(VariableId::from_raw(1), theta);
            let result =
                run(query, &[("outcome", &outcomes[..]), ("baseline", &baseline[..])], &ctx);
            let fit = result.randomized_effect().unwrap();
            count += 1.0;
            mean_effect += fit.effect;
            mean_square += (fit.effect - truth).powi(2);
            mean_bound += fit.variance_upper_bound;
        }
        assert!((count - 70.0).abs() < 1e-12);
        close(mean_effect / count, truth, &format!("unbiased (theta {theta})"));
        let s_tau = pop_var(&effect);
        let exact =
            scale * scale * (pop_var(&adj1) / 4.0 + pop_var(&adj0) / 4.0 - s_tau / k as f64);
        close(mean_square / count, exact, &format!("exact variance (theta {theta})"));
        close(
            mean_bound / count,
            scale * scale * (pop_var(&adj1) / 4.0 + pop_var(&adj0) / 4.0),
            &format!("mean variance bound (theta {theta})"),
        );
    }
}

/// The estimated cluster-total slope is the hand OLS slope of the observed totals on the
/// centred prediction totals, the contrast is the Neyman contrast of the adjusted totals, and
/// over every assignment it is not the unadjusted per-row ITT, which a coefficient fixed outside
/// the experiment (the fixed-coefficient route at 2) keeps exactly.
#[test]
fn estimated_cluster_total_slope_is_not_the_fixed_coefficient_identity() {
    use antecedent::analysis::randomized_adjustment::RandomizedAdjustment;

    antecedent::evidence_unit!("graphless", CLUSTER_ESTIMATED_CUPED);
    let ctx = ctx();
    let prediction = [0.0, 0.0, 1.0, 1.0, 5.0, 5.0];
    let control = [1.0, 1.2, 1.1, 0.9, 2.0, 2.4];
    let treated = [1.0, 1.2, 3.1, 2.9, 12.0, 12.4];
    let sizes = [1_usize; 6];
    let rows = 6.0;
    let truth = treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / rows;
    let (mut estimated, mut fixed, mut assignments): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for picked in combinations(6, 3) {
        let (query, outcomes, baseline) = cluster_rows(
            &sizes,
            &picked,
            |c, arm| if arm { treated[c] } else { control[c] },
            Some(&prediction[..]),
        );
        let data = TabularData::from_f64_columns([
            ("outcome", outcomes.as_slice()),
            ("prediction", baseline.as_slice()),
        ])
        .unwrap();
        let result = Study::tabular(data)
            .query(query.clone())
            .randomized_adjustment(RandomizedAdjustment::ClusterTotalCupac {
                covariate: VariableId::from_raw(1),
            })
            .build()
            .unwrap()
            .run(&ctx)
            .unwrap();
        let fit = result.randomized_effect().unwrap();
        // Hand slope on the totals, adjusted totals, and their Neyman contrast.
        let (my, mx) = (mean(&outcomes), mean(&prediction));
        let theta = outcomes.iter().zip(&prediction).map(|(y, x)| (y - my) * (x - mx)).sum::<f64>()
            / prediction.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
        let adjusted: Vec<f64> =
            outcomes.iter().zip(&prediction).map(|(y, x)| y - theta * (x - mx)).collect();
        let arm = |want: bool| -> Vec<f64> {
            (0..6).filter(|c| picked.contains(c) == want).map(|c| adjusted[c]).collect()
        };
        let (t, c) = (arm(true), arm(false));
        close(fit.adjustment_coefficient.expect("the fitted slope"), theta, "slope");
        close(fit.effect, mean(&t) - mean(&c), "adjusted Neyman contrast");
        close(fit.variance_upper_bound, pop_var(&t) / 3.0 + pop_var(&c) / 3.0, "Neyman bound");
        assert!(fit.interval_95.is_none(), "three clusters per arm publish no interval");
        let locked = run(
            query.with_fixed_cuped(VariableId::from_raw(1), 2.0),
            &[("outcome", &outcomes[..]), ("prediction", &baseline[..])],
            &ctx,
        );
        fixed += locked.randomized_effect().unwrap().effect;
        estimated += fit.effect;
        assignments += 1.0;
    }
    assert!((assignments - 20.0).abs() < 1e-12);
    close(fixed / assignments, truth, "a fixed coefficient stays unbiased");
    assert!(
        (estimated / assignments - truth).abs() > 1e-6,
        "a slope fit on these clusters is not the unadjusted contrast"
    );
}

// ----------------------------------------------------------------------------- factorial

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`factorial_main_effects_and_interaction_match_the_four_cell_randomization_law`)
#[test]
fn factorial_main_effects_and_interaction_match_the_four_cell_randomization_law() {
    antecedent::evidence_unit!("graphless", FACTORIAL_NEYMAN);
    let ctx = ctx();
    // Eight units, four potential outcomes each (cells 00, 10, 01, 11), two units per cell.
    let y: [[f64; 4]; 8] = [
        [0.0, 1.0, 2.0, 5.0],
        [1.0, 1.5, 0.0, 2.0],
        [2.0, 4.0, 3.0, 3.0],
        [0.5, 0.0, 1.0, 6.5],
        [3.0, 3.5, 4.0, 9.0],
        [1.0, 2.0, 1.0, 1.0],
        [0.0, 0.5, 2.5, 3.0],
        [2.0, 2.0, 5.0, 4.0],
    ];
    let col = |c: usize| -> Vec<f64> { y.iter().map(|row| row[c]).collect() };
    let primary_truth = 0.5 * (mean(&col(1)) - mean(&col(0)) + mean(&col(3)) - mean(&col(2)));
    let secondary_truth = 0.5 * (mean(&col(2)) - mean(&col(0)) + mean(&col(3)) - mean(&col(1)));
    let interaction_truth = mean(&col(3)) - mean(&col(2)) - mean(&col(1)) + mean(&col(0));
    let mut stats = [(0.0_f64, 0.0_f64); 3];
    let (mut main_bound, mut inter_bound, mut count): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for c00 in combinations(8, 2) {
        let rest0: Vec<usize> = (0..8).filter(|i| !c00.contains(i)).collect();
        for p10 in combinations(6, 2) {
            let c10: Vec<usize> = p10.iter().map(|&k| rest0[k]).collect();
            let rest1: Vec<usize> = (0..6).filter(|k| !p10.contains(k)).map(|k| rest0[k]).collect();
            for p01 in combinations(4, 2) {
                let c01: Vec<usize> = p01.iter().map(|&k| rest1[k]).collect();
                let cell = |i: usize| {
                    if c00.contains(&i) {
                        0
                    } else if c10.contains(&i) {
                        1
                    } else if c01.contains(&i) {
                        2
                    } else {
                        3
                    }
                };
                let cells: Vec<usize> = (0..8).map(cell).collect();
                let outcomes: Vec<f64> = (0..8).map(|i| y[i][cells[i]]).collect();
                let query = RandomizedEffectQuery::with_design(
                    RandomizationDesign::Factorial2x2 {
                        second_factor_assignment: cells.iter().map(|c| *c >= 2).collect(),
                        cell_counts: [2; 4],
                        second_factor_arms: ("b0".into(), "b1".into()),
                    },
                    VariableId::from_raw(0),
                    cells.iter().map(|c| c % 2 == 1).collect::<Vec<_>>(),
                    vec![0.5; 8],
                    labels(8, "unit"),
                    labels(8, "row"),
                    ("control", "treated"),
                );
                let result = run(query, &[("outcome", &outcomes[..])], &ctx);
                let fit = result.randomized_effect().unwrap();
                let values = [
                    fit.effect,
                    fit.second_factor_effect.unwrap(),
                    fit.factorial_interaction.unwrap(),
                ];
                for (slot, value) in values.iter().enumerate() {
                    stats[slot].0 += value;
                    stats[slot].1 += value * value;
                }
                main_bound += fit.variance_upper_bound;
                inter_bound += fit.factorial_interaction_variance.unwrap();
                count += 1.0;
            }
        }
    }
    assert!((count - 2520.0).abs() < 1e-12);
    for (slot, truth, name) in [
        (0, primary_truth, "primary"),
        (1, secondary_truth, "secondary"),
        (2, interaction_truth, "interaction"),
    ] {
        close(stats[slot].0 / count, truth, name);
    }
    let cell_sum: f64 = (0..4).map(|c| pop_var(&col(c)) / 2.0).sum();
    close(inter_bound / count, cell_sum, "interaction mean bound");
    close(main_bound / count, cell_sum / 4.0, "main-effect mean bound");
    let variance = |slot: usize| stats[slot].1 / count - (stats[slot].0 / count).powi(2);
    assert!(variance(2) <= inter_bound / count + 1e-12);
    assert!(variance(0) <= main_bound / count + 1e-12);
    assert!(variance(1) <= main_bound / count + 1e-12);
}

// ----------------------------------------------------------------------------- multi-arm

/// A multi-arm query whose arm order is `order` (the first is the reference): `assignment` and
/// `table` are in the fixture's arm indices.
fn multi_arm_query(
    assignment: &[usize],
    table: &[Vec<f64>],
    order: [usize; 3],
) -> RandomizedEffectQuery {
    let n = assignment.len();
    let names = ["a0", "a1", "a2"];
    let position = |arm: usize| order.iter().position(|&o| o == arm).unwrap();
    let arms: Vec<usize> = assignment.iter().map(|&a| position(a)).collect();
    let rows: Vec<Vec<f64>> =
        table.iter().map(|row| order.iter().map(|&o| row[o]).collect()).collect();
    let realized: Vec<f64> = (0..n).map(|i| rows[i][arms[i]]).collect();
    RandomizedEffectQuery::with_design(
        RandomizationDesign::MultiArm {
            assignment: Arc::from(arms.clone()),
            probabilities: rows.into(),
            arms: order.map(|o| Arc::<str>::from(names[o])).into(),
        },
        VariableId::from_raw(0),
        arms.iter().map(|&a| a != 0).collect::<Vec<_>>(),
        realized,
        labels(n, "unit"),
        labels(n, "row"),
        (names[order[0]], names[order[1]]),
    )
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`three_action_contrast_selects_the_right_columns_and_stays_unbiased`)
#[test]
fn three_action_contrast_selects_the_right_columns_and_stays_unbiased() {
    antecedent::evidence_unit!("graphless", MULTI_ARM_HT);
    let ctx = ctx();
    let y: [[f64; 3]; 7] = [
        [0.0, 2.0, 5.0],
        [1.0, 0.5, 4.0],
        [3.0, 3.0, 2.0],
        [2.5, 6.0, 1.0],
        [0.0, -1.0, 0.5],
        [4.0, 4.5, 9.0],
        [1.5, 0.0, 2.0],
    ];
    let probs: [[f64; 3]; 7] = [
        [0.2, 0.3, 0.5],
        [0.5, 0.25, 0.25],
        [0.1, 0.6, 0.3],
        [0.4, 0.4, 0.2],
        [0.3, 0.3, 0.4],
        [0.25, 0.5, 0.25],
        [0.6, 0.1, 0.3],
    ];
    let table: Vec<Vec<f64>> = probs.iter().map(|p| p.to_vec()).collect();
    let pairs = [(0_usize, 2_usize), (2, 1), (1, 0)];
    let mut law = [(0.0_f64, 0.0_f64, 0.0_f64); 3];
    for code in 0..3_usize.pow(7) {
        let assignment: Vec<usize> = (0..7).map(|i| code / 3_usize.pow(i as u32) % 3).collect();
        let weight: f64 = (0..7).map(|i| probs[i][assignment[i]]).product();
        let outcomes: Vec<f64> = (0..7).map(|i| y[i][assignment[i]]).collect();
        // The route refuses a trial with an unobserved arm; the kernel's contrast is still
        // defined there, and the hand law below averages over every assignment.
        let every_arm = (0..3).all(|arm| assignment.contains(&arm));
        let fit = every_arm.then(|| {
            run(
                multi_arm_query(&assignment, &table, [0, 1, 2]),
                &[("outcome", &outcomes[..])],
                &ctx,
            )
        });
        for (slot, &(reference, action)) in pairs.iter().enumerate() {
            let scores: Vec<f64> = (0..7)
                .map(|i| {
                    if assignment[i] == action {
                        outcomes[i] / probs[i][action]
                    } else if assignment[i] == reference {
                        -outcomes[i] / probs[i][reference]
                    } else {
                        0.0
                    }
                })
                .collect();
            let (effect, variance) = score_moments(&scores);
            law[slot].0 += weight * effect;
            law[slot].1 += weight * effect * effect;
            law[slot].2 += weight * variance;
            if let Some(result) = &fit {
                // The published arm values are the Horvitz-Thompson arm means.
                let values = &result.randomized_effect().unwrap().multi_arm_values;
                close(values[action].1 - values[reference].1, effect, "action contrast");
                assert_eq!(values[action].3, assignment.iter().filter(|&&a| a == action).count());
            }
        }
    }
    for (slot, &(reference, action)) in pairs.iter().enumerate() {
        let tau: Vec<f64> = (0..7).map(|i| y[i][action] - y[i][reference]).collect();
        let tau_mean = mean(&tau);
        close(law[slot].0, tau_mean, "unbiased");
        let slack = tau.iter().map(|t| (t - tau_mean).powi(2)).sum::<f64>() / 42.0;
        close(law[slot].2, law[slot].1 - law[slot].0.powi(2) + slack, "E[variance]");
    }

    // 420 rows at probabilities (0.3, 0.3, 0.4), 140 per action: every action-versus-reference
    // contrast publishes effect -/+ z sqrt(variance). The route's reference is its first arm,
    // so each pair is run with its reference declared first.
    let m = 420_usize;
    let row = [0.3, 0.3, 0.4];
    let table: Vec<Vec<f64>> = vec![row.to_vec(); m];
    let assignment: Vec<usize> = (0..m).map(|i| (i + i / 7) % 3).collect();
    let outcomes: Vec<f64> =
        (0..m).map(|i| 1.0 + 0.5 * assignment[i] as f64 + (0.37 * i as f64).sin()).collect();
    for (reference, action) in pairs {
        let other = 3 - reference - action;
        let result = run(
            multi_arm_query(&assignment, &table, [reference, action, other]),
            &[("outcome", &outcomes[..])],
            &ctx,
        );
        let scores: Vec<f64> = (0..m)
            .map(|i| {
                if assignment[i] == action {
                    outcomes[i] / row[action]
                } else if assignment[i] == reference {
                    -outcomes[i] / row[reference]
                } else {
                    0.0
                }
            })
            .collect();
        let (effect, variance) = score_moments(&scores);
        let fit = result.randomized_effect().unwrap();
        close(fit.effect, effect, "published effect");
        let [lo, hi] = fit.multi_arm_intervals_95[1].expect("420 rows and 140 per action publish");
        close(lo, effect - Z975 * variance.sqrt(), "interval lower");
        close(hi, effect + Z975 * variance.sqrt(), "interval upper");
        assert_eq!(unit_of(&result).as_deref(), Some(MULTI_ARM_HT));
    }
}

// ---------------------------------------------------------------------------- switchback

/// Published two-sided 97.5% Student-t critical values, interpolated in 1 / df.
const T_TABLE: [(f64, f64); 11] = [
    (10.0, 2.2281),
    (12.0, 2.1788),
    (15.0, 2.1314),
    (20.0, 2.0860),
    (24.0, 2.0639),
    (30.0, 2.0423),
    (40.0, 2.0211),
    (50.0, 2.0086),
    (60.0, 2.0003),
    (80.0, 1.9901),
    (120.0, 1.9799),
];

fn table_critical(df: f64) -> f64 {
    let (lo, hi) = T_TABLE
        .windows(2)
        .map(|w| (w[0], w[1]))
        .find(|(a, b)| a.0 <= df && df <= b.0)
        .expect("degrees of freedom inside the t table");
    let share = (1.0 / lo.0 - 1.0 / df) / (1.0 / lo.0 - 1.0 / hi.0);
    lo.1 + share * (hi.1 - lo.1)
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`switchback_student_interval_matches_the_hand_computation`)
#[test]
fn switchback_student_interval_matches_the_hand_computation() {
    antecedent::evidence_unit!("graphless", SWITCHBACK_HT);
    let (sequences, periods) = (40_usize, 6_usize);
    let n = sequences * periods;
    let assignment: Vec<bool> = (0..n).map(|i| spread(5_000 + i as u64) < 0.5).collect();
    let probability = 0.5;
    let outcomes: Vec<f64> = (0..n)
        .map(|i| {
            let s = i / periods;
            1.0 + 1.2 * f64::from(assignment[i])
                + (spread(60 + s as u64) - 0.5)
                + 0.5 * (spread(8_000 + i as u64) - 0.5)
        })
        .collect();
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Switchback {
            periods: (0..n).map(|i| Arc::<str>::from(format!("p{}", i % periods))).collect(),
        },
        VariableId::from_raw(0),
        assignment.clone(),
        vec![probability; n],
        (0..n).map(|i| Arc::<str>::from(format!("seq-{}", i / periods))).collect::<Vec<_>>(),
        labels(n, "row"),
        ("off", "on"),
    );
    let result = run(query, &[("outcome", &outcomes[..])], &ctx());
    let fit = result.randomized_effect().unwrap();

    let totals: Vec<f64> = (0..sequences)
        .map(|s| {
            (s * periods..(s + 1) * periods)
                .map(|i| {
                    if assignment[i] {
                        outcomes[i] / probability
                    } else {
                        -outcomes[i] / (1.0 - probability)
                    }
                })
                .sum()
        })
        .collect();
    let mean_total = mean(&totals);
    let effect = mean_total * sequences as f64 / n as f64;
    let s = sequences as f64;
    let variance = s / (s - 1.0) * totals.iter().map(|t| (t - mean_total).powi(2)).sum::<f64>()
        / (n * n) as f64;
    close(fit.effect, effect, "switchback effect");
    close(fit.variance_upper_bound, variance, "sequence sandwich variance");
    let [lo, hi] = fit.interval_95.expect("40 balanced sequences publish an interval");
    let se = variance.sqrt();
    let critical = (hi - effect) / se;
    close((effect - lo) / se, critical, "interval is symmetric");
    assert!((critical - table_critical(s - 1.0)).abs() < 1e-3, "t critical {critical}");
    assert_eq!(unit_of(&result).as_deref(), Some(SWITCHBACK_HT));
}

// ------------------------------------------------------------------ Bayesian arm posteriors

/// Run every reference case of `model` and `estimand` whose contrast compares two arms as a
/// complete two-arm trial through the Bayesian randomized route, and compare its posterior
/// mean and equal-tailed 95% interval with the exact law. The arms of a third, unweighted arm
/// are independent of the contrast, so its rows are left out. The route's draws are the exact
/// law's quantile grid (2,000 points, the draws the row is measured with), so the tolerance is
/// the kernel check's lattice tolerance doubled for the grid. Returns the cases run.
fn check_arm_posterior_cases(model_name: &str, estimand: &str) -> usize {
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/randomized_posterior_reference.json"
    ))
    .unwrap();
    let ctx = ctx();
    let mut ran = 0;
    for case in cases {
        if case["model"] != model_name || case["estimand"] != estimand {
            continue;
        }
        let weights = floats(&case["weights"]);
        let Some(treated_arm) = weights.iter().position(|w| (w - 1.0).abs() < 1e-12) else {
            continue;
        };
        let Some(control_arm) = weights.iter().position(|w| (w + 1.0).abs() < 1e-12) else {
            continue;
        };
        if weights.iter().filter(|w| w.abs() > 1e-12).count() != 2 {
            continue;
        }
        let prior = floats(&case["prior"]);
        let model = if model_name == "bernoulli" {
            ArmOutcomeModel::Bernoulli(ArmBetaPrior { alpha: prior[0], beta: prior[1] })
        } else {
            ArmOutcomeModel::Gaussian(ArmNormalPrior {
                mean: prior[0],
                pseudo_units: prior[1],
                variance_shape: prior[2],
                variance_scale: prior[3],
            })
        };
        let outcome = floats(&case["outcome"]);
        let arm: Vec<usize> = case["assignment"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let kept: Vec<usize> = (0..outcome.len())
            .filter(|&i| arm[i] == treated_arm || arm[i] == control_arm)
            .collect();
        let outcomes: Vec<f64> = kept.iter().map(|&i| outcome[i]).collect();
        let assignment: Vec<bool> = kept.iter().map(|&i| arm[i] == treated_arm).collect();
        let n = kept.len();
        let n1 = assignment.iter().filter(|a| **a).count();
        let query = RandomizedEffectQuery::with_design(
            RandomizationDesign::Complete { treated_units: n1 },
            VariableId::from_raw(0),
            assignment,
            vec![n1 as f64 / n as f64; n],
            labels(n, "unit"),
            labels(n, "row"),
            ("control", "treated"),
        );
        let config = BayesianConfig::conjugate()
            .n_draws(2_000)
            .design_model(DesignPosteriorModel::ArmOutcome { model });
        let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
        let mut builder =
            Study::tabular(data).query(query).inference(InferenceMode::Bayesian(config));
        if estimand == "superpopulation" {
            builder = builder.estimator(EstimatorId::BayesianRandomizedSuperpopulation);
        }
        let result = builder.build().unwrap().run(&ctx).unwrap();
        let posterior = result.posterior.as_ref().expect("a posterior");
        let column = posterior.effect_column().unwrap_or(0);
        let summaries = &posterior.summaries;
        let name = format!("{model_name} {estimand} {weights:?}");
        let sd = case["sd"].as_f64().unwrap();
        let tol = 0.02 * sd;
        let (want_mean, lower, upper) = (
            case["mean"].as_f64().unwrap(),
            case["lower"].as_f64().unwrap(),
            case["upper"].as_f64().unwrap(),
        );
        assert!(
            (summaries.mean[column] - want_mean).abs() < tol,
            "{name} mean {}",
            summaries.mean[column]
        );
        assert!(
            (summaries.q025[column] - lower).abs() < 2.0 * tol,
            "{name} lower {}",
            summaries.q025[column]
        );
        assert!(
            (summaries.q975[column] - upper).abs() < 2.0 * tol,
            "{name} upper {}",
            summaries.q975[column]
        );
        ran += 1;
    }
    ran
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`gaussian_arm_finite_population_posterior_matches_the_exact_contrast_law`)
#[test]
fn gaussian_arm_finite_population_posterior_matches_the_exact_contrast_law() {
    antecedent::evidence_unit!("graphless", GAUSSIAN_FINITE_POSTERIOR);
    assert_eq!(check_arm_posterior_cases("gaussian", "finite_population"), 1);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`gaussian_arm_superpopulation_posterior_matches_the_exact_contrast_law`)
#[test]
fn gaussian_arm_superpopulation_posterior_matches_the_exact_contrast_law() {
    antecedent::evidence_unit!("graphless", GAUSSIAN_SUPER_POSTERIOR);
    assert_eq!(check_arm_posterior_cases("gaussian", "superpopulation"), 1);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`bernoulli_arm_superpopulation_posterior_matches_the_exact_contrast_law`)
#[test]
fn bernoulli_arm_superpopulation_posterior_matches_the_exact_contrast_law() {
    antecedent::evidence_unit!("graphless", BERNOULLI_SUPER_POSTERIOR);
    assert_eq!(check_arm_posterior_cases("bernoulli", "superpopulation"), 2);
}

// ------------------------------------------------------------- Bayesian switchback posterior

const SWITCHBACK_POSTERIOR: &str = "randomized_effect:switchback:compound_symmetric_gaussian_sequence_posterior:pointwise_95_posterior_quantiles";

/// The switchback posterior of the row's own model (no carryover, compound-symmetric errors at
/// the declared correlation 0.4, no period effects) on 24 sequences of 12 periods, against
/// `oracle_data/switchback_compound_posterior_reference.py` (frozen in the JSON beside it). The
/// script inverts each sequence's dense correlation matrix and forms the Normal-Inverse-Gamma
/// posterior from the residual in 60-digit arithmetic; the direct effect is Student t, and the
/// route's draws are that law's 2,000-point quantile grid, so the script also gives the grid's
/// type-7 2.5% and 97.5% points. The published mean and endpoints are held to those numbers at
/// the kernel check's interval tolerance.
#[test]
fn switchback_posterior_matches_the_exact_compound_symmetric_student_law() {
    antecedent::evidence_unit!("graphless", SWITCHBACK_POSTERIOR);
    use antecedent_estimate::switchback_posterior::{
        CarryoverDeclaration, PeriodAdjustment, SequenceDependence, SwitchbackModel,
        SwitchbackPrior,
    };
    let case: Value = serde_json::from_str(include_str!(
        "oracle_data/switchback_compound_posterior_reference.json"
    ))
    .unwrap();
    let number = |key: &str| case[key].as_f64().unwrap_or_else(|| panic!("{key}"));
    let (mut outcomes, mut assignment, mut sequence_ids, mut slots) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for sequence in case["sequences"].as_array().unwrap() {
        let id = sequence["id"].as_str().unwrap();
        let ys = sequence["y"].as_array().unwrap();
        let arms = sequence["assign"].as_array().unwrap();
        for (t, (y, arm)) in ys.iter().zip(arms).enumerate() {
            outcomes.push(y.as_f64().unwrap());
            assignment.push(arm.as_bool().unwrap());
            sequence_ids.push(Arc::<str>::from(id));
            slots.push(Arc::<str>::from(format!("p{t}")));
        }
    }
    let n = outcomes.len();
    assert_eq!(n, 288);
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Switchback { periods: slots.into() },
        VariableId::from_raw(0),
        assignment,
        vec![0.5; n],
        sequence_ids,
        labels(n, "row"),
        ("off", "on"),
    );
    let model = DesignPosteriorModel::Switchback {
        model: SwitchbackModel {
            carryover: CarryoverDeclaration::None,
            dependence: SequenceDependence::CompoundSymmetric { rho: number("rho") },
            periods: PeriodAdjustment::None,
            prior: SwitchbackPrior {
                effect_precision: number("effect_precision"),
                nuisance_precision: number("nuisance_precision"),
                variance_shape: number("variance_shape"),
                variance_scale: number("variance_scale"),
            },
        },
    };
    let draws = usize::try_from(case["draws"].as_u64().unwrap()).unwrap();
    let config = BayesianConfig::conjugate().n_draws(draws).design_model(model);
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let result = Study::tabular(data)
        .query(query)
        .inference(InferenceMode::Bayesian(config))
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap();
    assert_eq!(unit_of(&result).as_deref(), Some(SWITCHBACK_POSTERIOR));
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().unwrap_or(0);
    let summaries = &posterior.summaries;
    let within = |got: f64, want: f64, what: &str| {
        assert!((got - want).abs() <= 1e-8 * want.abs().max(1.0), "{what}: {got} vs {want}");
    };
    within(summaries.mean[column], number("location"), "posterior mean");
    within(summaries.q025[column], number("grid_q025"), "2.5% point of the grid");
    within(summaries.q975[column], number("grid_q975"), "97.5% point of the grid");
    // The grid's endpoints lie within one grid step of the exact 95% interval.
    let step = 0.01 * number("scale");
    assert!((summaries.q025[column] - number("exact_lower")).abs() < step);
    assert!((summaries.q975[column] - number("exact_upper")).abs() < step);
}

// ----------------------------------------------------------- Bernoulli estimated-slope CUPED

/// Same-sample CUPED at the row's support: 80 rows at probability one half, 40 per arm. The
/// published slope is the hand pooled least-squares slope of the outcome on the covariate, the
/// effect is the mean Horvitz-Thompson score of the outcome residualized at that slope, and the
/// interval is the effect -/+ z times the root of the hand score variance.
#[test]
fn estimated_slope_cuped_publishes_the_hand_pooled_slope_contrast_and_interval() {
    use antecedent::analysis::randomized_adjustment::RandomizedAdjustment;

    antecedent::evidence_unit!("graphless", BERNOULLI_ESTIMATED_CUPED);
    let m = 80_usize;
    let assignment: Vec<bool> = (0..m).map(|i| i % 4 < 2).collect();
    let covariate: Vec<f64> = (0..m).map(|i| (0.19 * i as f64).sin() + 0.01 * i as f64).collect();
    let outcomes: Vec<f64> = (0..m)
        .map(|i| {
            2.0 + 1.1 * covariate[i]
                + 0.4 * (spread(900 + i as u64) - 0.5)
                + 1.8 * f64::from(assignment[i])
        })
        .collect();
    let (my, mx) = (mean(&outcomes), mean(&covariate));
    let slope = outcomes.iter().zip(&covariate).map(|(y, x)| (y - my) * (x - mx)).sum::<f64>()
        / covariate.iter().map(|x| (x - mx).powi(2)).sum::<f64>();
    let scores: Vec<f64> = (0..m)
        .map(|i| {
            let adjusted = outcomes[i] - slope * (covariate[i] - mx);
            if assignment[i] { adjusted / 0.5 } else { -adjusted / 0.5 }
        })
        .collect();
    let data = TabularData::from_f64_columns([
        ("outcome", outcomes.as_slice()),
        ("baseline", covariate.as_slice()),
    ])
    .unwrap();
    let result = Study::tabular(data)
        .query(bernoulli_query(assignment, vec![0.5; m]))
        .randomized_adjustment(RandomizedAdjustment::EstimatedCuped {
            covariate: VariableId::from_raw(1),
        })
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap();
    close(
        result.randomized_effect().unwrap().adjustment_coefficient.expect("the fitted slope"),
        slope,
        "pooled slope",
    );
    assert_published_score_interval(&result, &scores, BERNOULLI_ESTIMATED_CUPED);
}

// ------------------------------------------------------------ independent-factor 2x2 contrasts

/// The independent-factor 2x2 reading on 40 rows in each of the four cells (every cell
/// probability one quarter). From the hand cell means `(1/n) sum y/q`, cell variances
/// `(1/n^2) (1-q)/q^2 sum y^2`, main effects and interaction as fixed contrasts of the means and
/// the Young bounds (the sum of the cell variances for a main effect, four times it for the
/// interaction), the three published effects, bounds and normal intervals.
#[test]
fn independent_factor_contrasts_match_the_hand_cell_means_and_young_bounds() {
    antecedent::evidence_unit!("graphless", FACTORIAL_BERNOULLI);
    let n = 160_usize;
    let q = 0.25_f64;
    let cells: Vec<usize> = (0..n).map(|i| i % 4).collect();
    let outcomes: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) =
                (f64::from(u8::from(cells[i] >= 2)), f64::from(u8::from(cells[i] % 2 == 1)));
            1.0 + 0.7 * a + 1.1 * b + 0.9 * a * b + (spread(2_000 + i as u64) - 0.5)
        })
        .collect();
    let rows = vec![vec![q; 4]; n];
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::MultiArm {
            assignment: Arc::from(cells.clone()),
            probabilities: rows.into(),
            arms: ["a0b0", "a0b1", "a1b0", "a1b1"].map(Arc::<str>::from).into(),
        },
        VariableId::from_raw(0),
        cells.iter().map(|cell| *cell != 0).collect::<Vec<_>>(),
        vec![q; n],
        labels(n, "unit"),
        labels(n, "row"),
        ("a0b0", "a0b1"),
    );
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    let result = Study::tabular(data)
        .query(query)
        .estimator(EstimatorId::RandomizedFactorialBernoulliHt)
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap();
    let fit = result.randomized_effect().unwrap();

    let nf = n as f64;
    let mut cell_mean = [0.0_f64; 4];
    let mut cell_variance = [0.0_f64; 4];
    for cell in 0..4 {
        let (sum, squares) = (0..n)
            .filter(|&i| cells[i] == cell)
            .fold((0.0, 0.0), |acc, i| (acc.0 + outcomes[i], acc.1 + outcomes[i] * outcomes[i]));
        cell_mean[cell] = sum / q / nf;
        cell_variance[cell] = (1.0 - q) / (q * q) * squares / (nf * nf);
    }
    let effects = [
        0.5 * (cell_mean[2] + cell_mean[3] - cell_mean[0] - cell_mean[1]),
        0.5 * (cell_mean[1] + cell_mean[3] - cell_mean[0] - cell_mean[2]),
        cell_mean[3] - cell_mean[2] - cell_mean[1] + cell_mean[0],
    ];
    let main_bound: f64 = cell_variance.iter().sum();
    let bounds = [main_bound, main_bound, 4.0 * main_bound];
    let published = [
        (fit.effect, fit.variance_upper_bound, fit.interval_95),
        (
            fit.second_factor_effect.unwrap(),
            fit.second_factor_variance.unwrap(),
            fit.second_factor_interval_95,
        ),
        (
            fit.factorial_interaction.unwrap(),
            fit.factorial_interaction_variance.unwrap(),
            fit.factorial_interaction_interval_95,
        ),
    ];
    for (slot, (effect, bound, interval)) in published.into_iter().enumerate() {
        close(effect, effects[slot], "effect");
        close(bound, bounds[slot], "Young bound");
        let [lo, hi] = interval.expect("40 rows per cell publish all three intervals");
        close(lo, effects[slot] - Z975 * bounds[slot].sqrt(), "interval lower");
        close(hi, effects[slot] + Z975 * bounds[slot].sqrt(), "interval upper");
    }
    for (cell, (_, mean, variance, support)) in fit.multi_arm_values.iter().enumerate() {
        close(*mean, cell_mean[cell], "cell mean");
        close(*variance, cell_variance[cell], "cell variance");
        assert_eq!(*support, 40);
    }
    assert_eq!(unit_of(&result).as_deref(), Some(FACTORIAL_BERNOULLI));
}

// ------------------------------------------------- inverse-probability pseudo-posterior

const IPOW_POSTERIOR: &str = "randomized_effect:complete:gaussian_ipow_modular_posterior:conditional_pseudo_posterior_pointwise_95_quantiles";

/// A location-scale Student-t law.
struct StudentLaw {
    location: f64,
    scale: f64,
    df: f64,
}

/// The standard Student-t density.
fn student_density(t: f64, df: f64) -> f64 {
    use antecedent_stats::special::ln_gamma;
    (ln_gamma(0.5 * (df + 1.0))
        - ln_gamma(0.5 * df)
        - 0.5 * (df * std::f64::consts::PI).ln()
        - 0.5 * (df + 1.0) * (t * t / df).ln_1p())
    .exp()
}

/// `P(T1 - T0 <= q)` for independent Student-t laws: `E[P(T1 <= loc0 + s0 t + q)]` over the
/// standard t of the control arm, by Simpson's rule on `t` in `[-30, 30]` (the tails beyond
/// carry below 1e-35 at the arms' 68 degrees of freedom).
fn contrast_cdf(treated: &StudentLaw, control: &StudentLaw, q: f64) -> f64 {
    const PANELS: usize = 4_000;
    const HALF: f64 = 30.0;
    let step = 2.0 * HALF / PANELS as f64;
    let mut total = 0.0;
    for k in 0..=PANELS {
        let t = -HALF + step * k as f64;
        let weight = if k == 0 || k == PANELS {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let y = control.location + control.scale * t + q;
        let below = 1.0
            - antecedent_stats::special::student_t_sf(
                (y - treated.location) / treated.scale,
                treated.df,
            );
        total += weight * student_density(t, control.df) * below;
    }
    total * step / 3.0
}

/// The `p` quantile of the contrast law by bisection on [`contrast_cdf`].
fn contrast_quantile(
    treated: &StudentLaw,
    control: &StudentLaw,
    p: f64,
    centre: f64,
    sd: f64,
) -> f64 {
    let (mut lo, mut hi) = (centre - 12.0 * sd, centre + 12.0 * sd);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if contrast_cdf(treated, control, mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The supported IPW pseudo-posterior of a complete two-arm trial with missing outcomes, on a
/// planted fixture whose pseudo-outcomes are hand-computable. Each arm has 32 units at baseline
/// `z = 0` and 32 at `z = 1`, `Y(a) = 1 + 2a + 5z + (1 + z) e` with balanced `e = +-1`; a
/// unit's outcome is observed for 24 of 32 units in its arm's favoured stratum and 8 in the
/// other. The arm-wise logistic observation model on `(1, z)` is saturated, so its fit is the
/// stratum response share `pi_z` and its score-corrected pseudo-outcome is
/// `ybar_z + R (y - ybar_z) / pi_z` (`ybar_z` the stratum's responder mean): the
/// post-stratified estimating function. The unshrunk arm pseudo-means differ by the
/// structural 2 exactly (the responder contrast is 4.5). Under the declared
/// Normal-Inverse-Gamma prior (mean 0, one pseudo-unit, shape 2, scale 1) each arm mean is
/// Student-t with `2 (2 + 32)` degrees of freedom, location `64 m / 65` and squared scale
/// `(1 + D / 2 + 32 m^2 / 65) / (34 * 65)` (`m`, `D` the arm's pseudo-mean and deviance),
/// written out below. Asserted: the published contrast mean against the closed form
/// `64 / 65 * 2` (1e-5 sd: the route's lattice carries the contrast law to the cell, whose
/// half-cell offsets cancel between the arms), and the published 2.5% and 97.5% quantiles
/// against the quantiles of the difference of the two hand Student laws by quadrature and
/// bisection (5e-3 sd: the lattice's within-cell spread moves a quantile by about
/// `h^2 / 6` times the log-density slope, under 1e-3 sd at 16 cells per arm scale).
#[test]
fn ipow_pseudo_posterior_matches_the_hand_post_stratified_student_contrast_law() {
    antecedent::evidence_unit!("graphless", IPOW_POSTERIOR);
    let (mut y, mut z, mut assigned) = (Vec::new(), Vec::new(), Vec::new());
    for unit in 0..64_usize {
        let stratum = usize::from(unit >= 32);
        for arm in 0..2_usize {
            let responders = if arm == stratum { 24 } else { 8 };
            let seen = unit % 32 < responders;
            let centre = 1.0 + 2.0 * arm as f64 + 5.0 * stratum as f64;
            let noise = (1.0 + stratum as f64) * if unit % 2 == 0 { -1.0 } else { 1.0 };
            y.push(if seen { centre + noise } else { f64::NAN });
            z.push(stratum as f64);
            assigned.push(arm == 1);
        }
    }
    // Hand pseudo-outcomes: per arm and stratum the responder mean and response share.
    let cell = |i: usize| (usize::from(assigned[i]), z[i] as usize);
    let mut sums = [[0.0; 2]; 2];
    let mut seen_counts = [[0.0; 2]; 2];
    let mut sizes = [[0.0; 2]; 2];
    for (i, value) in y.iter().enumerate() {
        let (a, s) = cell(i);
        sizes[a][s] += 1.0;
        if value.is_finite() {
            sums[a][s] += value;
            seen_counts[a][s] += 1.0;
        }
    }
    let mut pseudo = [Vec::new(), Vec::new()];
    for (i, value) in y.iter().enumerate() {
        let (a, s) = cell(i);
        let ybar = sums[a][s] / seen_counts[a][s];
        let pi = seen_counts[a][s] / sizes[a][s];
        pseudo[a].push(if value.is_finite() { ybar + (value - ybar) / pi } else { ybar });
    }
    let pseudo_mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let unshrunk = pseudo_mean(&pseudo[1]) - pseudo_mean(&pseudo[0]);
    assert!((unshrunk - 2.0).abs() < 1e-12, "post-stratified contrast {unshrunk}");

    // Normal-Inverse-Gamma update of each arm's pseudo-outcomes.
    let laws: Vec<StudentLaw> = pseudo
        .iter()
        .map(|values| {
            let n = values.len() as f64;
            let m = pseudo_mean(values);
            let deviance: f64 = values.iter().map(|v| (v - m).powi(2)).sum();
            let kappa = 1.0 + n;
            let shape = 2.0 + n / 2.0;
            let scale = 1.0 + 0.5 * deviance + 0.5 * n * m * m / kappa;
            StudentLaw {
                location: n * m / kappa,
                scale: (scale / (shape * kappa)).sqrt(),
                df: 2.0 * shape,
            }
        })
        .collect();
    let mean = laws[1].location - laws[0].location;
    assert!((mean - 2.0 * 64.0 / 65.0).abs() < 1e-12);
    let sd = laws.iter().map(|law| law.scale.powi(2) * law.df / (law.df - 2.0)).sum::<f64>().sqrt();
    let lower = contrast_quantile(&laws[1], &laws[0], 0.025, mean, sd);
    let upper = contrast_quantile(&laws[1], &laws[0], 0.975, mean, sd);

    let data =
        TabularData::from_f64_columns([("outcome", y.as_slice()), ("z", z.as_slice())]).unwrap();
    let query = RandomizedEffectQuery::with_design(
        RandomizationDesign::Complete { treated_units: 64 },
        VariableId::from_raw(0),
        assigned,
        vec![0.5; 128],
        labels(128, "unit"),
        labels(128, "row"),
        ("control", "treated"),
    );
    let prior =
        ArmNormalPrior { mean: 0.0, pseudo_units: 1.0, variance_shape: 2.0, variance_scale: 1.0 };
    let config = BayesianConfig::conjugate()
        .n_draws(2_000)
        .design_model(DesignPosteriorModel::ArmOutcome { model: ArmOutcomeModel::Gaussian(prior) });
    let missing = antecedent_data::MissingDeclaration::new(
        antecedent_data::MissingPolicy::InverseProbabilityOfObservation,
    )
    .with_covariates(vec![VariableId::from_raw(1)]);
    let result = Study::tabular(data)
        .query(query)
        .inference(InferenceMode::Bayesian(config))
        .estimator(EstimatorId::BayesianRandomizedSuperpopulation)
        .missing(missing)
        .build()
        .unwrap()
        .run(&ctx())
        .unwrap();
    assert_eq!(unit_of(&result).as_deref(), Some(IPOW_POSTERIOR));
    let row = result.posterior_row().expect("the pseudo-posterior row");
    assert!(
        (row.mean[0] - 2.0 * 64.0 / 65.0).abs() < 1e-5 * sd,
        "contrast mean {} vs {}",
        row.mean[0],
        2.0 * 64.0 / 65.0
    );
    assert!((result.effect() - row.mean[0]).abs() < 1e-12, "point {}", result.effect());
    assert!((row.lower[0] - lower).abs() < 5e-3 * sd, "lower {} vs {lower}", row.lower[0]);
    assert!((row.upper[0] - upper).abs() < 5e-3 * sd, "upper {} vs {upper}", row.upper[0]);
}
