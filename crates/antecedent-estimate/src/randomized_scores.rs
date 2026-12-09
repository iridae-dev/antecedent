//! Conservative score inference for independently randomized action contrasts.
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Minimum independently assigned rows for a pointwise interval of a contrast among three or
/// more actions, and of the receipt-adjusted (Wald) contrast. Two-action score intervals are
/// supported by arm counts instead (`MIN_EXPECTED_ARM_ROWS_FOR_INTERVAL`).
///
/// A fixed design choice. The test `independent_bernoulli_and_multi_arm_coverage` runs the
/// three-or-more-action interval at 400 rows; `complier_wald_influence_interval_covers_known_truth`
/// runs the complier-effect interval at a larger size, so the complier-effect count is not
/// itself measured at 400. The compiler's route table restates the count as the `min_rows` of
/// those routes, and a facade test pins the equality.
#[doc(hidden)]
pub const MIN_ROWS_FOR_INTERVAL: usize = 400;
/// Minimum observed rows in each contrasted action for an interval.
#[doc(hidden)]
pub const MIN_ACTION_ROWS_FOR_INTERVAL: usize = 30;
/// Minimum expected rows in each arm of a two-action interval: the sum of the known assignment
/// probabilities of the arm. The observed counts are random, so an arm that the design itself
/// assigns too few rows leaves the normal approximation of its Horvitz–Thompson total unsupported
/// even when chance delivers [`MIN_ACTION_ROWS_FOR_INTERVAL`] of them. Known-truth coverage at
/// the boundary cells (`independent_two_action_coverage_at_the_arm_support_boundary`) measures
/// 0.94 to 0.98 here for 80 to 600 rows at probabilities 0.2 through 0.8.
pub const MIN_EXPECTED_ARM_ROWS_FOR_INTERVAL: f64 = 40.0;
/// Minimum declared probability for either contrasted action at every row: a fixed design
/// choice that bounds the inverse probability weights by its reciprocal (5).
/// `independent_two_action_coverage_at_the_arm_support_boundary` runs probabilities 0.2 through
/// 0.8. The route table restates it as the `min_probability` of each route, and a facade test
/// pins the equality.
#[doc(hidden)]
pub const MIN_ACTION_PROBABILITY_FOR_INTERVAL: f64 = 0.2;
use antecedent_core::ProbabilityTable;
use antecedent_stats::NORMAL_Q975 as NORMAL_95;

/// Horvitz–Thompson effect and its conservative independent-row score variance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndependentActionContrast {
    /// Average potential-outcome contrast, action minus reference.
    pub effect: f64,
    /// Sample-score sandwich variance for the effect.
    pub variance_upper_bound: f64,
    /// Number of observed rows assigned to the reference action.
    pub reference_support: usize,
    /// Number of observed rows assigned to the contrasted action.
    pub action_support: usize,
    /// Pointwise normal interval when the calibrated support conditions hold.
    pub interval_95: Option<[f64; 2]>,
}

/// Estimate an action contrast under independent assignment with known probabilities.
///
/// A row score is `I(A=action)Y/p_action − I(A=reference)Y/p_reference`.
/// Its sample variance divided by the row count conservatively estimates the
/// fixed-population assignment variance: between-row effect variation enters
/// the sandwich but not the true randomization variance. The normal interval
/// is withheld for weakly supported actions: a two-action contrast needs the arm
/// counts of 30 observed and [`MIN_EXPECTED_ARM_ROWS_FOR_INTERVAL`] expected rows
/// in each arm, a contrast among more actions 400 rows.
#[must_use]
pub fn independent_action_contrast(
    outcomes: &[f64],
    assignments: &[usize],
    probabilities: &(impl ProbabilityTable + ?Sized),
    reference: usize,
    action: usize,
) -> Option<IndependentActionContrast> {
    let n = outcomes.len();
    if n < 2 || assignments.len() != n || probabilities.row_count() != n || reference == action {
        return None;
    }
    let arms = probabilities.first_row()?.len();
    if arms < 2 || reference >= arms || action >= arms {
        return None;
    }
    let mut scores = Vec::with_capacity(n);
    let mut reference_support = 0;
    let mut action_support = 0;
    let mut reference_expected = 0.0;
    let mut action_expected = 0.0;
    let mut probability_supported = true;
    for i in 0..n {
        let row = probabilities.row_at(i);
        if !outcomes[i].is_finite()
            || row.len() != arms
            || assignments[i] >= arms
            || row.iter().any(|p| !p.is_finite() || *p <= 0.0 || *p > 1.0)
            || (row.iter().sum::<f64>() - 1.0).abs() > 1e-8
        {
            return None;
        }
        probability_supported &= row[reference] + 1e-12 >= MIN_ACTION_PROBABILITY_FOR_INTERVAL
            && row[action] + 1e-12 >= MIN_ACTION_PROBABILITY_FOR_INTERVAL;
        reference_expected += row[reference];
        action_expected += row[action];
        let score = if assignments[i] == action {
            action_support += 1;
            outcomes[i] / row[action]
        } else if assignments[i] == reference {
            reference_support += 1;
            -outcomes[i] / row[reference]
        } else {
            0.0
        };
        scores.push(score);
    }
    if reference_support == 0 || action_support == 0 {
        return None;
    }
    let effect = scores.iter().sum::<f64>() / n as f64;
    let variance_upper_bound = scores.iter().map(|score| (score - effect).powi(2)).sum::<f64>()
        / ((n - 1) as f64 * n as f64);
    if !effect.is_finite() || !variance_upper_bound.is_finite() || variance_upper_bound < 0.0 {
        return None;
    }
    let row_support = if arms == 2 {
        reference_expected + 1e-9 >= MIN_EXPECTED_ARM_ROWS_FOR_INTERVAL
            && action_expected + 1e-9 >= MIN_EXPECTED_ARM_ROWS_FOR_INTERVAL
    } else {
        n >= MIN_ROWS_FOR_INTERVAL
    };
    let interval_95 = (row_support
        && reference_support >= MIN_ACTION_ROWS_FOR_INTERVAL
        && action_support >= MIN_ACTION_ROWS_FOR_INTERVAL
        && probability_supported
        && variance_upper_bound > 0.0)
        .then(|| {
            let radius = NORMAL_95 * variance_upper_bound.sqrt();
            [effect - radius, effect + radius]
        });
    Some(IndependentActionContrast {
        effect,
        variance_upper_bound,
        reference_support,
        action_support,
        interval_95,
    })
}

/// Wald complier effect with its independent-unit influence-function variance.
///
/// Under exclusion, monotonicity, and randomized encouragement the ratio of the
/// Horvitz–Thompson intention-to-treat outcome contrast to the receipt first
/// stage estimates the complier average causal effect (CACE/LATE). Under
/// declared one-sided noncompliance every recipient is a complier, so the same
/// ratio estimates the treatment-on-treated effect. The ratio influence
/// function `(outcome_score − effect · receipt_score) / first_stage` gives the
/// independent-unit asymptotic variance; the normal interval is withheld for
/// small or weakly supported designs, including a first stage whose conservative
/// score interval reaches zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplierWaldEffect {
    /// Wald complier contrast (CACE/LATE, or one-sided treatment-on-treated).
    pub effect: f64,
    /// Horvitz–Thompson intention-to-treat outcome contrast (the ratio numerator).
    pub intention_to_treat_effect: f64,
    /// Receipt first stage (the ratio denominator).
    pub first_stage: f64,
    /// Independent-unit influence-function variance of the Wald contrast.
    pub variance: f64,
    /// Pointwise normal interval when the calibrated support conditions hold.
    pub interval_95: Option<[f64; 2]>,
}

/// Estimate the Wald complier effect from randomized encouragement and receipt.
///
/// `probabilities` are the known per-row treatment-assignment probabilities.
/// Returns `None` when the rows are misaligned, an outcome or probability is
/// out of range, or the receipt first stage is not finite and positive. The
/// interval additionally requires the conservative score-based 95% interval
/// for the first stage to exclude zero. A weak positive stage keeps its point
/// estimate but has no normal ratio interval. This guard does not turn the
/// normal ratio interval into a weak-instrument-robust confidence set. The
/// interval matches the retained
/// analyze route's published interval exactly;
/// the support itself is granted only on that route.
#[must_use]
pub fn complier_wald_effect(
    outcomes: &[f64],
    assignment: &[bool],
    received: &[bool],
    probabilities: &[f64],
) -> Option<ComplierWaldEffect> {
    let n = outcomes.len();
    if n < 2 || assignment.len() != n || received.len() != n || probabilities.len() != n {
        return None;
    }
    let mut outcome_scores = Vec::with_capacity(n);
    let mut receipt_scores = Vec::with_capacity(n);
    let mut treated = 0;
    let mut control = 0;
    let mut min_probability = f64::INFINITY;
    for i in 0..n {
        let p = probabilities[i];
        if !outcomes[i].is_finite() || !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return None;
        }
        min_probability = min_probability.min(p.min(1.0 - p));
        let sign = if assignment[i] {
            treated += 1;
            1.0 / p
        } else {
            control += 1;
            -1.0 / (1.0 - p)
        };
        outcome_scores.push(sign * outcomes[i]);
        receipt_scores.push(sign * f64::from(received[i]));
    }
    let intention_to_treat_effect = outcome_scores.iter().sum::<f64>() / n as f64;
    let first_stage = receipt_scores.iter().sum::<f64>() / n as f64;
    if !first_stage.is_finite() || first_stage <= 0.0 {
        return None;
    }
    let first_stage_variance =
        receipt_scores.iter().map(|score| (score - first_stage).powi(2)).sum::<f64>()
            / ((n - 1) as f64 * n as f64);
    let effect = intention_to_treat_effect / first_stage;
    let influence = outcome_scores
        .iter()
        .zip(&receipt_scores)
        .map(|(outcome, receipt)| (outcome - effect * receipt) / first_stage)
        .collect::<Vec<_>>();
    let mean = influence.iter().sum::<f64>() / n as f64;
    let variance = influence.iter().map(|value| (value - mean).powi(2)).sum::<f64>()
        / ((n - 1) as f64 * n as f64);
    if !effect.is_finite() || !variance.is_finite() || variance < 0.0 {
        return None;
    }
    let interval_95 = (n >= MIN_ROWS_FOR_INTERVAL
        && control >= MIN_ACTION_ROWS_FOR_INTERVAL
        && treated >= MIN_ACTION_ROWS_FOR_INTERVAL
        && min_probability + 1e-12 >= MIN_ACTION_PROBABILITY_FOR_INTERVAL
        && first_stage_variance.is_finite()
        && first_stage > NORMAL_95 * first_stage_variance.sqrt()
        && variance > 0.0)
        .then(|| {
            let radius = NORMAL_95 * variance.sqrt();
            [effect - radius, effect + radius]
        });
    Some(ComplierWaldEffect {
        effect,
        intention_to_treat_effect,
        first_stage,
        variance,
        interval_95,
    })
}

/// Horvitz–Thompson contrast after pooled covariate residualization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CupedHtEffect {
    /// Contrast of the residualized outcome.
    pub effect: f64,
    /// Pooled outcome-on-covariate slope.
    pub beta: f64,
    /// Independent-row score standard error of [`Self::effect`].
    pub standard_error: f64,
}

/// CUPED residualization with a known-propensity Horvitz–Thompson contrast.
///
/// The slope is the pooled outcome–covariate covariance divided by the
/// covariate's second moment. Refusal strings match the historical Python entry.
pub fn cuped_ht_effect(
    outcome: &[f64],
    covariate: &[f64],
    assignment: &[bool],
    propensity: &[f64],
) -> Result<CupedHtEffect, &'static str> {
    let n = outcome.len();
    if n < 2
        || covariate.len() != n
        || assignment.len() != n
        || (propensity.len() != 1 && propensity.len() != n)
    {
        return Err("outcome, covariate, assignment, and propensity must have compatible rows");
    }
    if outcome.iter().chain(covariate).any(|value| !value.is_finite()) {
        return Err("outcomes and covariates must be finite");
    }
    // Center relative to one observed value. Half-scaling protects a subtraction of
    // opposite extreme finite values; the usual path preserves subnormal differences.
    let anchor = covariate[0];
    let peak = covariate.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let half = peak > f64::MAX / 2.0;
    let difference = |x: f64| if half { x * 0.5 - anchor * 0.5 } else { x - anchor };
    let diff_scale = covariate.iter().map(|&x| difference(x).abs()).fold(0.0_f64, f64::max);
    if !diff_scale.is_finite() || diff_scale == 0.0 {
        return Err("CUPED covariate must have non-zero variance");
    }
    let mean_diff = antecedent_kernels::numeric::CompensatedSum::of(
        covariate.iter().map(|&x| difference(x) / diff_scale),
    ) / n as f64;
    let centered = |x: f64| difference(x) / diff_scale - mean_diff;
    let centered_scale = covariate.iter().map(|&x| centered(x).abs()).fold(0.0_f64, f64::max);
    if !centered_scale.is_finite() || centered_scale == 0.0 {
        return Err("CUPED covariate must have non-zero variance");
    }
    let normalized = |x: f64| centered(x) / centered_scale;
    let y_scale = outcome.iter().map(|y| y.abs()).fold(0.0_f64, f64::max).max(f64::MIN_POSITIVE);
    let y_mean =
        antecedent_kernels::numeric::CompensatedSum::of(outcome.iter().map(|y| y / y_scale))
            / n as f64;
    let covariance = antecedent_kernels::numeric::CompensatedSum::of(
        outcome.iter().zip(covariate).map(|(&y, &x)| (y / y_scale - y_mean) * normalized(x)),
    );
    let x_variance = antecedent_kernels::numeric::CompensatedSum::of(
        covariate.iter().map(|&x| normalized(x).powi(2)),
    );
    let normalized_beta = (covariance / x_variance) * y_scale;
    let beta = if diff_scale >= 1.0 {
        (normalized_beta / diff_scale) / centered_scale
    } else {
        (normalized_beta / centered_scale) / diff_scale
    } / if half { 2.0 } else { 1.0 };
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let pi = propensity[if propensity.len() == 1 { 0 } else { i }];
        if !pi.is_finite() || pi <= 0.0 || pi >= 1.0 {
            return Err("assignment propensities must be strictly between zero and one");
        }
        let adjusted = outcome[i] - normalized_beta * normalized(covariate[i]);
        let sign = if assignment[i] { 1.0 / pi } else { -1.0 / (1.0 - pi) };
        scores.push(sign * adjusted);
    }
    let effect = scores.iter().sum::<f64>() / n as f64;
    let variance = scores.iter().map(|score| (score - effect).powi(2)).sum::<f64>()
        / ((n - 1) as f64 * n as f64);
    Ok(CupedHtEffect { effect, beta, standard_error: variance.sqrt() })
}

/// Same-sample CUPED effect with its standard error and the support-gated pointwise interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EstimatedCupedContrast {
    /// Contrast of the residualized outcome, exactly [`CupedHtEffect::effect`].
    pub effect: f64,
    /// Pooled outcome-on-covariate slope, exactly [`CupedHtEffect::beta`].
    pub beta: f64,
    /// Independent-row score standard error, exactly [`CupedHtEffect::standard_error`].
    pub standard_error: f64,
    /// Pointwise normal interval around the effect, present when the two-action support
    /// conditions of [`independent_action_contrast`] hold and the standard error is positive.
    pub interval_95: Option<[f64; 2]>,
    /// Rows assigned to the control arm.
    pub control_support: usize,
    /// Rows assigned to the treated arm.
    pub treated_support: usize,
}

/// [`cuped_ht_effect`] with the arm-support gate of the independent Bernoulli interval.
///
/// The point estimate and standard error are the values `cuped_ht_effect` returns, bit for
/// bit. The interval is the normal interval of that standard error, published only where the
/// unadjusted Horvitz–Thompson contrast of the same assignment would publish one (30 observed
/// and 40 expected rows per arm, probabilities of at least 0.2), because the support
/// conditions concern the design and not the outcome.
pub fn estimated_cuped_contrast(
    outcome: &[f64],
    covariate: &[f64],
    assignment: &[bool],
    propensity: &[f64],
) -> Result<EstimatedCupedContrast, &'static str> {
    let fit = cuped_ht_effect(outcome, covariate, assignment, propensity)?;
    let n = outcome.len();
    let assignments = assignment.iter().map(|assigned| usize::from(*assigned)).collect::<Vec<_>>();
    let probabilities = (0..n)
        .map(|i| {
            let p = propensity[if propensity.len() == 1 { 0 } else { i }];
            vec![1.0 - p, p]
        })
        .collect::<Vec<_>>();
    let gate = independent_action_contrast(outcome, &assignments, &probabilities, 0, 1);
    let supported = gate.is_some_and(|contrast| contrast.interval_95.is_some());
    let interval_95 = (supported
        && fit.effect.is_finite()
        && fit.standard_error.is_finite()
        && fit.standard_error > 0.0)
        .then(|| {
            let radius = NORMAL_95 * fit.standard_error;
            [fit.effect - radius, fit.effect + radius]
        });
    let treated_support = assignment.iter().filter(|assigned| **assigned).count();
    Ok(EstimatedCupedContrast {
        effect: fit.effect,
        beta: fit.beta,
        standard_error: fit.standard_error,
        interval_95,
        control_support: n - treated_support,
        treated_support,
    })
}

/// Sharp-null Bernoulli randomization test of a Horvitz–Thompson contrast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BernoulliExactTest {
    /// Observed Horvitz–Thompson contrast.
    pub observed: f64,
    /// Probability-weighted two-sided tail under the sharp no-effect null.
    pub p_value: f64,
    /// Enumerated allocations, `2^n`.
    pub allocations: usize,
}

/// Exact Bernoulli randomization test for one to twenty units.
///
/// Every allocation is weighted by its known assignment probability. This is
/// not the equal-probability complete-randomization test.
pub fn bernoulli_exact_randomization_test(
    outcome: &[f64],
    assignment: &[bool],
    propensity: &[f64],
) -> Result<BernoulliExactTest, &'static str> {
    let n = outcome.len();
    if n == 0 || n > 20 || assignment.len() != n || (propensity.len() != 1 && propensity.len() != n)
    {
        return Err("exact randomization inference requires 1–20 aligned rows and propensities");
    }
    if outcome.iter().any(|value| !value.is_finite()) {
        return Err("outcomes must be finite");
    }
    let probabilities =
        (0..n).map(|i| propensity[if propensity.len() == 1 { 0 } else { i }]).collect::<Vec<_>>();
    if probabilities.iter().any(|value| !value.is_finite() || *value <= 0.0 || *value >= 1.0) {
        return Err("assignment propensities must be strictly between zero and one");
    }
    let observed = (0..n)
        .map(|i| {
            if assignment[i] {
                outcome[i] / probabilities[i]
            } else {
                -outcome[i] / (1.0 - probabilities[i])
            }
        })
        .sum::<f64>()
        / n as f64;
    let mut p_value = 0.0;
    let allocations = 1_usize << n;
    for mask in 0..allocations {
        let mut probability = 1.0;
        let mut statistic = 0.0;
        for i in 0..n {
            let treated = (mask & (1_usize << i)) != 0;
            let pi = probabilities[i];
            probability *= if treated { pi } else { 1.0 - pi };
            statistic += if treated { outcome[i] / pi } else { -outcome[i] / (1.0 - pi) };
        }
        statistic /= n as f64;
        if statistic.abs() + 1e-12 >= observed.abs() {
            p_value += probability;
        }
    }
    Ok(BernoulliExactTest { observed, p_value: p_value.min(1.0), allocations })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn study(
        arms: usize,
        replicate: usize,
        n: usize,
    ) -> (Vec<f64>, Vec<usize>, Vec<Vec<f64>>, f64) {
        let mut outcomes = Vec::with_capacity(n);
        let mut assignments = Vec::with_capacity(n);
        let mut probabilities = Vec::with_capacity(n);
        let mut truth = 0.0;
        for i in 0..n {
            let x = i as f64;
            let baseline = 1.0 + 0.55 * (0.31 * x).sin();
            let effect = 2.0 + 0.25 * (0.23 * x).cos();
            truth += effect / n as f64;
            let row = if arms == 2 {
                let p = 0.2 + 0.6 * (i % 7) as f64 / 6.0;
                vec![1.0 - p, p]
            } else if arms == 3 {
                vec![0.3, 0.3, 0.4]
            } else {
                vec![1.0 / arms as f64; arms]
            };
            let draw = crate::splitmix::keyed_unit(replicate as u64, i as u64);
            let mut cumulative = 0.0;
            let action = row
                .iter()
                .position(|p| {
                    cumulative += *p;
                    draw < cumulative
                })
                .unwrap_or(arms - 1);
            outcomes.push(
                baseline
                    + if action == 1 {
                        effect
                    } else if action >= 2 {
                        1.1 + 0.4 * (action - 2) as f64
                    } else {
                        0.0
                    },
            );
            assignments.push(action);
            probabilities.push(row);
        }
        (outcomes, assignments, probabilities, truth)
    }

    #[test]
    fn independent_bernoulli_and_multi_arm_coverage() {
        const REPLICATES: usize = 2_000;
        for arms in [2, 3, 4, 5] {
            let mut covered = vec![0_usize; arms - 1];
            for rep in 0..REPLICATES {
                let (outcomes, assignments, probabilities, truth) = study(arms, rep, 400);
                for action in 1..arms {
                    let fit = independent_action_contrast(
                        &outcomes,
                        &assignments,
                        &probabilities,
                        0,
                        action,
                    )
                    .unwrap();
                    let [lower, upper] = fit.interval_95.expect("action is supported");
                    let target = if action == 1 { truth } else { 1.1 + 0.4 * (action - 2) as f64 };
                    covered[action - 1] += usize::from(lower <= target && target <= upper);
                }
            }
            for (index, count) in covered.into_iter().enumerate() {
                let rate = count as f64 / REPLICATES as f64;
                eprintln!(
                    "{arms}-arm action {} contrast: {count}/{REPLICATES} = {rate:.4}",
                    index + 1
                );
                assert!((0.93..=0.985).contains(&rate));
            }
        }
    }

    #[test]
    fn two_action_interval_is_withheld_by_arm_support_not_by_row_count() {
        // Sparse or low-probability actions withhold the interval and an out-of-range action
        // has no contrast.
        {
            let (outcomes, assignments, mut probabilities, _) = study(3, 2, 100);
            assert!(
                independent_action_contrast(&outcomes, &assignments, &probabilities, 0, 1)
                    .unwrap()
                    .interval_95
                    .is_none()
            );
            let (outcomes, assignments, _, _) = study(3, 2, 400);
            probabilities = vec![vec![0.89, 0.01, 0.10]; 400];
            assert!(
                independent_action_contrast(&outcomes, &assignments, &probabilities, 0, 1)
                    .unwrap()
                    .interval_95
                    .is_none()
            );
            assert!(
                independent_action_contrast(&outcomes, &assignments, &probabilities, 1, 1)
                    .is_none()
            );
        }
        // 300 balanced rows publish an interval; the same rows declared at 10% treated, or with
        // fewer than 30 realized treated rows, do not.
        {
            let (outcomes, assignments, probabilities, _) = constant_probability_study(300, 0.5, 3);
            let fit =
                independent_action_contrast(&outcomes, &assignments, &probabilities, 0, 1).unwrap();
            assert!(fit.interval_95.is_some());
            let low = vec![vec![0.9, 0.1]; 300];
            let fit = independent_action_contrast(&outcomes, &assignments, &low, 0, 1).unwrap();
            assert!(fit.interval_95.is_none());
            let mut sparse = assignments.clone();
            let mut kept = 0;
            for slot in sparse.iter_mut().filter(|slot| **slot == 1) {
                kept += 1;
                if kept > 25 {
                    *slot = 0;
                }
            }
            let fit =
                independent_action_contrast(&outcomes, &sparse, &probabilities, 0, 1).unwrap();
            assert_eq!(fit.action_support, 25);
            assert!(fit.interval_95.is_none());
            // The expected treated rows are 39 at 130 rows and probability 0.3, 40.2 at 134 rows,
            // whatever the allocation realized (here 45 treated rows in both).
            let at = |rows: usize| {
                let outcomes = (0..rows).map(|i| 1.0 + (0.31 * i as f64).sin()).collect::<Vec<_>>();
                let assignments = (0..rows).map(|i| usize::from(i < 45)).collect::<Vec<_>>();
                let probabilities = vec![vec![0.7, 0.3]; rows];
                independent_action_contrast(&outcomes, &assignments, &probabilities, 0, 1)
                    .unwrap()
                    .interval_95
            };
            assert!(at(130).is_none());
            assert!(at(134).is_some());
        }
    }

    #[test]
    fn cuped_residualization_is_invariant_to_covariate_units() {
        let x = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0];
        let y = [1.2, 0.3, 1.7, 2.4, 3.8, 3.1];
        let assignment = [false, true, false, true, false, true];
        let reference = cuped_ht_effect(&y, &x, &assignment, &[0.5]).unwrap();
        for factor in [1e-9, 1e9, -1e-9, -1e9, 1e307] {
            let scaled: Vec<_> = x.iter().map(|value| value * factor).collect();
            let fit = cuped_ht_effect(&y, &scaled, &assignment, &[0.5]).unwrap();
            assert!((fit.effect - reference.effect).abs() < 1e-12);
            assert!((fit.standard_error - reference.standard_error).abs() < 1e-12);
            assert!((fit.beta * factor - reference.beta).abs() < 1e-12);
        }
        let small = [-1.0, -0.5, 0.0, 0.0, 0.5, 1.0];
        let extreme: Vec<_> = small.iter().map(|value| value * 1e308).collect();
        let ordinary = cuped_ht_effect(&y, &small, &assignment, &[0.5]).unwrap();
        let wide = cuped_ht_effect(&y, &extreme, &assignment, &[0.5]).unwrap();
        assert!((ordinary.effect - wide.effect).abs() < 1e-12);
        assert!((ordinary.standard_error - wide.standard_error).abs() < 1e-12);
        assert!(cuped_ht_effect(&y, &[1.0; 6], &assignment, &[0.5]).is_err());
    }

    #[test]
    fn fixed_preassignment_cuped_score_covers_original_itt() {
        const REPLICATES: usize = 2_000;
        let coefficient = 1.25;
        for (n, probability_case) in [200_usize, 300, 400].into_iter().flat_map(|n| {
            ["low_boundary", "middle", "high_boundary", "heterogeneous"].map(|case| (n, case))
        }) {
            let (mut covered, mut published) = (0, 0);
            for rep in 0..REPLICATES {
                let mut adjusted = Vec::with_capacity(n);
                let mut assignment = Vec::with_capacity(n);
                let mut probabilities = Vec::with_capacity(n);
                let mut truth = 0.0;
                for i in 0..n {
                    let x = (0.19 * i as f64).sin();
                    let effect = 1.8 + 0.25 * (0.13 * i as f64).cos();
                    truth += effect / n as f64;
                    let p = match probability_case {
                        "low_boundary" => 0.2,
                        "middle" => 0.5,
                        "high_boundary" => 0.8,
                        _ => 0.2 + 0.6 * (i % 7) as f64 / 6.0,
                    };
                    let treated = crate::splitmix::keyed_unit(rep as u64, i as u64) < p;
                    let outcome = 2.0
                        + coefficient * x
                        + 0.4 * (0.29 * i as f64).sin()
                        + f64::from(treated) * effect;
                    adjusted.push(outcome - coefficient * x);
                    assignment.push(usize::from(treated));
                    probabilities.push(vec![1.0 - p, p]);
                }
                let fit = independent_action_contrast(&adjusted, &assignment, &probabilities, 0, 1)
                    .unwrap();
                // An allocation that realizes fewer than 30 rows in an arm publishes no interval.
                let Some([lower, upper]) = fit.interval_95 else { continue };
                published += 1;
                covered += usize::from(lower <= truth && truth <= upper);
            }
            assert!(published * 10 >= REPLICATES * 9, "n={n} {probability_case}: {published}");
            let rate = covered as f64 / published as f64;
            eprintln!(
                "fixed CUPED Bernoulli n={n} {probability_case} coverage: {covered}/{published} = {rate:.4}"
            );
            assert!((0.93..=0.985).contains(&rate));
        }
    }

    /// One independent two-action trial at a constant treatment probability: baseline and effect
    /// vary smoothly by row, so the target is the finite-population average effect.
    fn constant_probability_study(
        n: usize,
        probability: f64,
        replicate: usize,
    ) -> (Vec<f64>, Vec<usize>, Vec<Vec<f64>>, f64) {
        let mut outcomes = Vec::with_capacity(n);
        let mut assignments = Vec::with_capacity(n);
        let mut truth = 0.0;
        for i in 0..n {
            let x = i as f64;
            let effect = 2.0 + 0.25 * (0.23 * x).cos();
            truth += effect / n as f64;
            let treated = crate::splitmix::keyed_unit(replicate as u64, i as u64) < probability;
            outcomes.push(1.0 + 0.55 * (0.31 * x).sin() + if treated { effect } else { 0.0 });
            assignments.push(usize::from(treated));
        }
        (outcomes, assignments, vec![vec![1.0 - probability, probability]; n], truth)
    }

    #[test]
    fn independent_two_action_coverage_at_the_arm_support_boundary() {
        const REPLICATES: usize = 2_000;
        // From 80 rows at an even split (40 expected rows per arm) through the 2:1 allocation, the
        // probability boundaries at 200 rows (40 expected treated or control rows) and the 300-row
        // trials the earlier blanket 400-row rule refused.
        let cells = [
            (80, 0.5),
            (100, 0.5),
            (120, 1.0 / 3.0),
            (150, 0.5),
            (200, 0.2),
            (200, 0.8),
            (300, 0.2),
            (300, 1.0 / 3.0),
            (300, 0.5),
            (300, 0.8),
            (600, 0.2),
            (600, 0.5),
        ];
        for (n, probability) in cells {
            let (mut covered, mut published) = (0, 0);
            for rep in 0..REPLICATES {
                let (outcomes, assignments, probabilities, truth) =
                    constant_probability_study(n, probability, rep);
                let fit =
                    independent_action_contrast(&outcomes, &assignments, &probabilities, 0, 1)
                        .unwrap();
                // An allocation that realizes fewer than 30 rows in an arm publishes no interval;
                // coverage is scored over the allocations that do.
                let Some([lower, upper]) = fit.interval_95 else { continue };
                published += 1;
                covered += usize::from(lower <= truth && truth <= upper);
            }
            assert!(published * 10 >= REPLICATES * 8, "n={n} p={probability}: {published}");
            let rate = covered as f64 / published as f64;
            eprintln!(
                "two-action score n={n} p={probability:.3} known-truth coverage: {covered}/{published} = {rate:.4}"
            );
            assert!((0.93..=0.985).contains(&rate));
        }
    }

    fn standard_normal(u1: f64, u2: f64) -> f64 {
        let radius = (-2.0 * u1.max(1e-12).ln()).sqrt();
        radius * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// One randomized-encouragement study with known complier effect.
    ///
    /// Types are drawn under monotonicity: compliers take treatment iff
    /// encouraged, always-takers always, never-takers never (and no
    /// always-takers under one-sidedness). Outcomes satisfy exclusion — the
    /// encouragement enters only through receipt — so the Wald ratio targets
    /// the constant complier effect `tau_c`.
    fn complier_study(
        rep: usize,
        n: usize,
        complier_share: f64,
        always_taker_share: f64,
        tau_c: f64,
        one_sided: bool,
    ) -> (Vec<f64>, Vec<bool>, Vec<bool>, Vec<f64>) {
        let draw = |i: usize, stream_coordinate: u64| {
            crate::splitmix::keyed_unit_stream(rep as u64, i as u64, stream_coordinate)
        };
        let mut outcomes = Vec::with_capacity(n);
        let mut assignment = Vec::with_capacity(n);
        let mut received = Vec::with_capacity(n);
        let mut probabilities = Vec::with_capacity(n);
        for i in 0..n {
            let p = 0.3 + 0.3 * (i % 7) as f64 / 6.0;
            let assigned = draw(i, 1) < p;
            let type_draw = draw(i, 2);
            let is_complier = type_draw < complier_share;
            let is_always = !one_sided
                && type_draw >= complier_share
                && type_draw < complier_share + always_taker_share;
            let receipt = if is_always {
                true
            } else if is_complier {
                assigned
            } else {
                false
            };
            let base = 1.0 + 0.5 * (0.3 * i as f64).sin();
            let noise = standard_normal(draw(i, 3), draw(i, 4));
            let level = if is_always {
                0.7
            } else if is_complier {
                0.0
            } else {
                -0.3
            };
            let outcome =
                base + level + noise + if is_complier { tau_c * f64::from(receipt) } else { 0.0 };
            outcomes.push(outcome);
            assignment.push(assigned);
            received.push(receipt);
            probabilities.push(p);
        }
        (outcomes, assignment, received, probabilities)
    }

    #[test]
    fn complier_wald_influence_interval_covers_known_truth() {
        const REPLICATES: usize = 2_000;
        const N: usize = 1_200;
        let truth = 1.5;
        let mut covered = 0;
        for rep in 0..REPLICATES {
            let (outcomes, assignment, received, probabilities) =
                complier_study(rep, N, 0.5, 0.25, truth, false);
            let fit = complier_wald_effect(&outcomes, &assignment, &received, &probabilities)
                .expect("finite positive first stage under strong compliance");
            let [lower, upper] = fit.interval_95.expect("calibrated complier support");
            covered += usize::from(lower <= truth && truth <= upper);
        }
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("CACE Wald influence interval coverage: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
    }

    #[test]
    fn one_sided_treatment_on_treated_influence_interval_covers_known_truth() {
        const REPLICATES: usize = 2_000;
        const N: usize = 1_200;
        let truth = 1.5;
        let mut covered = 0;
        for rep in 0..REPLICATES {
            let (outcomes, assignment, received, probabilities) =
                complier_study(rep, N, 0.6, 0.0, truth, true);
            assert!(
                received.iter().zip(&assignment).all(|(got, assigned)| !*got || *assigned),
                "one-sided noncompliance: no control-arm receipt"
            );
            let fit = complier_wald_effect(&outcomes, &assignment, &received, &probabilities)
                .expect("finite positive first stage under one-sided encouragement");
            let [lower, upper] = fit.interval_95.expect("calibrated treatment-on-treated support");
            covered += usize::from(lower <= truth && truth <= upper);
        }
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!(
            "one-sided ToT Wald influence interval coverage: {covered}/{REPLICATES} = {rate:.4}"
        );
        assert!((0.93..=0.985).contains(&rate));
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "the fixed reference fixture preserves its exact values and bounded setup"
    )]
    fn complier_point_keeps_finite_positive_sub_epsilon_first_stage() {
        let p = [0.5, 0.5 - f64::EPSILON / 2.0, 0.5, 0.5];
        let result = complier_wald_effect(
            &[2.0, 2.0, 0.0, 0.0],
            &[true, false, true, false],
            &[true, true, false, false],
            &p,
        )
        .unwrap();
        assert!(result.first_stage > 0.0 && result.first_stage <= f64::EPSILON);
        assert_eq!(result.effect, 2.0);
        assert!(result.interval_95.is_none());
    }

    #[test]
    fn complier_effect_withholds_the_interval_without_support_or_with_a_near_zero_first_stage() {
        let n = 400;
        let near_zero_assignment = (0..n).map(|i| i % 2 == 0).collect::<Vec<_>>();
        // (case, outcomes, assignment, received, probabilities, first stage and variance stay
        // positive although the interval is withheld)
        let (support_outcomes, support_assignment, support_received, support_probabilities) =
            complier_study(7, 200, 0.5, 0.25, 1.5, false);
        let cases = [
            (
                "no arm support",
                support_outcomes,
                support_assignment,
                support_received,
                support_probabilities,
                false,
            ),
            (
                "a near-zero first stage",
                (0..n).map(|i| i as f64 / n as f64).collect::<Vec<_>>(),
                near_zero_assignment,
                (0..n)
                    .map(|i| if i % 2 == 0 { i / 2 < 101 } else { i / 2 < 100 })
                    .collect::<Vec<_>>(),
                vec![0.5; n],
                true,
            ),
        ];
        for (case, outcomes, assignment, received, probabilities, positive) in cases {
            let fit =
                complier_wald_effect(&outcomes, &assignment, &received, &probabilities).unwrap();
            assert!(fit.interval_95.is_none(), "{case}: the interval must be withheld");
            if positive {
                assert!(fit.first_stage > 0.0, "{case}: first stage");
                assert!(fit.variance > 0.0, "{case}: variance");
            }
        }
    }
}
