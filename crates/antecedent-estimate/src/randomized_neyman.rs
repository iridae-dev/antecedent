//! Design-based inference for complete randomization of independent clusters.
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Minimum independently randomized clusters in each arm for a normal interval.
pub(crate) const MIN_CLUSTERS_PER_ARM_FOR_INTERVAL: usize = 30;
use antecedent_stats::NORMAL_Q975 as NORMAL_95;

/// Minimum independently assigned units in each arm for a complete-design interval.
pub(crate) const MIN_UNITS_PER_ARM_FOR_INTERVAL: usize = 30;

/// A completely randomized intention-to-treat contrast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompleteItt {
    /// Difference between treated and control outcome means.
    pub effect: f64,
    /// Conservative Neyman variance, omitting the unobservable effect variance.
    pub variance_upper_bound: f64,
    /// Pointwise normal interval when both arms have adequate assigned units.
    pub interval_95: Option<[f64; 2]>,
}

/// Estimate a two-arm ITT under complete unit randomization.
///
/// Returns `None` when the arm means or variance cannot be estimated.
/// Sparse arms retain their point and variance without an interval.
#[must_use]
pub fn complete_unit_itt(treated: &[f64], control: &[f64]) -> Option<CompleteItt> {
    if treated.len() < 2
        || control.len() < 2
        || treated.iter().chain(control).any(|value| !value.is_finite())
    {
        return None;
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let variance = |values: &[f64]| {
        let average = mean(values);
        values.iter().map(|value| (value - average).powi(2)).sum::<f64>()
            / (values.len() - 1) as f64
    };
    let effect = mean(treated) - mean(control);
    let variance_upper_bound =
        variance(treated) / treated.len() as f64 + variance(control) / control.len() as f64;
    if !effect.is_finite() || !variance_upper_bound.is_finite() || variance_upper_bound < 0.0 {
        return None;
    }
    let interval_95 = (treated.len() >= MIN_UNITS_PER_ARM_FOR_INTERVAL
        && control.len() >= MIN_UNITS_PER_ARM_FOR_INTERVAL
        && variance_upper_bound > 0.0)
        .then(|| {
            let radius = NORMAL_95 * variance_upper_bound.sqrt();
            [effect - radius, effect + radius]
        });
    Some(CompleteItt { effect, variance_upper_bound, interval_95 })
}

/// A sampling-weighted two-arm intention-to-treat contrast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightedItt {
    /// Difference of the arms' Hajek means in the weighted population.
    pub effect: f64,
    /// Linearized variance of the contrast, treating the rows as independent draws.
    pub variance: f64,
    /// Rows with positive weight assigned to treatment.
    pub treated_units: usize,
    /// Rows with positive weight assigned to control.
    pub control_units: usize,
    /// Rows of weight zero, excluded from the contrast.
    pub zero_weight_rows: usize,
    /// Kish effective sample size of the weights of the rows used.
    pub effective_sample_size: f64,
}

/// Estimate a two-arm ITT in the population the sampling `weights` represent.
///
/// Each arm's mean is the Hajek (self-normalized) mean with row weight
/// `a_i = s_i / P(arm_i)`, the sampling weight over the known probability of the assigned arm
/// (`arm_probability`; for complete randomization it is constant within an arm and cancels).
/// The variance linearizes the two ratio estimators, `Var(m_a) = n_a/(n_a−1) · Σ a_i²(y_i −
/// m_a)² / (Σ a_i)²`, which for equal weights is Neyman's conservative `s_a²/n_a`: the
/// unobservable effect heterogeneity is omitted, so the variance is an upper bound. Rows of
/// weight zero are excluded and counted.
///
/// Returns `None` for non-finite inputs, a negative weight, or fewer than two positive-weight
/// rows in an arm.
#[must_use]
pub fn weighted_itt(
    outcomes: &[f64],
    treated: &[bool],
    arm_probability: &[f64],
    weights: &[f64],
) -> Option<WeightedItt> {
    let n = outcomes.len();
    if treated.len() != n
        || arm_probability.len() != n
        || weights.len() != n
        || outcomes.iter().any(|y| !y.is_finite())
        || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
        || arm_probability.iter().any(|p| !p.is_finite() || *p <= 0.0 || *p > 1.0)
    {
        return None;
    }
    let zero_weight_rows = weights.iter().filter(|w| **w == 0.0).count();
    let used: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    let arm_rows =
        |arm: bool| -> Vec<usize> { used.iter().copied().filter(|&i| treated[i] == arm).collect() };
    let (treated_rows, control_rows) = (arm_rows(true), arm_rows(false));
    if treated_rows.len() < 2 || control_rows.len() < 2 {
        return None;
    }
    let arm_mean_variance = |rows: &[usize]| -> (f64, f64) {
        let a: Vec<f64> = rows.iter().map(|&i| weights[i] / arm_probability[i]).collect();
        let mass: f64 = a.iter().sum();
        let mean = rows.iter().zip(&a).map(|(&i, ai)| ai * outcomes[i]).sum::<f64>() / mass;
        let count = rows.len() as f64;
        let spread: f64 =
            rows.iter().zip(&a).map(|(&i, ai)| (ai * (outcomes[i] - mean)).powi(2)).sum::<f64>();
        let mass_sq = mass * mass;
        let corrected = spread * count / (count - 1.0);
        if mean.is_finite() && corrected.is_finite() && mass_sq.is_finite() && mass_sq > 0.0 {
            (mean, corrected / mass_sq)
        } else {
            rescaled_arm_mean_variance(rows, &a, outcomes, arm_probability, weights)
        }
    };
    let (m1, v1) = arm_mean_variance(&treated_rows);
    let (m0, v0) = arm_mean_variance(&control_rows);
    let used_weights: Vec<f64> = used.iter().map(|&i| weights[i]).collect();
    let (effect, variance) = (m1 - m0, v1 + v0);
    (effect.is_finite() && variance.is_finite() && variance >= 0.0).then(|| WeightedItt {
        effect,
        variance,
        treated_units: treated_rows.len(),
        control_units: control_rows.len(),
        zero_weight_rows,
        effective_sample_size: antecedent_kernels::kish_ess(&used_weights),
    })
}

#[cold]
fn rescaled_arm_mean_variance(
    rows: &[usize],
    arm_weights: &[f64],
    outcomes: &[f64],
    arm_probability: &[f64],
    weights: &[f64],
) -> (f64, f64) {
    let max = arm_weights.iter().copied().fold(0.0_f64, f64::max);
    let scaled: Vec<_> = if max.is_finite() {
        arm_weights.iter().map(|w| w / max).collect()
    } else {
        // Division by a very small assignment probability can overflow even
        // before summing the arm. Normalize the ratios on the log scale first.
        let mut logs: Vec<_> =
            rows.iter().map(|&i| weights[i].ln() - arm_probability[i].ln()).collect();
        let max_log = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for weight in &mut logs {
            *weight = (*weight - max_log).exp();
        }
        logs
    };
    let mass: f64 = scaled.iter().sum();
    let outcomes: Vec<_> = rows.iter().map(|&i| outcomes[i]).collect();
    let mean = antecedent_kernels::scalar::weighted_mean(&outcomes, &scaled)
        .ok()
        .flatten()
        .unwrap_or(f64::NAN);
    let spread: f64 = outcomes
        .iter()
        .zip(scaled)
        .map(|(&y, w)| antecedent_kernels::scalar::weighted_deviation(w / mass, y, mean).powi(2))
        .sum();
    let n = rows.len() as f64;
    (mean, spread * (n / (n - 1.0)))
}

/// Minimum treated and control units within every block for a blocked interval.
pub(crate) const MIN_UNITS_PER_BLOCK_ARM_FOR_INTERVAL: usize = 15;

/// A blocked, completely randomized intention-to-treat contrast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockedItt {
    /// Block-size weighted difference in outcome means.
    pub effect: f64,
    /// Sum of block-size squared weights times conservative Neyman variances.
    pub variance_upper_bound: f64,
    /// Pointwise normal interval under adequately supported independent blocks.
    pub interval_95: Option<[f64; 2]>,
}

/// Estimate an ITT under separate complete randomization within fixed blocks.
///
/// Every block must contain two observed units in each arm to estimate its
/// Neyman variance. The interval additionally requires four blocks, at least
/// 15 units per block arm, and at least 60 units per arm overall.
#[must_use]
pub fn blocked_unit_itt(blocks: &[(&[f64], &[f64])]) -> Option<BlockedItt> {
    let rows = blocks.iter().map(|(treated, control)| treated.len() + control.len()).sum::<usize>();
    if rows == 0 || blocks.is_empty() {
        return None;
    }
    let mut effect = 0.0;
    let mut variance_upper_bound = 0.0;
    let mut treated_total = 0;
    let mut control_total = 0;
    let mut supported = blocks.len() >= 4;
    for (treated, control) in blocks {
        let fit = complete_unit_itt(treated, control)?;
        let weight = (treated.len() + control.len()) as f64 / rows as f64;
        effect += weight * fit.effect;
        variance_upper_bound += weight.powi(2) * fit.variance_upper_bound;
        treated_total += treated.len();
        control_total += control.len();
        supported &= treated.len() >= MIN_UNITS_PER_BLOCK_ARM_FOR_INTERVAL
            && control.len() >= MIN_UNITS_PER_BLOCK_ARM_FOR_INTERVAL;
    }
    supported &= treated_total >= 60 && control_total >= 60 && variance_upper_bound > 0.0;
    if !effect.is_finite() || !variance_upper_bound.is_finite() {
        return None;
    }
    let interval_95 = supported.then(|| {
        let radius = NORMAL_95 * variance_upper_bound.sqrt();
        [effect - radius, effect + radius]
    });
    Some(BlockedItt { effect, variance_upper_bound, interval_95 })
}

/// Minimum observed units in each factorial cell for pointwise intervals.
pub(crate) const MIN_UNITS_PER_FACTORIAL_CELL_FOR_INTERVAL: usize = 30;

/// Main effects and interaction from a fixed-cell 2×2 factorial trial.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factorial2x2 {
    /// Primary-factor main effect, averaging the two secondary-factor levels.
    pub primary: f64,
    /// Secondary-factor main effect, averaging the two primary-factor levels.
    pub secondary: f64,
    /// Difference in primary-factor effects between secondary-factor levels.
    pub interaction: f64,
    /// Conservative variance for either main effect.
    pub main_effect_variance_upper_bound: f64,
    /// Conservative variance for the interaction.
    pub interaction_variance_upper_bound: f64,
    /// Pointwise primary main-effect interval at adequately supported cells.
    pub primary_interval_95: Option<[f64; 2]>,
    /// Pointwise secondary main-effect interval at adequately supported cells.
    pub secondary_interval_95: Option<[f64; 2]>,
    /// Pointwise interaction interval at adequately supported cells.
    pub interaction_interval_95: Option<[f64; 2]>,
}

/// Estimate a fixed-cell 2×2 factorial trial from cells `[00, 10, 01, 11]`.
///
/// Each cell needs two finite observations to estimate its variance. The
/// intervals require at least 30 in every cell and positive variance. They
/// are pointwise; simultaneous familywise coverage is not claimed.
#[must_use]
pub fn factorial_2x2(cells: [&[f64]; 4]) -> Option<Factorial2x2> {
    if cells.iter().any(|cell| cell.len() < 2 || cell.iter().any(|value| !value.is_finite())) {
        return None;
    }
    let means = cells.map(|cell| cell.iter().sum::<f64>() / cell.len() as f64);
    let components = std::array::from_fn::<_, 4, _>(|i| {
        let mean = means[i];
        cells[i].iter().map(|value| (value - mean).powi(2)).sum::<f64>()
            / ((cells[i].len() - 1) * cells[i].len()) as f64
    });
    let primary = 0.5 * (means[1] - means[0] + means[3] - means[2]);
    let secondary = 0.5 * (means[2] - means[0] + means[3] - means[1]);
    let interaction = means[3] - means[2] - means[1] + means[0];
    let interaction_variance_upper_bound = components.iter().sum::<f64>();
    let main_effect_variance_upper_bound = interaction_variance_upper_bound / 4.0;
    if !primary.is_finite()
        || !secondary.is_finite()
        || !interaction.is_finite()
        || !interaction_variance_upper_bound.is_finite()
    {
        return None;
    }
    let supported =
        cells.iter().all(|cell| cell.len() >= MIN_UNITS_PER_FACTORIAL_CELL_FOR_INTERVAL)
            && interaction_variance_upper_bound > 0.0;
    let main_radius = NORMAL_95 * main_effect_variance_upper_bound.sqrt();
    let interaction_radius = NORMAL_95 * interaction_variance_upper_bound.sqrt();
    Some(Factorial2x2 {
        primary,
        secondary,
        interaction,
        main_effect_variance_upper_bound,
        interaction_variance_upper_bound,
        primary_interval_95: supported.then_some([primary - main_radius, primary + main_radius]),
        secondary_interval_95: supported
            .then_some([secondary - main_radius, secondary + main_radius]),
        interaction_interval_95: supported
            .then_some([interaction - interaction_radius, interaction + interaction_radius]),
    })
}

/// A cluster-randomized intention-to-treat contrast over outcome totals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterItt {
    /// Mean outcome contrast per outcome row.
    pub effect: f64,
    /// Neyman's conservative variance estimate, omitting the unobserved
    /// treatment-effect heterogeneity subtraction.
    pub variance_upper_bound: f64,
    /// Pointwise normal interval when both arms have adequate independent
    /// cluster support and the estimated variance is positive.
    pub interval_95: Option<[f64; 2]>,
}

/// Estimate an ITT from cluster outcome totals under complete randomization.
///
/// The caller must supply one total per independently assigned cluster and
/// the total number of observed outcome rows. Unequal cluster sizes are
/// allowed; the scaling targets the average effect per outcome row.
/// Returns `None` for an unestimable variance, nonfinite outcomes, or empty
/// arms. Sparse arms retain a point and variance but no interval.
#[must_use]
pub fn complete_cluster_itt(
    treated_totals: &[f64],
    control_totals: &[f64],
    outcome_rows: usize,
) -> Option<ClusterItt> {
    if treated_totals.len() < 2
        || control_totals.len() < 2
        || outcome_rows == 0
        || treated_totals.iter().chain(control_totals).any(|value| !value.is_finite())
    {
        return None;
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let variance = |values: &[f64]| {
        let average = mean(values);
        values.iter().map(|value| (value - average).powi(2)).sum::<f64>()
            / (values.len() - 1) as f64
    };
    let clusters = treated_totals.len() + control_totals.len();
    let scale = clusters as f64 / outcome_rows as f64;
    let effect = scale * (mean(treated_totals) - mean(control_totals));
    let variance_upper_bound = scale.powi(2)
        * (variance(treated_totals) / treated_totals.len() as f64
            + variance(control_totals) / control_totals.len() as f64);
    if !effect.is_finite() || !variance_upper_bound.is_finite() || variance_upper_bound < 0.0 {
        return None;
    }
    let interval_95 = (treated_totals.len() >= MIN_CLUSTERS_PER_ARM_FOR_INTERVAL
        && control_totals.len() >= MIN_CLUSTERS_PER_ARM_FOR_INTERVAL
        && variance_upper_bound > 0.0)
        .then(|| {
            let radius = NORMAL_95 * variance_upper_bound.sqrt();
            [effect - radius, effect + radius]
        });
    Some(ClusterItt { effect, variance_upper_bound, interval_95 })
}

/// Cluster-total CUPED: the slope fit on these clusters, and the Neyman contrast of the adjusted totals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EstimatedClusterCuped {
    /// Per-row contrast of the slope-adjusted cluster totals.
    pub effect: f64,
    /// Neyman variance of those adjusted totals. The slope is treated as fixed.
    pub variance_upper_bound: f64,
    /// Ordinary least-squares slope of the outcome totals on the prediction totals.
    pub theta: f64,
    /// Normal interval of [`Self::variance_upper_bound`] when both arms have at least
    /// [`MIN_CLUSTERS_PER_ARM_FOR_INTERVAL`] clusters.
    pub interval_95: Option<[f64; 2]>,
}

/// Ordinary least-squares slope of cluster outcome totals on cluster prediction totals.
///
/// Both series are centered at their unweighted cluster means, so the slope is the
/// with-intercept regression of the totals. Returns `None` when a total is non-finite
/// or the prediction totals do not vary.
#[must_use]
pub fn cluster_total_ols_slope(outcome_totals: &[f64], prediction_totals: &[f64]) -> Option<f64> {
    let n = outcome_totals.len();
    if n < 2
        || prediction_totals.len() != n
        || outcome_totals.iter().chain(prediction_totals).any(|value| !value.is_finite())
    {
        return None;
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / n as f64;
    let (y_mean, x_mean) = (mean(outcome_totals), mean(prediction_totals));
    let (covariance, prediction_variance) = outcome_totals.iter().zip(prediction_totals).fold(
        (0.0, 0.0),
        |(covariance, variance), (y, x)| {
            (covariance + (y - y_mean) * (x - x_mean), variance + (x - x_mean).powi(2))
        },
    );
    (prediction_variance > 0.0 && covariance.is_finite() && prediction_variance.is_finite())
        .then_some(covariance / prediction_variance)
}

/// Cluster totals after subtracting `theta` times the centered prediction total.
///
/// Centering keeps a constant prediction from moving the outcome scale. Returns `None`
/// when `theta` or a total is non-finite.
#[must_use]
pub fn cluster_totals_adjusted_by_slope(
    outcome_totals: &[f64],
    prediction_totals: &[f64],
    theta: f64,
) -> Option<Vec<f64>> {
    let n = outcome_totals.len();
    if n == 0
        || prediction_totals.len() != n
        || !theta.is_finite()
        || outcome_totals.iter().chain(prediction_totals).any(|value| !value.is_finite())
    {
        return None;
    }
    let prediction_mean = prediction_totals.iter().sum::<f64>() / n as f64;
    let adjusted = outcome_totals
        .iter()
        .zip(prediction_totals)
        .map(|(outcome, prediction)| outcome - theta * (prediction - prediction_mean))
        .collect::<Vec<_>>();
    adjusted.iter().all(|value| value.is_finite()).then_some(adjusted)
}

/// Estimate the per-row cluster ITT after a slope fit on the cluster totals.
///
/// `outcome_totals[c]` and `prediction_totals[c]` are sums over the rows of cluster `c`,
/// and `assigned[c]` is that cluster's arm. The slope is [`cluster_total_ols_slope`]; each
/// total is then [`cluster_totals_adjusted_by_slope`], and the contrast and variance are
/// [`complete_cluster_itt`] of those adjusted totals. The variance does not propagate the
/// estimation of the slope. A slope fixed outside the experiment is a different function:
/// this one is a function of the observed outcomes, so its expectation is not the
/// unadjusted per-row contrast.
#[must_use]
pub fn estimated_cluster_cuped_itt(
    outcome_totals: &[f64],
    prediction_totals: &[f64],
    assigned: &[bool],
    outcome_rows: usize,
) -> Option<EstimatedClusterCuped> {
    if assigned.len() != outcome_totals.len() {
        return None;
    }
    let theta = cluster_total_ols_slope(outcome_totals, prediction_totals)?;
    let adjusted = cluster_totals_adjusted_by_slope(outcome_totals, prediction_totals, theta)?;
    let treated = adjusted
        .iter()
        .zip(assigned)
        .filter_map(|(total, arm)| arm.then_some(*total))
        .collect::<Vec<_>>();
    let control = adjusted
        .iter()
        .zip(assigned)
        .filter_map(|(total, arm)| (!arm).then_some(*total))
        .collect::<Vec<_>>();
    let fit = complete_cluster_itt(&treated, &control, outcome_rows)?;
    Some(EstimatedClusterCuped {
        effect: fit.effect,
        variance_upper_bound: fit.variance_upper_bound,
        theta,
        interval_95: fit.interval_95,
    })
}

/// Block-weighted complete-randomization contrast with its Neyman variance.
///
/// Distinct from [`blocked_unit_itt`]: this reports the variance and the
/// smallest within-block arm probability, and it does not form an interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StratifiedNeymanEffect {
    /// Block-size weighted difference in means.
    pub effect: f64,
    /// Sum of squared block weights times conservative within-block variances.
    pub variance: f64,
    /// Smallest within-block `min(p, 1 - p)`.
    pub minimum_probability: f64,
    /// Number of distinct block labels.
    pub strata: usize,
}

/// Stratified difference in means under complete randomization within blocks.
///
/// Each block needs two treated and two control units. Block labels are
/// aggregated in lexicographic order.
pub fn stratified_neyman_effect(
    outcome: &[f64],
    assignment: &[bool],
    blocks: &[impl AsRef<str>],
) -> Result<StratifiedNeymanEffect, &'static str> {
    let n = outcome.len();
    if n == 0 || assignment.len() != n || blocks.len() != n {
        return Err("outcome, assignment, and block labels must have equal non-zero length");
    }
    if outcome.iter().any(|value| !value.is_finite()) {
        return Err("outcomes must be finite");
    }
    let mut labels = blocks.iter().map(AsRef::as_ref).collect::<Vec<_>>();
    labels.sort_unstable();
    labels.dedup();
    let mut effect = 0.0;
    let mut variance = 0.0;
    let mut minimum_probability: f64 = 1.0;
    for label in &labels {
        let rows = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, value)| (value.as_ref() == *label).then_some(i))
            .collect::<Vec<_>>();
        let treated = rows.iter().filter(|&&i| assignment[i]).copied().collect::<Vec<_>>();
        let control = rows.iter().filter(|&&i| !assignment[i]).copied().collect::<Vec<_>>();
        if treated.len() < 2 || control.len() < 2 {
            return Err(
                "each stratum needs at least two treated and two control units for variance estimation",
            );
        }
        let mean = |indices: &[usize]| {
            indices.iter().map(|&i| outcome[i]).sum::<f64>() / indices.len() as f64
        };
        let treated_mean = mean(&treated);
        let control_mean = mean(&control);
        let treated_var = treated.iter().map(|&i| (outcome[i] - treated_mean).powi(2)).sum::<f64>()
            / (treated.len() - 1) as f64;
        let control_var = control.iter().map(|&i| (outcome[i] - control_mean).powi(2)).sum::<f64>()
            / (control.len() - 1) as f64;
        let block_weight = rows.len() as f64 / n as f64;
        effect += block_weight * (treated_mean - control_mean);
        variance += block_weight.powi(2)
            * (treated_var / treated.len() as f64 + control_var / control.len() as f64);
        let p = treated.len() as f64 / rows.len() as f64;
        minimum_probability = minimum_probability.min(p.min(1.0 - p));
    }
    Ok(StratifiedNeymanEffect { effect, variance, minimum_probability, strata: labels.len() })
}

#[cfg(test)]
mod tests {
    #![cfg_attr(
        test,
        allow(
            clippy::cast_possible_truncation,
            reason = "PRNG fixtures reduce u64 to small indices"
        )
    )]
    use super::*;

    #[test]
    fn weighted_itt_recovers_the_same_variance_under_large_common_weight_scales() {
        let outcomes = [2.0, 2.25, 0.0, 0.25];
        let treated = [true, true, false, false];
        let expected = weighted_itt(&outcomes, &treated, &[0.5; 4], &[1.0; 4]).unwrap();
        assert_eq!(expected.variance.to_bits(), 0.03125_f64.to_bits());
        for (probability, weight) in [(0.5, 4e153), (0.5, 1e308), (1e-300, 1e100)] {
            assert_eq!(
                weighted_itt(&outcomes, &treated, &[probability; 4], &[weight; 4]),
                Some(expected)
            );
        }
    }

    fn allocation(size: usize, rep: usize) -> Vec<usize> {
        let mut state = rep as u64 + 0xD35A_7100_0000_0001;
        let mut order = (0..size).collect::<Vec<_>>();
        for i in (1..size).rev() {
            let j = (crate::splitmix::splitmix64(&mut state) % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        order
    }

    #[test]
    fn complete_unit_randomization_covers_known_itt_and_withholds_sparse_interval() {
        const UNITS: usize = 80;
        const REPLICATES: usize = 2_000;
        let control = (0..UNITS).map(|i| 1.0 + 0.7 * (i as f64 * 0.41).sin()).collect::<Vec<_>>();
        let treated = (0..UNITS)
            .map(|i| control[i] + 2.0 + 0.3 * (i as f64 * 0.29).cos())
            .collect::<Vec<_>>();
        let truth =
            treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / UNITS as f64;
        let mut covered = 0;
        for rep in 0..REPLICATES {
            let order = allocation(UNITS, rep);
            let treatment = order[..UNITS / 2].iter().map(|&i| treated[i]).collect::<Vec<_>>();
            let comparison = order[UNITS / 2..].iter().map(|&i| control[i]).collect::<Vec<_>>();
            let [lower, upper] = complete_unit_itt(&treatment, &comparison)
                .unwrap()
                .interval_95
                .expect("40 units per arm are supported");
            covered += usize::from(lower <= truth && truth <= upper);
        }
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("complete Neyman interval: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
        assert!(complete_unit_itt(&treated[..29], &control[..30]).unwrap().interval_95.is_none());
    }

    #[test]
    fn complete_interval_support_boundary_covers_known_itt() {
        const UNITS: usize = 60;
        const REPLICATES: usize = 2_000;
        let control = (0..UNITS).map(|i| 1.0 + 0.7 * (i as f64 * 0.41).sin()).collect::<Vec<_>>();
        let treated = (0..UNITS)
            .map(|i| control[i] + 2.0 + 0.3 * (i as f64 * 0.29).cos())
            .collect::<Vec<_>>();
        let truth =
            treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / UNITS as f64;
        let covered = (0..REPLICATES)
            .filter(|rep| {
                let order = allocation(UNITS, *rep);
                let treatment = order[..UNITS / 2].iter().map(|&i| treated[i]).collect::<Vec<_>>();
                let comparison = order[UNITS / 2..].iter().map(|&i| control[i]).collect::<Vec<_>>();
                let [lower, upper] =
                    complete_unit_itt(&treatment, &comparison).unwrap().interval_95.unwrap();
                lower <= truth && truth <= upper
            })
            .count();
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("complete Neyman boundary interval: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
    }

    #[test]
    fn blocked_randomization_covers_known_itt_and_withholds_sparse_blocks() {
        const BLOCKS: usize = 4;
        const UNITS_PER_BLOCK: usize = 30;
        const REPLICATES: usize = 2_000;
        let potential = (0..BLOCKS)
            .map(|block| {
                (0..UNITS_PER_BLOCK)
                    .map(|i| {
                        let baseline = block as f64 * 3.0 + 0.7 * (i as f64 * 0.41).sin();
                        (baseline, baseline + 2.0 + 0.25 * (i as f64 * 0.27).cos())
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let truth = potential.iter().flatten().map(|(y0, y1)| y1 - y0).sum::<f64>()
            / (BLOCKS * UNITS_PER_BLOCK) as f64;
        let mut covered = 0;
        for rep in 0..REPLICATES {
            let observed = (0..BLOCKS)
                .map(|block| {
                    let order = allocation(UNITS_PER_BLOCK, rep * BLOCKS + block);
                    let treated = order[..UNITS_PER_BLOCK / 2]
                        .iter()
                        .map(|&i| potential[block][i].1)
                        .collect::<Vec<_>>();
                    let control = order[UNITS_PER_BLOCK / 2..]
                        .iter()
                        .map(|&i| potential[block][i].0)
                        .collect::<Vec<_>>();
                    (treated, control)
                })
                .collect::<Vec<_>>();
            let refs = observed
                .iter()
                .map(|(treated, control)| (treated.as_slice(), control.as_slice()))
                .collect::<Vec<_>>();
            let [lower, upper] = blocked_unit_itt(&refs)
                .unwrap()
                .interval_95
                .expect("four blocks with 15 units per arm are supported");
            covered += usize::from(lower <= truth && truth <= upper);
        }
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("blocked Neyman interval: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
        let sparse = [(&[2.0, 4.0][..], &[1.0, 3.0][..]); BLOCKS];
        assert!(blocked_unit_itt(&sparse).unwrap().interval_95.is_none());
    }

    #[test]
    fn factorial_cell_randomization_covers_three_known_pointwise_effects() {
        const UNITS: usize = 120;
        const CELL_SIZE: usize = 30;
        const REPLICATES: usize = 2_000;
        let potential = (0..UNITS)
            .map(|i| {
                let x = i as f64;
                let baseline = 1.0 + 0.65 * (0.41 * x).sin();
                let primary = 2.0 + 0.2 * (0.23 * x).cos();
                let secondary = 1.0 + 0.15 * (0.19 * x).sin();
                let interaction = 0.5 + 0.1 * (0.31 * x).cos();
                [
                    baseline,
                    baseline + primary,
                    baseline + secondary,
                    baseline + primary + secondary + interaction,
                ]
            })
            .collect::<Vec<_>>();
        let average =
            |f: &dyn Fn(&[f64; 4]) -> f64| potential.iter().map(f).sum::<f64>() / UNITS as f64;
        let truths = [
            average(&|y| 0.5 * (y[1] - y[0] + y[3] - y[2])),
            average(&|y| 0.5 * (y[2] - y[0] + y[3] - y[1])),
            average(&|y| y[3] - y[2] - y[1] + y[0]),
        ];
        let mut covered = [0_usize; 3];
        for rep in 0..REPLICATES {
            let order = allocation(UNITS, rep);
            let cells = std::array::from_fn::<_, 4, _>(|cell| {
                order[cell * CELL_SIZE..(cell + 1) * CELL_SIZE]
                    .iter()
                    .map(|&i| potential[i][cell])
                    .collect::<Vec<_>>()
            });
            let fit = factorial_2x2(cells.each_ref().map(Vec::as_slice)).unwrap();
            let intervals = [
                fit.primary_interval_95.unwrap(),
                fit.secondary_interval_95.unwrap(),
                fit.interaction_interval_95.unwrap(),
            ];
            for k in 0..3 {
                covered[k] +=
                    usize::from(intervals[k][0] <= truths[k] && truths[k] <= intervals[k][1]);
            }
        }
        eprintln!("factorial pointwise intervals: {covered:?}/{REPLICATES}");
        for count in covered {
            let rate = count as f64 / REPLICATES as f64;
            assert!((0.93..=0.985).contains(&rate));
        }
        let sparse = std::array::from_fn::<_, 4, _>(|_| vec![0.0, 1.0]);
        assert!(
            factorial_2x2(sparse.each_ref().map(Vec::as_slice))
                .unwrap()
                .interaction_interval_95
                .is_none()
        );
    }

    #[test]
    fn sparse_cluster_arms_keep_variance_without_interval() {
        let fit = complete_cluster_itt(&[14.0, 4.0], &[4.0, 2.0], 6).unwrap();
        assert!((fit.effect - 4.0).abs() < 1e-12);
        assert!(fit.variance_upper_bound > 0.0);
        assert_eq!(fit.interval_95, None);
    }

    #[test]
    fn calibrated_support_requires_independent_clusters_in_each_arm() {
        let treated = (0..30).map(|i| 3.0 + f64::from(i) / 10.0).collect::<Vec<_>>();
        let control = (0..30).map(|i| 1.0 + f64::from(i) / 10.0).collect::<Vec<_>>();
        assert!(complete_cluster_itt(&treated, &control, 60).unwrap().interval_95.is_some());
        assert!(complete_cluster_itt(&treated[..29], &control, 59).unwrap().interval_95.is_none());
        assert!(complete_cluster_itt(&treated, &control, 0).is_none());
    }

    #[test]
    fn fixed_population_cluster_randomization_covers_known_itt() {
        // Eighty independent clusters, unequal sizes, heterogeneous baseline
        // outcomes and effects. Only the allocation changes across studies.
        const CLUSTERS: usize = 80;
        const REPLICATES: usize = 2_000;
        let sizes = (0..CLUSTERS).map(|i| 2 + i % 3).collect::<Vec<_>>();
        let rows = sizes.iter().sum::<usize>();
        let control = (0..CLUSTERS)
            .map(|i| sizes[i] as f64 * (1.0 + 0.6 * (i as f64 * 0.37).sin()))
            .collect::<Vec<_>>();
        let treated = (0..CLUSTERS)
            .map(|i| control[i] + sizes[i] as f64 * (2.0 + 0.25 * (i as f64 * 0.53).cos()))
            .collect::<Vec<_>>();
        let truth = treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / rows as f64;
        let mut covered = 0;
        for rep in 0..REPLICATES {
            let order = allocation(CLUSTERS, rep);
            let treatment = order[..CLUSTERS / 2].iter().map(|&i| treated[i]).collect::<Vec<_>>();
            let comparison = order[CLUSTERS / 2..].iter().map(|&i| control[i]).collect::<Vec<_>>();
            let fit = complete_cluster_itt(&treatment, &comparison, rows).unwrap();
            let [lower, upper] = fit.interval_95.expect("40 clusters per arm are supported");
            covered += usize::from(lower <= truth && truth <= upper);
        }
        // Binomial Monte Carlo uncertainty at nominal 95% is about 0.5 pp.
        // This gate allows finite-population conservatism without support
        // severe undercoverage.
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("cluster Neyman interval: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
    }

    #[test]
    fn cluster_interval_support_boundary_covers_known_itt() {
        const CLUSTERS: usize = 60;
        const REPLICATES: usize = 2_000;
        let sizes = (0..CLUSTERS).map(|i| 2 + i % 3).collect::<Vec<_>>();
        let rows = sizes.iter().sum::<usize>();
        let control = (0..CLUSTERS)
            .map(|i| sizes[i] as f64 * (1.0 + 0.6 * (i as f64 * 0.37).sin()))
            .collect::<Vec<_>>();
        let treated = (0..CLUSTERS)
            .map(|i| control[i] + sizes[i] as f64 * (2.0 + 0.25 * (i as f64 * 0.53).cos()))
            .collect::<Vec<_>>();
        let truth = treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / rows as f64;
        let covered = (0..REPLICATES)
            .filter(|rep| {
                let order = allocation(CLUSTERS, *rep);
                let treatment =
                    order[..CLUSTERS / 2].iter().map(|&i| treated[i]).collect::<Vec<_>>();
                let comparison =
                    order[CLUSTERS / 2..].iter().map(|&i| control[i]).collect::<Vec<_>>();
                let [lower, upper] = complete_cluster_itt(&treatment, &comparison, rows)
                    .unwrap()
                    .interval_95
                    .unwrap();
                lower <= truth && truth <= upper
            })
            .count();
        let rate = covered as f64 / REPLICATES as f64;
        eprintln!("cluster Neyman boundary interval: {covered}/{REPLICATES} = {rate:.4}");
        assert!((0.93..=0.985).contains(&rate));
    }
    /// A fixed population of 60 unequal clusters whose control totals follow a pre-assignment
    /// covariate. Returns (sizes, covariate totals, control totals, treated totals, ITT truth).
    fn covariate_cluster_population() -> (Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        const CLUSTERS: usize = 60;
        let sizes = (0..CLUSTERS).map(|i| 2 + i % 3).collect::<Vec<_>>();
        let rows = sizes.iter().sum::<usize>();
        let covariate = (0..CLUSTERS)
            .map(|i| sizes[i] as f64 * (1.0 + 0.8 * (i as f64 * 0.41).sin()))
            .collect::<Vec<_>>();
        let control = (0..CLUSTERS)
            .map(|i| 3.0 * covariate[i] + sizes[i] as f64 * 0.3 * (i as f64 * 0.77).cos())
            .collect::<Vec<_>>();
        let treated = (0..CLUSTERS)
            .map(|i| control[i] + sizes[i] as f64 * (2.0 + 0.25 * (i as f64 * 0.53).cos()))
            .collect::<Vec<_>>();
        let truth = treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / rows as f64;
        (sizes, covariate, control, treated, truth)
    }

    #[test]
    fn fixed_cuped_cluster_totals_cover_the_unadjusted_known_itt() {
        // The adjusted outcome Y - theta X has the same per-row ITT as Y because X is fixed
        // before assignment, for any theta chosen without these outcomes. The cluster stays
        // the unit of analysis: the adjustment is applied to cluster totals and the Neyman
        // bound runs over those totals. A good coefficient, no coefficient and a misspecified
        // one all keep the unadjusted truth; only the width differs.
        const REPLICATES: usize = 2_000;
        let (sizes, covariate, control, treated, truth) = covariate_cluster_population();
        let clusters = sizes.len();
        let rows = sizes.iter().sum::<usize>();
        let mut widths = Vec::new();
        for theta in [3.0, 0.0, -2.0] {
            let mut covered = 0;
            let mut width = 0.0;
            for rep in 0..REPLICATES {
                let order = allocation(clusters, rep);
                let adjust = |totals: &[f64], i: usize| totals[i] - theta * covariate[i];
                let treatment =
                    order[..clusters / 2].iter().map(|&i| adjust(&treated, i)).collect::<Vec<_>>();
                let comparison =
                    order[clusters / 2..].iter().map(|&i| adjust(&control, i)).collect::<Vec<_>>();
                let fit = complete_cluster_itt(&treatment, &comparison, rows).unwrap();
                let [lower, upper] = fit.interval_95.expect("30 clusters per arm are supported");
                covered += usize::from(lower <= truth && truth <= upper);
                width += upper - lower;
            }
            let rate = covered as f64 / REPLICATES as f64;
            eprintln!(
                "fixed CUPED cluster totals theta={theta}: coverage {covered}/{REPLICATES} = {rate:.4}, mean width {:.4}",
                width / REPLICATES as f64
            );
            assert!((0.93..=0.985).contains(&rate), "theta={theta} coverage {rate}");
            widths.push(width / REPLICATES as f64);
        }
        assert!(widths[0] < 0.5 * widths[1], "a good fixed coefficient must narrow the interval");
        assert!(widths[2] > widths[1], "a misspecified fixed coefficient widens it, never biases");
    }

    #[test]
    fn estimated_cluster_total_slope_is_not_the_fixed_coefficient_identity() {
        // Six clusters, three treated. The prediction is fixed before assignment. Unit
        // effects grow with the prediction, so the slope fit on the observed totals moves
        // with the assignment. A coefficient fixed outside the experiment keeps the
        // unadjusted per-row contrast; the estimated slope does not.
        let prediction = [0.0, 0.0, 1.0, 1.0, 5.0, 5.0];
        let control = [1.0, 1.2, 1.1, 0.9, 2.0, 2.4];
        let treated = [1.0, 1.2, 3.1, 2.9, 12.0, 12.4];
        let rows = prediction.len();
        let truth = treated.iter().zip(&control).map(|(y1, y0)| y1 - y0).sum::<f64>() / rows as f64;
        let mut estimated = 0.0;
        let mut fixed = 0.0;
        let mut assignments = 0usize;
        for mask in 0u32..64 {
            if mask.count_ones() != 3 {
                continue;
            }
            let assigned = (0..rows).map(|i| (mask >> i) & 1 == 1).collect::<Vec<_>>();
            let observed = (0..rows)
                .map(|i| if assigned[i] { treated[i] } else { control[i] })
                .collect::<Vec<_>>();
            let fit = estimated_cluster_cuped_itt(&observed, &prediction, &assigned, rows).unwrap();
            let theta = cluster_total_ols_slope(&observed, &prediction).unwrap();
            let adjusted = cluster_totals_adjusted_by_slope(&observed, &prediction, theta).unwrap();
            let treated_totals = adjusted
                .iter()
                .zip(&assigned)
                .filter_map(|(total, arm)| arm.then_some(*total))
                .collect::<Vec<_>>();
            let control_totals = adjusted
                .iter()
                .zip(&assigned)
                .filter_map(|(total, arm)| (!arm).then_some(*total))
                .collect::<Vec<_>>();
            let neyman = complete_cluster_itt(&treated_totals, &control_totals, rows).unwrap();
            assert!((fit.effect - neyman.effect).abs() < 1e-12);
            assert!((fit.variance_upper_bound - neyman.variance_upper_bound).abs() < 1e-12);
            assert!(fit.interval_95.is_none(), "three clusters per arm publish no interval");
            let locked = 2.0;
            let locked_treated = (0..rows)
                .filter(|&i| assigned[i])
                .map(|i| treated[i] - locked * prediction[i])
                .collect::<Vec<_>>();
            let locked_control = (0..rows)
                .filter(|&i| !assigned[i])
                .map(|i| control[i] - locked * prediction[i])
                .collect::<Vec<_>>();
            fixed += complete_cluster_itt(&locked_treated, &locked_control, rows).unwrap().effect;
            estimated += fit.effect;
            assignments += 1;
        }
        assert_eq!(assignments, 20);
        let estimated_mean = estimated / assignments as f64;
        let fixed_mean = fixed / assignments as f64;
        assert!(
            (fixed_mean - truth).abs() < 1e-12,
            "a coefficient fixed outside the experiment stays unbiased: {fixed_mean} vs {truth}"
        );
        assert!(
            (estimated_mean - truth).abs() > 1e-6,
            "a slope fit on these clusters is not the unadjusted contrast: {estimated_mean} vs {truth}"
        );
    }

    #[test]
    fn equal_weights_reproduce_the_neyman_variance_bound() {
        let treated = [3.0, 5.0, 4.0, 8.0, 6.0];
        let control = [1.0, 2.0, 2.5, 4.0];
        let outcomes: Vec<f64> = treated.iter().chain(&control).copied().collect();
        let arms: Vec<bool> = (0..outcomes.len()).map(|i| i < treated.len()).collect();
        let neyman = complete_unit_itt(&treated, &control).unwrap();
        let weighted =
            weighted_itt(&outcomes, &arms, &vec![0.5; outcomes.len()], &[7.0; 9]).unwrap();
        assert!((weighted.effect - neyman.effect).abs() < 1e-12);
        assert!((weighted.variance - neyman.variance_upper_bound).abs() < 1e-12);
        assert_eq!((weighted.treated_units, weighted.control_units), (5, 4));
    }

    #[test]
    fn weights_move_the_arm_means_and_zero_weight_rows_are_excluded_and_counted() {
        let outcomes = [1.0, 3.0, 9.0, 2.0, 4.0, 100.0];
        let arms = [true, true, true, false, false, false];
        let probability = [0.5; 6];
        let weights = [1.0, 1.0, 2.0, 1.0, 3.0, 0.0];
        let fit = weighted_itt(&outcomes, &arms, &probability, &weights).unwrap();
        // Hajek means: (1 + 3 + 18) / 4 and (2 + 12) / 4.
        assert!((fit.effect - (22.0 / 4.0 - 14.0 / 4.0)).abs() < 1e-12);
        assert_eq!(fit.zero_weight_rows, 1);
        assert_eq!((fit.treated_units, fit.control_units), (3, 2));
        let kept =
            weighted_itt(&outcomes[..5], &arms[..5], &probability[..5], &weights[..5]).unwrap();
        assert!(
            (kept.effect - fit.effect).abs() < 1e-15
                && (kept.variance - fit.variance).abs() < 1e-15
        );
        assert!(
            weighted_itt(&outcomes, &arms, &probability, &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]).is_none()
        );
    }

    #[test]
    fn weights_rescale_without_changing_the_contrast() {
        let outcomes = [1.0, 3.0, 9.0, 2.0, 4.0, 7.0, 5.0];
        let arms = [true, true, true, false, false, false, false];
        let p = [0.4, 0.5, 0.45, 0.6, 0.55, 0.5, 0.6];
        let w = [1.0, 2.0, 0.5, 3.0, 1.0, 1.5, 2.0];
        let base = weighted_itt(&outcomes, &arms, &p, &w).unwrap();
        let scaled: Vec<f64> = w.iter().map(|v| v * 1.0e4).collect();
        let big = weighted_itt(&outcomes, &arms, &p, &scaled).unwrap();
        assert!((base.effect - big.effect).abs() < 1e-12);
        assert!((base.variance - big.variance).abs() < 1e-12);
        assert!((base.effective_sample_size - big.effective_sample_size).abs() < 1e-9);
    }
}
