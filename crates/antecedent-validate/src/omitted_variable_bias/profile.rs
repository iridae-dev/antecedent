//! Grouped omitted-variable benchmarks and a two-dimensional partial-R² contour.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::student_t_ppf;

use super::{LinearAdjustmentSummary, benchmark_bound, linear_adjustment_fit_for_groups};
use crate::ValidationError;

const MAX_POINTS: usize = 262_144;

/// An adjusted linear coefficient at a hypothetical pair of partial R² values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OvbPoint {
    /// Partial R² with treatment after adjustment.
    pub r2dz: f64,
    /// Partial R² with outcome after adjusting for treatment and covariates.
    pub r2yz: f64,
    /// Coefficient moved towards zero and possibly across it.
    pub adjusted_estimate: f64,
    /// Classical standard error after adding one hidden-confounder direction.
    pub adjusted_standard_error: f64,
    /// Adjusted t statistic for the zero null. Absent at a degenerate or nonfinite ratio.
    pub adjusted_t: Option<f64>,
    /// Lower endpoint of the conditional two-sided t interval.
    pub lower: f64,
    /// Upper endpoint of the conditional two-sided t interval.
    pub upper: f64,
}

/// Pointwise adjusted effects over a rectangular grid of hypothetical confounding strengths.
#[derive(Clone, Debug, PartialEq)]
pub struct OvbContour {
    /// Declared size of the conditional two-sided intervals.
    pub alpha: f64,
    /// Treatment partial-R² grid, in ascending order.
    pub treatment_grid: Vec<f64>,
    /// Outcome partial-R² grid, in ascending order.
    pub outcome_grid: Vec<f64>,
    /// Flattened treatment-major grid, with the outcome index changing fastest.
    pub points: Vec<OvbPoint>,
}

/// A grouped observed-covariate benchmark evaluated at one pair of multipliers.
#[derive(Clone, Debug, PartialEq)]
pub struct OvbBenchmark {
    /// Caller-supplied group name.
    pub name: String,
    /// Joint observed group partial R² in the treatment regression.
    pub observed_treatment_r2: f64,
    /// Joint observed group partial R² in the outcome regression.
    pub observed_outcome_r2: f64,
    /// Treatment strength multiplier.
    pub kd: f64,
    /// Outcome strength multiplier.
    pub ky: f64,
    /// Adjustment at the confounding boundary implied by the multipliers.
    pub point: OvbPoint,
}

/// Declaration for an unweighted OLS sensitivity profile.
#[derive(Clone, Copy, Debug)]
pub struct OvbProfileSpec<'a, Column = usize> {
    /// Named benchmark groups, with zero-based indices into the covariate columns.
    pub groups: &'a [(&'a str, &'a [Column])],
    /// Pairs of positive treatment and outcome strength multipliers.
    pub multipliers: &'a [(f64, f64)],
    /// Treatment partial-R² grid in [0, 1).
    pub treatment_grid: &'a [f64],
    /// Outcome partial-R² grid in [0, 1].
    pub outcome_grid: &'a [f64],
    /// Two-sided conditional interval size.
    pub alpha: f64,
}

/// Unweighted OLS fit, its grouped benchmarks, and the contour through that coefficient.
#[derive(Clone, Debug, PartialEq)]
pub struct OvbProfile {
    /// Treatment coefficient of the sensitivity model and its classical standard error.
    pub summary: LinearAdjustmentSummary,
    /// In requested group order and, within each group, requested multiplier order.
    pub benchmarks: Vec<OvbBenchmark>,
    /// Conditional adjustments over the declared grids.
    pub contour: OvbContour,
}

fn not_applicable(message: &'static str) -> ValidationError {
    ValidationError::NotApplicable { message }
}

fn critical_value(summary: &LinearAdjustmentSummary, alpha: f64) -> Result<f64, ValidationError> {
    summary.validate()?;
    if !(0.0 < alpha && alpha < 1.0) {
        return Err(not_applicable("alpha must lie in (0, 1)"));
    }
    let value = student_t_ppf(1.0 - alpha / 2.0, summary.dof - 1.0);
    if !value.is_finite() {
        return Err(not_applicable("omitted-variable-bias critical value is not finite"));
    }
    Ok(value)
}

fn point(
    summary: &LinearAdjustmentSummary,
    critical: f64,
    r2dz: f64,
    r2yz: f64,
) -> Result<OvbPoint, ValidationError> {
    let adjusted_estimate = summary.adjusted_estimate(r2dz, r2yz);
    let adjusted_standard_error = summary.adjusted_standard_error(r2dz, r2yz);
    let half_width = critical * adjusted_standard_error;
    let lower = adjusted_estimate - half_width;
    let upper = adjusted_estimate + half_width;
    if !(lower.is_finite() && upper.is_finite()) {
        return Err(not_applicable("the adjusted estimate or confidence limits are not finite"));
    }
    let t = adjusted_estimate / adjusted_standard_error;
    Ok(OvbPoint {
        r2dz,
        r2yz,
        adjusted_estimate,
        adjusted_standard_error,
        adjusted_t: t.is_finite().then_some(t),
        lower,
        upper,
    })
}

fn check_grid(treatment_grid: &[f64], outcome_grid: &[f64]) -> Result<usize, ValidationError> {
    let count = treatment_grid.len().saturating_mul(outcome_grid.len());
    if !(1..=MAX_POINTS).contains(&count) {
        return Err(not_applicable(
            "the two axes must define a nonempty grid of at most 262144 points",
        ));
    }
    if !treatment_grid.iter().all(|v| (0.0..1.0).contains(v))
        || !outcome_grid.iter().all(|v| (0.0..=1.0).contains(v))
        || treatment_grid.windows(2).any(|p| p[0] >= p[1])
        || outcome_grid.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(not_applicable(
            "partial R2 grids must be strictly increasing, in [0, 1) for treatment and [0, 1] for outcome",
        ));
    }
    Ok(count)
}

/// Compute a two-dimensional omitted-variable-bias contour through a classical OLS summary.
///
/// Each interval is conditional on the specified confounder strengths and uses residual degrees
/// of freedom minus one. The rows do not constitute a simultaneous confidence band.
///
/// # Errors
///
/// Invalid summary, alpha or grid, or nonfinite adjusted results.
pub fn ovb_contour(
    summary: &LinearAdjustmentSummary,
    treatment_grid: &[f64],
    outcome_grid: &[f64],
    alpha: f64,
) -> Result<OvbContour, ValidationError> {
    let count = check_grid(treatment_grid, outcome_grid)?;
    let critical = critical_value(summary, alpha)?;
    contour(summary, treatment_grid, outcome_grid, alpha, critical, count)
}

fn contour(
    summary: &LinearAdjustmentSummary,
    treatment_grid: &[f64],
    outcome_grid: &[f64],
    alpha: f64,
    critical: f64,
    count: usize,
) -> Result<OvbContour, ValidationError> {
    let mut points = Vec::with_capacity(count);
    for &r2dz in treatment_grid {
        for &r2yz in outcome_grid {
            points.push(point(summary, critical, r2dz, r2yz)?);
        }
    }
    Ok(OvbContour {
        alpha,
        treatment_grid: treatment_grid.to_vec(),
        outcome_grid: outcome_grid.to_vec(),
        points,
    })
}

/// Fit unweighted OLS on complete numeric data and calibrate confounders against covariate groups.
///
/// Each group is dropped jointly from the full models for treatment and outcome. This produces the
/// two observed partial R²s from nested regression RSS on the same rows. The formal benchmark bound
/// maps these strengths to a hypothetical confounder at each positive multiplier pair.
///
/// # Errors
///
/// Invalid group definitions or multipliers, invalid regression conditions or observations,
/// invalid contour arguments, or impossible or nonfinite benchmark bounds.
pub fn ovb_profile_from_data(
    outcome: &[f64],
    treatment: &[f64],
    covariates: &[Vec<f64>],
    spec: OvbProfileSpec<'_>,
) -> Result<OvbProfile, ValidationError> {
    let count = check_grid(spec.treatment_grid, spec.outcome_grid)?;
    let benchmark_count = spec.groups.len().saturating_mul(spec.multipliers.len());
    if benchmark_count > MAX_POINTS || (!spec.groups.is_empty() && spec.multipliers.is_empty()) {
        return Err(not_applicable(
            "benchmark groups need multipliers and may define at most 262144 rows",
        ));
    }
    if spec
        .multipliers
        .iter()
        .any(|&(kd, ky)| !(kd.is_finite() && ky.is_finite() && kd > 0.0 && ky > 0.0))
    {
        return Err(not_applicable("benchmark multipliers must be finite and positive"));
    }
    let mut names = std::collections::BTreeSet::new();
    for &(name, columns) in spec.groups {
        let members: std::collections::BTreeSet<_> = columns.iter().copied().collect();
        if name.trim().is_empty()
            || !names.insert(name)
            || members.is_empty()
            || members.len() != columns.len()
            || members.last().is_some_and(|&idx| idx >= covariates.len())
        {
            return Err(not_applicable(
                "benchmark groups need unique names and distinct valid covariate column indices",
            ));
        }
    }
    let groups: Vec<_> = spec.groups.iter().map(|&(_, columns)| columns).collect();
    let fit = linear_adjustment_fit_for_groups(outcome, treatment, covariates, &groups, false)?;
    let summary = fit.summary;
    let critical = critical_value(&summary, spec.alpha)?;
    let mut benchmarks = Vec::with_capacity(benchmark_count);
    for ((&(name, _), &observed_treatment_r2), &observed_outcome_r2) in
        spec.groups.iter().zip(&fit.r2_treatment).zip(&fit.r2_outcome)
    {
        for &(kd, ky) in spec.multipliers {
            let bound = benchmark_bound(observed_treatment_r2, observed_outcome_r2, kd, ky)?;
            benchmarks.push(OvbBenchmark {
                name: name.to_owned(),
                observed_treatment_r2,
                observed_outcome_r2,
                kd,
                ky,
                point: point(&summary, critical, bound.r2dz, bound.r2yz)?,
            });
        }
    }
    let contour =
        contour(&summary, spec.treatment_grid, spec.outcome_grid, spec.alpha, critical, count)?;
    Ok(OvbProfile { summary, benchmarks, contour })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darfur_scenario_and_extreme_boundary() {
        let darfur = LinearAdjustmentSummary::new(0.097_315_82, 0.023_256_54, 783.0).unwrap();
        let result = ovb_contour(&darfur, &[0.0, 0.0092], &[0.1246, 1.0], 0.05).unwrap();
        let scenario = result.points[2];
        assert!((scenario.adjusted_estimate - 0.0752).abs() < 5e-5);
        assert!((scenario.adjusted_standard_error - 0.0219).abs() < 5e-5);
        assert!(scenario.lower > 0.0);
        assert_eq!(result.points[3].adjusted_t, None);
        assert_eq!(result.points[3].lower.to_bits(), result.points[3].upper.to_bits());
    }

    #[test]
    fn grouped_benchmarks_use_nested_rss_and_multiple_multipliers() {
        // Four orthogonal Hadamard columns. Var(D) = 21 and Var(D | X1,X2) = 16.
        // Given D, the X contribution to Y has variance 5 - 16/21; Var(Y | D,X) = 1.
        let x1 = vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let x2 = vec![1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        let u = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
        let noise = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0];
        let treatment: Vec<_> = (0..8).map(|i| x1[i] + 2.0 * x2[i] + 4.0 * u[i]).collect();
        let outcome: Vec<_> =
            (0..8).map(|i| 3.0 * treatment[i] + 2.0 * x1[i] + x2[i] + noise[i]).collect();
        let spec = OvbProfileSpec {
            groups: &[("block", &[0, 1])],
            multipliers: &[(0.05, 0.05), (0.1, 0.1)],
            treatment_grid: &[0.0],
            outcome_grid: &[0.0],
            alpha: 0.05,
        };
        let result =
            ovb_profile_from_data(&outcome, &treatment, &[x1.clone(), x2.clone()], spec).unwrap();
        assert!((result.summary.estimate - 3.0).abs() < 1e-13);
        assert!((result.summary.standard_error - 0.125).abs() < 1e-13);
        assert_eq!(result.benchmarks.len(), 2);
        let first = &result.benchmarks[0];
        assert_eq!(first.name, "block");
        assert!((first.observed_treatment_r2 - 5.0 / 21.0).abs() < 1e-13);
        assert!((first.observed_outcome_r2 - 89.0 / 110.0).abs() < 1e-13);
        assert!(first.point.r2dz < result.benchmarks[1].point.r2dz);

        let zero = ovb_profile_from_data(&noise, &treatment, &[x1, x2], spec).unwrap();
        assert!(zero.summary.estimate.abs() < 1e-13);
        assert!(zero.summary.standard_error > 0.0);
    }
}
