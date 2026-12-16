// SPDX-License-Identifier: MIT OR Apache-2.0
//! Kernel residualization and covariate scaling for sensitivity analysis.

use super::{
    ExecutionContext, MAX_NEIGHBORHOOD_WORK, MAX_NONPARAMETRIC_ROWS, RefutationProblem,
    ValidationError, neighborhood_loo_predict_pair, sample_sd,
};

/// Nadaraya–Watson leave-one-out prediction of two targets sharing one
/// covariate matrix (`n × dim`, row-major).
///
/// The kernel weight depends only on the covariates, so predicting `y1` and
/// `y2` in one pass halves the O(n²·dim) distance/`exp` work versus two calls;
/// per-target accumulation order is unchanged, so each output matches the
/// single-target form bit for bit.
///
/// Rows are independent, so the outer loop runs on `ctx`'s pool (results come back in row order,
/// each row summed in `j` order, so the output does not depend on the thread count). Distances are
/// squared Euclidean, which is exact for covariates already on a common scale (the caller
/// standardizes). In one dimension, adjacent sorted rows give the minimum distance. Otherwise
/// each worker reuses a distance buffer between rows. The weight shift `exp(−½ (d² − min d²) / h²)` keeps the
/// nearest observations at weight 1 even for a tiny bandwidth.
pub(super) fn nw_loo_predict_pair(
    y1: &[f64],
    y2: &[f64],
    cov_rowmajor: &[f64],
    dim: usize,
    bandwidth: f64,
    ctx: &ExecutionContext,
) -> Result<(Vec<f64>, Vec<f64>), ValidationError> {
    let n = y1.len();
    let h2 = bandwidth * bandwidth;
    let rows = if dim == 1 && n > 1 && cov_rowmajor.iter().all(|value| value.is_finite()) {
        #[allow(clippy::float_cmp, reason = "only exact ties have unit weights at every bandwidth")]
        if cov_rowmajor.iter().all(|&x| x == cov_rowmajor[0]) {
            // With no adjustment every weight is one. Resume each ordered
            // sum just before its omitted row, avoiding total-minus-self.
            let mut prefix = Vec::with_capacity(n);
            let mut sums = (0.0, 0.0);
            for (&a, &b) in y1.iter().zip(y2) {
                prefix.push(sums);
                sums.0 += a;
                sums.1 += b;
            }
            // The input row cap keeps this exact.
            #[allow(clippy::cast_precision_loss)]
            let den = (n - 1) as f64;
            let predictions = ctx.map_indexed(n, |i, inner| {
                if inner.cancellation.is_cancelled() {
                    return Err(ValidationError::Cancelled);
                }
                let (mut a, mut b) = prefix[i];
                for (&u, &v) in y1[i + 1..].iter().zip(&y2[i + 1..]) {
                    a += u;
                    b += v;
                }
                Ok((a / den, b / den))
            })?;
            return Ok(predictions.into_iter().unzip());
        }
        // In one dimension a closest observation is adjacent in sorted order. The
        // weight pass still visits every other row in the original order.
        let mut order: Vec<_> = (0..n).collect();
        order.sort_unstable_by(|&i, &j| cov_rowmajor[i].total_cmp(&cov_rowmajor[j]));
        let mut nearest = vec![f64::INFINITY; n];
        for pair in order.windows(2) {
            let [i, j] = [pair[0], pair[1]];
            let diff = cov_rowmajor[i] - cov_rowmajor[j];
            let distance = diff * diff;
            nearest[i] = nearest[i].min(distance);
            nearest[j] = nearest[j].min(distance);
        }
        if n >= 128
            && let Some(rows) =
                discrete_predictions(y1, y2, cov_rowmajor, &order, &nearest, h2, ctx)?
        {
            return Ok(rows.into_iter().unzip());
        }
        ctx.map_indexed(n, |i, inner| {
            if inner.cancellation.is_cancelled() {
                return Err(ValidationError::Cancelled);
            }
            let xi = cov_rowmajor[i];
            let distances = |j: usize| {
                let xj = cov_rowmajor[j];
                let diff = xi - xj;
                diff * diff
            };
            Ok(weighted_predictions(y1, y2, i, distances, nearest[i], h2))
        })?
    } else {
        ctx.map_indexed_with_scratch(
            n,
            || vec![0.0; n],
            |i, inner, dist2| {
                if inner.cancellation.is_cancelled() {
                    return Err(ValidationError::Cancelled);
                }
                let xi = &cov_rowmajor[i * dim..(i + 1) * dim];
                let mut nearest = f64::INFINITY;
                for (j, slot) in dist2.iter_mut().enumerate() {
                    if i == j {
                        continue;
                    }
                    let xj = &cov_rowmajor[j * dim..(j + 1) * dim];
                    let mut acc = 0.0;
                    for d in 0..dim {
                        let diff = xi[d] - xj[d];
                        acc += diff * diff;
                    }
                    *slot = acc;
                    nearest = nearest.min(acc);
                }
                Ok(weighted_predictions(y1, y2, i, |j| dist2[j], nearest, h2))
            },
        )?
    };
    Ok(rows.into_iter().unzip())
}

fn discrete_predictions(
    y1: &[f64],
    y2: &[f64],
    cov_rowmajor: &[f64],
    order: &[usize],
    nearest: &[f64],
    h2: f64,
    ctx: &ExecutionContext,
) -> Result<Option<Vec<(f64, f64)>>, ValidationError> {
    // A tied level shares both its location and nearest distance.
    // Bound the weight table to 8 KiB and require substantial reuse.
    let n = y1.len();
    let mut levels = Vec::new();
    let mut indices = vec![0; n];
    for &i in order {
        #[allow(clippy::float_cmp, reason = "only exact ties may share a weight table row")]
        if levels.last().is_none_or(|&j| cov_rowmajor[j] != cov_rowmajor[i]) {
            levels.push(i);
            if levels.len() > 32 {
                return Ok(None);
            }
        }
        indices[i] = levels.len() - 1;
    }

    let table: Vec<Vec<_>> = levels
        .iter()
        .map(|&i| {
            levels
                .iter()
                .map(|&j| {
                    let diff = cov_rowmajor[i] - cov_rowmajor[j];
                    if i == j { 1.0 } else { kernel_weight(diff * diff, nearest[i], h2) }
                })
                .collect()
        })
        .collect();
    let predictions = ctx.map_indexed(n, |i, inner| {
        if inner.cancellation.is_cancelled() {
            return Err(ValidationError::Cancelled);
        }
        let row = &table[indices[i]];
        let mut a = 0.0;
        let mut b = 0.0;
        let mut den = 0.0;
        for range in [0..i, i + 1..n] {
            for j in range {
                let w = row[indices[j]];
                a += w * y1[j];
                b += w * y2[j];
                den += w;
            }
        }
        Ok((a / den, b / den))
    })?;
    Ok(Some(predictions))
}

fn kernel_weight(d2: f64, nearest: f64, h2: f64) -> f64 {
    if d2.partial_cmp(&nearest) == Some(std::cmp::Ordering::Equal) {
        1.0
    } else {
        (-0.5 * (d2 - nearest) / h2).exp()
    }
}

fn weighted_predictions(
    y1: &[f64],
    y2: &[f64],
    i: usize,
    distance: impl Fn(usize) -> f64,
    nearest: f64,
    h2: f64,
) -> (f64, f64) {
    let mut num1 = 0.0;
    let mut num2 = 0.0;
    let mut den = 0.0;
    for range in [0..i, i + 1..y1.len()] {
        for j in range {
            let w = kernel_weight(distance(j), nearest, h2);
            num1 += w * y1[j];
            num2 += w * y2[j];
            den += w;
        }
    }
    (num1 / den, num2 / den)
}

/// Row-major covariate matrix over the complete-case rows of `mask` (adjustment ∪ {T, Y};
/// the caller computes that mask once and shares it with the residualization step), each
/// column divided by its sample SD (a constant column is left as is) so one isotropic
/// bandwidth means the same number of standard deviations in every direction.
pub(super) fn covariate_matrix(
    problem: &RefutationProblem<'_>,
    mask: &[bool],
) -> Result<(Vec<f64>, usize, usize), ValidationError> {
    let ids = problem.estimand.adjustment_set.to_vec();
    let n = mask.iter().filter(|&&k| k).count();
    if ids.is_empty() {
        return Ok((vec![1.0; n], n, 1));
    }
    let dim = ids.len();
    let mut cov = vec![0.0; n * dim];
    for (c, &z) in ids.iter().enumerate() {
        let col = problem.data.float64_masked(z, mask).map_err(ValidationError::from)?;
        for (r, &v) in col.iter().enumerate() {
            cov[r * dim + c] = v;
        }
    }
    standardize_columns(&mut cov, n, dim);
    Ok((cov, n, dim))
}

/// Divide each column of a row-major `n × dim` matrix by its sample SD (a constant or
/// non-finite-SD column is left unscaled).
pub(super) fn standardize_columns(cov: &mut [f64], n: usize, dim: usize) {
    for d in 0..dim {
        let column: Vec<f64> = (0..n).map(|r| cov[r * dim + d]).collect();
        let sd = sample_sd(&column);
        if sd.is_finite() && sd > 0.0 {
            for r in 0..n {
                cov[r * dim + d] /= sd;
            }
        }
    }
}

/// Which leave-one-out smoother residualizes treatment and outcome.
#[derive(Clone, Copy)]
pub(super) enum ResidualSmoother {
    /// Every other row enters the kernel sums (quadratic in the sample size) up to
    /// [`MAX_NONPARAMETRIC_ROWS`] complete cases; a larger sample runs the neighbourhood
    /// smoother over `neighbors_beyond` neighbours instead.
    ExactUpTo { neighbors_beyond: usize },
    /// Only the `neighbors` nearest other covariate rows enter them.
    Neighborhood { neighbors: usize },
}

/// Leave-one-out Nadaraya–Watson residuals of treatment and outcome on the adjustment
/// covariates, over the complete cases, with the complete-case row count and whether the
/// neighbourhood smoother ran in place of the exact one.
#[allow(
    clippy::type_complexity,
    reason = "residuals, row count and the route flag are returned together"
)]
pub(super) fn kernel_residuals(
    problem: &RefutationProblem<'_>,
    bandwidth: Option<f64>,
    ctx: &ExecutionContext,
    smoother: ResidualSmoother,
) -> Result<((Vec<f64>, Vec<f64>, usize), bool), ValidationError> {
    // Estimation complete cases (adjustment ∪ {T, Y} ∪ modifiers), shared by the
    // covariate matrix and the residualization pulls.
    let ids = problem.estimation_ids(true);
    let mask = problem.data.complete_case_mask(&ids).map_err(ValidationError::from)?;
    let (cov, n, dim) = covariate_matrix(problem, &mask)?;
    let t =
        problem.data.float64_masked(problem.treatment(), &mask).map_err(ValidationError::from)?;
    let y = problem.data.float64_masked(problem.outcome(), &mask).map_err(ValidationError::from)?;
    if t.len() != n || y.len() != n {
        return Err(ValidationError::data_msg("nonparametric sensitivity row mismatch"));
    }
    if n < 2 {
        return Err(ValidationError::data_msg(
            "nonparametric sensitivity requires at least 2 complete cases",
        ));
    }
    let routed =
        matches!(smoother, ResidualSmoother::ExactUpTo { .. }) && n > MAX_NONPARAMETRIC_ROWS;
    let smoother = match smoother {
        ResidualSmoother::ExactUpTo { neighbors_beyond } if routed => {
            ResidualSmoother::Neighborhood { neighbors: neighbors_beyond }
        }
        other => other,
    };
    // Covariates are standardized to unit SD, so Silverman's (1986) multivariate
    // normal-reference factor is the bandwidth. With no covariates every kernel distance
    // is zero and the width is immaterial.
    let h = bandwidth.unwrap_or_else(|| {
        antecedent_stats::silverman_normal_reference_factor(n, dim).unwrap_or(1.0)
    });
    if !h.is_finite() || h <= 0.0 {
        return Err(ValidationError::data_msg(
            "nonparametric sensitivity bandwidth must be finite and positive",
        ));
    }
    let (t_hat, y_hat) = match smoother {
        ResidualSmoother::ExactUpTo { .. } => nw_loo_predict_pair(&t, &y, &cov, dim, h, ctx)?,
        ResidualSmoother::Neighborhood { neighbors } => {
            // Neighbours beyond the other rows add nothing, so the work is bounded by them.
            if (n as u64).saturating_mul(neighbors.min(n) as u64) > MAX_NEIGHBORHOOD_WORK {
                return Err(ValidationError::NotApplicable {
                    message: "neighborhood sensitivity work (rows x neighbors) exceeds its \
                              budget; use fewer neighbors",
                });
            }
            neighborhood_loo_predict_pair(&t, &y, &cov, dim, h, neighbors, ctx)?
        }
    };
    let t_res: Vec<f64> = t.iter().zip(&t_hat).map(|(&a, &b)| a - b).collect();
    let y_res: Vec<f64> = y.iter().zip(&y_hat).map(|(&a, &b)| a - b).collect();
    Ok(((t_res, y_res, n), routed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_and_discrete_paths_preserve_order_with_singletons() {
        let ctx = ExecutionContext::production(31, 2);
        let y: Vec<_> = (0..137).map(|i| [1e20, 1.0, -1e20, -3.0][i % 4]).collect();
        let mut tied: Vec<_> = (0..137).map(|i| [-0.0, 0.0, 4.0][i % 3]).collect();
        tied[136] = -9.0;
        for x in [vec![1.0; y.len()], tied] {
            let padded: Vec<_> = x.iter().flat_map(|&v| [v, 0.0]).collect();
            for h in [0.3, 1e-100] {
                let (a, b) = nw_loo_predict_pair(&y, &x, &x, 1, h, &ctx).unwrap();
                let (u, v) = nw_loo_predict_pair(&y, &x, &padded, 2, h, &ctx).unwrap();
                assert!(
                    a.into_iter()
                        .chain(b)
                        .map(f64::to_bits)
                        .eq(u.into_iter().chain(v).map(f64::to_bits))
                );
            }
        }
    }

    #[test]
    fn one_covariate_matches_the_distance_buffer_with_ties_and_tiny_bandwidth() {
        let x = [-3.0, -0.0, 7.0, 0.0, 7.0, -2.0, 2.0, -7.0];
        let padded: Vec<_> = x.iter().flat_map(|&value| [value, 0.0]).collect();
        let outcomes = [3.0, -2.0, 5.0, 1.0, 8.0, -6.0, 9.0, 4.0];
        let ctx = ExecutionContext::production(31, 2);
        for bandwidth in [0.3, 1e-100] {
            let one = nw_loo_predict_pair(&outcomes, &x, &x, 1, bandwidth, &ctx).unwrap();
            let two = nw_loo_predict_pair(&outcomes, &x, &padded, 2, bandwidth, &ctx).unwrap();
            assert!(
                one.0
                    .iter()
                    .chain(&one.1)
                    .zip(two.0.iter().chain(&two.1))
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
