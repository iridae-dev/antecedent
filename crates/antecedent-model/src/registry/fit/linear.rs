//! Split out of the mechanism registry. Behavior is unchanged.

use std::sync::Arc;

use antecedent_stats::{DenseLinearAlgebra, FaerBackend, LeastSquaresWorkspace};

use super::super::cv::FitFrame;
use super::{data_rss, residual_sigma};
use crate::compile::MechanismSlot;
use crate::error::ModelError;

/// Ordinary least squares of a linear Gaussian mechanism.
pub(super) fn fit_linear_gaussian(
    frame: &FitFrame<'_>,
    y: &[f64],
    backend: FaerBackend,
    ls_ws: &mut LeastSquaresWorkspace,
    ridge: f64,
) -> Result<MechanismSlot, ModelError> {
    fit_linear_gaussian_weighted(frame, y, backend, ls_ws, ridge, None)
}

#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
/// Weighted least squares; `weights` of `None` is ordinary least squares.
pub(super) fn fit_linear_gaussian_weighted(
    frame: &FitFrame<'_>,
    y: &[f64],
    backend: FaerBackend,
    ls_ws: &mut LeastSquaresWorkspace,
    ridge: f64,
    weights: Option<&[f64]>,
) -> Result<MechanismSlot, ModelError> {
    let n = y.len();
    let p = frame.n_parents();
    let ncols = 1 + p;
    // One assembly of the (weighted, ridge-augmented) design: the data rows are written with
    // their square-root weights and the ridge pseudo-rows below them in the same buffer, so
    // neither a separate unweighted copy nor an augmented second copy exists.
    let extra = if ridge > 0.0 { p } else { 0 };
    let rows = n + extra;
    let mut x = vec![0.0; rows * ncols];
    let mut target = vec![0.0; rows];
    // The weighted intercept column already stores the square-root weights.
    let (constant, predictors) = x.split_at_mut(rows);
    let scale = &mut constant[..n];
    if let Some(weights) = weights {
        for (root, w) in scale.iter_mut().zip(&weights[..n]) {
            *root = w.sqrt();
        }
    } else {
        scale.fill(1.0);
    }
    for (pi, col) in frame.parents.iter().enumerate() {
        let base = pi * rows;
        for ((dst, &value), &weight) in
            predictors[base..base + n].iter_mut().zip(&col[..n]).zip(scale.iter())
        {
            *dst = value * weight;
        }
    }
    for ((dst, &value), &weight) in target.iter_mut().zip(y).zip(scale.iter()) {
        *dst = value * weight;
    }
    if ridge > 0.0 {
        // Ridge rows for the coefficients (not the intercept).
        let sqrt_r = ridge.sqrt();
        for j in 0..p {
            x[(1 + j) * rows + (n + j)] = sqrt_r;
        }
    }
    let (coefficients, rss) = if weights.is_some() && ridge == 0.0 {
        // Bootstrap refits read the coefficients and sigma only.
        backend.least_squares_coefficients_and_rss(&x, rows, ncols, &target)?
    } else {
        let fit = backend.least_squares(&x, rows, ncols, &target, ls_ws)?;
        (fit.coefficients, fit.rss)
    };
    let intercept = coefficients[0];
    let coeffs: Arc<[f64]> = Arc::from(coefficients[1..].to_vec());
    // σ from the data rows only: a ridge fit's `fit.rss` also sums the penalty
    // pseudo-rows (`λ Σ β²`), which would inflate σ with the prior.
    let rss = if ridge > 0.0 { data_rss(frame, y, intercept, &coeffs, weights) } else { rss };
    let sigma = residual_sigma(rss, n, ncols, y);
    Ok(MechanismSlot::LinearGaussian { intercept, coeffs, sigma })
}
