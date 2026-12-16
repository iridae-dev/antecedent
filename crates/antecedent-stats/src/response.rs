//! Numerical kernels for continuous causal-response estimation.
//!
//! These routines deliberately contain no causal semantics.  They provide the
//! local-polynomial and Gaussian-density calculations used by response estimators.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::StatsError;

/// Result of a Gaussian-kernel local quadratic regression at one coordinate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalPolynomialPoint {
    /// Fitted level.
    pub value: f64,
    /// First derivative with respect to the coordinate.
    pub first_derivative: f64,
    /// Second derivative with respect to the coordinate.
    pub second_derivative: f64,
    /// Pointwise standard error for the fitted level.
    pub standard_error: f64,
    /// Pointwise plug-in standard error for the first derivative.
    pub first_derivative_standard_error: f64,
    /// Pointwise plug-in standard error for the second derivative.
    pub second_derivative_standard_error: f64,
    /// Kish effective sample size of the local kernel weights.
    pub local_ess: f64,
    /// Sum of unnormalized kernel weights.
    pub weight_sum: f64,
}

/// Local-polynomial fit together with observation-level linearized influences.
///
/// The influences are for the fitted level (the intercept in the centered local
/// polynomial). Their sum is zero up to numerical precision. They are suitable
/// for a fixed-grid multiplier bootstrap conditional on the supplied response.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalPolynomialInfluence {
    /// Local-polynomial point estimate and diagnostics.
    pub point: LocalPolynomialPoint,
    /// Observation-level linearized residual contributions.
    pub influences: Vec<f64>,
    /// Observation-level linearized contributions of the first derivative: the same
    /// weighted-estimating-equation influences as [`Self::influences`] for the slope
    /// coordinate. Their sum is zero up to numerical precision.
    pub first_derivative_influences: Vec<f64>,
    /// Satterthwaite degrees of freedom of the leverage-corrected level
    /// variance quadratic form; absent for the original raw-residual helper.
    pub variance_degrees_of_freedom: Option<f64>,
    /// Heteroskedasticity-robust standard error from the linearized contributions.
    pub robust_standard_error: f64,
    /// Heteroskedasticity-robust standard error for the first derivative.
    pub robust_first_derivative_standard_error: f64,
    /// Heteroskedasticity-robust standard error for the second derivative.
    pub robust_second_derivative_standard_error: f64,
    /// Heteroskedasticity-robust joint covariance of the local-quadratic
    /// coordinates `(m, m', m'')` (the level, first derivative, and second
    /// derivative), row/column ordered `[level, first, second]`.
    ///
    /// Formed as `Σ_i ψ_i ψ_iᵀ` from the per-observation linearized influence
    /// vectors `ψ_i = (ψ_level, ψ_slope, ψ_curv)_i`, so its diagonal reproduces
    /// `robust_standard_error²`, `robust_first_derivative_standard_error²`, and
    /// `robust_second_derivative_standard_error²`. The off-diagonals are the
    /// coordinate cross-covariances a delta-method transform of the coordinates
    /// needs (e.g. an elasticity `η = at·m'/m`), which the diagonal SEs discard.
    pub coefficient_covariance: [[f64; 3]; 3],
}

/// Scratch for a local-quadratic fit. Reuse across a treatment grid so kernel
/// rows are not reallocated at every evaluation point.
#[derive(Clone, Debug, Default)]
pub struct LocalQuadraticWorkspace {
    weights: Vec<(f64, [f64; 3], f64)>,
}

/// Silverman's (1986, eq. 4.14) multivariate normal-reference factor
/// `(4 / ((d + 2) n))^(1/(d+4))`.
///
/// The rule-of-thumb bandwidth for coordinate `j` of a `d`-dimensional sample of
/// `n` rows is `h_j = σ_j · factor`; for covariates standardized to unit SD the
/// factor is the bandwidth. This is the one shared rule: the univariate
/// [`silverman_bandwidth`] is its `d = 1` case.
///
/// # Errors
///
/// `n == 0` or `dim == 0`.
pub fn silverman_normal_reference_factor(n: usize, dim: usize) -> Result<f64, StatsError> {
    if n == 0 || dim == 0 {
        return Err(StatsError::Shape {
            message: "normal-reference bandwidth requires n >= 1 and dim >= 1",
        });
    }
    let d = dim as f64;
    Ok((4.0 / ((d + 2.0) * n as f64)).powf(1.0 / (d + 4.0)))
}

/// Silverman's normal-reference bandwidth `σ · (4 / (3n))^(1/5)` (the `d = 1` case of
/// [`silverman_normal_reference_factor`]), with a range-based lower bound.
///
/// # Errors
///
/// Fewer than two finite observations or a degenerate sample.
pub fn silverman_bandwidth(x: &[f64]) -> Result<f64, StatsError> {
    if x.len() < 2 || x.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::Shape { message: "bandwidth requires finite x with n >= 2" });
    }
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let variance = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let (minimum, maximum) =
        x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let range = maximum - minimum;
    if variance <= 0.0 || range <= 0.0 {
        return Err(StatsError::Shape { message: "bandwidth requires non-degenerate x" });
    }
    let factor = silverman_normal_reference_factor(x.len(), 1)?;
    Ok((variance.sqrt() * factor).max(range * 1e-6))
}

/// Gaussian probability density with mean and strictly positive standard deviation.
#[must_use]
pub fn gaussian_density(value: f64, mean: f64, standard_deviation: f64) -> f64 {
    if !value.is_finite()
        || !mean.is_finite()
        || !standard_deviation.is_finite()
        || standard_deviation <= 0.0
    {
        return f64::NAN;
    }
    let z = (value - mean) / standard_deviation;
    (-0.5 * z * z).exp() / (standard_deviation * (2.0 * std::f64::consts::PI).sqrt())
}

/// Mixtures at or below this size are summed term by term.
const DIRECT_MIXTURE_MAX: usize = 512;
/// Hermite terms kept per source bin; the first omitted term is below `1e-18`
/// of the total weight for bins of width one standard deviation.
const HERMITE_TERMS: usize = 24;
/// Source bins farther than this many standard deviations (plus one bin) are
/// dropped; their combined contribution is below `1e-21` of a unit weight.
const MIXTURE_CUTOFF_SD: f64 = 10.0;

#[derive(Clone, Debug)]
struct HermiteBin {
    center: f64,
    /// `Σ w_j δ_j^k / k!` with `δ_j = (m_j − center) / (σ√2)`.
    moments: [f64; HERMITE_TERMS],
}

#[derive(Clone, Debug)]
enum MixtureKernel {
    Direct { means: Vec<f64>, weights: Vec<f64> },
    Binned(Vec<HermiteBin>),
}

/// Density of an equal-bandwidth Gaussian location mixture
/// `Σ_j w_j N(a; m_j, σ²) / Σ_j w_j`, evaluable at many points.
///
/// Small mixtures are summed term by term. Large ones use the Hermite-series
/// fast Gauss transform: means are grouped into bins one `σ` wide, each bin keeps
/// the moments of its sources about the bin centre, and a query touches only the
/// bins within ten standard deviations. The series error is below `1e-15` of the
/// total weight per bin and the cutoff error below `1e-21`, so a query costs
/// `O(bins in window)` instead of `O(m)` while agreeing with the direct sum to
/// working precision.
#[derive(Clone, Debug)]
pub struct GaussianMixtureDensity {
    kernel: MixtureKernel,
    standard_deviation: f64,
    weight_sum: f64,
}

impl GaussianMixtureDensity {
    /// Build the mixture. `weights = None` means equal weights.
    ///
    /// # Errors
    ///
    /// Empty or non-finite means, a non-positive or non-finite `standard_deviation`,
    /// weights of the wrong length, or weights that are negative, non-finite, or sum to zero.
    pub fn new(
        means: &[f64],
        weights: Option<&[f64]>,
        standard_deviation: f64,
    ) -> Result<Self, StatsError> {
        if means.is_empty()
            || means.iter().any(|m| !m.is_finite())
            || !standard_deviation.is_finite()
            || standard_deviation <= 0.0
        {
            return Err(StatsError::Shape { message: "mixture density needs finite means and sd" });
        }
        let weights: Vec<f64> = match weights {
            Some(w) if w.len() == means.len() => w.to_vec(),
            Some(_) => {
                return Err(StatsError::Shape { message: "mixture weights must match means" });
            }
            None => vec![1.0; means.len()],
        };
        if !crate::weight_validation::finite_nonnegative(&weights) {
            return Err(StatsError::Shape { message: "mixture weights must be finite and >= 0" });
        }
        let weight_sum: f64 = weights.iter().sum();
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(StatsError::Shape { message: "mixture weights must have positive sum" });
        }
        let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let bins_spanned = (hi - lo) / standard_deviation;
        if means.len() <= DIRECT_MIXTURE_MAX || !bins_spanned.is_finite() || bins_spanned > 1e12 {
            return Ok(Self {
                kernel: MixtureKernel::Direct { means: means.to_vec(), weights },
                standard_deviation,
                weight_sum,
            });
        }
        let mut order: Vec<usize> = (0..means.len()).collect();
        order.sort_unstable_by(|&a, &b| means[a].total_cmp(&means[b]));
        let root2_sd = standard_deviation * std::f64::consts::SQRT_2;
        let mut bins: Vec<HermiteBin> = Vec::new();
        let mut current: Option<(i64, f64, [f64; HERMITE_TERMS])> = None;
        let flush = |bins: &mut Vec<HermiteBin>,
                     entry: Option<(i64, f64, [f64; HERMITE_TERMS])>| {
            if let Some((_, center, moments)) = entry {
                bins.push(HermiteBin { center, moments });
            }
        };
        for &j in &order {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the bin index is bounded by the finite span of means over standard_deviation"
            )]
            let index = ((means[j] - lo) / standard_deviation).floor() as i64;
            if current.as_ref().is_none_or(|(id, _, _)| *id != index) {
                flush(&mut bins, current.take());
                let center = lo + (index as f64 + 0.5) * standard_deviation;
                current = Some((index, center, [0.0; HERMITE_TERMS]));
            }
            if let Some((_, center, moments)) = current.as_mut() {
                let delta = (means[j] - *center) / root2_sd;
                let mut term = weights[j];
                for (k, moment) in moments.iter_mut().enumerate() {
                    *moment += term;
                    term *= delta / (k as f64 + 1.0);
                }
            }
        }
        flush(&mut bins, current.take());
        Ok(Self { kernel: MixtureKernel::Binned(bins), standard_deviation, weight_sum })
    }

    /// Mixture density at `value` (NaN for a non-finite `value`).
    #[must_use]
    pub fn density(&self, value: f64) -> f64 {
        if !value.is_finite() {
            return f64::NAN;
        }
        let sd = self.standard_deviation;
        match &self.kernel {
            MixtureKernel::Direct { means, weights } => {
                let mut total = 0.0;
                for (&m, &w) in means.iter().zip(weights) {
                    total += w * gaussian_density(value, m, sd);
                }
                total / self.weight_sum
            }
            MixtureKernel::Binned(bins) => {
                let reach = (MIXTURE_CUTOFF_SD + 1.0) * sd;
                let start = bins.partition_point(|b| b.center < value - reach);
                let root2_sd = sd * std::f64::consts::SQRT_2;
                let mut total = 0.0;
                for bin in bins[start..].iter().take_while(|b| b.center <= value + reach) {
                    let x = (value - bin.center) / root2_sd;
                    // h_k(x) = H_k(x) e^{-x²}: h_{k+1} = 2x h_k − 2k h_{k−1}.
                    let mut previous = 0.0;
                    let mut hermite = (-x * x).exp();
                    for (k, moment) in bin.moments.iter().enumerate() {
                        total += moment * hermite;
                        let next = 2.0 * x * hermite - 2.0 * k as f64 * previous;
                        previous = hermite;
                        hermite = next;
                    }
                }
                (total / (sd * (2.0 * std::f64::consts::PI).sqrt() * self.weight_sum)).max(0.0)
            }
        }
    }
}

/// Fit a Gaussian-kernel local quadratic regression at `at`.
///
/// Coefficients use centered powers `[1, x-at, (x-at)^2]`, so the second
/// derivative is twice the quadratic coefficient. The uncertainty is a local
/// homoskedastic plug-in estimate and has pointwise, not simultaneous, semantics.
/// Kernel weights are not inverse-variance weights, so the plug-in uses the
/// sandwich `sigma^2 (X'WX)^-1 (X'W^2X) (X'WX)^-1`; the naive `(X'WX)^-1` form
/// overstates the variance for every kernel weight sequence.
///
/// # Errors
///
/// Shape mismatch, non-finite input, invalid bandwidth, or a singular local design.
#[cfg(test)]
pub(crate) fn gaussian_local_quadratic(
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
) -> Result<LocalPolynomialPoint, StatsError> {
    Ok(gaussian_local_quadratic_influence(x, y, at, bandwidth)?.point)
}

/// Fit a Gaussian-kernel local quadratic and return its linearized influences.
///
/// This uses the weighted-least-squares influence
/// `(X'WX)^(-1) x_i w_i residual_i` for the fitted level. It does not attach
/// causal meaning to `y`; callers remain responsible for the statistical
/// contract of any resampling procedure.
///
/// # Errors
///
/// Shape mismatch, non-finite input, invalid bandwidth, or a singular local design.
pub fn gaussian_local_quadratic_influence(
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
) -> Result<LocalPolynomialInfluence, StatsError> {
    gaussian_local_quadratic_influence_with(
        &mut LocalQuadraticWorkspace::default(),
        x,
        y,
        at,
        bandwidth,
    )
}

/// Same as [`gaussian_local_quadratic_influence`], reusing `workspace` storage.
///
/// `x`/`y` are checked for finiteness once here. For a shared grid, call
/// [`gaussian_local_quadratic_influence_prechecked`] after a single scan.
pub fn gaussian_local_quadratic_influence_with(
    workspace: &mut LocalQuadraticWorkspace,
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
) -> Result<LocalPolynomialInfluence, StatsError> {
    fit_local_quadratic(workspace, x, y, at, bandwidth, true, None, false)
}

/// Local quadratic with sampling weights multiplying the Gaussian kernel.
///
/// The fit solves the weighted estimating equation `sum_i s_i K_i x_i (y_i - x_i'b) = 0` and the
/// influences are the weighted-score contributions `(X'WX)^-1 x_i s_i K_i e_i` with
/// `W = diag(s_i K_i)`, so [`LocalPolynomialInfluence::robust_standard_error`] is the Taylor
/// linearization (sandwich) standard error of the weighted fit with rows as the sampling units.
/// `weights` must be finite and non-negative, one per row. A sum of the weighted influences over a
/// declared cluster or a Newey-West combination of them gives the cluster-robust or HAC variance.
///
/// # Errors
///
/// Shape mismatch, non-finite input or weights, a negative weight, an invalid bandwidth, or a
/// singular local design.
pub fn gaussian_local_quadratic_influence_weighted_with(
    workspace: &mut LocalQuadraticWorkspace,
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
    weights: &[f64],
) -> Result<LocalPolynomialInfluence, StatsError> {
    if weights.len() != x.len() || !crate::weight_validation::finite_nonnegative(weights) {
        return Err(StatsError::Shape { message: "invalid local quadratic weights" });
    }
    fit_local_quadratic(workspace, x, y, at, bandwidth, true, Some(weights), false)
}

/// Local quadratic after the caller has already refused non-finite `x`/`y`.
pub fn gaussian_local_quadratic_influence_prechecked(
    workspace: &mut LocalQuadraticWorkspace,
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
) -> Result<LocalPolynomialInfluence, StatsError> {
    fit_local_quadratic(workspace, x, y, at, bandwidth, false, None, false)
}

/// Local quadratic with residual leverage correction for sampling uncertainty.
///
/// Kernel weights localize the fit; they are not inverse noise variances. For
/// the smoother row `S_i`, a homoskedastic residual has variance
/// `sigma² (1 - 2 S_ii + ||S_i||²)`, rather than `sigma²`. Dividing each
/// residual by the square root of this factor avoids the finite-fit downward
/// bias of the raw-residual sandwich. Point estimates are unchanged.
/// Inputs must already be checked for finiteness, as for
/// [`gaussian_local_quadratic_influence_prechecked`].
///
/// # Errors
/// Refuses invalid dimensions, a singular local design, or a residual whose
/// fixed-design variance cannot be estimated.
pub fn gaussian_local_quadratic_adjusted_influence_prechecked(
    workspace: &mut LocalQuadraticWorkspace,
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
) -> Result<LocalPolynomialInfluence, StatsError> {
    fit_local_quadratic(workspace, x, y, at, bandwidth, false, None, true)
}

/// Local quadratic with observation weights in addition to the Gaussian kernel.
/// Weights must sum to the number of observations (up to floating-point error).
///
/// # Errors
/// Invalid weights or an unsupported local design.
pub fn gaussian_local_quadratic_weighted(
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
    weights: &[f64],
) -> Result<LocalPolynomialPoint, StatsError> {
    if weights.len() != x.len()
        || !crate::weight_validation::finite_nonnegative(weights)
        || (weights.iter().sum::<f64>() - x.len() as f64).abs() > 1e-8 * x.len() as f64
    {
        return Err(StatsError::Shape { message: "invalid local quadratic weights" });
    }
    Ok(fit_local_quadratic(
        &mut LocalQuadraticWorkspace::default(),
        x,
        y,
        at,
        bandwidth,
        true,
        Some(weights),
        false,
    )?
    .point)
}

/// Trace and squared-matrix trace of `Q = diag(d) + U C U'`.
///
/// `basis` is the row-major `n × rank` matrix `U`, `core` the row-major
/// symmetric `rank × rank` matrix `C`, and `diagonal` the `n` entries of `d`.
/// Uses `O(n rank² + rank³)` work and `O(rank²)` scratch, without forming Q.
/// Rank zero gives a diagonal quadratic form.
///
/// These are algebraic traces, not an automatic sampling-variance claim. For
/// centered Gaussian errors with covariance `sigma² I`, they give
/// `E[e'Qe] = sigma² tr(Q)` and `Var(e'Qe) = 2 sigma⁴ tr(Q²)`; noncentrality,
/// heteroskedasticity and nuisance fitting require their own derivation.
///
/// # Errors
/// Empty or mismatched dimensions, non-finite inputs/results, or asymmetric C.
pub fn diagonal_low_rank_quadratic_traces(
    diagonal: &[f64],
    basis: &[f64],
    core: &[f64],
    rank: usize,
) -> Result<(f64, f64), StatsError> {
    let n = diagonal.len();
    if n == 0
        || n.checked_mul(rank) != Some(basis.len())
        || rank.checked_mul(rank) != Some(core.len())
    {
        return Err(StatsError::Shape {
            message: "invalid diagonal-low-rank quadratic dimensions",
        });
    }
    if diagonal.iter().chain(basis).chain(core).any(|value| !value.is_finite()) {
        return Err(StatsError::Shape { message: "quadratic representation must be finite" });
    }
    for j in 0..rank {
        for k in 0..j {
            let (a, b) = (core[j * rank + k], core[k * rank + j]);
            if (a - b).abs() > 8.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0) {
                return Err(StatsError::Shape { message: "quadratic core must be symmetric" });
            }
        }
    }
    let mut gram = vec![0.0; core.len()];
    let mut weighted_gram = vec![0.0; core.len()];
    let (mut trace_d, mut trace_d2) = (0.0, 0.0);
    for (i, &d) in diagonal.iter().enumerate() {
        trace_d += d;
        trace_d2 += d * d;
        let row = &basis[i * rank..(i + 1) * rank];
        for j in 0..rank {
            for k in 0..rank {
                gram[j * rank + k] += row[j] * row[k];
                weighted_gram[j * rank + k] += d * row[j] * row[k];
            }
        }
    }
    finish_traces(trace_d, trace_d2, &gram, &weighted_gram, core, rank)
}

fn finish_traces(
    trace_d: f64,
    trace_d2: f64,
    gram: &[f64],
    weighted_gram: &[f64],
    core: &[f64],
    rank: usize,
) -> Result<(f64, f64), StatsError> {
    let mut cg = vec![0.0; core.len()];
    for j in 0..rank {
        for k in 0..rank {
            cg[j * rank + k] = (0..rank).map(|a| core[j * rank + a] * gram[a * rank + k]).sum();
        }
    }
    let trace = trace_d + (0..rank).map(|j| cg[j * rank + j]).sum::<f64>();
    let mut trace_square = trace_d2;
    for j in 0..rank {
        for k in 0..rank {
            trace_square += 2.0 * core[j * rank + k] * weighted_gram[k * rank + j]
                + cg[j * rank + k] * cg[k * rank + j];
        }
    }
    if !trace.is_finite() || !trace_square.is_finite() {
        return Err(StatsError::Backend("quadratic traces are not finite".into()));
    }
    Ok((trace, trace_square))
}

// For V = e' A e, Cov(e)=sigma² I: df = tr(A)² / tr(A²).
// A = (I-S)'D(I-S), S=X B, B=(X'WX)^-1 X'W,
// D_ii=l_i² / Var(residual_i)/sigma². Represent A as D+U C U'
// with U=[D X, B'] (six columns), avoiding any n-by-n allocation.
fn local_variance_degrees_of_freedom(
    rows: &[(f64, [f64; 3], f64)],
    inverse: [[f64; 3]; 3],
    smoother_squares: [[f64; 3]; 3],
) -> Result<f64, StatsError> {
    // Stream the six-column basis into its two Gram matrices. Keep
    // both triangles: d*u[j]*u[k] and d*u[k]*u[j] round differently.
    let mut gram = [0.0; 36];
    let mut weighted = [0.0; 36];
    let (mut trace_d, mut trace_d2) = (0.0, 0.0);
    let mut finite = true;
    let mut h = [[0.0; 3]; 3];
    for &(w, row, _) in rows {
        let inv_row = matvec(inverse, row);
        let leverage = w * row.iter().zip(inv_row).map(|(a, b)| a * b).sum::<f64>();
        let norm = row.iter().zip(matvec(smoother_squares, row)).map(|(a, b)| a * b).sum::<f64>();
        let factor = 1.0 - 2.0 * leverage + norm;
        if !factor.is_finite() || factor <= 0.0 {
            return Err(StatsError::Backend(
                "local response residual variance is not estimable".into(),
            ));
        }
        let d = (w * inv_row[0]).powi(2) / factor;
        trace_d += d;
        trace_d2 += d * d;
        let u =
            [d * row[0], d * row[1], d * row[2], w * inv_row[0], w * inv_row[1], w * inv_row[2]];
        finite &= d.is_finite() && u.iter().all(|v| v.is_finite());
        for j in 0..6 {
            for k in 0..6 {
                gram[j * 6 + k] += u[j] * u[k];
                weighted[j * 6 + k] += d * u[j] * u[k];
            }
        }
        for j in 0..3 {
            for k in 0..=j {
                h[j][k] += d * row[j] * row[k];
            }
        }
    }
    // A weighted outer product is symmetric. Mirror one accumulated triangle
    // exactly: differently associated products can round apart in dose units
    // far from one and must not be passed off as an asymmetric quadratic core.
    for j in 0..3 {
        for k in 0..j {
            h[k][j] = h[j][k];
        }
    }
    let mut c = [[0.0; 6]; 6];
    for j in 0..3 {
        c[j][j + 3] = -1.0;
        c[j + 3][j] = -1.0;
        for k in 0..3 {
            c[j + 3][k + 3] = h[j][k];
        }
    }
    let core: Vec<f64> = c.into_iter().flatten().collect();
    if !finite || core.iter().any(|v| !v.is_finite()) {
        return Err(StatsError::Shape { message: "quadratic representation must be finite" });
    }
    let (trace, trace_square) = finish_traces(trace_d, trace_d2, &gram, &weighted, &core, 6)?;
    let df = trace * trace / trace_square;
    if !df.is_finite() || df <= 0.0 {
        return Err(StatsError::Backend(
            "local response variance degrees of freedom are not estimable".into(),
        ));
    }
    Ok(df)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "one fused local fit shares its kernel design, residual correction, covariance and optional variance df"
)]
fn fit_local_quadratic(
    workspace: &mut LocalQuadraticWorkspace,
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
    check_finite: bool,
    observation_weights: Option<&[f64]>,
    adjust_residuals: bool,
) -> Result<LocalPolynomialInfluence, StatsError> {
    if x.len() != y.len() || x.len() < 3 {
        return Err(StatsError::Shape {
            message: "local quadratic requires aligned x/y with n >= 3",
        });
    }
    if !at.is_finite() || !bandwidth.is_finite() || bandwidth <= 0.0 {
        return Err(StatsError::Shape { message: "local quadratic inputs must be finite" });
    }
    if check_finite && x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err(StatsError::Shape { message: "local quadratic inputs must be finite" });
    }
    let mut gram = [[0.0; 3]; 3];
    let mut squared_gram = [[0.0; 3]; 3];
    let mut rhs = [0.0; 3];
    workspace.weights.clear();
    workspace.weights.reserve(x.len());
    let mut weight_sum = 0.0;
    let mut weight_sq_sum = 0.0;
    // The fit is carried out on the response minus its kernel-weighted mean, and the mean is
    // added back to the level. Slope, curvature, residuals and influences are unchanged, but
    // the products w * y no longer carry the response's offset: with a mean 1e6 times the local
    // spread the curvature otherwise loses about eight digits.
    let (mut shift_numerator, mut shift_denominator) = (0.0, 0.0);
    for (i, (&xi, &yi)) in x.iter().zip(y).enumerate() {
        let z = (xi - at) / bandwidth;
        let w = (-0.5 * z * z).exp() * observation_weights.map_or(1.0, |w| w[i]);
        shift_numerator += w * yi;
        shift_denominator += w;
    }
    let shift = if shift_denominator > 0.0 && shift_numerator.is_finite() {
        shift_numerator / shift_denominator
    } else {
        0.0
    };
    for (i, (&xi, &response)) in x.iter().zip(y).enumerate() {
        let yi = response - shift;
        let dx = xi - at;
        let z = dx / bandwidth;
        let w = (-0.5 * z * z).exp() * observation_weights.map_or(1.0, |w| w[i]);
        let row = [1.0, dx, dx * dx];
        for j in 0..3 {
            rhs[j] += w * row[j] * yi;
            for k in 0..=j {
                gram[j][k] += w * row[j] * row[k];
                squared_gram[j][k] += w * w * row[j] * row[k];
            }
        }
        workspace.weights.push((w, row, yi));
        weight_sum += w;
        weight_sq_sum += w * w;
    }
    for j in 0..3 {
        for k in 0..j {
            gram[k][j] = gram[j][k];
            squared_gram[k][j] = squared_gram[j][k];
        }
    }
    // A local quadratic spends three degrees of freedom; below that the residual
    // scale is not estimable and any interval would be invented rather than fitted.
    if weight_sum <= 3.0 || weight_sq_sum <= f64::EPSILON {
        return Err(StatsError::InsufficientLocalWeight { order: 2 });
    }
    let inverse = inverse_3x3(gram).ok_or(StatsError::SingularLocalDesign { order: 2 })?;
    let beta = matvec(inverse, rhs);
    let smoother_squares = matmul3(matmul3(inverse, squared_gram), inverse);
    let mut influences = Vec::with_capacity(workspace.weights.len());
    let mut first_derivative_influences = Vec::with_capacity(workspace.weights.len());
    let mut first_derivative_influence_ss = 0.0;
    let mut second_derivative_influence_ss = 0.0;
    let mut weighted_rss = 0.0;
    // Joint influence covariance of (m, m', m''): Σ_i ψ_i ψ_iᵀ. Its diagonal is
    // the three robust SS below; the off-diagonals are the coordinate
    // cross-covariances a delta-method transform of the coordinates needs.
    let mut covariance = [[0.0_f64; 3]; 3];
    for &(w, row, yi) in &workspace.weights {
        let residual = yi - row.iter().zip(beta).map(|(a, b)| a * b).sum::<f64>();
        weighted_rss += w * residual * residual;
        let residual = if adjust_residuals {
            let leverage =
                w * row.iter().zip(matvec(inverse, row)).map(|(a, b)| a * b).sum::<f64>();
            let row_norm =
                row.iter().zip(matvec(smoother_squares, row)).map(|(a, b)| a * b).sum::<f64>();
            let variance_factor = 1.0 - 2.0 * leverage + row_norm;
            if !variance_factor.is_finite() || variance_factor <= 0.0 {
                return Err(StatsError::Backend(
                    "local response residual variance is not estimable".into(),
                ));
            }
            residual / variance_factor.sqrt()
        } else {
            residual
        };
        let hat = inverse[0].iter().zip(row).map(|(c, v)| c * v).sum::<f64>();
        influences.push(w * hat * residual);
        let first_hat = inverse[1].iter().zip(row).map(|(c, v)| c * v).sum::<f64>();
        first_derivative_influence_ss += (w * first_hat * residual).powi(2);
        first_derivative_influences.push(w * first_hat * residual);
        let second_hat = inverse[2].iter().zip(row).map(|(c, v)| c * v).sum::<f64>();
        // The fitted quadratic coefficient is half the second derivative.
        second_derivative_influence_ss += (2.0 * w * second_hat * residual).powi(2);
        // Per-observation linearized influence of each coordinate. The second
        // derivative carries the same factor 2 as the SS above.
        let psi = [w * hat * residual, w * first_hat * residual, 2.0 * w * second_hat * residual];
        for a in 0..3 {
            for b in 0..3 {
                covariance[a][b] += psi[a] * psi[b];
            }
        }
    }
    // Fused with the accumulation loop above (which also guards both sums), so
    // this is the one Kish ratio not routed through `kernels::kish_ess`.
    let local_ess = weight_sum * weight_sum / weight_sq_sum;
    // For uncorrelated homoskedastic errors, E[r'Wr] = sigma^2 (sum w - tr((X'WX)^-1 X'W^2X))
    // because the weighted hat map is a W-orthogonal projection. The divisor equals
    // `weight_sum - 3` only when every kernel weight is 0 or 1; with fractional Gaussian
    // weights the latter overstates sigma^2.
    let weighted_hat_trace: f64 =
        (0..3).map(|j| (0..3).map(|k| inverse[j][k] * squared_gram[k][j]).sum::<f64>()).sum();
    let residual_weight = weight_sum - weighted_hat_trace;
    if !residual_weight.is_finite() || residual_weight <= 0.0 {
        return Err(StatsError::Backend(
            "local response residual scale is not estimable from the kernel window".into(),
        ));
    }
    let sigma2 = weighted_rss / residual_weight;
    // sigma^2 (X'WX)^-1 (X'W^2X) (X'WX)^-1 — the kernel weights are not
    // inverse-variance weights, so the bread-only form is not the variance.
    let sandwich = smoother_squares;
    let coefficient_se = |index: usize| (sigma2 * sandwich[index][index]).max(0.0).sqrt();
    let point = LocalPolynomialPoint {
        value: beta[0] + shift,
        first_derivative: beta[1],
        second_derivative: 2.0 * beta[2],
        standard_error: coefficient_se(0),
        first_derivative_standard_error: coefficient_se(1),
        second_derivative_standard_error: 2.0 * coefficient_se(2),
        local_ess,
        weight_sum,
    };
    let robust_standard_error = influences.iter().map(|value| value * value).sum::<f64>().sqrt();
    Ok(LocalPolynomialInfluence {
        point,
        influences,
        first_derivative_influences,
        variance_degrees_of_freedom: if adjust_residuals {
            Some(local_variance_degrees_of_freedom(&workspace.weights, inverse, smoother_squares)?)
        } else {
            None
        },
        robust_standard_error,
        robust_first_derivative_standard_error: first_derivative_influence_ss.sqrt(),
        robust_second_derivative_standard_error: second_derivative_influence_ss.sqrt(),
        coefficient_covariance: covariance,
    })
}

/// Robust bias-corrected (RBC) companion of a Gaussian-kernel local quadratic.
///
/// Calonico, Cattaneo & Titiunik (2014) correct the leading smoothing bias of an
/// order-`p` local-polynomial estimate of the `ν`-th derivative with a
/// higher-order fit at a pilot bandwidth `b`, and studentize by the variance of
/// the bias-corrected statistic rather than of the uncorrected one. With
/// `b = h` (`ρ = 1`) the bias-corrected estimator is numerically the matching
/// coefficient of the higher-order fit at `h`: the order-`p` regression of `Y`
/// minus the fitted higher powers returns the higher-order fit's lower
/// coefficients, because its weighted residuals are orthogonal to every lower
/// power. Its robust variance is therefore that fit's Eicker–White sandwich.
///
/// Which higher order removes the leading bias depends on the parity of
/// `p − ν`. The order-`p` bias is `h^{p+1−ν}·B_{p+1}·m^{(p+1)} +
/// h^{p+2−ν}·B_{p+2}·m^{(p+2)} + …`, and for a symmetric kernel in the interior
/// `B_{p+1}` vanishes when `p − ν` is even. For the local quadratic (`p = 2`):
///
/// - `ν = 1` (`p − ν` odd): the leading term involves `m'''`, so the correction
///   is a local cubic.
/// - `ν = 0` and `ν = 2` (`p − ν` even): the leading bias is `h^{4−ν}·m^{(4)}`,
///   which a local cubic does not remove (its level and second-derivative
///   biases are of the same order as the quadratic's). The correction is a
///   local quartic.
///
/// The resulting interval is centered at the bias-corrected coordinate, not at
/// the local-quadratic point estimate, and is wider than the conventional
/// interval: it pays for the bias estimate's variance instead of ignoring the
/// bias.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalPolynomialBiasCorrected {
    /// Bias-corrected level (local-quartic intercept).
    pub value: f64,
    /// Bias-corrected first derivative (local-cubic slope).
    pub first_derivative: f64,
    /// Bias-corrected second derivative (local-quartic curvature).
    pub second_derivative: f64,
    /// Heteroskedasticity-robust standard error of the bias-corrected level.
    pub robust_standard_error: f64,
    /// Heteroskedasticity-robust standard error of the bias-corrected first derivative.
    pub robust_first_derivative_standard_error: f64,
    /// Heteroskedasticity-robust standard error of the bias-corrected second derivative.
    pub robust_second_derivative_standard_error: f64,
    /// Joint robust covariance of the corrected `(level, slope, curvature)`.
    /// The level and curvature use the quartic fit; the slope uses the cubic
    /// fit. Cross-covariances retain their shared observation influences.
    pub coefficient_covariance: [[f64; 3]; 3],
}

/// Robust bias-corrected local-quadratic coordinates at `at` (see
/// [`LocalPolynomialBiasCorrected`]). `observation_weights`, when present,
/// multiply the kernel weights and must be finite and nonnegative.
///
/// # Errors
///
/// Shape mismatch, non-finite input, invalid bandwidth or weights, too little
/// effective kernel weight for five coefficients, or a singular local design.
pub fn gaussian_local_quadratic_bias_corrected(
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
    observation_weights: Option<&[f64]>,
) -> Result<LocalPolynomialBiasCorrected, StatsError> {
    gaussian_local_quadratic_bias_corrected_influence(x, y, at, bandwidth, observation_weights)
        .map(|(corrected, _)| corrected)
}

/// [`gaussian_local_quadratic_bias_corrected`] together with the per-row linearized
/// influence of each corrected coordinate.
///
/// Row `i` of the returned vector holds `[ψ_level, ψ_slope, ψ_curvature]` in the
/// units of the corrected coordinates, with the same pairing as the covariance
/// (level and curvature from the quartic fit, slope from the cubic fit). The
/// covariance of the corrected coordinates is `Σ_i ψ_i ψ_iᵀ`, so a smooth function
/// `τ` of the coordinates has the row influence `∇τ · ψ_i`.
///
/// # Errors
///
/// As [`gaussian_local_quadratic_bias_corrected`].
pub fn gaussian_local_quadratic_bias_corrected_influence(
    x: &[f64],
    y: &[f64],
    at: f64,
    bandwidth: f64,
    observation_weights: Option<&[f64]>,
) -> Result<(LocalPolynomialBiasCorrected, Vec<[f64; 3]>), StatsError> {
    if x.len() != y.len() || x.len() < 5 {
        return Err(StatsError::Shape {
            message: "local bias correction requires aligned x/y with n >= 5",
        });
    }
    if !at.is_finite()
        || !bandwidth.is_finite()
        || bandwidth <= 0.0
        || x.iter().chain(y).any(|v| !v.is_finite())
    {
        return Err(StatsError::Shape { message: "local bias-correction inputs must be finite" });
    }
    if let Some(weights) = observation_weights
        && (weights.len() != x.len() || !crate::weight_validation::finite_nonnegative(weights))
    {
        return Err(StatsError::Shape { message: "invalid local bias-correction weights" });
    }
    let design = BiasDesign::new(x, y, at, bandwidth, observation_weights);
    let (cubic, cubic_se, cubic_influence) = design.fit::<4, 1>([1])?;
    let (quartic, quartic_se, quartic_influence) = design.fit::<5, 2>([0, 2])?;
    // Derivative ν of a fitted polynomial in u = (x − at)/h is ν!·γ_ν / h^ν.
    let first_scale = 1.0 / bandwidth;
    let second_scale = 2.0 / (bandwidth * bandwidth);
    let mut covariance = [[0.0; 3]; 3];
    let mut rows = Vec::with_capacity(cubic_influence.len());
    for (cubic_row, quartic_row) in cubic_influence.iter().zip(&quartic_influence) {
        let psi = [quartic_row[0], cubic_row[0] * first_scale, quartic_row[1] * second_scale];
        for a in 0..3 {
            for b in 0..3 {
                covariance[a][b] += psi[a] * psi[b];
            }
        }
        rows.push(psi);
    }
    Ok((
        LocalPolynomialBiasCorrected {
            value: quartic[0],
            first_derivative: cubic[1] * first_scale,
            second_derivative: quartic[2] * second_scale,
            robust_standard_error: quartic_se[0],
            robust_first_derivative_standard_error: cubic_se[0] * first_scale,
            robust_second_derivative_standard_error: quartic_se[1] * second_scale,
            coefficient_covariance: covariance,
        },
        rows,
    ))
}

/// Fitted `N`-coefficient local polynomial: point estimates, their sandwich
/// standard errors, and the per-row influence basis.
type LocalPolynomialFit<const N: usize, const K: usize> = ([f64; N], [f64; K], Vec<[f64; K]>);

// Both fits use the same bandwidth and response anchor. The cubic
// system is the leading 4-by-4 block of the quartic system, including
// the order in which every weighted product was accumulated.
struct BiasDesign {
    gram: [[f64; 5]; 5],
    rhs: [f64; 5],
    rows: Vec<(f64, [f64; 5], f64)>,
    weight_sum: f64,
    response_anchor: f64,
}

impl BiasDesign {
    fn new(
        x: &[f64],
        y: &[f64],
        at: f64,
        bandwidth: f64,
        observation_weights: Option<&[f64]>,
    ) -> Self {
        // Scaled powers keep the Gram well conditioned; the coefficient on u^k is
        // h^k times the coefficient on (x − at)^k.
        let mut gram = [[0.0; 5]; 5];
        let mut rhs = [0.0; 5];
        let mut rows = Vec::with_capacity(x.len());
        let mut weight_sum = 0.0;
        // The intercept absorbs a response translation. Remove its magnitude
        // before forming normal equations and residuals, as the quadratic fit does.
        let response_anchor = y[0];
        for (i, (&xi, &yi)) in x.iter().zip(y).enumerate() {
            let yi = yi - response_anchor;
            let u = (xi - at) / bandwidth;
            let w = (-0.5 * u * u).exp() * observation_weights.map_or(1.0, |w| w[i]);
            let mut row = [1.0; 5];
            for k in 1..5 {
                row[k] = row[k - 1] * u;
            }
            for j in 0..5 {
                rhs[j] += w * row[j] * yi;
                for k in 0..5 {
                    gram[j][k] += w * row[j] * row[k];
                }
            }
            weight_sum += w;
            rows.push((w, row, yi));
        }
        Self { gram, rhs, rows, weight_sum, response_anchor }
    }
    // Residuals require all N coefficients. Only K coordinates enter
    // the reported sandwich and need observation-level storage.
    fn fit<const N: usize, const K: usize>(
        &self,
        coordinates: [usize; K],
    ) -> Result<LocalPolynomialFit<N, K>, StatsError> {
        if self.weight_sum <= N as f64 {
            return Err(StatsError::InsufficientLocalWeight { order: N - 1 });
        }
        let gram: [[f64; N]; N] = std::array::from_fn(|j| std::array::from_fn(|k| self.gram[j][k]));
        let inverse =
            inverse_small(gram).ok_or(StatsError::SingularLocalDesign { order: N - 1 })?;
        let mut gamma: [f64; N] =
            std::array::from_fn(|j| (0..N).map(|k| inverse[j][k] * self.rhs[k]).sum());
        let mut influence_ss = [0.0; K];
        let mut influences = Vec::with_capacity(self.rows.len());
        for &(w, row, yi) in &self.rows {
            let residual = yi - row.iter().zip(gamma).map(|(a, b)| a * b).sum::<f64>();
            let mut psi = [0.0; K];
            for (k, ss) in influence_ss.iter_mut().enumerate() {
                let hat = inverse[coordinates[k]].iter().zip(row).map(|(c, v)| c * v).sum::<f64>();
                psi[k] = w * hat * residual;
                *ss += psi[k].powi(2);
            }
            influences.push(psi);
        }
        gamma[0] += self.response_anchor;
        Ok((gamma, influence_ss.map(f64::sqrt), influences))
    }
}
/// Gauss–Jordan inverse with partial pivoting for a small dense matrix.
fn inverse_small<const N: usize>(a: [[f64; N]; N]) -> Option<[[f64; N]; N]> {
    let mut m = a;
    let mut out = [[0.0; N]; N];
    for (i, row) in out.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let scale = a.iter().flatten().fold(0.0_f64, |acc, v| acc.max(v.abs())).max(f64::MIN_POSITIVE);
    for col in 0..N {
        let pivot = (col..N).max_by(|&r, &s| m[r][col].abs().total_cmp(&m[s][col].abs()))?;
        if !m[pivot][col].is_finite() || m[pivot][col].abs() <= f64::EPSILON * scale * 64.0 {
            return None;
        }
        m.swap(col, pivot);
        out.swap(col, pivot);
        let p = m[col][col];
        for k in 0..N {
            m[col][k] /= p;
            out[col][k] /= p;
        }
        for r in 0..N {
            if r != col {
                let factor = m[r][col];
                if factor != 0.0 {
                    for k in 0..N {
                        m[r][k] -= factor * m[col][k];
                        out[r][k] -= factor * out[col][k];
                    }
                }
            }
        }
    }
    Some(out)
}

fn matvec(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| a[i][j] * b[j]).sum())
}

fn matmul3(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn det3(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

fn inverse_3x3(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = det3(a);
    // Scale-free singularity: |det(G)| / ∏_j G_jj = |det(R)| for the column
    // correlation of the weighted local design. G_jj is the squared magnitude of
    // design column j, so the ratio is invariant under affine dose rescaling
    // (G → DGD with D = diag(1, α, α²)). The old threshold
    // `EPS * 64 * max(|a_ij|, 1)^3` is unit-dependent: continuous doses with
    // sd ≈ 1000 look singular and are refused as treatment_support_too_discrete.
    let scale = a[0][0].abs() * a[1][1].abs() * a[2][2].abs();
    // A determinant that still has more than eight decimals relative to the
    // column scales uses the expression above, so ordinary grams stay bit-identical.
    if det.is_finite() && scale > 0.0 && det.abs() > scale * 1e-8 {
        return inverse_from_det(a, det, scale);
    }
    inverse_3x3_scaled(a).or_else(|| inverse_from_det(a, det, scale))
}

fn inverse_from_det(a: [[f64; 3]; 3], det: f64, scale: f64) -> Option<[[f64; 3]; 3]> {
    if !det.is_finite() || scale <= 0.0 || det.abs() <= f64::EPSILON * scale * 64.0 {
        return None;
    }
    let mut out = [[0.0; 3]; 3];
    out[0][0] = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    out[0][1] = a[0][2] * a[2][1] - a[0][1] * a[2][2];
    out[0][2] = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    out[1][0] = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    out[1][1] = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    out[1][2] = a[0][2] * a[1][0] - a[0][0] * a[1][2];
    out[2][0] = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    out[2][1] = a[0][1] * a[2][0] - a[0][0] * a[2][1];
    out[2][2] = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    for row in &mut out {
        for value in row {
            *value /= det;
        }
    }
    Some(out)
}

/// Inverse after scaling each row by a power of two, so a Gram whose entries
/// sit near the overflow boundary does not produce a spurious determinant.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the row exponent is clamped to [-600, 600] before it is cast"
)]
fn inverse_3x3_scaled(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let mut scales = [1.0; 3];
    let mut scaled = a;
    for row in 0..3 {
        let magnitude = a[row].iter().map(|value| value.abs()).fold(0.0, f64::max);
        if !(magnitude.is_finite() && magnitude > 0.0) {
            return None;
        }
        let shift = magnitude.log2().floor().clamp(-600.0, 600.0);
        scales[row] = 2.0_f64.powi(shift as i32);
        for value in &mut scaled[row] {
            *value /= scales[row];
        }
    }
    // A = D S with D diagonal. inv(A) = inv(S) inv(D), so column j is divided by D_jj.
    let scale = scaled[0][0].abs() * scaled[1][1].abs() * scaled[2][2].abs();
    let inv = inverse_from_det(scaled, det3(scaled), scale)?;
    let mut out = inv;
    for row in &mut out {
        for (value, scale) in row.iter_mut().zip(scales) {
            *value /= scale;
        }
    }
    out.iter().flatten().all(|value| value.is_finite()).then_some(out)
}

#[cfg(test)]
mod tests {

    #[test]
    fn univariate_silverman_is_the_multivariate_rule_at_one_dimension() {
        // Silverman (1986, eq. 4.14): h_j = σ_j · (4 / ((d + 2) n))^(1/(d+4)). At d = 1 the
        // constant is (4/3)^(1/5) = 1.05922…, not the rounded 1.06.
        let x: Vec<f64> = (0..200).map(|i| (f64::from(i) * 0.618_034).fract() * 3.0).collect();
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let expected = sd * (4.0 / (3.0 * n)).powf(0.2);
        let got = silverman_bandwidth(&x).unwrap();
        assert!((got - expected).abs() <= 1e-12 * expected, "got={got} expected={expected}");
    }

    #[test]
    fn multivariate_silverman_factor_matches_the_closed_form() {
        for (n, dim) in [(10_usize, 1_usize), (1000, 1), (1000, 2), (500, 3), (37, 7)] {
            let d = dim as f64;
            let expected = (4.0 / ((d + 2.0) * n as f64)).powf(1.0 / (d + 4.0));
            let got = silverman_normal_reference_factor(n, dim).unwrap();
            assert!((got - expected).abs() <= 1e-15, "n={n} d={dim}: {got} vs {expected}");
        }
        // d = 2 collapses to n^(-1/6).
        let got = silverman_normal_reference_factor(1000, 2).unwrap();
        assert!((got - 1000.0_f64.powf(-1.0 / 6.0)).abs() < 1e-15);
        assert!(silverman_normal_reference_factor(0, 2).is_err());
        assert!(silverman_normal_reference_factor(10, 0).is_err());
    }

    fn direct_mixture(means: &[f64], weights: &[f64], sd: f64, at: f64) -> f64 {
        let total: f64 = weights.iter().sum();
        means.iter().zip(weights).map(|(&m, &w)| w * gaussian_density(at, m, sd)).sum::<f64>()
            / total
    }

    #[test]
    fn binned_mixture_density_matches_the_direct_sum_to_working_precision() {
        // 4000 means (above the direct-sum threshold) spread over ~30 sd with an
        // uneven weight pattern; the reference is the definitional O(m) sum.
        let sd = 0.7;
        let means: Vec<f64> =
            (0..4000).map(|i| 21.0 * ((f64::from(i) * 0.618_034).fract() - 0.5)).collect();
        let weights: Vec<f64> =
            (0..4000).map(|i| 0.2 + 1.8 * (f64::from(i) * 0.414_214).fract()).collect();
        let fast = GaussianMixtureDensity::new(&means, Some(&weights), sd).unwrap();
        assert!(matches!(fast.kernel, MixtureKernel::Binned(_)));
        for k in -60..=60 {
            let at = f64::from(k) * 0.2;
            let expected = direct_mixture(&means, &weights, sd, at);
            let got = fast.density(at);
            assert!((got - expected).abs() <= 1e-13, "at={at}: got={got} expected={expected}");
        }
        // Far tail: both are effectively zero.
        assert!(fast.density(1e3).abs() < 1e-30);
    }

    #[test]
    fn mixture_density_is_one_gaussian_when_all_means_coincide() {
        let means = vec![0.25; 2000];
        let fast = GaussianMixtureDensity::new(&means, None, 1.3).unwrap();
        for at in [-2.0, 0.0, 0.25, 3.1] {
            assert!((fast.density(at) - gaussian_density(at, 0.25, 1.3)).abs() < 1e-14);
        }
    }

    #[test]
    fn mixture_density_rejects_invalid_inputs() {
        assert!(GaussianMixtureDensity::new(&[], None, 1.0).is_err());
        assert!(GaussianMixtureDensity::new(&[0.0], None, 0.0).is_err());
        assert!(GaussianMixtureDensity::new(&[f64::NAN], None, 1.0).is_err());
        assert!(GaussianMixtureDensity::new(&[0.0, 1.0], Some(&[1.0]), 1.0).is_err());
        assert!(GaussianMixtureDensity::new(&[0.0, 1.0], Some(&[0.0, 0.0]), 1.0).is_err());
    }
    use super::*;

    #[test]
    fn local_quadratic_recovers_level_and_derivatives() {
        let x: Vec<f64> = (0..101).map(|i| -2.0 + 4.0 * f64::from(i) / 100.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v + 3.0 * v * v).collect();
        let fit = gaussian_local_quadratic(&x, &y, 0.4, 0.5).unwrap();
        assert!((fit.value - 2.28).abs() < 1e-10);
        assert!((fit.first_derivative - 4.4).abs() < 1e-10);
        assert!((fit.second_derivative - 6.0).abs() < 1e-10);
        assert!(fit.local_ess > 20.0);
    }

    #[test]
    fn two_point_regressor_is_a_typed_singular_local_design() {
        // A binary regressor gives the local quadratic two support points for
        // three coefficients, at every evaluation point and every bandwidth.
        let x: Vec<f64> = (0..200).map(|i| f64::from(i % 2)).collect();
        let y: Vec<f64> = x.iter().map(|v| 1.0 + 1.5 * v).collect();
        for at in [0.0, 0.5, 1.0] {
            assert_eq!(
                gaussian_local_quadratic(&x, &y, at, 0.4).unwrap_err(),
                StatsError::SingularLocalDesign { order: 2 }
            );
            assert_eq!(
                gaussian_local_quadratic_bias_corrected(&x, &y, at, 0.4, None).unwrap_err(),
                StatsError::SingularLocalDesign { order: 3 }
            );
        }
    }

    #[test]
    fn local_quadratic_accepts_an_affine_rescaling_of_a_well_conditioned_dose() {
        // stats-a-1: a continuous dose with sd ≈ 1000 is an affine rescaling of a
        // unit-scale design. The singularity test must not refuse it.
        let x0: Vec<f64> = (0..101).map(|i| -2.0 + 4.0 * f64::from(i) / 100.0).collect();
        let y: Vec<f64> = x0.iter().map(|v| 1.0 + 2.0 * v + 3.0 * v * v).collect();
        let base = gaussian_local_quadratic(&x0, &y, 0.4, 0.5).unwrap();
        let (alpha, shift) = (1000.0, 5000.0);
        let x: Vec<f64> = x0.iter().map(|v| alpha * v + shift).collect();
        let fit = gaussian_local_quadratic(&x, &y, alpha * 0.4 + shift, alpha * 0.5).unwrap();
        assert!((fit.value - base.value).abs() < 1e-8);
        assert!((fit.first_derivative - base.first_derivative / alpha).abs() < 1e-10);
        assert!((fit.second_derivative - base.second_derivative / (alpha * alpha)).abs() < 1e-12);
    }

    #[test]
    fn local_quadratic_refuses_a_constant_dose_as_singular() {
        let x = vec![42.0; 100];
        let y: Vec<f64> = (0..100).map(f64::from).collect();
        assert_eq!(
            gaussian_local_quadratic(&x, &y, 42.0, 1.0).unwrap_err(),
            StatsError::SingularLocalDesign { order: 2 }
        );
    }

    #[test]
    fn local_quadratic_level_has_no_h_squared_curvature_bias() {
        // A local-constant level carries the O(h²) bias h² m''/2; the local quadratic
        // reproduces any quadratic exactly, so its level bias starts at the h⁴ term.
        let x: Vec<f64> = (0..=800).map(|i| -2.0 + 4.0 * f64::from(i) / 800.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 3.0 - v + 2.0 * v * v).collect();
        let at = 0.3;
        let fit = gaussian_local_quadratic(&x, &y, at, 0.5).unwrap();
        assert!((fit.value - (3.0 - at + 2.0 * at * at)).abs() < 1e-9, "value={}", fit.value);

        // For m(x) = x⁴ at 0 with a Gaussian kernel of sd h the Gaussian moments
        // (h², 3h⁴, 15h⁶) give the local-quadratic intercept −3h⁴: order h⁴, as claimed.
        let x: Vec<f64> = (-4000..=4000).map(|i| f64::from(i) * 0.002).collect();
        let y: Vec<f64> = x.iter().map(|v| v.powi(4)).collect();
        for h in [0.2_f64, 0.4] {
            let fit = gaussian_local_quadratic(&x, &y, 0.0, h).unwrap();
            assert!((fit.value + 3.0 * h.powi(4)).abs() < 1e-7, "h={h} value={}", fit.value);
        }
    }

    #[test]
    fn bias_corrected_fit_is_exact_on_a_cubic_where_the_quadratic_is_biased() {
        let x: Vec<f64> = (0..201).map(|i| -2.0 + 4.0 * f64::from(i) / 200.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v + 0.5 * v * v + v.powi(3)).collect();
        let at = 0.3;
        let truth_first = 2.0 + at + 3.0 * at * at;
        let quadratic = gaussian_local_quadratic(&x, &y, at, 0.5).unwrap();
        let corrected = gaussian_local_quadratic_bias_corrected(&x, &y, at, 0.5, None).unwrap();
        assert!((quadratic.first_derivative - truth_first).abs() > 0.1);
        assert!((corrected.first_derivative - truth_first).abs() < 1e-9);
        assert!((corrected.second_derivative - (1.0 + 6.0 * at)).abs() < 1e-9);
        assert!((corrected.value - (1.0 + 2.0 * at + 0.5 * at * at + at.powi(3))).abs() < 1e-10);
    }

    #[test]
    fn adjusted_local_variance_degrees_of_freedom_respect_treatment_units() {
        let x: Vec<f64> = (-100..=100).map(|i| f64::from(i) / 50.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, x)| 1.0 + 2.0 * x + 0.5 * x * x + (i as f64 * 0.73).sin() * 0.1)
            .collect();
        let fit = |scale: f64| {
            let x: Vec<f64> = x.iter().map(|x| x * scale).collect();
            gaussian_local_quadratic_adjusted_influence_prechecked(
                &mut LocalQuadraticWorkspace::default(),
                &x,
                &y,
                0.3 * scale,
                0.5 * scale,
            )
            .unwrap()
        };
        let original = fit(1.0);
        for scale in [1e-6, 1e8] {
            let scaled = fit(scale);
            assert!((scaled.point.value - original.point.value).abs() < 1e-10);
            assert!(
                (scaled.variance_degrees_of_freedom.unwrap()
                    / original.variance_degrees_of_freedom.unwrap()
                    - 1.0)
                    .abs()
                    < 1e-8
            );
        }
    }

    #[test]
    fn bias_corrected_coordinates_and_influences_ignore_a_large_response_offset() {
        // Binary fractions remain exactly representable after the 2^40 shift,
        // so any changed derivative/influence is fitting arithmetic, not input rounding.
        let x: Vec<f64> = (-40..=40).map(|i| f64::from(i) / 16.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, x)| 1.0 + 2.0 * x + x * x + f64::from(i % 3 == 0) / 8.0)
            .collect();
        let offset = 2.0_f64.powi(40);
        let shifted: Vec<f64> = y.iter().map(|y| y + offset).collect();
        let fit = |values: &[f64]| {
            gaussian_local_quadratic_bias_corrected_influence(&x, values, 0.25, 0.75, None).unwrap()
        };
        let (original, original_rows) = fit(&y);
        let (translated, translated_rows) = fit(&shifted);
        assert!((translated.value - offset - original.value).abs() < 0.0003);
        assert!((translated.first_derivative - original.first_derivative).abs() < 1e-12);
        assert!((translated.second_derivative - original.second_derivative).abs() < 1e-12);
        assert_eq!(translated.coefficient_covariance, original.coefficient_covariance);
        assert_eq!(translated_rows, original_rows);
    }

    #[test]
    fn second_derivative_correction_is_exact_on_a_quartic_where_the_cubic_is_biased() {
        // A local cubic leaves the second-derivative bias of the quadratic at the
        // same order (the m'''' term); the quartic correction removes it.
        let x: Vec<f64> = (0..201).map(|i| -2.0 + 4.0 * f64::from(i) / 200.0).collect();
        let y: Vec<f64> = x.iter().map(|v| 1.0 + v + v.powi(4)).collect();
        let (at, h) = (0.3, 0.5);
        let truth_second = 12.0 * at * at;
        let quadratic = gaussian_local_quadratic(&x, &y, at, h).unwrap();
        let (cubic, _, _) = BiasDesign::new(&x, &y, at, h, None).fit::<4, 1>([1]).unwrap();
        let cubic_second = 2.0 * cubic[2] / (h * h);
        let corrected = gaussian_local_quadratic_bias_corrected(&x, &y, at, h, None).unwrap();
        assert!((quadratic.second_derivative - truth_second).abs() > 0.5);
        assert!((cubic_second - truth_second).abs() > 0.5);
        assert!((corrected.second_derivative - truth_second).abs() < 1e-8);
        assert!((corrected.value - (1.0 + at + at.powi(4))).abs() < 1e-10);
    }

    /// Unscaled Gaussian-kernel local polynomial coefficients on (x − at)^k.
    fn unscaled_fit<const N: usize>(x: &[f64], y: &[f64], at: f64, h: f64) -> [f64; N] {
        let mut gram = [[0.0; N]; N];
        let mut rhs = [0.0; N];
        for (&xi, &yi) in x.iter().zip(y) {
            let dx = xi - at;
            let w = (-0.5 * (dx / h).powi(2)).exp();
            let row: [f64; N] = std::array::from_fn(|k| dx.powi(i32::try_from(k).unwrap()));
            for j in 0..N {
                rhs[j] += w * row[j] * yi;
                for k in 0..N {
                    gram[j][k] += w * row[j] * row[k];
                }
            }
        }
        let inv = inverse_small(gram).unwrap();
        std::array::from_fn(|j| (0..N).map(|k| inv[j][k] * rhs[k]).sum())
    }

    #[test]
    fn bias_corrected_fit_equals_the_two_step_correction_at_rho_one() {
        // CCT two-step: fit the higher-order coefficients at pilot bandwidth
        // b = h, remove their contribution, refit the quadratic. At ρ = 1 this is
        // the higher-order fit: cubic for the first derivative, quartic for the
        // level and the second derivative.
        let x: Vec<f64> = (0..301).map(|i| -3.0 + 6.0 * f64::from(i) / 300.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, v)| v.sin() * 2.0 + 0.3 * (1.9 * i as f64).cos())
            .collect();
        let (at, h) = (0.4, 0.6);
        let corrected = gaussian_local_quadratic_bias_corrected(&x, &y, at, h, None).unwrap();
        let cubic = unscaled_fit::<4>(&x, &y, at, h);
        let adjusted: Vec<f64> =
            x.iter().zip(&y).map(|(xi, yi)| yi - cubic[3] * (xi - at).powi(3)).collect();
        let two_step = gaussian_local_quadratic(&x, &adjusted, at, h).unwrap();
        assert!((two_step.first_derivative - corrected.first_derivative).abs() < 1e-8);
        let quartic = unscaled_fit::<5>(&x, &y, at, h);
        let adjusted: Vec<f64> = x
            .iter()
            .zip(&y)
            .map(|(xi, yi)| yi - quartic[3] * (xi - at).powi(3) - quartic[4] * (xi - at).powi(4))
            .collect();
        let two_step = gaussian_local_quadratic(&x, &adjusted, at, h).unwrap();
        assert!((two_step.second_derivative - corrected.second_derivative).abs() < 1e-7);
        assert!((two_step.value - corrected.value).abs() < 1e-9);
        assert!(corrected.robust_first_derivative_standard_error > 0.0);
        assert!(corrected.robust_second_derivative_standard_error > 0.0);
        let covariance = corrected.coefficient_covariance;
        let standard_errors = [
            corrected.robust_standard_error,
            corrected.robust_first_derivative_standard_error,
            corrected.robust_second_derivative_standard_error,
        ];
        for a in 0..3 {
            assert!((covariance[a][a].sqrt() - standard_errors[a]).abs() < 1e-12);
            for b in 0..3 {
                assert!((covariance[a][b] - covariance[b][a]).abs() < 1e-18);
            }
        }
    }

    #[test]
    fn plugin_level_standard_error_matches_the_sandwich_not_the_bread() {
        // Homoskedastic noise: the plug-in sandwich and the influence-based robust
        // standard error estimate the same quantity and must agree closely. The
        // bread-only form `sigma^2 (X'WX)^-1` is systematically wider.
        let x: Vec<f64> = (0..500).map(|i| -2.0 + 4.0 * f64::from(i) / 499.0).collect();
        let y: Vec<f64> =
            x.iter().enumerate().map(|(i, v)| 1.0 + 2.0 * v + 0.2 * (i as f64).sin()).collect();
        let fit = gaussian_local_quadratic_influence(&x, &y, 0.0, 0.5).unwrap();
        let plugin = fit.point.standard_error;
        let robust = fit.robust_standard_error;
        assert!(plugin > 0.0 && robust > 0.0);
        assert!(
            (plugin - robust).abs() / robust < 0.05,
            "plugin={plugin} robust={robust} — sandwich and robust SEs should agree"
        );
    }

    #[test]
    fn derivative_robust_standard_errors_use_rowwise_squared_residuals() {
        // Deliberately heteroskedastic residuals. A common sigma² multiplied by
        // X'W²X is not the Eicker-White meat for a derivative; every row must
        // carry its own residual².
        let x: Vec<f64> = (0..401).map(|i| -2.0 + 4.0 * f64::from(i) / 400.0).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, value)| {
                let scale = 0.02 + value.abs();
                1.0 + 2.0 * value + scale * (1.7 * i as f64).sin()
            })
            .collect();
        let at = 0.1;
        let bandwidth = 0.65;
        let fit = gaussian_local_quadratic_influence(&x, &y, at, bandwidth).unwrap();

        let mut gram = [[0.0; 3]; 3];
        for &xi in &x {
            let dx = xi - at;
            let w = (-0.5 * (dx / bandwidth).powi(2)).exp();
            let row = [1.0, dx, dx * dx];
            for j in 0..3 {
                for k in 0..3 {
                    gram[j][k] += w * row[j] * row[k];
                }
            }
        }
        let inverse = inverse_3x3(gram).unwrap();
        let beta = [fit.point.value, fit.point.first_derivative, fit.point.second_derivative / 2.0];
        let mut first_ss = 0.0;
        let mut second_ss = 0.0;
        for (&xi, &yi) in x.iter().zip(&y) {
            let dx = xi - at;
            let w = (-0.5 * (dx / bandwidth).powi(2)).exp();
            let row = [1.0, dx, dx * dx];
            let residual = yi - row.iter().zip(beta).map(|(a, b)| a * b).sum::<f64>();
            let first_hat = inverse[1].iter().zip(row).map(|(a, b)| a * b).sum::<f64>();
            let second_hat = inverse[2].iter().zip(row).map(|(a, b)| a * b).sum::<f64>();
            first_ss += (w * first_hat * residual).powi(2);
            second_ss += (2.0 * w * second_hat * residual).powi(2);
        }
        assert!((fit.robust_first_derivative_standard_error - first_ss.sqrt()).abs() < 1e-12);
        assert!((fit.robust_second_derivative_standard_error - second_ss.sqrt()).abs() < 1e-12);
        assert!(
            (fit.robust_first_derivative_standard_error
                - fit.point.first_derivative_standard_error)
                .abs()
                > 1e-5,
            "heteroskedastic robust SE must not collapse to the common-sigma plug-in"
        );
        // The joint covariance diagonal reproduces the three robust SEs exactly,
        // and it is symmetric: it is the same Σ_i ψ_i ψ_iᵀ read on its diagonal.
        let cov = fit.coefficient_covariance;
        assert!((cov[0][0].sqrt() - fit.robust_standard_error).abs() < 1e-12);
        assert!((cov[1][1].sqrt() - fit.robust_first_derivative_standard_error).abs() < 1e-12);
        assert!((cov[2][2].sqrt() - fit.robust_second_derivative_standard_error).abs() < 1e-12);
        for a in 0..3 {
            for b in 0..3 {
                assert!((cov[a][b] - cov[b][a]).abs() < 1e-18, "covariance must be symmetric");
            }
        }
        // A positive-definite window has a nonzero level/slope cross-covariance;
        // the diagonal-only SEs would discard it.
        assert!(cov[0][1].abs() > 0.0, "level/slope cross-covariance must be retained");
    }

    #[test]
    fn local_quadratic_refuses_a_window_without_enough_effective_weight() {
        let x = vec![-10.0, 0.0, 10.0];
        let y = vec![1.0, 2.0, 3.0];
        assert!(gaussian_local_quadratic_influence(&x, &y, 0.0, 0.05).is_err());
    }

    #[test]
    fn local_quadratic_influences_are_centered_and_finite() {
        let x: Vec<f64> = (0..101).map(|i| -2.0 + 4.0 * f64::from(i) / 100.0).collect();
        let y: Vec<f64> =
            x.iter().enumerate().map(|(i, value)| 1.0 + value + 0.1 * (i as f64).sin()).collect();
        let fit = gaussian_local_quadratic_influence(&x, &y, 0.0, 0.5).unwrap();
        assert_eq!(fit.influences.len(), x.len());
        assert!(fit.robust_standard_error.is_finite() && fit.robust_standard_error > 0.0);
        assert!(fit.influences.iter().sum::<f64>().abs() < 1e-10);
    }
    #[test]
    fn low_rank_quadratic_traces_match_an_independent_dense_matrix() {
        for n in [1_usize, 3, 8] {
            for rank in [0_usize, 1, 3] {
                let diagonal: Vec<f64> = (0..n).map(|i| 0.2 + i as f64 / 7.0).collect();
                let basis: Vec<f64> = (0..n * rank).map(|i| (i as f64 + 0.3).sin()).collect();
                let mut core = vec![0.0; rank * rank];
                for j in 0..rank {
                    for k in 0..rank {
                        core[j * rank + k] = ((j + k) as f64 + 0.7).cos();
                    }
                }
                let mut dense = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut value = if i == j { diagonal[i] } else { 0.0 };
                        for a in 0..rank {
                            for b in 0..rank {
                                value +=
                                    basis[i * rank + a] * core[a * rank + b] * basis[j * rank + b];
                            }
                        }
                        dense[i * n + j] = value;
                    }
                }
                let trace: f64 = (0..n).map(|i| dense[i * n + i]).sum();
                let square: f64 = (0..n * n).map(|i| dense[i] * dense[(i % n) * n + i / n]).sum();
                let actual =
                    diagonal_low_rank_quadratic_traces(&diagonal, &basis, &core, rank).unwrap();
                assert!((actual.0 - trace).abs() < 1e-12);
                assert!((actual.1 - square).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn low_rank_quadratic_refuses_invalid_shapes_asymmetry_and_nonfinite_values() {
        assert!(diagonal_low_rank_quadratic_traces(&[], &[], &[], 0).is_err());
        assert!(diagonal_low_rank_quadratic_traces(&[1.0], &[1.0], &[1.0; 4], 2).is_err());
        assert!(
            diagonal_low_rank_quadratic_traces(&[1.0], &[1.0, 2.0], &[1.0, 0.5, 0.0, 1.0], 2)
                .is_err()
        );
        assert!(diagonal_low_rank_quadratic_traces(&[f64::NAN], &[], &[], 0).is_err());
    }

    #[test]
    fn adjusted_local_influence_recovers_fixed_design_sampling_variance() {
        // Summing over orthonormal unit-noise vectors evaluates the exact
        // expectation of every quadratic variance estimator under Cov(e)=I.
        let x: Vec<f64> = (0..31).map(|i| -2.0 + 4.0 * f64::from(i) / 30.0).collect();
        let mut expected = 0.0;
        let mut corrected = 0.0;
        let mut raw = 0.0;
        let mut columns = Vec::new();
        let mut df = 0.0;
        let mut workspace = LocalQuadraticWorkspace::default();
        for j in 0..x.len() {
            let mut y = vec![0.0; x.len()];
            y[j] = 1.0;
            let original = gaussian_local_quadratic_influence(&x, &y, 0.7, 0.5).unwrap();
            let adjusted = gaussian_local_quadratic_adjusted_influence_prechecked(
                &mut workspace,
                &x,
                &y,
                0.7,
                0.5,
            )
            .unwrap();
            assert_eq!(original.point, adjusted.point);
            expected += adjusted.point.value.powi(2);
            corrected += adjusted.robust_standard_error.powi(2);
            raw += original.robust_standard_error.powi(2);
            df = adjusted.variance_degrees_of_freedom.unwrap();
            columns.push(adjusted.influences);
        }
        // Independent dense reference: columns contain D^(1/2)(I-S)e_j,
        // so their pairwise products form the variance quadratic form A.
        let trace_square: f64 = columns
            .iter()
            .flat_map(|a| {
                columns
                    .iter()
                    .map(move |b| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>().powi(2))
            })
            .sum();
        assert!((df - corrected * corrected / trace_square).abs() < 1e-10);
        assert!((corrected - expected).abs() < 1e-12);
        assert!(raw < expected, "raw fitted residuals understate the variance");
    }

    #[test]
    fn weighted_local_quadratic_matches_repeated_rows() {
        let x: Vec<f64> = (0..30).map(|i| f64::from(i) / 10.0).collect();
        let y: Vec<f64> = x.iter().map(|v| v.sin()).collect();
        let weights: Vec<f64> = (0..30).map(|i| f64::from(i % 3)).collect();
        let mut xr = Vec::new();
        let mut yr = Vec::new();
        for i in 0..30 {
            for _ in 0..i % 3 {
                xr.push(x[i]);
                yr.push(y[i]);
            }
        }
        let a = gaussian_local_quadratic_weighted(&x, &y, 1.2, 0.6, &weights).unwrap();
        let b = gaussian_local_quadratic(&xr, &yr, 1.2, 0.6).unwrap();
        assert!((a.first_derivative - b.first_derivative).abs() < 1e-12);
        assert!((a.second_derivative - b.second_derivative).abs() < 1e-12);
    }
}
