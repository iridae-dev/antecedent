//! Shared building blocks: linear functionals, covariance validation, affine moments and the
//! univariate normal operations.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_kernels::{norm_cdf, norm_pdf};

use super::error::{LawForm, Operation, ResultLawError, domain, invalid, shape};
use crate::special::normal_ppf;

/// Relative tolerance on the symmetry and positive semidefiniteness of a covariance matrix: an
/// asymmetry above `COVARIANCE_TOLERANCE` times the largest entry, or an eigenvalue below
/// `-COVARIANCE_TOLERANCE` times the largest eigenvalue magnitude, is refused.
pub const COVARIANCE_TOLERANCE: f64 = 1e-9;

/// Absolute tolerance on probabilities summing to one.
pub const PROBABILITY_SUM_TOLERANCE: f64 = 1e-9;

/// A covariance whose smallest eigenvalue is at most this multiple of the largest is treated
/// as singular: it has no joint density.
pub const SINGULARITY_TOLERANCE: f64 = 1e-12;

/// A scalar linear functional `w'x + shift` of a law's coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearFunctional {
    weights: Vec<f64>,
    shift: f64,
}

impl LinearFunctional {
    /// The functional with these coefficients and constant. Refuses an empty or non-finite one.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for no coefficients or a non-finite value.
    pub fn new(weights: Vec<f64>, shift: f64) -> Result<Self, ResultLawError> {
        if weights.is_empty() {
            return Err(shape("a functional needs at least one coefficient"));
        }
        if !shift.is_finite() || weights.iter().any(|w| !w.is_finite()) {
            return Err(shape("a functional needs finite coefficients"));
        }
        Ok(Self { weights, shift })
    }

    /// The coordinate `index` of a `dimension`-dimensional law.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] when `index >= dimension`.
    pub fn coordinate(dimension: usize, index: usize) -> Result<Self, ResultLawError> {
        if index >= dimension {
            return Err(shape("a coordinate index is outside the dimension"));
        }
        let mut weights = vec![0.0; dimension];
        weights[index] = 1.0;
        Ok(Self { weights, shift: 0.0 })
    }

    /// The difference `X[plus] - X[minus]` of two coordinates of a `dimension`-dimensional law.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] when an index is outside the dimension.
    pub fn difference(dimension: usize, plus: usize, minus: usize) -> Result<Self, ResultLawError> {
        if plus >= dimension || minus >= dimension {
            return Err(shape("a coordinate index is outside the dimension"));
        }
        let mut weights = vec![0.0; dimension];
        weights[plus] += 1.0;
        weights[minus] -= 1.0;
        Ok(Self { weights, shift: 0.0 })
    }

    /// The coefficients.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The constant.
    #[must_use]
    pub const fn shift(&self) -> f64 {
        self.shift
    }

    /// The number of coordinates the functional reads.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.weights.len()
    }

    /// The value on one row of coordinates.
    pub(super) fn apply(&self, row: &[f64]) -> f64 {
        self.weights.iter().zip(row).map(|(w, x)| w * x).sum::<f64>() + self.shift
    }

    /// Refuse a functional that does not read exactly `dimension` coordinates.
    pub(super) fn check_dimension(&self, dimension: usize) -> Result<(), ResultLawError> {
        if self.weights.len() == dimension {
            Ok(())
        } else {
            Err(shape("the functional reads a different number of coordinates than the law has"))
        }
    }
}

/// A probability strictly inside `(0, 1)`.
pub(super) fn check_open_probability(operation: Operation, p: f64) -> Result<(), ResultLawError> {
    if p.is_finite() && p > 0.0 && p < 1.0 {
        Ok(())
    } else {
        Err(domain(operation, "the probability must lie strictly between 0 and 1"))
    }
}

/// A positive finite tolerance.
pub(super) fn check_tolerance(tolerance: f64) -> Result<(), ResultLawError> {
    if tolerance.is_finite() && tolerance > 0.0 {
        Ok(())
    } else {
        Err(domain(Operation::Quantile, "the tolerance must be positive and finite"))
    }
}

/// A point at which a distribution function is evaluated: any number, not `NaN`.
pub(super) fn check_point(operation: Operation, t: f64) -> Result<(), ResultLawError> {
    if t.is_nan() { Err(domain(operation, "the evaluation point is not a number")) } else { Ok(()) }
}

/// The shapes of an affine map `x -> a x + shift` from `k` coordinates to `m`.
pub(super) fn check_map(
    k: usize,
    a: &[f64],
    m: usize,
    shift: Option<&[f64]>,
) -> Result<(), ResultLawError> {
    if m == 0 || a.len() != m.checked_mul(k).ok_or_else(|| shape("the map is too large"))? {
        return Err(shape("the map must be m x k row-major with m at least one"));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err(shape("the map must be finite"));
    }
    if let Some(shift) = shift
        && (shift.len() != m || shift.iter().any(|v| !v.is_finite()))
    {
        return Err(shape("the shift must be finite with one entry per output coordinate"));
    }
    Ok(())
}

/// The mean and covariance of `a x + shift` for mean `mean` and covariance `covariance` of `x`
/// (`k` coordinates, `m` outputs). Exact: no approximation enters.
pub(super) fn affine_moments(
    mean: &[f64],
    covariance: &[f64],
    k: usize,
    a: &[f64],
    m: usize,
    shift: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let mut new_mean = vec![0.0; m];
    for r in 0..m {
        let mut s = shift.map_or(0.0, |s| s[r]);
        for c in 0..k {
            s += a[r * k + c] * mean[c];
        }
        new_mean[r] = s;
    }
    let mut ac = vec![0.0; m * k];
    for r in 0..m {
        for c in 0..k {
            let mut s = 0.0;
            for l in 0..k {
                s += a[r * k + l] * covariance[l * k + c];
            }
            ac[r * k + c] = s;
        }
    }
    let mut new_cov = vec![0.0; m * m];
    for r in 0..m {
        for q in r..m {
            let mut s = 0.0;
            for c in 0..k {
                s += ac[r * k + c] * a[q * k + c];
            }
            new_cov[r * m + q] = s;
            new_cov[q * m + r] = s;
        }
    }
    (new_mean, new_cov)
}

/// The quadratic form `w' C w`, clamped at zero (rounding can leave a tiny negative value for a
/// positive semidefinite `C`).
pub(super) fn quadratic_form(covariance: &[f64], k: usize, w: &[f64]) -> f64 {
    let mut total = 0.0;
    for r in 0..k {
        let mut row = 0.0;
        for c in 0..k {
            row += covariance[r * k + c] * w[c];
        }
        total += w[r] * row;
    }
    total.max(0.0)
}

/// The eigendecomposition of a validated covariance matrix.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Spectrum {
    dimension: usize,
    /// Eigenvalues, nondecreasing, negative rounding noise clamped to zero.
    values: Vec<f64>,
    /// Eigenvectors as the columns of a row-major matrix.
    vectors: Vec<f64>,
    nonsingular: bool,
}

impl Spectrum {
    /// Whether the covariance has full rank at [`SINGULARITY_TOLERANCE`].
    pub(super) const fn nonsingular(&self) -> bool {
        self.nonsingular
    }

    /// `out = V sqrt(Lambda) z`: a draw with this covariance from standard normals `z`.
    pub(super) fn colour(&self, z: &[f64], out: &mut [f64]) {
        let k = self.dimension;
        for r in 0..k {
            let mut s = 0.0;
            for c in 0..k {
                s += self.vectors[r * k + c] * self.values[c].sqrt() * z[c];
            }
            out[r] = s;
        }
    }

    /// The log determinant. Only meaningful when [`Self::nonsingular`].
    pub(super) fn log_determinant(&self) -> f64 {
        self.values.iter().map(|v| v.ln()).sum()
    }

    /// `d' C^{-1} d`. Only meaningful when [`Self::nonsingular`].
    pub(super) fn mahalanobis_squared(&self, d: &[f64]) -> f64 {
        let k = self.dimension;
        let mut total = 0.0;
        for c in 0..k {
            let mut projection = 0.0;
            for r in 0..k {
                projection += self.vectors[r * k + c] * d[r];
            }
            total += projection * projection / self.values[c];
        }
        total
    }
}

/// Validate a covariance matrix for `form`: finite, `k x k`, symmetric and positive
/// semidefinite within [`COVARIANCE_TOLERANCE`]. Returns the symmetrised matrix and its
/// spectrum.
pub(super) fn validate_covariance(
    form: LawForm,
    covariance: &[f64],
    k: usize,
) -> Result<(Vec<f64>, Spectrum), ResultLawError> {
    if k == 0 || covariance.len() != k.checked_mul(k).unwrap_or(usize::MAX) {
        return Err(invalid(form, "the covariance must be k x k with k at least one"));
    }
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(invalid(form, "the covariance must be finite"));
    }
    let scale = covariance.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let mut symmetric = covariance.to_vec();
    for r in 0..k {
        for c in (r + 1)..k {
            let (upper, lower) = (covariance[r * k + c], covariance[c * k + r]);
            if (upper - lower).abs() > COVARIANCE_TOLERANCE * scale.max(f64::MIN_POSITIVE) {
                return Err(invalid(form, "the covariance must be symmetric"));
            }
            let mid = 0.5 * (upper + lower);
            symmetric[r * k + c] = mid;
            symmetric[c * k + r] = mid;
        }
    }
    let (values, vectors) = crate::covariance::symmetric_eigen(&symmetric, k)
        .map_err(|_| invalid(form, "the covariance could not be decomposed"))?;
    let largest = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let smallest = values.iter().fold(f64::INFINITY, |acc, v| acc.min(*v));
    if smallest < -COVARIANCE_TOLERANCE * largest.max(f64::MIN_POSITIVE) {
        return Err(invalid(form, "the covariance must be positive semidefinite"));
    }
    let values: Vec<f64> = values.into_iter().map(|v| v.max(0.0)).collect();
    let top = values.iter().fold(0.0_f64, |acc, v| acc.max(*v));
    let bottom = values.iter().fold(f64::INFINITY, |acc, v| acc.min(*v));
    let nonsingular = top > 0.0 && bottom > SINGULARITY_TOLERANCE * top;
    Ok((symmetric, Spectrum { dimension: k, values, vectors, nonsingular }))
}

/// `P(N(mean, variance) <= t)`, with the point mass at `mean` when the variance is zero.
pub(super) fn normal_cdf(mean: f64, variance: f64, t: f64) -> f64 {
    if variance <= 0.0 {
        return if t >= mean { 1.0 } else { 0.0 };
    }
    norm_cdf((t - mean) / variance.sqrt())
}

/// The `p` quantile of `N(mean, variance)`; `p` is strictly inside `(0, 1)`.
pub(super) fn normal_quantile(mean: f64, variance: f64, p: f64) -> f64 {
    if variance <= 0.0 { mean } else { mean + variance.sqrt() * normal_ppf(p) }
}

/// The density of `N(mean, variance)` at `t`, or a refusal for a zero variance (a point mass
/// has no density).
pub(super) fn normal_density(
    form: LawForm,
    mean: f64,
    variance: f64,
    t: f64,
) -> Result<f64, ResultLawError> {
    if variance <= 0.0 {
        return Err(ResultLawError::Undefined {
            form,
            operation: Operation::Density,
            reason: "the functional has zero variance, so its law is a point mass",
        });
    }
    let sd = variance.sqrt();
    Ok(norm_pdf((t - mean) / sd) / sd)
}

/// `P(N(mean, variance) > 0)`; a zero variance is the point mass at `mean`, which exceeds zero
/// only when `mean > 0`.
pub(super) fn normal_probability_positive(mean: f64, variance: f64) -> f64 {
    if variance <= 0.0 {
        return if mean > 0.0 { 1.0 } else { 0.0 };
    }
    norm_cdf(mean / variance.sqrt())
}

/// `E[max(D, 0)]` for `D ~ N(mean, variance)`.
///
/// With `D = m + s Z` and `Z` standard normal, `D > 0` exactly when `Z > -m/s`, so
/// `E[D+] = m P(Z > -m/s) + s E[Z; Z > -m/s]`. The first probability is `Phi(m/s)` by symmetry
/// and `E[Z; Z > c] = phi(c)` (the density of `Z` is `-phi'`), which with `phi` even gives
/// `E[D+] = s phi(m/s) + m Phi(m/s)`. At `m = 0`, `s = 1` this is `phi(0) = 1/sqrt(2 pi)`. A
/// zero variance is the point mass at `m`, giving `max(m, 0)`.
pub(super) fn normal_expected_positive_part(mean: f64, variance: f64) -> f64 {
    if variance <= 0.0 {
        return mean.max(0.0);
    }
    let s = variance.sqrt();
    let z = mean / s;
    s * norm_pdf(z) + mean * norm_cdf(z)
}
