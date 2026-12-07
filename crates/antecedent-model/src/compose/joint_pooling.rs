//! Joint partial pooling of related mechanisms over an ordered coordinate vector.
//!
//! The scalar route of [`super::pooling`] shrinks each parameter on its own from its reported
//! variance. Here the contexts are pooled together over `d` coordinates: the context's estimate
//! is a vector `y_u` with a within-context covariance `V_u`, the true parameter vectors of the
//! contexts are exchangeable draws around a common mean with a *declared* between-context
//! covariance `T`:
//!
//! ```text
//! y_u | theta_u ~ Normal(theta_u, V_u)         (V_u known)
//! theta_u | mu  ~ Normal(mu, T)                (T declared; zero is complete pooling)
//! mu            ~ flat                         (parent and children exchangeable)
//! mu            ~ Normal(y_0, V_0)             (children around the parent)
//! ```
//!
//! This is the multivariate normal hierarchical model with known covariances (Lindley and Smith,
//! 1972; Gelman et al., *Bayesian Data Analysis*, 3rd ed., chapter 5; the fixed-covariance case of
//! multivariate random-effects meta-analysis, van Houwelingen et al. 2002, Jackson et al. 2011).
//! With `S_u = V_u + T`, `B_u = T S_u^-1` and `Lambda = sum_u S_u^-1 (+ V_0^-1)` the posterior is
//! exact given `T` and the `V_u`:
//!
//! ```text
//! mu_hat                    = Lambda^-1 ( sum_u S_u^-1 y_u (+ V_0^-1 y_0) )
//! m_u                       = B_u y_u + (I - B_u) mu_hat
//! Cov(theta_u | y)          = B_u V_u + (I - B_u) Lambda^-1 (I - B_u)'
//! Cov(theta_u, theta_w | y) = (I - B_u) Lambda^-1 (I - B_w)'           (u != w)
//! ```
//!
//! The between-context covariance is one of two things here, and they are different claims. A
//! [`JointBetween::Fixed`] matrix is a declaration and the posterior is exact given it. A
//! [`JointBetween::EstimatedDiagonal`] covariance is a plug-in: each coordinate's `tau_k^2` is the
//! scalar REML or DerSimonian-Laird estimate of that coordinate alone and `T` is their diagonal;
//! it assumes no between-context correlation and carries no uncertainty of its own. Uncertainty
//! over `T` is not represented.
//!
//! A matrix is validated for shape, finiteness, symmetry and positive semidefiniteness and then
//! used as it is; a matrix that must be inverted and cannot be is refused. Nothing is regularized.
//!
//! [`joint_posterior_rows`] represents the Gaussian posterior by moment-matched rows whose sample
//! mean and `1/n` sample covariance are the posterior mean and covariance.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_kernels::standard_normal;
use antecedent_stats::covariance::symmetric_eigen;
use antecedent_stats::gram::{chol_solve, cholesky_spd};
use antecedent_stats::synthesis::{
    SynthesisError, random_effects_dersimonian_laird, random_effects_reml,
};
use thiserror::Error;

use super::pooling::Exchangeability;
use super::{COMPOSITION_STREAM_DOMAIN, noise_stream_index};

const SYMMETRY_RELATIVE_TOLERANCE: f64 = 1e-12;
const PSD_RELATIVE_TOLERANCE: f64 = 1e-10;
/// Stream role of the standard normal rows behind a joint law.
const JOINT_LAW_ROLE: u64 = 7;
/// Rows between two cancellation polls.
const POLL_ROWS: usize = 1024;

/// Why a joint pooling or a joint law was refused.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum JointPoolingError {
    /// A vector or matrix does not have the dimension of the declared coordinates.
    #[error("{0} does not have the dimension of the declared coordinates")]
    Shape(&'static str),
    /// A covariance or estimate has a non-finite entry.
    #[error("{0} has a non-finite entry")]
    NonFinite(&'static str),
    /// A covariance is not symmetric.
    #[error("{what} is not symmetric (largest asymmetry {asymmetry})")]
    NotSymmetric {
        /// Which matrix.
        what: &'static str,
        /// Largest `|a_ij - a_ji|`.
        asymmetry: f64,
    },
    /// A covariance has a materially negative eigenvalue.
    #[error("{what} is not positive semidefinite (smallest eigenvalue {min_eigenvalue})")]
    NotPositiveSemidefinite {
        /// Which matrix.
        what: &'static str,
        /// Smallest eigenvalue.
        min_eigenvalue: f64,
    },
    /// A matrix that must be inverted is singular.
    #[error("{0} is singular where its inverse is required")]
    Singular(&'static str),
    /// Fewer exchangeable contexts than pooling needs (two).
    #[error("joint partial pooling needs at least two exchangeable contexts, got {got}")]
    TooFewUnits {
        /// Exchangeable contexts supplied.
        got: usize,
    },
    /// A scalar estimator of the diagonal between-context covariance refused.
    #[error(transparent)]
    Estimation(#[from] SynthesisError),
    /// A joint law was asked with too few rows or of an empty selection.
    #[error("invalid joint law request: {0}")]
    Draws(&'static str),
    /// A numerical failure.
    #[error("numerical failure: {0}")]
    Numerical(&'static str),
    /// Cancellation was observed at a work boundary.
    #[error("joint pooling cancelled")]
    Cancelled,
}

/// One context as pooling input: its estimate vector and its within-context covariance, both over
/// the declared coordinates in order.
#[derive(Clone, Debug, PartialEq)]
pub struct JointUnit {
    /// The fitted parameter vector, length `d`.
    pub estimate: Vec<f64>,
    /// Row-major `d x d` covariance of the estimate.
    pub within: Vec<f64>,
}

/// The scalar estimator of one diagonal entry of an estimated between-context covariance.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiagonalEstimator {
    /// Restricted maximum likelihood.
    Reml,
    /// `DerSimonian`-Laird method of moments.
    DerSimonianLaird,
}

/// How the between-context covariance is obtained. Fixed, estimated and uncertain covariance are
/// different claims; only the first two are represented.
#[derive(Clone, Debug, PartialEq)]
pub enum JointBetween {
    /// A declared row-major `d x d` covariance.
    Fixed(Vec<f64>),
    /// A diagonal covariance whose entries are the scalar estimates of each coordinate.
    EstimatedDiagonal(DiagonalEstimator),
}

/// The joint posterior of the exchangeable contexts.
#[derive(Clone, Debug, PartialEq)]
pub struct JointPooled {
    /// Number of coordinates.
    pub dimension: usize,
    /// Number of exchangeable contexts (the parent included under
    /// [`Exchangeability::ParentAndChildren`], the children only otherwise).
    pub units: usize,
    /// The exchangeability assumed.
    pub exchangeability: Exchangeability,
    /// The between-context covariance used (`d x d`).
    pub between: Vec<f64>,
    /// Posterior mean of the common mean, length `d`.
    pub common_mean: Vec<f64>,
    /// Posterior covariance of the common mean, `d x d`.
    pub common_mean_covariance: Vec<f64>,
    /// `B_u` of every exchangeable context in order, each `d x d`.
    pub own_weights: Vec<Vec<f64>>,
    /// Posterior means, `units x d` row-major.
    pub means: Vec<f64>,
    /// The joint posterior covariance of every exchangeable context's parameters,
    /// `(units * d)` square, context-major then coordinate.
    pub joint_covariance: Vec<f64>,
}

impl JointPooled {
    /// Total dimension of the joint posterior, `units * d`.
    #[must_use]
    pub const fn total_dimension(&self) -> usize {
        self.units * self.dimension
    }

    /// The posterior mean and covariance of the contexts `selection` (in that order): a Gaussian
    /// marginal is the corresponding sub-vector and sub-matrix.
    ///
    /// # Errors
    /// An empty selection or a context that is not in the pooling.
    pub fn marginal(&self, selection: &[usize]) -> Result<(Vec<f64>, Vec<f64>), JointPoolingError> {
        if selection.is_empty() || selection.iter().any(|u| *u >= self.units) {
            return Err(JointPoolingError::Draws("a context outside the pooling or none selected"));
        }
        let d = self.dimension;
        let total = self.total_dimension();
        let k = selection.len() * d;
        let mut mean = Vec::with_capacity(k);
        let mut index = Vec::with_capacity(k);
        for &u in selection {
            for c in 0..d {
                mean.push(self.means[u * d + c]);
                index.push(u * d + c);
            }
        }
        let mut cov = vec![0.0; k * k];
        for (a, &ia) in index.iter().enumerate() {
            for (b, &ib) in index.iter().enumerate() {
                cov[a * k + b] = self.joint_covariance[ia * total + ib];
            }
        }
        Ok((mean, cov))
    }
}

// ------------------------------------------------------------------ small dense helpers

fn matmul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for l in 0..k {
            let ail = a[i * k + l];
            if ail != 0.0 {
                for j in 0..m {
                    out[i * m + j] += ail * b[l * m + j];
                }
            }
        }
    }
    out
}

fn transpose(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            out[j * n + i] = a[i * m + j];
        }
    }
    out
}

fn matvec(a: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum()).collect()
}

fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = a.to_vec();
    for i in 0..n {
        for j in (i + 1)..n {
            let mean = 0.5 * (a[i * n + j] + a[j * n + i]);
            out[i * n + j] = mean;
            out[j * n + i] = mean;
        }
    }
    out
}

fn identity_minus(a: &[f64], n: usize) -> Vec<f64> {
    let mut out: Vec<f64> = a.iter().map(|v| -v).collect();
    for i in 0..n {
        out[i * n + i] += 1.0;
    }
    out
}

/// The inverse of a symmetric positive definite matrix by its Cholesky factor.
fn spd_inverse(a: &[f64], n: usize, what: &'static str) -> Result<Vec<f64>, JointPoolingError> {
    let l = cholesky_spd(&symmetrized(a, n), n).ok_or(JointPoolingError::Singular(what))?;
    let mut inverse = vec![0.0; n * n];
    let mut unit = vec![0.0; n];
    for c in 0..n {
        unit.fill(0.0);
        unit[c] = 1.0;
        let column = chol_solve(&l, n, &unit).ok_or(JointPoolingError::Singular(what))?;
        for r in 0..n {
            inverse[r * n + c] = column[r];
        }
    }
    Ok(symmetrized(&inverse, n))
}

/// Validate one covariance: dimension, finiteness, symmetry, positive semidefiniteness.
///
/// # Errors
/// The first defect found; the matrix is never repaired.
pub fn check_joint_covariance(
    matrix: &[f64],
    d: usize,
    what: &'static str,
) -> Result<(), JointPoolingError> {
    if d == 0 || d.checked_mul(d) != Some(matrix.len()) {
        return Err(JointPoolingError::Shape(what));
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(JointPoolingError::NonFinite(what));
    }
    let scale = matrix.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut asymmetry = 0.0_f64;
    for i in 0..d {
        for j in (i + 1)..d {
            asymmetry = asymmetry.max((matrix[i * d + j] - matrix[j * d + i]).abs());
        }
    }
    if asymmetry > SYMMETRY_RELATIVE_TOLERANCE * scale.max(f64::MIN_POSITIVE) {
        return Err(JointPoolingError::NotSymmetric { what, asymmetry });
    }
    let (values, _) = symmetric_eigen(&symmetrized(matrix, d), d)
        .map_err(|_| JointPoolingError::Numerical("eigendecomposition of a covariance"))?;
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min < -PSD_RELATIVE_TOLERANCE * max.max(f64::MIN_POSITIVE) {
        return Err(JointPoolingError::NotPositiveSemidefinite { what, min_eigenvalue: min });
    }
    Ok(())
}

fn check_unit(unit: &JointUnit, d: usize) -> Result<(), JointPoolingError> {
    if unit.estimate.len() != d {
        return Err(JointPoolingError::Shape("an estimate vector"));
    }
    if unit.estimate.iter().any(|v| !v.is_finite()) {
        return Err(JointPoolingError::NonFinite("an estimate vector"));
    }
    check_joint_covariance(&unit.within, d, "a within-context covariance")
}

fn poll(ctx: &ExecutionContext) -> Result<(), JointPoolingError> {
    if ctx.cancellation.is_cancelled() { Err(JointPoolingError::Cancelled) } else { Ok(()) }
}

/// The between-context covariance of a treatment over the exchangeable contexts.
fn between_matrix(
    between: &JointBetween,
    units: &[&JointUnit],
    d: usize,
) -> Result<Vec<f64>, JointPoolingError> {
    match between {
        JointBetween::Fixed(t) => {
            check_joint_covariance(t, d, "the between-context covariance")?;
            Ok(t.clone())
        }
        JointBetween::EstimatedDiagonal(estimator) => {
            let mut t = vec![0.0; d * d];
            for k in 0..d {
                let y: Vec<f64> = units.iter().map(|u| u.estimate[k]).collect();
                let v: Vec<f64> = units.iter().map(|u| u.within[k * d + k]).collect();
                let tau_squared = match estimator {
                    DiagonalEstimator::Reml => random_effects_reml(&y, &v)?.tau_squared,
                    DiagonalEstimator::DerSimonianLaird => {
                        random_effects_dersimonian_laird(&y, &v)?.tau_squared
                    }
                };
                t[k * d + k] = tau_squared;
            }
            Ok(t)
        }
    }
}

/// Jointly pool a parent and its specializations over `d` coordinates.
///
/// # Errors
/// A dimension, finiteness, symmetry or semidefiniteness defect of an input, fewer than two
/// exchangeable contexts, a matrix that must be inverted and is singular (`V_u + T`, the prior
/// covariance of the common mean, the precision of the common mean), a refusal of a scalar
/// estimator of an estimated diagonal, or cancellation.
pub fn pool_joint(
    parent: &JointUnit,
    children: &[JointUnit],
    exchangeability: Exchangeability,
    between: &JointBetween,
    ctx: &ExecutionContext,
) -> Result<JointPooled, JointPoolingError> {
    poll(ctx)?;
    let d = parent.estimate.len();
    if d == 0 {
        return Err(JointPoolingError::Shape("an estimate vector"));
    }
    check_unit(parent, d)?;
    for child in children {
        check_unit(child, d)?;
    }
    let all: Vec<&JointUnit> = std::iter::once(parent).chain(children.iter()).collect();
    let (units, prior): (&[&JointUnit], Option<&JointUnit>) = match exchangeability {
        Exchangeability::ParentAndChildren => (&all[..], None),
        Exchangeability::ChildrenAroundParent => (&all[1..], Some(parent)),
    };
    if units.len() < 2 {
        return Err(JointPoolingError::TooFewUnits { got: units.len() });
    }
    let t = between_matrix(between, units, d)?;

    let mut sinv: Vec<Vec<f64>> = Vec::with_capacity(units.len());
    for unit in units {
        poll(ctx)?;
        let s: Vec<f64> = unit.within.iter().zip(&t).map(|(v, t)| v + t).collect();
        sinv.push(spd_inverse(
            &s,
            d,
            "the within-context covariance plus the between-context covariance",
        )?);
    }
    let mut lambda = vec![0.0; d * d];
    let mut rhs = vec![0.0; d];
    for (inverse, unit) in sinv.iter().zip(units) {
        for (l, v) in lambda.iter_mut().zip(inverse) {
            *l += v;
        }
        for (r, v) in rhs.iter_mut().zip(matvec(inverse, &unit.estimate, d)) {
            *r += v;
        }
    }
    if let Some(prior) = prior {
        let v0 = spd_inverse(&prior.within, d, "the prior covariance of the common mean")?;
        for (l, v) in lambda.iter_mut().zip(&v0) {
            *l += v;
        }
        for (r, v) in rhs.iter_mut().zip(matvec(&v0, &prior.estimate, d)) {
            *r += v;
        }
    }
    let mu_covariance = spd_inverse(&lambda, d, "the precision of the common mean")?;
    let mu = matvec(&mu_covariance, &rhs, d);

    let n = units.len();
    let total = n * d;
    let mut own_weights = Vec::with_capacity(n);
    let mut gaps = Vec::with_capacity(n);
    let mut means = vec![0.0; total];
    for (u, (unit, inverse)) in units.iter().zip(&sinv).enumerate() {
        poll(ctx)?;
        let b = matmul(&t, inverse, d, d, d);
        let g = identity_minus(&b, d);
        let by = matvec(&b, &unit.estimate, d);
        let gm = matvec(&g, &mu, d);
        for c in 0..d {
            means[u * d + c] = by[c] + gm[c];
        }
        own_weights.push(b);
        gaps.push(g);
    }
    let mut joint = vec![0.0; total * total];
    for u in 0..n {
        poll(ctx)?;
        let left = matmul(&gaps[u], &mu_covariance, d, d, d);
        for w in u..n {
            let mut block = matmul(&left, &transpose(&gaps[w], d, d), d, d, d);
            if u == w {
                let own = matmul(&own_weights[u], &units[u].within, d, d, d);
                for (b, o) in block.iter_mut().zip(&own) {
                    *b += o;
                }
                block = symmetrized(&block, d);
            }
            for i in 0..d {
                for j in 0..d {
                    joint[(u * d + i) * total + (w * d + j)] = block[i * d + j];
                    joint[(w * d + j) * total + (u * d + i)] = block[i * d + j];
                }
            }
        }
    }
    Ok(JointPooled {
        dimension: d,
        units: n,
        exchangeability,
        between: t,
        common_mean: mu,
        common_mean_covariance: mu_covariance,
        own_weights,
        means,
        joint_covariance: joint,
    })
}

/// The symmetric square root of a positive semidefinite matrix and, optionally, of its inverse.
fn symmetric_root(matrix: &[f64], d: usize, inverse: bool) -> Result<Vec<f64>, JointPoolingError> {
    let (values, vectors) = symmetric_eigen(&symmetrized(matrix, d), d)
        .map_err(|_| JointPoolingError::Numerical("eigendecomposition of a covariance"))?;
    let max = values.iter().copied().fold(0.0_f64, f64::max);
    let floor = PSD_RELATIVE_TOLERANCE * max.max(f64::MIN_POSITIVE);
    let mut scaled = vec![0.0; d * d];
    for k in 0..d {
        let lambda = values[k];
        let factor = if inverse {
            if lambda <= floor {
                return Err(JointPoolingError::Draws(
                    "the standard normal rows are rank deficient; ask for more rows",
                ));
            }
            1.0 / lambda.sqrt()
        } else if lambda <= floor {
            0.0
        } else {
            lambda.sqrt()
        };
        for r in 0..d {
            scaled[r * d + k] = vectors[r * d + k] * factor;
        }
    }
    Ok(matmul(&scaled, &transpose(&vectors, d, d), d, d, d))
}

/// Rows of a Gaussian posterior, `n x d` row-major, whose sample mean is `mean` and whose `1/n`
/// sample covariance is `covariance` up to rounding.
///
/// `n` standard normal rows are drawn column by column from streams keyed by the column keys
/// (the draws of a column do not depend on the other columns), centred, whitened by their own
/// sample covariance and mapped by the symmetric square root of `covariance`, so the rows
/// represent the posterior with its covariance exactly (a singular covariance is valid).
///
/// # Errors
/// A covariance that is not valid, `n <= d` (the whitening needs a full-rank sample covariance),
/// mismatched keys, or cancellation.
pub fn joint_posterior_rows(
    mean: &[f64],
    covariance: &[f64],
    column_keys: &[String],
    n: usize,
    ctx: &ExecutionContext,
) -> Result<Vec<f64>, JointPoolingError> {
    let d = mean.len();
    if d == 0 || column_keys.len() != d {
        return Err(JointPoolingError::Draws("one key per coordinate is required"));
    }
    if n <= d {
        return Err(JointPoolingError::Draws("more rows than coordinates are required"));
    }
    if mean.iter().any(|v| !v.is_finite()) {
        return Err(JointPoolingError::NonFinite("a posterior mean"));
    }
    check_joint_covariance(covariance, d, "the joint posterior covariance")?;
    let mut z = vec![0.0; n * d];
    for (c, key) in column_keys.iter().enumerate() {
        poll(ctx)?;
        let mut rng =
            ctx.rng.stream_for(COMPOSITION_STREAM_DOMAIN, noise_stream_index(JOINT_LAW_ROLE, key));
        for r in 0..n {
            if r % POLL_ROWS == POLL_ROWS - 1 {
                poll(ctx)?;
            }
            z[r * d + c] = standard_normal(&mut rng);
        }
    }
    let count = n as f64;
    let mut centre = vec![0.0; d];
    for r in 0..n {
        for c in 0..d {
            centre[c] += z[r * d + c];
        }
    }
    for value in &mut centre {
        *value /= count;
    }
    let mut sample = vec![0.0; d * d];
    for r in 0..n {
        if r % POLL_ROWS == POLL_ROWS - 1 {
            poll(ctx)?;
        }
        for a in 0..d {
            let za = z[r * d + a] - centre[a];
            for b in 0..d {
                sample[a * d + b] += za * (z[r * d + b] - centre[b]);
            }
        }
    }
    for value in &mut sample {
        *value /= count;
    }
    let whiten = symmetric_root(&sample, d, true)?;
    let root = symmetric_root(covariance, d, false)?;
    let map = matmul(&root, &whiten, d, d, d);
    let mut rows = vec![0.0; n * d];
    let mut centred = vec![0.0; d];
    for r in 0..n {
        if r % POLL_ROWS == POLL_ROWS - 1 {
            poll(ctx)?;
        }
        for c in 0..d {
            centred[c] = z[r * d + c] - centre[c];
        }
        let x = matvec(&map, &centred, d);
        for c in 0..d {
            rows[r * d + c] = mean[c] + x[c];
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(y: &[f64], v: &[f64]) -> JointUnit {
        JointUnit { estimate: y.to_vec(), within: v.to_vec() }
    }

    #[test]
    fn two_coordinate_example_matches_the_precision_matrix_inverse() {
        let ctx = ExecutionContext::for_tests(1);
        let v = [2.0, 1.0, 1.0, 2.0];
        let parent = unit(&[1.0, 0.0], &v);
        let child = unit(&[0.0, 1.0], &v);
        let t = JointBetween::Fixed(vec![2.0, 0.0, 0.0, 2.0]);
        let pooled =
            pool_joint(&parent, &[child], Exchangeability::ParentAndChildren, &t, &ctx).unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        close(pooled.means[0], 5.0 / 6.0);
        close(pooled.means[1], 1.0 / 6.0);
        close(pooled.means[2], 1.0 / 6.0);
        close(pooled.means[3], 5.0 / 6.0);
        let total = pooled.total_dimension();
        close(pooled.joint_covariance[0], 22.0 / 15.0);
        close(pooled.joint_covariance[1], 19.0 / 30.0);
        close(pooled.joint_covariance[2], 8.0 / 15.0);
        close(pooled.joint_covariance[3], 11.0 / 30.0);
        assert_eq!(total, 4);
    }

    #[test]
    fn rows_have_the_requested_moments() {
        let ctx = ExecutionContext::for_tests(9);
        let mean = [1.0, -2.0, 0.5];
        let cov = [2.0, 0.5, 0.1, 0.5, 1.0, -0.3, 0.1, -0.3, 0.7];
        let keys: Vec<String> = (0..3).map(|c| format!("c{c}")).collect();
        let rows = joint_posterior_rows(&mean, &cov, &keys, 50, &ctx).unwrap();
        for a in 0..3 {
            let m: f64 = (0..50).map(|r| rows[r * 3 + a]).sum::<f64>() / 50.0;
            assert!((m - mean[a]).abs() < 1e-10);
            for b in 0..3 {
                let c: f64 = (0..50)
                    .map(|r| (rows[r * 3 + a] - mean[a]) * (rows[r * 3 + b] - mean[b]))
                    .sum::<f64>()
                    / 50.0;
                assert!((c - cov[a * 3 + b]).abs() < 1e-10);
            }
        }
        assert!(joint_posterior_rows(&mean, &cov, &keys, 3, &ctx).is_err());
    }
}
