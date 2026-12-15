//! Per-observation GLM likelihood value / score / observed curvature.
//!
//! One primitive per family so Laplace and HMC share exact derivatives.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_kernels::{log_norm_cdf, log_norm_pdf, mills_left_tail, softplus};

use crate::backend::{BayesDesignRef, BayesLikelihood};
use crate::error::ProbError;
use crate::prior::{CoefficientPrecision, GaussianCoefficientPrior};

/// Per-observation log-likelihood contribution and derivatives w.r.t. linear predictor `η`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LikelihoodTerms {
    /// Weighted log-likelihood contribution (constants in β may be omitted).
    pub log_value: f64,
    /// Weighted score `∂ℓ/∂η`.
    pub score_eta: f64,
    /// Weighted observed negative curvature `−∂²ℓ/∂η²` (≥ 0 for proper GLMs).
    pub neg_hessian_eta: f64,
}

/// Poisson log-link terms. Uncapped `μ = exp(η)`; overflows return [`ProbError::Numerical`].
///
/// # Errors
///
/// Non-finite Poisson rate or weighted likelihood derivatives.
pub fn poisson_terms(y: f64, eta: f64, weight: f64) -> Result<LikelihoodTerms, ProbError> {
    let mu = eta.exp();
    if !mu.is_finite() {
        return Err(ProbError::Numerical { message: "Poisson rate overflow".into() });
    }
    let terms = LikelihoodTerms {
        log_value: weight * (y * eta - mu),
        score_eta: weight * (y - mu),
        neg_hessian_eta: weight * mu,
    };
    if !terms.log_value.is_finite()
        || !terms.score_eta.is_finite()
        || !terms.neg_hessian_eta.is_finite()
    {
        return Err(ProbError::Numerical { message: "non-finite Poisson likelihood terms".into() });
    }
    Ok(terms)
}

/// Bernoulli logit terms.
#[must_use]
pub fn logit_terms(y: f64, eta: f64, weight: f64) -> LikelihoodTerms {
    let (score_eta, neg_hessian_eta, _) = logit_derivatives(y, eta, weight);
    LikelihoodTerms { log_value: logit_log_value(y, eta, weight), score_eta, neg_hessian_eta }
}

fn logit_log_value(y: f64, eta: f64, weight: f64) -> f64 {
    -weight * (y * softplus(-eta) + (1.0 - y) * softplus(eta))
}

/// Log density once the Bernoulli response has been validated.
pub(crate) fn binary_logit_log_value(y: f64, eta: f64, weight: f64) -> f64 {
    if !eta.is_finite() {
        // With an infinite predictor the zero term can multiply an infinite softplus.
        return logit_log_value(y, eta, weight);
    }
    let signed_eta = if y.to_bits() == 1.0_f64.to_bits() { -eta } else { eta };
    -weight * softplus(signed_eta)
}

/// Score, observed curvature and fitted probability of one Bernoulli-logit row.
///
/// The log-density's two `softplus` evaluations are not part of either derivative.
/// Derivative sweeps also reuse the probability for separation checks.
fn logit_derivatives(y: f64, eta: f64, weight: f64) -> (f64, f64, f64) {
    let tail = (-eta.abs()).exp();
    let denominator = 1.0 + tail;
    let (mu, complement) = if eta >= 0.0 {
        (1.0 / denominator, tail / denominator)
    } else {
        (tail / denominator, 1.0 / denominator)
    };
    (weight * (y * complement - (1.0 - y) * mu), weight * (tail / denominator / denominator), mu)
}

/// Gaussian identity-link terms with residual precision `inv_sigma2`.
#[must_use]
pub fn gaussian_terms(y: f64, eta: f64, weight: f64, inv_sigma2: f64) -> LikelihoodTerms {
    let resid = y - eta;
    LikelihoodTerms {
        log_value: weight * (-0.5 * inv_sigma2 * resid * resid),
        score_eta: weight * resid * inv_sigma2,
        neg_hessian_eta: weight * inv_sigma2,
    }
}

/// Bernoulli probit terms using observed Hessian (Mills-ratio form).
///
/// # Errors
///
/// Non-finite Mills ratio / curvature in pathological inputs.
pub fn probit_terms(y: f64, eta: f64, weight: f64) -> Result<LikelihoodTerms, ProbError> {
    let sign = if y > 0.5 { 1.0 } else { -1.0 };
    let x = sign * eta;
    let log_cdf = log_norm_cdf(x);
    let (ratio, curvature) = if x <= -8.0 {
        let (ratio, delta) = mills_left_tail(-x);
        (ratio, ratio * delta)
    } else {
        let ratio = (log_norm_pdf(x) - log_cdf).exp();
        (ratio, ratio * (ratio + x))
    };
    let terms = LikelihoodTerms {
        log_value: weight * log_cdf,
        score_eta: weight * sign * ratio,
        neg_hessian_eta: weight * curvature,
    };
    if !terms.log_value.is_finite()
        || !terms.score_eta.is_finite()
        || !terms.neg_hessian_eta.is_finite()
    {
        return Err(ProbError::Numerical { message: "non-finite probit likelihood terms".into() });
    }
    Ok(terms)
}

#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
)]
pub(crate) fn validate_design(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
) -> Result<(), ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    if design.y.len() != nrows {
        return Err(ProbError::Shape { message: "y length != nrows" });
    }
    if design.x_colmajor.len() < nrows.saturating_mul(ncols) {
        return Err(ProbError::Shape { message: "X buffer too short" });
    }
    if nrows == 0 || ncols == 0 {
        return Err(ProbError::Shape { message: "empty design" });
    }
    let x_len = nrows.saturating_mul(ncols);
    // Check cancellation at the same boundaries as the scalar scan.
    // Every invalid entry in one chunk has the same refusal, so the
    // reduction within that chunk can inspect several words at once.
    for block in design.x_colmajor[..x_len].chunks(4096) {
        if antecedent_core::numerical_admission::is_cancelled() {
            return Err(ProbError::Admission(
                antecedent_core::execution::AdmissionError::Cancelled,
            ));
        }
        let mut finite = true;
        for value in block {
            finite &= value.is_finite();
        }
        if !finite {
            return Err(ProbError::Shape { message: "X must be finite" });
        }
    }
    for (index, &yi) in design.y.iter().enumerate() {
        if index % 4096 == 0 && antecedent_core::numerical_admission::is_cancelled() {
            return Err(ProbError::Admission(
                antecedent_core::execution::AdmissionError::Cancelled,
            ));
        }
        match likelihood {
            BayesLikelihood::GaussianIdentity => {
                if !yi.is_finite() {
                    return Err(ProbError::Shape { message: "y must be finite" });
                }
            }
            BayesLikelihood::BernoulliLogit | BayesLikelihood::BernoulliProbit => {
                let is_binary = yi == 0.0 || yi.to_bits() == 1.0_f64.to_bits();
                if !is_binary {
                    return Err(ProbError::Shape { message: "Bernoulli outcomes must be 0 or 1" });
                }
            }
            BayesLikelihood::PoissonLog => {
                if !(yi.is_finite() && yi >= 0.0) {
                    return Err(ProbError::Shape {
                        message: "Poisson outcomes must be finite and non-negative",
                    });
                }
            }
        }
    }
    if let Some(w) = design.weights {
        if w.len() != nrows {
            return Err(ProbError::Shape { message: "weights length != nrows" });
        }
        let mut mass = 0.0;
        for (index, &wr) in w.iter().enumerate() {
            if index % 4096 == 0 && antecedent_core::numerical_admission::is_cancelled() {
                return Err(ProbError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ));
            }
            if !(wr.is_finite() && wr >= 0.0) {
                return Err(ProbError::Shape {
                    message: "weights must be finite and non-negative",
                });
            }
            mass += wr;
        }
        if !(mass > 0.0) || !mass.is_finite() {
            return Err(ProbError::Shape { message: "weights must have positive total mass" });
        }
    }
    if let Some(o) = design.offsets {
        if o.len() != nrows {
            return Err(ProbError::Shape { message: "offsets length != nrows" });
        }
        for (index, &oi) in o.iter().enumerate() {
            if index % 4096 == 0 && antecedent_core::numerical_admission::is_cancelled() {
                return Err(ProbError::Admission(
                    antecedent_core::execution::AdmissionError::Cancelled,
                ));
            }
            if !oi.is_finite() {
                return Err(ProbError::Shape { message: "offsets must be finite" });
            }
        }
    }
    Ok(())
}

/// Share of the (weighted) rows that must be fitted with certainty on their observed side
/// before a Bernoulli mode is flagged as (quasi-)separated.
///
/// Separation is a property of the data as a whole: the likelihood keeps improving as the
/// coefficients grow because a large share of rows is already classified with certainty.
/// One extreme row in an otherwise informative sample is a high-leverage point, not
/// separation, and must not refuse the posterior.
const SEPARATION_ROW_SHARE: f64 = 0.10;

/// Fitted probability of the observed side beyond which a Bernoulli row is counted as fitted
/// with certainty.
const SEPARATION_CERTAINTY: f64 = 1e-8;

/// Output and working buffers of [`accumulate_likelihood`].
pub(crate) struct LikelihoodScratch<'a> {
    /// Gradient output (`ncols`).
    pub grad: &'a mut [f64],
    /// Negative-Hessian output (`ncols²`).
    pub neg_hess: &'a mut [f64],
    /// Linear predictor per row (`nrows`).
    pub eta: &'a mut [f64],
    /// Working weights per row (`nrows`).
    pub work_w: &'a mut [f64],
}

/// Accumulate likelihood gradient and −Hessian at `beta`. Returns (`grad_inf`, separation);
/// the separation flag (at least [`SEPARATION_ROW_SHARE`] of the weighted rows fitted with
/// certainty on their observed side) is evaluated only when `want_hessian` is set.
///
/// `gaussian_sigma2` scales the `GaussianIdentity` working weights / scores (`1/σ²`). Other
/// likelihoods ignore it.
///
/// `want_hessian: false` skips the O(n·p²) curvature accumulation entirely
/// (leaving `neg_hess` zeroed); the gradient is bit-identical either way. HMC
/// leapfrog steps read only the gradient, so they use the cheap form.
///
/// Rows are visited in panels of [`LIKELIHOOD_PANEL_ROWS`]. The linear predictor
/// adds columns from `0` to `ncols - 1`, and each coefficient then adds that
/// panel's rows in order. Wide logit and Gaussian curvature passes and
/// gradient-only passes read the design in place. Other curvature passes
/// stage columns in the tail of `work_w`. On return, `eta` and `work_w` hold the
/// same per-row predictor and curvature.
#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub(crate) fn accumulate_likelihood(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    beta: &[f64],
    scratch: LikelihoodScratch<'_>,
    gaussian_sigma2: f64,
    want_hessian: bool,
) -> Result<(f64, bool), ProbError> {
    let LikelihoodScratch { grad, neg_hess, eta, work_w } = scratch;
    grad.fill(0.0);
    neg_hess.fill(0.0);
    let inv_sigma2 = gaussian_precision(likelihood, gaussian_sigma2)?;
    let mut pass = LikelihoodPass {
        likelihood,
        design,
        beta,
        grad,
        neg_hess,
        eta,
        work_w,
        inv_sigma2,
        want_hessian,
        certain_weight: 0.0,
        total_weight: 0.0,
    };
    pass.accumulate()?;
    let mut ginf: f64 = 0.0;
    for g in pass.grad.iter() {
        ginf = ginf.max(g.abs());
    }
    let separation =
        pass.total_weight > 0.0 && pass.certain_weight >= SEPARATION_ROW_SHARE * pass.total_weight;
    Ok((ginf, separation))
}

/// Evaluate contiguous observations in parallel. Each predictor starts
/// from its own offset and adds coefficients in the original order.
pub(crate) fn predict_panel(
    design: BayesDesignRef<'_>,
    beta: &[f64],
    start: usize,
    out: &mut [f64],
) {
    let end = start + out.len();
    if let Some(offsets) = design.offsets {
        out.copy_from_slice(&offsets[start..end]);
    } else {
        out.fill(0.0);
    }
    for (c, &b) in beta[..design.ncols].iter().enumerate() {
        let base = c * design.nrows;
        let column = &design.x_colmajor[base + start..base + end];
        for (v, &x) in out.iter_mut().zip(column) {
            *v += x * b;
        }
    }
}

/// Consecutive rows copied into the tail of [`LikelihoodScratch::work_w`].
///
/// 256 rows is 2 KiB of one column, read once, contiguously. A few columns then
/// keep the staged panel in L1 while each coefficient adds those rows in order.
/// The tail must hold that panel plus one curvature per row (scores sit just
/// past the panel's predictors in `eta`), so a short remainder uses fewer rows.
pub(crate) const LIKELIHOOD_PANEL_ROWS: usize = 256;

const fn panel_height(remaining: usize, ncols: usize) -> usize {
    if ncols == 0 {
        return 0;
    }
    let fit = remaining / (ncols + 1);
    if fit < LIKELIHOOD_PANEL_ROWS { fit } else { LIKELIHOOD_PANEL_ROWS }
}

struct LikelihoodPass<'a> {
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'a>,
    beta: &'a [f64],
    grad: &'a mut [f64],
    neg_hess: &'a mut [f64],
    eta: &'a mut [f64],
    work_w: &'a mut [f64],
    inv_sigma2: f64,
    want_hessian: bool,
    certain_weight: f64,
    total_weight: f64,
}

impl LikelihoodPass<'_> {
    fn accumulate(&mut self) -> Result<(), ProbError> {
        let nrows = self.design.nrows;
        let ncols = self.design.ncols;
        // The packed Hessian can read the original columns, so its panel
        // height need not shrink to fit the unused tail of work_w. Retain
        // the staged path for fallible terms: on refusal it exposes exactly
        // the predictors and partial work accumulated before the bad row.
        let in_place = ncols >= 8
            && matches!(
                self.likelihood,
                BayesLikelihood::BernoulliLogit | BayesLikelihood::GaussianIdentity
            );
        let mut row = 0;
        while row < nrows {
            if self.want_hessian && !in_place {
                let height = panel_height(nrows - row, ncols);
                if height == 0 {
                    return self.direct_from(row);
                }
                self.panel(row, height)?;
                row += height;
            } else {
                let height = (nrows - row).min(LIKELIHOOD_PANEL_ROWS);
                self.panel_in_place(row, height)?;
                row += height;
            }
        }
        Ok(())
    }

    /// Rows that do not fit a staged panel. Same per-row reads as the unpanelled sweep.
    fn direct_from(&mut self, start: usize) -> Result<(), ProbError> {
        let nrows = self.design.nrows;
        let ncols = self.design.ncols;
        for r in start..nrows {
            let offset = self.design.offsets.map_or(0.0, |o| o[r]);
            let mut e = offset;
            for c in 0..ncols {
                e += self.design.x_colmajor[c * nrows + r] * self.beta[c];
            }
            let w_obs = self.design.weights.map_or(1.0, |w| w[r]);
            let Some(score) = self.commit(r, e, w_obs)? else {
                continue;
            };
            for c in 0..ncols {
                let x = self.design.x_colmajor[c * nrows + r];
                self.grad[c] += x * score;
            }
            // −Hessian = X' diag(−ℓ'') X
            if self.want_hessian {
                for c1 in 0..ncols {
                    let x1 = self.design.x_colmajor[c1 * nrows + r];
                    for c2 in c1..ncols {
                        let x2 = self.design.x_colmajor[c2 * nrows + r];
                        let add = self.work_w[r] * x1 * x2;
                        self.neg_hess[c1 * ncols + c2] += add;
                        if c1 != c2 {
                            self.neg_hess[c2 * ncols + c1] += add;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Stage `[row, row + height)` and accumulate each coefficient across that panel.
    fn panel(&mut self, row: usize, height: usize) -> Result<(), ProbError> {
        let nrows = self.design.nrows;
        let ncols = self.design.ncols;
        let x = self.design.x_colmajor;
        for c in 0..ncols {
            let from = c * nrows + row;
            let to = row + height + c * height;
            self.work_w[to..to + height].copy_from_slice(&x[from..from + height]);
        }
        let mut active = [false; LIKELIHOOD_PANEL_ROWS];
        for local in 0..height {
            let r = row + local;
            let offset = self.design.offsets.map_or(0.0, |o| o[r]);
            let mut e = offset;
            let stage = row + height;
            for c in 0..ncols {
                e += self.work_w[stage + c * height + local] * self.beta[c];
            }
            match self.commit(r, e, self.design.weights.map_or(1.0, |w| w[r])) {
                Ok(Some(score)) => {
                    active[local] = true;
                    // Past this panel's predictors. The next panel overwrites them
                    // after this coefficient pass has read them.
                    self.eta[stage + local] = score;
                }
                Ok(None) => {}
                Err(err) => {
                    self.products(row, height, local, &active);
                    return Err(err);
                }
            }
        }
        self.products(row, height, height, &active);
        Ok(())
    }

    /// Read contiguous columns in place. Scores stay in a panel-sized buffer.
    fn panel_in_place(&mut self, row: usize, height: usize) -> Result<(), ProbError> {
        let nrows = self.design.nrows;
        let ncols = self.design.ncols;
        let mut scores = [0.0; LIKELIHOOD_PANEL_ROWS];
        let mut active = [false; LIKELIHOOD_PANEL_ROWS];
        predict_panel(self.design, self.beta, row, &mut self.eta[row..row + height]);
        for local in 0..height {
            let r = row + local;
            let e = self.eta[r];
            match self.commit(r, e, self.design.weights.map_or(1.0, |w| w[r])) {
                Ok(Some(score)) => {
                    active[local] = true;
                    scores[local] = score;
                }
                Ok(None) => {}
                Err(err) => {
                    self.add_gradient(row, local, &scores, &active);
                    return Err(err);
                }
            }
        }
        self.add_gradient(row, height, &scores, &active);
        if self.want_hessian {
            weighted_panel(
                &self.design.x_colmajor[row..],
                nrows,
                ncols,
                &self.work_w[row..row + height],
                Some(&active),
                self.neg_hess,
            );
        }
        Ok(())
    }

    /// One running sum per coefficient across a gradient panel, in row order.
    fn add_gradient(&mut self, row: usize, apply: usize, scores: &[f64], active: &[bool]) {
        let nrows = self.design.nrows;
        let ncols = self.design.ncols;
        for c in 0..ncols {
            let mut g = self.grad[c];
            let column = c * nrows + row;
            for local in 0..apply {
                if active[local] {
                    let x = self.design.x_colmajor[column + local];
                    g += x * scores[local];
                }
            }
            self.grad[c] = g;
        }
    }

    /// `eta` and `work_w` for one row. `None` is a zero weight: no score, no curvature term.
    fn commit(&mut self, row: usize, eta_value: f64, w_obs: f64) -> Result<Option<f64>, ProbError> {
        self.eta[row] = eta_value;
        if w_obs == 0.0 {
            self.work_w[row] = 0.0;
            return Ok(None);
        }
        let y = self.design.y[row];
        let (score, curvature, probability) = match self.likelihood {
            BayesLikelihood::BernoulliLogit => {
                let (score, curvature, mu) = logit_derivatives(y, eta_value, w_obs);
                (score, curvature, self.want_hessian.then_some(mu))
            }
            family => {
                let terms = glm_observation_terms(family, y, eta_value, w_obs, self.inv_sigma2)?;
                let mu = (self.want_hessian && family == BayesLikelihood::BernoulliProbit)
                    .then(|| antecedent_kernels::norm_cdf(eta_value));
                (terms.score_eta, terms.neg_hessian_eta, mu)
            }
        };
        if let Some(mu) = probability {
            // Certain on the *observed* side: a misclassified extreme row is an outlier, not
            // evidence that the labels are separable.
            let observed_one = y > 0.5;
            let miss = if observed_one { 1.0 - mu } else { mu };
            self.total_weight += w_obs;
            if miss < SEPARATION_CERTAINTY {
                self.certain_weight += w_obs;
            }
        }
        self.work_w[row] = curvature;
        Ok(Some(score))
    }

    /// Add rows `[0, apply)` of a panel whose columns are staged with stride `staged`.
    ///
    /// One running sum per coefficient, in row order. Not a partial reduction.
    fn products(&mut self, row: usize, staged: usize, apply: usize, active: &[bool]) {
        let ncols = self.design.ncols;
        let stage = row + staged;
        for c in 0..ncols {
            let mut g = self.grad[c];
            for local in 0..apply {
                if active[local] {
                    let x = self.work_w[stage + c * staged + local];
                    g += x * self.eta[stage + local];
                }
            }
            self.grad[c] = g;
        }
        if !self.want_hessian {
            return;
        }
        let weights = &self.work_w[row..row + apply];
        if ncols >= 8 && apply >= 8 {
            weighted_panel(
                &self.work_w[stage..],
                staged,
                ncols,
                weights,
                Some(active),
                self.neg_hess,
            );
            return;
        }
        // −Hessian = X' diag(−ℓ'') X. Carry one sum per column pair in row
        // order and mirror it once per panel. Zero-weight observations are skipped
        // via `active`, even when a live observation has zero curvature.
        for c1 in 0..ncols {
            let from = stage + c1 * staged;
            let x1 = &self.work_w[from..from + apply];
            for c2 in c1..ncols {
                let from = stage + c2 * staged;
                let x2 = &self.work_w[from..from + apply];
                let idx = c1 * ncols + c2;
                let mut sum = self.neg_hess[idx];
                for (((&is_active, &weight), &a), &b) in active.iter().zip(weights).zip(x1).zip(x2)
                {
                    if is_active {
                        sum += weight * a * b;
                    }
                }
                self.neg_hess[idx] = sum;
                self.neg_hess[c2 * ncols + c1] = sum;
            }
        }
    }
}

/// Accumulate `XᵀWX` into a symmetric matrix, in observation order. The
/// right-hand stripe is packed in rows so each independent sum can stay
/// in a vector lane. Inactive rows are skipped, including on partial panels.
/// A zero curvature alone does not make an observation inactive.
pub(crate) fn weighted_panel(
    x: &[f64],
    stride: usize,
    ncols: usize,
    weights: &[f64],
    active: Option<&[bool]>,
    out: &mut [f64],
) {
    // A wide stripe amortizes the active-row check and shares each
    // weighted left operand across more independent products. Narrow
    // designs still use eight lanes to limit discarded diagonal work.
    if ncols >= 64 {
        weighted_stripes::<16>(x, stride, ncols, weights, active, out);
    } else {
        weighted_stripes::<8>(x, stride, ncols, weights, active, out);
    }
}

fn weighted_stripes<const LANES: usize>(
    x: &[f64],
    stride: usize,
    ncols: usize,
    weights: &[f64],
    active: Option<&[bool]>,
    out: &mut [f64],
) {
    const ROWS: usize = 64;
    let mut packed = [[0.; LANES]; ROWS];
    for start in (0..weights.len()).step_by(ROWS) {
        let end = (start + ROWS).min(weights.len());
        let local_weights = &weights[start..end];
        let live = active.map_or(&[true; ROWS][..end - start], |mask| &mask[start..end]);
        for right in (0..ncols).step_by(LANES) {
            let width = (ncols - right).min(LANES);
            let block = &mut packed[..end - start];
            for lane in 0..width {
                let base = (right + lane) * stride;
                for (row, &value) in block.iter_mut().zip(&x[base + start..base + end]) {
                    row[lane] = value;
                }
            }
            for left in 0..right + width {
                let base = left * stride;
                let lhs = &x[base + start..base + end];
                let idx = left * ncols + right;
                let mut sums = [0.; LANES];
                let skip = left.saturating_sub(right);
                sums[skip..width].copy_from_slice(&out[idx + skip..idx + width]);
                for (((&w, &a), b), &include) in
                    local_weights.iter().zip(lhs).zip(block.iter()).zip(live)
                {
                    if include {
                        let wa = w * a;
                        for lane in 0..LANES {
                            sums[lane] += wa * b[lane];
                        }
                    }
                }
                // Discard lanes below the diagonal. Mirroring the upper
                // triangle preserves which operand was multiplied by w first.
                out[idx + skip..idx + width].copy_from_slice(&sums[skip..width]);
            }
        }
    }
    for i in 0..ncols {
        for j in i + 1..ncols {
            out[j * ncols + i] = out[i * ncols + j];
        }
    }
}

pub(crate) fn glm_observation_terms(
    likelihood: BayesLikelihood,
    y: f64,
    eta: f64,
    weight: f64,
    inv_sigma2: f64,
) -> Result<LikelihoodTerms, ProbError> {
    match likelihood {
        BayesLikelihood::GaussianIdentity => Ok(gaussian_terms(y, eta, weight, inv_sigma2)),
        BayesLikelihood::BernoulliLogit => Ok(logit_terms(y, eta, weight)),
        BayesLikelihood::BernoulliProbit => probit_terms(y, eta, weight),
        BayesLikelihood::PoissonLog => poisson_terms(y, eta, weight),
    }
}

#[allow(
    clippy::needless_range_loop,
    reason = "index-based loop over parallel arrays; the subscript also names the matrix coordinate"
)]
pub(crate) fn log_posterior_value(
    likelihood: BayesLikelihood,
    design: BayesDesignRef<'_>,
    beta: &[f64],
    prior: &GaussianCoefficientPrior,
    prec: &CoefficientPrecision,
    eta: &mut [f64],
    gaussian_sigma2: f64,
) -> Result<f64, ProbError> {
    let nrows = design.nrows;
    let ncols = design.ncols;
    let inv_sigma2 = gaussian_precision(likelihood, gaussian_sigma2)?;
    let mut ll = 0.0;
    if likelihood == BayesLikelihood::BernoulliLogit {
        for (panel, predictors) in eta[..nrows].chunks_mut(LIKELIHOOD_PANEL_ROWS).enumerate() {
            let start = panel * LIKELIHOOD_PANEL_ROWS;
            predict_panel(design, beta, start, predictors);
            for (local, &e) in predictors.iter().enumerate() {
                let r = start + local;
                let w = design.weights.map_or(1.0, |ww| ww[r]);
                if w != 0.0 {
                    let y = design.y[r];
                    ll += if y == 0.0 || y.to_bits() == 1.0_f64.to_bits() {
                        binary_logit_log_value(y, e, w)
                    } else {
                        logit_log_value(y, e, w)
                    };
                }
            }
        }
        return Ok(ll + prec.log_kernel(&beta[..ncols], &prior.mean));
    }
    for r in 0..nrows {
        let offset = design.offsets.map_or(0.0, |o| o[r]);
        let mut e = offset;
        for c in 0..ncols {
            e += design.x_colmajor[c * nrows + r] * beta[c];
        }
        eta[r] = e;
        let w = design.weights.map_or(1.0, |ww| ww[r]);
        if w == 0.0 {
            continue;
        }
        let y = design.y[r];
        ll += glm_observation_terms(likelihood, y, e, w, inv_sigma2)?.log_value;
    }
    let lp = prec.log_kernel(&beta[..ncols], &prior.mean);
    Ok(ll + lp)
}

fn gaussian_precision(likelihood: BayesLikelihood, variance: f64) -> Result<f64, ProbError> {
    if likelihood != BayesLikelihood::GaussianIdentity {
        return Ok(1.0);
    }
    let precision = 1.0 / variance;
    if !variance.is_finite() || variance <= 0.0 || !precision.is_finite() {
        return Err(ProbError::Numerical {
            message: "Gaussian variance must be positive and have finite precision".into(),
        });
    }
    Ok(precision)
}

#[cfg(test)]
mod tests {
    #[test]
    fn design_scan_checks_the_tail_and_ignores_padding() {
        let mut x = vec![0.0; 8194];
        let y = vec![1.0; 8193];
        for index in [0, 4095, 4096, 8191, 8192, 8193] {
            for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                x[index] = bad;
                let design = BayesDesignRef {
                    x_colmajor: &x,
                    nrows: y.len(),
                    ncols: 1,
                    y: &y,
                    weights: None,
                    offsets: None,
                };
                assert_eq!(
                    validate_design(BayesLikelihood::GaussianIdentity, design).is_ok(),
                    index == 8193
                );
            }
            x[index] = 0.0;
        }
    }

    #[test]
    fn panel_predictors_keep_offset_and_scalar_column_order() {
        let nrows = 519;
        let beta = [1., 1., 1., -0.0];
        let offsets: Vec<_> = (0..nrows).map(|r| if r % 2 == 0 { 1e16 } else { -1e16 }).collect();
        let mut x = vec![0.0; nrows * beta.len()];
        for (r, &offset) in offsets.iter().enumerate() {
            x[r] = 1.0;
            x[nrows + r] = -offset;
            x[2 * nrows + r] = f64::from(u32::try_from(r).unwrap()) / 7.0;
        }
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows,
            ncols: beta.len(),
            y: &offsets,
            weights: None,
            offsets: Some(&offsets),
        };
        let mut actual = vec![f64::NAN; nrows];
        for (i, panel) in actual.chunks_mut(256).enumerate() {
            super::predict_panel(design, &beta, i * 256, panel);
        }
        for (r, &offset) in offsets.iter().enumerate() {
            let mut reference = offset;
            for (c, &b) in beta.iter().enumerate() {
                reference += x[c * nrows + r] * b;
            }
            assert_eq!(actual[r].to_bits(), reference.to_bits());
        }
    }
    #[test]
    fn weighted_stripes_keep_observation_order_and_skip_only_inactive_rows() {
        for p in [8, 9, 15, 16, 31, 64, 97] {
            for rows in [8, 63, 64, 65, 255, 256] {
                let stride = rows + 7;
                let mut x = vec![f64::NAN; stride * p];
                let mut w = vec![0.0; rows];
                let mut active = vec![false; rows];
                for (r, live) in active.iter_mut().enumerate() {
                    *live = r % 13 != 0;
                    if *live {
                        w[r] = f64::from(u32::try_from(r % 11).unwrap()) / 7.0;
                        for c in 0..p {
                            x[c * stride + r] =
                                f64::from(u32::try_from((r * 33 + c * 19) % 53).unwrap()) / 13.0
                                    - 2.0;
                        }
                    }
                }
                let mut actual = vec![0.125; p * p];
                super::weighted_panel(&x, stride, p, &w, Some(&active), &mut actual);
                for i in 0..p {
                    for j in i..p {
                        let mut reference = 0.125;
                        for r in 0..rows {
                            if active[r] {
                                reference += w[r] * x[i * stride + r] * x[j * stride + r];
                            }
                        }
                        assert_eq!(actual[i * p + j].to_bits(), reference.to_bits());
                        assert_eq!(actual[j * p + i].to_bits(), reference.to_bits());
                    }
                }
            }
        }
    }
    #[test]
    fn binary_logit_terminal_value_matches_general_terms_by_bits() {
        use super::{binary_logit_log_value, logit_terms};

        let predictors = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -750.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            750.0,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for y in [0.0, -0.0, 1.0] {
            for eta in predictors {
                for weight in [f64::MIN_POSITIVE, 0.25, 1.0, 10.0, f64::MAX] {
                    assert_eq!(
                        binary_logit_log_value(y, eta, weight).to_bits(),
                        logit_terms(y, eta, weight).log_value.to_bits(),
                        "y={y}, eta={eta}, weight={weight}",
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "timing harness: paired terminal logistic likelihood timing"]
    fn binary_logit_terminal_benchmark() {
        use super::{binary_logit_log_value, logit_terms};
        use std::{hint::black_box, time::Instant};

        let rows: Vec<_> = (0..3000)
            .map(|r| (f64::from((r * 73 + 19) % 151 < 69), (f64::from(r) * 0.41).sin() * 3.5, 1.0))
            .collect();
        let base = || rows.iter().map(|&(y, eta, w)| logit_terms(y, eta, w).log_value).sum::<f64>();
        let candidate =
            || rows.iter().map(|&(y, eta, w)| binary_logit_log_value(y, eta, w)).sum::<f64>();
        assert_eq!(base().to_bits(), candidate().to_bits());
        let alternatives: [(&str, &dyn Fn() -> f64); 2] =
            [("base", &base), ("candidate", &candidate)];
        for round in 0..12 {
            for i in [round % 2, 1 - round % 2] {
                let (name, evaluate) = alternatives[i];
                let started = Instant::now();
                for _ in 0..400 {
                    black_box(black_box(evaluate)());
                }
                let elapsed = started.elapsed().as_nanos();
                println!("LOGIT_TERMINAL {name} {round} {elapsed} {:016x}", evaluate().to_bits());
            }
        }
    }

    #[test]
    fn review_zero_weight_rows_equal_deleted_rows() {
        for family in [
            BayesLikelihood::GaussianIdentity,
            BayesLikelihood::PoissonLog,
            BayesLikelihood::BernoulliProbit,
            BayesLikelihood::BernoulliLogit,
        ] {
            let y =
                if family == BayesLikelihood::GaussianIdentity { [1.0, 1e200] } else { [1.0, 0.0] };
            let full = BayesDesignRef {
                x_colmajor: &[1.0, 1.0],
                nrows: 2,
                ncols: 1,
                y: &y,
                weights: Some(&[1.0, 0.0]),
                offsets: Some(&[0.0, 1000.0]),
            };
            let dropped = BayesDesignRef {
                x_colmajor: &[1.0],
                nrows: 1,
                ncols: 1,
                y: &[1.0],
                weights: None,
                offsets: None,
            };
            let mut results = Vec::new();
            for design in [full, dropped] {
                validate_design(family, design).unwrap();
                let (mut grad, mut hess, mut eta, mut work) = ([0.0], [0.0], [0.0; 2], [0.0; 2]);
                let diagnostic = accumulate_likelihood(
                    family,
                    design,
                    &[0.0],
                    LikelihoodScratch {
                        grad: &mut grad,
                        neg_hess: &mut hess,
                        eta: &mut eta,
                        work_w: &mut work,
                    },
                    1.0,
                    true,
                )
                .unwrap();
                let prior = GaussianCoefficientPrior::isotropic(1, 1.0);
                let value = log_posterior_value(
                    family,
                    design,
                    &[0.0],
                    &prior,
                    &CoefficientPrecision::Diagonal(vec![1.0]),
                    &mut eta,
                    1.0,
                )
                .unwrap();
                results.push((grad, hess, diagnostic, value));
            }
            assert_eq!(results[0], results[1], "{family:?}");
        }
    }

    #[test]
    fn review_probit_deep_tail_score_and_curvature() {
        for (y, eta, sign) in [(1.0, -1e8, 1.0), (0.0, 1e8, -1.0)] {
            let terms = probit_terms(y, eta, 0.25).unwrap();
            assert!((terms.score_eta / (sign * 0.25e8) - 1.0).abs() < 1e-14);
            assert!((terms.neg_hessian_eta - 0.25).abs() < 1e-14);
        }
        // Independent erfc-based reference at a tail where erfc remains representable.
        let terms = probit_terms(1.0, -10.0, 1.0).unwrap();
        assert!((terms.log_value + 53.231_285_150_512_46).abs() < 1e-12);
        assert!((terms.score_eta - 10.098_093_233_962_42).abs() < 1e-12);
        assert!((terms.neg_hessian_eta - 0.990_554_622_173_402_5).abs() < 1e-11);
    }

    #[test]
    fn review_probit_retains_upper_tail_log_probability() {
        let lp = log_norm_cdf(8.0);
        assert!((lp / -6.220_960_574_271_784e-16 - 1.0).abs() < 1e-12);
        for x in [-10.0, -8.0001, -7.9999, 8.0] {
            let h = 1e-5;
            let terms = probit_terms(1.0, x, 1.0).unwrap();
            let score = (log_norm_cdf(x + h) - log_norm_cdf(x - h)) / (2.0 * h);
            let curvature = -(probit_terms(1.0, x + h, 1.0).unwrap().score_eta
                - probit_terms(1.0, x - h, 1.0).unwrap().score_eta)
                / (2.0 * h);
            assert!((score / terms.score_eta - 1.0).abs() < 1e-7);
            assert!((curvature / terms.neg_hessian_eta - 1.0).abs() < 1e-7);
        }
    }

    #[test]
    fn review_gaussian_likelihood_uses_the_requested_precision() {
        let design = BayesDesignRef {
            x_colmajor: &[1.0],
            nrows: 1,
            ncols: 1,
            y: &[1e-10],
            weights: None,
            offsets: None,
        };
        let (mut grad, mut hessian, mut eta, mut work) = ([0.0], [0.0], [0.0], [0.0]);
        accumulate_likelihood(
            BayesLikelihood::GaussianIdentity,
            design,
            &[0.0],
            LikelihoodScratch {
                grad: &mut grad,
                neg_hess: &mut hessian,
                eta: &mut eta,
                work_w: &mut work,
            },
            1e-20,
            true,
        )
        .unwrap();
        assert!((grad[0] / 1e10 - 1.0).abs() < 1e-12);
        assert!((hessian[0] / 1e20 - 1.0).abs() < 1e-12);
        let prior = GaussianCoefficientPrior::isotropic(1, 1.0);
        let value = log_posterior_value(
            BayesLikelihood::GaussianIdentity,
            design,
            &[0.0],
            &prior,
            &CoefficientPrecision::Diagonal(vec![1.0]),
            &mut eta,
            1e-20,
        )
        .unwrap();
        assert!((value + 0.5).abs() < 1e-12);
    }

    #[test]
    fn review_logit_terms_retain_representable_tails() {
        let tail = (-40.0_f64).exp();
        for (outcome, eta, score_sign) in [(1.0, 40.0, 1.0), (0.0, -40.0, -1.0)] {
            let terms = logit_terms(outcome, eta, 1.0);
            assert!((terms.log_value / -tail - 1.0).abs() < 1e-12);
            assert!((terms.score_eta / (score_sign * tail) - 1.0).abs() < 1e-12);
            assert!((terms.neg_hessian_eta / tail - 1.0).abs() < 1e-12);
        }
    }

    use super::*;

    fn fd_score(f: impl Fn(f64) -> f64, eta: f64) -> f64 {
        let eps = 1e-5;
        (f(eta + eps) - f(eta - eps)) / (2.0 * eps)
    }

    fn fd_curvature(f: impl Fn(f64) -> f64, eta: f64) -> f64 {
        let eps = 1e-5;
        -(f(eta + eps) - 2.0 * f(eta) + f(eta - eps)) / (eps * eps)
    }

    #[test]
    fn poisson_fd_score_and_curvature_grid() {
        let etas = [-3.0, -1.0, 0.0, 1.0, (1e6_f64).ln(), 10.0, 20.0];
        for &eta in &etas {
            for &y in &[0.0, 1.0, 5.0] {
                let t = poisson_terms(y, eta, 1.0).expect("finite");
                let f = |e: f64| poisson_terms(y, e, 1.0).unwrap().log_value;
                let s_fd = fd_score(f, eta);
                let h_fd = fd_curvature(f, eta);
                assert!(
                    (t.score_eta - s_fd).abs() < 1e-5 * (1.0 + t.score_eta.abs()),
                    "score y={y} eta={eta}: got={} fd={s_fd}",
                    t.score_eta
                );
                assert!(
                    (t.neg_hessian_eta - h_fd).abs() < 1e-4 * (1.0 + t.neg_hessian_eta.abs()),
                    "hess y={y} eta={eta}: got={} fd={h_fd}",
                    t.neg_hessian_eta
                );
            }
        }
    }

    #[test]
    fn poisson_terms_refuse_exponential_overflow_and_stay_finite_below_it() {
        let eta_ok = 800.0_f64; // beyond ~709 where exp overflows
        assert!(poisson_terms(1.0, eta_ok, 1.0).is_err());
        assert!(poisson_terms(1e308, 10.0, 1.0).is_err());
        let t = poisson_terms(2.0, 20.0, 1.5).unwrap();
        assert!(
            t.log_value.is_finite() && t.score_eta.is_finite() && t.neg_hessian_eta.is_finite()
        );
    }

    #[test]
    fn probit_fd_grid_both_outcomes() {
        let mut eta = -12.0;
        while eta <= 12.0 {
            for &y in &[0.0, 1.0] {
                let t = probit_terms(y, eta, 1.0).unwrap();
                assert!(t.neg_hessian_eta >= -1e-12, "curvature neg at eta={eta} y={y}");
                assert!(t.log_value.is_finite());
                // Closed-form observed curvature identity.
                let lp = log_norm_pdf(eta);
                if y > 0.5 {
                    let lambda1 = (lp - log_norm_cdf(eta)).exp();
                    let curv = (lambda1 * (lambda1 + eta)).max(0.0);
                    assert!((t.neg_hessian_eta - curv).abs() < 1e-12);
                    assert!((t.score_eta - lambda1).abs() < 1e-12);
                } else {
                    let lambda0 = (lp - log_norm_cdf(-eta)).exp();
                    let curv = (lambda0 * (lambda0 - eta)).max(0.0);
                    assert!((t.neg_hessian_eta - curv).abs() < 1e-12);
                    assert!((t.score_eta + lambda0).abs() < 1e-12);
                }
                // FD score check on the interior (Hastings Φ limits Hessian FD accuracy).
                if eta.abs() <= 2.0 {
                    let f = |e: f64| probit_terms(y, e, 1.0).unwrap().log_value;
                    let s_fd = fd_score(f, eta);
                    assert!(
                        (t.score_eta - s_fd).abs() < 2e-3 * (1.0 + t.score_eta.abs()),
                        "score y={y} eta={eta}: got={} fd={s_fd}",
                        t.score_eta
                    );
                }
            }
            eta += 0.5;
        }
    }

    #[test]
    fn probit_observed_differs_from_fisher_fixture() {
        // At η=1.5, y=1: observed −ℓ″ = λ(λ+η) ≠ φ²/(Φ(1−Φ)).
        let eta = 1.5_f64;
        let t = probit_terms(1.0, eta, 1.0).unwrap();
        let mu = antecedent_kernels::norm_cdf(eta);
        let dens = (log_norm_pdf(eta)).exp();
        let fisher = (dens * dens) / (mu * (1.0 - mu));
        assert!(
            (t.neg_hessian_eta - fisher).abs() > 0.01,
            "fixture must differ: obs={} fisher={fisher}",
            t.neg_hessian_eta
        );
        let lambda1 = (log_norm_pdf(eta) - log_norm_cdf(eta)).exp();
        let obs_ref = lambda1 * (lambda1 + eta);
        assert!((t.neg_hessian_eta - obs_ref).abs() < 1e-10);
    }

    #[test]
    fn gradient_only_logit_matches_the_curvature_sweep() {
        let n = 300;
        let mut x = vec![0.0; 3 * n];
        let mut y = vec![0.0; n];
        let mut weights = vec![1.0; n];
        weights[17] = 0.0;
        for r in 0..n {
            x[r] = 1.0;
            x[n + r] = (r % 2) as f64;
            x[2 * n + r] = (r as f64) * 0.01 - 1.0;
            y[r] = f64::from(r % 3 == 0);
        }
        let design = BayesDesignRef {
            x_colmajor: &x,
            nrows: n,
            ncols: 3,
            y: &y,
            weights: Some(&weights),
            offsets: None,
        };
        let beta = [-0.4, 1.1, 0.7];
        let mut grad_g = [0.0; 3];
        let mut grad_h = [0.0; 3];
        let mut hess = [0.0; 9];
        let mut eta_g = vec![0.0; n];
        let mut eta_h = vec![0.0; n];
        let mut work_g = vec![0.0; n];
        let mut work_h = vec![0.0; n];
        let sweep = |want_hessian: bool,
                     grad: &mut [f64],
                     hess: &mut [f64],
                     eta: &mut [f64],
                     work: &mut [f64]| {
            accumulate_likelihood(
                BayesLikelihood::BernoulliLogit,
                design,
                &beta,
                LikelihoodScratch { grad, neg_hess: hess, eta, work_w: work },
                1.0,
                want_hessian,
            )
            .unwrap();
        };
        sweep(false, &mut grad_g, &mut hess, &mut eta_g, &mut work_g);
        sweep(true, &mut grad_h, &mut hess, &mut eta_h, &mut work_h);
        assert!(grad_g.iter().zip(grad_h.iter()).all(|(p, q)| p.to_bits() == q.to_bits()));
        assert_eq!(eta_g, eta_h);
        assert_eq!(work_g, work_h);
    }

    /// One row fitted with certainty among 100 is a leverage point, not separation; the same
    /// row among ten (10% of the weight) is, and a misclassified extreme row never counts.
    #[test]
    fn separation_flag_needs_curvature_and_a_share_of_rows_certain_on_their_observed_side() {
        let flag = |eta_values: &[f64], y: &[f64], want_hessian: bool| {
            let n = y.len();
            let design = BayesDesignRef {
                x_colmajor: &vec![1.0; n],
                nrows: n,
                ncols: 1,
                y,
                weights: None,
                offsets: None,
            };
            // The design column is the constant 1, so eta = beta; use offsets to place each
            // row's linear predictor.
            let design = BayesDesignRef { offsets: Some(eta_values), ..design };
            let (mut grad, mut hess) = ([0.0], [0.0]);
            let (mut eta, mut work) = (vec![0.0; n], vec![0.0; n]);
            accumulate_likelihood(
                BayesLikelihood::BernoulliLogit,
                design,
                &[0.0],
                LikelihoodScratch {
                    grad: &mut grad,
                    neg_hess: &mut hess,
                    eta: &mut eta,
                    work_w: &mut work,
                },
                1.0,
                want_hessian,
            )
            .unwrap()
            .1
        };
        // One row at eta = 30: fitted P(y=1) = 1 - 9e-14, inside the 1e-8 boundary. The
        // flag is only evaluated when curvature is requested.
        assert!(flag(&[30.0], &[1.0], true), "certain row, curvature requested");
        assert!(!flag(&[30.0], &[1.0], false), "certain row, no curvature requested");
        // 100 rows, y = 1, one at eta = 30 (certain), the rest at eta = 0.
        let mut etas = vec![0.0; 100];
        etas[0] = 30.0;
        assert!(!flag(&etas, &vec![1.0; 100], true), "1 certain row of 100 is not enough");
        // Ten rows, one certain: 10% of the weight.
        let mut etas = vec![0.0; 10];
        etas[0] = 30.0;
        assert!(flag(&etas, &[1.0; 10], true), "1 certain row of 10 is enough");
        // The same extreme predictor on the wrong side (y = 0 at eta = +30) is a misfit.
        let mut y = vec![1.0; 10];
        y[0] = 0.0;
        assert!(!flag(&etas, &y, true), "certain on the wrong side is a misfit");
    }
}
