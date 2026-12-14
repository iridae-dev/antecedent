//! Conjugate count backends: Beta-Binomial and Gamma-Poisson.
//!
//! Two closed-form posteriors for queries about a single cell:
//!
//! * [`BetaBinomialPosterior`]: a proportion `θ` with a `Beta(α, β)` prior
//!   ([`PriorSpec::Beta`](crate::prior::PriorSpec::Beta)) and `k` successes in `n` trials has the posterior
//!   `Beta(α + k, β + n − k)`. The exceedance query `P(Y > threshold)` is such a
//!   proportion: a trial is an outcome in the cell and a success is an outcome
//!   strictly above the threshold ([`BetaBinomialPosterior::from_exceedance`]).
//! * [`GammaPoissonPosterior`]: a Poisson rate `λ` with a `Gamma(a, b)` prior
//!   ([`PriorSpec::Gamma`](crate::prior::PriorSpec::Gamma); shape `a`, rate `b`) and counts `y₁…yₙ` over unit
//!   exposures has the posterior `Gamma(a + Σyᵢ, b + n)`. With exposures `tᵢ` the
//!   rate is per unit exposure and the posterior is `Gamma(a + Σyᵢ, b + Σtᵢ)`.
//!
//! Each posterior reports its mean, variance, CDF, exact quantiles, equal-tailed
//! credible interval, posterior predictive distribution (beta-binomial and
//! negative-binomial) and the log marginal likelihood of the observed data. A
//! credible interval is a posterior statement under the declared prior and
//! model; it is not a frequentist confidence interval. A prior is an assumption
//! and never upgrades identification: the posterior describes the cell's
//! observed-data proportion or rate, nothing causal beyond what the cell's own
//! identification supports.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "counts convert to f64 for the closed-form special functions"
)]

use antecedent_stats::{gamma_q, ln_beta, ln_gamma, regularized_incomplete_beta, special::gamma_p};

use crate::conjugate_moment_match::{BetaHyperparameters, GammaHyperparameters};
use crate::error::ProbError;
use crate::prior::PriorSet;

/// Bisection iteration cap; bisection stops earlier once the bracket is two adjacent floats.
const MAX_BISECTION: usize = 2_000;

fn check_level(level: f64) -> Result<(), ProbError> {
    if level.is_finite() && level > 0.0 && level < 1.0 {
        Ok(())
    } else {
        Err(ProbError::InvalidPrior { message: "credible level must be finite and in (0, 1)" })
    }
}

fn check_probability(p: f64) -> Result<(), ProbError> {
    if p.is_finite() && p > 0.0 && p < 1.0 {
        Ok(())
    } else {
        Err(ProbError::InvalidPrior {
            message: "quantile probability must be finite and in (0, 1)",
        })
    }
}

/// `ln C(n, k)`.
fn ln_choose(n: u64, k: u64) -> f64 {
    ln_gamma(n as f64 + 1.0) - ln_gamma(k as f64 + 1.0) - ln_gamma((n - k) as f64 + 1.0)
}

/// Smallest `x` in `[lo, hi]` with `cdf(x) >= p` for a non-decreasing `cdf`.
fn invert_cdf(cdf: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64, p: f64) -> f64 {
    for _ in 0..MAX_BISECTION {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// `ln` of the beta-binomial pmf of `j` successes in `m` trials under `base`.
fn log_beta_binomial_pmf(base: BetaHyperparameters, m: u64, j: u64) -> f64 {
    ln_choose(m, j) + ln_beta(base.alpha + j as f64, base.beta + (m - j) as f64)
        - ln_beta(base.alpha, base.beta)
}

/// Beta-Binomial posterior of a proportion in one cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaBinomialPosterior {
    prior: BetaHyperparameters,
    successes: u64,
    trials: u64,
}

impl BetaBinomialPosterior {
    /// Posterior of `θ` after `successes` in `trials` Bernoulli trials under `prior`.
    ///
    /// # Errors
    ///
    /// An invalid prior or `successes > trials`.
    pub fn new(prior: BetaHyperparameters, successes: u64, trials: u64) -> Result<Self, ProbError> {
        prior.validate()?;
        if successes > trials {
            return Err(ProbError::Shape { message: "successes must not exceed trials" });
        }
        Ok(Self { prior, successes, trials })
    }

    /// Posterior under the [`PriorSpec::Beta`](crate::prior::PriorSpec::Beta) of `prior`.
    ///
    /// # Errors
    ///
    /// The set has no Beta prior, is invalid, or `successes > trials`.
    pub fn from_prior_set(
        prior: &PriorSet,
        successes: u64,
        trials: u64,
    ) -> Result<Self, ProbError> {
        prior.validate()?;
        let beta = prior
            .beta_prior()
            .ok_or(ProbError::InvalidPrior { message: "the prior set carries no Beta prior" })?;
        Self::new(beta, successes, trials)
    }

    /// Exceedance posterior: `θ = P(Y > threshold)` within the cell whose outcomes are
    /// `outcomes`. A success is an outcome strictly greater than `threshold`.
    ///
    /// # Errors
    ///
    /// A non-finite threshold or outcome, an invalid prior, or no outcomes.
    pub fn from_exceedance(
        prior: &PriorSet,
        outcomes: &[f64],
        threshold: f64,
    ) -> Result<Self, ProbError> {
        if !threshold.is_finite() {
            return Err(ProbError::InvalidPrior { message: "exceedance threshold must be finite" });
        }
        if outcomes.is_empty() {
            return Err(ProbError::Shape { message: "exceedance needs at least one outcome" });
        }
        let mut successes = 0u64;
        for &y in outcomes {
            if !y.is_finite() {
                return Err(ProbError::InvalidPrior {
                    message: "exceedance outcomes must be finite",
                });
            }
            successes += u64::from(y > threshold);
        }
        Self::from_prior_set(prior, successes, outcomes.len() as u64)
    }

    /// Prior hyperparameters.
    #[must_use]
    pub const fn prior(&self) -> BetaHyperparameters {
        self.prior_hyperparameters()
    }

    /// Prior hyperparameters.
    #[doc(hidden)]
    #[must_use]
    pub const fn prior_hyperparameters(&self) -> BetaHyperparameters {
        self.prior
    }

    /// Observed successes.
    #[must_use]
    pub const fn successes(&self) -> u64 {
        self.successes
    }

    /// Observed trials.
    #[must_use]
    pub const fn trials(&self) -> u64 {
        self.trials
    }

    /// Posterior `Beta(α + k, β + n − k)`.
    #[must_use]
    pub fn posterior(&self) -> BetaHyperparameters {
        self.posterior_kernel()
    }

    #[must_use]
    #[doc(hidden)]
    pub fn posterior_kernel(&self) -> BetaHyperparameters {
        self.posterior_hyperparameters()
    }

    /// Posterior `Beta(α + k, β + n − k)`.
    #[doc(hidden)]
    #[must_use]
    pub fn posterior_hyperparameters(&self) -> BetaHyperparameters {
        BetaHyperparameters {
            alpha: self.prior.alpha + self.successes as f64,
            beta: self.prior.beta + (self.trials - self.successes) as f64,
        }
    }

    /// Posterior mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.posterior_kernel().mean()
    }

    /// Posterior variance.
    #[must_use]
    pub fn variance(&self) -> f64 {
        self.posterior_kernel().variance()
    }

    /// Posterior CDF `P(θ ≤ x)`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        let post = self.posterior_kernel();
        if x.is_nan() {
            return f64::NAN;
        }
        regularized_incomplete_beta(x.clamp(0.0, 1.0), post.alpha, post.beta)
    }

    /// Posterior quantile at probability `p`.
    ///
    /// # Errors
    ///
    /// `p` outside `(0, 1)`.
    pub fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        check_probability(p)?;
        let post = self.posterior_kernel();
        Ok(invert_cdf(|x| regularized_incomplete_beta(x, post.alpha, post.beta), 0.0, 1.0, p))
    }

    /// Equal-tailed credible interval at `level`.
    ///
    /// # Errors
    ///
    /// `level` outside `(0, 1)`.
    pub fn credible_interval(&self, level: f64) -> Result<(f64, f64), ProbError> {
        check_level(level)?;
        let tail = 0.5 * (1.0 - level);
        let upper = 1.0 - tail;
        if upper < 1.0 {
            return Ok((self.quantile(tail)?, self.quantile(upper)?));
        }
        let post = self.posterior_kernel();
        let reflected =
            invert_cdf(|x| regularized_incomplete_beta(x, post.beta, post.alpha), 0.0, 1.0, tail);
        Ok((self.quantile(tail)?, 1.0 - reflected))
    }

    /// `ln p(k | n, prior)`: the log marginal likelihood of the observed binomial count.
    #[must_use]
    pub fn log_marginal_likelihood(&self) -> f64 {
        log_beta_binomial_pmf(self.prior, self.trials, self.successes)
    }

    /// `ln P(J = j)` for `j` successes in `m` future trials (posterior predictive,
    /// beta-binomial).
    ///
    /// # Errors
    ///
    /// `j > m`.
    pub fn predictive_log_pmf(&self, m: u64, j: u64) -> Result<f64, ProbError> {
        if j > m {
            return Err(ProbError::Shape {
                message: "predictive successes must not exceed trials",
            });
        }
        Ok(log_beta_binomial_pmf(self.posterior_kernel(), m, j))
    }

    /// `P(J = j)` for `j` successes in `m` future trials.
    ///
    /// # Errors
    ///
    /// `j > m`.
    pub fn predictive_pmf(&self, m: u64, j: u64) -> Result<f64, ProbError> {
        self.predictive_log_pmf(m, j).map(f64::exp)
    }

    /// Posterior predictive mean of the number of successes in `m` future trials.
    #[must_use]
    pub fn predictive_mean(&self, m: u64) -> f64 {
        m as f64 * self.mean()
    }

    /// Posterior predictive variance of the number of successes in `m` future trials.
    #[must_use]
    pub fn predictive_variance(&self, m: u64) -> f64 {
        let post = self.posterior_kernel();
        let total = post.alpha + post.beta;
        let m = m as f64;
        m * post.alpha * post.beta * (total + m) / (total * total * (total + 1.0))
    }

    /// `P(J ≤ j)` for `m` future trials.
    ///
    /// # Errors
    ///
    /// `j > m`.
    pub fn predictive_cdf(&self, m: u64, j: u64) -> Result<f64, ProbError> {
        if j > m {
            return Err(ProbError::Shape {
                message: "predictive successes must not exceed trials",
            });
        }
        let mut total = 0.0;
        for i in 0..=j {
            total += self.predictive_pmf(m, i)?;
        }
        Ok(total.min(1.0))
    }

    /// Smallest `j` with `P(J ≤ j) ≥ p` among `m` future trials.
    ///
    /// # Errors
    ///
    /// `p` outside `(0, 1)`.
    pub fn predictive_quantile(&self, m: u64, p: f64) -> Result<u64, ProbError> {
        check_probability(p)?;
        let mut total = 0.0;
        for j in 0..=m {
            total += self.predictive_pmf(m, j)?;
            if total >= p {
                return Ok(j);
            }
        }
        Ok(m)
    }
}

/// The product `weight * ln(1 + exp(log_ratio))`, without rounding away a tiny
/// positive fraction before a large weight can scale it back into range.
fn weighted_log1p_exp(weight: f64, log_ratio: f64) -> f64 {
    if weight == 0.0 {
        0.0
    } else if log_ratio < -708.0 {
        // At this scale ln(1+x) rounds like x, but x itself may be subnormal or zero.
        (weight.ln() + log_ratio).exp()
    } else {
        weight * antecedent_kernels::softplus(log_ratio)
    }
}

/// Gamma-Poisson posterior of a rate in one cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GammaPoissonPosterior {
    prior: GammaHyperparameters,
    total_count: u64,
    exposure: f64,
    /// `Σ (yᵢ ln tᵢ − ln yᵢ!)`: the part of the Poisson log likelihood that does not
    /// involve the rate.
    log_kernel: f64,
}

impl GammaPoissonPosterior {
    /// Posterior of the rate after `counts` over unit exposures (`exposures = None`) or
    /// over the given positive `exposures`.
    ///
    /// # Errors
    ///
    /// An invalid prior, no counts, an exposure length mismatch, or a non-positive or
    /// non-finite exposure.
    pub fn from_counts(
        prior: GammaHyperparameters,
        counts: &[u64],
        exposures: Option<&[f64]>,
    ) -> Result<Self, ProbError> {
        prior.validate()?;
        if counts.is_empty() {
            return Err(ProbError::Shape { message: "a Poisson rate needs at least one count" });
        }
        if let Some(t) = exposures
            && t.len() != counts.len()
        {
            return Err(ProbError::Shape { message: "exposures length must match counts" });
        }
        let mut total_count = 0u64;
        let mut exposure = 0.0;
        let mut log_kernel = 0.0;
        for (i, &y) in counts.iter().enumerate() {
            let t = exposures.map_or(1.0, |t| t[i]);
            if !(t.is_finite() && t > 0.0) {
                return Err(ProbError::InvalidPrior {
                    message: "Poisson exposures must be finite and > 0",
                });
            }
            total_count = total_count
                .checked_add(y)
                .ok_or(ProbError::Shape { message: "total count overflows u64" })?;
            exposure += t;
            log_kernel += y as f64 * t.ln() - ln_gamma(y as f64 + 1.0);
        }
        Ok(Self { prior, total_count, exposure, log_kernel })
    }

    /// Posterior from the sufficient statistics `Σ y` and `Σ t` alone.
    ///
    /// The data-only constant of the Poisson likelihood is not recoverable from the
    /// totals, so [`Self::log_marginal_likelihood`] of this constructor omits it: it
    /// compares priors on the same data but is not the density of the counts.
    ///
    /// # Errors
    ///
    /// An invalid prior or a negative or non-finite exposure.
    pub fn from_totals(
        prior: GammaHyperparameters,
        total_count: u64,
        exposure: f64,
    ) -> Result<Self, ProbError> {
        prior.validate()?;
        if !(exposure.is_finite() && exposure >= 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "Poisson total exposure must be finite and >= 0",
            });
        }
        Ok(Self { prior, total_count, exposure, log_kernel: 0.0 })
    }

    /// Posterior under the [`PriorSpec::Gamma`](crate::prior::PriorSpec::Gamma) of `prior`.
    ///
    /// # Errors
    ///
    /// The set has no Gamma prior, is invalid, or the counts are invalid.
    pub fn from_prior_set(
        prior: &PriorSet,
        counts: &[u64],
        exposures: Option<&[f64]>,
    ) -> Result<Self, ProbError> {
        prior.validate()?;
        let gamma = prior
            .gamma_prior()
            .ok_or(ProbError::InvalidPrior { message: "the prior set carries no Gamma prior" })?;
        Self::from_counts(gamma, counts, exposures)
    }

    /// Prior hyperparameters.
    #[must_use]
    pub const fn prior(&self) -> GammaHyperparameters {
        self.prior_hyperparameters()
    }

    /// Prior hyperparameters.
    #[doc(hidden)]
    #[must_use]
    pub const fn prior_hyperparameters(&self) -> GammaHyperparameters {
        self.prior
    }

    /// `Σ yᵢ`.
    #[must_use]
    pub const fn total_count(&self) -> u64 {
        self.total_count
    }

    /// `Σ tᵢ` (the number of observations for unit exposures).
    #[must_use]
    pub const fn exposure(&self) -> f64 {
        self.exposure
    }

    /// Posterior `Gamma(a + Σy, b + Σt)`.
    #[must_use]
    pub fn posterior(&self) -> GammaHyperparameters {
        self.posterior_kernel()
    }

    #[must_use]
    #[doc(hidden)]
    pub fn posterior_kernel(&self) -> GammaHyperparameters {
        self.posterior_hyperparameters()
    }

    /// Posterior `Gamma(a + Σy, b + Σt)`.
    #[doc(hidden)]
    #[must_use]
    pub fn posterior_hyperparameters(&self) -> GammaHyperparameters {
        GammaHyperparameters {
            shape: self.prior.shape + self.total_count as f64,
            rate: self.prior.rate + self.exposure,
        }
    }

    /// Represent the posterior rate as a finite scale times a number in [1, 2].
    fn rate_parts(&self) -> (f64, f64) {
        let rate = self.prior.rate + self.exposure;
        if rate.is_finite() {
            return (rate, 1.0);
        }
        if !self.exposure.is_finite() {
            return (f64::NAN, 1.0);
        }
        let scale = self.prior.rate.max(self.exposure);
        (scale, self.prior.rate / scale + self.exposure / scale)
    }

    fn gamma_argument(&self, x: f64) -> f64 {
        let (scale, units) = self.rate_parts();
        (x * scale) * units
    }

    /// Posterior mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let post = self.posterior_kernel();
        if post.rate.is_finite() {
            return post.mean();
        }
        let (scale, units) = self.rate_parts();
        (post.shape / units) / scale
    }

    /// Posterior variance.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let post = self.posterior_kernel();
        if (post.rate * post.rate).is_normal() {
            return post.variance();
        }
        let (scale, units) = self.rate_parts();
        (self.mean() / units) / scale
    }

    /// Posterior CDF `P(λ ≤ x)`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        if x == f64::INFINITY {
            return 1.0;
        }
        let shape = self.posterior_kernel().shape;
        let argument = self.gamma_argument(x);
        let ordinary = 1.0 - gamma_q(shape, argument);
        if ordinary >= 1e-8 { ordinary } else { gamma_p(shape, argument) }
    }

    /// Posterior quantile at probability `p`.
    ///
    /// # Errors
    ///
    /// `p` outside `(0, 1)`, or an unavailable posterior rate or quantile.
    pub fn quantile(&self, p: f64) -> Result<f64, ProbError> {
        check_probability(p)?;
        let post = self.posterior_kernel();
        if !(1e-8..=1.0 - 1e-8).contains(&p) {
            return self.tail_quantile(if p > 0.5 { 1.0 - p } else { p }, p > 0.5);
        }
        let mut hi = post.mean() + 10.0 * post.variance().sqrt() + 1.0 / post.rate;
        if hi.is_normal() && hi <= f64::MAX / 2.0 && (post.rate * post.rate).is_normal() {
            for _ in 0..200 {
                if self.cdf(hi) >= p {
                    return Ok(invert_cdf(|x| self.cdf(x), 0.0, hi, p));
                }
                hi *= 2.0;
                if hi > f64::MAX / 2.0 {
                    break;
                }
            }
        }
        self.tail_quantile(if p > 0.5 { 1.0 - p } else { p }, p > 0.5)
    }

    fn tail_quantile(&self, mass: f64, upper: bool) -> Result<f64, ProbError> {
        let shape = self.posterior_kernel().shape;
        let reached = |x: f64| {
            let argument = self.gamma_argument(x);
            if upper { gamma_q(shape, argument) <= mass } else { gamma_p(shape, argument) >= mass }
        };
        let mut lo = 0;
        let mut hi = f64::MAX.to_bits();
        if !reached(f64::MAX) {
            return Err(ProbError::Numerical {
                message: "Gamma posterior quantile is outside the representable range".into(),
            });
        }
        // Positive floats have the same ordering as their bit patterns.
        // This brackets deep tails and subnormals in at most 63 evaluations.
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if reached(f64::from_bits(mid)) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Ok(f64::from_bits(hi))
    }

    /// Equal-tailed credible interval at `level`.
    ///
    /// # Errors
    ///
    /// `level` outside `(0, 1)`, or an unavailable posterior rate or quantile.
    pub fn credible_interval(&self, level: f64) -> Result<(f64, f64), ProbError> {
        check_level(level)?;
        let tail = 0.5 * (1.0 - level);
        let upper =
            if tail < 1e-8 { self.tail_quantile(tail, true)? } else { self.quantile(1.0 - tail)? };
        Ok((self.quantile(tail)?, upper))
    }

    /// `ln p(y | prior)`: the log marginal likelihood of the observed counts.
    #[must_use]
    pub fn log_marginal_likelihood(&self) -> f64 {
        let a = self.prior.shape;
        let b = self.prior.rate;
        let s = self.total_count as f64;
        a * b.ln() - ln_gamma(a) + ln_gamma(a + s) - (a + s) * (b + self.exposure).ln()
            + self.log_kernel
    }

    /// `ln P(Y = y)` for a new count over `exposure` (posterior predictive, negative
    /// binomial).
    ///
    /// # Errors
    ///
    /// A non-positive or non-finite `exposure`, or a non-finite accumulated training exposure.
    pub fn predictive_log_pmf(&self, y: u64, exposure: f64) -> Result<f64, ProbError> {
        if !(exposure.is_finite() && exposure > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "predictive exposure must be finite and > 0",
            });
        }
        let post = self.posterior_kernel();
        let y = y as f64;
        let denom = post.rate + exposure;
        let rate_fraction = post.rate / denom;
        let exposure_fraction = exposure / denom;
        // Beyond the exact integer range of binary64, even adding a count of
        // one may leave the shape unchanged before the log-gamma subtraction.
        if rate_fraction.is_normal()
            && exposure_fraction.is_normal()
            && rate_fraction < 1.0
            && exposure_fraction < 1.0
            && post.shape < 9_007_199_254_740_992.0
        {
            return Ok(ln_gamma(y + post.shape) - ln_gamma(post.shape) - ln_gamma(y + 1.0)
                + post.shape * rate_fraction.ln()
                + y * exposure_fraction.ln());
        }
        self.predictive_log_pmf_extreme(y, post, exposure)
    }

    #[cold]
    #[inline(never)]
    fn predictive_log_pmf_extreme(
        &self,
        y: f64,
        post: GammaHyperparameters,
        exposure: f64,
    ) -> Result<f64, ProbError> {
        if !self.exposure.is_finite() {
            return Err(ProbError::Numerical {
                message: "predictive rate unavailable after training exposure overflow".into(),
            });
        }
        let (scale, rate_units) = self.rate_parts();
        let ratio = (exposure / scale) / rate_units;
        let log_ratio = if ratio.is_normal() {
            ratio.ln()
        } else {
            exposure.ln() - scale.ln() - rate_units.ln()
        };
        // For y > 0, the beta ratio avoids subtracting two nearly equal log-gammas.
        // At y = 0 the combinatorial term is exactly zero regardless of shape.
        let log_coefficient = if y == 0.0 { 0.0 } else { -ln_beta(post.shape, y) - y.ln() };
        Ok(log_coefficient
            - weighted_log1p_exp(post.shape, log_ratio)
            - weighted_log1p_exp(y, -log_ratio))
    }

    /// `P(Y = y)` for a new count over `exposure`.
    ///
    /// # Errors
    ///
    /// A non-positive or non-finite `exposure`.
    pub fn predictive_pmf(&self, y: u64, exposure: f64) -> Result<f64, ProbError> {
        self.predictive_log_pmf(y, exposure).map(f64::exp)
    }

    /// Posterior predictive mean count over `exposure`.
    #[must_use]
    pub fn predictive_mean(&self, exposure: f64) -> f64 {
        let raw = exposure * self.mean();
        if raw.is_normal() || exposure == 0.0 {
            return raw;
        }
        let (scale, units) = self.rate_parts();
        let shape = self.posterior_kernel().shape;
        let ratio = (exposure / scale) / units;
        if ratio.is_normal() {
            shape * ratio
        } else if exposure > 0.0 {
            (exposure.ln() + shape.ln() - scale.ln() - units.ln()).exp()
        } else {
            raw
        }
    }

    /// Posterior predictive variance of the count over `exposure`.
    #[must_use]
    pub fn predictive_variance(&self, exposure: f64) -> f64 {
        let post = self.posterior_kernel();
        let raw = exposure * post.shape / post.rate * (1.0 + exposure / post.rate);
        if raw.is_normal() || exposure == 0.0 {
            raw
        } else {
            let (scale, units) = self.rate_parts();
            self.predictive_mean(exposure) * (1.0 + (exposure / scale) / units)
        }
    }

    /// The largest count a tabulated predictive mass function covers by default: the
    /// predictive mean plus eight predictive standard deviations plus ten. The negative
    /// binomial predictive has a geometric upper tail, so the mass beyond this bound is
    /// negligible for a table; a caller that needs the tail exactly reads the cdf instead.
    #[doc(hidden)]
    #[must_use]
    pub fn predictive_table_bound(&self, exposure: f64) -> u64 {
        let mean = self.predictive_mean(exposure);
        let sd = self.predictive_variance(exposure).sqrt();
        // A non-negative finite bound; a non-finite one saturates to the cast's limits.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a non-negative count bound; the float cast saturates"
        )]
        let bound = (mean + 8.0 * sd + 10.0) as u64;
        bound
    }

    /// `P(Y ≤ y)` for a new count over `exposure`.
    ///
    /// # Errors
    ///
    /// A non-positive or non-finite `exposure`.
    pub fn predictive_cdf(&self, y: u64, exposure: f64) -> Result<f64, ProbError> {
        let mut total = 0.0;
        for i in 0..=y {
            total += self.predictive_pmf(i, exposure)?;
        }
        Ok(total.min(1.0))
    }

    /// Smallest `y` with `P(Y ≤ y) ≥ p` for a new count over `exposure`.
    ///
    /// # Errors
    ///
    /// `p` outside `(0, 1)` or a non-positive `exposure`.
    pub fn predictive_quantile(&self, p: f64, exposure: f64) -> Result<u64, ProbError> {
        check_probability(p)?;
        let mut total = 0.0;
        let mut y = 0u64;
        loop {
            total += self.predictive_pmf(y, exposure)?;
            if total >= p || y == u64::from(u32::MAX) {
                return Ok(y);
            }
            y += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_predictive_table_bound_covers_the_mean_and_its_tail() {
        let prior = GammaHyperparameters { shape: 2.0, rate: 1.0 };
        let posterior = GammaPoissonPosterior::from_counts(prior, &[3, 5, 4], None).unwrap();
        let top = posterior.predictive_table_bound(2.0);
        assert!(top as f64 > posterior.predictive_mean(2.0));
        assert!(posterior.predictive_cdf(top, 2.0).unwrap() > 0.999_999);
    }

    use crate::prior::PriorSpec;

    fn beta_set(alpha: f64, beta: f64) -> PriorSet {
        let mut set = PriorSet::new();
        set.push(PriorSpec::Beta(BetaHyperparameters { alpha, beta }));
        set
    }

    #[test]
    fn beta_posterior_is_the_closed_form() {
        let post = BetaBinomialPosterior::new(BetaHyperparameters { alpha: 2.0, beta: 3.0 }, 7, 20)
            .unwrap();
        let p = post.posterior_kernel();
        assert_eq!((p.alpha, p.beta), (9.0, 16.0));
        assert!((post.mean() - 9.0 / 25.0).abs() < 1e-15);
        assert!((post.cdf(post.quantile(0.3).unwrap()) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn exceedance_counts_strictly_above_the_threshold() {
        let set = beta_set(1.0, 1.0);
        let post =
            BetaBinomialPosterior::from_exceedance(&set, &[1.0, 2.0, 2.0, 3.0, 5.0], 2.0).unwrap();
        assert_eq!((post.successes(), post.trials()), (2, 5));
    }

    #[test]
    fn marginal_likelihood_sums_to_one_over_counts() {
        let prior = BetaHyperparameters { alpha: 1.5, beta: 0.7 };
        let total: f64 = (0..=6)
            .map(|k| {
                BetaBinomialPosterior::new(prior, k, 6).unwrap().log_marginal_likelihood().exp()
            })
            .sum();
        assert!((total - 1.0).abs() < 1e-12);
    }

    #[test]
    fn gamma_posterior_keeps_tails_and_an_overflowing_combined_rate() {
        let exponential = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 1.0, rate: 1.0 },
            0,
            0.0,
        )
        .unwrap();
        assert!((exponential.cdf(1e-20) / 1e-20 - 1.0).abs() < 1e-12);
        assert!((exponential.quantile(1e-20).unwrap() / 1e-20 - 1.0).abs() < 1e-12);
        assert_eq!(exponential.cdf(f64::INFINITY).to_bits(), 1.0_f64.to_bits());
        assert!(exponential.credible_interval(1.0_f64.next_down()).is_ok());

        let combined = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 2.0, rate: 1e308 },
            0,
            1e308,
        )
        .unwrap();
        assert!((combined.mean() / 1e-308 - 1.0).abs() < 1e-12);
        assert!((combined.cdf(1e-308) - 0.593_994_150_290_161_9).abs() < 1e-12);
        assert!((combined.quantile(0.5).unwrap() / 8.391_734_950_083_3e-309 - 1.0).abs() < 1e-12);
        assert!((combined.predictive_mean(1e308) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn gamma_posterior_is_the_closed_form() {
        let post = GammaPoissonPosterior::from_counts(
            GammaHyperparameters { shape: 2.0, rate: 1.0 },
            &[3, 0, 4, 2],
            None,
        )
        .unwrap();
        let p = post.posterior_kernel();
        assert_eq!((p.shape, p.rate), (11.0, 5.0));
        assert!((post.cdf(post.quantile(0.9).unwrap()) - 0.9).abs() < 1e-12);
    }

    #[test]
    fn gamma_marginal_likelihood_matches_the_prior_predictive_chain() {
        let prior = GammaHyperparameters { shape: 2.0, rate: 1.5 };
        let all = GammaPoissonPosterior::from_counts(prior, &[3, 1], None).unwrap();
        let first = GammaPoissonPosterior::from_counts(prior, &[3], None).unwrap();
        let chain = first.log_marginal_likelihood() + first.predictive_log_pmf(1, 1.0).unwrap();
        assert!((all.log_marginal_likelihood() - chain).abs() < 1e-12);
    }

    #[test]
    fn predictive_gamma_pmf_survives_overflowing_rate_denominators() {
        let prior = GammaHyperparameters { shape: 2.0, rate: 1e308 };
        let post = GammaPoissonPosterior::from_totals(prior, 0, 0.0).unwrap();
        for (y, expected) in
            [(0, -2.0 * std::f64::consts::LN_2), (3, -3.0 * std::f64::consts::LN_2)]
        {
            assert!((post.predictive_log_pmf(y, 1e308).unwrap() - expected).abs() < 1e-12);
        }
        let post = GammaPoissonPosterior::from_totals(prior, 0, 1e308).unwrap();
        assert!(post.posterior().rate.is_infinite());
        assert!((post.predictive_log_pmf(0, 1e308).unwrap() + 2.0 * 1.5_f64.ln()).abs() < 1e-12);

        let stored_overflow =
            GammaPoissonPosterior::from_counts(prior, &[0, 0], Some(&[1e308; 2])).unwrap();
        assert!(matches!(
            stored_overflow.predictive_log_pmf(0, 1e308),
            Err(ProbError::Numerical { .. })
        ));
    }

    #[test]
    fn predictive_gamma_pmf_keeps_log_probability_when_fractions_lose_range() {
        let high_rate = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 2.0, rate: 1e300 },
            0,
            0.0,
        )
        .unwrap();
        let log_ratio = 1e-300_f64.ln() - 1e300_f64.ln();
        let expected = 2.0_f64.ln() + log_ratio;
        assert!((high_rate.predictive_log_pmf(1, 1e-300).unwrap() - expected).abs() < 1e-12);
        let low_rate = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 2.0, rate: 1e-300 },
            0,
            0.0,
        )
        .unwrap();
        assert!((low_rate.predictive_log_pmf(0, 1e300).unwrap() - 2.0 * log_ratio).abs() < 1e-12);

        let concentrated = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 1e300, rate: 1e308 },
            0,
            0.0,
        )
        .unwrap();
        let log_p = concentrated.predictive_log_pmf(0, 1e-100).unwrap();
        assert!((log_p / -1e-108 - 1.0).abs() < 5e-13);
    }

    #[test]
    fn predictive_gamma_pmf_keeps_the_count_coefficient_at_large_shapes() {
        let concentrated = GammaPoissonPosterior::from_totals(
            GammaHyperparameters { shape: 1e300, rate: 1e308 },
            0,
            0.0,
        )
        .unwrap();
        // This negative binomial is near Poisson(1), so P(Y = 1) is near exp(-1).
        assert!((concentrated.predictive_log_pmf(1, 1e8).unwrap() + 1.0).abs() < 5e-13);

        let shape = 9_007_199_254_740_992.0;
        let half =
            GammaPoissonPosterior::from_totals(GammaHyperparameters { shape, rate: 1.0 }, 0, 0.0)
                .unwrap();
        let log_p = half.predictive_log_pmf(1, 1.0).unwrap();
        let expected = (shape * 0.5).ln() - shape * std::f64::consts::LN_2;
        assert!((log_p - expected).abs() <= 1.0);
    }

    #[test]
    fn gaussian_fit_refuses_a_count_prior() {
        assert!(beta_set(1.0, 1.0).reject_count_priors().is_err());
    }

    /// A Beta(1e300, 1e300) prior is valid; its credible interval used to run the
    /// incomplete-beta fraction for 1e10 terms per bisection step. The law is a point mass at
    /// 1/2 to double precision, and the interval says so at once.
    #[test]
    fn beta_credible_interval_is_prompt_at_huge_prior_shapes() {
        let started = std::time::Instant::now();
        let prior = BetaHyperparameters { alpha: 1e300, beta: 1e300 };
        let post = BetaBinomialPosterior::new(prior, 0, 0).unwrap();
        let (lo, hi) = post.credible_interval(0.95).unwrap();
        assert!((lo - 0.5).abs() < 1e-15 && (hi - 0.5).abs() < 1e-15, "({lo}, {hi})");
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }

    /// The same for a Gamma(1e300, 1e300) prior, whose incomplete-gamma series stopped
    /// shrinking once `x / (a + n)` rounded to 1.
    #[test]
    fn gamma_credible_interval_is_prompt_at_huge_prior_shapes() {
        let started = std::time::Instant::now();
        let prior = GammaHyperparameters { shape: 1e300, rate: 1e300 };
        let post = GammaPoissonPosterior::from_totals(prior, 0, 1.0).unwrap();
        let (lo, hi) = post.credible_interval(0.95).unwrap();
        assert!((lo - 1.0).abs() < 1e-12 && (hi - 1.0).abs() < 1e-12, "({lo}, {hi})");
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
    }
}
