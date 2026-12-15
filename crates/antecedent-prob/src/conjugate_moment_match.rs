//! Conjugate moment-matching converters: Gaussian summary → Beta / Gamma.
//!
//! [`crate::prior::PriorSpec`] carries Gaussian coefficient priors for regression
//! and, for counts, [`crate::prior::PriorSpec::Beta`] and
//! [`crate::prior::PriorSpec::Gamma`]. A Gaussian
//! *summary* — a mean and a variance, however it was obtained (a composed
//! prior's moments, a posterior artifact's moments, a domain expert's
//! elicited belief) — cannot itself express a prior over a **bounded
//! proportion** or a **non-negative rate**: no Beta has variance greater
//! than `mean * (1 - mean)`, and no Gaussian respects either boundary. This
//! module converts such a summary into [`BetaHyperparameters`] or
//! [`GammaHyperparameters`] via two constructors per family, each with a
//! distinct, honest contract:
//!
//! * [`BetaHyperparameters::from_moments`] /
//!   [`GammaHyperparameters::from_moments`] match **both** `(mean,
//!   variance)` exactly. Prior strength ([`BetaHyperparameters::ess`] /
//!   [`GammaHyperparameters::ess`]) is whatever those moments imply — a
//!   derived consequence, read back after the fact, never requested.
//! * [`BetaHyperparameters::from_mean_and_ess`] /
//!   [`GammaHyperparameters::from_mean_and_ess`] match the mean and a
//!   caller-declared prior-strength `ess` exactly. There is no `variance`
//!   parameter: for either family, `mean` and `ess` alone determine every
//!   other moment, so a `variance` argument would have nothing to do.
//!
//! An earlier version of this module offered one three-argument
//! `from_moments(mean, variance, target_ess)` per family: moment-match to
//! `(mean, variance)`, then throw that match away and rescale to
//! `target_ess` instead. `variance` never affected the output under that
//! signature — the rescale replaced the moment-matched concentration
//! outright — which misnamed the function (it built from `(mean,
//! target_ess)`, not from moments) and made the Beta variant reject
//! satisfiable requests: `(mean=0.5, variance=0.3, target_ess=10.0)`
//! errored on the variance support check even though the value actually
//! *returned*, `Beta(6, 6)`, has no relationship to `0.3`. The two-
//! constructor split below replaces that signature.
//!
//! ## Scope: hyperparameters, consumed by the conjugate count backends
//!
//! The Gaussian regression backends ([`crate::conjugate`], [`crate::laplace`],
//! [`crate::hmc`], [`crate::gaussian_target`]) accept only a
//! [`crate::prior::GaussianCoefficientPrior`] design-matrix prior plus a
//! residual-variance model ([`crate::prior::GaussianVarianceModel`]) and refuse a
//! prior set that carries a Beta or Gamma. The hyperparameters built here are the
//! priors of [`crate::conjugate_counts::BetaBinomialPosterior`] (a proportion,
//! such as the probability that an outcome in a cell exceeds a threshold) and
//! [`crate::conjugate_counts::GammaPoissonPosterior`] (a Poisson rate), through
//! [`crate::prior::PriorSpec::Beta`] and [`crate::prior::PriorSpec::Gamma`].
//!
//! ## No silent clamping
//!
//! [`BetaHyperparameters::from_moments`] is only defined when `variance <
//! mean * (1 - mean)`; beyond that bound no Beta distribution has those
//! moments. Rather than clamp `mean` into some interior interval or cap
//! `variance` — which would silently hand back a prior whose moments differ
//! from what the caller asked for — out-of-support input is rejected via
//! [`ProbError`]. The comparison against the variance bound is exact (no
//! epsilon): a caller who needs to tolerate floating-point noise at the
//! boundary should pad their own `variance` before calling, so the padding
//! amount is visible at the call site instead of buried in this module.
//! [`BetaHyperparameters::from_mean_and_ess`] has no equivalent gate to
//! violate: every `(mean, ess >= 0)` request is satisfiable, because `alpha`
//! / `beta` are solved directly from `mean` and `ess` rather than inferred
//! from a separately supplied `variance`.
//!
//! ## ESS convention
//!
//! Both conversions report **prior-strength ESS** — the same notion
//! [`crate::external_prior`] reports for composed Gaussian priors (how much
//! evidence a prior's concentration is worth, in sample-size terms) — now
//! for two conjugate families:
//!
//! * **Beta**: `ess = α + β − 2`. This convention sets the flat reference
//!   prior `Beta(1, 1)` to `ess = 0` (zero pseudo-observations beyond
//!   uniform), which is exactly what makes `from_mean_and_ess(mean, 0.0)`
//!   degrade to a `Beta(1,1)`-equivalent-strength prior at the requested
//!   mean rather than to something vanishing or improper. Some references
//!   instead report `α + β` (total pseudo-count, under which `Beta(1,1)` is
//!   `ess = 2`); this module never uses that convention.
//! * **Gamma**: `ess = shape − 1`. Symmetric reasoning: the reference
//!   exponential prior `Gamma(shape=1, ·)` maps to `ess = 0`. Some
//!   references instead report `shape` itself (under which `Gamma(1, ·)` is
//!   `ess = 1`); this module never uses that convention.
//!
//! Neither convention is interchangeable with MCMC/autocorrelation ESS or
//! with Kish importance-weighting ESS — see the module docs on
//! [`crate::external_prior`] for that three-way distinction. This is a
//! fourth, family-specific accounting of the same prior-strength notion,
//! applied to conjugate families instead of a Gaussian coefficient's
//! precision.
//!
//! [`BetaHyperparameters::from_moments`] and
//! [`GammaHyperparameters::from_moments`] can report a **negative** `.ess()`.
//! Any `(mean, variance)` moment match weaker than the flat/reference prior
//! (Beta: total concentration `κ < 2`, i.e. `variance > mean * (1 - mean) /
//! 3`; Gamma: `shape < 1`, i.e. `variance > mean²`) has `α + β − 2 < 0` or
//! `shape − 1 < 0` respectively. This is deliberately **not** treated as an
//! error: `α > 0` and `β > 0` (or `shape > 0`, `rate > 0`) still hold, the
//! distribution is proper, and the negative value is a truthful report that
//! the supplied moments describe a prior weaker than the reference — useful
//! information in its own right (e.g. flagging a caller-supplied `variance`
//! as suspiciously large). [`BetaHyperparameters::from_mean_and_ess`] /
//! [`GammaHyperparameters::from_mean_and_ess`] reject a negative `ess`
//! *input* (a caller cannot request negative prior strength), which is a
//! distinct check from the *output* `.ess()` a moment match may report.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::ProbError;

/// `Beta(α, β)` conjugate hyperparameters.
///
/// See the module docs for the `ess = α + β − 2` convention and for why
/// [`Self::from_moments`] may report a negative [`Self::ess`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaHyperparameters {
    /// Shape `α > 0`.
    pub alpha: f64,
    /// Shape `β > 0`.
    pub beta: f64,
}

impl BetaHyperparameters {
    /// Moment-match a Beta prior to `(mean, variance)` exactly.
    ///
    /// Prior strength ([`Self::ess`]) is whatever the moments imply — a
    /// derived consequence, not a caller input. See
    /// [`Self::from_mean_and_ess`] to request a specific prior strength
    /// instead.
    ///
    /// # Errors
    ///
    /// - `mean` non-finite or not strictly inside `(0, 1)`.
    /// - `variance` non-finite, non-positive, or `>= mean * (1 - mean)` (no
    ///   Beta distribution has those moments — the comparison is exact, no
    ///   epsilon slack at the boundary).
    /// - The resulting `α` / `β` are non-finite (extreme inputs).
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn from_moments(mean: f64, variance: f64) -> Result<Self, ProbError> {
        if !(mean.is_finite() && mean > 0.0 && mean < 1.0) {
            return Err(ProbError::InvalidPrior {
                message: "beta_from_moments: mean must be finite and strictly inside (0, 1)",
            });
        }
        if !variance.is_finite() || !(variance > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "beta_from_moments: variance must be finite and > 0",
            });
        }
        // Total concentration implied by the moments: kappa > 0 iff
        // variance < mean * (1 - mean), the Beta support bound.
        let kappa = mean * (1.0 - mean) / variance - 1.0;
        if !(kappa > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "beta_from_moments: variance must be < mean * (1 - mean) for a Beta \
                          distribution to have these moments",
            });
        }
        let (alpha, beta) = if kappa.is_infinite() {
            // Compute each shape before the concentration, which may exceed
            // f64 even when both individual shapes are representable.
            let bound = mean * (1.0 - mean);
            (mean * bound / variance - mean, (1.0 - mean) * bound / variance - (1.0 - mean))
        } else {
            (mean * kappa, (1.0 - mean) * kappa)
        };
        if !alpha.is_finite() || !beta.is_finite() || !(alpha > 0.0) || !(beta > 0.0) {
            return Err(ProbError::Numerical {
                message: "beta_from_moments: alpha/beta non-finite or non-positive".into(),
            });
        }
        Ok(Self { alpha, beta })
    }

    /// Build a Beta prior from `mean` and a caller-declared prior-strength
    /// `ess` exactly. No `variance` parameter — `mean` and `ess` alone
    /// determine `α` and `β`.
    ///
    /// `ess = 0` returns a prior with the same strength as the flat
    /// reference `Beta(1, 1)` at the requested mean (never a vanishing or
    /// improper one).
    ///
    /// # Errors
    ///
    /// - `mean` non-finite or not strictly inside `(0, 1)`.
    /// - `ess` non-finite or negative.
    /// - The resulting `α` / `β` are non-finite or non-positive (`ess` large
    ///   enough to overflow).
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn from_mean_and_ess(mean: f64, ess: f64) -> Result<Self, ProbError> {
        if !(mean.is_finite() && mean > 0.0 && mean < 1.0) {
            return Err(ProbError::InvalidPrior {
                message: "beta_from_mean_and_ess: mean must be finite and strictly inside (0, 1)",
            });
        }
        if !ess.is_finite() || ess < 0.0 {
            return Err(ProbError::InvalidPrior {
                message: "beta_from_mean_and_ess: ess must be finite and >= 0",
            });
        }
        let total = ess + 2.0;
        let alpha = mean * total;
        let beta = (1.0 - mean) * total;
        if !alpha.is_finite() || !beta.is_finite() || !(alpha > 0.0) || !(beta > 0.0) {
            return Err(ProbError::Numerical {
                message: "beta_from_mean_and_ess: alpha/beta non-finite or non-positive".into(),
            });
        }
        Ok(Self { alpha, beta })
    }

    /// Mean `α / (α + β)`.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let total = self.alpha + self.beta;
        if total.is_infinite() && self.alpha.is_finite() && self.beta.is_finite() {
            (self.alpha / 2.0) / (self.alpha / 2.0 + self.beta / 2.0)
        } else {
            self.alpha / total
        }
    }

    /// Variance `αβ / ((α + β)² (α + β + 1))`.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let total = self.alpha + self.beta;
        let numerator = self.alpha * self.beta;
        let denominator = total * total * (total + 1.0);
        let ordinary = numerator / denominator;
        if ordinary.is_finite() && numerator.is_normal() && denominator.is_normal() {
            ordinary
        } else if self.alpha > 0.0
            && self.beta > 0.0
            && self.alpha.is_finite()
            && self.beta.is_finite()
        {
            // Normalize both shapes independently: subtracting a rounded mean
            // from one can erase the smaller shape entirely.
            let (a, b, sum, inverse) = if total.is_infinite() {
                let a = self.alpha / 2.0;
                let b = self.beta / 2.0;
                let sum = a + b;
                (a, b, sum, 0.5 / sum)
            } else {
                (self.alpha, self.beta, total, 1.0 / (total + 1.0))
            };
            (a / sum) * (b / sum) * inverse
        } else {
            ordinary
        }
    }

    /// Prior-strength ESS under this module's convention: `α + β − 2` (see
    /// module docs, including when this may be negative for
    /// [`Self::from_moments`]).
    #[must_use]
    pub fn ess(&self) -> f64 {
        self.alpha + self.beta - 2.0
    }

    /// Validate finite, strictly positive shapes.
    ///
    /// # Errors
    ///
    /// A non-finite or non-positive `α` or `β`.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn validate(self) -> Result<(), ProbError> {
        if !(self.alpha > 0.0 && self.alpha.is_finite() && self.beta > 0.0 && self.beta.is_finite())
        {
            return Err(ProbError::InvalidPrior { message: "Beta shapes must be finite and > 0" });
        }
        Ok(())
    }
}

/// `Gamma(shape, rate)` conjugate hyperparameters.
///
/// See the module docs for the `ess = shape − 1` convention and for why
/// [`Self::from_moments`] may report a negative [`Self::ess`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GammaHyperparameters {
    /// Shape `> 0`.
    pub shape: f64,
    /// Rate `> 0` (`mean = shape / rate`).
    pub rate: f64,
}

impl GammaHyperparameters {
    /// Moment-match a Gamma prior to `(mean, variance)` exactly.
    ///
    /// Prior strength ([`Self::ess`]) is whatever the moments imply — a
    /// derived consequence, not a caller input. See
    /// [`Self::from_mean_and_ess`] to request a specific prior strength
    /// instead.
    ///
    /// # Errors
    ///
    /// - `mean` non-finite or non-positive.
    /// - `variance` non-finite or non-positive.
    /// - The resulting `shape` / `rate` are non-finite or non-positive
    ///   (extreme inputs).
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn from_moments(mean: f64, variance: f64) -> Result<Self, ProbError> {
        if !mean.is_finite() || !(mean > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "gamma_from_moments: mean must be finite and > 0",
            });
        }
        if !variance.is_finite() || !(variance > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "gamma_from_moments: variance must be finite and > 0",
            });
        }
        // No support bound exists for Gamma beyond mean > 0, variance > 0 —
        // unlike Beta, any positive variance is achievable at a given
        // positive mean via some shape.
        let square = mean * mean;
        let rate = mean / variance;
        let shape = if square.is_normal() { square / variance } else { mean * rate };
        if !shape.is_finite() || !rate.is_finite() || !(shape > 0.0) || !(rate > 0.0) {
            return Err(ProbError::Numerical {
                message: "gamma_from_moments: shape/rate non-finite or non-positive".into(),
            });
        }
        Ok(Self { shape, rate })
    }

    /// Build a Gamma prior from `mean` and a caller-declared prior-strength
    /// `ess` exactly. No `variance` parameter — `mean` and `ess` alone
    /// determine `shape` and `rate`.
    ///
    /// `ess = 0` returns `Gamma(shape=1, ·)` — the reference exponential
    /// prior — at the requested mean (never a vanishing or improper one).
    ///
    /// # Errors
    ///
    /// - `mean` non-finite or non-positive.
    /// - `ess` non-finite or negative.
    /// - The resulting `shape` / `rate` are non-finite or non-positive
    ///   (`ess` large enough to overflow).
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn from_mean_and_ess(mean: f64, ess: f64) -> Result<Self, ProbError> {
        if !mean.is_finite() || !(mean > 0.0) {
            return Err(ProbError::InvalidPrior {
                message: "gamma_from_mean_and_ess: mean must be finite and > 0",
            });
        }
        if !ess.is_finite() || ess < 0.0 {
            return Err(ProbError::InvalidPrior {
                message: "gamma_from_mean_and_ess: ess must be finite and >= 0",
            });
        }
        let shape = ess + 1.0;
        let rate = shape / mean;
        if !shape.is_finite() || !rate.is_finite() || !(rate > 0.0) {
            return Err(ProbError::Numerical {
                message: "gamma_from_mean_and_ess: shape/rate non-finite or non-positive".into(),
            });
        }
        Ok(Self { shape, rate })
    }

    /// Mean `shape / rate`.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.shape / self.rate
    }

    /// Variance `shape / rate²`.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let squared_rate = self.rate * self.rate;
        if squared_rate.is_normal() {
            self.shape / squared_rate
        } else {
            (self.shape / self.rate) / self.rate
        }
    }

    /// Prior-strength ESS under this module's convention: `shape − 1` (see
    /// module docs, including when this may be negative for
    /// [`Self::from_moments`]).
    #[must_use]
    pub fn ess(&self) -> f64 {
        self.shape - 1.0
    }

    /// Validate finite, strictly positive shape and rate.
    ///
    /// # Errors
    ///
    /// A non-finite or non-positive shape or rate.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "negated comparison is deliberate: a NaN input must take the rejecting branch, which the un-negated form would let through"
    )]
    pub fn validate(self) -> Result<(), ProbError> {
        if !(self.shape > 0.0 && self.shape.is_finite() && self.rate > 0.0 && self.rate.is_finite())
        {
            return Err(ProbError::InvalidPrior {
                message: "Gamma shape and rate must be finite and > 0",
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-9;

    #[test]
    fn beta_matching_preserves_ordinary_bits_and_handles_extremes() {
        for mean in [0.1, 0.25, 0.5, 0.8] {
            for fraction in [0.1, 0.25, 0.5, 0.9] {
                let variance = mean * (1.0 - mean) * fraction;
                let kappa = mean * (1.0 - mean) / variance - 1.0;
                let h = BetaHyperparameters::from_moments(mean, variance).unwrap();
                assert_eq!(h.alpha.to_bits(), (mean * kappa).to_bits());
                assert_eq!(h.beta.to_bits(), ((1.0 - mean) * kappa).to_bits());
            }
        }
        let h = BetaHyperparameters::from_moments(0.5, f64::from_bits(1 << 48)).unwrap();
        assert_eq!(h.alpha.to_bits(), 2f64.powi(1023).to_bits());
        assert_eq!(h.beta.to_bits(), 2f64.powi(1023).to_bits());
    }

    #[test]
    fn gamma_matching_preserves_ordinary_bits_and_handles_extremes() {
        for mean in [0.1, 0.5, 1.0, 3.0, 20.0] {
            for variance in [0.2, 0.8, 2.0, 11.0] {
                let h = GammaHyperparameters::from_moments(mean, variance).unwrap();
                assert_eq!(h.shape.to_bits(), (mean * mean / variance).to_bits());
                assert_eq!(h.rate.to_bits(), (mean / variance).to_bits());
            }
        }
        for mean in [2f64.powi(600), 2f64.powi(-600)] {
            let h = GammaHyperparameters::from_moments(mean, mean).unwrap();
            assert_eq!(h.shape.to_bits(), mean.to_bits());
            assert_eq!(h.rate.to_bits(), 1.0_f64.to_bits());
        }
    }

    #[test]
    fn gamma_variance_preserves_ordinary_bits_and_handles_extremes() {
        for shape in [0.1, 0.5, 1.0, 3.0, 20.0] {
            for rate in [0.2, 0.8, 2.0, 11.0] {
                let h = GammaHyperparameters { shape, rate };
                assert_eq!(h.variance().to_bits(), (shape / (rate * rate)).to_bits());
            }
        }
        let small = 2f64.powi(-600);
        assert_eq!(
            GammaHyperparameters { shape: small, rate: small }.variance().to_bits(),
            2f64.powi(600).to_bits()
        );
        let large = 2f64.powi(600);
        assert_eq!(
            GammaHyperparameters { shape: large, rate: large }.variance().to_bits(),
            2f64.powi(-600).to_bits()
        );
    }

    #[test]
    fn beta_moments_preserve_ordinary_bits_and_handle_extremes() {
        for alpha in [0.1, 0.5, 1.0, 3.0, 20.0] {
            for beta in [0.2, 0.8, 2.0, 11.0] {
                let h = BetaHyperparameters { alpha, beta };
                let total = alpha + beta;
                assert_eq!(h.mean().to_bits(), (alpha / total).to_bits());
                assert_eq!(
                    h.variance().to_bits(),
                    ((alpha * beta) / (total * total * (total + 1.0))).to_bits()
                );
            }
        }
        for (shape, expected) in [(2f64.powi(600), 2f64.powi(-603)), (2f64.powi(-600), 0.25)] {
            let h = BetaHyperparameters { alpha: shape, beta: shape };
            assert_eq!(h.mean().to_bits(), 0.5_f64.to_bits());
            assert_eq!(h.variance().to_bits(), expected.to_bits());
        }
        for (alpha, beta) in [(2f64.powi(600), 2f64.powi(500)), (2f64.powi(500), 2f64.powi(600))] {
            let h = BetaHyperparameters { alpha, beta };
            assert_eq!(h.variance().to_bits(), 2f64.powi(-700).to_bits());
        }
        let h = BetaHyperparameters { alpha: 2f64.powi(1023), beta: 2f64.powi(1023) };
        assert_eq!(h.mean().to_bits(), 0.5_f64.to_bits());
        assert_eq!(h.variance().to_bits(), f64::from_bits(1 << 48).to_bits());
    }

    #[test]
    fn beta_from_moments_round_trips_input_moments() {
        // mean=0.3, var=0.02: kappa = 0.21/0.02 - 1 = 9.5, so alpha=2.85,
        // beta=6.65, ess=kappa-2=7.5. from_moments matches both moments
        // exactly; there is no rescale to undo.
        let h = BetaHyperparameters::from_moments(0.3, 0.02).unwrap();
        assert!((h.alpha - 2.85).abs() < TOL);
        assert!((h.beta - 6.65).abs() < TOL);
        assert!((h.mean() - 0.3).abs() < TOL);
        assert!((h.variance() - 0.02).abs() < TOL);
        assert!((h.ess() - 7.5).abs() < TOL);
    }

    #[test]
    fn beta_from_moments_can_report_negative_ess() {
        // mean=0.5, var=0.24: support bound is 0.25, so this is a valid
        // (barely) moment match, but kappa = 0.25/0.24 - 1 ~= 0.041667 < 2,
        // so ess = kappa - 2 < 0. alpha/beta stay positive and proper; the
        // negative ess is a truthful report of a prior weaker than the
        // flat reference, not an error.
        let h = BetaHyperparameters::from_moments(0.5, 0.24).unwrap();
        assert!(h.alpha > 0.0 && h.beta > 0.0);
        assert!(h.ess() < 0.0);
        assert!((h.mean() - 0.5).abs() < TOL);
        assert!((h.variance() - 0.24).abs() < 1e-6);
    }

    #[test]
    fn beta_from_mean_and_ess_zero_is_beta_1_1_strength_at_requested_mean() {
        // No variance argument to satisfy here; ess=0 must give ess()==0
        // (Beta(1,1) strength) at mean=0.3, not a vanishing or improper
        // prior. total = 0 + 2 = 2; alpha=0.6, beta=1.4.
        let h = BetaHyperparameters::from_mean_and_ess(0.3, 0.0).unwrap();
        assert!((h.alpha - 0.6).abs() < TOL);
        assert!((h.beta - 1.4).abs() < TOL);
        assert!((h.mean() - 0.3).abs() < TOL);
        assert!(h.ess().abs() < TOL);
        assert!(h.alpha > 0.0 && h.beta > 0.0);
    }

    #[test]
    fn beta_from_mean_and_ess_matches_any_nonnegative_request() {
        // Unlike from_moments, every (mean, ess >= 0) pair is satisfiable —
        // no support gate to violate, including the value that from_moments
        // rejects as out-of-support when read as a variance.
        let h = BetaHyperparameters::from_mean_and_ess(0.5, 10.0).unwrap();
        assert!((h.alpha - 6.0).abs() < TOL);
        assert!((h.beta - 6.0).abs() < TOL);
        assert!((h.mean() - 0.5).abs() < TOL);
        assert!((h.ess() - 10.0).abs() < TOL);
    }

    #[test]
    fn gamma_from_moments_round_trips_input_moments() {
        // mean=4.0, var=2.0: shape = 16/2 = 8, rate = 4/2 = 2, ess = 7.
        let h = GammaHyperparameters::from_moments(4.0, 2.0).unwrap();
        assert!((h.shape - 8.0).abs() < TOL);
        assert!((h.rate - 2.0).abs() < TOL);
        assert!((h.mean() - 4.0).abs() < TOL);
        assert!((h.variance() - 2.0).abs() < TOL);
        assert!((h.ess() - 7.0).abs() < TOL);
    }

    #[test]
    fn gamma_from_moments_can_report_negative_ess() {
        // mean=4.0, var=32.0: shape = 16/32 = 0.5 < 1, so ess = shape - 1 <
        // 0. shape/rate stay positive and proper; the negative ess is a
        // truthful report of a prior weaker than the reference exponential.
        let h = GammaHyperparameters::from_moments(4.0, 32.0).unwrap();
        assert!(h.shape > 0.0 && h.rate > 0.0);
        assert!(h.ess() < 0.0);
        assert!((h.mean() - 4.0).abs() < TOL);
        assert!((h.variance() - 32.0).abs() < 1e-6);
    }

    #[test]
    fn gamma_from_mean_and_ess_zero_is_reference_exponential_at_requested_mean() {
        // No variance argument to satisfy here; ess=0 must give shape=1 (the
        // reference exponential), not a vanishing or improper prior.
        let h = GammaHyperparameters::from_mean_and_ess(4.0, 0.0).unwrap();
        assert!((h.shape - 1.0).abs() < TOL);
        assert!((h.rate - 0.25).abs() < TOL);
        assert!((h.mean() - 4.0).abs() < TOL);
        assert!(h.ess().abs() < TOL);
        assert!(h.shape > 0.0 && h.rate > 0.0);
    }

    #[test]
    fn gamma_from_mean_and_ess_matches_any_nonnegative_request() {
        let h = GammaHyperparameters::from_mean_and_ess(4.0, 7.0).unwrap();
        assert!((h.shape - 8.0).abs() < TOL);
        assert!((h.rate - 2.0).abs() < TOL);
        assert!((h.mean() - 4.0).abs() < TOL);
        assert!((h.ess() - 7.0).abs() < TOL);
    }

    #[test]
    fn moment_match_constructors_refuse_unsatisfiable_or_malformed_inputs() {
        let nan = f64::NAN;
        let inf = f64::INFINITY;
        // (case, constructor refused?). Variance equal to the support bound
        // (mean*(1-mean) = 0.25) is refused with no epsilon slack.
        let cases: Vec<(&str, bool)> = vec![
            (
                "beta moments: variance == support bound",
                BetaHyperparameters::from_moments(0.5, 0.25).is_err(),
            ),
            (
                "beta moments: variance > support bound",
                BetaHyperparameters::from_moments(0.5, 0.3).is_err(),
            ),
            ("beta moments: mean 0", BetaHyperparameters::from_moments(0.0, 0.01).is_err()),
            ("beta moments: mean 1", BetaHyperparameters::from_moments(1.0, 0.01).is_err()),
            ("beta moments: mean < 0", BetaHyperparameters::from_moments(-0.1, 0.01).is_err()),
            ("beta moments: mean > 1", BetaHyperparameters::from_moments(1.1, 0.01).is_err()),
            ("beta moments: NaN mean", BetaHyperparameters::from_moments(nan, 0.02).is_err()),
            ("beta moments: NaN variance", BetaHyperparameters::from_moments(0.3, nan).is_err()),
            (
                "beta moments: infinite variance",
                BetaHyperparameters::from_moments(0.3, inf).is_err(),
            ),
            ("beta moments: infinite mean", BetaHyperparameters::from_moments(inf, 0.02).is_err()),
            ("beta moments: zero variance", BetaHyperparameters::from_moments(0.3, 0.0).is_err()),
            (
                "beta moments: negative variance",
                BetaHyperparameters::from_moments(0.3, -0.01).is_err(),
            ),
            ("beta mean/ess: mean 0", BetaHyperparameters::from_mean_and_ess(0.0, 1.0).is_err()),
            ("beta mean/ess: mean 1", BetaHyperparameters::from_mean_and_ess(1.0, 1.0).is_err()),
            (
                "beta mean/ess: negative ess",
                BetaHyperparameters::from_mean_and_ess(0.3, -1.0).is_err(),
            ),
            ("beta mean/ess: NaN mean", BetaHyperparameters::from_mean_and_ess(nan, 1.0).is_err()),
            ("beta mean/ess: NaN ess", BetaHyperparameters::from_mean_and_ess(0.3, nan).is_err()),
            (
                "beta mean/ess: infinite ess",
                BetaHyperparameters::from_mean_and_ess(0.3, inf).is_err(),
            ),
            ("gamma moments: zero mean", GammaHyperparameters::from_moments(0.0, 1.0).is_err()),
            (
                "gamma moments: negative mean",
                GammaHyperparameters::from_moments(-1.0, 1.0).is_err(),
            ),
            ("gamma moments: zero variance", GammaHyperparameters::from_moments(4.0, 0.0).is_err()),
            (
                "gamma moments: negative variance",
                GammaHyperparameters::from_moments(4.0, -1.0).is_err(),
            ),
            ("gamma moments: NaN mean", GammaHyperparameters::from_moments(nan, 2.0).is_err()),
            ("gamma moments: NaN variance", GammaHyperparameters::from_moments(4.0, nan).is_err()),
            (
                "gamma moments: infinite variance",
                GammaHyperparameters::from_moments(4.0, inf).is_err(),
            ),
            (
                "gamma mean/ess: zero mean",
                GammaHyperparameters::from_mean_and_ess(0.0, 1.0).is_err(),
            ),
            (
                "gamma mean/ess: negative mean",
                GammaHyperparameters::from_mean_and_ess(-1.0, 1.0).is_err(),
            ),
            (
                "gamma mean/ess: negative ess",
                GammaHyperparameters::from_mean_and_ess(4.0, -1.0).is_err(),
            ),
            (
                "gamma mean/ess: NaN mean",
                GammaHyperparameters::from_mean_and_ess(nan, 2.0).is_err(),
            ),
            ("gamma mean/ess: NaN ess", GammaHyperparameters::from_mean_and_ess(4.0, nan).is_err()),
            (
                "gamma mean/ess: infinite ess",
                GammaHyperparameters::from_mean_and_ess(4.0, inf).is_err(),
            ),
        ];
        for (case, refused) in cases {
            assert!(refused, "{case} must be refused");
        }
    }
}
