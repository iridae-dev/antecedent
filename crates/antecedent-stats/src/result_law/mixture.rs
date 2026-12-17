//! The finite Gaussian mixture form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::sample_categorical;

use super::draws::DrawsLaw;
use super::error::{
    CANCEL_STRIDE, LawForm, Operation, ResultLawError, admit_cells, check_cancel, invalid, shape,
};
use super::gaussian::GaussianLaw;
use super::support::{
    LinearFunctional, PROBABILITY_SUM_TOLERANCE, check_map, check_open_probability, check_point,
    check_tolerance, normal_cdf, normal_density,
};

/// The sum of weights, added in ascending [`f64::total_cmp`] order from `+0.0`, so the result
/// does not depend on the order the weights were listed in. An empty sum is `+0.0`.
#[must_use]
pub fn canonical_weight_sum(weights: impl IntoIterator<Item = f64>) -> f64 {
    antecedent_core::canonical_order::multiset(
        weights.into_iter().map(antecedent_core::canonical_order::TotalReal).collect::<Vec<_>>(),
    )
    .into_iter()
    .fold(0.0, |sum, weight| sum + weight.0)
}

/// What the weights of a mixture are. The label is published with every result built on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum MixtureBasis {
    /// Posterior probabilities of the points of a hyperparameter grid.
    PosteriorOverHyperparameterGrid,
    /// Posterior probabilities of structures.
    PosteriorOverStructures,
    /// Predictive stacking weights: the share of a predictive mixture fitted on validation
    /// evidence. They are not posterior probabilities and make no claim about which structure
    /// is true.
    PredictiveStacking,
    /// A prior over the members of a set, declared by the analyst. The mixture holds under that
    /// prior and says nothing about which member is true.
    DeclaredPrior,
}

impl MixtureBasis {
    /// Stable `snake_case` label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PosteriorOverHyperparameterGrid => "posterior_over_hyperparameter_grid",
            Self::PosteriorOverStructures => "posterior_over_structures",
            Self::PredictiveStacking => "predictive_stacking",
            Self::DeclaredPrior => "declared_prior",
        }
    }

    /// Whether the weights are posterior probabilities. Stacking weights and a declared prior
    /// are not.
    #[must_use]
    pub const fn weights_are_posterior_probabilities(self) -> bool {
        matches!(self, Self::PosteriorOverHyperparameterGrid | Self::PosteriorOverStructures)
    }

    /// Canonical tag word; append-only.
    pub(super) const fn tag(self) -> u64 {
        match self {
            Self::PosteriorOverHyperparameterGrid => 1,
            Self::PosteriorOverStructures => 2,
            Self::PredictiveStacking => 3,
            Self::DeclaredPrior => 4,
        }
    }
}

/// A quantile known to lie in `(lower, upper]`, with `upper - lower <= tolerance`.
///
/// The bracket is certified: the exact CDF is below the level at `lower` and at or above it at
/// `upper`. A closed-form quantile is returned with `lower == upper` and a tolerance of zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedQuantile {
    lower: f64,
    upper: f64,
    tolerance: f64,
}

impl CertifiedQuantile {
    /// A quantile known exactly to double precision.
    pub(super) const fn exact(value: f64) -> Self {
        Self { lower: value, upper: value, tolerance: 0.0 }
    }

    /// The lower end of the bracket.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper end of the bracket.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }

    /// The tolerance the caller declared (zero for a closed-form quantile).
    #[must_use]
    pub const fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The width of the bracket, at most the tolerance.
    #[must_use]
    pub fn width(&self) -> f64 {
        self.upper - self.lower
    }

    /// The midpoint of the bracket.
    #[must_use]
    pub fn midpoint(&self) -> f64 {
        self.lower.midpoint(self.upper)
    }
}

/// A finite mixture of Gaussian laws of equal dimension.
///
/// The CDF and density of every linear functional are exact weighted sums of the component
/// values. The quantile has no closed form, so it is found by bracketing the exact CDF to a
/// declared tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureLaw {
    weights: Vec<f64>,
    components: Vec<GaussianLaw>,
    basis: MixtureBasis,
}

impl MixtureLaw {
    /// A mixture with non-negative finite `weights` summing to one within
    /// [`PROBABILITY_SUM_TOLERANCE`]; they are stored divided by their sum. The sum is
    /// accumulated in ascending weight order, while weights remain paired with their components.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for no components, a weight count different from the
    /// component count, a negative or non-finite weight, weights not summing to one, or
    /// components of different dimension.
    pub fn new(
        weights: Vec<f64>,
        components: Vec<GaussianLaw>,
        basis: MixtureBasis,
    ) -> Result<Self, ResultLawError> {
        if components.is_empty() || weights.len() != components.len() {
            return Err(invalid(
                LawForm::Mixture,
                "a mixture needs one weight per component and at least one component",
            ));
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(invalid(LawForm::Mixture, "the weights must be finite and non-negative"));
        }
        // Accumulation order must not depend on the caller's permutation of weighted
        // components: otherwise rounding changes the normalized values and their identity.
        let total = canonical_weight_sum(weights.iter().copied());
        if (total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
            return Err(invalid(LawForm::Mixture, "the weights must sum to one"));
        }
        let k = components[0].dimension();
        if components.iter().any(|c| c.dimension() != k) {
            return Err(invalid(LawForm::Mixture, "the components must have equal dimension"));
        }
        let weights = weights.into_iter().map(|w| w / total).collect();
        Ok(Self { weights, components, basis })
    }

    /// The number of coordinates.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.components[0].dimension()
    }

    /// The normalised weights.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The components.
    #[must_use]
    pub fn components(&self) -> &[GaussianLaw] {
        &self.components
    }

    /// What the weights are.
    #[must_use]
    pub const fn basis(&self) -> MixtureBasis {
        self.basis
    }

    // Retain zero weights in the published fit, but never evaluate their
    // moments. Even a finite inactive mean can overflow a squared deviation.
    fn active(&self) -> impl Iterator<Item = (f64, &GaussianLaw)> {
        self.weights.iter().copied().zip(&self.components).filter(|(weight, _)| *weight > 0.0)
    }

    /// The `(weight, mean, variance)` of a functional under each active component.
    fn functional_components(
        &self,
        functional: &LinearFunctional,
    ) -> Result<Vec<(f64, f64, f64)>, ResultLawError> {
        self.active()
            .map(|(w, c)| c.functional_moments(functional).map(|(m, v)| (w, m, v)))
            .collect()
    }

    /// The exact CDF of a linear functional: `sum_c w_c F_c(t)`.
    ///
    /// # Errors
    /// Shape errors for a functional of another dimension; [`ResultLawError::Domain`] for a
    /// `NaN` point.
    pub fn cdf(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Cdf, t)?;
        let parts = self.functional_components(functional)?;
        Ok(parts.iter().map(|&(w, m, v)| w * normal_cdf(m, v, t)).sum::<f64>().min(1.0))
    }

    /// The exact density of a linear functional: `sum_c w_c f_c(t)`.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] when a component of positive weight has zero variance on
    /// the functional; shape errors as [`Self::cdf`].
    pub fn density(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Density, t)?;
        let parts = self.functional_components(functional)?;
        let mut total = 0.0;
        for (w, m, v) in parts {
            total += w * normal_density(LawForm::Mixture, m, v, t)?;
        }
        Ok(total)
    }

    /// The mean: `sum_c w_c mu_c`.
    #[must_use]
    pub fn mean(&self) -> Vec<f64> {
        let k = self.dimension();
        let mut mean = vec![0.0; k];
        for (w, c) in self.active() {
            for (m, x) in mean.iter_mut().zip(c.mean()) {
                *m += w * x;
            }
        }
        mean
    }

    /// The covariance by the law of total variance:
    /// `sum_c w_c (C_c + (mu_c - mu)(mu_c - mu)')`, `k x k` row-major.
    #[must_use]
    pub fn covariance(&self) -> Vec<f64> {
        let k = self.dimension();
        let mean = self.mean();
        let mut total = vec![0.0; k * k];
        for (w, c) in self.active() {
            let scale = w.sqrt();
            for r in 0..k {
                let dr = scale * (c.mean()[r] - mean[r]);
                for q in r..k {
                    let dq = scale * (c.mean()[q] - mean[q]);
                    total[r * k + q] += w * c.covariance()[r * k + q] + dr * dq;
                }
            }
        }
        for r in 0..k {
            for q in 0..r {
                total[r * k + q] = total[q * k + r];
            }
        }
        total
    }

    /// The variance of a linear functional by the law of total variance:
    /// `sum_c w_c (v_c + (m_c - m)^2)` with `m = sum_c w_c m_c`.
    ///
    /// # Errors
    /// Shape errors for a functional of another dimension.
    pub fn variance(&self, functional: &LinearFunctional) -> Result<f64, ResultLawError> {
        let parts = self.functional_components(functional)?;
        let mean: f64 = parts.iter().map(|&(w, m, _)| w * m).sum();
        let variance: f64 =
            parts.iter().map(|&(w, m, v)| w * v + (w.sqrt() * (m - mean)).powi(2)).sum();
        Ok(variance.max(0.0))
    }

    /// The `p` quantile of a linear functional, bracketed from the exact CDF.
    ///
    /// The result `(lower, upper]` has `CDF(lower) < p <= CDF(upper)` and
    /// `upper - lower <= tolerance`, so the exact quantile lies in it. The search starts from
    /// the range of the component quantiles (every mixture quantile lies between the smallest
    /// and largest component quantile at the same level), widens only to repair rounding, and
    /// then halves the bracket; each step evaluates the exact CDF.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for `p` outside `(0, 1)` or a tolerance that is not positive
    /// and finite; [`ResultLawError::ToleranceUnreachable`] when the tolerance is below the
    /// spacing of doubles at the solution; [`ResultLawError::Cancelled`] on cancellation.
    pub fn quantile(
        &self,
        functional: &LinearFunctional,
        p: f64,
        tolerance: f64,
        ctx: &ExecutionContext,
    ) -> Result<CertifiedQuantile, ResultLawError> {
        check_open_probability(Operation::Quantile, p)?;
        check_tolerance(tolerance)?;
        let parts = self.functional_components(functional)?;
        let cdf = |t: f64| -> f64 {
            parts.iter().map(|&(w, m, v)| w * normal_cdf(m, v, t)).sum::<f64>().min(1.0)
        };
        let z = crate::special::normal_ppf(p);
        let (mut lower, mut upper) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(_, m, v) in &parts {
            let q = if v <= 0.0 { m } else { m + v.sqrt() * z };
            lower = lower.min(q);
            upper = upper.max(q);
        }
        // Repair rounding: ensure CDF(lower) < p <= CDF(upper).
        let spread = (upper - lower).max(1e-9 * lower.abs().max(upper.abs())).max(1e-9);
        let (mut step, mut guard) = (spread, 0_u32);
        while cdf(upper) < p {
            check_cancel(ctx)?;
            upper += step;
            step *= 2.0;
            guard += 1;
            if guard > 2200 || !upper.is_finite() {
                return Err(ResultLawError::ToleranceUnreachable { requested: tolerance });
            }
        }
        let (mut step, mut guard) = (spread, 0_u32);
        while cdf(lower) >= p {
            check_cancel(ctx)?;
            lower -= step;
            step *= 2.0;
            guard += 1;
            if guard > 2200 || !lower.is_finite() {
                return Err(ResultLawError::ToleranceUnreachable { requested: tolerance });
            }
        }
        while upper - lower > tolerance {
            check_cancel(ctx)?;
            let mid = lower.midpoint(upper);
            if mid <= lower || mid >= upper {
                return Err(ResultLawError::ToleranceUnreachable { requested: tolerance });
            }
            if cdf(mid) < p {
                lower = mid;
            } else {
                upper = mid;
            }
        }
        Ok(CertifiedQuantile { lower, upper, tolerance })
    }

    /// `n` exact draws: a component by weight, then a draw from it.
    ///
    /// # Errors
    /// Admission or cancellation from the context.
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        let k = self.dimension();
        let cells = n.checked_mul(k).ok_or_else(|| shape("the draw table is too large"))?;
        let _lease = admit_cells(ctx, cells, 8, "mixture draw table")?;
        let mut values = vec![0.0; cells];
        let mut scratch = vec![0.0; k];
        for (row, out) in values.chunks_exact_mut(k).enumerate() {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let component = sample_categorical(rng, &self.weights)
                .ok_or_else(|| invalid(LawForm::Mixture, "the weights carry no mass"))?;
            self.components[component].sample_row(rng, &mut scratch, out);
        }
        DrawsLaw::from_sample(values, k)
    }

    /// The exact image under `x -> a x + shift`, componentwise, with the same weights and basis.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a map of the wrong shape.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
    ) -> Result<Self, ResultLawError> {
        check_map(self.dimension(), a, m, shift)?;
        let components = self
            .components
            .iter()
            .map(|c| c.linear_map(a, m, shift))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { weights: self.weights.clone(), components, basis: self.basis })
    }
}
