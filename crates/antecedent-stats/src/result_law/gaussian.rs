//! The moments-only form and the Gaussian form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::fill_standard_normal;

use super::draws::DrawsLaw;
use super::error::{
    CANCEL_STRIDE, LawForm, Operation, ResultLawError, admit_cells, check_cancel, invalid, shape,
};
use super::support::{
    LinearFunctional, Spectrum, affine_moments, check_map, check_open_probability, check_point,
    normal_cdf, normal_density, normal_quantile, quadratic_form, validate_covariance,
};

/// Why a Gaussian law is a normal law. The label is published with every result built on it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum NormalityBasis {
    /// An exact conjugate posterior: the normal law is the posterior, not an approximation.
    ExactConjugatePosterior,
    /// A declared model law: the normal law is an assumption of the model.
    DeclaredModelLaw,
    /// An asymptotic sampling distribution: the normal law holds in the large-sample limit.
    AsymptoticSamplingDistribution,
}

impl NormalityBasis {
    /// Stable `snake_case` label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ExactConjugatePosterior => "exact_conjugate_posterior",
            Self::DeclaredModelLaw => "declared_model_law",
            Self::AsymptoticSamplingDistribution => "asymptotic_sampling_distribution",
        }
    }

    /// Whether the normality is a large-sample statement.
    #[must_use]
    pub const fn is_asymptotic(self) -> bool {
        matches!(self, Self::AsymptoticSamplingDistribution)
    }

    /// Canonical tag word; append-only.
    pub(super) const fn tag(self) -> u64 {
        match self {
            Self::ExactConjugatePosterior => 1,
            Self::DeclaredModelLaw => 2,
            Self::AsymptoticSamplingDistribution => 3,
        }
    }
}

/// Check a mean vector for `form` and return its dimension.
fn check_mean(form: LawForm, mean: &[f64]) -> Result<usize, ResultLawError> {
    if mean.is_empty() {
        return Err(invalid(form, "the mean must have at least one coordinate"));
    }
    if mean.iter().any(|v| !v.is_finite()) {
        return Err(invalid(form, "the mean must be finite"));
    }
    Ok(mean.len())
}

/// A mean vector and a covariance matrix with no distributional basis.
///
/// It supplies the mean, the covariance and their exact images under affine maps. It declares
/// no CDF, quantile, density or sample: moments do not determine a distribution.
#[derive(Clone, Debug, PartialEq)]
pub struct MomentsLaw {
    mean: Vec<f64>,
    covariance: Vec<f64>,
}

impl MomentsLaw {
    /// Moments with a symmetric positive semidefinite `k x k` row-major covariance, validated
    /// at [`COVARIANCE_TOLERANCE`](super::COVARIANCE_TOLERANCE).
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for a non-finite mean, or a covariance of the wrong size, not
    /// finite, asymmetric or not positive semidefinite.
    pub fn new(mean: Vec<f64>, covariance: &[f64]) -> Result<Self, ResultLawError> {
        let k = check_mean(LawForm::Moments, &mean)?;
        let (covariance, _) = validate_covariance(LawForm::Moments, covariance, k)?;
        Ok(Self { mean, covariance })
    }

    /// The number of coordinates.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.mean.len()
    }

    /// The mean vector.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The symmetrised covariance, `k x k` row-major.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        &self.covariance
    }

    /// The variance of a linear functional: `w' C w`.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] when the functional reads another number of coordinates.
    pub fn variance(&self, functional: &LinearFunctional) -> Result<f64, ResultLawError> {
        functional.check_dimension(self.dimension())?;
        Ok(quadratic_form(&self.covariance, self.dimension(), functional.weights()))
    }

    /// The exact moments of `a x + shift`.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a map of the wrong shape.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
    ) -> Result<Self, ResultLawError> {
        let k = self.dimension();
        check_map(k, a, m, shift)?;
        let (mean, covariance) = affine_moments(&self.mean, &self.covariance, k, a, m, shift);
        Self::new(mean, &covariance)
    }
}

/// A multivariate normal law with a declared [`NormalityBasis`].
///
/// A linear functional of a Gaussian is normal, so the CDF, quantile and density of every
/// linear functional are exact; the joint density exists when the covariance is nonsingular.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussianLaw {
    mean: Vec<f64>,
    covariance: Vec<f64>,
    basis: NormalityBasis,
    spectrum: Spectrum,
}

impl GaussianLaw {
    /// A Gaussian law with a symmetric positive semidefinite `k x k` row-major covariance.
    ///
    /// # Errors
    /// As [`MomentsLaw::new`], with form [`LawForm::Gaussian`].
    pub fn new(
        mean: Vec<f64>,
        covariance: &[f64],
        basis: NormalityBasis,
    ) -> Result<Self, ResultLawError> {
        let k = check_mean(LawForm::Gaussian, &mean)?;
        let (covariance, spectrum) = validate_covariance(LawForm::Gaussian, covariance, k)?;
        Ok(Self { mean, covariance, basis, spectrum })
    }

    /// The number of coordinates.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.mean.len()
    }

    /// The mean vector.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The symmetrised covariance, `k x k` row-major.
    #[must_use]
    pub fn covariance(&self) -> &[f64] {
        &self.covariance
    }

    /// Why the law is normal.
    #[must_use]
    pub const fn basis(&self) -> NormalityBasis {
        self.basis
    }

    /// Whether the covariance has full rank, so the joint density exists.
    #[must_use]
    pub const fn is_nonsingular(&self) -> bool {
        self.spectrum.nonsingular()
    }

    /// The mean and variance of a linear functional.
    pub(super) fn functional_moments(
        &self,
        functional: &LinearFunctional,
    ) -> Result<(f64, f64), ResultLawError> {
        let k = self.dimension();
        functional.check_dimension(k)?;
        let mean = functional.weights().iter().zip(&self.mean).map(|(w, m)| w * m).sum::<f64>()
            + functional.shift();
        Ok((mean, quadratic_form(&self.covariance, k, functional.weights())))
    }

    /// The exact CDF of a linear functional at `t`. A functional of zero variance is a point
    /// mass and its CDF a step.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a functional of another dimension; [`ResultLawError::Domain`]
    /// for a `NaN` point.
    pub fn cdf(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Cdf, t)?;
        let (mean, variance) = self.functional_moments(functional)?;
        Ok(normal_cdf(mean, variance, t))
    }

    /// The exact `p` quantile of a linear functional.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for `p` outside `(0, 1)`; shape errors as [`Self::cdf`].
    pub fn quantile(&self, functional: &LinearFunctional, p: f64) -> Result<f64, ResultLawError> {
        check_open_probability(Operation::Quantile, p)?;
        let (mean, variance) = self.functional_moments(functional)?;
        Ok(normal_quantile(mean, variance, p))
    }

    /// The exact density of a linear functional at `t`.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for a functional of zero variance; shape errors as
    /// [`Self::cdf`].
    pub fn density(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Density, t)?;
        let (mean, variance) = self.functional_moments(functional)?;
        normal_density(LawForm::Gaussian, mean, variance, t)
    }

    /// The joint density at `x`, defined when the covariance is nonsingular.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for a singular covariance; [`ResultLawError::Shape`] for a
    /// point of the wrong length.
    pub fn joint_density(&self, x: &[f64]) -> Result<f64, ResultLawError> {
        self.joint_log_density(x).map(f64::exp)
    }

    /// The joint log density, without underflowing through the ordinary density first.
    ///
    /// # Errors
    /// As [`Self::joint_density`].
    #[doc(hidden)]
    pub fn joint_log_density(&self, x: &[f64]) -> Result<f64, ResultLawError> {
        let k = self.dimension();
        if x.len() != k || x.iter().any(|v| v.is_nan()) {
            return Err(shape("the point must have one number per coordinate"));
        }
        if !self.spectrum.nonsingular() {
            return Err(ResultLawError::Undefined {
                form: LawForm::Gaussian,
                operation: Operation::Density,
                reason: "the covariance is singular, so there is no joint density",
            });
        }
        let d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        let quad = self.spectrum.mahalanobis_squared(&d);
        Ok(-0.5
            * (k as f64 * (2.0 * std::f64::consts::PI).ln()
                + self.spectrum.log_determinant()
                + quad))
    }

    /// One draw into `out` (`k` entries); `scratch` holds `k` standard normals.
    pub(super) fn sample_row(&self, rng: &mut CausalRng, scratch: &mut [f64], out: &mut [f64]) {
        fill_standard_normal(rng, scratch);
        self.spectrum.colour(scratch, out);
        for (o, m) in out.iter_mut().zip(&self.mean) {
            *o += m;
        }
    }

    /// `n` exact draws from the law, row-major, with no alignment to any other draw set.
    ///
    /// # Errors
    /// Admission or cancellation from the context; [`ResultLawError::Shape`] for `n = 0`.
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        let k = self.dimension();
        let cells = n.checked_mul(k).ok_or_else(|| shape("the draw table is too large"))?;
        let _lease = admit_cells(ctx, cells, 8, "gaussian draw table")?;
        let mut values = vec![0.0; cells];
        let mut scratch = vec![0.0; k];
        for (row, out) in values.chunks_exact_mut(k).enumerate() {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            self.sample_row(rng, &mut scratch, out);
        }
        DrawsLaw::from_sample(values, k)
    }

    /// The exact image under `x -> a x + shift`: a Gaussian law with the same basis.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a map of the wrong shape.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
    ) -> Result<Self, ResultLawError> {
        let k = self.dimension();
        check_map(k, a, m, shift)?;
        let (mean, covariance) = affine_moments(&self.mean, &self.covariance, k, a, m, shift);
        Self::new(mean, &covariance, self.basis)
    }
}
