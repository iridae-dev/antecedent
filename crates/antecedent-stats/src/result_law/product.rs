//! The product-of-independent-factors form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::{sample_categorical, sample_gamma, standard_normal};

use super::alignment::Independence;
use super::draws::DrawsLaw;
use super::error::{CANCEL_STRIDE, LawForm, ResultLawError, admit_cells, check_cancel, invalid};
use super::gaussian::GaussianLaw;
use super::table::TableLaw;

/// A Beta(`a`, `b`) factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaFactor {
    a: f64,
    b: f64,
}

impl BetaFactor {
    /// A Beta law with positive finite shapes.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for a shape that is not positive and finite.
    pub fn new(a: f64, b: f64) -> Result<Self, ResultLawError> {
        if a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0 {
            Ok(Self { a, b })
        } else {
            Err(invalid(LawForm::Product, "the Beta shapes must be positive and finite"))
        }
    }

    /// The first shape.
    #[must_use]
    pub const fn a(&self) -> f64 {
        self.a
    }

    /// The second shape.
    #[must_use]
    pub const fn b(&self) -> f64 {
        self.b
    }
}

/// One independent scalar factor of a [`ProductLaw`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ProductFactor {
    /// A Beta law, as for a period survival probability with a Beta posterior.
    Beta(BetaFactor),
    /// A finite table.
    Table(TableLaw),
    /// A one-coordinate Gaussian law.
    Gaussian(GaussianLaw),
}

impl ProductFactor {
    /// The mean and second moment `E[X^2]` of the factor.
    fn moments(&self) -> (f64, f64) {
        match self {
            Self::Beta(beta) => {
                let total = beta.a + beta.b;
                (beta.a / total, beta.a * (beta.a + 1.0) / (total * (total + 1.0)))
            }
            Self::Table(table) => (table.mean(), table.second_moment()),
            Self::Gaussian(gaussian) => {
                let mean = gaussian.mean()[0];
                (mean, mean * mean + gaussian.covariance()[0])
            }
        }
    }

    /// One draw from the factor.
    fn draw(&self, rng: &mut CausalRng) -> Result<f64, ResultLawError> {
        match self {
            Self::Beta(beta) => {
                let x = sample_gamma(beta.a, 1.0, rng);
                let y = sample_gamma(beta.b, 1.0, rng);
                Ok(x / (x + y))
            }
            Self::Table(table) => {
                let atom = sample_categorical(rng, table.probabilities())
                    .ok_or_else(|| invalid(LawForm::Product, "a table factor carries no mass"))?;
                Ok(table.support()[atom])
            }
            Self::Gaussian(gaussian) => {
                Ok(gaussian.mean()[0] + gaussian.covariance()[0].sqrt() * standard_normal(rng))
            }
        }
    }
}

/// The law of the product of independent scalar factors.
///
/// The product of independent variables has the product of their means and the product of their
/// second moments, so the mean and the variance are exact. Its CDF and quantile are not
/// computed, and the form declares neither.
#[derive(Clone, Debug, PartialEq)]
pub struct ProductLaw {
    factors: Vec<ProductFactor>,
}

impl ProductLaw {
    /// The product of `factors`, which the `independence` token asserts are mutually
    /// independent.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for no factors or a Gaussian factor of dimension other
    /// than one.
    pub fn new(
        factors: Vec<ProductFactor>,
        _independence: &Independence,
    ) -> Result<Self, ResultLawError> {
        if factors.is_empty() {
            return Err(invalid(LawForm::Product, "a product needs at least one factor"));
        }
        for factor in &factors {
            if let ProductFactor::Gaussian(g) = factor
                && g.dimension() != 1
            {
                return Err(invalid(LawForm::Product, "a Gaussian factor must be scalar"));
            }
        }
        Ok(Self { factors })
    }

    /// The factors.
    #[must_use]
    pub fn factors(&self) -> &[ProductFactor] {
        &self.factors
    }

    /// The exact mean: the product of the factor means.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.factors.iter().map(|f| f.moments().0).product()
    }

    /// The exact variance: the product of the factor second moments less the squared mean
    /// product, clamped at zero against rounding.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let second: f64 = self.factors.iter().map(|f| f.moments().1).product();
        let mean = self.mean();
        (second - mean * mean).max(0.0)
    }

    /// `n` exact draws of the product, one coordinate.
    ///
    /// # Errors
    /// Admission or cancellation from the context.
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        let _lease = admit_cells(ctx, n, 8, "product draw column")?;
        let mut values = Vec::with_capacity(n);
        for row in 0..n {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let mut product = 1.0;
            for factor in &self.factors {
                product *= factor.draw(rng)?;
            }
            values.push(product);
        }
        DrawsLaw::from_sample(values, 1)
    }
}
