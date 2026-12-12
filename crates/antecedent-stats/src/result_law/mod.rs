//! The uncertainty a result carries, as one type in which each form declares only the operations
//! it computes exactly.
//!
//! A [`ResultLaw`] is one of seven forms. Asking a form for an operation it does not declare is a
//! typed refusal that names the form and the operation ([`ResultLawError::UndeclaredOperation`]);
//! nothing is ever approximated from another operation. Statements computed from retained draws
//! are a different kind, [`EmpiricalStatement`], each with its Monte Carlo error bound, and they
//! never stand for a declared CDF, quantile or density.
//!
//! | Form | Declares |
//! |------|----------|
//! | [`MomentsLaw`] | mean, covariance, variance of a linear functional, exact linear maps |
//! | [`GaussianLaw`] | sample, CDF, quantile and density of every linear functional, joint density, mean, covariance, linear maps, marginals, comparisons |
//! | [`MixtureLaw`] | sample, CDF and density of every linear functional, quantile by certified bracketing, mean, covariance, linear maps, marginals, comparisons |
//! | [`TableLaw`] | sample, CDF, quantile, mass, mean, variance, affine maps, independent sums |
//! | [`LocationScaleLaw`] | sample (the quantile transform of one uniform stream), CDF, quantile, density, mean (`df > 1`), variance (`df > 2`), affine maps |
//! | [`ProductLaw`] | sample, mean, variance |
//! | [`DrawsLaw`] | sample (the stored draws), linear maps and marginals per draw; empirical statements |
//!
//! Draw sets carry an [`AlignmentKey`]; two sets are rows of one joint law only when
//! [`jointly_usable`] says so. An operation that assumes independence takes an [`Independence`]
//! token.
//!
//! A law is named by [`ResultLaw::law_identity`], which reads a [`LawDeclaration`] and no draw;
//! [`ResultLaw::content_digest`] covers the parameters and draws, and [`draws_identity`] derives
//! the identity of one draw set from the law identity, its stream and its count.
//!
//! # The declared law
//!
//! A [`DeclaredLaw`] pairs a [`ResultLaw`] with its [`LawDeclaration`] and the operations it
//! declares ([`OperationSet`]); it is the one object a producer returns and a consumer takes. A
//! declaration states the [`Reading`], [`Subject`] and [`Basis`] of the law, one
//! [`ColumnCoordinate`] per column (with the single [`Regime`] coordinate, whose identity
//! includes the intervention schedule), the evidence ([`LawEvidence`]) and the obligations
//! ([`ObligationRef`]) it rests on. Admission reads only the declaration: [`DeclaredLaw::requires`],
//! [`DeclaredLaw::same_coordinates`] and [`DeclaredLaw::reading_admits`] return the unmet premise
//! with the [`Supply`] that could meet it.
//!
//! A [`LawSet`] is an indexed family of declared laws that declares only member-quantifying
//! operations; a [`StateIndexedLaw`] is a family indexed by an initial state that becomes a law
//! once a state law is supplied. A [`StandingTrail`] records what each contributing operation
//! does to the standing of a statement; standing attaches to statements, never to the law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod alignment;
mod compare;
mod coordinates;
mod declaration;
mod declared;
mod draws;
mod empirical;
mod error;
mod gaussian;
mod identity;
mod law_set;
mod location_scale;
mod mixture;
mod obligation;
mod premise;
mod product;
mod reading;
mod standing;
mod state_family;
mod support;
mod table;

#[cfg(test)]
mod tests;

pub use alignment::{AlignmentKey, Independence, jointly_usable};
pub use compare::{Comparison, expected_shortfall_of_difference, probability_greater};
pub use coordinates::{ColumnCoordinate, Coordinates, QuantityCoordinates, Regime, VariableRole};
pub use declaration::{LawDeclaration, LawParts, ProviderSource};
pub use declared::{DeclaredLaw, OperationOrigin, OperationSet};
pub use draws::DrawsLaw;
pub use empirical::{
    BoundBasis, CentralInterval, EmpiricalMean, EmpiricalSettings, EmpiricalStatement,
    QuantileBracket, QuantileStatement, RANK_MARGIN, TailKind, TailProbability, Unbracketed,
};
pub use error::{DeclarationError, LawForm, Operation, ResultLawError};
pub use gaussian::{GaussianLaw, MomentsLaw, NormalityBasis};
pub use identity::draws_identity;
pub use law_set::{CLASS_AGREEMENT_KIND, DECLARED_PRIOR_KIND, LawSet, SetOperation};
pub use location_scale::LocationScaleLaw;
pub use mixture::{CertifiedQuantile, MixtureBasis, MixtureLaw};
pub use obligation::{LawEvidence, ObligationRef};
pub use premise::{Component, Premise, ReadingRequirement, Supply, Unmet};
pub use product::{BetaFactor, ProductFactor, ProductLaw};
pub use reading::{Basis, Reading, ReadingKind, Subject, TransportRecord};
pub use standing::{
    ComposedStanding, NotMeasured, OwnStanding, Responsible, StandingEffect, StandingOrigin,
    StandingTrail, TrailEntry,
};
pub use state_family::{INITIAL_STATE_KIND, StateIndexedLaw};
pub use support::{
    COVARIANCE_TOLERANCE, LinearFunctional, PROBABILITY_SUM_TOLERANCE, SINGULARITY_TOLERANCE,
};
pub use table::TableLaw;

use antecedent_core::{CausalRng, ExecutionContext};

use error::{shape, undeclared};
use support::check_tolerance;

/// The uncertainty a result carries.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum ResultLaw {
    /// A mean and a covariance with no distributional basis.
    Moments(MomentsLaw),
    /// A multivariate normal law with a declared basis.
    Gaussian(GaussianLaw),
    /// A finite mixture of normal laws.
    Mixture(MixtureLaw),
    /// A finite distribution on sorted support points.
    Table(TableLaw),
    /// A scalar Student-t law.
    LocationScale(LocationScaleLaw),
    /// The law of a product of independent scalar factors.
    Product(ProductLaw),
    /// Retained draws.
    Draws(DrawsLaw),
}

impl ResultLaw {
    /// The form.
    #[must_use]
    pub const fn form(&self) -> LawForm {
        match self {
            Self::Moments(_) => LawForm::Moments,
            Self::Gaussian(_) => LawForm::Gaussian,
            Self::Mixture(_) => LawForm::Mixture,
            Self::Table(_) => LawForm::Table,
            Self::LocationScale(_) => LawForm::LocationScale,
            Self::Product(_) => LawForm::Product,
            Self::Draws(_) => LawForm::Draws,
        }
    }

    /// The number of coordinates.
    #[must_use]
    pub fn dimension(&self) -> usize {
        match self {
            Self::Moments(l) => l.dimension(),
            Self::Gaussian(l) => l.dimension(),
            Self::Mixture(l) => l.dimension(),
            Self::Draws(l) => l.dimension(),
            Self::Table(_) | Self::LocationScale(_) | Self::Product(_) => 1,
        }
    }

    /// Whether the form declares `operation`.
    ///
    /// [`Operation::ProbabilityGreater`] and [`Operation::ExpectedShortfall`] are declared where
    /// they are exact (the Gaussian and mixture forms). A draw set answers the comparison
    /// functions with an empirical statement instead, and does not declare them.
    #[must_use]
    pub const fn declares(&self, operation: Operation) -> bool {
        use Operation as O;
        match self {
            Self::Moments(_) => {
                matches!(
                    operation,
                    O::Mean | O::Variance | O::Covariance | O::LinearMap | O::Marginalise
                )
            }
            Self::Gaussian(_) | Self::Mixture(_) => matches!(
                operation,
                O::Sample
                    | O::Cdf
                    | O::Quantile
                    | O::Density
                    | O::Mean
                    | O::Variance
                    | O::Covariance
                    | O::LinearMap
                    | O::Marginalise
                    | O::ProbabilityGreater
                    | O::ExpectedShortfall
            ),
            Self::Table(_) => matches!(
                operation,
                O::Sample
                    | O::Cdf
                    | O::Quantile
                    | O::Pmf
                    | O::Mean
                    | O::Variance
                    | O::LinearMap
                    | O::IndependentSum
            ),
            Self::LocationScale(_) => matches!(
                operation,
                O::Sample
                    | O::Cdf
                    | O::Quantile
                    | O::Density
                    | O::Mean
                    | O::Variance
                    | O::LinearMap
            ),
            Self::Product(_) => matches!(operation, O::Sample | O::Mean | O::Variance),
            Self::Draws(_) => matches!(operation, O::Sample | O::LinearMap | O::Marginalise),
        }
    }

    fn refuse<T>(&self, operation: Operation) -> Result<T, ResultLawError> {
        Err(undeclared(self.form(), operation))
    }

    /// `n` exact draws, with no alignment to any other draw set. A stored draw set returns
    /// itself and only for its own draw count.
    ///
    /// A location-scale law samples by the quantile transform of one uniform stream.
    ///
    /// # Errors
    /// Undeclared for the moments form; shape, admission and cancellation errors from the form.
    #[doc(hidden)]
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        match self {
            Self::Gaussian(l) => l.sample(n, rng, ctx),
            Self::Mixture(l) => l.sample(n, rng, ctx),
            Self::Table(l) => l.sample(n, rng, ctx),
            Self::Product(l) => l.sample(n, rng, ctx),
            Self::LocationScale(l) => l.sample(n, rng, ctx),
            Self::Draws(l) => l.sample(n),
            Self::Moments(_) => self.refuse(Operation::Sample),
        }
    }

    /// The exact CDF of a linear functional at `t`.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the moments, product and draws forms.
    pub fn cdf(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        match self {
            Self::Gaussian(l) => l.cdf(functional, t),
            Self::Mixture(l) => l.cdf(functional, t),
            Self::Table(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.cdf(t)
            }
            Self::LocationScale(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.cdf(t)
            }
            Self::Moments(_) | Self::Product(_) | Self::Draws(_) => self.refuse(Operation::Cdf),
        }
    }

    /// The `p` quantile of a linear functional, as a bracket no wider than `tolerance`.
    ///
    /// A mixture has no closed-form quantile and is found by bracketing its exact CDF; the other
    /// forms answer in closed form and return a zero-width bracket. The tolerance must be
    /// positive and finite for every form.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the moments, product and draws forms.
    #[doc(hidden)]
    pub fn quantile(
        &self,
        functional: &LinearFunctional,
        p: f64,
        tolerance: f64,
        ctx: &ExecutionContext,
    ) -> Result<CertifiedQuantile, ResultLawError> {
        if !self.declares(Operation::Quantile) {
            return self.refuse(Operation::Quantile);
        }
        check_tolerance(tolerance)?;
        match self {
            Self::Gaussian(l) => l.quantile(functional, p).map(CertifiedQuantile::exact),
            Self::Mixture(l) => l.quantile(functional, p, tolerance, ctx),
            Self::Table(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.quantile(p).map(CertifiedQuantile::exact)
            }
            Self::LocationScale(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.quantile(p).map(CertifiedQuantile::exact)
            }
            Self::Moments(_) | Self::Product(_) | Self::Draws(_) => {
                self.refuse(Operation::Quantile)
            }
        }
    }

    /// The exact density of a linear functional at `t`.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the moments, table, product and draws forms.
    pub fn density(&self, functional: &LinearFunctional, t: f64) -> Result<f64, ResultLawError> {
        match self {
            Self::Gaussian(l) => l.density(functional, t),
            Self::Mixture(l) => l.density(functional, t),
            Self::LocationScale(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.density(t)
            }
            Self::Moments(_) | Self::Table(_) | Self::Product(_) | Self::Draws(_) => {
                self.refuse(Operation::Density)
            }
        }
    }

    /// The joint density at `x`, for a Gaussian law with a nonsingular covariance.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for a singular Gaussian covariance or for the mixture form,
    /// whose density is declared for linear functionals only;
    /// [`ResultLawError::UndeclaredOperation`] for the other forms.
    pub fn joint_density(&self, x: &[f64]) -> Result<f64, ResultLawError> {
        match self {
            Self::Gaussian(l) => l.joint_density(x),
            Self::Mixture(_) => Err(ResultLawError::Undefined {
                form: LawForm::Mixture,
                operation: Operation::Density,
                reason: "only the density of a linear functional is declared for a mixture",
            }),
            _ => self.refuse(Operation::Density),
        }
    }

    /// The probability mass at `t` of a finite table.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for every form but the table.
    pub fn pmf(&self, t: f64) -> Result<f64, ResultLawError> {
        match self {
            Self::Table(l) => l.pmf(t),
            _ => self.refuse(Operation::Pmf),
        }
    }

    /// The mean vector.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for a Student-t law with `df <= 1`;
    /// [`ResultLawError::UndeclaredOperation`] for the draws form, whose mean is an empirical
    /// statement.
    pub fn mean(&self) -> Result<Vec<f64>, ResultLawError> {
        match self {
            Self::Moments(l) => Ok(l.mean().to_vec()),
            Self::Gaussian(l) => Ok(l.mean().to_vec()),
            Self::Mixture(l) => Ok(l.mean()),
            Self::Table(l) => Ok(vec![l.mean()]),
            Self::LocationScale(l) => l.mean().map(|m| vec![m]),
            Self::Product(l) => Ok(vec![l.mean()]),
            Self::Draws(_) => self.refuse(Operation::Mean),
        }
    }

    /// The covariance matrix, `k x k` row-major.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the scalar forms and the draws form.
    pub fn covariance(&self) -> Result<Vec<f64>, ResultLawError> {
        match self {
            Self::Moments(l) => Ok(l.covariance().to_vec()),
            Self::Gaussian(l) => Ok(l.covariance().to_vec()),
            Self::Mixture(l) => Ok(l.covariance()),
            Self::Table(_) | Self::LocationScale(_) | Self::Product(_) | Self::Draws(_) => {
                self.refuse(Operation::Covariance)
            }
        }
    }

    /// The variance of a linear functional.
    ///
    /// # Errors
    /// [`ResultLawError::Undefined`] for a Student-t law with `df <= 2`;
    /// [`ResultLawError::UndeclaredOperation`] for the draws form.
    pub fn variance(&self, functional: &LinearFunctional) -> Result<f64, ResultLawError> {
        match self {
            Self::Moments(l) => l.variance(functional),
            Self::Gaussian(l) => l.functional_moments(functional).map(|(_, v)| v),
            Self::Mixture(l) => l.variance(functional),
            Self::Table(l) => {
                let (a, s) = scalar_affine(functional)?;
                Ok(l.linear_map(&a, 1, Some(s.as_slice()))?.variance())
            }
            Self::LocationScale(l) => {
                let (a, s) = scalar_affine(functional)?;
                l.linear_map(&a, 1, Some(s.as_slice()))?.variance()
            }
            Self::Product(l) => {
                let (a, _) = scalar_affine(functional)?;
                Ok(a[0] * a[0] * l.variance())
            }
            Self::Draws(_) => self.refuse(Operation::Variance),
        }
    }

    /// The exact image under `x -> a x + shift` (`a` is `m x k` row-major). Moments, Gaussian
    /// and mixture laws map exactly (the basis is kept); a table and a Student-t law map
    /// exactly when `k = m = 1`; a draw set maps every draw and keeps its weights and
    /// alignment key.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the product form; shape, admission and
    /// cancellation errors from the form.
    #[allow(
        dead_code,
        reason = "the algebra of a declared law has no caller outside the crate's own tests until a compiled route reads it"
    )]
    pub(crate) fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ResultLawError> {
        match self {
            Self::Moments(l) => l.linear_map(a, m, shift).map(Self::Moments),
            Self::Gaussian(l) => l.linear_map(a, m, shift).map(Self::Gaussian),
            Self::Mixture(l) => l.linear_map(a, m, shift).map(Self::Mixture),
            Self::Table(l) => l.linear_map(a, m, shift).map(Self::Table),
            Self::LocationScale(l) => l.linear_map(a, m, shift).map(Self::LocationScale),
            Self::Draws(l) => l.linear_map(a, m, shift, ctx).map(Self::Draws),
            Self::Product(_) => self.refuse(Operation::LinearMap),
        }
    }

    /// The law of the coordinates `indices` (repeats allowed), as the exact linear map that
    /// selects them.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] for the scalar forms;
    /// [`ResultLawError::Shape`] for no indices or an index outside the dimension.
    #[allow(
        dead_code,
        reason = "the algebra of a declared law has no caller outside the crate's own tests until a compiled route reads it"
    )]
    pub(crate) fn marginalise(
        &self,
        indices: &[usize],
        ctx: &ExecutionContext,
    ) -> Result<Self, ResultLawError> {
        if !self.declares(Operation::Marginalise) {
            return self.refuse(Operation::Marginalise);
        }
        let k = self.dimension();
        if indices.is_empty() || indices.iter().any(|&i| i >= k) {
            return Err(shape("a marginal needs at least one index, each inside the dimension"));
        }
        let m = indices.len();
        let mut selection = vec![0.0; m * k];
        for (row, &index) in indices.iter().enumerate() {
            selection[row * k + index] = 1.0;
        }
        self.linear_map(&selection, m, None, ctx)
    }

    /// The exact law of the sum of two independent tables, by convolution; the `independence`
    /// token asserts the independence.
    ///
    /// # Errors
    /// [`ResultLawError::UndeclaredOperation`] unless `self` is a table;
    /// [`ResultLawError::Shape`] when `other` is not a table.
    #[allow(
        dead_code,
        reason = "the algebra of a declared law has no caller outside the crate's own tests until a compiled route reads it"
    )]
    pub(crate) fn independent_sum(
        &self,
        other: &Self,
        independence: &Independence,
        ctx: &ExecutionContext,
    ) -> Result<Self, ResultLawError> {
        match (self, other) {
            (Self::Table(a), Self::Table(b)) => a.convolve(b, independence, ctx).map(Self::Table),
            (Self::Table(_), _) => Err(shape("an independent sum is declared for two tables")),
            _ => self.refuse(Operation::IndependentSum),
        }
    }

    /// The draws of a draw-set law, or `None` for any other form.
    #[must_use]
    pub const fn as_draws(&self) -> Option<&DrawsLaw> {
        match self {
            Self::Draws(draws) => Some(draws),
            _ => None,
        }
    }
}

/// The slope and constant of a functional of a one-coordinate form, as a `1 x 1` map and a
/// one-entry shift.
fn scalar_affine(functional: &LinearFunctional) -> Result<(Vec<f64>, Vec<f64>), ResultLawError> {
    functional.check_dimension(1)?;
    Ok((vec![functional.weights()[0]], vec![functional.shift()]))
}

/// Refuse a law that does not declare `operation`; the check a consumer runs before computing.
///
/// # Errors
/// [`ResultLawError::UndeclaredOperation`] naming the form and the operation.
pub fn require_declared(law: &ResultLaw, operation: Operation) -> Result<(), ResultLawError> {
    if law.declares(operation) { Ok(()) } else { Err(undeclared(law.form(), operation)) }
}
