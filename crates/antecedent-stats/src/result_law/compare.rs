//! Exact comparisons of two coordinates of one joint law.
//!
//! Both coordinates are read from one law, so their cross-covariance is inside it and never
//! assumed. The comparison of two separately held laws is not available here.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;

use super::ResultLaw;
use super::empirical::{EmpiricalSettings, EmpiricalStatement};
use super::error::{Operation, ResultLawError, shape, undeclared};
use super::support::{
    LinearFunctional, normal_expected_positive_part, normal_probability_positive,
};

/// The answer to a comparison: exact for a form that declares it, an empirical statement for
/// retained draws.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Comparison {
    /// An exact value.
    Exact(f64),
    /// A statement computed from draws, with its Monte Carlo error bound.
    Empirical(EmpiricalStatement),
}

impl Comparison {
    /// The exact value, or `None` for an empirical statement, which is never read as one.
    #[must_use]
    pub const fn exact(&self) -> Option<f64> {
        match self {
            Self::Exact(value) => Some(*value),
            Self::Empirical(_) => None,
        }
    }

    /// The empirical statement, or `None` for an exact value.
    #[must_use]
    pub const fn empirical(&self) -> Option<&EmpiricalStatement> {
        match self {
            Self::Exact(_) => None,
            Self::Empirical(statement) => Some(statement),
        }
    }
}

fn check_indices(law: &ResultLaw, i: usize, j: usize) -> Result<(), ResultLawError> {
    let k = law.dimension();
    if i < k && j < k { Ok(()) } else { Err(shape("a coordinate index is outside the dimension")) }
}

/// `P(X_i > X_j)` for coordinates `i` and `j` of one joint law.
///
/// For a Gaussian law `D = X_i - X_j` is normal with mean `mu_i - mu_j` and variance
/// `C_ii + C_jj - 2 C_ij`, and the probability is `Phi(mean / sd)`. A zero variance makes `D` a
/// point mass, which exceeds zero only when its mean is positive. For a mixture it is the
/// weighted sum of the component values. For draws it is an empirical statement: the complement
/// of the tail probability `P(D <= 0)` with its exact binomial interval. Moments declare no
/// distribution, so the probability is undeclared; so is every form without two coordinates.
///
/// # Errors
/// [`ResultLawError::UndeclaredOperation`] for the moments, table, location-scale and product
/// forms; [`ResultLawError::Shape`] for an index outside the dimension; the draws errors of
/// [`DrawsLaw::tail_probability`](super::DrawsLaw::tail_probability).
pub fn probability_greater(
    law: &ResultLaw,
    i: usize,
    j: usize,
    settings: &EmpiricalSettings,
    ctx: &ExecutionContext,
) -> Result<Comparison, ResultLawError> {
    let refuse = || undeclared(law.form(), Operation::ProbabilityGreater);
    match law {
        ResultLaw::Gaussian(g) => {
            check_indices(law, i, j)?;
            let f = LinearFunctional::difference(g.dimension(), i, j)?;
            let (mean, variance) = g.functional_moments(&f)?;
            Ok(Comparison::Exact(normal_probability_positive(mean, variance)))
        }
        ResultLaw::Mixture(m) => {
            check_indices(law, i, j)?;
            let f = LinearFunctional::difference(m.dimension(), i, j)?;
            let mut total = 0.0;
            for (w, c) in m.weights().iter().zip(m.components()) {
                let (mean, variance) = c.functional_moments(&f)?;
                total += w * normal_probability_positive(mean, variance);
            }
            Ok(Comparison::Exact(total.min(1.0)))
        }
        ResultLaw::Draws(d) => {
            check_indices(law, i, j)?;
            let f = LinearFunctional::difference(d.dimension(), i, j)?;
            let tail = d.tail_probability(&f, 0.0, settings, ctx)?.complement();
            Ok(Comparison::Empirical(EmpiricalStatement::TailProbability(tail)))
        }
        _ => Err(refuse()),
    }
}

/// `E[(X_j - X_i)^+]`, the expected shortfall of coordinate `i` relative to coordinate `j` of
/// one joint law.
///
/// For a Gaussian law `D = X_j - X_i` is normal with mean `m = mu_j - mu_i` and standard
/// deviation `s = sqrt(C_ii + C_jj - 2 C_ij)`. With `D = m + s Z`, `D > 0` exactly when
/// `Z > -m/s`, so `E[D+] = m P(Z > -m/s) + s E[Z; Z > -m/s] = m Phi(m/s) + s phi(m/s)`, because
/// `P(Z > -c) = Phi(c)` and `E[Z; Z > -c] = phi(c)`. A zero `s` gives `max(m, 0)`. For a
/// mixture it is the weighted sum of the component values. For draws it is the empirical mean
/// of `max(x_j - x_i, 0)` with its Monte Carlo standard error.
///
/// # Errors
/// As [`probability_greater`], for [`Operation::ExpectedShortfall`].
pub fn expected_shortfall_of_difference(
    law: &ResultLaw,
    i: usize,
    j: usize,
    settings: &EmpiricalSettings,
    ctx: &ExecutionContext,
) -> Result<Comparison, ResultLawError> {
    let refuse = || undeclared(law.form(), Operation::ExpectedShortfall);
    match law {
        ResultLaw::Gaussian(g) => {
            check_indices(law, i, j)?;
            let f = LinearFunctional::difference(g.dimension(), j, i)?;
            let (mean, variance) = g.functional_moments(&f)?;
            Ok(Comparison::Exact(normal_expected_positive_part(mean, variance)))
        }
        ResultLaw::Mixture(m) => {
            check_indices(law, i, j)?;
            let f = LinearFunctional::difference(m.dimension(), j, i)?;
            let mut total = 0.0;
            for (w, c) in m.weights().iter().zip(m.components()) {
                let (mean, variance) = c.functional_moments(&f)?;
                total += w * normal_expected_positive_part(mean, variance);
            }
            Ok(Comparison::Exact(total))
        }
        ResultLaw::Draws(d) => {
            check_indices(law, i, j)?;
            let mean = d.mean_of_row_function(|row| (row[j] - row[i]).max(0.0), settings, ctx)?;
            Ok(Comparison::Empirical(EmpiricalStatement::Mean(mean)))
        }
        _ => Err(refuse()),
    }
}
