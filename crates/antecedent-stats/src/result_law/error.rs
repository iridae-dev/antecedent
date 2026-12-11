//! Forms, operations and refusals of a result law.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionLease;
use thiserror::Error;

/// Rows or atoms processed between two cancellation polls.
pub(super) const CANCEL_STRIDE: usize = 4096;

/// The form of a result law: which operations it computes exactly is a property of the form.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum LawForm {
    /// A mean vector and a covariance matrix with no distributional basis.
    Moments,
    /// A multivariate normal law with a declared basis.
    Gaussian,
    /// A finite mixture of normal laws with a declared basis for its weights.
    Mixture,
    /// A finite distribution on sorted real support points.
    Table,
    /// A scalar Student-t law with location, scale and degrees of freedom.
    LocationScale,
    /// The law of a product of independent scalar factors.
    Product,
    /// Retained joint draws, optionally weighted.
    Draws,
}

impl LawForm {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Moments => "moments",
            Self::Gaussian => "gaussian",
            Self::Mixture => "mixture",
            Self::Table => "table",
            Self::LocationScale => "location_scale",
            Self::Product => "product",
            Self::Draws => "draws",
        }
    }

    /// Canonical tag word; append-only.
    pub(super) const fn tag(self) -> u64 {
        match self {
            Self::Moments => 1,
            Self::Gaussian => 2,
            Self::Mixture => 3,
            Self::Table => 4,
            Self::LocationScale => 5,
            Self::Product => 6,
            Self::Draws => 7,
        }
    }
}

impl fmt::Display for LawForm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// An operation a law may declare.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Operation {
    /// Exact draws from the law.
    Sample,
    /// The cumulative distribution function of a scalar functional.
    Cdf,
    /// The quantile function of a scalar functional.
    Quantile,
    /// The density of a scalar functional, or the joint density.
    Density,
    /// The probability mass at a point of a finite law.
    Pmf,
    /// The mean.
    Mean,
    /// The variance of a scalar functional.
    Variance,
    /// The covariance matrix.
    Covariance,
    /// The exact image of the law under an affine map.
    LinearMap,
    /// The law of a subset of the coordinates.
    Marginalise,
    /// The exact law of the sum of two independent laws.
    IndependentSum,
    /// The probability that one coordinate exceeds another.
    ProbabilityGreater,
    /// The expected shortfall of one coordinate relative to another.
    ExpectedShortfall,
    /// The conditional law given an observation.
    ConditionalLaw,
    /// The law under an intervention.
    InterventionLaw,
}

impl Operation {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sample => "sample",
            Self::Cdf => "cdf",
            Self::Quantile => "quantile",
            Self::Density => "density",
            Self::Pmf => "pmf",
            Self::Mean => "mean",
            Self::Variance => "variance",
            Self::Covariance => "covariance",
            Self::LinearMap => "linear_map",
            Self::Marginalise => "marginalise",
            Self::IndependentSum => "independent_sum",
            Self::ProbabilityGreater => "probability_greater",
            Self::ExpectedShortfall => "expected_shortfall",
            Self::ConditionalLaw => "conditional_law",
            Self::InterventionLaw => "intervention_law",
        }
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Why a result-law construction or operation was refused.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum ResultLawError {
    /// The form does not declare the operation; nothing was approximated in its place.
    #[error("the {form} law does not declare {operation}")]
    UndeclaredOperation {
        /// The form asked.
        form: LawForm,
        /// The operation asked.
        operation: Operation,
    },
    /// The parameters do not describe a law of the form.
    #[error("invalid {form} law: {reason}")]
    Invalid {
        /// The form being built.
        form: LawForm,
        /// What failed.
        reason: &'static str,
    },
    /// An argument has the wrong shape or length.
    #[error("shape mismatch: {reason}")]
    Shape {
        /// What failed.
        reason: &'static str,
    },
    /// An argument is outside the domain of the operation.
    #[error("{operation}: {reason}")]
    Domain {
        /// The operation asked.
        operation: Operation,
        /// What failed.
        reason: &'static str,
    },
    /// The operation is declared by the form but is undefined for these parameters.
    #[error("the {form} law declares {operation} but it is undefined here: {reason}")]
    Undefined {
        /// The form asked.
        form: LawForm,
        /// The operation asked.
        operation: Operation,
        /// Why it is undefined.
        reason: &'static str,
    },
    /// The requested tolerance is finer than floating point can resolve at the solution.
    #[error("a bracket of width {requested} cannot be resolved in double precision here")]
    ToleranceUnreachable {
        /// The width asked for.
        requested: f64,
    },
    /// The execution context refused the work before it was entered.
    #[error("not admitted: {summary}")]
    Admission {
        /// The search receipt summary of the refusal.
        summary: String,
    },
    /// Cancellation was observed at a work boundary.
    #[error("result law operation cancelled")]
    Cancelled,
}

/// A form's refusal of an operation it does not declare.
pub(super) fn undeclared(form: LawForm, operation: Operation) -> ResultLawError {
    ResultLawError::UndeclaredOperation { form, operation }
}

/// An invalid-parameters refusal.
pub(super) fn invalid(form: LawForm, reason: &'static str) -> ResultLawError {
    ResultLawError::Invalid { form, reason }
}

/// A shape refusal.
pub(super) fn shape(reason: &'static str) -> ResultLawError {
    ResultLawError::Shape { reason }
}

/// A domain refusal.
pub(super) fn domain(operation: Operation, reason: &'static str) -> ResultLawError {
    ResultLawError::Domain { operation, reason }
}

/// Refuse when cancellation has been requested.
pub(super) fn check_cancel(ctx: &ExecutionContext) -> Result<(), ResultLawError> {
    if ctx.cancellation.is_cancelled() { Err(ResultLawError::Cancelled) } else { Ok(()) }
}

/// Admit `cells` cells of `bytes_per_cell` bytes through the context and lease them. The lease
/// is held for the work and released on drop.
pub(super) fn admit_cells(
    ctx: &ExecutionContext,
    cells: usize,
    bytes_per_cell: u64,
    what: &'static str,
) -> Result<AdmissionLease, ResultLawError> {
    check_cancel(ctx)?;
    let cells = u64::try_from(cells).map_err(|_| shape("a buffer is too large to represent"))?;
    let bytes = cells
        .checked_mul(bytes_per_cell)
        .ok_or_else(|| shape("a buffer is too large to represent"))?;
    crate::execution_quote::admit_execution_quote(ctx, cells.max(1), cells, bytes, what)
        .map_err(|receipt| ResultLawError::Admission { summary: receipt.summary() })
}
