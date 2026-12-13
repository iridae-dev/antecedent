//! The retained-draws form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_kernels::kish_ess;

use super::alignment::AlignmentKey;
use super::error::{
    CANCEL_STRIDE, LawForm, ResultLawError, admit_cells, check_cancel, invalid, shape,
};
use super::support::check_map;

/// `N` draws of `k` coordinates, row-major, with optional non-negative weights and the key that
/// says which other draw sets share their rows.
///
/// The form declares one operation, the sample: the stored draws in order. Statements computed
/// from the draws are empirical statements (see [`EmpiricalStatement`](super::EmpiricalStatement))
/// and never a CDF, quantile or density.
#[derive(Clone, Debug, PartialEq)]
pub struct DrawsLaw {
    values: Vec<f64>,
    dimension: usize,
    weights: Option<Vec<f64>>,
    alignment: AlignmentKey,
}

impl DrawsLaw {
    /// Draws `values` (`N * dimension`, row-major) with optional per-draw `weights` and an
    /// alignment key.
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for no draws, a length that is not a multiple of the
    /// dimension, a non-finite value, or weights that are not one finite non-negative number per
    /// draw with a positive sum.
    pub fn new(
        values: Vec<f64>,
        dimension: usize,
        weights: Option<Vec<f64>>,
        alignment: AlignmentKey,
    ) -> Result<Self, ResultLawError> {
        if dimension == 0 || values.is_empty() || !values.len().is_multiple_of(dimension) {
            return Err(invalid(
                LawForm::Draws,
                "the draws must be a non-empty multiple of the dimension",
            ));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid(LawForm::Draws, "the draws must be finite"));
        }
        if let Some(weights) = &weights {
            if weights.len() != values.len() / dimension {
                return Err(invalid(LawForm::Draws, "there must be one weight per draw"));
            }
            if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
                return Err(invalid(LawForm::Draws, "the weights must be finite and non-negative"));
            }
            let total: f64 = weights.iter().sum();
            if !(total.is_finite() && total > 0.0) {
                return Err(invalid(LawForm::Draws, "the weights must have a positive sum"));
            }
        }
        Ok(Self { values, dimension, weights, alignment })
    }

    /// Draws just produced from an exact law: unweighted and aligned with nothing.
    pub(super) fn from_sample(values: Vec<f64>, dimension: usize) -> Result<Self, ResultLawError> {
        Self::new(values, dimension, None, AlignmentKey::Unaligned)
    }

    /// The same draws under another alignment key.
    #[must_use]
    pub fn with_alignment(mut self, alignment: AlignmentKey) -> Self {
        self.alignment = alignment;
        self
    }

    /// The number of draws.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len() / self.dimension
    }

    /// Whether there are no draws (never true for a constructed set).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The number of coordinates per draw.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// The draws, row-major.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The per-draw weights, if any.
    #[must_use]
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    /// The alignment key.
    #[must_use]
    pub const fn alignment(&self) -> &AlignmentKey {
        &self.alignment
    }

    /// The Kish effective sample size `(sum w)^2 / sum w^2` of the weights, or the draw count
    /// when there are none.
    #[must_use]
    pub fn kish_effective_sample_size(&self) -> f64 {
        self.weights.as_deref().map_or_else(|| self.len() as f64, kish_ess)
    }

    /// One row.
    pub(super) fn row(&self, index: usize) -> &[f64] {
        &self.values[index * self.dimension..(index + 1) * self.dimension]
    }

    /// The sample of a stored draw set: the stored draws, in order. A stored set is returned
    /// whole; a different count would be a different draw set, not a sample of this one.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] when `n` is not the stored count.
    pub fn sample(&self, n: usize) -> Result<Self, ResultLawError> {
        if n == self.len() {
            Ok(self.clone())
        } else {
            Err(shape("a stored draw set is returned whole: ask for exactly its draw count"))
        }
    }

    /// The image of every draw under `x -> a x + shift`, with the weights and the alignment
    /// key preserved: row `i` of the result is the image of row `i`.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] for a map of the wrong shape; admission or cancellation from
    /// the context.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
        ctx: &ExecutionContext,
    ) -> Result<Self, ResultLawError> {
        let k = self.dimension;
        check_map(k, a, m, shift)?;
        let n = self.len();
        let cells = n.checked_mul(m).ok_or_else(|| shape("the image table is too large"))?;
        let _lease = admit_cells(ctx, cells, 8, "draw image table")?;
        let mut values = Vec::with_capacity(cells);
        for row in 0..n {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let x = self.row(row);
            for r in 0..m {
                let mut s = shift.map_or(0.0, |s| s[r]);
                for c in 0..k {
                    s += a[r * k + c] * x[c];
                }
                values.push(s);
            }
        }
        Self::new(values, m, self.weights.clone(), self.alignment)
    }
}
