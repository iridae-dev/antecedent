//! The finite table form.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::sample_categorical;

use super::alignment::Independence;
use super::draws::DrawsLaw;
use super::error::{
    CANCEL_STRIDE, LawForm, Operation, ResultLawError, admit_cells, check_cancel, domain, invalid,
    shape,
};
use super::support::{PROBABILITY_SUM_TOLERANCE, check_map, check_point};

/// A finite distribution on sorted, distinct, finite real support points.
///
/// The CDF, the quantile (the generalised inverse `inf { x : F(x) >= p }`), the probability
/// mass, the mean and the variance are exact sums over the atoms.
#[derive(Clone, Debug, PartialEq)]
pub struct TableLaw {
    support: Vec<f64>,
    probabilities: Vec<f64>,
    cumulative: Vec<f64>,
}

impl TableLaw {
    /// A table with strictly increasing finite `support` and non-negative finite
    /// `probabilities` summing to one within [`PROBABILITY_SUM_TOLERANCE`].
    ///
    /// # Errors
    /// [`ResultLawError::Invalid`] for an empty table, lengths that differ, support that is not
    /// finite and strictly increasing, or probabilities that are negative, not finite or do not
    /// sum to one.
    pub fn new(support: Vec<f64>, probabilities: Vec<f64>) -> Result<Self, ResultLawError> {
        if support.is_empty() || support.len() != probabilities.len() {
            return Err(invalid(
                LawForm::Table,
                "a table needs one probability per support point and at least one point",
            ));
        }
        if support.iter().any(|x| !x.is_finite()) || support.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid(
                LawForm::Table,
                "the support must be finite and strictly increasing",
            ));
        }
        if probabilities.iter().any(|p| !p.is_finite() || *p < 0.0) {
            return Err(invalid(
                LawForm::Table,
                "the probabilities must be finite and non-negative",
            ));
        }
        let total: f64 = probabilities.iter().sum();
        if (total - 1.0).abs() > PROBABILITY_SUM_TOLERANCE {
            return Err(invalid(LawForm::Table, "the probabilities must sum to one"));
        }
        // Adding zero turns a negative zero into a positive zero, so one atom has one spelling.
        let support = support.into_iter().map(|x| x + 0.0).collect();
        Ok(Self::from_validated(support, probabilities))
    }

    fn from_validated(support: Vec<f64>, probabilities: Vec<f64>) -> Self {
        let mut running = 0.0;
        let cumulative = probabilities
            .iter()
            .map(|p| {
                running += p;
                running
            })
            .collect();
        Self { support, probabilities, cumulative }
    }

    /// A table from unsorted atoms: sorted, with atoms at equal points merged.
    fn from_atoms(mut atoms: Vec<(f64, f64)>) -> Self {
        atoms.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut support: Vec<f64> = Vec::with_capacity(atoms.len());
        let mut probabilities: Vec<f64> = Vec::with_capacity(atoms.len());
        for (x, p) in atoms {
            let x = x + 0.0;
            match support.last() {
                Some(last) if last.total_cmp(&x).is_eq() => {
                    if let Some(mass) = probabilities.last_mut() {
                        *mass += p;
                    }
                }
                _ => {
                    support.push(x);
                    probabilities.push(p);
                }
            }
        }
        Self::from_validated(support, probabilities)
    }

    /// The support points, strictly increasing.
    #[must_use]
    pub fn support(&self) -> &[f64] {
        &self.support
    }

    /// The probability of each support point.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The exact CDF `P(X <= t)`.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for a `NaN` point.
    pub fn cdf(&self, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Cdf, t)?;
        let at_or_below = self.support.partition_point(|&x| x <= t);
        Ok(if at_or_below == 0 { 0.0 } else { self.cumulative[at_or_below - 1].min(1.0) })
    }

    /// The generalised inverse `inf { x : F(x) >= p }` for `p` in `(0, 1]`.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for `p` outside `(0, 1]`.
    pub fn quantile(&self, p: f64) -> Result<f64, ResultLawError> {
        if !(p.is_finite() && p > 0.0 && p <= 1.0) {
            return Err(domain(Operation::Quantile, "the probability must lie in (0, 1]"));
        }
        let first = self.cumulative.partition_point(|&c| c < p);
        // Rounding can leave the last cumulative sum a few ulps under one.
        Ok(self.support[first.min(self.support.len() - 1)])
    }

    /// The probability mass at `t`: zero away from the support.
    ///
    /// # Errors
    /// [`ResultLawError::Domain`] for a `NaN` point.
    pub fn pmf(&self, t: f64) -> Result<f64, ResultLawError> {
        check_point(Operation::Pmf, t)?;
        Ok(self
            .support
            .binary_search_by(|x| x.total_cmp(&(t + 0.0)))
            .map_or(0.0, |index| self.probabilities[index]))
    }

    /// The mean `sum p x`.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.support.iter().zip(&self.probabilities).map(|(x, p)| p * x).sum()
    }

    /// The second moment `sum p x^2`.
    #[must_use]
    pub fn second_moment(&self) -> f64 {
        self.support.iter().zip(&self.probabilities).map(|(x, p)| p * x * x).sum()
    }

    /// The variance `sum p (x - mean)^2`.
    #[must_use]
    pub fn variance(&self) -> f64 {
        let mean = self.mean();
        self.support.iter().zip(&self.probabilities).map(|(x, p)| p * (x - mean) * (x - mean)).sum()
    }

    /// The exact image under `x -> a x + shift` for a one-coordinate table: atoms are mapped,
    /// re-sorted for a negative slope, and merged where the map sends two atoms to one point.
    ///
    /// # Errors
    /// [`ResultLawError::Shape`] unless the map is `1 x 1`: the image of a scalar under a map
    /// to more coordinates is not a table.
    pub fn linear_map(
        &self,
        a: &[f64],
        m: usize,
        shift: Option<&[f64]>,
    ) -> Result<Self, ResultLawError> {
        check_map(1, a, m, shift)?;
        if m != 1 {
            return Err(shape("the image of a table is a table only for a map to one coordinate"));
        }
        let (slope, offset) = (a[0], shift.map_or(0.0, |s| s[0]));
        let atoms: Vec<(f64, f64)> = self
            .support
            .iter()
            .zip(&self.probabilities)
            .map(|(x, p)| (slope * x + offset, *p))
            .collect();
        Ok(Self::from_atoms(atoms))
    }

    /// `n` exact draws, one coordinate.
    ///
    /// # Errors
    /// Admission or cancellation from the context.
    pub fn sample(
        &self,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<DrawsLaw, ResultLawError> {
        let _lease = admit_cells(ctx, n, 8, "table draw column")?;
        let mut values = Vec::with_capacity(n);
        for row in 0..n {
            if row % CANCEL_STRIDE == 0 {
                check_cancel(ctx)?;
            }
            let atom = sample_categorical(rng, &self.probabilities)
                .ok_or_else(|| invalid(LawForm::Table, "the probabilities carry no mass"))?;
            values.push(self.support[atom]);
        }
        DrawsLaw::from_sample(values, 1)
    }

    /// The exact law of `X + Y` for two independent tables, by convolution of their atoms.
    ///
    /// The independence is asserted by the token, which the caller obtained from the check that
    /// established it. The `n x m` pair table is admitted through the context before it is built
    /// and cancellation is polled while it is filled.
    ///
    /// # Errors
    /// Admission or cancellation from the context; [`ResultLawError::Shape`] when the pair
    /// count is not representable.
    pub fn convolve(
        &self,
        other: &Self,
        _independence: &Independence,
        ctx: &ExecutionContext,
    ) -> Result<Self, ResultLawError> {
        let (n, m) = (self.support.len(), other.support.len());
        let pairs = n.checked_mul(m).ok_or_else(|| shape("the pair table is too large"))?;
        let _lease = admit_cells(ctx, pairs, 16, "convolution pair table")?;
        let mut atoms = Vec::with_capacity(pairs);
        let mut since_poll = 0_usize;
        for (x, p) in self.support.iter().zip(&self.probabilities) {
            if since_poll >= CANCEL_STRIDE {
                check_cancel(ctx)?;
                since_poll = 0;
            }
            since_poll += m;
            for (y, q) in other.support.iter().zip(&other.probabilities) {
                atoms.push((x + y, p * q));
            }
        }
        check_cancel(ctx)?;
        Ok(Self::from_atoms(atoms))
    }
}
