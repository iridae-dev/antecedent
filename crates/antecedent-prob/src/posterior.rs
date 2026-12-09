//! Columnar posterior storage.
//!
//! One heap object per draw is prohibited; draws are stored as structure-of-arrays.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::error::ProbError;

/// Parameter / quantity role in a posterior schema.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum PosteriorQuantityKind {
    /// Regression coefficient (indexed).
    Coefficient {
        /// Coefficient index in the design.
        index: usize,
        /// Optional stable name.
        name: Option<Arc<str>>,
    },
    /// Residual variance / dispersion.
    ResidualVariance,
    /// Scalar causal effect (e.g. ATE).
    Effect {
        /// Stable effect name (e.g. "ate").
        name: Arc<str>,
    },
    /// Generic named scalar.
    Scalar {
        /// Name.
        name: Arc<str>,
    },
}

/// Schema describing columnar posterior layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PosteriorSchema {
    /// Ordered quantities; column `i` in draws holds quantity `i`.
    pub quantities: Arc<[PosteriorQuantityKind]>,
}

impl PosteriorSchema {
    /// Number of quantities (columns).
    #[must_use]
    pub fn n_quantities(&self) -> usize {
        self.quantities.len()
    }

    /// Coefficient-only schema.
    #[must_use]
    pub fn coefficients(n_coef: usize) -> Self {
        let q: Vec<_> = (0..n_coef)
            .map(|i| PosteriorQuantityKind::Coefficient { index: i, name: None })
            .collect();
        Self { quantities: Arc::from(q) }
    }

    /// Attach names onto coefficient quantities by index (leaves non-coefs unchanged).
    ///
    /// Names shorter than the coefficient count leave remaining coefs unnamed.
    #[must_use]
    pub fn with_coefficient_names(&self, names: &[Arc<str>]) -> Self {
        let mut quantities = self.quantities.to_vec();
        for q in &mut quantities {
            if let PosteriorQuantityKind::Coefficient { index, name } = q
                && let Some(n) = names.get(*index)
            {
                *name = Some(Arc::clone(n));
            }
        }
        Self { quantities: Arc::from(quantities) }
    }
}

/// Columnar posterior draws: `values` is column-major `[n_draws × n_quantities]`.
///
/// Layout: quantity `q`, draw `d` is at `values[q * n_draws + d]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PosteriorDraws {
    /// Schema.
    pub schema: PosteriorSchema,
    /// Number of draws.
    pub n_draws: usize,
    /// Column-major values.
    pub values: Arc<[f64]>,
}

impl PosteriorDraws {
    /// Construct from column-major values.
    ///
    /// # Errors
    ///
    /// Length mismatch.
    pub fn from_column_major(
        schema: PosteriorSchema,
        n_draws: usize,
        values: impl Into<Arc<[f64]>>,
    ) -> Result<Self, ProbError> {
        let values = values.into();
        let expected = n_draws
            .checked_mul(schema.n_quantities())
            .ok_or(ProbError::Shape { message: "posterior dimensions overflow" })?;
        if values.len() != expected {
            return Err(ProbError::Shape {
                message: "posterior values length != n_draws * n_quantities",
            });
        }
        Ok(Self { schema, n_draws, values })
    }

    /// Number of quantities.
    #[must_use]
    pub fn n_quantities(&self) -> usize {
        self.schema.n_quantities()
    }

    /// Borrow column `q` (length `n_draws`).
    ///
    /// # Errors
    ///
    /// Out of range.
    pub fn column(&self, q: usize) -> Result<&[f64], ProbError> {
        if q >= self.n_quantities() {
            return Err(ProbError::Shape { message: "quantity index out of range" });
        }
        let start = q
            .checked_mul(self.n_draws)
            .ok_or(ProbError::Shape { message: "posterior column offset overflow" })?;
        let end = start
            .checked_add(self.n_draws)
            .ok_or(ProbError::Shape { message: "posterior column end overflow" })?;
        self.values
            .get(start..end)
            .ok_or(ProbError::Shape { message: "posterior column exceeds stored values" })
    }

    /// Value at (draw, quantity).
    ///
    /// # Errors
    ///
    /// Out of range.
    pub fn get(&self, draw: usize, quantity: usize) -> Result<f64, ProbError> {
        if draw >= self.n_draws || quantity >= self.n_quantities() {
            return Err(ProbError::Shape { message: "draw/quantity out of range" });
        }
        self.column(quantity)?
            .get(draw)
            .copied()
            .ok_or(ProbError::Shape { message: "posterior draw exceeds stored values" })
    }

    /// Contiguous batch view over draw range `[start, start+len)`.
    ///
    /// # Errors
    ///
    /// Out of range.
    pub fn batch(&self, start: usize, len: usize) -> Result<PosteriorBatch<'_>, ProbError> {
        if start.checked_add(len).is_none_or(|end| end > self.n_draws) {
            return Err(ProbError::Shape { message: "batch range out of draws" });
        }
        Ok(PosteriorBatch { draws: self, start, len })
    }

    /// Summary statistics per quantity. A malformed publicly assembled column
    /// has undefined (NaN) summaries, just as an empty or failed draw column does.
    #[must_use]
    pub fn summarize(&self) -> PosteriorSummary {
        use antecedent_core::KernelPolicy;
        use antecedent_kernels::{
            PosteriorReduceOp, quantile_type7_sorted, reduce_posterior_draws,
        };

        let n_q = self.n_quantities();
        let mut mean = vec![f64::NAN; n_q];
        let mut sd = vec![f64::NAN; n_q];
        let mut q025 = vec![f64::NAN; n_q];
        let mut q975 = vec![f64::NAN; n_q];
        let policy = KernelPolicy::default_policy();
        for q in 0..n_q {
            let Ok(col) = self.column(q) else {
                continue;
            };
            // No draws carry no location information either: NaN, never a zero mean.
            mean[q] =
                reduce_posterior_draws(col, PosteriorReduceOp::Mean, &policy).unwrap_or(f64::NAN);
            // Fewer than two draws carry no spread information: NaN, never a zero sd.
            sd[q] =
                reduce_posterior_draws(col, PosteriorReduceOp::Std, &policy).unwrap_or(f64::NAN);
            let mut sorted = col.to_vec();
            sorted.sort_by(f64::total_cmp);
            q025[q] = quantile_type7_sorted(&sorted, 0.025);
            q975[q] = quantile_type7_sorted(&sorted, 0.975);
        }
        PosteriorSummary {
            schema: self.schema.clone(),
            n_draws: self.n_draws,
            mean: Arc::from(mean),
            sd: Arc::from(sd),
            q025: Arc::from(q025),
            q975: Arc::from(q975),
        }
    }

    /// Empirical P(column `q` < threshold).
    ///
    /// # Errors
    ///
    /// Out of range, no draws, a non-finite draw, or a NaN threshold. Infinite
    /// thresholds are valid boundaries for a finite draw column.
    pub fn probability_below(&self, q: usize, threshold: f64) -> Result<f64, ProbError> {
        let col = self.column(q)?;
        if col.is_empty() || col.iter().any(|draw| !draw.is_finite()) || threshold.is_nan() {
            return Err(ProbError::Numerical {
                message: "posterior probability requires finite draws, at least one draw, and a non-NaN threshold".into(),
            });
        }
        let count = col.iter().filter(|&&x| x < threshold).count();
        Ok(count as f64 / col.len() as f64)
    }
}

/// Borrowed batch of draws for batched functional evaluation.
#[derive(Clone, Copy, Debug)]
pub struct PosteriorBatch<'a> {
    /// Parent draws.
    pub draws: &'a PosteriorDraws,
    /// Start draw index.
    pub start: usize,
    /// Number of draws in this batch.
    pub len: usize,
}

impl<'a> PosteriorBatch<'a> {
    /// Slice of column `q` for this batch.
    ///
    /// # Errors
    ///
    /// Out of range.
    pub fn column(&self, q: usize) -> Result<&'a [f64], ProbError> {
        let full = self.draws.column(q)?;
        let end = self
            .start
            .checked_add(self.len)
            .ok_or(ProbError::Shape { message: "posterior batch end overflow" })?;
        full.get(self.start..end)
            .ok_or(ProbError::Shape { message: "posterior batch range out of draws" })
    }
}

/// Summary of a posterior (means, SDs, credible intervals).
#[derive(Clone, Debug, PartialEq)]
pub struct PosteriorSummary {
    /// Schema.
    pub schema: PosteriorSchema,
    /// Draw count.
    pub n_draws: usize,
    /// Per-quantity mean.
    pub mean: Arc<[f64]>,
    /// Per-quantity sample SD.
    pub sd: Arc<[f64]>,
    /// 2.5% quantile.
    pub q025: Arc<[f64]>,
    /// 97.5% quantile.
    pub q975: Arc<[f64]>,
}

/// Scratch for batched posterior functional evaluation.
#[derive(Clone, Debug, Default)]
pub struct PosteriorEvalWorkspace {
    /// Scratch buffer for intermediate per-draw effects.
    pub effects: Vec<f64>,
    /// Scratch for design / prediction rows.
    pub row: Vec<f64>,
    /// Grow count for reuse diagnostics.
    pub grow_count: u32,
}

impl PosteriorEvalWorkspace {
    /// Ensure capacity for `n_draws` effects and `ncols` row scratch.
    pub fn prepare(&mut self, n_draws: usize, ncols: usize) {
        let mut grew = false;
        if self.effects.len() < n_draws {
            self.effects.resize(n_draws, 0.0);
            grew = true;
        }
        if self.row.len() < ncols {
            self.row.resize(ncols, 0.0);
            grew = true;
        }
        if grew {
            self.grow_count = self.grow_count.saturating_add(1);
        }
    }
}

/// Batched effect output aligned with a [`PosteriorBatch`].
#[derive(Clone, Debug, Default)]
pub struct EffectBatch {
    /// Per-draw effect values.
    pub values: Vec<f64>,
}

impl EffectBatch {
    /// Ensure length.
    pub fn prepare(&mut self, n: usize) {
        self.values.resize(n, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columnar_layout_no_object_per_draw() {
        let schema = PosteriorSchema::coefficients(2);
        let values: Arc<[f64]> = Arc::from(vec![
            1.0, 2.0, 3.0, // coef 0 draws
            4.0, 5.0, 6.0, // coef 1 draws
        ]);
        let draws = PosteriorDraws::from_column_major(schema, 3, values).unwrap();
        assert_eq!(draws.column(0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(draws.get(1, 1).unwrap().to_bits(), 5.0_f64.to_bits());
        let batch = draws.batch(1, 2).unwrap();
        assert_eq!(batch.column(0).unwrap(), &[2.0, 3.0]);
        // Storage is a single Arc<[f64]>, not Vec of draw objects.
        assert_eq!(draws.values.len(), 6);
    }

    #[test]
    fn posterior_probability_refuses_undefined_or_failed_draws() {
        for values in [vec![], vec![-1.0, f64::NAN, 1.0], vec![f64::INFINITY]] {
            let draws = PosteriorDraws::from_column_major(
                PosteriorSchema::coefficients(1),
                values.len(),
                values,
            )
            .unwrap();
            assert!(draws.probability_below(0, 0.0).is_err());
        }
        let draws =
            PosteriorDraws::from_column_major(PosteriorSchema::coefficients(1), 2, vec![-1.0, 1.0])
                .unwrap();
        assert!(draws.probability_below(0, f64::NAN).is_err());
        assert_eq!(
            draws.probability_below(0, f64::NEG_INFINITY).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(draws.probability_below(0, f64::INFINITY).unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(draws.probability_below(0, 0.0).unwrap().to_bits(), 0.5_f64.to_bits());
    }

    #[test]
    fn malformed_public_draw_and_batch_fields_return_shape_errors() {
        let draws = PosteriorDraws {
            schema: PosteriorSchema::coefficients(2),
            n_draws: usize::MAX,
            values: Arc::from([]),
        };
        assert!(draws.column(1).is_err());
        assert!(draws.get(0, 1).is_err());
        assert!(draws.summarize().mean.iter().all(|mean| mean.is_nan()));
        assert!(draws.batch(usize::MAX, 1).is_err());
        let valid =
            PosteriorDraws::from_column_major(PosteriorSchema::coefficients(1), 1, vec![1.0])
                .unwrap();
        for (start, len) in [(2, 0), (0, 2), (usize::MAX, 1)] {
            assert!(PosteriorBatch { draws: &valid, start, len }.column(0).is_err());
        }
    }

    #[test]
    fn summarize_and_probability() {
        let schema = PosteriorSchema::coefficients(1);
        let values: Arc<[f64]> = Arc::from(vec![-1.0, 0.0, 1.0, 2.0]);
        let draws = PosteriorDraws::from_column_major(schema, 4, values).unwrap();
        let s = draws.summarize();
        assert!((s.mean[0] - 0.5).abs() < 1e-12);
        assert!((draws.probability_below(0, 0.0).unwrap() - 0.25).abs() < 1e-12);
        // sd of {-1,0,1,2}: sqrt(5/3). Type-7: h = 3*0.025 = 0.075 -> -1 + 0.075;
        // h = 3*0.975 = 2.925 -> 1 + 0.925.
        assert!((s.sd[0] - (5.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert!((s.q025[0] - (-0.925)).abs() < 1e-12);
        assert!((s.q975[0] - 1.925).abs() < 1e-12);
    }

    #[test]
    fn summarize_reports_undefined_not_zero_for_degenerate_or_nan_draws() {
        // Empty and single-draw columns report undefined summaries, not zero.
        {
            let empty = PosteriorDraws::from_column_major(
                PosteriorSchema::coefficients(1),
                0,
                Arc::from(Vec::<f64>::new()),
            )
            .unwrap()
            .summarize();
            assert!(empty.mean[0].is_nan() && empty.sd[0].is_nan());
            assert!(empty.q025[0].is_nan() && empty.q975[0].is_nan());

            let one = PosteriorDraws::from_column_major(
                PosteriorSchema::coefficients(1),
                1,
                Arc::from(vec![3.0]),
            )
            .unwrap()
            .summarize();
            assert_eq!(one.mean[0].to_bits(), 3.0_f64.to_bits());
            assert!(one.sd[0].is_nan());
            assert_eq!(one.q025[0].to_bits(), 3.0_f64.to_bits());
        }

        // NaN draws propagate to the summary.
        {
            let d = PosteriorDraws::from_column_major(
                PosteriorSchema::coefficients(1),
                4,
                Arc::from(vec![1.0, f64::NAN, 3.0, 2.0]),
            )
            .unwrap()
            .summarize();
            assert!(d.mean[0].is_nan());
            assert!(d.q025[0].is_nan() && d.q975[0].is_nan());
        }
    }
}
