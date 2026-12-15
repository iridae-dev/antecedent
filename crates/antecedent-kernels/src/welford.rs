//! Streaming mean / sum-of-squared-deviations accumulator.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Welford's online accumulator for the (optionally weighted) mean and the sum of
/// squared deviations from it.
///
/// The naive `Σx²/n − mean²` form loses every significant digit once
/// `mean² ≫ variance` (decision utilities in currency units, log-likelihood gaps);
/// this update never forms that difference, so the relative error of the variance
/// is independent of the location of the data.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Welford {
    mass: f64,
    /// Sum of squared weights, for the reliability-weight variance and effective sample size.
    mass_sq: f64,
    reliability_denom: f64,
    count: u64,
    mean: f64,
    m2: f64,
    centered: Option<(f64, f64)>,
}

/// Why a checked ingestion call was refused. The accumulator is unchanged on error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WelfordError {
    /// The observation is `NaN` or infinite.
    NonFiniteValue,
    /// The weight is `NaN`, infinite or negative.
    InvalidWeight,
}

impl core::fmt::Display for WelfordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::NonFiniteValue => "observation is not finite",
            Self::InvalidWeight => "weight is not a finite nonnegative number",
        })
    }
}

impl std::error::Error for WelfordError {}

impl Welford {
    /// Empty accumulator.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mass: 0.0,
            mass_sq: 0.0,
            reliability_denom: 0.0,
            count: 0,
            mean: 0.0,
            m2: 0.0,
            centered: None,
        }
    }

    /// Add one observation with unit weight.
    pub fn push(&mut self, x: f64) {
        self.push_weighted(1.0, x);
    }

    /// Add one observation with a nonnegative `weight` (zero weights are ignored).
    ///
    /// # Preconditions
    ///
    /// `weight` must be finite and nonnegative and `x` finite. This unchecked form does not
    /// verify them: a negative weight can drive the mass to zero or below and a non-finite
    /// input poisons every later moment. Use [`Self::try_push_weighted`] when either is not
    /// already guaranteed.
    pub fn push_weighted(&mut self, weight: f64, x: f64) {
        if weight == 0.0 {
            return;
        }
        let total = self.mass + weight;
        let delta = x - self.mean;
        let fraction = weight / total;
        // A mean shift tiny relative to the location can round entirely away,
        // making the centered update depend on which adjacent value came first.
        if self.centered.is_none()
            && self.count > 0
            && delta != 0.0
            && delta.abs() < 1e-8 * self.mean.abs()
        {
            self.centered = Some((self.mean, 0.0));
        }
        if let Some((anchor, offset_mean)) = &mut self.centered
            && (x - *anchor).is_finite()
        {
            let offset = x - *anchor;
            let delta = offset - *offset_mean;
            *offset_mean += fraction * delta;
            self.mean = *anchor + *offset_mean;
            let residual = offset - *offset_mean;
            self.m2 +=
                if residual == 0.0 && delta.is_finite() { 0.0 } else { weight * delta * residual };
        } else {
            self.centered = None;
            if !delta.is_finite() && x.is_finite() && self.mean.is_finite() && fraction.is_finite()
            {
                let half_gap = x * 0.5 - self.mean * 0.5;
                let effective_weight = weight.min(self.mass) * (weight.max(self.mass) / total);
                self.m2 += ((effective_weight * half_gap) * half_gap) * 4.0;
                self.mean = (1.0 - fraction) * self.mean + fraction * x;
            } else {
                self.mean += fraction * delta;
                let residual = x - self.mean;
                self.m2 += if residual == 0.0 && delta.is_finite() {
                    0.0
                } else {
                    weight * delta * residual
                };
            }
        }
        let old_fraction = self.mass / total;
        self.reliability_denom =
            self.reliability_denom * old_fraction + 2.0 * (weight * old_fraction);
        self.mass = total;
        self.mass_sq += weight * weight;
        self.count += 1;
    }

    /// Checked ingestion of one unit-weight observation.
    ///
    /// # Errors
    ///
    /// [`WelfordError::NonFiniteValue`] when `x` is not finite; the accumulator is unchanged.
    pub fn try_push(&mut self, x: f64) -> Result<(), WelfordError> {
        self.try_push_weighted(1.0, x)
    }

    /// Checked form of [`Self::push_weighted`]: refuses a non-finite observation or a weight
    /// that is not finite and nonnegative, leaving the accumulator unchanged. A zero weight is
    /// accepted and ignored.
    ///
    /// # Errors
    ///
    /// See [`WelfordError`].
    pub fn try_push_weighted(&mut self, weight: f64, x: f64) -> Result<(), WelfordError> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(WelfordError::InvalidWeight);
        }
        if !x.is_finite() {
            return Err(WelfordError::NonFiniteValue);
        }
        let total = self.mass + weight;
        let total_sq = self.mass_sq + weight * weight;
        if !total.is_finite() || !total_sq.is_finite() {
            return Err(WelfordError::InvalidWeight);
        }
        self.push_weighted(weight, x);
        Ok(())
    }

    /// Number of observations added.
    #[must_use]
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Total weight (`count` when every weight is 1).
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// Running (weighted) mean; `0` when empty.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Running (weighted) sum of squared deviations from the mean.
    #[must_use]
    pub const fn m2(&self) -> f64 {
        self.m2
    }

    /// Sample variance `m2 / (mass − 1)` under *frequency-weight* semantics (each weight is a
    /// repeat count), which is Bessel's correction for unit weights; `None` for fewer than 2
    /// observations or total frequency mass at most one. For reliability (precision) weights use
    /// [`Self::reliability_sample_variance`].
    #[must_use]
    pub fn sample_variance(&self) -> Option<f64> {
        (self.count >= 2 && self.mass > 1.0).then(|| (self.m2 / (self.mass - 1.0)).max(0.0))
    }

    /// Sum of squared weights.
    #[must_use]
    #[deprecated(since = "3.1.0", note = "no supported use; removed in 4.0")]
    pub const fn mass_squared(&self) -> f64 {
        self.mass_sq
    }

    /// Kish effective sample size `mass² / Σw²`; `None` when empty.
    #[must_use]
    pub fn effective_sample_size(&self) -> Option<f64> {
        (self.mass_sq > 0.0).then(|| crate::scalar::kish_ratio(self.mass, self.mass_sq))
    }

    /// Unbiased variance under *reliability-weight* semantics,
    /// `m2 / (mass − Σw² / mass)`; `None` for fewer than 2 observations or when the
    /// denominator is not positive (all mass on one observation). Equals
    /// [`Self::sample_variance`] when every weight is 1.
    #[must_use]
    pub fn reliability_sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            return None;
        }
        let denominator = self.mass - self.mass_sq / self.mass;
        let denominator = if denominator > 0.0 { denominator } else { self.reliability_denom };
        (denominator > 0.0).then(|| (self.m2 / denominator).max(0.0))
    }

    /// Standard error of the mean for unit weights, `sqrt(s² / n)`; `+∞` for fewer than
    /// 2 observations (a single draw carries no variance information).
    #[must_use]
    pub fn stderr_of_mean(&self) -> f64 {
        self.sample_variance().map_or(f64::INFINITY, |v| (v / self.mass).sqrt())
    }
}

/// One step of the multivariate Welford scatter used by streaming covariance.
///
/// `n_before` is the count before this row and must be at least 1. `mean` has
/// length `dim` and `m2` is row-major `dim×dim`. The update uses the old mean
/// on both axes, then the mean. The integer count is the one the streaming
/// covariance already used; it is not the `f64` mass of [`Welford`], so a
/// diagonal entry can differ from [`Welford::m2`] in the last bit.
///
/// A short buffer or a zero count does nothing; callers that must distinguish an invalid
/// update from a successful one use [`try_update_scatter`].
pub fn update_scatter(mean: &mut [f64], m2: &mut [f64], n_before: u64, x: &[f64]) {
    // The refusal is the documented no-op of this form.
    let _ = try_update_scatter(mean, m2, n_before, x);
}

/// Why [`try_update_scatter`] refused an update. The buffers are unchanged on error.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScatterError {
    /// `n_before` is zero (or the count would overflow): there is no mean to update.
    EmptyCount,
    /// `x` is shorter than `mean`, or `m2` is shorter than `dim × dim`.
    ShapeMismatch,
}

impl core::fmt::Display for ScatterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::EmptyCount => "scatter update requires at least one prior row",
            Self::ShapeMismatch => "scatter update buffers do not match the dimension",
        })
    }
}

impl std::error::Error for ScatterError {}

/// Checked form of [`update_scatter`]: identical arithmetic, but a zero count or a short buffer
/// is reported instead of silently skipped.
///
/// # Errors
///
/// See [`ScatterError`].
pub fn try_update_scatter(
    mean: &mut [f64],
    m2: &mut [f64],
    n_before: u64,
    x: &[f64],
) -> Result<(), ScatterError> {
    let dim = mean.len();
    let next = n_before.saturating_add(1);
    if n_before == 0 || next == 0 {
        return Err(ScatterError::EmptyCount);
    }
    if x.len() < dim || m2.len() < dim.saturating_mul(dim) {
        return Err(ScatterError::ShapeMismatch);
    }
    let correction = n_before as f64 / next as f64;
    // Aligned strides repeatedly hit the same cache sets on mirrored writes.
    if dim < 256 || !dim.is_multiple_of(128) {
        for i in 0..dim {
            let delta_i = x[i] - mean[i];
            for j in i..dim {
                let value = m2[i * dim + j] + delta_i * (x[j] - mean[j]) * correction;
                m2[i * dim + j] = value;
                m2[j * dim + i] = value;
            }
        }
    } else {
        // Update the authoritative upper triangle in contiguous runs. Mirror
        // while both tiles are hot, without reading stale lower-triangle values.
        const TILE: usize = 32;
        for start in (0..dim).step_by(TILE) {
            let end = (start + TILE).min(dim);
            for col in (start..dim).step_by(TILE) {
                let stop = (col + TILE).min(dim);
                for i in start..end {
                    let delta = x[i] - mean[i];
                    let first = i.max(col);
                    let row = &mut m2[i * dim + first..i * dim + stop];
                    for ((v, &sample), &center) in
                        row.iter_mut().zip(&x[first..stop]).zip(&mean[first..stop])
                    {
                        *v += delta * (sample - center) * correction;
                    }
                }
                for j in col..stop {
                    for i in start..end.min(j) {
                        m2[j * dim + i] = m2[i * dim + j];
                    }
                }
            }
        }
    }
    for (slot, value) in mean.iter_mut().zip(x) {
        *slot += (*value - *slot) / next as f64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_first_observation_has_zero_scatter() {
        let value = 2.0_f64.powi(1023);
        let mut acc = Welford::new();
        acc.try_push_weighted(2.0, value).unwrap();
        assert_eq!(acc.m2().abs().to_bits(), 0.0_f64.to_bits());
        acc.try_push_weighted(2.0_f64.powi(-1000), value.next_up()).unwrap();
        assert_eq!(acc.sample_variance(), Some(2.0_f64.powi(942)));
    }

    #[test]
    fn overflowing_gap_retains_small_weight_scatter() {
        let large = 2.0_f64.powi(1023);
        let tiny = f64::from_bits(1);
        for pairs in [[(1.0, large), (tiny, -large)], [(tiny, large), (1.0, -large)]] {
            let mut acc = Welford::new();
            for (weight, value) in pairs {
                acc.try_push_weighted(weight, value).unwrap();
            }
            assert_eq!(acc.m2().to_bits(), 2.0_f64.powi(974).to_bits());
        }
    }

    #[test]
    fn opposite_large_values_keep_zero_mean() {
        let value = 2.0_f64.powi(1023);
        for pair in [[value, -value], [-value, value]] {
            let mut acc = Welford::new();
            for x in pair {
                acc.try_push(x).unwrap();
            }
            assert_eq!(acc.mean().abs().to_bits(), 0.0_f64.to_bits());
            assert_eq!(acc.m2().to_bits(), f64::INFINITY.to_bits());
        }
    }

    #[test]
    fn reliability_variance_retains_tiny_second_weight() {
        let mut acc = Welford::new();
        acc.try_push_weighted(1.0, 0.0).unwrap();
        acc.try_push_weighted(1e-17, 1.0).unwrap();
        assert_eq!(acc.reliability_sample_variance(), Some(0.5));
    }

    #[test]
    fn under_two_units_of_mass_has_no_variance_and_infinite_stderr() {
        // (case, (weight, value) pushes, reliability-weighted variance when defined)
        type Case<'a> = (&'a str, &'a [(f64, f64)], Option<f64>);
        let cases: [Case<'_>; 4] = [
            ("no observations", &[], None),
            ("one observation", &[(1.0, 3.0)], None),
            ("fractional mass 0.1 + 0.1", &[(0.1, 1.0), (0.1, 3.0)], Some(2.0)),
            ("fractional mass 0.5 + 0.5", &[(0.5, 1.0), (0.5, 3.0)], Some(2.0)),
        ];
        for (name, pushes, reliability) in cases {
            let mut accumulator = Welford::new();
            for &(weight, value) in pushes {
                accumulator.push_weighted(weight, value);
            }
            assert!(accumulator.sample_variance().is_none(), "{name}: variance");
            assert!(accumulator.stderr_of_mean().is_infinite(), "{name}: stderr");
            if let Some(expected) = reliability {
                let got = accumulator.reliability_sample_variance().unwrap();
                assert!((got - expected).abs() < 1e-12, "{name}: reliability variance {got}");
            }
        }
    }

    #[test]
    fn adjacent_large_values_have_the_same_variance_in_both_orders() {
        let a = 1e12_f64;
        let b = a.next_up();
        let expected = 0.5 * (b - a).powi(2);
        for pair in [[a, b], [b, a]] {
            let mut accumulator = Welford::new();
            for value in pair {
                accumulator.push(value);
            }
            assert_eq!(accumulator.sample_variance().unwrap().to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn variance_survives_a_huge_offset() {
        // 1e8 + {-2,-1,0,1,2}: exact sample variance 2.5, exact mean 1e8.
        let mut w = Welford::new();
        for e in [-2.0, -1.0, 0.0, 1.0, 2.0] {
            w.push(1e8 + e);
        }
        assert!((w.mean() - 1e8).abs() < 1e-6);
        assert!((w.sample_variance().unwrap() - 2.5).abs() < 1e-9);
        assert!((w.stderr_of_mean() - (2.5_f64 / 5.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn effective_sample_size_does_not_square_a_mass_that_would_overflow() {
        let mut acc = Welford::new();
        acc.try_push_weighted(8e153, 0.0).unwrap();
        acc.try_push_weighted(8e153, 0.0).unwrap();
        assert!((acc.effective_sample_size().unwrap() - 2.0).abs() <= 2.0 * f64::EPSILON);
    }

    #[test]
    fn weighted_matches_repeated_unit_weights() {
        let mut a = Welford::new();
        a.push_weighted(3.0, 1.0);
        a.push_weighted(1.0, 5.0);
        let mut b = Welford::new();
        for x in [1.0, 1.0, 1.0, 5.0] {
            b.push(x);
        }
        assert!((a.mean() - b.mean()).abs() < 1e-14);
        assert!((a.m2() - b.m2()).abs() < 1e-14);
    }

    #[test]
    fn checked_ingestion_refuses_bad_inputs_without_mutation() {
        let mut w = Welford::new();
        w.try_push(1.0).unwrap();
        let before = w;
        assert_eq!(w.try_push(f64::NAN), Err(WelfordError::NonFiniteValue));
        assert_eq!(w.try_push_weighted(-1.0, 2.0), Err(WelfordError::InvalidWeight));
        assert_eq!(w.try_push_weighted(f64::NAN, 2.0), Err(WelfordError::InvalidWeight));
        assert_eq!(w.try_push_weighted(f64::INFINITY, 2.0), Err(WelfordError::InvalidWeight));
        assert_eq!(w, before);
        w.try_push_weighted(0.0, 5.0).unwrap();
        assert_eq!(w, before);
    }

    #[test]
    fn reliability_variance_matches_frequency_variance_for_unit_weights() {
        let mut w = Welford::new();
        for x in [1.0, 2.0, 4.0, 8.0] {
            w.push(x);
        }
        let a = w.sample_variance().unwrap();
        let b = w.reliability_sample_variance().unwrap();
        assert!((a - b).abs() < 1e-12);
        assert!((w.effective_sample_size().unwrap() - 4.0).abs() < 1e-12);
        // Unequal weights: reliability denominator mass − Σw²/mass differs from mass − 1.
        let mut u = Welford::new();
        u.push_weighted(3.0, 1.0);
        u.push_weighted(1.0, 5.0);
        let denominator = 4.0 - 10.0 / 4.0;
        assert!((u.reliability_sample_variance().unwrap() - u.m2() / denominator).abs() < 1e-12);
        let mut single = Welford::new();
        single.push_weighted(2.0, 1.0);
        assert!(single.reliability_sample_variance().is_none());
    }

    #[test]
    fn checked_scatter_reports_invalid_updates_and_matches_the_unchecked_form() {
        let mut mean = [1.0, 2.0];
        let mut m2 = [0.0; 4];
        assert_eq!(
            try_update_scatter(&mut mean, &mut m2, 0, &[1.0, 1.0]),
            Err(ScatterError::EmptyCount)
        );
        assert_eq!(
            try_update_scatter(&mut mean, &mut m2, 1, &[1.0]),
            Err(ScatterError::ShapeMismatch)
        );
        assert_eq!(
            try_update_scatter(&mut mean, &mut [0.0; 3], 1, &[1.0, 1.0]),
            Err(ScatterError::ShapeMismatch)
        );
        assert_eq!((mean, m2), ([1.0, 2.0], [0.0; 4]));
        let (mut mean_u, mut m2_u) = (mean, m2);
        try_update_scatter(&mut mean, &mut m2, 1, &[3.0, 5.0]).unwrap();
        update_scatter(&mut mean_u, &mut m2_u, 1, &[3.0, 5.0]);
        assert_eq!((mean, m2), (mean_u, m2_u));
    }
}
