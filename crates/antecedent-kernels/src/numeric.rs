//! Small shared numeric primitives: logistic link, softmax, log-weight
//! normalisation, median, midranks, and a Neumaier compensated sum.
//!
//! Each function is the single workspace owner of its operation, with the
//! failure semantics documented on the function. They are deliberately free of
//! sanitising: callers that treat non-finite input as "no mass" or "ties" say so
//! at the call site.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::posterior_reduce::quantile_type7_sorted;
use crate::view::ViewError;

/// Logistic function `1 / (1 + e^{-x})`, branching on the sign of `x` so the exponential
/// argument is never positive: `e^{x} / (1 + e^{x})` for `x < 0`, `1 / (1 + e^{-x})`
/// otherwise.
///
/// Never overflows, saturates to exactly `0.0` / `1.0` at `∓∞`, keeps the full relative
/// accuracy of tiny probabilities for very negative `x` (down to the subnormals) and
/// propagates `NaN`. Callers that need a probability bounded away from `{0, 1}` apply their
/// own explicit clip to the result.
#[inline]
#[must_use]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Neumaier-compensated sum of `values` in iteration order.
///
/// The compensation term of an infinite partial sum is `NaN` (`∞ − ∞`), which would turn an
/// honest infinite total into `NaN`. When the compensated total is not finite the plain
/// left-to-right sum is returned instead, so `NaN` and infinities propagate exactly as they do
/// for an uncompensated sum.
#[must_use]
pub(crate) fn compensated_sum_or_plain(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let compensated = CompensatedSum::of(values.clone());
    if compensated.is_finite() { compensated } else { values.sum() }
}

/// Arithmetic mean `Σx / n`; `NaN` for an empty slice, and any `NaN` or infinite value
/// propagates (no sanitising). The sum is Neumaier-compensated, so a long or badly scaled
/// sample does not accumulate rounding error linearly in `n`. The single plain-mean owner;
/// the masked and weighted forms are in [`crate::scalar`].
#[inline]
#[must_use]
pub fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    compensated_sum_or_plain(values.iter().copied()) / values.len() as f64
}

/// Dot product `Σ aᵢ bᵢ`, summed left to right with no sanitising (a `NaN` propagates).
///
/// # Panics
///
/// Panics in debug builds if the lengths differ; in release the common prefix is used.
#[inline]
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len(), "dot length mismatch");
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Neumaier compensated accumulator.
///
/// A running `f64` total drops a unit that sits next to a shift larger than the
/// mantissa. The correction term keeps it. Adding a sequence one value at a time
/// matches summing that same sequence in one call. Two orders of a cancelling
/// series agree to within a few units in the last place; a caller that needs
/// identical bits sorts first.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompensatedSum {
    total: f64,
    correction: f64,
}

impl CompensatedSum {
    /// Add one term.
    #[inline]
    pub const fn add(&mut self, value: f64) {
        let next = self.total + value;
        self.correction += if self.total.abs() >= value.abs() {
            (self.total - next) + value
        } else {
            (value - next) + self.total
        };
        self.total = next;
    }

    /// Compensated total, `total + correction`.
    #[inline]
    #[must_use]
    pub const fn total(self) -> f64 {
        self.total + self.correction
    }

    /// Sum `values` in iteration order.
    #[must_use]
    pub fn of(values: impl IntoIterator<Item = f64>) -> f64 {
        let mut acc = Self::default();
        for value in values {
            acc.add(value);
        }
        acc.total()
    }
}

/// Unbiased sample standard deviation `sqrt(Σ(x − x̄)² / (n − 1))`; `NaN` for fewer than two
/// values, and a `NaN` value gives `NaN`. Both the mean and the centered sum of squares use
/// compensated accumulation (two-pass).
#[must_use]
pub fn sample_std(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return f64::NAN;
    }
    let nf = n as f64;
    let mean = compensated_sum_or_plain(values.iter().copied()) / nf;
    let ss = compensated_sum_or_plain(values.iter().map(|v| {
        let d = v - mean;
        d * d
    }));
    (ss / (nf - 1.0)).sqrt()
}

/// `softplus(x) = ln(1 + e^x)` without overflow: `x + ln_1p(e^{-x})` for `x > 0`,
/// `ln_1p(e^{x})` otherwise. It is the negative log of [`sigmoid`]`(-x)`, so
/// `-ln σ(η)` is `softplus(-η)`.
#[inline]
#[must_use]
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 { x + (-x).exp().ln_1p() } else { x.exp().ln_1p() }
}

/// Max-shifted softmax of the logits in `values`, written back in place.
///
/// The exponentials are taken against the maximum so they cannot overflow. An empty slice is
/// left untouched. Logits may be `-∞` (probability `0`); if no logit is finite, or any is
/// `NaN`, or the maximum is `+∞`, the output is `NaN` throughout, never a silent uniform.
pub fn softmax_in_place(values: &mut [f64]) {
    if values.is_empty() {
        return;
    }
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for v in values.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in values.iter_mut() {
        *v *= inv;
    }
}

/// Why [`normalize_log_weights_into`] refused a log-weight vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogWeightError {
    /// The vector is empty.
    Empty,
    /// A log-weight is `NaN` or `+∞`: an impossible weight, not a zero one.
    Invalid,
    /// Every log-weight is `-∞`: the total mass is zero.
    NoMass,
}

impl core::fmt::Display for LogWeightError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Empty => "no log-weights to normalize",
            Self::Invalid => "log-weights contain NaN or +infinity",
            Self::NoMass => "log-weights carry no finite mass",
        })
    }
}

impl std::error::Error for LogWeightError {}

/// Self-normalise log-weights into `out` (cleared, then one weight per input, summing to 1).
///
/// The single owner of log-weight normalisation, with the `NaN`-rejecting default:
///
/// * `-∞` is a legitimate zero weight and is kept as `0.0`;
/// * `NaN` or `+∞` is [`LogWeightError::Invalid`], never silently dropped;
/// * an empty input is [`LogWeightError::Empty`];
/// * all `-∞` is [`LogWeightError::NoMass`].
///
/// On error `out` is left empty.
///
/// # Errors
///
/// See [`LogWeightError`].
pub fn normalize_log_weights_into(log_w: &[f64], out: &mut Vec<f64>) -> Result<(), LogWeightError> {
    out.clear();
    if log_w.is_empty() {
        return Err(LogWeightError::Empty);
    }
    let mut max = f64::NEG_INFINITY;
    for &lw in log_w {
        if lw.is_nan() || lw == f64::INFINITY {
            return Err(LogWeightError::Invalid);
        }
        max = max.max(lw);
    }
    if max == f64::NEG_INFINITY {
        return Err(LogWeightError::NoMass);
    }
    out.extend(log_w.iter().map(|lw| (lw - max).exp()));
    // The maximum contributes exactly 1, so the sum is at least 1.
    let sum: f64 = out.iter().sum();
    for w in out.iter_mut() {
        *w /= sum;
    }
    Ok(())
}

/// Allocating form of [`normalize_log_weights_into`].
///
/// # Errors
///
/// See [`LogWeightError`].
pub fn normalize_log_weights(log_w: &[f64]) -> Result<Vec<f64>, LogWeightError> {
    let mut out = Vec::with_capacity(log_w.len());
    normalize_log_weights_into(log_w, &mut out)?;
    Ok(out)
}

/// Median of an ascending-sorted sample: the type-7 quantile at `0.5`, so the even-`n` value
/// is `0.5·a + 0.5·b` of the two middle order statistics.
///
/// `NaN` for an empty sample or when the sorted sample carries a `NaN` at either end.
#[inline]
#[must_use]
pub fn median_sorted(sorted: &[f64]) -> f64 {
    quantile_type7_sorted(sorted, 0.5)
}

/// Midranks (1-based; ties share the average of the ranks they span) of `values` into `out`.
///
/// Values are ordered by `f64::total_cmp` and ties use ordinary floating-point equality.
/// Signed zeros share a midrank, and each NaN gets a distinct rank. Callers that cannot
/// tolerate NaN must reject it first.
///
/// On error `out` is left untouched.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `out.len() != values.len()`.
pub fn midranks_into(values: &[f64], out: &mut [f64]) -> Result<(), ViewError> {
    midranks_with_order_into(values, out, &mut Vec::new(), |_| {})
}

/// Compute the same midranks as [`midranks_into`], retaining the ascending permutation in
/// `order` and visiting the size of each group tied by ordinary floating-point equality.
/// The visitor sees the tied groups in ascending order, omitting singletons.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `out.len() != values.len()`. In that case the output,
/// order and visitor are untouched.
#[doc(hidden)]
pub fn midranks_with_order_into(
    values: &[f64],
    out: &mut [f64],
    order: &mut Vec<usize>,
    mut visit_tied_group: impl FnMut(usize),
) -> Result<(), ViewError> {
    if values.len() != out.len() {
        return Err(ViewError::InvalidShape { message: "midranks_into length mismatch" });
    }
    let n = values.len();
    order.clear();
    order.extend(0..n);
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n
            && values[order[j]].partial_cmp(&values[order[i]]) == Some(std::cmp::Ordering::Equal)
        {
            j += 1;
        }
        // 1-based ranks i+1 ..= j average to (i + 1 + j) / 2.
        let average = (i + 1 + j) as f64 / 2.0;
        for &k in &order[i..j] {
            out[k] = average;
        }
        if j - i > 1 {
            visit_tied_group(j - i);
        }
        i = j;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_midranks_keep_signed_zero_order_and_visit_ties() {
        let values = [0.0, 1.0, -0.0, 1.0, -2.0, 1.0];
        let mut order = vec![usize::MAX];
        let mut ties = Vec::new();
        let mut ranks = [0.0; 6];
        midranks_with_order_into(&values, &mut ranks, &mut order, |len| ties.push(len)).unwrap();
        assert_eq!(order, [4, 2, 0, 1, 3, 5]);
        assert_eq!(ties, [2, 3]);
        assert_eq!(ranks.map(f64::to_bits), [2.5_f64, 5.0, 2.5, 5.0, 1.0, 5.0].map(f64::to_bits));
    }

    #[test]
    fn sigmoid_is_stable_and_symmetric() {
        assert_eq!(sigmoid(0.0).to_bits(), 0.5_f64.to_bits());
        assert_eq!(sigmoid(f64::INFINITY).to_bits(), 1.0_f64.to_bits());
        assert_eq!((sigmoid(f64::NEG_INFINITY)).abs().to_bits(), 0.0_f64.to_bits());
        assert_eq!(sigmoid(800.0).to_bits(), 1.0_f64.to_bits());
        assert!(sigmoid(f64::NAN).is_nan());
        // Reference: 1/(1+e^-2) = 0.8807970779778823 (mpmath).
        assert!((sigmoid(2.0) - 0.880_797_077_977_882_3).abs() < 2e-16);
        // Tiny probabilities keep relative accuracy: e^-700 / (1 + e^-700).
        let tiny = sigmoid(-700.0);
        assert!((tiny / (-700.0_f64).exp() - 1.0).abs() < 1e-15);
        for x in [0.3, 1.0, 5.0, 30.0] {
            assert!((sigmoid(x) + sigmoid(-x) - 1.0).abs() < 4e-16, "x={x}");
        }
    }

    #[test]
    fn mean_dot_and_sample_std_contracts() {
        assert!(mean(&[]).is_nan());
        assert_eq!(mean(&[1.0, 2.0, 6.0]).to_bits(), 3.0_f64.to_bits());
        assert!(mean(&[1.0, f64::NAN]).is_nan());
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).to_bits(), 32.0_f64.to_bits());
        assert_eq!((dot(&[], &[])).abs().to_bits(), 0.0_f64.to_bits());
        assert!(dot(&[f64::NAN], &[0.0]).is_nan());
        // 1, 2, 3, 4: s^2 = 5/3.
        assert!((sample_std(&[1.0, 2.0, 3.0, 4.0]) - (5.0_f64 / 3.0).sqrt()).abs() < 1e-15);
        assert!(sample_std(&[1.0]).is_nan());
        assert!(sample_std(&[1.0, f64::NAN]).is_nan());
        assert_eq!((sample_std(&[2.0, 2.0, 2.0])).abs().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-16);
        assert_eq!(softplus(1000.0).to_bits(), 1000.0_f64.to_bits());
        assert!((softplus(-800.0) - 0.0).abs() < f64::MIN_POSITIVE);
        // softplus(-x) = -ln sigmoid(x).
        for x in [-30.0, -2.0, 0.5, 8.0] {
            assert!((softplus(-x) + sigmoid(x).ln()).abs() < 1e-14, "x={x}");
        }
    }

    #[test]
    fn softmax_in_place_boundaries() {
        let mut v = [1.0, 2.0, 3.0];
        softmax_in_place(&mut v);
        assert!((v.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!((v[2] / v[1] - 1.0_f64.exp()).abs() < 1e-14);
        // Huge logits do not overflow.
        let mut big = [1000.0, 1000.0];
        softmax_in_place(&mut big);
        assert_eq!(big.map(f64::to_bits), [0.5_f64, 0.5].map(f64::to_bits));
        // -inf is a zero probability.
        let mut z = [f64::NEG_INFINITY, 0.0];
        softmax_in_place(&mut z);
        assert_eq!(z.map(f64::to_bits), [0.0_f64, 1.0].map(f64::to_bits));
        // No finite logit, or a NaN, is NaN rather than uniform.
        let mut none = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        softmax_in_place(&mut none);
        assert!(none.iter().all(|p| p.is_nan()));
        let mut nan = [0.0, f64::NAN];
        softmax_in_place(&mut nan);
        assert!(nan.iter().all(|p| p.is_nan()));
        let mut empty: [f64; 0] = [];
        softmax_in_place(&mut empty);
    }

    #[test]
    fn log_weight_normalisation_contract() {
        let w = normalize_log_weights(&[0.0, 0.0, f64::NEG_INFINITY]).unwrap();
        assert_eq!(w, vec![0.5, 0.5, 0.0]);
        // Shift invariance.
        let a = normalize_log_weights(&[-1000.0, -1001.0]).unwrap();
        let b = normalize_log_weights(&[0.0, -1.0]).unwrap();
        assert!((a[0] - b[0]).abs() < 1e-15 && (a[1] - b[1]).abs() < 1e-15);
        assert_eq!(normalize_log_weights(&[]), Err(LogWeightError::Empty));
        assert_eq!(normalize_log_weights(&[0.0, f64::NAN]), Err(LogWeightError::Invalid));
        assert_eq!(normalize_log_weights(&[f64::INFINITY, 0.0]), Err(LogWeightError::Invalid));
        assert_eq!(normalize_log_weights(&[f64::NEG_INFINITY; 3]), Err(LogWeightError::NoMass));
        let mut out = vec![9.0];
        assert!(normalize_log_weights_into(&[f64::NAN], &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn median_and_midranks() {
        assert!(median_sorted(&[]).is_nan());
        assert_eq!(median_sorted(&[3.0]).to_bits(), 3.0_f64.to_bits());
        assert_eq!(median_sorted(&[1.0, 2.0, 9.0]).to_bits(), 2.0_f64.to_bits());
        assert_eq!(median_sorted(&[1.0, 2.0, 4.0, 9.0]).to_bits(), 3.0_f64.to_bits());
        let mut r = [0.0; 6];
        midranks_into(&[5.0, 1.0, 5.0, 3.0, 5.0, 1.0], &mut r).unwrap();
        // sorted: 1,1 -> 1.5 ; 3 -> 3 ; 5,5,5 -> 5
        assert_eq!(r.map(f64::to_bits), [5.0_f64, 1.5, 5.0, 3.0, 5.0, 1.5].map(f64::to_bits));
        let mut e: [f64; 0] = [];
        midranks_into(&[], &mut e).unwrap();
        // -0.0 and 0.0 are tied.
        let mut z = [0.0; 2];
        midranks_into(&[0.0, -0.0], &mut z).unwrap();
        assert_eq!(z.map(f64::to_bits), [1.5_f64, 1.5].map(f64::to_bits));
        let mut short = [0.0];
        assert_eq!(
            midranks_into(&[1.0, 2.0], &mut short).unwrap_err(),
            crate::view::ViewError::InvalidShape { message: "midranks_into length mismatch" }
        );
        assert_eq!(short.map(f64::to_bits), [0.0_f64].map(f64::to_bits));
    }

    /// Ordered integer for an IEEE-754 value, so adjacent floats differ by one.
    fn ordered_bits(value: f64) -> u64 {
        let bits = value.to_bits();
        if bits & (1_u64 << 63) == 0 { bits | (1_u64 << 63) } else { !bits }
    }

    fn ulps_between(left: f64, right: f64) -> u64 {
        if !left.is_finite() || !right.is_finite() {
            return u64::MAX;
        }
        ordered_bits(left).abs_diff(ordered_bits(right))
    }

    fn naive_sum(values: &[f64]) -> f64 {
        let mut total = 0.0_f64;
        for value in values {
            total += value;
        }
        total
    }

    #[test]
    fn cancelling_series_agrees_across_addition_order() {
        let shift = 2.0_f64.powi(53);
        let forward = [shift, 1.0, -shift, 1.0];
        let reverse = [1.0, -shift, 1.0, shift];
        let forward_sum = CompensatedSum::of(forward);
        let reverse_sum = CompensatedSum::of(reverse);
        assert!(ulps_between(forward_sum, reverse_sum) <= 4, "{forward_sum} vs {reverse_sum}");
        assert!(ulps_between(forward_sum, 2.0) <= 4, "{forward_sum}");
        assert!(ulps_between(reverse_sum, 2.0) <= 4, "{reverse_sum}");
        assert!(
            ulps_between(naive_sum(&forward), naive_sum(&reverse)) > 4,
            "the series must actually cancel; naive order would not be a test"
        );
    }
}
