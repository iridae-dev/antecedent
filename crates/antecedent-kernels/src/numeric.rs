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
    let mean = compensated_sum_or_plain(values.iter().copied()) / values.len() as f64;
    if mean.is_finite() {
        mean
    } else {
        recover_finite_mean(values.iter().copied(), values.len(), mean)
    }
}

/// Recover a finite mean after the caller's original reduction overflows.
///
/// The iterator must contain `count` values. If an input is non-finite, return the
/// caller's original result so its non-finite propagation rule is preserved.
#[doc(hidden)]
#[cold]
#[must_use]
pub fn recover_finite_mean(values: impl Iterator<Item = f64>, count: usize, original: f64) -> f64 {
    if count == 0 {
        return original;
    }
    let divisor = 2.0 * count.next_power_of_two() as f64;
    let subnormal_cutoff = f64::MIN_POSITIVE * divisor;
    let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut sum = CompensatedSum::default();
    let mut tiny = CompensatedSum::default();
    for value in values {
        if !value.is_finite() {
            return original;
        }
        low = low.min(value);
        high = high.max(value);
        if value.abs() < subnormal_cutoff {
            // Keep the terms that scaling could round into subnormals. They
            // can survive in the mean if the large terms cancel.
            tiny.add(value);
        } else {
            sum.add(value / divisor);
        }
    }
    let sum = sum.total();
    let count = count as f64;
    let restored = sum * divisor;
    let mean = if restored.is_finite() {
        (restored + tiny.total()) / count
    } else {
        sum / (count / divisor)
    };
    mean.clamp(low, high)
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

/// Floor of the exact product `a * b`.
///
/// Equals `(a * b).floor()` unless the rounding error of the f64 product crosses
/// an integer. Callers that also need the fractional part should keep
/// `a * b - floor` when this returns that same floor, so ordinary positions stay
/// bit-identical.
#[inline]
#[must_use]
pub fn floor_exact_product(a: f64, b: f64) -> f64 {
    let hi = a * b;
    if !hi.is_finite() {
        return hi.floor();
    }
    let lo = a.mul_add(b, -hi);
    if lo == 0.0 {
        return hi.floor();
    }
    let base = hi.floor();
    let frac = hi - base;
    if lo > 0.0 && lo >= 1.0 - frac {
        base + 1.0
    } else if lo < 0.0 && lo < -frac {
        base - 1.0
    } else {
        base
    }
}

/// Round-half-away-from-zero of the exact product `a * b`.
///
/// Equals `(a * b).round()` unless the exact product lies on the other side of
/// the half-integer tie that the f64 product landed on.
#[inline]
#[must_use]
pub fn round_exact_product(a: f64, b: f64) -> f64 {
    let hi = a * b;
    if !hi.is_finite() {
        return hi.round();
    }
    let lo = a.mul_add(b, -hi);
    if lo == 0.0 {
        return hi.round();
    }
    let base = hi.floor();
    let frac = hi - base;
    if (frac - 0.5).abs() > lo.abs() {
        return hi.round();
    }
    let delta = (hi - (base + 0.5)) + lo;
    if delta > 0.0 || (delta == 0.0 && hi >= 0.0) { base + 1.0 } else { base }
}

/// Whether centering `values` at `mean` lost the spread in `centered_ss`.
///
/// False for ordinary samples, including an exactly constant column. True when
/// the centered sum of squares underflowed, or the mean is so large beside the
/// spread (`2^40` standard deviations) that `x - mean` cannot represent it.
#[must_use]
pub fn centering_lost(values: &[f64], mean: f64, centered_ss: f64) -> bool {
    if values.is_empty() || !mean.is_finite() || !centered_ss.is_finite() {
        return false;
    }
    if centered_ss == 0.0 {
        #[allow(
            clippy::float_cmp,
            reason = "exact inequality distinguishes a constant column from one whose spread underflowed"
        )]
        return values.iter().any(|value| value.is_finite() && *value != mean);
    }
    if !centered_ss.is_normal() {
        return true;
    }
    let sd = (centered_ss / values.len() as f64).sqrt();
    mean.abs() * 2f64.powi(-40) > sd
}

/// `left - factor * right`, using the original subtraction unless it cancelled.
///
/// The threshold is `2^40` times the result: ordinary elimination, which loses
/// a few bits, keeps the two-rounding `left - factor * right`. A result that
/// small beside the product is recomputed with a fused multiply-add.
#[inline]
#[must_use]
pub fn cancel_axpy(left: f64, factor: f64, right: f64) -> f64 {
    let product = factor * right;
    let updated = left - product;
    if product.is_finite()
        && updated.is_finite()
        && (product == 0.0 || updated.abs() >= product.abs() * 2f64.powi(-40))
    {
        updated
    } else {
        let recovered = (-factor).mul_add(right, left);
        if recovered.is_finite() { recovered } else { updated }
    }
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
    scale: u32,
    tiny: f64,
}

impl CompensatedSum {
    /// Add one term.
    #[inline]
    pub const fn add(&mut self, value: f64) {
        let mut scaled_value = value;
        let mut i = 0;
        while i < self.scale {
            let half = scaled_value * 0.5;
            if half.is_subnormal() || (half == 0.0 && scaled_value != 0.0) {
                let mut lost = scaled_value - half * 2.0;
                let mut j = 0;
                while j < i {
                    lost *= 2.0;
                    j += 1;
                }
                self.tiny += lost;
            }
            scaled_value = half;
            i += 1;
        }
        let mut next = self.total + scaled_value;
        // Keep headroom after finite partial sums overflow; the stored values
        // represent the original sum multiplied by 2^-scale.
        if next.is_infinite() && self.total.is_finite() && scaled_value.is_finite() {
            self.total *= 0.5;
            let half_correction = self.correction * 0.5;
            if half_correction.is_subnormal() || (half_correction == 0.0 && self.correction != 0.0)
            {
                let mut lost = self.correction - half_correction * 2.0;
                let mut i = 0;
                while i < self.scale {
                    lost *= 2.0;
                    i += 1;
                }
                self.tiny += lost;
            }
            self.correction = half_correction;
            scaled_value *= 0.5;
            self.scale += 1;
            next = self.total + scaled_value;
        }
        self.finish_add(scaled_value, next);
    }

    #[inline]
    const fn finish_add(&mut self, scaled_value: f64, next: f64) {
        self.correction += if self.total.abs() >= scaled_value.abs() {
            (self.total - next) + scaled_value
        } else {
            (scaled_value - next) + self.total
        };
        self.total = next;
    }

    /// Compensated total, `total + correction`.
    #[inline]
    #[must_use]
    pub const fn total(self) -> f64 {
        let mut value = self.total + self.correction;
        if self.scale == 0 {
            return value;
        }
        let mut i = 0;
        while i < self.scale {
            value *= 2.0;
            i += 1;
        }
        value + self.tiny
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

    /// Interleave independent ordered reductions. The iterator must
    /// reproduce the same terms when cloned for an overflow replay.
    #[inline]
    pub(crate) fn parallel_totals<const N: usize>(
        values: impl Iterator<Item = [f64; N]> + Clone,
    ) -> [f64; N] {
        let mut sums = [Self::default(); N];
        for row in values.clone() {
            for (sum, value) in sums.iter_mut().zip(row) {
                sum.finish_add(value, sum.total + value);
            }
        }
        let totals = sums.map(Self::total);
        // Once an unscaled partial sum becomes non-finite, IEEE addition
        // cannot make it finite again. Replay with the scaling path.
        if totals.iter().all(|v| v.is_finite()) {
            return totals;
        }
        sums = [Self::default(); N];
        for row in values {
            for (sum, value) in sums.iter_mut().zip(row) {
                sum.add(value);
            }
        }
        sums.map(Self::total)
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
    let mean = mean(values);
    let ss = compensated_sum_or_plain(values.iter().map(|v| {
        let d = v - mean;
        d * d
    }));
    let max_gap = values.iter().map(|v| (v - mean).abs()).fold(0.0_f64, f64::max);
    let ss = if mean.is_finite() && ss.is_finite() && max_gap <= mean.abs() * f64::EPSILON {
        let sum_gap = compensated_sum_or_plain(values.iter().map(|v| v - mean));
        (ss - (sum_gap / nf) * sum_gap).max(0.0)
    } else {
        ss
    };
    let sd = (ss / (nf - 1.0)).sqrt();
    if sd.is_finite() && sd != 0.0 {
        sd
    } else {
        recover_centered_sd(values.iter().copied(), mean, n - 1, sd)
    }
}

/// Test a zero spread before rescanning for underflow. At 2^-450 or above, the
/// smallest distinct gap around the reference (or a center sufficiently close
/// to the first value) has a square that survives division by any slice length.
#[inline]
#[allow(
    clippy::float_cmp,
    reason = "exact equality distinguishes a constant column, including signed zeros"
)]
pub(crate) fn zero_sd_may_have_underflowed(
    values: impl Iterator<Item = f64>,
    reference: f64,
) -> bool {
    const MIN_ORDINARY_MAGNITUDE: f64 = f64::from_bits(573 << 52); // 2^-450
    if reference.abs() >= MIN_ORDINARY_MAGNITUDE || !reference.is_finite() {
        return false;
    }
    let mut different = false;
    for value in values {
        if value != reference {
            different = true;
        }
    }
    different
}

/// Scale centered gaps before squaring when the caller's sum has overflowed or
/// underflowed to zero. A genuinely non-finite input keeps the original result.
#[doc(hidden)]
#[cold]
#[must_use]
pub fn recover_centered_sd(
    values: impl Iterator<Item = f64> + Clone,
    mean: f64,
    denominator: usize,
    original: f64,
) -> f64 {
    if original == 0.0 && !zero_sd_may_have_underflowed(values.clone(), mean) {
        return original;
    }
    let Some((scaled, scale, half)) = scaled_centered_squares(values.clone(), mean, denominator)
    else {
        return original;
    };
    let sd = scale * scaled.sqrt();
    let sd = if half { 2.0 * sd } else { sd };
    if sd >= 0.5 * f64::MAX {
        let centered = values.map(|v| centered_gap(v, mean, half));
        if squared_norm_overflows_f64(centered, denominator, half) {
            return f64::INFINITY;
        }
        return sd.min(f64::MAX);
    }
    sd
}

#[cold]
pub(crate) fn recover_centered_variance(
    values: impl Iterator<Item = f64> + Clone,
    mean: f64,
    denominator: usize,
    original: f64,
) -> f64 {
    let Some((scaled, scale, half)) = scaled_centered_squares(values.clone(), mean, denominator)
    else {
        return original;
    };
    let scaled = if half { 4.0 * scaled } else { scaled };
    let variance = (scaled * scale) * scale;
    if variance >= 0.5 * f64::MAX {
        let centered = values.map(|v| centered_gap(v, mean, half));
        if squared_sum_overflows_f64(centered, denominator, half, SquaredSumBoundary::Variance) {
            return f64::INFINITY;
        }
        return variance.min(f64::MAX);
    }
    variance
}

fn centered_gap(value: f64, mean: f64, half: bool) -> f64 {
    if half { 0.5 * value - 0.5 * mean } else { value - mean }
}

fn scaled_centered_squares(
    values: impl Iterator<Item = f64> + Clone,
    mean: f64,
    denominator: usize,
) -> Option<(f64, f64, bool)> {
    if !mean.is_finite() || denominator == 0 {
        return None;
    }
    let mut scale = 0.0_f64;
    for value in values.clone() {
        if !value.is_finite() {
            return None;
        }
        scale = scale.max((value - mean).abs());
    }
    let half = scale.is_infinite();
    if half {
        scale =
            values.clone().map(|value| centered_gap(value, mean, true).abs()).fold(0.0, f64::max);
    }
    if scale == 0.0 {
        return Some((0.0, 0.0, false));
    }
    let squares =
        values.map(|value| (centered_gap(value, mean, half) / scale).powi(2)).sum::<f64>();
    Some((squares / denominator as f64, scale, half))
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
    // Independent maxima break the dependency chain. Signed zero ties
    // are immaterial here: exp(+0) and exp(-0) both return exactly one.
    let mut maxima = [f64::NEG_INFINITY; 4];
    let (blocks, tail) = log_w.as_chunks::<4>();
    let mut invalid = false;
    for block in blocks {
        for (m, &v) in maxima.iter_mut().zip(block) {
            invalid |= v.is_nan() || v == f64::INFINITY;
            *m = m.max(v);
        }
    }
    let mut max = maxima.into_iter().fold(f64::NEG_INFINITY, f64::max);
    for &v in tail {
        invalid |= v.is_nan() || v == f64::INFINITY;
        max = max.max(v);
    }
    if invalid {
        return Err(LogWeightError::Invalid);
    }
    if max == f64::NEG_INFINITY {
        return Err(LogWeightError::NoMass);
    }
    // Keep the original ordered sum while the exponential is in a register.
    let mut sum = -0.0;
    out.extend(log_w.iter().map(|lw| {
        let w = (lw - max).exp();
        sum += w;
        w
    }));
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

// Stable byte passes on the unsigned equivalent of f64::total_cmp.
// Equal NaN payloads retain input order even though they never form a tie.
fn rank_order(values: &[f64], order: &mut [usize]) {
    if order.len() < 8192 || values.windows(2).all(|p| p[0].total_cmp(&p[1]).is_gt()) {
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        return;
    }
    if values.windows(2).all(|p| !p[0].total_cmp(&p[1]).is_gt()) {
        return;
    }
    // The stable comparison sort exploits repeated keys. Probe a
    // spread of values without changing their order or mutating the
    // output permutation. A missed tie affects only dispatch, never ranks.
    let mut sample = [0_u64; 256];
    let step = values.len() / sample.len();
    for (slot, &value) in sample.iter_mut().zip(values.iter().step_by(step)) {
        *slot = value.to_bits();
    }
    sample.sort_unstable();
    if sample.windows(2).filter(|p| p[0] == p[1]).take(4).count() == 4 {
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        return;
    }
    let key = |v: f64| {
        let bits = v.to_bits();
        if bits >> 63 == 0 { bits ^ (1 << 63) } else { !bits }
    };
    // A permutation cannot change a byte histogram. Count all passes
    // together before the first scatter, while input reads are sequential.
    let mut histograms = vec![[0usize; 256]; 8];
    for &v in values {
        for (hist, byte) in histograms.iter_mut().zip(key(v).to_le_bytes()) {
            hist[usize::from(byte)] += 1;
        }
    }
    let mut scratch = vec![0; order.len()];
    let mut src = order;
    let mut dst = scratch.as_mut_slice();
    for (pass, offsets) in histograms.iter_mut().enumerate() {
        let digit = |i: usize| usize::from(key(values[i]).to_le_bytes()[pass]);
        let mut start = 0;
        for count in offsets.iter_mut() {
            let next = start + *count;
            *count = start;
            start = next;
        }
        for &i in src.iter() {
            let offset = &mut offsets[digit(i)];
            dst[*offset] = i;
            *offset += 1;
        }
        std::mem::swap(&mut src, &mut dst);
    }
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
    rank_order(values, order);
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

/// Whether the norm `sqrt(sum(gap²) / denominator)` rounds to infinity in binary64.
/// If `half_inputs` is set, the norm is in half units and is doubled before the test.
/// The gaps must be finite rounded binary64 values and the denominator must be positive.
///
/// The overflow midpoint is `2^1024 - 2^970`. Its square has bits 1995..2047
/// and bit 1940 set. All binary64 squares are integer multiples of `2^-2148`,
/// so the boundary comparison uses an exact fixed-width subtraction.
///
/// # Panics
///
/// Panics if `denominator == 0`.
#[doc(hidden)]
#[cold]
#[inline(never)]
pub fn squared_norm_overflows_f64(
    gaps: impl Iterator<Item = f64>,
    denominator: usize,
    half_inputs: bool,
) -> bool {
    squared_sum_overflows_f64(gaps, denominator, half_inputs, SquaredSumBoundary::StandardDeviation)
}

#[derive(Clone, Copy)]
enum SquaredSumBoundary {
    StandardDeviation,
    Variance,
}

#[cold]
#[allow(clippy::cast_possible_truncation, reason = "split each product into word limbs")]
fn squared_sum_overflows_f64(
    gaps: impl Iterator<Item = f64>,
    denominator: usize,
    half_inputs: bool,
    boundary: SquaredSumBoundary,
) -> bool {
    const SQUARE_EXPONENT_OFFSET: usize = 2148;
    const BOUNDARY_END: usize = 2048 + SQUARE_EXPONENT_OFFSET;
    assert!(denominator > 0, "squared norm needs a positive denominator");
    // Halving the residuals quarters the sum of squares. A denominator adds
    // at most one machine word to the largest possible boundary.
    let exponent_offset = SQUARE_EXPONENT_OFFSET - 2 * usize::from(half_inputs);
    let (begin, end) = match boundary {
        SquaredSumBoundary::StandardDeviation => (1995, 2048),
        SquaredSumBoundary::Variance => (970, 1024),
    };
    let high_begin = begin + exponent_offset;
    let high_end = end + exponent_offset;
    let mut remaining = [0_u64; (BOUNDARY_END + usize::BITS as usize).div_ceil(64)];
    if let SquaredSumBoundary::StandardDeviation = boundary {
        let low_bit = 1940 + exponent_offset;
        remaining[low_bit / 64] = 1 << (low_bit % 64);
    }
    remaining[high_begin / 64] = u64::MAX << (high_begin % 64);
    remaining[high_end / 64] = (1 << (high_end % 64)) - 1;
    if denominator != 1 {
        let mut carry = 0;
        for word in &mut remaining {
            let product = u128::from(*word) * (denominator as u128) + carry;
            *word = product as u64;
            carry = product >> 64;
        }
    }

    for gap in gaps {
        debug_assert!(gap.is_finite(), "squared norm needs finite gaps");
        let bits = gap.abs().to_bits();
        let exponent = (bits >> 52) as usize;
        let fraction = bits & ((1 << 52) - 1);
        let significand = u128::from(fraction | (u64::from(exponent != 0) << 52));
        if significand == 0 {
            continue;
        }
        let square = significand * significand;
        let offset = 2 * exponent.saturating_sub(1);
        let shift = offset % 64;
        let shifted = square << shift;
        let top = if shift == 0 { 0 } else { (square >> (128 - shift)) as u64 };
        let limbs = [shifted as u64, (shifted >> 64) as u64, top];
        let mut borrow = false;
        for (i, dst) in remaining[offset / 64..].iter_mut().enumerate() {
            let (diff, term_borrow) = dst.overflowing_sub(limbs.get(i).copied().unwrap_or(0));
            let (diff, carry_borrow) = diff.overflowing_sub(u64::from(borrow));
            *dst = diff;
            borrow = term_borrow || carry_borrow;
            if i + 1 >= limbs.len() && !borrow {
                break;
            }
        }
        if borrow {
            return true;
        }
    }

    // Ties at the midpoint round to infinity.
    remaining.iter().all(|&word| word == 0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn large_rank_order_matches_stable_total_order() {
        let cases = [
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            -3.0,
            f64::from_bits(1),
        ];
        let repeated: Vec<_> = cases.into_iter().cycle().take(9001).collect();
        let mut distinct: Vec<_> = (0..9001).map(|i| f64::from((i * 97) % 9001)).collect();
        for tail in distinct.chunks_mut(1024) {
            tail[1..=cases.len()].copy_from_slice(&cases);
        }
        for values in [repeated, distinct] {
            let mut order: Vec<_> = (0..values.len()).collect();
            let mut reference = order.clone();
            reference.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
            super::rank_order(&values, &mut order);
            assert_eq!(order, reference);
        }
    }
    use super::*;

    #[test]
    fn interleaved_sums_replay_overflow_without_losing_tiny_terms() {
        let m = f64::MAX;
        let t = f64::from_bits(1);
        let rows = [[m, 1.0, t], [m, t, -t], [t, -1.0, m], [-m, 2.0, -m], [-m, -2.0, t]];
        let sums = CompensatedSum::parallel_totals(rows.into_iter());
        for (i, total) in sums.into_iter().enumerate() {
            assert_eq!(total.to_bits(), CompensatedSum::of(rows.iter().map(|r| r[i])).to_bits());
        }
    }

    #[test]
    fn compensated_sum_survives_overflowing_partial_total() {
        let large = 2.0_f64.powi(1023);
        assert_eq!(
            CompensatedSum::of([large, large, -large, -large, 2.0]).to_bits(),
            2.0_f64.to_bits()
        );
        let tiny = f64::from_bits(1);
        assert_eq!(
            CompensatedSum::of([large, large, -large, -large, tiny]).to_bits(),
            tiny.to_bits()
        );
        assert_eq!(
            CompensatedSum::of([large, large, tiny, -large, -large]).to_bits(),
            tiny.to_bits()
        );
        let boundary = f64::MIN_POSITIVE.next_up();
        assert_eq!(
            CompensatedSum::of([large, large, -large, -large, boundary]).to_bits(),
            boundary.to_bits()
        );
        assert_eq!(
            CompensatedSum::of([large, large, boundary, -large, -large]).to_bits(),
            boundary.to_bits()
        );
    }

    #[test]
    fn sample_std_is_stable_under_large_exact_shift() {
        let base = 2.0_f64.powi(52);
        assert_eq!(sample_std(&[base, base + 1.0]).to_bits(), (0.5_f64.sqrt()).to_bits());
    }

    #[test]
    fn sums_and_squares_overflow_or_underflow_before_their_moments() {
        let huge = 1e308_f64;
        let ordinary = 1e155_f64;
        let tiny = 1e-200_f64;
        assert_eq!(mean(&[huge; 20]).to_bits(), huge.to_bits());
        let max = f64::MAX;
        assert_eq!(mean(&[max, max, -max, -max, f64::from_bits(19)]).to_bits(), 4);
        assert_eq!(mean(&[huge, huge, -huge, -huge, 5.0]).to_bits(), 1.0_f64.to_bits());
        assert_eq!(sample_std(&[huge; 20]).to_bits(), 0.0_f64.to_bits());
        assert!((sample_std(&[ordinary, -ordinary]) / ordinary - 2.0_f64.sqrt()).abs() < 1e-15);
        assert!((sample_std(&[tiny, -tiny]) / tiny - 2.0_f64.sqrt()).abs() < 1e-15);
        assert!(mean(&[huge, f64::INFINITY]).is_infinite());
        assert!(sample_std(&[huge, f64::INFINITY]).is_nan());
    }

    #[test]
    fn exact_norm_overflow_boundary_respects_denominator_and_input_scale() {
        for (bits, count, expected) in
            [(0x7fef_43a7_29f8_5afb, 22, false), (0x7fef_3092_ece5_bc36, 20, true)]
        {
            let gap = f64::from_bits(bits);
            assert_eq!(
                squared_norm_overflows_f64(std::iter::repeat_n(gap, count), count - 1, false),
                expected
            );
            assert_eq!(
                squared_norm_overflows_f64(std::iter::repeat_n(gap * 0.5, count), count - 1, true),
                expected
            );
        }
        assert!(!squared_norm_overflows_f64([f64::MAX; 2].into_iter(), 2, false));
        assert!(squared_norm_overflows_f64([f64::MAX; 2].into_iter(), 1, false));
    }

    #[test]
    fn exact_variance_boundary_recovers_finite_and_refuses_overflow() {
        for (a, b, expected) in [
            (0x5fe5_7aad_82b5_1646, 0x5ff3_ea95_ba0f_9689, f64::MAX),
            (0x5fdf_f4c0_d01c_2356, 0x5ff5_2b8f_81f1_64d0, f64::INFINITY),
        ] {
            let (a, b) = (f64::from_bits(a), f64::from_bits(b));
            assert_eq!(
                recover_centered_variance([a, -a, b, -b].into_iter(), 0.0, 4, f64::INFINITY)
                    .to_bits(),
                expected.to_bits()
            );
        }
    }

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

    #[test]
    fn exact_product_floor_and_round_match_f64_off_a_tie() {
        for (a, b) in [(0.2, 10.0), (0.5, 7.0), (1.0 / 3.0, 100.0), (0.975, 8.0)] {
            let product = a * b;
            assert_eq!(floor_exact_product(a, b).to_bits(), product.floor().to_bits(), "{a}*{b}");
            assert_eq!(round_exact_product(a, b).to_bits(), product.round().to_bits(), "{a}*{b}");
        }
    }

    #[test]
    fn round_exact_product_breaks_the_spurious_half_tie() {
        // 0.975 * 20 rounds to the f64 tie 19.5. The exact product is just below it,
        // so half-away rounding of the f64 product selects 20 and the exact product selects 19.
        let hi = 0.975_f64 * 20.0;
        assert_eq!(hi.to_bits(), 19.5_f64.to_bits());
        assert_eq!(hi.round().to_bits(), 20.0_f64.to_bits());
        assert_eq!(round_exact_product(0.975, 20.0).to_bits(), 19.0_f64.to_bits());
        assert_eq!(floor_exact_product(0.975, 20.0).to_bits(), 19.0_f64.to_bits());
    }

    #[test]
    fn centering_lost_is_false_for_an_ordinary_or_constant_sample() {
        let ordinary: [f64; 3] = [1.0, 2.0, 4.0];
        let mean: f64 = 7.0 / 3.0;
        let ss: f64 = ordinary.iter().map(|v| (v - mean).powi(2)).sum();
        assert!(!centering_lost(&ordinary, mean, ss));
        assert!(!centering_lost(&[3.0, 3.0, 3.0], 3.0, 0.0));
        let shift = 2.0_f64.powi(50);
        let shifted = [shift, shift + 1.0, shift + 2.0];
        let shifted_mean = shifted.iter().sum::<f64>() / 3.0;
        let shifted_ss = shifted.iter().map(|v| (v - shifted_mean).powi(2)).sum::<f64>();
        assert!(centering_lost(&shifted, shifted_mean, shifted_ss));
    }

    #[test]
    fn cancel_axpy_keeps_an_ordinary_subtraction_and_recovers_a_cancelled_one() {
        assert_eq!(cancel_axpy(5.0, 2.0, 1.5).to_bits(), (5.0_f64 - 2.0 * 1.5).to_bits());
        let factor = 0.1_f64;
        let right = 0.1_f64;
        let product = factor * right;
        assert_eq!((product - product).to_bits(), 0.0_f64.to_bits());
        let recovered = cancel_axpy(product, factor, right);
        assert_ne!(recovered.to_bits(), 0.0_f64.to_bits());
        assert!(recovered.abs() < 1e-16, "{recovered}");
    }
}
