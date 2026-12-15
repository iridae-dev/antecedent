//! Scalar reference kernels (correctness baseline).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "n as f64 for means/variances is intentional")]

use crate::view::{BitMaskView, F64VectorView, ViewError};

fn shape(message: &'static str) -> ViewError {
    ViewError::InvalidShape { message }
}

/// A mask must cover exactly the vector it masks: `BitMaskView::get` reads out of
/// range as "excluded", so a short mask would silently drop the tail.
fn check_mask_len(len: usize, mask: Option<BitMaskView<'_>>) -> Result<(), ViewError> {
    if let Some(m) = mask
        && m.len() != len
    {
        return Err(shape("mask length must equal vector length"));
    }
    Ok(())
}

/// Masked sum of a vector. When `mask` is `None`, all elements are included.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `mask` is present and its length differs from `x`.
pub fn masked_sum(x: F64VectorView<'_>, mask: Option<BitMaskView<'_>>) -> Result<f64, ViewError> {
    check_mask_len(x.len(), mask)?;
    let mut acc = 0.0;
    for i in 0..x.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        // SAFETY: i < x.len()
        acc += unsafe { x.get_unchecked(i) };
    }
    Ok(acc)
}

fn included_values(
    x: F64VectorView<'_>,
    mask: Option<BitMaskView<'_>>,
) -> impl Iterator<Item = f64> + Clone {
    (0..x.len()).filter(move |&i| mask.is_none_or(|m| m.get(i))).map(move |i| {
        // SAFETY: the range yields only indices below x.len().
        unsafe { x.get_unchecked(i) }
    })
}

/// Masked mean. Returns `Ok(None)` when no valid observations.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `mask` is present and its length differs from `x`.
pub fn masked_mean(
    x: F64VectorView<'_>,
    mask: Option<BitMaskView<'_>>,
) -> Result<Option<f64>, ViewError> {
    check_mask_len(x.len(), mask)?;
    let mut acc = 0.0;
    let mut max_abs = 0.0_f64;
    let mut n = 0usize;
    for i in 0..x.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        // SAFETY: i < x.len()
        let value = unsafe { x.get_unchecked(i) };
        acc += value;
        max_abs = max_abs.max(value.abs());
        n += 1;
    }
    if n == 0 {
        return Ok(None);
    }
    if acc.is_finite() && max_abs.is_finite() && acc.abs() < max_abs * f64::EPSILON {
        acc = crate::numeric::compensated_sum_or_plain(included_values(x, mask));
    }
    let mean = acc / n as f64;
    let mean = if mean.is_finite() {
        mean
    } else {
        crate::numeric::recover_finite_mean(included_values(x, mask), n, mean)
    };
    Ok(Some(mean))
}

/// Population variance with optional mask. Returns `Ok(None)` when `n == 0`.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `mask` is present and its length differs from `x`.
pub fn masked_variance(
    x: F64VectorView<'_>,
    mask: Option<BitMaskView<'_>>,
) -> Result<Option<f64>, ViewError> {
    let Some(mean) = masked_mean(x, mask)? else {
        return Ok(None);
    };
    let mut acc = 0.0;
    let mut n = 0usize;
    let mut sum_d = 0.0;
    let mut max_d = 0.0_f64;
    for i in 0..x.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        // SAFETY: i < x.len()
        let d = unsafe { x.get_unchecked(i) } - mean;
        acc += d * d;
        sum_d += d;
        max_d = max_d.max(d.abs());
        n += 1;
    }
    let mut variance = acc / n as f64;
    if mean.is_finite() && max_d <= mean.abs() * f64::EPSILON && variance.is_finite() {
        let correction = sum_d / n as f64;
        variance = (variance - correction * correction).max(0.0);
    }
    // If every rounded square is zero, their exact average still rounds to zero.
    let variance = if variance.is_finite() && (variance != 0.0 || acc == 0.0) {
        variance
    } else {
        crate::numeric::recover_centered_variance(included_values(x, mask), mean, n, variance)
    };
    Ok(Some(variance))
}

/// Gather values at `indices` into `out` (`out.len()` must equal `indices.len()`).
///
/// # Errors
///
/// [`crate::view::ViewError::InvalidShape`] when `out.len() != indices.len()`, or
/// [`crate::view::ViewError::OutOfBounds`] when an index does not address `src`.
pub fn gather(
    src: F64VectorView<'_>,
    indices: &[usize],
    out: &mut [f64],
) -> Result<(), crate::view::ViewError> {
    if out.len() != indices.len() {
        return Err(crate::view::ViewError::InvalidShape {
            message: "gather out.len() must equal indices.len()",
        });
    }
    for (dst, &idx) in out.iter_mut().zip(indices.iter()) {
        *dst = src.get(idx)?;
    }
    Ok(())
}

/// Population covariance of paired observations. Returns `Ok(None)` when no valid pairs.
///
/// Deterministic left-to-right reduction. Tolerance class: `StableFloat`.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `x` and `y` differ in length, or when `mask`
/// is present and its length differs from `x`.
pub fn masked_covariance(
    x: F64VectorView<'_>,
    y: F64VectorView<'_>,
    mask: Option<BitMaskView<'_>>,
) -> Result<Option<f64>, ViewError> {
    if x.len() != y.len() {
        return Err(shape("covariance views must share length"));
    }
    check_mask_len(x.len(), mask)?;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut n = 0usize;
    for i in 0..x.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        // SAFETY: i < x.len(), and y.len() == x.len() was checked above
        sx += unsafe { x.get_unchecked(i) };
        // SAFETY: as above, i < y.len()
        sy += unsafe { y.get_unchecked(i) };
        n += 1;
    }
    if n == 0 {
        return Ok(None);
    }
    let nf = n as f64;
    let raw_mx = sx / nf;
    let raw_my = sy / nf;
    let mx = if raw_mx.is_finite() {
        raw_mx
    } else {
        crate::numeric::recover_finite_mean(included_values(x, mask), n, raw_mx)
    };
    let my = if raw_my.is_finite() {
        raw_my
    } else {
        crate::numeric::recover_finite_mean(included_values(y, mask), n, raw_my)
    };
    let mut acc = 0.0;
    let (mut sum_dx, mut sum_dy) = (0.0, 0.0);
    let (mut max_dx, mut max_dy) = (0.0_f64, 0.0_f64);
    for i in 0..x.len() {
        if mask.is_some_and(|m| !m.get(i)) {
            continue;
        }
        // SAFETY: i < x.len(), and y.len() == x.len() was checked above
        let dx = unsafe { x.get_unchecked(i) } - mx;
        // SAFETY: as above, i < y.len()
        let dy = unsafe { y.get_unchecked(i) } - my;
        acc += dx * dy;
        sum_dx += dx;
        sum_dy += dy;
        max_dx = max_dx.max(dx.abs());
        max_dy = max_dy.max(dy.abs());
    }
    let mut covariance = acc / nf;
    if mx.is_finite()
        && my.is_finite()
        && covariance.is_finite()
        && (max_dx <= mx.abs() * f64::EPSILON || max_dy <= my.abs() * f64::EPSILON)
    {
        covariance -= (sum_dx / nf) * (sum_dy / nf);
    }
    Ok(Some(covariance))
}

/// Standardize `x` in place: subtract mean, divide by `max(sample_sd, eps)`.
///
/// Sample SD uses `n - 1` when `n > 1`; otherwise scale is `max(1, eps)`.
/// Returns `(mean, scale)` applied. Tolerance class: `StableFloat`.
///
/// # Panics
///
/// Never panics for finite `eps`; empty slice returns `(0.0, eps.max(1.0))` without mutation.
#[must_use]
pub fn standardize_inplace(x: &mut [f64], eps: f64) -> (f64, f64) {
    let eps = if eps.is_finite() && eps > 0.0 { eps } else { 1e-12 };
    let n = x.len();
    if n == 0 {
        return (0.0, eps.max(1.0));
    }
    let raw_mean = crate::numeric::compensated_sum_or_plain(x.iter().copied()) / n as f64;
    let mean = if raw_mean.is_finite() {
        raw_mean
    } else {
        crate::numeric::recover_finite_mean(x.iter().copied(), n, raw_mean)
    };
    let var = crate::numeric::compensated_sum_or_plain(x.iter().map(|&v| {
        let d = v - mean;
        d * d
    }));
    let scale = if n > 1 {
        let raw_sd = (var / (n - 1) as f64).sqrt();
        let sd = if !raw_sd.is_finite() || (raw_sd < 1e-150 && eps < 1e-150) {
            crate::numeric::recover_centered_sd(x.iter().copied(), mean, n - 1, raw_sd)
        } else {
            raw_sd
        };
        sd.max(eps)
    } else {
        1.0_f64.max(eps)
    };
    if mean.is_finite() && scale.is_finite() {
        for v in x.iter_mut() {
            let gap = *v - mean;
            *v = if gap.is_finite() { gap / scale } else { *v / scale - mean / scale };
        }
    }
    (mean, scale)
}

/// Fill `out` (`n * n`) with pairwise L1 distances `|x_i - x_j|`.
///
/// Deterministic row-major fill. Tolerance class: `Exact` for finite inputs.
/// On error `out` is left untouched.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when `out.len() != x.len() * x.len()`.
pub fn pairwise_l1_fill(x: &[f64], out: &mut [f64]) -> Result<(), ViewError> {
    let n = x.len();
    if out.len() != n.saturating_mul(n) {
        return Err(shape("pairwise out must be n*n"));
    }
    // Streaming each row avoids a second, strided store stream. For
    // finite inputs abs(x-y) and abs(y-x) agree even on overflow. Keep
    // the original operand order for nonfinite pairs and NaN payloads.
    if n >= 32 && x.iter().all(|v| v.is_finite()) {
        for (row, &xi) in out.chunks_exact_mut(n).zip(x) {
            for (slot, &xj) in row.iter_mut().zip(x) {
                *slot = (xi - xj).abs();
            }
        }
        return Ok(());
    }
    // |xi - xj| is symmetric exactly (negation is exact), so compute the upper triangle once
    // and mirror it.
    for i in 0..n {
        let xi = x[i];
        #[allow(
            clippy::eq_op,
            reason = "IEEE self-subtraction preserves NaN for nonfinite inputs; a constant zero would hide an invalid diagonal"
        )]
        let diagonal = (xi - xi).abs();
        out[i * n + i] = diagonal;
        for j in (i + 1)..n {
            let d = (xi - x[j]).abs();
            out[i * n + j] = d;
            out[j * n + i] = d;
        }
    }
    Ok(())
}

/// Accumulate contingency counts: `out[x_code * n_y_levels + y_code] += 1` for each row.
///
/// `x_codes` / `y_codes` are level indexes (same length). Counts stored as `f64`.
/// Tolerance class: `Exact`. A refused call leaves `out` unchanged.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when the code lengths differ, `n_y_levels == 0`,
/// `out` is not a rectangle of height `n_y_levels`, or a code falls outside that rectangle.
pub fn accumulate_contingency(
    x_codes: &[u32],
    y_codes: &[u32],
    out: &mut [f64],
    n_y_levels: usize,
) -> Result<(), ViewError> {
    if x_codes.len() != y_codes.len() {
        return Err(shape("contingency code lengths"));
    }
    if n_y_levels == 0 {
        return Err(shape("n_y_levels must be > 0"));
    }
    let x_cardinality = out.len() / n_y_levels;
    if out.len() != x_cardinality.saturating_mul(n_y_levels) {
        return Err(shape("contingency out shape"));
    }
    // Independent maximum reductions vectorize. Keep the validation pass
    // separate so a late invalid code still leaves every counter untouched.
    let outside = |codes: &[u32], levels: usize| {
        codes.iter().copied().max().is_some_and(|code| code as usize >= levels)
    };
    if outside(x_codes, x_cardinality) || outside(y_codes, n_y_levels) {
        return Err(shape("contingency code out of range"));
    }
    for (&xc, &yc) in x_codes.iter().zip(y_codes.iter()) {
        let ix = xc as usize;
        let iy = yc as usize;
        out[ix * n_y_levels + iy] += 1.0;
    }
    Ok(())
}

/// Bootstrap / weighted-CI contract: non-finite and negative weights become `0`.
#[inline]
#[must_use]
pub fn sanitize_weight(w: f64) -> f64 {
    if w.is_finite() { w.max(0.0) } else { 0.0 }
}

/// Kish effective sample size `(Σw)² / Σw²` of a weight vector.
///
/// This is the single workspace owner of the Kish ESS. Contract:
///
/// * normalised and unnormalised weights are both accepted (the ratio is
///   scale-free); weights are taken as given, with no sanitising;
/// * any non-finite weight (`NaN`, `±∞`) yields `NaN`: impossible weights
///   must never be mistaken for a uniform, healthy sample;
/// * an empty slice or an all-zero vector carries no mass and yields `0.0`;
/// * when the sum of weights, its square, or the sum of squares overflows,
///   the ratio uses weights rescaled by their largest magnitude.
///
/// A caller that gates on `ess.is_finite() && ess >= floor` therefore refuses
/// both the `NaN` and the zero-mass cases.
#[must_use]
pub fn kish_ess(weights: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut all_finite = true;
    for &w in weights {
        all_finite &= w.is_finite();
        sum += w;
        sum_sq += w * w;
    }
    if !all_finite {
        return f64::NAN;
    }
    let squared_sum = sum * sum;
    if squared_sum.is_finite() && sum_sq.is_finite() && sum_sq > 0.0 {
        if squared_sum == 0.0 && sum != 0.0 {
            // A nonzero sum of signed weights can square to zero while the ratio
            // still fits. Keep the sum's original cancellation before scaling it.
            let standardized_sum = sum / sum_sq.sqrt();
            return standardized_sum * standardized_sum;
        }
        return squared_sum / sum_sq;
    }
    // The ratio is scale-free. Rescaling also handles a sum of squares that
    // rounded to zero, unless the weights carry no mass at all.
    rescaled_kish_ess(weights.iter().copied())
}

/// Scale-free Kish reduction for callers whose direct ordered sums overflowed.
#[doc(hidden)]
#[cold]
#[must_use]
pub fn rescaled_kish_ess(weights: impl Iterator<Item = f64> + Clone) -> f64 {
    let scale = weights.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    let (s, q) = weights.fold((0.0_f64, 0.0_f64), |(s, q), w| {
        let u = w / scale;
        (s + u, q + u * u)
    });
    (s * s) / q
}

/// Kish ESS from a positive finite sum of squares without squaring an overflowing mass.
#[doc(hidden)]
#[must_use]
pub fn kish_ratio(sum: f64, sum_sq: f64) -> f64 {
    let squared_sum = sum * sum;
    if squared_sum.is_infinite() && sum.is_finite() && sum_sq.is_finite() {
        (sum / sum_sq.sqrt()).powi(2)
    } else {
        squared_sum / sum_sq
    }
}

/// Scale a centered finite value without first overflowing the difference.
#[doc(hidden)]
#[must_use]
pub fn weighted_deviation(weight: f64, value: f64, center: f64) -> f64 {
    let difference = value - center;
    if difference.is_finite() { weight * difference } else { weight * value - weight * center }
}

/// Weighted sum `Σ w_i x_i` (non-finite / negative weights treated as 0).
///
/// Deterministic left-to-right reduction. Tolerance class: `StableFloat`.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when the lengths differ.
pub fn weighted_sum(x: &[f64], weights: &[f64]) -> Result<f64, ViewError> {
    if x.len() != weights.len() {
        return Err(shape("weighted_sum length mismatch"));
    }
    let mut acc = 0.0;
    for (xi, &w) in x.iter().zip(weights.iter()) {
        acc += sanitize_weight(w) * xi;
    }
    Ok(acc)
}

/// Weighted mean. Returns `Ok(None)` when total weight is 0.
///
/// # Errors
///
/// [`ViewError::InvalidShape`] when the lengths differ.
pub fn weighted_mean(x: &[f64], weights: &[f64]) -> Result<Option<f64>, ViewError> {
    if x.len() != weights.len() {
        return Err(shape("weighted_mean length mismatch"));
    }
    let mut sw = 0.0;
    let mut sx = 0.0;
    for (xi, &w) in x.iter().zip(weights.iter()) {
        let ww = sanitize_weight(w);
        sw += ww;
        sx += ww * xi;
    }
    if sw <= 0.0 {
        Ok(None)
    } else if (sw.is_normal() && sx.is_finite()) || x.iter().any(|value| !value.is_finite()) {
        Ok(Some(sx / sw))
    } else {
        Ok(Some(rescaled_weighted_mean(x, weights)))
    }
}

#[cold]
fn rescaled_weighted_mean(x: &[f64], weights: &[f64]) -> f64 {
    let scale = weights.iter().map(|&w| sanitize_weight(w)).fold(0.0_f64, f64::max);
    let weights = || weights.iter().map(|&w| sanitize_weight(w));
    let mass: f64 = weights().map(|w| w / scale).sum();
    let weighted_products =
        || weights().zip(x).map(|(w, &value)| rescaled_weighted_product(w, value, scale));
    let sum = crate::numeric::compensated_sum_or_plain(weighted_products());
    if sum.is_finite() {
        return sum / mass;
    }

    // The scaled-weight products fit individually. Recover their mean with the
    // shared headroom reduction and undo the count normalization.
    let x_scale = x
        .iter()
        .zip(weights())
        .filter(|&(_, w)| w > 0.0)
        .map(|(&value, _)| value.abs())
        .fold(0.0_f64, f64::max);
    let mean = crate::numeric::recover_finite_mean(weighted_products(), x.len(), sum);
    (mean * (x.len() as f64 / mass)).clamp(-x_scale, x_scale)
}

fn rescaled_weighted_product(weight: f64, value: f64, scale: f64) -> f64 {
    let fraction = weight / scale;
    if fraction.is_normal() || weight == 0.0 {
        return fraction * value;
    }
    // Preserve a small weight's contribution when the large observation would
    // bring it back into range, but dividing the weight first would lose it.
    let scaled_value = value / scale;
    if scaled_value.is_normal() || value == 0.0 {
        return weight * scaled_value;
    }
    // A subnormal fraction with an overflowing scaled value has a tiny
    // absolute weight. Move an exact power of two between operands.
    let shift = f64::from_bits((1023 + 512) << 52);
    ((weight * shift) / scale) * (value / shift)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moments_recover_adjacent_shifted_values_and_constant_extremes() {
        let base = 2.0_f64.powi(52);
        let x = [base, base + 1.0];
        let view = F64VectorView::contiguous(&x);
        assert_eq!(masked_variance(view, None).unwrap(), Some(0.25));
        assert_eq!(masked_covariance(view, view, None).unwrap(), Some(0.25));
        let constant = [2.0_f64.powi(1023); 2];
        assert_eq!(
            masked_covariance(view, F64VectorView::contiguous(&constant), None).unwrap(),
            Some(0.0)
        );
    }

    #[test]
    fn masked_mean_recovers_severely_cancelled_values() {
        let values = [2.0_f64.powi(53), 1.0, -2.0_f64.powi(53), 1.0];
        assert_eq!(masked_mean(F64VectorView::contiguous(&values), None).unwrap(), Some(0.5));
    }

    #[test]
    fn standardizing_recovers_finite_scale_before_dividing() {
        let mut x = [-1e200, 1e200];
        let (mean, sd) = standardize_inplace(&mut x, 1e-12);
        assert!(mean.abs() < f64::MIN_POSITIVE);
        assert!((sd / 1e200 - 2.0_f64.sqrt()).abs() < 1e-14);
        assert!((x[1] - 1.0 / 2.0_f64.sqrt()).abs() < 1e-14);
        assert_eq!(x[0].to_bits(), (-x[1]).to_bits());

        let mut x = [-1e200, 1e200];
        let (_, sd) = standardize_inplace(&mut x, 2e200);
        assert_eq!(sd.to_bits(), 2e200_f64.to_bits());
        assert_eq!(x.map(f64::to_bits), [-0.5_f64, 0.5].map(f64::to_bits));
    }

    #[test]
    fn extreme_strided_moments_respect_the_selection_mask() {
        let huge = 1e308_f64;
        let data = [huge, 0.0, f64::NAN, 0.0, huge, 0.0, huge];
        let view = F64VectorView::strided(&data, 4, 2).unwrap();
        let mask = BitMaskView::new(&[0b1101], 4).unwrap();
        assert_eq!(masked_mean(view, Some(mask)).unwrap().map(f64::to_bits), Some(huge.to_bits()));
        assert_eq!(
            masked_variance(view, Some(mask)).unwrap().map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        assert!(masked_mean(view, None).unwrap().unwrap().is_nan());
    }

    #[test]
    fn weighted_mean_retains_finite_results_after_weight_or_product_overflow() {
        assert_eq!(weighted_mean(&[2.0, 4.0], &[1e308; 2]).unwrap(), Some(3.0));
        assert_eq!(weighted_mean(&[1e308; 2], &[1.0; 2]).unwrap(), Some(1e308));
        let x = [f64::MAX, f64::MAX, -f64::MAX, -f64::MAX, 1e-200];
        assert_eq!(weighted_mean(&x, &[1e308; 5]).unwrap(), Some(2e-201));
        assert_eq!(weighted_mean(&[1e308, -1e308], &[1e308; 2]).unwrap(), Some(0.0));
        assert_eq!(weighted_mean(&[1e100, 1.0, -1e100], &[1e308; 3]).unwrap(), Some(1.0 / 3.0));
        assert_eq!(
            weighted_mean(&[0.0, 0.0, f64::MAX], &[f64::MAX, f64::MAX, f64::from_bits(4)]).unwrap(),
            Some(f64::from_bits(2))
        );
        assert!(weighted_mean(&[f64::INFINITY], &[1.0]).unwrap().unwrap().is_infinite());
        assert_eq!(weighted_mean(&[f64::INFINITY], &[0.0]).unwrap(), None);
        assert!(weighted_mean(&[2.0, 4.0, f64::NAN], &[1.0, 1.0, 0.0]).unwrap().unwrap().is_nan());
    }

    #[test]
    fn weighted_mean_retains_subnormal_mass() {
        let weight = f64::from_bits(1);
        assert_eq!(weighted_mean(&[0.5], &[weight]).unwrap(), Some(0.5));
    }

    #[test]
    fn kish_ess_hand_values_and_zero_guard() {
        assert!((kish_ess(&[0.5, 0.25, 0.25]) - 8.0 / 3.0).abs() < 1e-12);
        assert!((kish_ess(&[3.0, 3.0, 3.0, 3.0]) - 4.0).abs() < 1e-12);
        assert!(kish_ess(&[0.0, 0.0]).abs() < f64::MIN_POSITIVE);
        assert!(kish_ess(&[]).abs() < f64::MIN_POSITIVE);
    }

    #[test]
    fn kish_ess_boundary_contract() {
        // Impossible weights never look uniform.
        assert!(kish_ess(&[f64::NAN, f64::NAN]).is_nan());
        assert!(kish_ess(&[0.5, f64::NAN]).is_nan());
        assert!(kish_ess(&[1.0, f64::INFINITY]).is_nan());
        assert!(kish_ess(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        // No mass.
        assert_eq!((kish_ess(&[0.0, 0.0, 0.0])).abs().to_bits(), 0.0_f64.to_bits());
        // One-hot, normalised or not.
        assert!((kish_ess(&[0.0, 1.0, 0.0]) - 1.0).abs() < 1e-15);
        assert!((kish_ess(&[0.0, 7.5, 0.0]) - 1.0).abs() < 1e-15);
        // Uniform, normalised or not.
        assert!((kish_ess(&[0.25; 4]) - 4.0).abs() < 1e-15);
        assert!((kish_ess(&[9.0; 5]) - 5.0).abs() < 1e-14);
        // Squares overflow: the rescaled path stays exact.
        let big = f64::MAX / 2.0;
        assert!((kish_ess(&[big, big, big]) - 3.0).abs() < 1e-12);
        // Scale-free.
        let w = [0.1, 0.4, 0.2, 0.3];
        let scaled: Vec<f64> = w.iter().map(|x| x * 1e6).collect();
        assert!((kish_ess(&w) - kish_ess(&scaled)).abs() < 1e-10);
    }

    #[test]
    fn kish_ess_rescales_when_only_the_squared_sum_overflows() {
        let w = 8e153_f64;
        let sum_sq = w * w + w * w;
        assert!(sum_sq.is_normal());
        assert!(((w + w) * (w + w)).is_infinite());
        assert_eq!(kish_ess(&[w, w]).to_bits(), 2.0_f64.to_bits());
    }

    #[test]
    fn kish_ess_preserves_a_representable_ratio_when_the_squared_sum_underflows() {
        let weights = [1e-155_f64, -1e-155, 1e-163];
        let sum = weights.iter().sum::<f64>();
        let sum_sq = weights.iter().map(|w| w * w).sum::<f64>();
        assert!(sum_sq.is_subnormal());
        assert_eq!((sum * sum).to_bits(), 0.0_f64.to_bits());
        let expected = 5e-17;
        assert!((kish_ess(&weights) / expected - 1.0).abs() < 1e-12);
        assert_eq!(kish_ess(&weights[..2]).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn shape_mismatches_are_shape_errors_and_leave_outputs_unchanged() {
        let x = F64VectorView::contiguous(&[1.0, 2.0]);
        let y = F64VectorView::contiguous(&[1.0]);
        assert_eq!(
            masked_covariance(x, y, None).unwrap_err(),
            ViewError::InvalidShape { message: "covariance views must share length" }
        );
        let mut pair = [9.0];
        assert_eq!(
            pairwise_l1_fill(&[1.0, 2.0], &mut pair).unwrap_err(),
            ViewError::InvalidShape { message: "pairwise out must be n*n" }
        );
        assert_eq!(pair.map(f64::to_bits), [9.0_f64].map(f64::to_bits));
        let mut table = [7.0, 7.0, 7.0, 7.0];
        assert_eq!(
            accumulate_contingency(&[0, 1], &[0], &mut table, 2).unwrap_err(),
            ViewError::InvalidShape { message: "contingency code lengths" }
        );
        assert_eq!(
            accumulate_contingency(&[0], &[0], &mut table, 0).unwrap_err(),
            ViewError::InvalidShape { message: "n_y_levels must be > 0" }
        );
        assert_eq!(
            accumulate_contingency(&[0], &[0], &mut table[..3], 2).unwrap_err(),
            ViewError::InvalidShape { message: "contingency out shape" }
        );
        assert_eq!(
            accumulate_contingency(&[4], &[0], &mut table, 2).unwrap_err(),
            ViewError::InvalidShape { message: "contingency code out of range" }
        );
        assert_eq!(table.map(f64::to_bits), [7.0_f64, 7.0, 7.0, 7.0].map(f64::to_bits));
        assert_eq!(
            weighted_mean(&[1.0], &[1.0, 1.0]).unwrap_err(),
            ViewError::InvalidShape { message: "weighted_mean length mismatch" }
        );
        // A mask shorter than the vector is a shape error, not a silent tail drop.
        {
            let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
            let bytes = [0xFFu8];
            let mask = BitMaskView::new(&bytes, 8).unwrap();
            let err = masked_sum(F64VectorView::contiguous(&x), Some(mask)).unwrap_err();
            assert_eq!(
                err,
                ViewError::InvalidShape { message: "mask length must equal vector length" }
            );
            assert_eq!(
                x.map(f64::to_bits),
                [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0].map(f64::to_bits)
            );
        }
    }

    #[test]
    fn weighted_sum_mismatch_is_invalid_shape_and_a_match_drops_negative_weights() {
        assert_eq!(
            weighted_sum(&[1.0, 2.0], &[1.0]).unwrap_err(),
            ViewError::InvalidShape { message: "weighted_sum length mismatch" }
        );
        let x = [1.0, 2.0, 3.0];
        let w = [1.0, -2.0, 4.0];
        // The negative weight is dropped: 1 * 1 + 0 * 2 + 4 * 3.
        assert_eq!(weighted_sum(&x, &w).unwrap().to_bits(), 13.0_f64.to_bits());
        assert_eq!(crate::portable::weighted_sum(&x, &w).unwrap().to_bits(), 13.0_f64.to_bits());
    }

    #[test]
    fn full_length_mask_selects_exactly_its_bits() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let bytes = [0b0000_0101u8, 0b0000_0010];
        let mask = BitMaskView::new(&bytes, 10).unwrap();
        // Bits 0, 2 and 9 are set: 1 + 3 + 10.
        assert_eq!(
            masked_sum(F64VectorView::contiguous(&x), Some(mask)).unwrap().to_bits(),
            14.0_f64.to_bits()
        );
        assert_eq!(
            masked_mean(F64VectorView::contiguous(&x), Some(mask)).unwrap(),
            Some(14.0 / 3.0)
        );
    }
}
