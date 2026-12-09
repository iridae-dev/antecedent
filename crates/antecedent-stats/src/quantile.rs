//! Sample quantiles, equal-tail intervals and robust scale for finite samples.
//!
//! One owner for the two quantile conventions the estimators use: exchangeable-rank
//! (Hyndman–Fan type 6) for posterior draws and interpolated (type 7) for resampling
//! percentiles and descriptive summaries.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Consistency constant turning a median absolute deviation into a Gaussian σ.
pub(crate) const MAD_TO_SIGMA: f64 = 1.4826;

/// Rule that maps a probability to a fractional rank of the sorted sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantileRule {
    /// Hyndman–Fan type 6: the `p`-quantile sits at one-based rank `p·(D + 1)`.
    ///
    /// When a posterior is calibrated the truth is exchangeable with its `D` draws, so
    /// the interval between order statistics `r` and `s` covers it with probability
    /// exactly `(s − r)/(D + 1)`. Rank `p·(D + 1)` makes that probability the level,
    /// whereas the type-7 ranks sit about one order statistic inside on each side and
    /// under-cover at finite `D` (0.872 at `D = 64` for a 0.90 interval). Ranks outside
    /// `[1, D]` clamp to the extreme draws. Use for posterior and predictive draws.
    ExchangeableRank,
    /// Hyndman–Fan type 7: the `p`-quantile sits at zero-based rank `p·(D − 1)`.
    /// Use for resampling (bootstrap) percentiles and descriptive quantiles.
    Interpolated,
}

/// `p`-quantile of an ascending-sorted sample under `rule`; `NaN` for an empty sample.
/// `p` is clamped to `[0, 1]`; a NaN probability or a sample containing NaN yields NaN.
/// The sample must be ordered by [`f64::total_cmp`].
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "zero_based is clamped to [0, d - 1] (or 0 after the clamp), so floor and ceil are non-negative and fit usize"
)]
pub fn quantile_sorted(sorted: &[f64], p: f64, rule: QuantileRule) -> f64 {
    let d = sorted.len();
    if d == 0 || p.is_nan() || sorted[0].is_nan() || sorted[d - 1].is_nan() {
        return f64::NAN;
    }
    let p = p.clamp(0.0, 1.0);
    let zero_based = match rule {
        QuantileRule::ExchangeableRank => (p * (d + 1) as f64).clamp(1.0, d as f64) - 1.0,
        // The one type-7 implementation lives with the posterior kernels, which the
        // Bayesian backends share; it also poisons a sample that contains NaN.
        QuantileRule::Interpolated => return antecedent_kernels::quantile_type7_sorted(sorted, p),
    };
    let lo = zero_based.floor() as usize;
    let hi = zero_based.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let frac = zero_based - lo as f64;
    let difference = sorted[hi] - sorted[lo];
    if difference.is_finite() {
        sorted[lo] + difference * frac
    } else {
        // Opposite-sign finite extremes can overflow their difference even though
        // the interpolated quantile is finite. Weight each endpoint instead.
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

/// Symmetric credible interval about a specified posterior centre. Its radius is the
/// requested posterior quantile of absolute distance from that centre. This avoids
/// shifting the interval midpoint when a few influential scores skew the draws.
#[must_use]
pub fn posterior_radius_interval(draws: &[f64], centre: f64, level: f64) -> Option<[f64; 2]> {
    if draws.len() < 2 || !centre.is_finite() || !(0.0 < level && level < 1.0) {
        return None;
    }
    let mut distances: Vec<_> = draws.iter().map(|draw| (draw - centre).abs()).collect();
    if distances.iter().any(|r| !r.is_finite()) {
        return None;
    }
    distances.sort_unstable_by(f64::total_cmp);
    let radius = quantile_sorted(&distances, level, QuantileRule::ExchangeableRank);
    let bounds = [centre - radius, centre + radius];
    bounds.iter().all(|x| x.is_finite()).then_some(bounds)
}

/// Equal-tailed interval `[q((1 − level)/2), q((1 + level)/2)]` of an ascending-sorted sample.
#[must_use]
pub fn equal_tail_interval_sorted(sorted: &[f64], level: f64, rule: QuantileRule) -> (f64, f64) {
    (
        quantile_sorted(sorted, (1.0 - level) / 2.0, rule),
        quantile_sorted(sorted, f64::midpoint(1.0, level), rule),
    )
}

/// Median of an ascending-sorted sample; `NaN` for an empty sample.
///
/// Alias of [`antecedent_kernels::median_sorted`], the one owner.
pub use antecedent_kernels::median_sorted;

/// Gaussian-consistent MAD scale `1.4826 · median(|x − median(x)|)`; `None` for an empty sample.
#[must_use]
pub fn mad_sigma(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let center = median_sorted(&sorted);
    let mut deviations: Vec<f64> = values.iter().map(|v| (v - center).abs()).collect();
    deviations.sort_by(f64::total_cmp);
    Some(MAD_TO_SIGMA * median_sorted(&deviations))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchangeable_rank_rejects_nan_samples_and_probabilities() {
        for mut sample in [[1.0, 2.0, f64::NAN], [-f64::NAN, 1.0, 2.0]] {
            sample.sort_by(f64::total_cmp);
            assert!(quantile_sorted(&sample, 0.5, QuantileRule::ExchangeableRank).is_nan());
        }
        assert!(quantile_sorted(&[1.0, 2.0], f64::NAN, QuantileRule::ExchangeableRank).is_nan());
    }

    #[test]
    fn exchangeable_rank_interpolation_handles_extreme_values_and_endpoints() {
        let sample = [-f64::MAX, f64::MAX];
        assert!(quantile_sorted(&sample, 0.5, QuantileRule::ExchangeableRank).abs() < f64::EPSILON);
        for value in [f64::NEG_INFINITY, 1.0, f64::INFINITY] {
            assert_eq!(
                quantile_sorted(&[value], 0.5, QuantileRule::ExchangeableRank).to_bits(),
                value.to_bits()
            );
        }
    }

    #[test]
    fn type7_matches_the_textbook_interpolation() {
        let s = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert_eq!(
            quantile_sorted(&s, 0.0, QuantileRule::Interpolated).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            quantile_sorted(&s, 1.0, QuantileRule::Interpolated).to_bits(),
            16.0_f64.to_bits()
        );
        assert_eq!(
            quantile_sorted(&s, 0.5, QuantileRule::Interpolated).to_bits(),
            4.0_f64.to_bits()
        );
        // rank 0.25·4 = 1 exactly; rank 0.6·4 = 2.4 → 4 + 0.4·(8 − 4).
        assert_eq!(
            quantile_sorted(&s, 0.25, QuantileRule::Interpolated).to_bits(),
            2.0_f64.to_bits()
        );
        assert!((quantile_sorted(&s, 0.6, QuantileRule::Interpolated) - 5.6).abs() < 1e-12);
    }

    #[test]
    fn type6_sits_at_rank_p_times_d_plus_one() {
        // D = 9 draws 1..=9: p = 0.2 → one-based rank 2, p = 0.25 → rank 2.5.
        let s: Vec<f64> = (1..=9).map(f64::from).collect();
        assert!((quantile_sorted(&s, 0.2, QuantileRule::ExchangeableRank) - 2.0).abs() < 1e-12);
        assert!((quantile_sorted(&s, 0.25, QuantileRule::ExchangeableRank) - 2.5).abs() < 1e-12);
        // Ranks beyond the sample clamp to the extremes.
        assert_eq!(
            quantile_sorted(&s, 0.001, QuantileRule::ExchangeableRank).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            quantile_sorted(&s, 0.999, QuantileRule::ExchangeableRank).to_bits(),
            9.0_f64.to_bits()
        );
        // Level 0.6: p = 0.2 and 0.8 → ranks 2 and 8.
        let (lo, hi) = equal_tail_interval_sorted(&s, 0.6, QuantileRule::ExchangeableRank);
        assert!((lo - 2.0).abs() < 1e-12 && (hi - 8.0).abs() < 1e-12);
    }

    #[test]
    fn exchangeable_ranks_cover_at_the_nominal_level_for_an_exchangeable_truth() {
        // Truth and D draws exchangeable ⇒ the truth's rank is uniform on 1..=D+1, and
        // an interval on order statistics (r, s) covers with probability (s − r)/(D + 1).
        // D = 64, level 0.90: ranks 3.25 and 61.75 → coverage (61.75 − 3.25)/65 = 0.9,
        // where the type-7 ranks 4.15 and 60.85 give 56.7/65 = 0.872.
        let s: Vec<f64> = (1..=64).map(f64::from).collect();
        let (lo, hi) = equal_tail_interval_sorted(&s, 0.9, QuantileRule::ExchangeableRank);
        assert!((lo - 3.25).abs() < 1e-12 && (hi - 61.75).abs() < 1e-12);
        let (lo7, hi7) = equal_tail_interval_sorted(&s, 0.9, QuantileRule::Interpolated);
        assert!((lo7 - 4.15).abs() < 1e-12 && (hi7 - 60.85).abs() < 1e-12);
    }

    #[test]
    fn empty_sample_is_nan_and_mad_is_sigma_scaled() {
        assert!(quantile_sorted(&[], 0.5, QuantileRule::Interpolated).is_nan());
        assert!(median_sorted(&[]).is_nan());
        assert_eq!(mad_sigma(&[]), None);
        // |x − 3| = [2, 1, 0, 1, 2] → sorted [0, 1, 1, 2, 2], median 1.
        let mad = mad_sigma(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert!((mad - MAD_TO_SIGMA).abs() < 1e-15);
    }
}
