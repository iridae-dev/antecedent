//! Posterior draw reductions.
//!
//! One semantic entry point for scalar/portable mean / variance / quantile over
//! a contiguous draw column. Dispatch once per batch via [`KernelPolicy`].
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::KernelPolicy;

use crate::dispatch::{KernelImpl, select_impl};
use crate::portable;
use crate::scalar;
use crate::view::F64VectorView;

/// Reduce a contiguous posterior-draw column.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PosteriorReduceOp {
    /// Arithmetic mean.
    Mean,
    /// Population variance (÷n).
    Variance,
    /// Sample standard deviation (÷(n−1)); undefined (`None`) for fewer than two draws.
    Std,
    /// Minimum. NaN if any draw is NaN.
    Min,
    /// Maximum. NaN if any draw is NaN.
    Max,
}

/// Apply [`PosteriorReduceOp`] to a draw column under `policy`.
///
/// Deterministic for Mean/Variance/Std/Min/Max (no RNG). Empty input → `None`.
/// A single draw carries no spread information, so `Std` of one draw is `None`,
/// not zero. A NaN draw makes every reduction NaN, Min and Max included, so a
/// failed draw is never silently dropped from an extreme.
#[must_use]
pub fn reduce_posterior_draws(
    draws: &[f64],
    op: PosteriorReduceOp,
    policy: &KernelPolicy,
) -> Option<f64> {
    if draws.is_empty() {
        return None;
    }
    match op {
        PosteriorReduceOp::Min => return Some(extreme(draws, f64::min)),
        PosteriorReduceOp::Max => return Some(extreme(draws, f64::max)),
        _ => {}
    }
    let view = F64VectorView::contiguous(draws);
    match select_impl(policy) {
        KernelImpl::Scalar => reduce_scalar(view, op),
        KernelImpl::PortableOptimized => reduce_portable(view, op),
    }
}

/// Fold with `pick`, returning NaN as soon as any draw is NaN (`f64::min/max` would skip it).
fn extreme(draws: &[f64], pick: fn(f64, f64) -> f64) -> f64 {
    let mut acc = draws[0];
    for &v in draws {
        if v.is_nan() {
            return f64::NAN;
        }
        acc = pick(acc, v);
    }
    acc
}

fn sample_sd(population_variance: f64, n: usize) -> Option<f64> {
    if n < 2 {
        return None;
    }
    let n = n as f64;
    Some((population_variance * n / (n - 1.0)).sqrt())
}

/// Sample quantile of an ascending-sorted column by Hyndman–Fan type 7
/// (linear interpolation between order statistics, `h = (n − 1)p`).
///
/// `sorted` must be ordered by [`f64::total_cmp`]; that order puts NaN at
/// either end, so the endpoints alone detect it. A column containing NaN, an
/// empty column, or a `p` outside `[0, 1]` yields NaN rather than a finite
/// value read off an arbitrarily ordered array.
#[must_use]
pub fn quantile_type7_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 || !(0.0..=1.0).contains(&p) || sorted[0].is_nan() || sorted[n - 1].is_nan() {
        return f64::NAN;
    }
    let h = (n - 1) as f64 * p;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "h = (n - 1) * p with p in [0, 1] is finite and within [0, n - 1], so floor and ceil are non-negative and fit usize"
    )]
    let (lo, hi) = (h.floor() as usize, (h.ceil() as usize).min(n - 1));
    if lo == hi {
        return sorted[lo];
    }
    let w = h - lo as f64;
    sorted[lo] * (1.0 - w) + sorted[hi] * w
}

/// A posterior column is reduced without a mask, so the mask-length check cannot fail.
fn unmasked<T>(result: Result<T, crate::view::ViewError>) -> T {
    result.expect("posterior reduction passes no mask, so the length check cannot fail")
}

fn posterior_sd_needs_recovery(sd: f64, view: F64VectorView<'_>) -> bool {
    if sd != 0.0 {
        return !sd.is_finite();
    }
    let draws = view.as_slice().expect("a draw column is contiguous");
    crate::numeric::zero_sd_may_have_underflowed(draws.iter().copied(), draws[0])
}

fn reduce_scalar(view: F64VectorView<'_>, op: PosteriorReduceOp) -> Option<f64> {
    match op {
        PosteriorReduceOp::Mean => unmasked(scalar::masked_mean(view, None)),
        PosteriorReduceOp::Variance => unmasked(scalar::masked_variance(view, None)),
        PosteriorReduceOp::Std => {
            let sd = sample_sd(unmasked(scalar::masked_variance(view, None))?, view.len())?;
            if !posterior_sd_needs_recovery(sd, view) {
                Some(sd)
            } else {
                let mean = unmasked(scalar::masked_mean(view, None))?;
                let draws = view.as_slice().expect("a draw column is contiguous");
                Some(crate::numeric::recover_centered_sd(
                    draws.iter().copied(),
                    mean,
                    draws.len() - 1,
                    sd,
                ))
            }
        }
        PosteriorReduceOp::Min | PosteriorReduceOp::Max => {
            unreachable!("extremes are reduced on the raw slice before dispatch")
        }
    }
}

fn reduce_portable(view: F64VectorView<'_>, op: PosteriorReduceOp) -> Option<f64> {
    match op {
        PosteriorReduceOp::Mean => unmasked(portable::masked_mean(view, None)),
        PosteriorReduceOp::Variance => unmasked(portable::masked_variance(view, None)),
        PosteriorReduceOp::Std => {
            let sd = sample_sd(unmasked(portable::masked_variance(view, None))?, view.len())?;
            if !posterior_sd_needs_recovery(sd, view) {
                Some(sd)
            } else {
                let mean = unmasked(portable::masked_mean(view, None))?;
                let draws = view.as_slice().expect("a draw column is contiguous");
                Some(crate::numeric::recover_centered_sd(
                    draws.iter().copied(),
                    mean,
                    draws.len() - 1,
                    sd,
                ))
            }
        }
        PosteriorReduceOp::Min | PosteriorReduceOp::Max => reduce_scalar(view, op),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reductions_recover_finite_moments_in_both_policies() {
        let draws: Vec<_> = (0..20).map(|i| if i % 2 == 0 { 1e154 } else { -1e154 }).collect();
        let tiny = [-1e-200, 1e-200];
        for policy in [KernelPolicy::scalar_only(), KernelPolicy::default_policy()] {
            let var = reduce_posterior_draws(&draws, PosteriorReduceOp::Variance, &policy).unwrap();
            assert!((var / 1e308 - 1.0).abs() < 1e-15);
            let sd = reduce_posterior_draws(&draws, PosteriorReduceOp::Std, &policy).unwrap();
            assert!((sd / 1e154 - (20.0_f64 / 19.0).sqrt()).abs() < 1e-15);
            let sd = reduce_posterior_draws(&tiny, PosteriorReduceOp::Std, &policy).unwrap();
            assert!((sd / 1e-200 - 2.0_f64.sqrt()).abs() < 1e-15);
        }
    }

    use antecedent_core::KernelPolicy;

    #[test]
    fn mean_matches_hand() {
        let d = [1.0, 2.0, 3.0, 4.0];
        let m = reduce_posterior_draws(&d, PosteriorReduceOp::Mean, &KernelPolicy::scalar_only())
            .unwrap();
        assert!((m - 2.5).abs() < 1e-12);
    }

    fn reduce(draws: &[f64], op: PosteriorReduceOp) -> Option<f64> {
        reduce_posterior_draws(draws, op, &KernelPolicy::scalar_only())
    }

    #[test]
    fn nan_draws_propagate_through_min_and_max() {
        let d = [3.0, f64::NAN, 1.0];
        assert!(reduce(&d, PosteriorReduceOp::Min).unwrap().is_nan());
        assert!(reduce(&d, PosteriorReduceOp::Max).unwrap().is_nan());
        assert!(reduce(&[f64::NAN], PosteriorReduceOp::Min).unwrap().is_nan());
        assert_eq!(reduce(&[3.0, -1.0, 2.0], PosteriorReduceOp::Min), Some(-1.0));
        assert_eq!(reduce(&[3.0, -1.0, 2.0], PosteriorReduceOp::Max), Some(3.0));
    }

    #[test]
    fn std_of_one_draw_is_undefined_not_zero() {
        assert_eq!(reduce(&[5.0], PosteriorReduceOp::Std), None);
        let sd = reduce(&[1.0, 3.0], PosteriorReduceOp::Std).unwrap();
        // Sample sd of {1, 3}: sqrt(((1-2)^2 + (3-2)^2) / 1) = sqrt(2).
        assert!((sd - 2.0_f64.sqrt()).abs() < 1e-12);
        let policy = KernelPolicy::default_policy();
        let portable =
            reduce_posterior_draws(&[1.0, 3.0], PosteriorReduceOp::Std, &policy).unwrap();
        assert!((portable - 2.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn type7_matches_hand_interpolation() {
        let s = [1.0, 2.0, 4.0, 8.0, 16.0];
        // h = 4 * 0.25 = 1.0 -> exactly the 2nd order statistic.
        assert_eq!(quantile_type7_sorted(&s, 0.25).to_bits(), 2.0_f64.to_bits());
        // h = 4 * 0.6 = 2.4 -> 4 + 0.4 * (8 - 4) = 5.6.
        assert!((quantile_type7_sorted(&s, 0.6) - 5.6).abs() < 1e-12);
        assert_eq!(quantile_type7_sorted(&s, 0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(quantile_type7_sorted(&s, 1.0).to_bits(), 16.0_f64.to_bits());
        // n = 1001, p = 0.975 -> h = 975 exactly (order statistic 975).
        let ramp: Vec<f64> = (0..=1000).map(f64::from).collect();
        assert!((quantile_type7_sorted(&ramp, 0.025) - 25.0).abs() < 1e-12);
        assert!((quantile_type7_sorted(&ramp, 0.975) - 975.0).abs() < 1e-12);
        // n = 40, p = 0.975 -> h = 38.025 -> 38 + 0.025 * 1 on a unit ramp.
        let r40: Vec<f64> = (0..40).map(f64::from).collect();
        assert!((quantile_type7_sorted(&r40, 0.975) - 38.025).abs() < 1e-12);
    }

    #[test]
    fn type7_is_nan_for_undefined_inputs() {
        assert!(quantile_type7_sorted(&[], 0.5).is_nan());
        assert!(quantile_type7_sorted(&[1.0, 2.0], 1.5).is_nan());
        assert!(quantile_type7_sorted(&[1.0, 2.0], f64::NAN).is_nan());
        // total_cmp sorts +NaN last and -NaN first; both poison the quantile.
        let mut a = vec![3.0, f64::NAN, 1.0, 2.0];
        a.sort_by(f64::total_cmp);
        assert!(quantile_type7_sorted(&a, 0.5).is_nan());
        let mut b = vec![3.0, -f64::NAN, 1.0, 2.0];
        b.sort_by(f64::total_cmp);
        assert!(quantile_type7_sorted(&b, 0.5).is_nan());
    }
}
