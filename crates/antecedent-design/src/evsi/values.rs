//! Finite scalar-affine admissibility of externally supplied branch utilities.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_kernels::numeric::CompensatedSum;

use crate::rank_rows::EVSI_BOUND_ABS;

/// Prior action values in centered units, if the branch law recovers them.
pub(crate) fn coherent_action_means(
    n_draws: usize,
    n_actions: usize,
    prior_utility: impl Fn(usize, usize) -> f64,
    probabilities: &[f64],
    branch_utility: impl Fn(usize, usize) -> f64,
) -> Option<Vec<f64>> {
    let mass = CompensatedSum::of(probabilities.iter().copied());
    if !mass.is_finite() || (mass - 1.0).abs() > 4.0 * f64::EPSILON {
        return None;
    }
    (0..n_actions)
        .map(|action| {
            let prior = CompensatedSum::of((0..n_draws).map(|draw| prior_utility(action, draw)))
                / n_draws as f64;
            let averaged = CompensatedSum::of(
                probabilities
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p > 0.0)
                    .map(|(branch, p)| p * branch_utility(branch, action)),
            );
            (averaged.is_finite()
                && prior.is_finite()
                && (averaged - prior).abs() <= EVSI_BOUND_ABS)
                .then_some(prior)
        })
        .collect()
}

/// Check that all actions can share one posterior mean in each positive-mass branch.
/// A separate mean for each action can hide a contradiction in the prior averages.
///
/// The action with the greatest utility span supplies a normalized mean coordinate.
/// On that coordinate the prior must also dominate the branch means in convex order:
/// conditioning can only shrink the expected positive part above any cutoff.
/// The caller checks the unconditional means and validates the input table's shape.
pub(crate) fn coherent_affine_branches(
    states: &[f64],
    n_actions: usize,
    utility: impl Fn(usize, usize) -> f64,
    probabilities: &[f64],
    branch_utility: impl Fn(usize, usize) -> f64,
) -> bool {
    let order = |(_, a): &(usize, &f64), (_, b): &(usize, &f64)| a.total_cmp(b);
    let Some((low, &minimum)) = states.iter().enumerate().min_by(order) else {
        return false;
    };
    let Some((high, &maximum)) = states.iter().enumerate().max_by(order) else {
        return false;
    };
    let span = maximum - minimum;
    let endpoints: Vec<_> =
        (0..n_actions).map(|a| (utility(a, low), utility(a, high) - utility(a, low))).collect();
    let Some((pivot, &(base, scale))) =
        endpoints.iter().enumerate().max_by(|(_, a), (_, b)| a.1.abs().total_cmp(&b.1.abs()))
    else {
        return false;
    };
    if !span.is_finite() || !scale.is_finite() {
        return false;
    }

    // Work in differences. The last term allows rounding of the represented
    // endpoint and branch utilities before they enter the centered calculation.
    let agrees = |fraction: f64, value: f64, (base, spread): (f64, f64)| {
        let expected = fraction * spread;
        let difference = value - base;
        difference.is_finite()
            && expected.is_finite()
            && (difference - expected).abs()
                <= EVSI_BOUND_ABS + 2.0 * f64::EPSILON * value.abs().max(base.abs())
    };
    let prior_fraction = |state: f64| if span == 0.0 { 0.0 } else { (state - minimum) / span };
    for (draw, &state) in states.iter().enumerate() {
        if !endpoints
            .iter()
            .enumerate()
            .all(|(a, &range)| agrees(prior_fraction(state), utility(a, draw), range))
        {
            // External values for a nonlinear utility require the posterior law itself.
            return false;
        }
    }

    let tolerance = EVSI_BOUND_ABS / scale.abs() + 4.0 * f64::EPSILON;
    let mut branch_means = Vec::new();
    for (branch, &mass) in probabilities.iter().enumerate().filter(|(_, p)| **p > 0.0) {
        let fraction =
            if scale == 0.0 { 0.0 } else { (branch_utility(branch, pivot) - base) / scale };
        if !fraction.is_finite()
            || fraction < -tolerance
            || fraction > 1.0 + tolerance
            || !endpoints
                .iter()
                .enumerate()
                .all(|(a, &range)| agrees(fraction, branch_utility(branch, a), range))
        {
            return false;
        }
        branch_means.push((fraction.clamp(0.0, 1.0), mass));
    }

    // Integrate the difference of the upper-tail probabilities from right to
    // left. The difference of expected positive parts is linear between knots,
    // so comparing at their union covers every cutoff without a dense table.
    let draw_mass = 1.0 / states.len() as f64;
    branch_means.extend(states.iter().map(|&state| (prior_fraction(state), -draw_mass)));
    branch_means.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut last = 1.0;
    let mut tail_gap = CompensatedSum::default();
    let mut excess = CompensatedSum::default();
    for (knot, mass) in branch_means {
        excess.add(tail_gap.total() * (last - knot));
        if excess.total() > tolerance {
            return false;
        }
        tail_gap.add(mass);
        last = knot;
    }
    true
}
