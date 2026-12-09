//! Effect scores for forward-origin external nuisance predictions.
//!
//! An origin-scoped learner study fits its nuisances at forward origins and hands the
//! held-out predictions here. The effect is the mean orthogonal score; its standard error is
//! the iid standard error of the score (or of the influence function, for the partially linear
//! score). The propensity is clipped by the library's default overlap clip and refused when a
//! clipped value is not interior.
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::error::EstimationError;
use crate::learn_nuisance::{aipw_scores, guarded_propensity};

/// A point estimate and its iid standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ForwardEffect {
    /// Mean score.
    pub point: f64,
    /// Standard error of the mean score.
    pub standard_error: f64,
}

fn same_length(lengths: &[usize]) -> Result<usize, EstimationError> {
    let n = lengths[0];
    if lengths.iter().any(|&len| len != n) {
        return Err(EstimationError::data_msg(
            "forward nuisance predictions and observations must have one value per scored row",
        ));
    }
    if n == 0 {
        return Err(EstimationError::data_msg("the forward plan scored no row"));
    }
    Ok(n)
}

fn effect_of(scores: &[f64]) -> Result<ForwardEffect, EstimationError> {
    let (point, standard_error) = antecedent_stats::mean_and_se(scores).ok_or_else(|| {
        EstimationError::data_msg(
            "the forward plan needs at least two finite scored rows for a standard error",
        )
    })?;
    Ok(ForwardEffect { point, standard_error })
}

/// The AIPW effect of forward-origin predictions: per-row score
/// `(m1 - m0) + t (y - m1) / e - (1 - t) (y - m0) / (1 - e)` with `e` clipped.
///
/// # Errors
///
/// Mismatched lengths, no rows, fewer than two finite scores, or a propensity that stays at 0
/// or 1 after the clip.
#[doc(hidden)]
pub fn forward_aipw_effect(
    treatment: &[f64],
    outcome: &[f64],
    control_mean: &[f64],
    treated_mean: &[f64],
    propensity: &[f64],
) -> Result<ForwardEffect, EstimationError> {
    same_length(&[
        treatment.len(),
        outcome.len(),
        control_mean.len(),
        treated_mean.len(),
        propensity.len(),
    ])?;
    let clipped = guarded_propensity(propensity, Some(crate::overlap::DEFAULT_PROPENSITY_CLIP))?;
    let scores = aipw_scores(treatment, outcome, &clipped, control_mean, treated_mean);
    effect_of(&scores)
}

/// The partially linear (DML) effect of forward-origin predictions: the residual-on-residual
/// slope, with the standard error of its influence function.
///
/// # Errors
///
/// Mismatched lengths, no rows, a treatment residual with no variation, or fewer than two
/// finite influence values.
#[doc(hidden)]
pub fn forward_partially_linear_effect(
    treatment: &[f64],
    outcome: &[f64],
    treatment_hat: &[f64],
    outcome_hat: &[f64],
) -> Result<ForwardEffect, EstimationError> {
    let n = same_length(&[treatment.len(), outcome.len(), treatment_hat.len(), outcome_hat.len()])?;
    let residuals: Vec<(f64, f64)> =
        (0..n).map(|i| (treatment[i] - treatment_hat[i], outcome[i] - outcome_hat[i])).collect();
    let numerator: f64 = residuals.iter().map(|(t, y)| t * y).sum();
    let denominator: f64 = residuals.iter().map(|(t, _)| t * t).sum();
    if denominator == 0.0 || !denominator.is_finite() {
        return Err(EstimationError::data_msg(
            "the partially linear treatment residual has no variation",
        ));
    }
    let point = numerator / denominator;
    let mean_square = denominator / n as f64;
    let influence: Vec<f64> =
        residuals.iter().map(|(t, y)| (t * y - point * t * t) / mean_square).collect();
    let (_, standard_error) = antecedent_stats::mean_and_se(&influence).ok_or_else(|| {
        EstimationError::data_msg(
            "the forward plan needs at least two finite scored rows for a standard error",
        )
    })?;
    Ok(ForwardEffect { point, standard_error })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aipw_effect_is_the_mean_of_the_clipped_scores() {
        let t = [1.0, 0.0, 1.0, 0.0];
        let y = [2.0, 1.0, 3.0, 0.0];
        let m0 = [1.0, 1.0, 1.0, 1.0];
        let m1 = [2.0, 2.0, 2.0, 2.0];
        let e = [0.5, 0.5, 0.5, 0.5];
        let effect = forward_aipw_effect(&t, &y, &m0, &m1, &e).unwrap();
        // Row scores are 1, 1, 3 and 3.
        assert!((effect.point - 2.0).abs() < 1e-12);
        assert!(effect.standard_error > 0.0);
    }

    #[test]
    fn a_boundary_propensity_is_clipped_not_infinite() {
        let effect = forward_aipw_effect(
            &[1.0, 0.0, 1.0],
            &[1.0, 0.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            &[0.0, 1.0, 0.5],
        )
        .unwrap();
        assert!(effect.point.is_finite());
    }

    #[test]
    fn partially_linear_recovers_a_noiseless_slope() {
        let t = [1.0, -1.0, 2.0, -2.0];
        let y = [3.0, -3.0, 6.0, -6.0];
        let effect = forward_partially_linear_effect(&t, &y, &[0.0; 4], &[0.0; 4]).unwrap();
        assert!((effect.point - 3.0).abs() < 1e-12);
        assert!(effect.standard_error.abs() < 1e-12);
    }

    #[test]
    fn a_constant_treatment_residual_is_refused() {
        assert!(
            forward_partially_linear_effect(&[1.0, 1.0], &[1.0, 2.0], &[1.0, 1.0], &[0.0, 0.0])
                .is_err()
        );
    }
}
