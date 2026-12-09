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
#[doc(hidden)]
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
/// Mismatched lengths, no rows, fewer than two finite scores, a clip outside `(0, 0.5)`, or a
/// propensity that stays at 0 or 1 after the clip.
#[doc(hidden)]
pub fn forward_aipw_effect(
    treatment: &[f64],
    outcome: &[f64],
    control_mean: &[f64],
    treated_mean: &[f64],
    propensity: &[f64],
    clip: Option<f64>,
) -> Result<ForwardEffect, EstimationError> {
    same_length(&[
        treatment.len(),
        outcome.len(),
        control_mean.len(),
        treated_mean.len(),
        propensity.len(),
    ])?;
    let clip = clip.unwrap_or(crate::overlap::DEFAULT_PROPENSITY_CLIP);
    crate::overlap::OverlapPolicy::RequireDiagnostics { clip: Some(clip), trim: None }
        .validate()?;
    let clipped = guarded_propensity(propensity, Some(clip))?;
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

/// One forward origin: the rows observed up to it and the rows it is scored on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[doc(hidden)]
pub struct OriginWindow {
    /// The origin time.
    pub origin: i64,
    /// Rows at or before the origin.
    pub history: Vec<usize>,
    /// Rows the origin predicts.
    pub predict: Vec<usize>,
}

fn rows_where(times: &[i64], keep: impl Fn(i64) -> bool) -> Vec<usize> {
    times.iter().enumerate().filter(|&(_, &time)| keep(time)).map(|(row, _)| row).collect()
}

/// The forward plan of a series: each distinct time is an origin whose history is every row up
/// to it and whose scored rows are those at the next distinct time.
#[doc(hidden)]
#[must_use]
pub fn forward_origin_windows(times: &[i64]) -> Vec<OriginWindow> {
    let mut ordered = times.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    ordered
        .windows(2)
        .filter_map(|pair| {
            let history = rows_where(times, |time| time <= pair[0]);
            let predict = rows_where(times, |time| time == pair[1]);
            (!history.is_empty() && !predict.is_empty()).then(|| OriginWindow {
                origin: pair[0],
                history,
                predict,
            })
        })
        .collect()
}

/// One window per declared origin, each predicting every row strictly after it.
///
/// # Errors
///
/// Origins that are not strictly increasing.
#[doc(hidden)]
pub fn origin_windows_after(
    times: &[i64],
    origins: &[i64],
) -> Result<Vec<OriginWindow>, EstimationError> {
    if origins.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(EstimationError::data_msg("origins must be strictly increasing"));
    }
    Ok(origins
        .iter()
        .map(|&origin| OriginWindow {
            origin,
            history: rows_where(times, |time| time <= origin),
            predict: rows_where(times, |time| time > origin),
        })
        .collect())
}

/// Check one origin fit: history is non-empty and ends at the origin, and the predicted rows
/// are non-empty and strictly after it.
///
/// # Errors
///
/// A violated condition, or a row index outside the series.
#[doc(hidden)]
pub fn check_origin_fit(
    times: &[i64],
    origin: i64,
    history: &[usize],
    predict: &[usize],
) -> Result<(), EstimationError> {
    if history.is_empty() || predict.is_empty() {
        return Err(EstimationError::data_msg("an origin needs history and a row after it"));
    }
    let time_of = |row: usize| {
        times
            .get(row)
            .copied()
            .ok_or_else(|| EstimationError::data_msg("a row is outside the series"))
    };
    for &row in history {
        if time_of(row)? > origin {
            return Err(EstimationError::data_msg("history must end at the origin"));
        }
    }
    for &row in predict {
        if time_of(row)? <= origin {
            return Err(EstimationError::data_msg("predictions are only after the origin"));
        }
    }
    Ok(())
}

/// The history rows of each treatment arm of an origin, or `None` when an arm has no history
/// (the origin then scores no row of an AIPW effect).
#[doc(hidden)]
#[must_use]
#[allow(clippy::float_cmp, reason = "treatment is coded exactly 0 or 1")]
pub fn arm_histories(treatment: &[f64], history: &[usize]) -> Option<(Vec<usize>, Vec<usize>)> {
    let control: Vec<usize> = history.iter().copied().filter(|&r| treatment[r] == 0.0).collect();
    let treated: Vec<usize> = history.iter().copied().filter(|&r| treatment[r] == 1.0).collect();
    (!control.is_empty() && !treated.is_empty()).then_some((control, treated))
}

/// The series frame of a learner study: the integer clock (the `time` column when present,
/// else the row index) and the covariate columns (every column that is not the treatment, the
/// outcome or the clock).
///
/// # Errors
///
/// A missing treatment or outcome column, or a `time` that is not whole numbers.
#[doc(hidden)]
pub fn series_frame(
    names: &[String],
    columns: &[Vec<f64>],
    treatment: &str,
    outcome: &str,
) -> Result<(Vec<i64>, Vec<usize>), EstimationError> {
    if !names.iter().any(|n| n == treatment) || !names.iter().any(|n| n == outcome) {
        return Err(EstimationError::data_msg(
            "treatment and outcome must be columns of the learner study",
        ));
    }
    let rows = columns.first().map_or(0, Vec::len);
    let clock = names.iter().position(|n| n == "time");
    let times = match clock {
        None => (0..i64::try_from(rows).unwrap_or(i64::MAX)).collect(),
        Some(index) => columns[index]
            .iter()
            .map(|&value| {
                #[allow(clippy::cast_possible_truncation, reason = "checked whole just below")]
                let whole = value as i64;
                #[allow(clippy::float_cmp, reason = "whole-number check on a cast round trip")]
                let is_whole = value.is_finite() && value == whole as f64;
                if is_whole {
                    Ok(whole)
                } else {
                    Err(EstimationError::data_msg("time must be whole numbers"))
                }
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    let covariates = names
        .iter()
        .enumerate()
        .filter(|&(i, n)| n != treatment && n != outcome && Some(i) != clock)
        .map(|(i, _)| i)
        .collect();
    Ok((times, covariates))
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
        let effect = forward_aipw_effect(&t, &y, &m0, &m1, &e, None).unwrap();
        // Row scores are 1, 1, 3 and 3.
        assert!((effect.point - 2.0).abs() < 1e-12);
        assert!(effect.standard_error > 0.0);
    }

    #[test]
    fn an_explicit_clip_changes_the_estimate_and_must_lie_inside_zero_to_one_half() {
        let t = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let y = [2.0, 1.0, 3.0, 0.0, 1.0, 2.0];
        let m0 = [1.0; 6];
        let m1 = [2.0; 6];
        let e = [0.02, 0.98, 0.5, 0.5, 0.3, 0.7];
        let default = forward_aipw_effect(&t, &y, &m0, &m1, &e, None).unwrap();
        let clipped = forward_aipw_effect(&t, &y, &m0, &m1, &e, Some(0.2)).unwrap();
        assert!((default.point - clipped.point).abs() > 1e-6, "{default:?} {clipped:?}");
        for bad in [0.0, 0.5, 0.7, -0.1, f64::NAN] {
            assert!(forward_aipw_effect(&t, &y, &m0, &m1, &e, Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_boundary_propensity_is_clipped_not_infinite() {
        let effect = forward_aipw_effect(
            &[1.0, 0.0, 1.0],
            &[1.0, 0.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            &[0.0, 1.0, 0.5],
            None,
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
    fn forward_windows_score_the_next_time_from_the_history() {
        let windows = forward_origin_windows(&[2, 0, 1, 1]);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].origin, 0);
        assert_eq!(windows[0].history, vec![1]);
        assert_eq!(windows[0].predict, vec![2, 3]);
        assert_eq!(windows[1].history, vec![1, 2, 3]);
        assert_eq!(windows[1].predict, vec![0]);
    }

    #[test]
    fn origins_must_increase_and_fits_must_end_at_the_origin() {
        assert!(origin_windows_after(&[0, 1, 2], &[1, 1]).is_err());
        assert!(check_origin_fit(&[0, 1, 2], 1, &[0, 2], &[2]).is_err());
        assert!(check_origin_fit(&[0, 1, 2], 1, &[0, 1], &[2]).is_ok());
    }

    #[test]
    fn a_fractional_clock_is_refused() {
        let names = ["t".to_string(), "y".to_string(), "time".to_string()];
        let cols = [vec![0.0], vec![1.0], vec![0.5]];
        assert!(series_frame(&names, &cols, "t", "y").is_err());
    }

    #[test]
    fn a_constant_treatment_residual_is_refused() {
        assert!(
            forward_partially_linear_effect(&[1.0, 1.0], &[1.0, 2.0], &[1.0, 1.0], &[0.0, 0.0])
                .is_err()
        );
    }
}
