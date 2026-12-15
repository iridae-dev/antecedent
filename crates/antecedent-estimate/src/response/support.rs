//! Support, overlap, and winsorization diagnostics for continuous responses.
//!
//! The support reports published on the scalar-curve and multivariate paths,
//! the outcome heavy-tail ratio for least-squares nuisances, and the
//! pseudo-outcome winsorization sensitivity probe.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    Diagnostic, DiagnosticKind, DiagnosticScope, DiagnosticSeverity, SupportDiagnostic,
    SupportRegion, SupportReport, SupportStatus,
};
use antecedent_stats::{
    LocalQuadraticWorkspace, QuantileRule, gaussian_local_quadratic_influence_prechecked,
    mad_sigma, median_sorted, quantile_sorted,
};

use super::{
    OUTCOME_TAIL_RATIO_BOUND, OUTCOME_TAIL_RATIO_UNSCALED, PSEUDO_OUTCOME_WINSOR_P,
    PSEUDO_OUTCOME_WINSOR_SHIFT_BOUND,
};
use crate::util::range;

fn sort_finite(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

fn mad_scale(values: &[f64]) -> f64 {
    mad_sigma(values).unwrap_or(0.0)
}

pub(super) fn outcome_tail_ratio(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sorted = sort_finite(values);
    let center = median_sorted(&sorted);
    let max_dev = values.iter().map(|v| (v - center).abs()).fold(0.0, f64::max);
    let scale = mad_scale(values);
    if scale <= 0.0 {
        if max_dev <= 0.0 { 0.0 } else { OUTCOME_TAIL_RATIO_UNSCALED }
    } else {
        max_dev / scale
    }
}

fn winsorize(values: &[f64], p: f64) -> Vec<f64> {
    let sorted = sort_finite(values);
    // An empty sample has no tail quantiles to clamp to; leave the values as they are.
    if sorted.is_empty() {
        return values.to_vec();
    }
    let lo = quantile_sorted(&sorted, p, QuantileRule::Interpolated);
    let hi = quantile_sorted(&sorted, 1.0 - p, QuantileRule::Interpolated);
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    values.iter().map(|&v| v.clamp(lo, hi)).collect()
}

/// Outcome tail ratio for least-squares Kennedy / Riesz nuisances.
///
/// Does not change [`SupportStatus`]: overlap can be honest while the outcome
/// is outside the estimator's moment conditions. Matrix-cell support is
/// likewise untouched.
pub(super) fn push_outcome_tail_diagnostic(support: &mut SupportReport, outcome: &[f64]) {
    let ratio = outcome_tail_ratio(outcome);
    support.diagnostics.push(SupportDiagnostic {
        id: Arc::from("response.outcome_tail_ratio"),
        values: Arc::from([ratio, OUTCOME_TAIL_RATIO_BOUND]),
        detail: Arc::from(
            "max |Y - median| / (1.4826 MAD) of the retained outcome, then the warning bound",
        ),
        scope: DiagnosticScope::Global,
    });
    if ratio > OUTCOME_TAIL_RATIO_BOUND {
        support.warnings.push(Diagnostic::new(
            "response.heavy_tailed_outcome",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "outcome tail ratio exceeds the bound the least-squares Kennedy nuisances can be trusted on; extreme rows can dominate the estimate",
        ));
    }
}

/// 1%/99% winsorization of φ, then a second local-quadratic pass.
///
/// The estimate itself is unchanged. A large shift means extreme pseudo-outcome
/// rows, not treatment-kernel overlap, are driving the published curve.
pub(super) fn push_pseudo_outcome_winsor_shift(
    support: &mut SupportReport,
    treatments: &[f64],
    pseudo: &[f64],
    grid: &[f64],
    mean: &[f64],
    bandwidth: f64,
    workspace: &mut LocalQuadraticWorkspace,
) {
    if grid.len() != mean.len() || treatments.len() != pseudo.len() || grid.is_empty() {
        return;
    }
    let clipped = winsorize(pseudo, PSEUDO_OUTCOME_WINSOR_P);
    let mut shifts = Vec::with_capacity(grid.len());
    for (&at, &raw) in grid.iter().zip(mean) {
        match gaussian_local_quadratic_influence_prechecked(
            workspace, treatments, &clipped, at, bandwidth,
        ) {
            Ok(fit) => shifts.push((raw - fit.point.value).abs()),
            Err(_) => return,
        }
    }
    if shifts.iter().any(|v| !v.is_finite()) {
        return;
    }
    let max_shift = shifts.iter().copied().fold(0.0, f64::max);
    support.diagnostics.push(SupportDiagnostic {
        id: Arc::from("response.pseudo_outcome_winsor_shift"),
        values: Arc::from(shifts),
        detail: Arc::from(
            "absolute shift of the fitted level after 1%/99% pseudo-outcome winsorization; one value per grid point",
        ),
        scope: DiagnosticScope::PerCoordinate,
    });
    let fitted_range = mean.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - mean.iter().copied().fold(f64::INFINITY, f64::min);
    let scale = fitted_range.abs().max(1e-12);
    if max_shift / scale > PSEUDO_OUTCOME_WINSOR_SHIFT_BOUND {
        support.warnings.push(Diagnostic::new(
            "response.pseudo_outcome_tail_sensitivity",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "winsorizing the cross-fitted pseudo-outcome at the 1st and 99th percentiles moved the fitted curve; extreme pseudo-outcome rows are driving the estimate",
        ));
    }
}

fn coordinate_label(
    point: f64,
    minimum: f64,
    maximum: f64,
    local_ess: f64,
    minimum_ess: f64,
    clamped: bool,
) -> SupportStatus {
    let range_known = minimum.is_finite() && maximum.is_finite() && minimum <= maximum;
    // NaN compares false with every bound, so an unassessable coordinate must be
    // refused before the inside-range branch.
    if !point.is_finite() || !local_ess.is_finite() {
        return SupportStatus::MissingEvidence;
    }
    if !range_known || point < minimum || point > maximum {
        return SupportStatus::OutsideEmpiricalSupport;
    }
    if local_ess < minimum_ess || clamped {
        SupportStatus::WeakOverlap
    } else {
        SupportStatus::Supported
    }
}

pub(super) fn support_report(
    points: &[f64],
    observed: &[f64],
    ess: &[f64],
    density: Vec<f64>,
    minimum_ess: f64,
    density_floor_rows: usize,
) -> SupportReport {
    let (minimum, maximum) = range(observed);
    // A clamped conditional density is a positivity failure on the nuisance side:
    // it does not move the requested coordinate outside the observed range, but the
    // curve is then driven by an inverse weight the data never supported.
    let clamped = density_floor_rows > 0;
    // One label per requested coordinate. A missing or mis-aligned effective-sample
    // vector is not evidence that every coordinate is supported.
    let point_status: Option<Arc<[SupportStatus]>> =
        (points.len() == ess.len() && !points.is_empty()).then(|| {
            let labels: Vec<SupportStatus> = points
                .iter()
                .zip(ess)
                .map(|(point, local_ess)| {
                    coordinate_label(*point, minimum, maximum, *local_ess, minimum_ess, clamped)
                })
                .collect();
            Arc::from(labels)
        });
    let status = match point_status.as_deref() {
        Some(labels) => labels
            .iter()
            .copied()
            .max_by_key(|label| label.severity())
            .unwrap_or(SupportStatus::MissingEvidence),
        None => SupportStatus::MissingEvidence,
    };
    let outside = point_status
        .as_deref()
        .is_some_and(|labels| labels.contains(&SupportStatus::OutsideEmpiricalSupport));
    let weak = ess.iter().any(|value| value.is_finite() && *value < minimum_ess);
    let mut warnings = Vec::new();
    if outside {
        warnings.push(Diagnostic::new(
            "response.outside_empirical_support",
            DiagnosticKind::Support,
            DiagnosticSeverity::Warning,
            "at least one requested response coordinate is outside observed treatment support",
        ));
    } else if weak {
        warnings.push(Diagnostic::new(
            "response.weak_local_overlap",
            DiagnosticKind::Support,
            DiagnosticSeverity::Warning,
            "at least one requested response coordinate has low local effective sample size",
        ));
    }
    if clamped {
        warnings.push(Diagnostic::new(
            "response.conditional_density_floored",
            DiagnosticKind::Scientific,
            DiagnosticSeverity::Warning,
            "at least one row hit the conditional treatment-density floor; the doubly robust weight for those rows is bounded by the floor, not estimated from data",
        ));
    }
    SupportReport {
        status,
        query_region: SupportRegion {
            minima: Arc::from([points.iter().copied().fold(f64::INFINITY, f64::min)]),
            maxima: Arc::from([points.iter().copied().fold(f64::NEG_INFINITY, f64::max)]),
        },
        diagnostics: vec![
            SupportDiagnostic {
                id: Arc::from("response.local_ess"),
                values: Arc::from(ess.to_vec()),
                detail: Arc::from("Kish effective sample size of Gaussian local weights"),
                scope: DiagnosticScope::PerCoordinate,
            },
            SupportDiagnostic {
                id: Arc::from("response.local_density"),
                values: Arc::from(density),
                detail: Arc::from("Gaussian-kernel marginal treatment-density estimate"),
                scope: DiagnosticScope::PerCoordinate,
            },
            SupportDiagnostic {
                id: Arc::from("response.conditional_density_floor_rows"),
                values: Arc::from([density_floor_rows as f64]),
                detail: Arc::from(
                    "rows whose fitted conditional treatment density hit the positivity floor",
                ),
                scope: DiagnosticScope::Global,
            },
        ],
        warnings,
        point_status,
    }
}

/// Rows beyond this many are subsampled by a fixed stride when taking the reference quantile.
const JOINT_REFERENCE_ROWS: usize = 2000;

/// Distance from `at` to its nearest observed treatment row, and the 95th percentile of the
/// observed rows' leave-one-out nearest-row distances, each treatment scaled by its standard
/// deviation. Non-finite when fewer than two rows are observed.
fn joint_nearest_distance(at: &[f64], treatment_matrix: &[f64], dimensions: usize) -> (f64, f64) {
    let n = treatment_matrix.len() / dimensions.max(1);
    if n < 2 {
        return (f64::INFINITY, f64::NAN);
    }
    let scale: Vec<f64> = (0..dimensions)
        .map(|j| {
            let column = &treatment_matrix[j * n..(j + 1) * n];
            let mean = column.iter().sum::<f64>() / n as f64;
            let sd =
                (column.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
            if sd > 0.0 && sd.is_finite() { sd } else { 1.0 }
        })
        .collect();
    let distance = |row: usize, other: &dyn Fn(usize) -> f64| {
        (0..dimensions)
            .map(|j| ((treatment_matrix[j * n + row] - other(j)) / scale[j]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let nearest = (0..n).map(|row| distance(row, &|j| at[j])).fold(f64::INFINITY, f64::min);
    let stride = n.div_ceil(JOINT_REFERENCE_ROWS);
    let mut own: Vec<f64> = (0..n)
        .step_by(stride)
        .map(|row| {
            (0..n)
                .filter(|&other| other != row)
                .map(|other| distance(row, &|j| treatment_matrix[j * n + other]))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    own.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "0.95 times the last index is a valid index"
    )]
    let index = (0.95 * (own.len() - 1) as f64).ceil() as usize;
    (nearest, own[index.min(own.len() - 1)])
}

pub(super) fn multivariate_support(
    at: &[f64],
    treatment_matrix: &[f64],
    dimensions: usize,
    value_len: usize,
) -> SupportReport {
    let n = treatment_matrix.len() / dimensions;
    let mut minima = Vec::with_capacity(dimensions);
    let mut maxima = Vec::with_capacity(dimensions);
    let mut outside = false;
    for (j, &point) in at.iter().enumerate() {
        let (lo, hi) = range(&treatment_matrix[j * n..(j + 1) * n]);
        minima.push(lo);
        maxima.push(hi);
        outside |= point < lo || point > hi;
    }
    let (nearest, reference) = joint_nearest_distance(at, treatment_matrix, dimensions);
    let status = if outside {
        SupportStatus::OutsideEmpiricalSupport
    } else if nearest <= reference {
        SupportStatus::Supported
    } else {
        SupportStatus::Extrapolative
    };
    SupportReport {
        status,
        query_region: SupportRegion {
            minima: Arc::from(at.to_vec()),
            maxima: Arc::from(at.to_vec()),
        },
        diagnostics: vec![
            SupportDiagnostic {
                id: Arc::from("response.marginal_observed_bounds"),
                values: Arc::from(minima.into_iter().chain(maxima).collect::<Vec<_>>()),
                detail: Arc::from("per-treatment minima followed by maxima"),
                scope: DiagnosticScope::Global,
            },
            SupportDiagnostic {
                id: Arc::from("response.joint_nearest_row_distance"),
                values: Arc::from([nearest, reference]),
                detail: Arc::from(
                    "declared diagnostic, criterion `nearest_row_leave_one_out_p95`: distance \
                     from the evaluation point to its nearest observed treatment row (first \
                     value), then the threshold, the 95th percentile of the rows' own \
                     leave-one-out nearest-row distances (second value), both in \
                     standard-deviation units of each treatment; the point is reported \
                     Supported when the first does not exceed the second and lies within the \
                     marginal ranges, otherwise Extrapolative. This is a screening criterion, \
                     not a guarantee that the response is identified or well estimated there",
                ),
                scope: DiagnosticScope::Global,
            },
        ],
        // One joint query point answers the whole vector-valued derivative, so
        // every component of the value shares that point's label; the summary
        // `status` is therefore their worst value by construction.
        point_status: (value_len > 0).then(|| Arc::from(vec![status; value_len])),
        warnings: {
            let mut warnings = vec![Diagnostic::new(
                "response.plugin_jacobian_model_dependent",
                DiagnosticKind::Scientific,
                DiagnosticSeverity::Warning,
                "multivariate derivative uses an additive GAM plug-in; support is the marginal ranges and the nearest-row joint distance",
            )];
            warnings.push(Diagnostic::new(
                "response.joint_support_criterion",
                DiagnosticKind::Support,
                DiagnosticSeverity::Info,
                if status == SupportStatus::Supported {
                    format!(
                        "within observed joint support by this criterion (nearest_row_leave_one_out_p95: nearest-row distance {nearest:.4} <= threshold {reference:.4}); a declared diagnostic, not a support guarantee"
                    )
                } else {
                    format!(
                        "not within observed joint support by this criterion (nearest_row_leave_one_out_p95: nearest-row distance {nearest:.4}, threshold {reference:.4}, marginal ranges {}); a declared diagnostic, not a support guarantee",
                        if outside { "exceeded" } else { "respected" }
                    )
                },
            ));
            if outside {
                // The cubic B-spline basis is clamped at its boundary knots, so the
                // fitted surface is constant outside the fitted range and its plug-in
                // derivative is identically zero there. That zero is a property of the
                // basis, not evidence of a flat response, and must not be read as one.
                warnings.push(Diagnostic::new(
                    "response.clamped_basis_derivative",
                    DiagnosticKind::Scientific,
                    DiagnosticSeverity::Warning,
                    "at least one coordinate is outside the fitted range, where the clamped spline basis makes the plug-in derivative exactly zero by construction",
                ));
            }
            warnings
        },
    }
}

#[test]
fn site_support_report_summary_is_the_worst_point_label() {
    let observed = [0.0, 1.0, 2.0, 3.0];
    let points = [0.5, 1.5, 4.0];
    let worst = |report: &SupportReport| {
        report.point_status.as_deref().unwrap().iter().copied().max_by_key(|s| s.severity())
    };
    // Outside the observed range is outside support, and the summary is the worst label.
    let outside = support_report(&points, &observed, &[50.0, 50.0, 50.0], vec![1.0; 4], 10.0, 0);
    assert_eq!(
        outside.point_status.as_deref(),
        Some(
            &[
                SupportStatus::Supported,
                SupportStatus::Supported,
                SupportStatus::OutsideEmpiricalSupport
            ][..]
        )
    );
    assert_eq!(Some(outside.status), worst(&outside));
    // Low local ESS is weak overlap; a floored density weakens every coordinate.
    let weak = support_report(&points[..2], &observed, &[50.0, 2.0], vec![1.0; 4], 10.0, 0);
    assert_eq!(weak.status, SupportStatus::WeakOverlap);
    assert_eq!(Some(weak.status), worst(&weak));
    let floored = support_report(&points[..2], &observed, &[50.0, 50.0], vec![1.0; 4], 10.0, 1);
    assert!(
        floored.point_status.as_deref().unwrap().iter().all(|s| *s == SupportStatus::WeakOverlap)
    );
    assert_eq!(floored.status, SupportStatus::WeakOverlap);
    // Supported only when every coordinate is inside with enough local mass.
    let inside = support_report(&points[..2], &observed, &[50.0, 50.0], vec![1.0; 4], 10.0, 0);
    assert_eq!(inside.status, SupportStatus::Supported);
    // The comparison is strict and scale-free: a common positive factor keeps the label,
    // and an effective sample that crosses the supplied threshold changes it.
    let on_threshold = support_report(&[1.0], &observed, &[10.0], vec![1.0], 10.0, 0);
    assert_eq!(on_threshold.status, SupportStatus::Supported);
    let scaled = support_report(&[1.0], &observed, &[30.0], vec![1.0], 30.0, 0);
    assert_eq!(scaled.status, on_threshold.status);
    let crossed = support_report(&[1.0], &observed, &[10.0], vec![1.0], 30.0, 0);
    assert_eq!(crossed.status, SupportStatus::WeakOverlap);
    // Endpoints of the observed range stay supported. A non-finite coordinate, an empty
    // request, and an effective-sample vector that does not match the points do not.
    let endpoints = support_report(&[0.0, 3.0], &observed, &[20.0, 20.0], vec![1.0, 1.0], 10.0, 0);
    assert_eq!(endpoints.status, SupportStatus::Supported);
    let non_finite = support_report(&[f64::NAN], &observed, &[50.0], vec![1.0], 10.0, 0);
    assert_eq!(non_finite.status, SupportStatus::MissingEvidence);
    let non_finite_ess = support_report(&[1.0], &observed, &[f64::NAN], vec![1.0], 10.0, 0);
    assert_eq!(non_finite_ess.status, SupportStatus::MissingEvidence);
    assert_eq!(
        support_report(&[], &observed, &[], Vec::new(), 10.0, 0).status,
        SupportStatus::MissingEvidence
    );
    assert_eq!(
        support_report(&[1.0], &observed, &[50.0, 50.0], vec![1.0], 10.0, 0).status,
        SupportStatus::MissingEvidence
    );
}

#[cfg(test)]
mod point_status_tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table-driven case list or fixture-heavy check")]
    fn support_report_labels_each_point_and_summarizes_to_the_worst_label() {
        // A site report labels each point and the summary is the worst point label.
        {
            let observed = [0.0, 1.0, 2.0, 3.0];
            let points = [0.5, 1.5, 4.0];
            let worst = |report: &SupportReport| {
                report.point_status.as_deref().unwrap().iter().copied().max_by_key(|s| s.severity())
            };
            // Outside the observed range is outside support, and the summary is the worst label.
            let outside =
                support_report(&points, &observed, &[50.0, 50.0, 50.0], vec![1.0; 4], 10.0, 0);
            assert_eq!(
                outside.point_status.as_deref(),
                Some(
                    &[
                        SupportStatus::Supported,
                        SupportStatus::Supported,
                        SupportStatus::OutsideEmpiricalSupport
                    ][..]
                )
            );
            assert_eq!(Some(outside.status), worst(&outside));
            // Low local ESS is weak overlap; a floored density weakens every coordinate.
            let weak = support_report(&points[..2], &observed, &[50.0, 2.0], vec![1.0; 4], 10.0, 0);
            assert_eq!(weak.status, SupportStatus::WeakOverlap);
            assert_eq!(Some(weak.status), worst(&weak));
            let floored =
                support_report(&points[..2], &observed, &[50.0, 50.0], vec![1.0; 4], 10.0, 1);
            assert!(
                floored
                    .point_status
                    .as_deref()
                    .unwrap()
                    .iter()
                    .all(|s| *s == SupportStatus::WeakOverlap)
            );
            assert_eq!(floored.status, SupportStatus::WeakOverlap);
            // Supported only when every coordinate is inside with enough local mass.
            let inside =
                support_report(&points[..2], &observed, &[50.0, 50.0], vec![1.0; 4], 10.0, 0);
            assert_eq!(inside.status, SupportStatus::Supported);
        }
        // A static curve labels each coordinate and summarizes to the worst.
        {
            let observed = [0.0, 1.0, 2.0, 3.0];
            let report = support_report(
                &[1.0, 2.0, 9.0],
                &observed,
                &[50.0, 2.0, 50.0],
                vec![0.1; 3],
                10.0,
                0,
            );
            assert_eq!(
                report.point_status.as_deref(),
                Some(
                    &[
                        SupportStatus::Supported,
                        SupportStatus::WeakOverlap,
                        SupportStatus::OutsideEmpiricalSupport
                    ][..]
                )
            );
            let worst = report.point_status.as_ref().unwrap().iter().max_by_key(|s| s.severity());
            assert_eq!(worst.copied(), Some(report.status));
            // Only per-coordinate diagnostics align with the grid; a row count of
            // floored densities is global and must not read as local support.
            for diagnostic in &report.diagnostics {
                match diagnostic.scope {
                    DiagnosticScope::PerCoordinate => {
                        assert_eq!(diagnostic.values.len(), 3, "{}", diagnostic.id);
                    }
                    DiagnosticScope::Global => {
                        assert_eq!(&*diagnostic.id, "response.conditional_density_floor_rows");
                    }
                    DiagnosticScope::Inapplicable => panic!("{}", diagnostic.id),
                }
            }
            let floored = support_report(&[1.0], &observed, &[50.0], vec![0.1], 10.0, 3);
            assert_eq!(floored.point_status.as_deref(), Some(&[SupportStatus::WeakOverlap][..]));
            assert_eq!(floored.status, SupportStatus::WeakOverlap);
        }
        // Three doses exclude only the middle and keep local ESS aligned.
        {
            let observed = [0.0, 1.0, 2.0, 3.0];
            let doses = [0.5, 1.5, 2.5];
            let report =
                support_report(&doses, &observed, &[40.0, 0.0, 35.0], vec![0.1; 3], 10.0, 0);
            assert_eq!(
                report.point_status.as_deref(),
                Some(
                    &[
                        SupportStatus::Supported,
                        SupportStatus::WeakOverlap,
                        SupportStatus::Supported
                    ][..]
                )
            );
            assert_eq!(report.status, SupportStatus::WeakOverlap);
            let (ess, scope) = local_ess_values(&report);
            assert_eq!(scope, DiagnosticScope::PerCoordinate);
            assert_eq!(ess.len(), 3);
            for (got, want) in ess.iter().zip([40.0, 0.0, 35.0]) {
                assert!((got - want).abs() < 1e-12, "{got} vs {want}");
            }

            // Relabeling: reversing the dose order reverses labels and ESS together.
            let reversed = [2.5, 1.5, 0.5];
            let flipped =
                support_report(&reversed, &observed, &[35.0, 0.0, 40.0], vec![0.1; 3], 10.0, 0);
            assert_eq!(
                flipped.point_status.as_deref(),
                Some(
                    &[
                        SupportStatus::Supported,
                        SupportStatus::WeakOverlap,
                        SupportStatus::Supported
                    ][..]
                )
            );
            let (flipped_ess, _) = local_ess_values(&flipped);
            for (got, want) in flipped_ess.iter().zip([35.0, 0.0, 40.0]) {
                assert!((got - want).abs() < 1e-12, "{got} vs {want}");
            }

            // Moving the weak dose to the front moves its label with it.
            let front = support_report(
                &[1.5, 0.5, 2.5],
                &observed,
                &[0.0, 40.0, 35.0],
                vec![0.1; 3],
                10.0,
                0,
            );
            assert_eq!(
                front.point_status.as_deref(),
                Some(
                    &[
                        SupportStatus::WeakOverlap,
                        SupportStatus::Supported,
                        SupportStatus::Supported
                    ][..]
                )
            );
        }
        // Zero overlap is a support label and never missing evidence.
        {
            let observed = [0.0, 1.0, 2.0, 3.0];
            // Zero local ESS and an out-of-range dose are both supplied-evidence
            // failures; neither may be relabeled as a missing evidence factor.
            let report = support_report(
                &[0.5, 1.5, 9.0],
                &observed,
                &[40.0, 0.0, 35.0],
                vec![0.1; 3],
                10.0,
                0,
            );
            let labels = report.point_status.as_deref().expect("point status");
            assert!(labels.iter().all(|s| *s != SupportStatus::MissingEvidence));
            assert_eq!(labels[1], SupportStatus::WeakOverlap);
            assert_eq!(labels[2], SupportStatus::OutsideEmpiricalSupport);
            assert_ne!(report.status, SupportStatus::MissingEvidence);

            // Missing evidence is a distinct label, spelling and severity: the weakest summary.
            let missing = SupportStatus::MissingEvidence;
            assert_eq!(missing.as_str(), "missing_evidence");
            assert_eq!(missing.severity(), 4);
            for other in [
                SupportStatus::Supported,
                SupportStatus::WeakOverlap,
                SupportStatus::Extrapolative,
                SupportStatus::OutsideEmpiricalSupport,
            ] {
                assert_ne!(missing, other);
                assert!(missing.severity() > other.severity());
            }
            assert_eq!(SupportStatus::OutsideEmpiricalSupport.severity(), 3);
            assert_eq!(SupportStatus::WeakOverlap.severity(), 1);
        }
    }

    #[test]
    fn joint_derivative_labels_every_value_component_with_the_joint_status() {
        // Two treatments, four rows each (column-major).
        let matrix = [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0];
        let inside = multivariate_support(&[1.0, 1.0], &matrix, 2, 4);
        assert_eq!(inside.status, SupportStatus::Supported);
        assert_eq!(inside.point_status.as_deref().map(<[_]>::len), Some(4));
        assert!(inside.point_status.as_deref().unwrap().iter().all(|s| *s == inside.status));
        let outside = multivariate_support(&[1.0, 9.0], &matrix, 2, 1);
        assert_eq!(outside.status, SupportStatus::OutsideEmpiricalSupport);
        assert_eq!(
            outside.point_status.as_deref(),
            Some(&[SupportStatus::OutsideEmpiricalSupport][..])
        );
        assert!(multivariate_support(&[1.0, 1.0], &matrix, 2, 0).point_status.is_none());
    }

    #[test]
    fn joint_support_separates_an_interior_point_from_a_gap_and_declares_its_criterion() {
        // Rows lie on two short stretches of the diagonal, (0..1, 0..1) and (2.5..3.5, 2.5..3.5):
        // each coordinate spans 0 to 3.5, but the off-diagonal corners hold no rows.
        let stretch: Vec<f64> = (0..=10)
            .map(|i| f64::from(i) / 10.0)
            .chain((0..=10).map(|i| 2.5 + f64::from(i) / 10.0))
            .collect();
        let matrix: Vec<f64> = stretch.iter().chain(stretch.iter()).copied().collect();
        let interior = multivariate_support(&[0.5, 0.5], &matrix, 2, 1);
        assert_eq!(interior.status, SupportStatus::Supported, "{:?}", interior.diagnostics);
        let corner = multivariate_support(&[0.0, 3.5], &matrix, 2, 1);
        assert_eq!(corner.status, SupportStatus::Extrapolative, "{:?}", corner.diagnostics);
        let outside = multivariate_support(&[0.5, 9.0], &matrix, 2, 1);
        assert_eq!(outside.status, SupportStatus::OutsideEmpiricalSupport);

        // The verdict is a declared diagnostic: a criterion warning carries the nearest-row
        // distance and the threshold it was compared with.
        let note = |report: &SupportReport| {
            report
                .warnings
                .iter()
                .find(|w| w.code.as_ref() == "response.joint_support_criterion")
                .map(|w| w.message.to_string())
                .expect("the criterion warning")
        };
        for report in [&interior, &corner] {
            let diagnostic = report
                .diagnostics
                .iter()
                .find(|d| d.id.as_ref() == "response.joint_nearest_row_distance")
                .unwrap();
            assert!(diagnostic.detail.contains("nearest_row_leave_one_out_p95"));
            let [distance, threshold] = diagnostic.values[..] else { panic!("two values") };
            assert_eq!(distance <= threshold, report.status == SupportStatus::Supported);
            assert!(note(report).contains(&format!("{distance:.4}")));
            assert!(note(report).contains(&format!("{threshold:.4}")));
        }
    }

    fn local_ess_values(report: &SupportReport) -> (Vec<f64>, DiagnosticScope) {
        let diagnostic = report
            .diagnostics
            .iter()
            .find(|d| &*d.id == "response.local_ess")
            .expect("local ESS diagnostic");
        (diagnostic.values.to_vec(), diagnostic.scope)
    }

    #[test]
    fn three_doses_exclude_only_the_middle_and_keep_local_ess_aligned() {
        let observed = [0.0, 1.0, 2.0, 3.0];
        let doses = [0.5, 1.5, 2.5];
        let report = support_report(&doses, &observed, &[40.0, 0.0, 35.0], vec![0.1; 3], 10.0, 0);
        assert_eq!(
            report.point_status.as_deref(),
            Some(
                &[SupportStatus::Supported, SupportStatus::WeakOverlap, SupportStatus::Supported][..]
            )
        );
        assert_eq!(report.status, SupportStatus::WeakOverlap);
        let (ess, scope) = local_ess_values(&report);
        assert_eq!(scope, DiagnosticScope::PerCoordinate);
        assert_eq!(ess.len(), 3);
        for (got, want) in ess.iter().zip([40.0, 0.0, 35.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }

        // Relabeling: reversing the dose order reverses labels and ESS together.
        let reversed = [2.5, 1.5, 0.5];
        let flipped =
            support_report(&reversed, &observed, &[35.0, 0.0, 40.0], vec![0.1; 3], 10.0, 0);
        assert_eq!(
            flipped.point_status.as_deref(),
            Some(
                &[SupportStatus::Supported, SupportStatus::WeakOverlap, SupportStatus::Supported][..]
            )
        );
        let (flipped_ess, _) = local_ess_values(&flipped);
        for (got, want) in flipped_ess.iter().zip([35.0, 0.0, 40.0]) {
            assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        }

        // Moving the weak dose to the front moves its label with it.
        let front =
            support_report(&[1.5, 0.5, 2.5], &observed, &[0.0, 40.0, 35.0], vec![0.1; 3], 10.0, 0);
        assert_eq!(
            front.point_status.as_deref(),
            Some(
                &[SupportStatus::WeakOverlap, SupportStatus::Supported, SupportStatus::Supported][..]
            )
        );
    }
}
