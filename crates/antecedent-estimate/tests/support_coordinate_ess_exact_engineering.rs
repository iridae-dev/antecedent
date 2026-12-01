//! Engineering tests of the surface `support_coordinate_ess_exact.rs` covers. `support_coordinate_ess_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{DiagnosticScope, SupportReport, SupportStatus};
use antecedent_estimate::dose_grid_functional::dose_support_report;

const LEVELS: [(f64, usize); 5] = [(0.0, 10), (1.0, 5), (2.0, 1), (3.0, 1), (5.0, 8)];
const BANDWIDTH: f64 = 1.0;
const TOLERANCE: f64 = 1e-10;

fn dose() -> Vec<f64> {
    LEVELS.iter().flat_map(|(level, count)| std::iter::repeat_n(*level, *count)).collect()
}

/// Closed-form Kish size at `at`, from the grouped levels.
fn kish_closed_form(at: f64) -> f64 {
    let (mut sum, mut sum_squares) = (0.0, 0.0);
    for (level, count) in LEVELS {
        let q = (-(level - at).powi(2) / (2.0 * BANDWIDTH * BANDWIDTH)).exp();
        sum += count as f64 * q;
        sum_squares += count as f64 * q * q;
    }
    sum * sum / sum_squares
}

fn local_ess(report: &SupportReport) -> Vec<f64> {
    let diagnostic = report
        .diagnostics
        .iter()
        .find(|d| &*d.id == "response.local_ess")
        .expect("local ess diagnostic");
    assert_eq!(diagnostic.scope, DiagnosticScope::PerCoordinate);
    diagnostic.values.to_vec()
}

fn labels(points: &[f64], floor: f64) -> Vec<SupportStatus> {
    dose_support_report(&dose(), points, BANDWIDTH, floor).unwrap().point_status.unwrap().to_vec()
}

#[test]
fn local_ess_is_the_closed_form_kish_size_of_the_gaussian_weights() {
    let pinned = [
        (0.0, 14.647_646_929_243_267),
        (1.0, 15.385_863_459_672_898),
        (5.0, 8.279_976_655_743_262),
    ];
    for (at, reference) in pinned {
        assert!((kish_closed_form(at) - reference).abs() < TOLERANCE, "closed form at {at}");
    }
    let points = [0.0, 5.0, 1.0];
    let report = dose_support_report(&dose(), &points, BANDWIDTH, 10.0).unwrap();
    let ess = local_ess(&report);
    assert_eq!(ess.len(), 3);
    for ((got, at), (_, reference)) in ess.iter().zip(points).zip([pinned[0], pinned[2], pinned[1]])
    {
        assert!((got - reference).abs() < TOLERANCE, "ess at {at}: {got} vs {reference}");
        assert!((got - kish_closed_form(at)).abs() < TOLERANCE, "ess at {at}");
    }
}

#[test]
fn a_floor_at_the_exact_kish_size_flips_exactly_that_dose() {
    for at in [0.0, 1.0, 5.0] {
        let ess = kish_closed_form(at);
        assert_eq!(labels(&[at], ess * (1.0 + 1e-9)), [SupportStatus::WeakOverlap], "above, {at}");
        assert_eq!(labels(&[at], ess * (1.0 - 1e-9)), [SupportStatus::Supported], "below, {at}");
    }
}

#[test]
fn a_dose_outside_the_observed_range_is_outside_whatever_its_weights() {
    // At 5.5 the weights of the eight rows at 5 give a large Kish size, yet the dose is past the
    // observed maximum 5, so its label is the empirical-support failure, not a size label.
    assert!(kish_closed_form(5.5) > 3.0);
    assert_eq!(labels(&[5.5], 3.0), [SupportStatus::OutsideEmpiricalSupport]);
    assert_eq!(labels(&[-0.25], 3.0), [SupportStatus::OutsideEmpiricalSupport]);
}
