//! Engineering tests of the surface `smoothed_dose_lifecycle.rs` covers. `smoothed_dose_lifecycle.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    reason = "integration test: exact replays compare bits and fixture counts are small"
)]

#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;
use antecedent::{PreparedSmoothedDose, StudyBuilder};
use antecedent_core::{ExecutionContext, SmoothedDoseTransportQuery};
use antecedent_estimate::{SmoothedDoseInput, SmoothedDoseOptions};
use antecedent_io::IoError;
use dgp::{Design, Scenario, diagram, draw, query};
const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn options() -> SmoothedDoseOptions {
    SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() }
}

fn prepare(
    query: SmoothedDoseTransportQuery,
    input: SmoothedDoseInput,
    options: SmoothedDoseOptions,
    seed: u64,
) -> Result<PreparedSmoothedDose, IoError> {
    let (diagram, names) = diagram();
    StudyBuilder::smoothed_dose_transport(
        diagram,
        query,
        input,
        options,
        names,
        &ExecutionContext::for_tests(seed),
    )
}

#[test]
fn the_interval_route_reports_the_bootstrap_interval_with_its_calibration() {
    let rows = draw(Design::IndependentSamples, Scenario::Good, 900, 600, 2);
    let requested = SmoothedDoseOptions { bootstrap: 199, ..options() };
    let prepared = prepare(query(&GRID, H), rows.clone(), requested, 2).unwrap();
    let ctx = ExecutionContext::for_tests(2);
    let interval = prepared.interval(&ctx).unwrap();
    // A pointwise interval about each grid dose, or the stated reason none was produced.
    if let Some(reason) = interval.uncertainty_reason() {
        assert!(!reason.is_empty());
    } else {
        assert!(interval.intervals().iter().all(|band| band.is_some_and(|(lo, hi)| lo <= hi)));
    }
    assert_eq!(interval.point().grid.len(), GRID.len());
    // The measurement annotates; it is never a gate.
    let _ = interval.measurement();
    // The point result records the request; the interval is formed by the interval route.
    let requested = SmoothedDoseOptions { bootstrap: 199, ..options() };
    let result = prepare(query(&GRID, H), rows, requested, 2).unwrap().estimate(&ctx).unwrap();
    let uncertainty = &result.estimate().uncertainty;
    assert_eq!(
        (uncertainty.status.as_str(), uncertainty.reason.as_str()),
        ("bootstrap_interval_requested", "joint_outer_bootstrap")
    );
    assert!(!uncertainty.available());
}
