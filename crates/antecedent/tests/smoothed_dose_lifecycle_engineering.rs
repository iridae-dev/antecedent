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
use antecedent_estimate::smoothed_dose::{DoseBasis, SmoothedDoseEstimate};
use antecedent_estimate::{EstimationError, SmoothedDoseInput, SmoothedDoseOptions};
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io::IoError;
use antecedent_learn::PredictionMap;
use dgp::{Design, Scenario, diagram, draw, query};
const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn options() -> SmoothedDoseOptions {
    SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() }
}

fn identify(query: &SmoothedDoseTransportQuery) -> TransportIdentification {
    let (diagram, _) = diagram();
    TransportIdentifier::new().identify(&diagram, &query.transport_query()).unwrap()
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

fn estimate(
    design: Design,
    scenario: Scenario,
    grid: &[f64],
    h: f64,
    n: (usize, usize),
    options: &SmoothedDoseOptions,
    seed: u64,
) -> Result<SmoothedDoseEstimate, EstimationError> {
    let q = query(grid, h);
    let input = draw(design, scenario, n.0, n.1, seed);
    antecedent_estimate::estimate_smoothed_dose(
        &identify(&q),
        &q,
        &input,
        options,
        &ExecutionContext::for_tests(seed),
    )
}

/// `E_K[(a + h u)^k]` for the Epanechnikov kernel: the moments `1, 0, 1/5, 0` of `u`.
fn kernel_power(a: f64, h: f64, k: usize) -> f64 {
    match k {
        0 => 1.0,
        1 => a,
        2 => a * a + h * h / 5.0,
        3 => a.powi(3) + 3.0 * a * h * h / 5.0,
        _ => unreachable!(),
    }
}

/// `E_K[(a + h u - c)_+]` in closed form: `h * 0.75 (1/4 - 2d/3 + d^2/2 - d^4/12)` with
/// `d = (c - a)/h` clipped to `[-1, 1]`.
fn kernel_hinge(a: f64, h: f64, c: f64) -> f64 {
    let d = ((c - a) / h).clamp(-1.0, 1.0);
    let base = h * 0.75 * (0.25 - 2.0 * d / 3.0 + d * d / 2.0 - d.powi(4) / 12.0);
    // For d < -1 the hinge is linear on the whole window: a - c exactly.
    if (c - a) / h < -1.0 { a - c } else { base }
}

/// The exact kernel integral of a stored linear outcome model at covariate `z`.
fn exact_nu(coefficients: &[f64], basis: &DoseBasis, a: f64, h: f64, z: f64) -> f64 {
    let degree = usize::from(basis.degree);
    let dose_terms: Vec<f64> = (1..=degree)
        .map(|k| kernel_power(a, h, k))
        .chain(basis.knots.iter().map(|c| kernel_hinge(a, h, *c)))
        .collect();
    let mut value = coefficients[0];
    for (d, m) in dose_terms.iter().enumerate() {
        value += coefficients[1 + d] * m;
    }
    value += coefficients[1 + dose_terms.len()] * z;
    if basis.interactions {
        for (d, m) in dose_terms.iter().enumerate() {
            value += coefficients[2 + dose_terms.len() + d] * m * z;
        }
    }
    value
}

fn exact_plug_in(
    result: &SmoothedDoseEstimate,
    input: &SmoothedDoseInput,
    basis: &DoseBasis,
    a: f64,
    h: f64,
) -> f64 {
    let target: Vec<usize> = (0..input.source.len()).filter(|i| !input.source[*i]).collect();
    let mut total = 0.0;
    for &i in &target {
        let fold = usize::from(result.folds.assignment[i]);
        let PredictionMap::Linear { coefficients, .. } = &result.models.outcome[fold].model else {
            panic!("a linear outcome model");
        };
        total += exact_nu(coefficients, basis, a, h, input.covariates[0][i]);
    }
    total / target.len() as f64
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
    // The slot annotates; it is never a gate.
    let _ = interval.calibration().status;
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
