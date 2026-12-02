//! Engineering tests of the surface `mechanism_discrepancy_measurement.rs` covers. `mechanism_discrepancy_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::cast_precision_loss, reason = "bounded measurement dimensions")]
#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;
#[path = "common/candidate_calibration.rs"]
mod candidate;
use antecedent_estimate::mechanism_discrepancy::{
    DiscrepancyOptions, MechanismDiscrepancyResult, MechanismMeasurement, ParentSpec,
    PopulationSample, SampleDependence, test_mechanism_discrepancy,
};
const DETECTABILITY_FACTOR: f64 = 1.959_963_984_540_054 + 0.841_621_233_572_914_3;
fn fit(n: usize, seed: u64, intercept: bool, delta: f64) -> Option<MechanismDiscrepancyResult> {
    let mut rng = candidate::Generator::new(seed);
    let x: Vec<_> = (0..n).map(|i| if i % 2 == 0 { -1. } else { 1. }).collect();
    let measurement = MechanismMeasurement {
        node: "y".into(),
        node_unit: "unit".into(),
        parents: vec![ParentSpec { name: "x".into(), unit: "unit".into() }],
        protocol_id: "gaussian-fixed-design-v1".into(),
    };
    let source = PopulationSample {
        label: "source".into(),
        measurement: measurement.clone(),
        outcome: x.iter().map(|v| 1. + v + rng.normal()).collect(),
        parent_values: vec![x.clone()],
        unit_ids: vec![],
    };
    let target = PopulationSample {
        label: "target".into(),
        measurement,
        outcome: x.iter().map(|v| 1. + (1. + delta) * v + 1.5 * rng.normal()).collect(),
        parent_values: vec![x],
        unit_ids: vec![],
    };
    test_mechanism_discrepancy(
        &source,
        &target,
        &DiscrepancyOptions {
            compare_intercept: intercept,
            alpha: 0.05,
            power: 0.8,
            dependence: SampleDependence::Independent,
        },
    )
    .ok()
}

/// Ordinary one-snapshot numerical plumbing; no repeated sampling or error-rate measurement.
#[test]
fn mechanism_one_snapshot_independent_balanced_ols_oracle() {
    let n = 512;
    let seed = 97;
    let delta = 0.5;
    let result = fit(n, seed, true, delta).unwrap();
    let mut rng = candidate::Generator::new(seed);
    let x: Vec<_> = (0..n).map(|i| if i % 2 == 0 { -1. } else { 1. }).collect();
    let source: Vec<_> = x.iter().map(|v| 1. + v + rng.normal()).collect();
    let target: Vec<_> = x.iter().map(|v| 1. + (1. + delta) * v + 1.5 * rng.normal()).collect();
    let plain = |y: &[f64]| {
        let intercept = y.iter().sum::<f64>() / n as f64;
        let slope = y.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>() / n as f64;
        let residual_variance =
            y.iter().zip(&x).map(|(a, b)| (a - intercept - slope * b).powi(2)).sum::<f64>()
                / (n - 2) as f64;
        ([intercept, slope], residual_variance)
    };
    let (s, sv) = plain(&source);
    let (t, tv) = plain(&target);
    let se = ((sv + tv) / n as f64).sqrt();
    for (j, c) in result.coefficients.iter().enumerate() {
        assert!((c.difference - (t[j] - s[j])).abs() < 1e-9);
        assert!((c.standard_error - se).abs() < 1e-9);
        assert!((c.minimal_detectable_difference - DETECTABILITY_FACTOR * se).abs() < 1e-9);
    }
    assert!(!result.non_rejection_certifies_invariance);
}
