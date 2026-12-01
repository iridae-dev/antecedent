//! The named-functional dose-response row against closed-form truth.
//!
//! Oracle (independent of the estimator): the response is the quadratic
//! `m(d) = 1 + 0.5 d + 0.25 d^2`, so `m'(d) = 0.5 + 0.5 d`, written out per grid
//! dose below, and `m(3) - m(1) = 4.75 - 1.75 = 3`. Doses sit on an exact uniform
//! design over `[0, 4]`. A Gaussian-kernel local quadratic reproduces a quadratic
//! exactly when the data carry no noise, so the noise-free design checks the
//! numerical error; an alternating deterministic perturbation of the outcome checks
//! a stated tolerance. No coverage is claimed anywhere.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "exact deterministic design and closed-form truth"
)]

use antecedent_estimate::dose_grid_functional::{
    ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest, IntervalCalibration,
    estimate_dose_grid_functional,
};

const N: usize = 2001;

fn truth_level(d: f64) -> f64 {
    1.0 + 0.5 * d + 0.25 * d * d
}

fn design(noise: f64) -> (Vec<f64>, Vec<f64>) {
    let dose: Vec<f64> = (0..N).map(|i| 4.0 * i as f64 / (N - 1) as f64).collect();
    let outcome = dose
        .iter()
        .enumerate()
        .map(|(i, &d)| truth_level(d) + if i % 2 == 0 { noise } else { -noise })
        .collect();
    (dose, outcome)
}

fn claims(level: bool, derivative: bool) -> ClaimSet {
    ClaimSet { pointwise_level: level, derivative, simultaneous_band: false }
}

fn request<'a>(
    dose: &'a [f64],
    outcome: &'a [f64],
    grid: &'a [f64],
    functional: DoseFunctional,
    claims: ClaimSet,
) -> DoseGridRequest<'a> {
    DoseGridRequest {
        dose,
        outcome,
        grid,
        bandwidth: 0.4,
        bandwidth_range: (0.1, 1.0),
        minimum_local_ess: 50.0,
        functional,
        claims,
        design: DoseDesign::RandomizedDose,
    }
}

const GRID: [f64; 4] = [0.5, 1.0, 2.0, 3.5];

#[test]
fn exact_quadratic_scope_derives_zero_bias_without_claiming_sampling_calibration() {
    use antecedent_estimate::dose_grid_functional::estimate_dose_grid_quadratic_mean;
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/transport/quadratic_dose/expected.json"
    ))
    .unwrap();
    let coefficients = oracle["conditional_mean_coefficients"].as_array().unwrap();
    let b: Vec<f64> = coefficients.iter().map(|value| value.as_f64().unwrap()).collect();
    let (dose, outcome) = design(0.0);
    for bandwidth in [0.2, 0.4, 0.8] {
        for functional in [
            DoseFunctional::Level,
            DoseFunctional::Derivative,
            DoseFunctional::Contrast { from: 1.0, to: 3.0 },
        ] {
            let is_contrast = matches!(functional, DoseFunctional::Contrast { .. });
            let mut req = request(&dose, &outcome, &GRID, functional, claims(true, true));
            req.bandwidth = bandwidth;
            let scoped = estimate_dose_grid_quadratic_mean(&req).unwrap();
            let generic = estimate_dose_grid_functional(&req).unwrap();
            for p in &scoped.levels {
                assert!((p.level - (b[0] + b[1] * p.dose + b[2] * p.dose.powi(2))).abs() < 1e-6);
                assert!(p.interval.smoothing_bias_included);
                assert_eq!(p.interval.calibration, IntervalCalibration::NotMeasured);
            }
            for p in &scoped.derivatives {
                assert!((p.derivative - (b[1] + 2.0 * b[2] * p.dose)).abs() < 1e-5);
                assert!(p.interval.smoothing_bias_included);
            }
            // A requested contrast must be published, not silently skipped.
            assert_eq!(scoped.contrast.is_some(), is_contrast, "bandwidth {bandwidth}");
            if let Some(c) = &scoped.contrast {
                assert!((c.estimate - oracle["contrast"].as_f64().unwrap()).abs() < 1e-6);
                assert!(c.interval.smoothing_bias_included);
            }
            assert!(generic.levels.iter().all(|p| !p.interval.smoothing_bias_included));
            assert!(generic.derivatives.iter().all(|p| !p.interval.smoothing_bias_included));
            assert!(generic.contrast.is_none_or(|c| !c.interval.smoothing_bias_included));
        }
    }
}
