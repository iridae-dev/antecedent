//! Descriptive raw-versus-adjusted comparison and declared reporting-scale
//! transforms, against hand-computed values and an independent finite-difference Jacobian,
//! plus the typed refusals and typed-unavailable fields.

#![allow(clippy::float_cmp, reason = "exact comparisons of values built from the same operations")]

use antecedent_core::ExecutionContext;
use antecedent_estimate::{
    Availability, MeanPair, ReportingScale, raw_contrast, transform_mean_pair,
};

#[path = "common/checks.rs"]
mod checks;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0)
}

fn close(actual: f64, expected: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{what}: {actual} vs {expected}"
    );
}

/// Control `[1, 2, 3]` (mean 2, s^2 1), active `[4, 6, 8]` (mean 6, s^2 4).
fn two_arms() -> (Vec<f64>, Vec<f64>) {
    (vec![1.0, 2.0, 3.0, 4.0, 6.0, 8.0], vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
}

/// Active `[1, 1, 0, 1]` (p 0.75), control `[0, 0, 1, 0]` (p 0.25): both s^2 = 0.25, n = 4.
fn binary_arms() -> (Vec<f64>, Vec<f64>) {
    (vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0], vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
}

#[test]
fn the_raw_contrast_matches_the_hand_computation() {
    let (y, t) = two_arms();
    let raw = raw_contrast(&y, &t, &ctx()).unwrap();
    assert_eq!((raw.active.n, raw.control.n), (3, 3));
    close(raw.active.mean, 6.0, "active mean");
    close(raw.control.mean, 2.0, "control mean");
    close(raw.active.m2, 8.0, "active m2");
    close(raw.control.m2, 2.0, "control m2");
    close(raw.difference, 4.0, "raw difference");
    // Welch: sqrt(4/3 + 1/3) = sqrt(5/3).
    close(*raw.se.available().unwrap(), (5.0_f64 / 3.0).sqrt(), "Welch SE");
}

#[test]
fn log_risk_ratio_and_its_delta_method_variance_match_the_hand_computation() {
    // Means (0.4, 0.2), Sigma = [[0.01, 0.002], [0.002, 0.004]].
    // ln(0.4/0.2) = ln 2; gradient (1/0.4, -1/0.2) = (2.5, -5);
    // variance = 6.25 * 0.01 + 2 * (2.5 * -5) * 0.002 + 25 * 0.004 = 0.1125.
    let pair = MeanPair::new(0.4, 0.2, Some([0.01, 0.002, 0.004]));
    let transform = transform_mean_pair(&pair, &[ReportingScale::LogRiskRatio]).unwrap();
    close(transform.contrasts[0].value, 2.0_f64.ln(), "log risk ratio");
    assert_eq!(transform.contrasts[0].gradient, [1.0 / 0.4, -1.0 / 0.2]);
    let Availability::Available(covariance) = &transform.covariance else {
        panic!("the pair carries its joint covariance");
    };
    close(covariance[0], 0.1125, "variance");
    close(transform.se(0).unwrap(), 0.1125_f64.sqrt(), "se");
}

#[test]
fn the_family_covariance_matches_an_independent_finite_difference_jacobian() {
    let (mu1, mu0) = (0.4, 0.2);
    let sigma = [0.01, 0.002, 0.004];
    let pair = MeanPair::new(mu1, mu0, Some(sigma));
    let scales = [
        ReportingScale::MeanDifference,
        ReportingScale::RiskDifference,
        ReportingScale::LogRiskRatio,
        ReportingScale::LogOddsRatio,
    ];
    let transform = transform_mean_pair(&pair, &scales).unwrap();
    // Independent oracle: each transform written directly, differentiated by central
    // differences, and J Sigma J' formed from the numerical Jacobian.
    let functions: [fn(f64, f64) -> f64; 4] = [
        |a, c| a - c,
        |a, c| a - c,
        |a, c| (a / c).ln(),
        |a, c| (a / (1.0 - a)).ln() - (c / (1.0 - c)).ln(),
    ];
    let h = 1e-6;
    let jacobian: Vec<[f64; 2]> = functions
        .iter()
        .map(|f| {
            [
                (f(mu1 + h, mu0) - f(mu1 - h, mu0)) / (2.0 * h),
                (f(mu1, mu0 + h) - f(mu1, mu0 - h)) / (2.0 * h),
            ]
        })
        .collect();
    let Availability::Available(covariance) = &transform.covariance else {
        panic!("the pair carries its joint covariance");
    };
    let k = scales.len();
    for (i, f) in functions.iter().enumerate() {
        assert!((transform.contrasts[i].value - f(mu1, mu0)).abs() < 1e-12, "value {i}");
        for j in 0..k {
            let expected = jacobian[i][0] * jacobian[j][0] * sigma[0]
                + (jacobian[i][0] * jacobian[j][1] + jacobian[i][1] * jacobian[j][0]) * sigma[1]
                + jacobian[i][1] * jacobian[j][1] * sigma[2];
            let actual = covariance[j * k + i];
            assert!(
                (actual - expected).abs() <= 1e-6 * expected.abs().max(1e-3),
                "covariance ({i}, {j}): {actual} vs {expected}"
            );
            assert_eq!(actual, covariance[i * k + j], "covariance is symmetric");
        }
    }
    // The mean and risk differences are the same linear functional of the pair.
    close(covariance[1], covariance[0], "risk difference variance equals mean difference");
}

#[test]
fn raw_arm_means_carry_the_independent_groups_covariance_into_a_transform() {
    // Active p = 0.75, control p = 0.25, each s^2/n = 0.0625 (see `binary_arms`).
    let (y, t) = binary_arms();
    let raw = raw_contrast(&y, &t, &ctx()).unwrap();
    let pair = raw.mean_pair();
    assert_eq!(pair.covariance, Availability::Available([0.0625, 0.0, 0.0625]));
    let transform =
        transform_mean_pair(&pair, &[ReportingScale::LogRiskRatio, ReportingScale::LogOddsRatio])
            .unwrap();
    close(transform.contrasts[0].value, 3.0_f64.ln(), "log risk ratio");
    close(transform.contrasts[1].value, 2.0 * 3.0_f64.ln(), "log odds ratio");
    // Hand: log RR gradient (4/3, -4), variance 16/9 * 1/16 + 16 * 1/16 = 10/9.
    close(transform.se(0).unwrap(), (10.0_f64 / 9.0).sqrt(), "log RR se");
    // Hand: log OR gradient (16/3, -16/3), variance 2 * (256/9) * 1/16 = 32/9.
    close(transform.se(1).unwrap(), (32.0_f64 / 9.0).sqrt(), "log OR se");
}

