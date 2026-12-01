// SPDX-License-Identifier: MIT OR Apache-2.0
//! The time-varying panel likelihood against a dense-covariance reference.
//!
//! The path changes only the mean mechanism; the residuals of every group keep the stationary
//! AR(1) plus shared random-intercept covariance. The reference builds the dense covariance
//! `sigma^2/(1-rho^2) rho^|i-j| + tau^2` of each group's residual vector (clustered: the
//! intercept variance on every within-group pair; serial: the AR(1) decay) and evaluates the
//! Gaussian log-likelihood by Cholesky factorization, which shares nothing with the closed-form
//! precision and rank-one update the product uses.

use super::*;

fn dense_group_log_likelihood(r: &[f64], rho: f64, sigma: f64, tau: f64) -> f64 {
    let n = r.len();
    let covariance: Vec<f64> = (0..n)
        .flat_map(|i| {
            (0..n).map(move |j| {
                tau * tau
                    + sigma * sigma / (1.0 - rho * rho)
                        * rho.powi(i32::try_from(i.abs_diff(j)).unwrap())
            })
        })
        .collect();
    let lower = antecedent_stats::cholesky_spd(&covariance, n).unwrap();
    let inverse = antecedent_kernels::chol_inverse(&lower, n);
    let quadratic: f64 =
        (0..n).map(|i| r[i] * (0..n).map(|j| inverse[i * n + j] * r[j]).sum::<f64>()).sum();
    -0.5 * (n as f64 * std::f64::consts::TAU.ln()
        + antecedent_stats::chol_log_det(&lower, n)
        + quadratic)
}

fn specification() -> TemporalPanelSpec {
    TemporalPanelSpec {
        varying: vec![PanelMeanParameter::Interaction { id: "ab".into() }],
        change_points: vec![8, 12, 16],
        minimum_segment: 4,
        weak_change_gap: 4.0,
        smooth_knots: vec![0, 8, 16, 23],
        smoothing: vec![0.5, 2.0],
        path_prior_sd: 1.0,
    }
}

/// Changed-mechanism objective against the dense covariance of the same residuals.
fn assert_matches_dense(rho: f64, sigma: f64, tau: f64) {
    let (data, baseline, _) = super::super::tests::fixture();
    let mut parameters = baseline.parameters.clone();
    parameters.rho = rho;
    parameters.innovation_sd = sigma;
    parameters.group_sd = tau;
    let spec = specification();
    let choice = TemporalModelChoice::Piecewise { at: 12 };
    let mut values = likelihood::encode(&data, &parameters).unwrap();
    values.push(1.5);
    let compiled = likelihood::CompiledPanel::new(&data).unwrap();
    let actual = objective(&compiled, &spec, &choice, &values);
    let expected: f64 = compiled
        .groups
        .iter()
        .enumerate()
        .map(|(index, group)| {
            let residuals: Vec<f64> = (0..group.outcome.len())
                .map(|time| {
                    let p = parameters_at(&data, &spec, &choice, &values, time).unwrap();
                    group.outcome[time]
                        - likelihood::observed_response(&compiled, &p, group, index, time)
                })
                .collect();
            let decoded =
                likelihood::decode(&data, &values[..likelihood::parameter_count(&data)]).unwrap();
            dense_group_log_likelihood(
                &residuals,
                decoded.rho,
                decoded.innovation_sd,
                decoded.group_sd,
            )
        })
        .sum();
    assert!(
        (actual - expected).abs() <= 1e-9 * expected.abs().max(1.0),
        "rho {rho} sigma {sigma} tau {tau}: product {actual} vs dense {expected}"
    );
    // The change is not vacuous: the no-change objective differs on the same dependence law.
    let mut unchanged = values.clone();
    *unchanged.last_mut().unwrap() = 0.0;
    assert!((objective(&compiled, &spec, &choice, &unchanged) - actual).abs() > 1e-6);
}

#[test]
fn time_varying_dependence_matches_the_dense_covariance() {
    // (case, rho, sigma, tau): strong positive and negative serial correlation with a
    // negligible shared intercept, then a dominant shared group intercept with weak serial
    // correlation.
    let cases = [
        ("serial positive", 0.7, 0.4, 0.02),
        ("serial negative", -0.5, 0.35, 0.02),
        ("clustered dominant", 0.05, 0.3, 0.9),
        ("clustered strong", 0.3, 0.25, 0.6),
    ];
    for (_case, rho, sigma, tau) in cases {
        assert_matches_dense(rho, sigma, tau);
    }
}

/// The per-period parameter table and the reused response buffers change no bit of the
/// objective: it equals the row-by-row evaluation that decodes the mechanism for every row
/// with fresh buffers, for every candidate path shape.
#[test]
fn objective_is_bit_identical_to_the_row_by_row_evaluation() {
    let (data, baseline, _) = super::super::tests::fixture();
    let spec = specification();
    let compiled = likelihood::CompiledPanel::new(&data).unwrap();
    let base = likelihood::encode(&data, &baseline.parameters).unwrap();
    let choices = [
        (TemporalModelChoice::NoChange, vec![]),
        (TemporalModelChoice::Piecewise { at: 12 }, vec![1.5]),
        (TemporalModelChoice::Smooth { penalty: 0.5 }, vec![0.4, -0.7, 1.1]),
    ];
    for (choice, delta) in choices {
        let mut values = base.clone();
        values.extend(delta);
        let decoded =
            likelihood::decode(&data, &values[..likelihood::parameter_count(&data)]).unwrap();
        let residuals: Vec<Vec<f64>> = compiled
            .groups
            .iter()
            .enumerate()
            .map(|(index, group)| {
                (0..group.outcome.len())
                    .map(|time| {
                        let p = parameters_at(&data, &spec, &choice, &values, time).unwrap();
                        group.outcome[time]
                            - likelihood::observed_response(&compiled, &p, group, index, time)
                    })
                    .collect()
            })
            .collect();
        let expected =
            likelihood::marginal(&compiled, &decoded, &residuals, likelihood::Detail::Value)
                .unwrap()
                .log_likelihood;
        let actual = objective(&compiled, &spec, &choice, &values);
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}
