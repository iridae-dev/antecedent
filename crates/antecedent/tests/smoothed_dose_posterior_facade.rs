//! The Bayesian smoothed dose-response transport posterior through the public facade.
//!
//! The data-generating process is the closed-form one of the smoothed-dose lifecycle
//! fixtures: `y = a^2 + z (1 + a / 2) + e` with unit noise, a randomized dose with known
//! density, and a baseline standardization certificate. For the observed target sample the
//! smoothed target is `psi_h(a) = a^2 + h^2 / 5 + mean_T(z) (1 + a / 2)`, derived from the
//! Epanechnikov moments `1/5` and `integral K_h(a - t) t dt = a`; it is computed here from
//! the rows, never from the implementation. The posterior must place that value inside its
//! credible interval at every grid dose under both sampling designs, keep the joint
//! covariance across the grid (checked against the exact Gaussian moments of the declared
//! conjugate model), export an artifact an independent loader recomputes, and refuse every
//! forged or resealed change. The v1 wire retains its uncalibrated status.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "integration test: fixture indices are small"
)]

#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;

use antecedent::analysis::bayesian_posterior_row::{
    POSTERIOR_ROW_UNCERTAINTY, ResidualPriorWire, posterior_row_calibration,
};
use antecedent::{PreparedSmoothedDose, StudyBuilder};
use antecedent_core::ExecutionContext;
use antecedent_estimate::SmoothedDoseOptions;
use antecedent_estimate::smoothed_dose::DoseBasis;
use antecedent_io::smoothed_dose_posterior_artifact::{
    SMOOTHED_DOSE_POSTERIOR_ESTIMATOR, SmoothedDosePosteriorModelWire,
};
use dgp::{Design, Scenario, diagram, draw, query};

const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn model(draws: usize) -> SmoothedDosePosteriorModelWire {
    SmoothedDosePosteriorModelWire {
        basis: DoseBasis::default(),
        intercept_scale: 10.0,
        coefficient_scale: 10.0,
        residual: ResidualPriorWire::KnownVariance(1.0),
        min_local_rows: 50,
        draws,
        seed: 7,
    }
}

fn prepare(design: Design, seed: u64) -> (PreparedSmoothedDose, f64) {
    let input = draw(design, Scenario::Good, 4000, 3000, seed);
    let target: Vec<f64> = input.covariates[0]
        .iter()
        .zip(&input.source)
        .filter_map(|(z, in_trial)| (!*in_trial).then_some(*z))
        .collect();
    let target_mean = target.iter().sum::<f64>() / target.len() as f64;
    let (diagram, names) = diagram();
    let options = SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() };
    let prepared = StudyBuilder::smoothed_dose_transport(
        diagram,
        query(&GRID, H),
        input,
        options,
        names,
        &ExecutionContext::for_tests(seed),
    )
    .unwrap();
    (prepared, target_mean)
}

fn smoothed_truth(a: f64, target_mean: f64) -> f64 {
    a * a + H * H / 5.0 + target_mean * (1.0 + a / 2.0)
}

/// The Rust outcome-posterior publication recovers each independently integrated quadratic truth
/// under both designs. The joint draws preserve the exact conjugate moments and their pointwise
/// intervals agree with Gaussian quantiles.
#[test]
fn posterior_covers_the_closed_form_smoothed_target_under_both_designs() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_outcome_posterior");
    for design in [Design::NestedCohort, Design::IndependentSamples] {
        let (prepared, target_mean) = prepare(design, 11);
        let ctx = ExecutionContext::for_tests(11);
        let posterior = prepared.posterior_with_context(model(20_000), &ctx).unwrap();
        assert_eq!(
            posterior.unit().unwrap().as_str(),
            "design_based.smoothed_dose_outcome_posterior"
        );
        let result = posterior.result();
        assert_eq!(result.estimator, SMOOTHED_DOSE_POSTERIOR_ESTIMATOR);
        assert_eq!(result.uncertainty, POSTERIOR_ROW_UNCERTAINTY);
        assert_eq!(result.calibration, posterior_row_calibration(&result.estimator));
        assert!(!result.supported);
        assert_eq!(result.coordinates, ["psi_h(1)", "psi_h(2)", "psi_h(3)"]);
        assert_eq!(result.vectors["grid"], GRID);
        let exact = result.exact_mean.as_ref().unwrap();
        let covariance = result.exact_covariance.as_ref().unwrap();
        let joint = result.covariance.as_ref().unwrap();
        for g in 0..3 {
            let truth = smoothed_truth(GRID[g], target_mean);
            let sd = covariance[g * 3 + g].sqrt();
            assert!(
                (exact[g] - truth).abs() < 4.0 * sd + 0.02,
                "{design:?} a={}: {} vs {truth} (sd {sd})",
                GRID[g],
                exact[g]
            );
            // The population smoothed curve of the DGP has the same closed form at the
            // declared target mean 0.3.
            assert!((exact[g] - Scenario::Good.truth(GRID[g], H)).abs() < 0.5);
            assert!((result.mean[g] - exact[g]).abs() < 0.01);
            assert!(result.lower[g] < truth && truth < result.upper[g], "{design:?} a={}", GRID[g]);
            assert!((result.lower[g] - (exact[g] - 1.96 * sd)).abs() < 0.02);
            assert!((result.upper[g] - (exact[g] + 1.96 * sd)).abs() < 0.02);
            // The retained draws keep the cross-dose covariance of the exact posterior.
            for h in 0..3 {
                let scale = (covariance[g * 3 + g] * covariance[h * 3 + h]).sqrt();
                assert!(
                    (joint[g * 3 + h] - covariance[g * 3 + h]).abs() < 0.05 * scale,
                    "{design:?} ({g},{h}): {} vs {}",
                    joint[g * 3 + h],
                    covariance[g * 3 + h]
                );
            }
        }
        assert!((joint[1] - joint[3]).abs() < 1e-12);
        if design == Design::IndependentSamples {
            assert_eq!(result.extras["source_rows"].to_bits(), 4000.0_f64.to_bits());
            assert_eq!(result.extras["target_rows"].to_bits(), 3000.0_f64.to_bits());
        }
        assert_eq!(result.extras["bandwidth"].to_bits(), H.to_bits());
    }
}
