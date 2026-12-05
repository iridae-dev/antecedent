//! Repeated-sampling coverage of the Bayesian quadratic-basis g-computation's per-row effect.
//!
//! The ignored design runs through `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small numerical fixture"
)]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_learn::{
    BasisData, BasisTargetPopulation, BayesianBasisGComputation, BayesianBasisSpec,
};
use measurement::{CoverageTally, grid_n, grid_seed, map_replicates, n_sim, quantile_interval};

/// Nominal level of the credible band.
const LEVEL: f64 = 0.90;

/// Pointwise 90% credible bands of the per-row effect (target 2: the CATE at each observed
/// covariate value) cover the planted conditional effect `1.5 + 0.6 z`.
///
/// Design: outcome `0.4 + 1.5 t + 0.7 z + 0.6 t z + 0.3 z^2 + N(0, 1)`, treatment
/// `Bernoulli(0.5)`, `z` an equally spaced grid on `[-0.99, 0.99]` of `grid_n(96)` rows, the
/// weak prior `sd = 10` and 299 posterior draws; the band at a row is the equal-tailed 90%
/// interval of that row's draws. The rows of one replicate share a posterior, so their
/// coverage events are dependent: pooling rows would not give an independent-replicate rate.
/// Each of five probe rows (the first, the last and the grid's quartile points) is therefore
/// its own tally, whose replicates are independent draws, scored at the nominal level 0.90
/// through the harness band (`level ± 3 MCSE`, with MCSE from the replicate count).
#[doc = "antecedent-measurement-group 2620 grid"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn basis_all_observed_cate_credible_band_has_scoped_repeated_sampling_coverage() {
    let n = grid_n(96);
    let probes = [0, (n - 1) / 4, (n - 1) / 2, 3 * (n - 1) / 4, n - 1];
    let z: Vec<f64> = (0..n).map(|row| -0.99 + 1.98 * row as f64 / (n - 1) as f64).collect();
    let replicates = map_replicates(n_sim(), |rep| {
        let mut rng = CausalRng::from_seed(grid_seed(0x52A9_8D31_7E64_20B2 + rep));
        let mut uniform = || rng.next_f64();
        let treatment: Vec<f64> = (0..n).map(|_| f64::from(uniform() < 0.5)).collect();
        let outcome: Vec<f64> = (0..n)
            .map(|row| {
                let u1 = uniform().max(f64::MIN_POSITIVE);
                let u2 = uniform();
                let noise = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                0.4 + 1.5 * treatment[row]
                    + 0.7 * z[row]
                    + 0.6 * treatment[row] * z[row]
                    + 0.3 * z[row] * z[row]
                    + noise
            })
            .collect();
        let fit = BayesianBasisGComputation
            .fit(
                &BasisData {
                    treatment: &treatment,
                    outcome: &outcome,
                    covariates_colmajor: &z,
                    n_covariates: 1,
                    row_ids: None,
                    fold_ids: None,
                },
                BasisTargetPopulation::AllObserved,
                BayesianBasisSpec { prior_sd: 10.0, n_draws: 299, seed: rep + 7 },
                &ExecutionContext::for_tests(rep + 9),
            )
            .unwrap();
        probes.map(|row| {
            let draws: Vec<f64> = (0..fit.predictions.draw_count)
                .map(|draw| fit.predictions.draw_target(draw, 2).unwrap()[row])
                .collect();
            quantile_interval(&draws, LEVEL)
        })
    });
    for (index, row) in probes.into_iter().enumerate() {
        let mut tally = CoverageTally::new(format!("bayesian_basis_cate_band_probe{index}"), LEVEL);
        for intervals in &replicates {
            tally.record(intervals[index], 1.5 + 0.6 * z[row]);
        }
        tally.assert();
    }
}
