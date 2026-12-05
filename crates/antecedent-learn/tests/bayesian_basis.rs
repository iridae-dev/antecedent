//! Numerical and refusal evidence for Bayesian quadratic-basis g-computation.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small deterministic numerical fixture"
)]

use antecedent_core::ExecutionContext;
use antecedent_learn::{
    BasisData, BasisTargetPopulation, BayesianBasisGComputation, BayesianBasisSpec,
};

#[test]
fn basis_all_observed_credible_interval_has_scoped_repeated_sampling_coverage() {
    let mut rng = antecedent_core::CausalRng::from_seed(0x52A9_8D31_7E64_20B1);
    let mut uniform = || rng.next_f64();
    let n = 96;
    let repetitions = 100_usize;
    let mut covered = 0;
    for rep in 0..repetitions {
        let rep_seed = u64::try_from(rep).expect("repetition index fits u64");
        let z: Vec<f64> = (0..n).map(|row| -0.99 + 1.98 * row as f64 / (n - 1) as f64).collect();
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
        let truth = 1.5 + 0.6 * z.iter().sum::<f64>() / n as f64;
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
                BayesianBasisSpec { prior_sd: 10.0, n_draws: 299, seed: rep_seed + 7 },
                &ExecutionContext::for_tests(rep_seed + 9),
            )
            .unwrap();
        let mut draws = fit.ate_draws.to_vec();
        draws.sort_by(f64::total_cmp);
        let lo = draws[14];
        let hi = draws[284];
        covered += usize::from(lo <= truth && truth <= hi);
    }
    let covered = u32::try_from(covered).expect("coverage count fits u32");
    let repetitions = u32::try_from(repetitions).expect("repetition count fits u32");
    let rate = f64::from(covered) / f64::from(repetitions);
    println!("Bayesian basis AllObserved ATE: {covered}/{repetitions} 90% intervals covered");
    assert!((0.78..=0.98).contains(&rate), "90% interval coverage was {rate:.3}");
}

/// Pointwise 90% credible bands of the per-row effect (target 2: the CATE at each observed
/// covariate value) cover the planted conditional effect `1.5 + 0.6 z`. The design is the one
/// of the ATE coverage test above, with nominal level 0.9 and its acceptance band; the rate is
/// pooled over rows and repetitions, so it is a pointwise (not simultaneous) coverage rate.
#[test]
fn basis_all_observed_cate_credible_band_has_scoped_repeated_sampling_coverage() {
    let mut rng = antecedent_core::CausalRng::from_seed(0x52A9_8D31_7E64_20B2);
    let mut uniform = || rng.next_f64();
    let n = 96;
    let repetitions = 100_usize;
    let mut covered = 0_usize;
    for rep in 0..repetitions {
        let rep_seed = u64::try_from(rep).expect("repetition index fits u64");
        let z: Vec<f64> = (0..n).map(|row| -0.99 + 1.98 * row as f64 / (n - 1) as f64).collect();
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
                BayesianBasisSpec { prior_sd: 10.0, n_draws: 299, seed: rep_seed + 7 },
                &ExecutionContext::for_tests(rep_seed + 9),
            )
            .unwrap();
        for row in 0..n {
            let mut draws: Vec<f64> = (0..fit.predictions.draw_count)
                .map(|draw| fit.predictions.draw_target(draw, 2).unwrap()[row])
                .collect();
            draws.sort_by(f64::total_cmp);
            let truth = 1.5 + 0.6 * z[row];
            covered += usize::from(draws[14] <= truth && truth <= draws[284]);
        }
    }
    let rate = covered as f64 / (repetitions * n) as f64;
    println!("Bayesian basis AllObserved CATE: pointwise 90% band coverage {rate:.3}");
    assert!((0.78..=0.98).contains(&rate), "90% pointwise band coverage was {rate:.3}");
}
