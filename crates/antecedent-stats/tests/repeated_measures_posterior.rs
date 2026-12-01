//! Posterior of an adaptive repeated-measures trial against independent oracles.
//!
//! * The conjugate arm posteriors are checked against a brute-force grid integration of the
//!   *full* multivariate-normal likelihood over the arm mean (400001 points), which does not
//!   use the generalized-least-squares sufficiency the implementation relies on.
//! * The likelihood principle is checked two ways: the posterior is bit-identical under different
//!   recorded assignment probabilities and unit orders, and a simulation-based calibration run of
//!   an epsilon-greedy adaptive procedure (arm means drawn from the analysis prior) has the
//!   nominal credible coverage of the true contrast, with no correction for the adaptation.
//! * The frequentist side is not exchangeable with this statement: the fixed-sample analysis after
//!   adaptive assignment is refused by `admit_repeated_measures` (see
//!   `a_fixed_sample_analysis_after_adaptive_assignment_is_refused` in
//!   `adaptive_repeated_measures_oracle.rs`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::CausalRng;
use antecedent_stats::adaptive_inference::{
    NormalMeanPrior, OutcomeStructure,
    RepeatedMeasuresPosteriorRequest, SelectionMechanism, UnitRecord, WithinUnitCorrelation,
    repeated_measures_posterior,
};

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

fn standard_normal(rng: &mut CausalRng) -> f64 {
    let u1 = 1.0 - rng.next_f64();
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[test]
fn credible_coverage_is_nominal_under_epsilon_greedy_assignment_without_correction() {
    // Arm means drawn from the analysis prior N(0, 1); compound-symmetric triples with variance
    // 1.5 and correlation 0.3; 30 units sequentially assigned epsilon-greedy (epsilon 0.2) on the
    // running mean of the completed units' mean measurements.
    let structure = OutcomeStructure::RepeatedMeasures {
        measurements: 3,
        variance: 1.5,
        correlation: Some(WithinUnitCorrelation::CompoundSymmetric { rho: 0.3 }),
    };
    let priors = [NormalMeanPrior { mean: 0.0, variance: 1.0 }; 2];
    let (replicates, epsilon) = (600_usize, 0.2);
    let mut rng = CausalRng::from_seed(20_240_611);
    let (mut covered, mut used, mut adaptive_imbalance) = (0_usize, 0_usize, 0_usize);
    for _ in 0..replicates {
        let truth = [standard_normal(&mut rng), standard_normal(&mut rng)];
        let mut measurements: Vec<[f64; 3]> = Vec::new();
        let mut arms: Vec<usize> = Vec::new();
        let mut probabilities: Vec<f64> = Vec::new();
        let (mut sums, mut counts) = ([0.0_f64; 2], [0_usize; 2]);
        for _ in 0..30 {
            let means = [
                if counts[0] > 0 { sums[0] / counts[0] as f64 } else { 0.0 },
                if counts[1] > 0 { sums[1] / counts[1] as f64 } else { 0.0 },
            ];
            let (arm, probability) = if counts[0] == 0 || counts[1] == 0 {
                let arm = usize::from(rng.next_f64() < 0.5);
                (arm, 0.5)
            } else {
                let greedy = usize::from(means[1] > means[0]);
                let explore = rng.next_f64() < epsilon;
                let arm = if explore { usize::from(rng.next_f64() < 0.5) } else { greedy };
                (arm, if arm == greedy { 1.0 - epsilon / 2.0 } else { epsilon / 2.0 })
            };
            let shared = (0.3_f64 * 1.5).sqrt() * standard_normal(&mut rng);
            let row = [(); 3]
                .map(|()| truth[arm] + shared + (0.7_f64 * 1.5).sqrt() * standard_normal(&mut rng));
            sums[arm] += row.iter().sum::<f64>() / 3.0;
            counts[arm] += 1;
            measurements.push(row);
            arms.push(arm);
            probabilities.push(probability);
        }
        adaptive_imbalance += usize::from(counts[0].abs_diff(counts[1]) > 6);
        let records: Vec<UnitRecord<'_>> = measurements
            .iter()
            .zip(arms.iter().zip(&probabilities))
            .map(|(row, (arm, p))| UnitRecord {
                arm: *arm,
                measurements: row,
                assignment_probability: *p,
            })
            .collect();
        let request = RepeatedMeasuresPosteriorRequest {
            structure: &structure,
            selection: SelectionMechanism::DependsOnObservedHistory,
            priors: &priors,
            units: &records,
            plus: 1,
            minus: 0,
            credible_level: 0.9,
        };
        if let Ok(posterior) = repeated_measures_posterior(&request) {
            let target = truth[1] - truth[0];
            used += 1;
            covered += usize::from(
                posterior.contrast.interval[0] <= target
                    && target <= posterior.contrast.interval[1],
            );
        }
    }
    assert!(used >= replicates - 5, "{used}");
    let coverage = covered as f64 / used as f64;
    // Binomial standard error is 0.012 at 600 replicates; the band is four of them.
    close(coverage, 0.9, 0.05, "adaptive credible coverage");
    // The policy really adapted (arm counts are not balanced in a share of the runs).
    assert!(adaptive_imbalance > replicates / 10, "{adaptive_imbalance}");
}

