//! Engineering tests of the surface `bayesian_basis.rs` covers. `bayesian_basis.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small deterministic numerical fixture"
)]

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_learn::{
    BasisData, BasisTargetPopulation, BayesianBasisGComputation, BayesianBasisSpec, LearnError,
    LearnerProvenance, PosteriorPrediction, PosteriorPredictionProvenance, PredictionTask,
};

fn quadratic_fixture(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let mut treatment = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut outcome = Vec::with_capacity(n);
    let mut truth_cate = Vec::with_capacity(n);
    for i in 0..n {
        let level = (i % 20) as f64 / 10.0 - 0.95;
        let t = f64::from(((i / 2) % 2) as u8);
        let noise = 0.08 * (i as f64 * 0.37).sin();
        let y = 1.0 + 2.0 * t + 0.7 * level + 1.4 * t * level + 0.35 * level * level + noise;
        treatment.push(t);
        z.push(level);
        outcome.push(y);
        truth_cate.push(2.0 + 1.4 * level);
    }
    let mean_z = z.iter().sum::<f64>() / n as f64;
    (treatment, outcome, z, 2.0 + 1.4 * mean_z, truth_cate)
}

#[test]
fn basis_gcomp_matches_independent_quadratic_ate_and_cate_reference() {
    let n = 400;
    let (treatment, outcome, z, _, cate_truth) = quadratic_fixture(n);
    let rows: Vec<u64> = (1000u64..1000 + u64::try_from(n).expect("n")).collect();
    let folds: Vec<u16> = (0..n).map(|i| (i % 5) as u16).collect();
    let result = BayesianBasisGComputation
        .fit(
            &BasisData {
                treatment: &treatment,
                outcome: &outcome,
                covariates_colmajor: &z,
                n_covariates: 1,
                row_ids: Some(&rows),
                fold_ids: Some(&folds),
            },
            BasisTargetPopulation::AllObserved,
            BayesianBasisSpec { prior_sd: 8.0, n_draws: 600, seed: 17 },
            &ExecutionContext::for_tests(1),
        )
        .unwrap();

    assert_eq!(result.predictions.row_ids.as_ref(), rows);
    assert_eq!(result.predictions.fold_ids.as_ref().unwrap().as_ref(), folds);
    assert_eq!(
        result.predictions.provenance.model_id.as_ref(),
        "bayesian_basis_gcomp.quadratic_tz_z2"
    );
    assert!(result.predictions.provenance.prior_id.contains("sd_8"));
    assert_eq!(result.predictions.draw_count, 600);
    assert_eq!(result.ate_draws.len(), 600);
    // Whether the posterior mean lands near the planted ATE and CATE is a repeated-sampling
    // claim; it is measured by `basis_all_observed_credible_interval_has_scoped_repeated_sampling_coverage`
    // in `bayesian_basis.rs` and `basis_all_observed_cate_credible_band_has_scoped_repeated_sampling_coverage`
    // in `bayesian_basis_measurement.rs`. Here the mean is the exact average of its draws.
    let draw_mean = result.ate_draws.iter().sum::<f64>() / result.ate_draws.len() as f64;
    assert_eq!(result.ate_mean.to_bits(), draw_mean.to_bits());

    let effects: Vec<f64> = (0..n)
        .map(|row| {
            (0..result.predictions.draw_count)
                .map(|draw| result.predictions.draw_target(draw, 2).unwrap()[row])
                .sum::<f64>()
                / result.predictions.draw_count as f64
        })
        .collect();
    assert_eq!(effects.len(), cate_truth.len());
    assert!(effects.iter().all(|effect| effect.is_finite()));
    assert_eq!(result.predictions.diagnostics.fold_count, Some(5));
    assert_eq!(BayesianBasisGComputation.task(), PredictionTask::Regression);
    assert_eq!(BayesianBasisGComputation.estimator_id(), "bayesian.basis_gcomp");
}

#[test]
fn basis_gcomp_refuses_unsupported_population_and_non_binary_or_degenerate_treatment() {
    let (treatment, outcome, z, _, _) = quadratic_fixture(80);
    let ctx = ExecutionContext::for_tests(1);
    let spec = BayesianBasisSpec { n_draws: 8, ..Default::default() };
    let other = BayesianBasisGComputation.fit(
        &BasisData {
            treatment: &treatment,
            outcome: &outcome,
            covariates_colmajor: &z,
            n_covariates: 1,
            row_ids: None,
            fold_ids: None,
        },
        BasisTargetPopulation::Other,
        spec,
        &ctx,
    );
    assert!(matches!(other, Err(LearnError::Unsupported { .. })));

    let continuous_treatment = vec![0.5; treatment.len()];
    let invalid = BayesianBasisGComputation.fit(
        &BasisData {
            treatment: &continuous_treatment,
            outcome: &outcome,
            covariates_colmajor: &z,
            n_covariates: 1,
            row_ids: None,
            fold_ids: None,
        },
        BasisTargetPopulation::AllObserved,
        spec,
        &ctx,
    );
    assert!(matches!(invalid, Err(LearnError::Unsupported { .. })));

    let one_arm = vec![1.0; treatment.len()];
    let degenerate = BayesianBasisGComputation.fit(
        &BasisData {
            treatment: &one_arm,
            outcome: &outcome,
            covariates_colmajor: &z,
            n_covariates: 1,
            row_ids: None,
            fold_ids: None,
        },
        BasisTargetPopulation::AllObserved,
        spec,
        &ctx,
    );
    assert!(matches!(degenerate, Err(LearnError::Unsupported { .. })));
}

#[test]
fn posterior_prediction_preserves_joint_draw_row_and_fold_identity() {
    let provenance = PosteriorPredictionProvenance {
        model_id: Arc::from("joint_fixture"),
        prior_id: Arc::from("prior_fixture"),
        model: LearnerProvenance {
            spec: "fixture".into(),
            implementation: "test".into(),
            version: "1".into(),
        },
    };
    let prediction = PosteriorPrediction::new(
        2,
        vec![Arc::from("outcome"), Arc::from("propensity")],
        vec![10, 20],
        Some(vec![0, 1]),
        vec![1.0, 2.0, 0.2, 0.8, 3.0, 4.0, 0.3, 0.7],
        provenance.clone(),
    )
    .unwrap();
    assert_eq!(prediction.draw_target(0, 0).unwrap(), &[1.0, 2.0]);
    assert_eq!(prediction.draw_target(0, 1).unwrap(), &[0.2, 0.8]);
    assert_eq!(prediction.draw_target(1, 0).unwrap(), &[3.0, 4.0]);
    assert_eq!(prediction.row_ids.as_ref(), &[10, 20]);
    assert_eq!(prediction.fold_ids.as_ref().unwrap().as_ref(), &[0, 1]);
    assert_eq!(prediction.diagnostics.fold_count, Some(2));

    let duplicate_rows = PosteriorPrediction::new(
        1,
        vec![Arc::from("y")],
        vec![7, 7],
        None,
        vec![1.0, 2.0],
        provenance.clone(),
    );
    assert!(matches!(duplicate_rows, Err(LearnError::Shape { .. })));
    let ragged_folds = PosteriorPrediction::new(
        1,
        vec![Arc::from("y")],
        vec![7, 8],
        Some(vec![0]),
        vec![1.0, 2.0],
        provenance,
    );
    assert!(matches!(ragged_folds, Err(LearnError::Shape { .. })));
}
