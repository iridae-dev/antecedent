//! Verification of retained posterior updates against independent references.
//!
//! The hierarchical update is compared with the hand posterior of a point-mass between-group
//! scale and with quadrature over the raw observations under a flat grand-mean prior and a
//! three-point between-group prior; the reweighted update with exact grid enumeration of the
//! logistic and Poisson posteriors and with the batch weights at the same draws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::recalc_bayesian::PosteriorSummarySpec;
use antecedent::analysis::recalc_receipt::UtilitySpec;
use antecedent::analysis::recalc_update::{
    UpdateGlmFamily, UpdateLaw, UpdateModel, UpdateObservations, UpdateRequest, UpdateSession,
    UpdateStep, execute_update_with_receipt,
};
use antecedent_core::ExecutionContext;

fn point_mass(
    step: UpdateStep,
    ids: Vec<u64>,
    groups: &[&str],
    values: Vec<f64>,
    target: Option<String>,
) -> UpdateRequest {
    UpdateRequest {
        model: UpdateModel::HierarchicalNormal {
            within_variance: 1.0,
            grand_mean_prior: None,
            tau_support: vec![1.0],
            tau_probabilities: vec![1.0],
            target,
        },
        lineage: "cohort".into(),
        step,
        observations: UpdateObservations::Grouped {
            ids,
            groups: groups.iter().map(|g| (*g).to_owned()).collect(),
            values,
        },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

/// Group a (values 2 and 4) and group b (value 0) at tau 1, within variance 1 and a flat grand
/// mean: precisions 2/3 and 1/2, grand mean 12/7 with variance 6/7, and group a effect
/// 2/3 * 3 + 1/3 * 12/7 = 18/7 with variance 2/3 * 1/2 + (1/3)^2 * 6/7 = 3/7.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn hierarchical_update_matches_the_hand_posterior_over_all_observations() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_hierarchical_update");
    let ctx = ExecutionContext::for_tests(3);
    let mut session = UpdateSession::new();
    let started = execute_update_with_receipt(
        &mut session,
        &point_mass(UpdateStep::Start, vec![0, 1], &["a", "b"], vec![2.0, 0.0], None),
        &ctx,
    )
    .unwrap();
    assert_eq!(started.receipt.totals().identifications, 1);
    let grand = execute_update_with_receipt(
        &mut session,
        &point_mass(UpdateStep::Append, vec![2], &["a"], vec![4.0], None),
        &ctx,
    )
    .unwrap();
    assert_eq!(grand.receipt.totals().identifications, 0);
    assert_eq!(grand.receipt.totals().model_fits, 1);
    assert_eq!((grand.work.observations_absorbed, grand.work.observations_total), (1, 3));
    let UpdateLaw::ExactMixture { mean, standard_deviation, support_points } = grand.law else {
        panic!("a hierarchical update summarizes an exact mixture");
    };
    assert_eq!(support_points, 1);
    assert!((mean - 12.0 / 7.0).abs() < 1e-12, "{mean}");
    assert!((standard_deviation - (6.0_f64 / 7.0).sqrt()).abs() < 1e-12, "{standard_deviation}");
    session.check_against_batch().unwrap();

    let mut targeted = UpdateSession::new();
    let target = || Some("a".to_owned());
    execute_update_with_receipt(
        &mut targeted,
        &point_mass(UpdateStep::Start, vec![0, 1], &["a", "b"], vec![2.0, 0.0], target()),
        &ctx,
    )
    .unwrap();
    let group = execute_update_with_receipt(
        &mut targeted,
        &point_mass(UpdateStep::Append, vec![2], &["a"], vec![4.0], target()),
        &ctx,
    )
    .unwrap();
    assert!((group.law.mean() - 18.0 / 7.0).abs() < 1e-12, "{}", group.law.mean());
    assert!((group.law.standard_deviation() - (3.0_f64 / 7.0).sqrt()).abs() < 1e-12);
}

const INTERCEPT: f64 = 0.4;
const SLOPE: f64 = 1.1;

fn logistic_rows(from: u64, to: u64) -> (Vec<u64>, Vec<Vec<f64>>, Vec<f64>) {
    let (mut ids, mut design, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for i in from..to {
        let x = ((i * 37) % 101) as f64 / 50.0 - 1.0;
        let u = ((i * 7919 + 13) % 1000) as f64 / 1000.0;
        let p = 1.0 / (1.0 + (-(INTERCEPT + SLOPE * x)).exp());
        ids.push(i);
        design.push(vec![1.0, x]);
        outcomes.push(f64::from(u < p));
    }
    (ids, design, outcomes)
}

fn logistic_request(step: UpdateStep, from: u64, to: u64) -> UpdateRequest {
    let (ids, design, outcomes) = logistic_rows(from, to);
    UpdateRequest {
        model: UpdateModel::ReweightedGlm {
            family: UpdateGlmFamily::Logistic,
            prior_mean: vec![0.0, 0.0],
            prior_variance: vec![4.0, 4.0],
            n_draws: 4000,
            min_ess_fraction: 0.05,
            target: 1,
        },
        lineage: "trial".into(),
        step,
        observations: UpdateObservations::Glm { ids, design, outcomes },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

fn grid_slope_mean(n: u64) -> f64 {
    let (_, design, outcomes) = logistic_rows(0, n);
    let (mut total, mut weighted) = (0.0, 0.0);
    let steps = 240;
    for a in 0..=steps {
        let b0 = -6.0 + 12.0 * f64::from(a) / f64::from(steps);
        for b in 0..=steps {
            let b1 = -6.0 + 12.0 * f64::from(b) / f64::from(steps);
            let mut log_density = -0.5 * (b0 * b0 + b1 * b1) / 4.0;
            for (row, y) in design.iter().zip(&outcomes) {
                let eta = b0 * row[0] + b1 * row[1];
                log_density += y * eta - (1.0 + eta.exp()).ln();
            }
            let w = log_density.exp();
            total += w;
            weighted += w * b1;
        }
    }
    weighted / total
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn reweighted_update_matches_batch_weights_and_exact_enumeration() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_reweighted_update");
    let ctx = ExecutionContext::for_tests(11);
    let mut session = UpdateSession::new();
    let started = execute_update_with_receipt(
        &mut session,
        &logistic_request(UpdateStep::Start, 0, 40),
        &ctx,
    )
    .unwrap();
    assert_eq!(started.receipt.totals().identifications, 1);
    let updated = execute_update_with_receipt(
        &mut session,
        &logistic_request(UpdateStep::Append, 40, 60),
        &ctx,
    )
    .unwrap();
    assert_eq!(updated.receipt.totals().identifications, 0);
    assert_eq!(updated.work.observations_absorbed, 20);
    assert_eq!(updated.work.observations_total, 60);
    assert!(!updated.work.refit);
    session.check_against_batch().unwrap();
    let UpdateLaw::WeightedDraws { mean, effective_sample_size, .. } = updated.law else {
        panic!("a GLM update summarizes weighted draws");
    };
    let exact = grid_slope_mean(60);
    assert!((mean - exact).abs() < 0.08, "{mean} vs {exact}");
    assert!(effective_sample_size > 200.0);
}

fn flat_mixture(
    step: UpdateStep,
    ids: Vec<u64>,
    groups: &[&str],
    values: Vec<f64>,
) -> UpdateRequest {
    let mut request = point_mass(step, ids, groups, values, None);
    request.model = UpdateModel::HierarchicalNormal {
        within_variance: 1.0,
        grand_mean_prior: None,
        tau_support: vec![0.5, 1.0, 2.0],
        tau_probabilities: vec![0.2, 0.5, 0.3],
        target: None,
    };
    request
}

fn normal_density(x: f64, mean: f64, variance: f64) -> f64 {
    (-0.5 * (x - mean) * (x - mean) / variance).exp()
        / (2.0 * std::f64::consts::PI * variance).sqrt()
}

/// Posterior mean and variance of the grand mean under a flat prior, by quadrature over the
/// raw observations: the likelihood of each group's observations at every group effect, the
/// normal group-effect law at every grand mean, and the finite between-group prior.
fn flat_grand_mean_by_quadrature(
    groups: &[&[f64]],
    taus: &[f64],
    probabilities: &[f64],
    within_variance: f64,
) -> (f64, f64) {
    let points = 1201_usize;
    let (low, high) = (-12.0_f64, 12.0_f64);
    let step = (high - low) / (points - 1) as f64;
    let grid: Vec<f64> = (0..points).map(|k| low + step * k as f64).collect();
    let likelihoods: Vec<Vec<f64>> = groups
        .iter()
        .map(|values| {
            grid.iter()
                .map(|theta| {
                    values
                        .iter()
                        .map(|y| normal_density(*y, *theta, within_variance))
                        .product::<f64>()
                })
                .collect()
        })
        .collect();
    let (mut evidence, mut first, mut second) = (Vec::new(), Vec::new(), Vec::new());
    for tau in taus {
        let (mut total, mut m1, mut m2) = (0.0, 0.0, 0.0);
        for mu in &grid {
            let mut density = 1.0;
            for likelihood in &likelihoods {
                let inner: f64 = grid
                    .iter()
                    .zip(likelihood)
                    .map(|(theta, l)| l * normal_density(*theta, *mu, tau * tau))
                    .sum::<f64>()
                    * step;
                density *= inner;
            }
            total += density;
            m1 += density * mu;
            m2 += density * mu * mu;
        }
        evidence.push(total);
        first.push(m1 / total);
        second.push(m2 / total);
    }
    let norm: f64 = evidence.iter().zip(probabilities).map(|(e, p)| e * p).sum();
    let weights: Vec<f64> = evidence.iter().zip(probabilities).map(|(e, p)| e * p / norm).collect();
    let mean: f64 = weights.iter().zip(&first).map(|(w, m)| w * m).sum();
    let raw_second: f64 = weights.iter().zip(&second).map(|(w, m)| w * m).sum();
    (mean, raw_second - mean * mean)
}

/// Under a flat grand-mean prior the between-group posterior weights come from the marginal
/// likelihood of the group means; quadrature over the raw observations, with no group mean and
/// no closed form in it, gives the same grand-mean posterior after a start and an append.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn flat_prior_between_group_mixture_matches_raw_observation_quadrature() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_hierarchical_update");
    let ctx = ExecutionContext::for_tests(3);
    let mut session = UpdateSession::new();
    execute_update_with_receipt(
        &mut session,
        &flat_mixture(
            UpdateStep::Start,
            vec![0, 1, 2, 3, 4],
            &["a", "a", "b", "c", "c"],
            vec![1.0, 2.2, -0.4, 2.5, 3.1],
        ),
        &ctx,
    )
    .unwrap();
    let updated = execute_update_with_receipt(
        &mut session,
        &flat_mixture(
            UpdateStep::Append,
            vec![10, 11, 12, 13],
            &["a", "b", "c", "c"],
            vec![1.6, 0.3, 2.0, 2.8],
        ),
        &ctx,
    )
    .unwrap();
    let UpdateLaw::ExactMixture { mean, standard_deviation, support_points } = updated.law else {
        panic!("a hierarchical update summarizes an exact mixture");
    };
    assert_eq!(support_points, 3);
    let (exact_mean, exact_variance) = flat_grand_mean_by_quadrature(
        &[&[1.0, 2.2, 1.6], &[-0.4, 0.3], &[2.5, 3.1, 2.0, 2.8]],
        &[0.5, 1.0, 2.0],
        &[0.2, 0.5, 0.3],
        1.0,
    );
    assert!((mean - exact_mean).abs() < 1e-6, "{mean} vs {exact_mean}");
    assert!(
        (standard_deviation - exact_variance.sqrt()).abs() < 1e-6,
        "{standard_deviation} vs {}",
        exact_variance.sqrt()
    );
    session.check_against_batch().unwrap();
}

const POISSON_INTERCEPT: f64 = 0.3;
const POISSON_SLOPE: f64 = 0.5;

/// Counts a fixed multiplier in [0.5, 1.5) away from the Poisson rate at a fixed covariate.
fn poisson_rows(from: u64, to: u64) -> (Vec<u64>, Vec<Vec<f64>>, Vec<f64>) {
    let (mut ids, mut design, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for i in from..to {
        let x = ((i * 37) % 101) as f64 / 50.0 - 1.0;
        let u = ((i * 7919 + 13) % 1000) as f64 / 1000.0;
        let rate = (POISSON_INTERCEPT + POISSON_SLOPE * x).exp();
        ids.push(i);
        design.push(vec![1.0, x]);
        outcomes.push((rate * (0.5 + u)).round());
    }
    (ids, design, outcomes)
}

fn poisson_request(step: UpdateStep, from: u64, to: u64) -> UpdateRequest {
    let (ids, design, outcomes) = poisson_rows(from, to);
    UpdateRequest {
        model: UpdateModel::ReweightedGlm {
            family: UpdateGlmFamily::Poisson,
            prior_mean: vec![0.0, 0.0],
            prior_variance: vec![4.0, 4.0],
            n_draws: 4000,
            min_ess_fraction: 0.05,
            target: 1,
        },
        lineage: "counts".into(),
        step,
        observations: UpdateObservations::Glm { ids, design, outcomes },
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

/// Slope posterior mean and standard deviation of the Poisson log-linear model by enumeration
/// of the unnormalized posterior on a fine two-dimensional grid.
fn poisson_grid_slope(n: u64) -> (f64, f64) {
    let (_, design, outcomes) = poisson_rows(0, n);
    let steps = 480;
    let mut cells = Vec::new();
    for a in 0..=steps {
        let b0 = -3.0 + 6.0 * f64::from(a) / f64::from(steps);
        for b in 0..=steps {
            let b1 = -3.0 + 6.0 * f64::from(b) / f64::from(steps);
            let mut log_density = -0.5 * (b0 * b0 + b1 * b1) / 4.0;
            for (row, y) in design.iter().zip(&outcomes) {
                let eta = b0 * row[0] + b1 * row[1];
                log_density += y * eta - eta.exp();
            }
            cells.push((b1, log_density));
        }
    }
    let peak = cells.iter().map(|(_, l)| *l).fold(f64::NEG_INFINITY, f64::max);
    let (mut total, mut first, mut second) = (0.0, 0.0, 0.0);
    for (b1, l) in cells {
        let w = (l - peak).exp();
        total += w;
        first += w * b1;
        second += w * b1 * b1;
    }
    let mean = first / total;
    (mean, (second / total - mean * mean).sqrt())
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn poisson_reweighted_update_matches_batch_weights_and_exact_enumeration() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_reweighted_update");
    let ctx = ExecutionContext::for_tests(11);
    let mut session = UpdateSession::new();
    let started =
        execute_update_with_receipt(&mut session, &poisson_request(UpdateStep::Start, 0, 40), &ctx)
            .unwrap();
    assert_eq!(started.receipt.totals().identifications, 1);
    assert_eq!(started.receipt.totals().posterior_draws, 4000);
    let updated = execute_update_with_receipt(
        &mut session,
        &poisson_request(UpdateStep::Append, 40, 60),
        &ctx,
    )
    .unwrap();
    assert_eq!(updated.receipt.totals().identifications, 0);
    assert_eq!(updated.receipt.totals().posterior_draws, 0);
    assert_eq!(updated.work.observations_total, 60);
    assert!(!updated.work.refit);
    session.check_against_batch().unwrap();
    let UpdateLaw::WeightedDraws { mean, standard_deviation, effective_sample_size, .. } =
        updated.law
    else {
        panic!("a GLM update summarizes weighted draws");
    };
    let (exact_mean, exact_sd) = poisson_grid_slope(60);
    assert!((mean - exact_mean).abs() < 0.05, "{mean} vs {exact_mean}");
    assert!((standard_deviation - exact_sd).abs() < 0.05, "{standard_deviation} vs {exact_sd}");
    assert!(effective_sample_size > 200.0);
}
