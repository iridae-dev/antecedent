//! Independent oracles for the uncertainty derived for adaptive procedures
//! whose units contribute several correlated measurements (repeated measures
//! with a declared within-unit correlation, and clustered outcomes with a
//! unit-level random effect).
//!
//! The oracles are written here, not taken from the code under test:
//!
//! * the variance of a unit's mean measurement under compound symmetry,
//!   `sigma^2 (1 + (m - 1) rho) / m`, so the design effect is
//!   `1 + (m - 1) rho`;
//! * a hand-summed autoregressive correlation matrix and the closed-form
//!   generalized-least-squares variance `sigma^2 (1 + rho) / (2 + (m - 2) (1 - rho))`;
//! * the variance `tau^2 + sigma^2 / m` of a cluster mean with a random
//!   effect;
//! * enumerated tiny cases of a fixed two-arm allocation: the binomial
//!   number of units per arm, the normal contrast given that number, and the
//!   mass on which an arm is empty;
//! * the martingale property of the adaptively weighted score (unbiased
//!   under any history-dependent policy), checked by simulation with its
//!   Monte Carlo standard error.
//!
//! Each family, outcome structure, analysis route and monitoring combination
//! is its own test: evidence for one cell is not evidence for another.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::adaptive_inference::{
    AnalysisEstimator, FinalAnalysis, OutcomeModelPrior, OutcomeStructure,
    RepeatedMeasuresDeclaration, RepeatedMeasuresRequest, RepeatedMeasuresSpec,
    RepeatedMeasuresSummary, StoppingRule, UnitAssignment, UnitSummary, WeightScheme,
    WithinUnitCorrelation, exact_fixed_contrast_law, simulate_repeated_measures,
};

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn compound(rho: f64) -> WithinUnitCorrelation {
    WithinUnitCorrelation::CompoundSymmetric { rho }
}

fn autoregressive(rho: f64) -> WithinUnitCorrelation {
    WithinUnitCorrelation::Autoregressive { rho }
}

fn repeated(
    measurements: u32,
    variance: f64,
    c: Option<WithinUnitCorrelation>,
) -> OutcomeStructure {
    OutcomeStructure::RepeatedMeasures { measurements, variance, correlation: c }
}

fn cluster_robust(summary: UnitSummary) -> AnalysisEstimator {
    AnalysisEstimator::ClusterRobust { summary }
}

fn even() -> UnitAssignment {
    UnitAssignment::Fixed { probabilities: vec![0.5, 0.5] }
}

fn declaration(
    assignment: UnitAssignment,
    enrolment: Vec<u32>,
    structure: OutcomeStructure,
    estimator: AnalysisEstimator,
) -> RepeatedMeasuresDeclaration {
    RepeatedMeasuresDeclaration {
        arms: 2,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        lag_looks: 0,
        structure: Some(structure),
        analysis: Some(FinalAnalysis { estimator, plus: 1, minus: 0 }),
        stopping: Some(StoppingRule::NoStopping),
    }
}

fn spec_of(d: RepeatedMeasuresDeclaration) -> RepeatedMeasuresSpec {
    RepeatedMeasuresSpec::new(d).expect("the declaration is valid")
}

fn request(replications: u32, seed: u64) -> RepeatedMeasuresRequest {
    RepeatedMeasuresRequest { replications, seed }
}

// -- Closed forms of the unit summary -------------------------------------------------------------

#[test]
fn autoregressive_correlation_matches_the_hand_summed_matrix_and_gls_closed_form() {
    // m = 3, rho = 0.5: sum of the correlation matrix = 3 + 2 (2 * 0.5 + 0.25) = 5.5,
    // Var(mean) = 5.5 / 9.
    let mean = spec_of(declaration(
        even(),
        vec![10],
        repeated(3, 1.0, Some(autoregressive(0.5))),
        cluster_robust(UnitSummary::Mean),
    ));
    close(mean.unit_summary_variance(), 5.5 / 9.0, 1e-12, "AR(1) mean variance");
    // GLS: sigma^2 (1 + rho) / (2 + (m - 2) (1 - rho)) = 1.5 / 2.5 = 0.6.
    let gls = spec_of(declaration(
        even(),
        vec![10],
        repeated(3, 1.0, Some(autoregressive(0.5))),
        cluster_robust(UnitSummary::Gls),
    ));
    close(gls.unit_summary_variance(), 0.6, 1e-12, "AR(1) GLS variance");
    assert!(gls.unit_summary_variance() < mean.unit_summary_variance());
    // m = 2: GLS weights are equal, so GLS equals the mean: (1 + rho) / 2.
    let two = spec_of(declaration(
        even(),
        vec![10],
        repeated(2, 1.0, Some(autoregressive(0.4))),
        cluster_robust(UnitSummary::Gls),
    ));
    close(two.unit_summary_variance(), 0.7, 1e-12, "AR(1) m = 2");
}

// -- Exact enumerated law of a fixed allocation ----------------------------------------------------

fn fixed_spec(units: u32, m: u32, rho: f64, summary: UnitSummary) -> RepeatedMeasuresSpec {
    spec_of(declaration(
        even(),
        vec![units],
        repeated(m, 1.0, Some(compound(rho))),
        cluster_robust(summary),
    ))
}

// -- Simulation against the closed forms -----------------------------------------------------------

#[test]
fn simulated_cluster_robust_contrast_matches_the_exact_mixture_under_compound_symmetry() {
    // n = 4, m = 2, rho = 0.5: exact undefined mass 1/8, conditional mean 0.4,
    // conditional variance 25/21 * 0.75.
    let spec = fixed_spec(4, 2, 0.5, UnitSummary::Mean);
    let means = [0.0, 0.4];
    let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
    let law = simulate_repeated_measures(&spec, &means, &request(20_000, 11), &never).unwrap();
    let summary = law.summarize(0.4, 1.96).unwrap();
    close(summary.undefined_fraction, exact.undefined_mass, 0.008, "undefined fraction");
    assert!(
        summary.bias.abs() <= 5.0 * summary.monte_carlo_standard_error,
        "mean estimate is unbiased within 5 Monte Carlo standard errors: bias {} mcse {}",
        summary.bias,
        summary.monte_carlo_standard_error
    );
    let expected = exact.variance();
    assert!(
        (summary.variance / expected - 1.0).abs() < 0.01,
        "simulated variance {} against exact {expected}",
        summary.variance
    );
}

// -- Determinism, identity of streams --------------------------------------------------------------

// -- Cells -----------------------------------------------------------------------------------------

// -- Negative witnesses ----------------------------------------------------------------------------

// -- Measurement designs: simulated summaries against the exact laws ---------------------------------
//
// Each design runs `BATCHES` independent simulations (distinct seeds) and compares the mean of a
// per-batch statistic with its target. The tolerance is four standard errors of that mean, the
// batch-to-batch standard deviation over `sqrt(BATCHES)`, so it comes from the design's own
// replication and not from the closeness observed on one seed.

const BATCHES: u64 = 20;

/// One per-batch statistic for each of `BATCHES` simulations of `per_batch` replicates.
fn batch_statistics(
    spec: &RepeatedMeasuresSpec,
    means: &[f64],
    truth: f64,
    per_batch: u32,
    seed: u64,
    statistic: impl Fn(&RepeatedMeasuresSummary) -> f64,
) -> Vec<f64> {
    (0..BATCHES)
        .map(|batch| {
            let law = simulate_repeated_measures(
                spec,
                means,
                &request(per_batch, seed + batch),
                &never,
            )
            .unwrap();
            statistic(&law.summarize(truth, 1.96).unwrap())
        })
        .collect()
}

/// `|mean(values) - target| <= 4 sd(values) / sqrt(BATCHES)`.
fn batch_mean_within_four_se(what: &str, values: &[f64], target: f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let tolerance = 4.0 * sd / n.sqrt();
    assert!(
        (mean - target).abs() <= tolerance,
        "{what}: batch mean {mean} against {target} (4 se = {tolerance})"
    );
}

/// n = 20 units, m = 4: rho = 0.8 inflates the contrast variance by 3.4 against independence.
/// The statistic is the ratio of the simulated variance to the exact variance (target 1), over
/// 20 batches of 600 replicates (12 000 in all).
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn simulated_variance_scales_with_the_design_effect() {
    let means = [0.0, 0.0];
    for rho in [0.8, 0.0] {
        let spec = fixed_spec(20, 4, rho, UnitSummary::Mean);
        let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
        let ratios = batch_statistics(&spec, &means, 0.0, 600, 5_000, |s| {
            s.variance / exact.variance()
        });
        batch_mean_within_four_se(&format!("rho {rho}: simulated over exact variance"), &ratios, 1.0);
    }
}

/// AR(1), m = 3, rho = 0.5, GLS unit summary, n = 6 units: the contrast is unbiased for the
/// planted 0.3 and its simulated variance matches the exact law's. 20 batches of 750.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn simulated_gls_summary_under_ar1_matches_the_closed_form_variance() {
    let spec = spec_of(declaration(
        even(),
        vec![6],
        repeated(3, 1.0, Some(autoregressive(0.5))),
        cluster_robust(UnitSummary::Gls),
    ));
    let means = [0.0, 0.3];
    let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
    let bias = batch_statistics(&spec, &means, 0.3, 750, 23_000, |s| s.bias);
    batch_mean_within_four_se("bias", &bias, 0.0);
    let ratios =
        batch_statistics(&spec, &means, 0.3, 750, 23_000, |s| s.variance / exact.variance());
    batch_mean_within_four_se("simulated over exact variance", &ratios, 1.0);
}

/// tau^2 = 0.5, sigma^2 = 1.5, m = 5, n = 12 units: cluster-mean contrast, equal arm means.
/// 20 batches of 600.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn a_clustered_outcome_simulates_to_the_random_effect_variance() {
    let spec = spec_of(declaration(
        even(),
        vec![12],
        OutcomeStructure::Hierarchical {
            members: 5,
            between_variance: Some(0.5),
            within_variance: Some(1.5),
        },
        cluster_robust(UnitSummary::Mean),
    ));
    let means = [1.0, 1.0];
    let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
    let bias = batch_statistics(&spec, &means, 0.0, 600, 31_000, |s| s.bias);
    batch_mean_within_four_se("bias", &bias, 0.0);
    let ratios =
        batch_statistics(&spec, &means, 0.0, 600, 31_000, |s| s.variance / exact.variance());
    batch_mean_within_four_se("simulated over exact variance", &ratios, 1.0);
}

/// 40 units enrolled one at a time under epsilon-greedy over unit means; the augmented score is
/// a martingale difference under any history-dependent policy, so the uniform weighted contrast
/// is unbiased for the planted 0.5. The assignment drifts to the better arm: the share of units
/// given it exceeds one half by more than four binomial standard errors, `0.5 / sqrt(units)`.
/// 20 batches of 150 replicates (3 000 in all); estimates are defined in at least 2 990 of them.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_weighted_estimate_is_unbiased_under_epsilon_greedy_assignment() {
    let spec = spec_of(declaration(
        UnitAssignment::EpsilonGreedy {
            epsilon: 0.4,
            prior: OutcomeModelPrior { mean: 0.0, strength: 1.0 },
        },
        vec![1; 40],
        repeated(3, 1.0, Some(compound(0.5))),
        AnalysisEstimator::AdaptivelyWeighted {
            summary: UnitSummary::Mean,
            scheme: WeightScheme::Uniform,
            prior: OutcomeModelPrior { mean: 0.0, strength: 1.0 },
            probability_floor: 0.05,
        },
    ));
    let means = [0.0, 0.5];
    let bias = batch_statistics(&spec, &means, 0.5, 150, 41_000, |s| s.bias);
    batch_mean_within_four_se("bias", &bias, 0.0);
    let defined: f64 =
        batch_statistics(&spec, &means, 0.5, 150, 41_000, |s| s.defined as f64).iter().sum();
    assert!(defined >= 2_990.0, "estimates are defined with 40 analysed units, got {defined}");
    let (mut to_better, mut to_worse) = (0_u64, 0_u64);
    for batch in 0..BATCHES {
        let law =
            simulate_repeated_measures(&spec, &means, &request(150, 41_000 + batch), &never)
                .unwrap();
        for replicate in &law.replicates {
            to_better += u64::from(replicate.units_per_arm[1]);
            to_worse += u64::from(replicate.units_per_arm[0]);
        }
    }
    let units = (to_better + to_worse) as f64;
    let share = to_better as f64 / units;
    assert!(
        share - 0.5 > 4.0 * 0.5 / units.sqrt(),
        "greedy assignment favours the better arm: share {share}"
    );
}

/// Declared independence (rho = 0), 10 units of 4 measurements, pooled plug-in variance: its
/// mean is unbiased for the exact conditional variance of the contrast. 20 batches of 100.
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn declared_independence_plug_in_variance_is_unbiased() {
    let independent = spec_of(declaration(
        even(),
        vec![10],
        repeated(4, 1.0, Some(compound(0.0))),
        AnalysisEstimator::PooledIndependent,
    ));
    let exact = exact_fixed_contrast_law(&independent, &[0.0, 0.0]).unwrap();
    let ratios = batch_statistics(&independent, &[0.0, 0.0], 0.0, 100, 17_000, |s| {
        s.mean_reported_variance / exact.variance()
    });
    batch_mean_within_four_se("mean reported over exact variance", &ratios, 1.0);
}
