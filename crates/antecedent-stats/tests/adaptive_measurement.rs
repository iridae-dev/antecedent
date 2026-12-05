//! Repeated-sampling measurement of the adaptive-inference kernels: simulated summaries of
//! repeated-measures procedures against their exact laws, and whole-procedure epsilon-greedy
//! trials against the planted contrast.
//!
//! Nothing here is measured at implementation time: every test is `#[ignore]`d and runs only at
//! the final measurement step.
//!
//! Design of the intervals. One measurement replicate runs `BATCHES` independent batches of
//! simulations (distinct seeds) and reduces each batch to one statistic (a variance ratio, a
//! bias, a mean estimate). The batch statistics are iid with a finite variance, so their mean
//! is within `t(0.975, BATCHES - 1) * sd / sqrt(BATCHES)` of its target with probability 0.95
//! under normality; the interval `mean +- t * sd / sqrt(BATCHES)` is scored against the target
//! at the nominal level 0.95. The interval comes from the design's own replication, not from
//! the closeness observed on one seed.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded replicate and batch counts")]

#[path = "../../antecedent/tests/common/measurement.rs"]
mod measurement;

use antecedent_core::CausalRng;
use antecedent_stats::adaptive_inference::{
    AnalysisEstimator, Estimand, FinalAnalysis, OutcomeModelPrior, OutcomeStructure,
    RepeatedMeasuresDeclaration, RepeatedMeasuresRequest, RepeatedMeasuresSpec,
    RepeatedMeasuresSummary, StoppingRule, UnitAssignment, UnitSummary, WeightScheme,
    WithinUnitCorrelation, adaptive_scores, exact_fixed_contrast_law, simulate_repeated_measures,
    weighted_estimate,
};
use antecedent_stats::student_t_ppf;
use measurement::{CoverageTally, Z95, grid_seed, map_replicates, n_sim, stream_seed};

const LEVEL: f64 = 0.95;

fn never() -> bool {
    false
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

fn fixed_spec(units: u32, m: u32, rho: f64, summary: UnitSummary) -> RepeatedMeasuresSpec {
    spec_of(declaration(
        even(),
        vec![units],
        repeated(m, 1.0, Some(compound(rho))),
        cluster_robust(summary),
    ))
}

/// Batches per measurement replicate.
const BATCHES: u64 = 20;

/// `mean(values) +- t(0.975, n - 1) * sd(values) / sqrt(n)`, `None` below two finite values.
fn t_interval(values: &[f64]) -> Option<(f64, f64)> {
    if values.len() < 2 || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let half = student_t_ppf(0.975, n - 1.0) * sd / n.sqrt();
    Some((mean - half, mean + half))
}

/// One summary per batch: `BATCHES` simulations of `per_batch` replicates, each its own seed.
fn batch_summaries(
    spec: &RepeatedMeasuresSpec,
    means: &[f64],
    truth: f64,
    per_batch: u32,
    stream: u64,
) -> Option<Vec<RepeatedMeasuresSummary>> {
    (0..BATCHES)
        .map(|batch| {
            let seed = grid_seed(stream_seed(stream, batch));
            let law = simulate_repeated_measures(
                spec,
                means,
                &RepeatedMeasuresRequest { replications: per_batch, seed },
                &never,
            )
            .ok()?;
            law.summarize(truth, 1.96).ok()
        })
        .collect()
}

/// One repeated-measures design measured through its batch statistics.
struct Design<'a> {
    name: &'a str,
    spec: &'a RepeatedMeasuresSpec,
    means: &'a [f64],
    /// Truth the summaries' bias is taken against.
    truth: f64,
    per_batch: u32,
    base_seed: u64,
    /// Exact variance of the contrast, the denominator of the variance ratios.
    exact_variance: f64,
}

/// A statistic of one batch summary: its label, the target its batch mean is scored against,
/// and the statistic given the exact variance.
type Statistic = (&'static str, f64, fn(&RepeatedMeasuresSummary, f64) -> f64);

/// Score, for each statistic, the `BATCHES`-batch interval of one replicate against its target,
/// over `n_sim()` replicates. A replicate that cannot be summarized is a skip.
fn measure_batch_statistics(design: &Design<'_>, statistics: &[Statistic]) {
    let results = map_replicates(n_sim(), |rep| {
        let summaries = batch_summaries(
            design.spec,
            design.means,
            design.truth,
            design.per_batch,
            stream_seed(design.base_seed, rep),
        )?;
        let intervals: Vec<Option<(f64, f64)>> = statistics
            .iter()
            .map(|(_, _, statistic)| {
                let values: Vec<f64> =
                    summaries.iter().map(|s| statistic(s, design.exact_variance)).collect();
                t_interval(&values)
            })
            .collect();
        Some(intervals)
    });
    for (index, (label, target, _)) in statistics.iter().enumerate() {
        let mut tally = CoverageTally::new(format!("{} [{label}]", design.name), LEVEL);
        for result in &results {
            match result {
                Some(intervals) if intervals[index].is_some() => {
                    tally.record(intervals[index], *target);
                }
                _ => tally.skip(),
            }
        }
        tally.assert();
    }
}

fn variance_ratio(summary: &RepeatedMeasuresSummary, exact_variance: f64) -> f64 {
    summary.variance / exact_variance
}

fn reported_variance_ratio(summary: &RepeatedMeasuresSummary, exact_variance: f64) -> f64 {
    summary.mean_reported_variance / exact_variance
}

fn bias(summary: &RepeatedMeasuresSummary, _scale: f64) -> f64 {
    summary.bias
}

/// n = 20 units, m = 4: rho = 0.8 inflates the contrast variance by 3.4 against independence.
/// The statistic is the ratio of the simulated variance to the exact variance, target 1, over
/// batches of 200 replicates; its interval is the `BATCHES`-batch `t` interval of the module
/// header.
#[doc = "antecedent-measurement-group 2607 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn simulated_variance_scales_with_the_design_effect() {
    let means = [0.0, 0.0];
    for (index, rho) in [0.8, 0.0].into_iter().enumerate() {
        let spec = fixed_spec(20, 4, rho, UnitSummary::Mean);
        let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
        let name = format!("simulated_variance_scales_with_the_design_effect rho {rho}");
        measure_batch_statistics(
            &Design {
                name: &name,
                spec: &spec,
                means: &means,
                truth: 0.0,
                per_batch: 200,
                base_seed: 5_000 + 1_000_000 * index as u64,
                exact_variance: exact.variance(),
            },
            &[("simulated over exact variance", 1.0, variance_ratio)],
        );
    }
}

/// AR(1), m = 3, rho = 0.5, GLS unit summary, n = 6 units: the contrast is unbiased for the
/// planted 0.3 (batch bias, target 0) and its simulated variance matches the exact law's
/// (ratio, target 1). Batches of 200 replicates, `BATCHES` batches per measurement replicate.
#[doc = "antecedent-measurement-group 2608 once"]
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
    measure_batch_statistics(
        &Design {
            name: "simulated_gls_summary_under_ar1_matches_the_closed_form_variance",
            spec: &spec,
            means: &means,
            truth: 0.3,
            per_batch: 200,
            base_seed: 23_000,
            exact_variance: exact.variance(),
        },
        &[("bias", 0.0, bias), ("simulated over exact variance", 1.0, variance_ratio)],
    );
}

/// tau^2 = 0.5, sigma^2 = 1.5, m = 5, n = 12 units: cluster-mean contrast, equal arm means.
/// Batch bias (target 0) and simulated over exact variance (target 1), batches of 200.
#[doc = "antecedent-measurement-group 2609 once"]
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
    measure_batch_statistics(
        &Design {
            name: "a_clustered_outcome_simulates_to_the_random_effect_variance",
            spec: &spec,
            means: &means,
            truth: 0.0,
            per_batch: 200,
            base_seed: 31_000,
            exact_variance: exact.variance(),
        },
        &[("bias", 0.0, bias), ("simulated over exact variance", 1.0, variance_ratio)],
    );
}

/// Declared independence (rho = 0), 10 units of 4 measurements, pooled plug-in variance: its
/// mean is unbiased for the exact conditional variance of the contrast (ratio, target 1).
/// Batches of 100 replicates.
#[doc = "antecedent-measurement-group 2610 once"]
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
    measure_batch_statistics(
        &Design {
            name: "declared_independence_plug_in_variance_is_unbiased",
            spec: &independent,
            means: &[0.0, 0.0],
            truth: 0.0,
            per_batch: 100,
            base_seed: 17_000,
            exact_variance: exact.variance(),
        },
        &[("mean reported over exact variance", 1.0, reported_variance_ratio)],
    );
}

/// 40 units enrolled one at a time under epsilon-greedy over unit means; the augmented score is
/// a martingale difference under any history-dependent policy, so the uniform weighted contrast
/// is unbiased for the planted 0.5. Two claims, scored per measurement replicate of `BATCHES`
/// batches of 10 simulated trials (200 in all):
///
/// * unbiasedness: the interval of the batch bias covers 0 at the nominal level;
/// * drift: the assignment favours the better arm. Under no drift each unit goes to the better
///   arm with probability one half, so the share over `units` assigned units has standard
///   deviation at most `0.5 / sqrt(units)` (here `units = 8000`); the claim is that the share
///   exceeds one half by more than four of those, and that every trial has a defined estimate
///   (an arm empty after 40 units has probability at most `2 * 0.2^40`, epsilon/2 per unit). It
///   is scored as a success rate required to be at least 0.95.
#[doc = "antecedent-measurement-group 2611 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn the_weighted_estimate_is_unbiased_under_epsilon_greedy_assignment() {
    const PER_BATCH: u32 = 10;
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
    let results = map_replicates(n_sim(), |rep| {
        let (mut biases, mut defined) = (Vec::new(), true);
        let (mut to_better, mut to_worse) = (0_u64, 0_u64);
        for batch in 0..BATCHES {
            let seed = grid_seed(stream_seed(stream_seed(41_000, rep), batch));
            let law = simulate_repeated_measures(
                &spec,
                &means,
                &RepeatedMeasuresRequest { replications: PER_BATCH, seed },
                &never,
            )
            .ok()?;
            let summary = law.summarize(0.5, 1.96).ok()?;
            defined &= summary.defined == PER_BATCH as usize;
            biases.push(summary.bias);
            for replicate in &law.replicates {
                to_better += u64::from(replicate.units_per_arm[1]);
                to_worse += u64::from(replicate.units_per_arm[0]);
            }
        }
        let units = (to_better + to_worse) as f64;
        let share = to_better as f64 / units;
        let drifts = defined && share - 0.5 > 4.0 * 0.5 / units.sqrt();
        Some((t_interval(&biases), share, drifts))
    });
    let mut unbiased = CoverageTally::new(
        "the_weighted_estimate_is_unbiased_under_epsilon_greedy_assignment [bias]",
        LEVEL,
    );
    let mut drift = CoverageTally::new(
        "the_weighted_estimate_is_unbiased_under_epsilon_greedy_assignment [drift]",
        LEVEL,
    );
    for result in &results {
        match result {
            Some((interval, share, drifts)) if interval.is_some() => {
                unbiased.record(*interval, 0.0);
                drift.record_performance(share, *drifts);
            }
            _ => {
                unbiased.skip();
                drift.skip();
            }
        }
    }
    unbiased.assert();
    drift.assert_at_least();
}

// -- Whole-procedure epsilon-greedy trials ----------------------------------------------------------

const ARMS: [f64; 2] = [0.4, 0.6];
const HORIZON: usize = 300;
const EPSILON: f64 = 0.3;
const PRIOR: OutcomeModelPrior = OutcomeModelPrior { mean: 0.5, strength: 1.0 };
/// Trials per measurement replicate of the two epsilon-greedy designs.
const TRIALS: u64 = 50;

/// One epsilon-greedy trial of `HORIZON` units on Bernoulli arms `ARMS`: the variance-
/// stabilized weighted contrast and its reported variance.
fn epsilon_greedy_trial(seed: u64) -> Option<(f64, f64)> {
    let mut rng = CausalRng::from_seed(seed);
    let (mut sum, mut count) = ([0.0_f64; 2], [0.0_f64; 2]);
    let (mut arms, mut probabilities, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..HORIZON {
        let means = [
            if count[0] > 0.0 { sum[0] / count[0] } else { 0.5 },
            if count[1] > 0.0 { sum[1] / count[1] } else { 0.5 },
        ];
        let mut e = [EPSILON / 2.0; 2];
        if (means[0] - means[1]).abs() < f64::EPSILON {
            e = [0.5, 0.5];
        } else {
            e[usize::from(means[1] > means[0])] += 1.0 - EPSILON;
        }
        let arm = usize::from(rng.next_f64() >= e[0]);
        let y = f64::from(u8::from(rng.next_f64() < ARMS[arm]));
        arms.push(arm);
        probabilities.extend_from_slice(&e);
        outcomes.push(y);
        sum[arm] += y;
        count[arm] += 1.0;
    }
    let scores = adaptive_scores(2, &arms, &probabilities, &outcomes, PRIOR, &never).ok()?;
    let fit = weighted_estimate(
        2,
        &probabilities,
        &scores,
        Estimand::Contrast { plus: 1, minus: 0 },
        WeightScheme::VarianceStabilizing,
        None,
        0.01,
    )
    .ok()?;
    Some((fit.estimate, fit.variance))
}

/// `TRIALS` independent trials of one measurement replicate.
fn trials(base: u64, rep: u64) -> Option<Vec<(f64, f64)>> {
    (0..TRIALS)
        .map(|i| epsilon_greedy_trial(grid_seed(stream_seed(base, rep * TRIALS + i))))
        .collect()
}

/// Unbiasedness of the variance-stabilized weighted contrast of epsilon-greedy trials (arms
/// 0.4 and 0.6, epsilon 0.3, horizon 300): the augmented score is a martingale difference under
/// the adaptive policy, so the contrast is unbiased for 0.2. One measurement replicate is 50
/// independent trials; the interval is `mean +- t(0.975, 49) sd / sqrt(50)` of their estimates
/// (iid with finite variance), scored at 0.2 at the nominal level 0.95. This replaces the
/// single-seed claim that the mean of 400 estimates lay within 0.016 of 0.2.
#[doc = "antecedent-measurement-group 2612 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn epsilon_greedy_contrast_is_unbiased_over_repeated_trials() {
    let mut tally =
        CoverageTally::new("epsilon_greedy_contrast_is_unbiased_over_repeated_trials", LEVEL);
    let intervals = map_replicates(n_sim(), |rep| {
        let fits = trials(0xAD_A971_0000, rep)?;
        t_interval(&fits.iter().map(|f| f.0).collect::<Vec<_>>())
    });
    for interval in intervals {
        if interval.is_none() {
            tally.skip();
            continue;
        }
        tally.record(interval, ARMS[1] - ARMS[0]);
    }
    tally.assert();
}

/// Calibration of the reported variance of the same contrast: the mean reported variance over
/// the empirical variance of the estimates is 1 up to sampling error. One measurement
/// replicate is `B = 50` independent trials with estimates `e_i` and reported variances `v_i`;
/// the ratio is `mean(v) / s^2(e)`. Its relative variance is, to first order and ignoring the
/// small covariance between `v` and `e`, `2 / (B - 1)` (the sample variance of `B` roughly
/// normal estimates) plus `cv(v)^2 / B` (the mean of the `v_i`, `cv` their own coefficient of
/// variation over the replicate). The interval is `ratio * (1 +- 1.96 sqrt(2 / (B - 1) +
/// cv^2 / B))`, scored at 1 at the nominal level 0.95. This replaces the single-seed claim that
/// the ratio over 400 trials lay in `0.8..1.25`.
#[doc = "antecedent-measurement-group 2613 once"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn epsilon_greedy_reported_variance_matches_the_empirical_variance() {
    let mut tally = CoverageTally::new(
        "epsilon_greedy_reported_variance_matches_the_empirical_variance",
        LEVEL,
    );
    let b = TRIALS as f64;
    let intervals = map_replicates(n_sim(), |rep| {
        let fits = trials(0xAD_A972_0000, rep)?;
        let mean_e = fits.iter().map(|f| f.0).sum::<f64>() / b;
        let s2 = fits.iter().map(|f| (f.0 - mean_e).powi(2)).sum::<f64>() / (b - 1.0);
        let mean_v = fits.iter().map(|f| f.1).sum::<f64>() / b;
        let var_v = fits.iter().map(|f| (f.1 - mean_v).powi(2)).sum::<f64>() / (b - 1.0);
        if !(s2 > 0.0 && mean_v > 0.0) {
            return None;
        }
        let ratio = mean_v / s2;
        let relative = (2.0 / (b - 1.0) + var_v / (mean_v * mean_v) / b).sqrt();
        let half = Z95 * relative * ratio;
        Some((ratio - half, ratio + half))
    });
    for interval in intervals {
        if interval.is_none() {
            tally.skip();
            continue;
        }
        tally.record(interval, 1.0);
    }
    tally.assert();
}
