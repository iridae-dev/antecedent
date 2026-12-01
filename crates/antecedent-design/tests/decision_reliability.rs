//! Decision reliability against closed-form, enumerated and known-optimum truth.
//!
//! Every tolerance is predeclared next to the assertion it guards and is derived from
//! the effective sample size of the quantity (a multiple of its theoretical standard
//! error), never tuned to an observed value. All simulation runs at fixed seeds.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    BatchPlan, DecisionDraws, Functional, KnownOptimumDesign, NoiseCoupling,
    PairCoupling, RankingRequest, ReliabilityRequest, RiskTail, SelectionStatus, SelectionUncertainty,
    StandardErrorMethod, StreamId, StreamPurpose,
    ValidationKind, ValidationPlan, WithinStreamDependence, assess, estimate,
    estimate_difference, rank, simulate_replicate, simulate_selection_draws, winners_curse_bound,
};
use antecedent_kernels::{norm_cdf, norm_inv, norm_pdf, standard_normal};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn stream(purpose: StreamPurpose, replicate: u64) -> StreamId {
    StreamId::new(20_240, purpose, replicate, "test_stream")
}

fn gaussian_pair(rho: f64, n: usize, coupling_separate: bool) -> DecisionDraws {
    let design = KnownOptimumDesign {
        true_means: vec![1.0, 0.0],
        noise_sd: 1.0,
        n_draws: n,
        coupling: if coupling_separate {
            NoiseCoupling::SeparateStreams
        } else {
            NoiseCoupling::SharedStream { correlation: rho }
        },
    };
    simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 3)).unwrap()
}

// ---- exact enumerated ranking truth ------------------------------------------------

#[test]
fn two_gaussian_candidates_match_the_exact_probability_within_the_ess_band() {
    // A ~ N(1, 1), B ~ N(0, 1): P(A > B) = Phi(1 / sqrt(2 (1 - rho))).
    let n = 20_000;
    for rho in [0.0_f64, 0.75] {
        let draws = gaussian_pair(rho, n, false);
        let exact = norm_cdf(1.0 / (2.0 * (1.0 - rho)).sqrt());
        let request = RankingRequest {
            baseline: Some("c00001".into()),
            top_k: vec![],
            batch_plan: BatchPlan::SquareRoot,
        };
        let report = rank(&draws, &request, &ctx()).unwrap();
        let a = report.statements.iter().find(|s| s.id == "c00000").unwrap();
        let versus = a.probability_better_than_baseline.unwrap();
        // Predeclared band: four reported standard errors; the reported standard error
        // itself must agree with the Bernoulli value sqrt(p (1 - p) / n) within 5%.
        let theory_se = (exact * (1.0 - exact) / n as f64).sqrt();
        assert!((versus.value - exact).abs() < 4.0 * versus.standard_error, "rho={rho}");
        assert!((versus.standard_error / theory_se - 1.0).abs() < 0.05, "rho={rho}");
        assert!((versus.effective_sample_size - n as f64).abs() < 1e-9);
        assert_eq!(versus.method, StandardErrorMethod::IidSampleVariance);
        // With two candidates the best probability is the same event.
        assert!((a.probability_best.value - versus.value).abs() < 1e-12);
    }
}

// ---- common random numbers and effective sample size --------------------------------

#[test]
fn shared_stream_difference_variance_is_smaller_and_matches_one_minus_rho() {
    let n = 20_000;
    let rho = 0.8;
    let functional = Functional::ExpectedUtility;
    let plan = BatchPlan::SquareRoot;
    let dependence = WithinStreamDependence::Independent;
    let shared = gaussian_pair(rho, n, false);
    let separate = gaussian_pair(0.0, n, true);
    let diff = |draws: &DecisionDraws, coupling| {
        estimate_difference(
            &draws.candidates[0].utilities,
            &draws.candidates[1].utilities,
            None,
            dependence,
            plan,
            &functional,
            coupling,
        )
        .unwrap()
    };
    let crn = diff(&shared, PairCoupling::SharedStream);
    let independent = diff(&separate, PairCoupling::IndependentStreams);
    // Theory: Var(mean difference) = 2 (1 - rho) / n with CRN, 2 / n without.
    let se_crn = (2.0 * (1.0 - rho) / n as f64).sqrt();
    let se_independent = (2.0 / n as f64).sqrt();
    assert!((crn.standard_error / se_crn - 1.0).abs() < 0.05);
    assert!((independent.standard_error / se_independent - 1.0).abs() < 0.05);
    assert!(crn.standard_error < 0.5 * independent.standard_error);
    // The design effect is the variance ratio, 1 - rho, and the implied correlation rho.
    let ratio = crn.variance_ratio_vs_independent.unwrap();
    assert!((ratio - (1.0 - rho)).abs() < 0.04, "ratio {ratio}");
    assert!((crn.implied_correlation.unwrap() - rho).abs() < 0.04);
    assert!(independent.variance_ratio_vs_independent.is_none());
    // Effective sample size of the paired series is n; independent streams add variances.
    assert!((crn.effective_sample_size.unwrap() - n as f64).abs() < 1e-9);
    assert!((independent.effective_sample_size.unwrap() / n as f64 - 1.0).abs() < 0.06);
    // The shared simulation is accounted as one stream; separate streams as two.
    let shared_report =
        assess(&shared, None, &ReliabilityRequest::expected_utility(), &ctx()).unwrap();
    let separate_report =
        assess(&separate, None, &ReliabilityRequest::expected_utility(), &ctx()).unwrap();
    assert!(shared_report.monte_carlo_error.streams.shared_noise);
    assert_eq!(shared_report.monte_carlo_error.streams.distinct_streams, 1);
    assert!(!separate_report.monte_carlo_error.streams.shared_noise);
    assert_eq!(separate_report.monte_carlo_error.streams.distinct_streams, 2);
}

fn ar1(phi: f64, n: usize, seed_stream: &StreamId) -> Vec<f64> {
    let mut rng = seed_stream.rng();
    let stationary_sd = (1.0 / (1.0 - phi * phi)).sqrt();
    let mut previous = stationary_sd * standard_normal(&mut rng);
    (0..n)
        .map(|_| {
            previous = phi * previous + standard_normal(&mut rng);
            previous
        })
        .collect()
}

#[test]
fn batch_means_recovers_the_autocorrelation_time_of_an_ar1_stream() {
    // AR(1), phi = 0.9: ESS = n (1 - phi) / (1 + phi) = n / 19; the variance of the
    // mean is sigma^2 (1 + phi) / ((1 - phi) n) with sigma^2 = 1 / (1 - phi^2).
    let (phi, n) = (0.9_f64, 200_000);
    let values = ar1(phi, n, &stream(StreamPurpose::Source, 11));
    let plan = BatchPlan::SquareRoot;
    let dependent = estimate(
        &values,
        None,
        WithinStreamDependence::Autocorrelated,
        plan,
        &Functional::ExpectedUtility,
    )
    .unwrap()
    .estimate;
    let naive = estimate(
        &values,
        None,
        WithinStreamDependence::Independent,
        plan,
        &Functional::ExpectedUtility,
    )
    .unwrap()
    .estimate;
    let sigma2 = 1.0 / (1.0 - phi * phi);
    let theory_se = (sigma2 * (1.0 + phi) / ((1.0 - phi) * n as f64)).sqrt();
    let theory_ess = n as f64 * (1.0 - phi) / (1.0 + phi);
    // Predeclared 20% band: with ~447 batches the batch-variance estimate has relative
    // standard error about sqrt(2 / 447) = 7%, so the band is near three of them.
    assert!((dependent.standard_error / theory_se - 1.0).abs() < 0.20);
    assert!((dependent.effective_sample_size / theory_ess - 1.0).abs() < 0.20);
    assert!(matches!(dependent.method, StandardErrorMethod::BatchMeans { .. }));
    // Ignoring the dependence understates the error by about sqrt(19).
    assert!(dependent.standard_error > 3.0 * naive.standard_error);
    assert!((naive.effective_sample_size - n as f64).abs() < 1e-9);
}

#[test]
fn importance_weights_use_kish_ess_and_the_self_normalized_delta_method() {
    // Weights 1 (even draws) and 3 (odd draws); utility 0 on even, 1 on odd draws.
    let n = 1_000;
    let weights: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 3.0 }).collect();
    let values: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 2 == 1))).collect();
    let got = estimate(
        &values,
        Some(&weights),
        WithinStreamDependence::Independent,
        BatchPlan::SquareRoot,
        &Functional::ExpectedUtility,
    )
    .unwrap()
    .estimate;
    // Weighted mean 3 / 4; sum w^2 (y - m)^2 = 500 (0.5625) + 500 (9)(0.0625) = 562.5;
    // sum w = 2000; Kish ESS = (2000)^2 / (500 + 500 * 9) = 800.
    assert!((got.value - 0.75).abs() < 1e-12);
    assert!((got.standard_error - 562.5_f64.sqrt() / 2_000.0).abs() < 1e-12);
    assert!((got.effective_sample_size - 800.0).abs() < 1e-9);
    assert_eq!(got.method, StandardErrorMethod::SelfNormalizedWeights);
    // No weighted order-statistic or influence-function error is supported.
    for functional in
        [Functional::Quantile { p: 0.5 }, Functional::Cvar { alpha: 0.25, tail: RiskTail::Lower }]
    {
        let err = estimate(
            &values,
            Some(&weights),
            WithinStreamDependence::Independent,
            BatchPlan::SquareRoot,
            &functional,
        )
        .unwrap_err();
        assert_eq!(err.reason_code(), "route_not_supported");
    }
}

// ---- risk measures ------------------------------------------------------------------

fn standard_normal_draws(n: usize, replicate: u64) -> Vec<f64> {
    let mut rng = stream(StreamPurpose::Source, replicate).rng();
    (0..n).map(|_| standard_normal(&mut rng)).collect()
}

/// Asymptotic standard error of the lower-tail `CVaR` estimator for a standard normal:
/// `sd(min(U, q)) / (alpha * sqrt(n))`, with the moments of `min(U, q)` in closed form.
fn cvar_theory_se(alpha: f64, n: usize) -> f64 {
    let q = norm_inv(alpha);
    let phi = norm_pdf(q);
    let m1 = q * (1.0 - alpha) - phi;
    let m2 = alpha - q * phi + q * q * (1.0 - alpha);
    (m2 - m1 * m1).sqrt() / (alpha * (n as f64).sqrt())
}

#[test]
fn cvar_of_a_known_normal_has_the_influence_function_standard_error() {
    let (alpha, n) = (0.1, 200_000);
    let draws = standard_normal_draws(n, 5);
    let lower = estimate(
        &draws,
        None,
        WithinStreamDependence::Independent,
        BatchPlan::SquareRoot,
        &Functional::Cvar { alpha, tail: RiskTail::Lower },
    )
    .unwrap()
    .estimate;
    // CVaR_alpha of N(0, 1) = -phi(Phi^{-1}(alpha)) / alpha.
    let truth = -norm_pdf(norm_inv(alpha)) / alpha;
    let theory_se = cvar_theory_se(alpha, n);
    assert!((lower.value - truth).abs() < 4.0 * theory_se, "{} vs {truth}", lower.value);
    assert!((lower.standard_error / theory_se - 1.0).abs() < 0.03);
    assert_eq!(lower.method, StandardErrorMethod::InfluenceFunction);
    // The upper tail of N(0, 1) mirrors the lower tail.
    let upper = estimate(
        &draws,
        None,
        WithinStreamDependence::Independent,
        BatchPlan::SquareRoot,
        &Functional::Cvar { alpha, tail: RiskTail::Upper },
    )
    .unwrap()
    .estimate;
    assert!((upper.value + truth).abs() < 4.0 * theory_se);
    assert!((upper.standard_error / theory_se - 1.0).abs() < 0.05);
}

#[test]
fn cvar_standard_error_matches_the_across_seed_spread() {
    // 120 independent replicates of n = 2000: the mean reported standard error must
    // equal the empirical standard deviation of the estimator. With 120 replicates the
    // empirical sd has relative standard error 1/sqrt(2 * 119) = 6.5%; the band is 20%.
    let (alpha, n, reps) = (0.1, 2_000, 120);
    let mut values = Vec::new();
    let mut ses = Vec::new();
    for replicate in 0..reps {
        let draws = standard_normal_draws(n, 1_000 + replicate);
        let e = estimate(
            &draws,
            None,
            WithinStreamDependence::Independent,
            BatchPlan::SquareRoot,
            &Functional::Cvar { alpha, tail: RiskTail::Lower },
        )
        .unwrap()
        .estimate;
        values.push(e.value);
        ses.push(e.standard_error);
    }
    let mean = values.iter().sum::<f64>() / reps as f64;
    let empirical =
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (reps as f64 - 1.0)).sqrt();
    let reported = ses.iter().sum::<f64>() / reps as f64;
    assert!((reported / empirical - 1.0).abs() < 0.20, "{reported} vs {empirical}");
}

#[test]
fn maritz_jarrett_quantile_error_matches_the_normal_theory_value() {
    // The bootstrap standard error of a sample quantile converges at the slow rate
    // n^(-1/4) (relative error near 5% here), so the band is 25%; the formula itself is
    // pinned exactly by the enumerated-bootstrap test beside the implementation.
    let n = 200_001;
    let draws = standard_normal_draws(n, 9);
    for p in [0.5_f64, 0.9] {
        let e = estimate(
            &draws,
            None,
            WithinStreamDependence::Independent,
            BatchPlan::SquareRoot,
            &Functional::Quantile { p },
        )
        .unwrap()
        .estimate;
        let q = norm_inv(p);
        let theory_se = (p * (1.0 - p)).sqrt() / (norm_pdf(q) * (n as f64).sqrt());
        assert!((e.value - q).abs() < 4.0 * theory_se, "p={p}");
        assert!((e.standard_error / theory_se - 1.0).abs() < 0.25, "p={p}");
        assert_eq!(e.method, StandardErrorMethod::MaritzJarrett);
    }
}

// ---- selection: winner's curse with a known true optimum ----------------------------

#[test]
fn a_clear_optimum_is_selected_and_its_in_sample_value_is_nearly_unbiased() {
    let mut means = vec![0.0; 12];
    means[7] = 1.0;
    let design = KnownOptimumDesign {
        true_means: means,
        noise_sd: 1.0,
        n_draws: 400,
        coupling: NoiseCoupling::SharedStream { correlation: 0.5 },
    };
    let reps = 100_u64;
    let (mut correct, mut in_sample, mut held_out) = (0_u64, 0.0, 0.0);
    for replicate in 0..reps {
        let outcome = simulate_replicate(&design, 5, replicate, &ctx()).unwrap();
        assert_eq!(outcome.true_optimum_index, 7);
        correct += u64::from(outcome.selection_correct);
        in_sample += outcome.in_sample_bias;
        held_out += outcome.held_out_bias;
    }
    // The optimum leads by 1.0 against a per-estimate error of 0.05: 20 sigma.
    assert_eq!(correct, reps);
    // With selection certain the bias is the error of one estimate: mean 0, se 0.005.
    assert!((in_sample / reps as f64).abs() < 0.02);
    assert!((held_out / reps as f64).abs() < 0.02);
}

#[test]
fn sample_splitting_selects_on_one_segment_and_validates_on_a_disjoint_one() {
    let design = KnownOptimumDesign {
        true_means: vec![0.0; 10],
        noise_sd: 1.0,
        n_draws: 200,
        coupling: NoiseCoupling::SharedStream { correlation: 0.0 },
    };
    let request = ReliabilityRequest {
        validation: ValidationPlan::SplitSelectionDraws { selection_fraction: 0.5, gap: 10 },
        ..ReliabilityRequest::expected_utility()
    };
    let reps = 200_u64;
    let (mut in_sample, mut held_out) = (0.0, 0.0);
    for replicate in 0..reps {
        let draws = simulate_selection_draws(&design, &stream(StreamPurpose::Selection, replicate))
            .unwrap();
        let report = assess(&draws, None, &request, &ctx()).unwrap();
        let SelectionUncertainty::Selected(assessment) = &report.selection_uncertainty else {
            panic!("a selection was made");
        };
        assert_eq!(assessment.status, SelectionStatus::SampleSplitValidated);
        let held = assessment.held_out.as_ref().unwrap();
        let record = &held.record;
        assert_eq!(record.kind, ValidationKind::SplitOfSelectionStream);
        assert_eq!(record.selection_segments.len(), 1);
        let selection = &record.selection_segments[0];
        assert_eq!((selection.start, selection.len), (0, 100));
        assert_eq!((record.validation_segment.start, record.validation_segment.len), (110, 90));
        assert_eq!(selection.stream, record.validation_segment.stream);
        in_sample += assessment.in_sample.value;
        held_out += held.held_out.estimate.value;
    }
    // True utility is 0 for every candidate. Selection on 100 draws: E max of ten
    // N(0, 0.1^2) = 1.5388 * 0.1 = 0.154 (se of the mean 0.0035); validation on 90
    // independent draws is unbiased (se 0.1 / sqrt(0.9 * 200) = 0.0075 per mean).
    let r = reps as f64;
    assert!((0.13..=0.18).contains(&(in_sample / r)), "in-sample {}", in_sample / r);
    assert!((held_out / r).abs() < 0.035, "held-out {}", held_out / r);
}

#[test]
fn winners_curse_bound_uses_the_search_record_count_and_the_dependence() {
    let se = |s: f64| antecedent_design::decision_reliability::McEstimate {
        value: 0.0,
        standard_error: s,
        effective_sample_size: 100.0,
        n_draws: 100,
        method: StandardErrorMethod::IidSampleVariance,
    };
    let two = [se(1.0), se(1.0)];
    let independent = winners_curse_bound(
        &two,
        2,
        antecedent_design::decision_reliability::NoiseDependence::IndependentStreams,
        0.0,
    )
    .unwrap();
    // E max of two N(0, 1) = 1 / sqrt(pi).
    let exact = 1.0 / std::f64::consts::PI.sqrt();
    assert!((independent.bound - exact).abs() < 1e-8);
    assert!((independent.union_bound - (2.0 * 2.0_f64.ln()).sqrt()).abs() < 1e-12);
    // Without a dependence statement only the dependence-free union bound is valid.
    let unassessed = winners_curse_bound(
        &two,
        2,
        antecedent_design::decision_reliability::NoiseDependence::Unassessed,
        0.0,
    )
    .unwrap();
    assert!((unassessed.bound - unassessed.union_bound).abs() < 1e-12);
    assert!(unassessed.bound > independent.bound);
    // A nonnegative covariance in the observed sample does not establish the
    // population covariance ordering required by Sudakov-Fernique. Keep the
    // empirical diagnostic, but use the dependence-free bound.
    let sample_positive = winners_curse_bound(
        &two,
        2,
        antecedent_design::decision_reliability::NoiseDependence::SampleCovariancesNonNegative,
        0.0,
    )
    .unwrap();
    assert_eq!(
        sample_positive.bound_kind,
        antecedent_design::decision_reliability::BoundKind::UnionBound
    );
    assert!((sample_positive.bound - sample_positive.union_bound).abs() < 1e-12);
    // 100 candidates were considered though two are retained: the bound grows and the
    // padding is reported.
    let padded = winners_curse_bound(
        &two,
        100,
        antecedent_design::decision_reliability::NoiseDependence::IndependentStreams,
        0.0,
    )
    .unwrap();
    assert_eq!(padded.padded_candidates, 98);
    assert!((padded.bound - 2.507_593_596_6).abs() < 1e-6, "E max of 100 normals");
    assert!((padded.adjusted_value + padded.bound).abs() < 1e-12);
}

// ---- adaptive generation and dependence refusals ------------------------------------

// ---- the three components stay separate; unsupported routes ------------------------------

// ---- artifact -----------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

