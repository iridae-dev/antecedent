//! Decision reliability through the public compiled routes against the same independent truth
//! the kernel tests use: hand arithmetic on alternating `mean +/- 1` and enumerated 0/1 series,
//! the closed form `Phi(1 / sqrt(2 (1 - rho)))` for two Gaussian candidates, the AR(1)
//! autocorrelation time, the exact expected maximum of Gaussian noise, and a known optimum.
//!
//! Each test reaches a facade route (`antecedent::analysis::decision_reliability_programs`,
//! `antecedent::analysis::input_decision_programs`, `antecedent::analysis::decision_reliability`)
//! and never the kernel. The routes return plain data, so each test names the unit its
//! assertions are about.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, ConfidenceSetBasis,
    DecisionDraws, DerivedStanding, DrawSegment, Functional, IntervalRequest, KnownOptimumDesign,
    NoiseCoupling, NumericalIntervalMethod, ProbabilityQuantity, PublishedRoute, RankingRequest,
    ReliabilityRequest, SourceParadigm, SourceUncertainty, StreamId, StreamPurpose, ValidationKind,
    ValidationPlan, WithinStreamDependence, publish_derived_route,
};
use antecedent::analysis::decision_reliability_programs::{
    compile_decision_reliability_derivation, sampled_decision_estimate,
    selection_aware_winners_curse,
};
use antecedent::analysis::input_decision_programs::compile_decision_draws_ranking;
use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    McEstimate, NoiseDependence, StandardErrorMethod, simulate_selection_draws,
};
use antecedent_kernels::{NORMAL_Q975, norm_cdf, norm_inv, standard_normal};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

/// Upper-tail critical value at one-sided tail mass `tail`.
fn z(tail: f64) -> f64 {
    -norm_inv(tail)
}

/// `mean + 1, mean - 1, ...` over `n` draws (`n` even): sample mean `mean`, sample variance
/// `n / (n - 1)`, so the standard error of the mean is `sqrt(1 / (n - 1))`.
fn alternating(mean: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| mean + if i % 2 == 0 { 1.0 } else { -1.0 }).collect()
}

fn se_alternating(n: usize) -> f64 {
    (1.0 / (n as f64 - 1.0)).sqrt()
}

fn carrier_of(
    columns: &[(String, Vec<f64>)],
    purpose: StreamPurpose,
    coupling: CandidateCoupling,
) -> DecisionDraws {
    let n = columns[0].1.len();
    let shared = DrawSegment::whole(StreamId::new(555, purpose, 0, "shared"), n);
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "test".into(),
        source: SourceParadigm::KnownLaw,
        coupling,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: columns
            .iter()
            .map(|(id, utilities)| CandidateDraws {
                id: id.clone(),
                utilities: utilities.clone(),
                segment: if coupling == CandidateCoupling::SharedSimulation {
                    shared.clone()
                } else {
                    DrawSegment::whole(StreamId::new(555, purpose, 0, id), n)
                },
            })
            .collect(),
    }
}

fn independent(columns: &[(&str, Vec<f64>)], purpose: StreamPurpose) -> DecisionDraws {
    let owned: Vec<(String, Vec<f64>)> =
        columns.iter().map(|(id, u)| ((*id).to_owned(), u.clone())).collect();
    carrier_of(&owned, purpose, CandidateCoupling::DeclaredIndependent)
}

fn three(n: usize) -> DecisionDraws {
    independent(
        &[("A", alternating(10.0, n)), ("B", alternating(9.9, n)), ("C", alternating(0.0, n))],
        StreamPurpose::Selection,
    )
}

fn routed_unit(view: &antecedent::planner::PlanView) -> String {
    view.unit_support().expect("the route is bound to a unit").unit().to_owned()
}

#[test]
fn compiled_derivation_with_many_candidates_publishes_the_marginal_bonferroni_set() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.decision_reliability_optimality_confidence_set"
    );
    // 70 candidates: 69 at zero and one at ten, past the paired-comparison cap.
    let mut columns: Vec<(String, Vec<f64>)> =
        (0..69).map(|j| (format!("c{j:02}"), alternating(0.0, 100))).collect();
    columns.push(("c69".to_owned(), alternating(10.0, 100)));
    let draws =
        carrier_of(&columns, StreamPurpose::Selection, CandidateCoupling::DeclaredIndependent);
    let ctx = ctx();
    let program = compile_decision_reliability_derivation(
        draws,
        None,
        ReliabilityRequest::expected_utility(),
        IntervalRequest::marginal(0.95),
        &ctx,
    )
    .unwrap();
    let derived = program.execute(&ctx).unwrap();
    let set = &derived.selection.confidence_set;
    assert_eq!(set.basis, ConfidenceSetBasis::MarginalBonferroni);
    // Two-sided Bonferroni over 70: tail 0.05 / 140. 10 - 3.4 * 0.1005 lies above
    // 0 + 3.4 * 0.1005, so only the dominant candidate remains.
    assert!((set.critical_value - z(0.05 / 140.0)).abs() < 1e-9);
    assert_eq!(set.members, vec!["c69".to_owned()]);
    assert_eq!(set.excluded.len(), 69);
    assert!(publish_derived_route(&derived, PublishedRoute::OptimalityConfidenceSet).is_ok());
}

#[test]
fn compiled_derivation_publishes_the_wilson_ranking_interval_at_the_effective_sample_size() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_reliability_derivation");
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.decision_reliability_ranking_probability_interval"
    );
    // A beats B in exactly 50 of 100 draws with no ties: every probability is 1/2 and the
    // iid series has effective sample size 100.
    let n = 100;
    let a: Vec<f64> = (0..n).map(|i| if i < 50 { 1.0 } else { 0.0 }).collect();
    let b: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
    let draws = carrier_of(
        &[("A".to_owned(), a), ("B".to_owned(), b)],
        StreamPurpose::Selection,
        CandidateCoupling::SharedSimulation,
    );
    let request = ReliabilityRequest {
        ranking: Some(RankingRequest {
            baseline: Some("B".into()),
            top_k: vec![],
            batch_plan: BatchPlan::SquareRoot,
        }),
        ..ReliabilityRequest::expected_utility()
    };
    let ctx = ctx();
    let program = compile_decision_reliability_derivation(
        draws,
        None,
        request,
        IntervalRequest::marginal(0.95),
        &ctx,
    )
    .unwrap();
    let derived = program.execute(&ctx).unwrap();
    assert_eq!(derived.standing, DerivedStanding::DerivedNotMeasured);
    // Wilson, p = 0.5, n = 100, z = 1.959964: centre 0.5, half-width 0.09617.
    let best = derived
        .numerical
        .probabilities
        .iter()
        .find(|p| p.id == "A" && p.quantity == ProbabilityQuantity::Best)
        .unwrap();
    assert_eq!(best.interval.method, NumericalIntervalMethod::WilsonEffectiveSample);
    assert!((best.interval.effective_sample_size - 100.0).abs() < 1e-12);
    assert!((best.interval.lower - 0.403_83).abs() < 1e-4, "{}", best.interval.lower);
    assert!((best.interval.upper - 0.596_17).abs() < 1e-4, "{}", best.interval.upper);
    let versus = derived
        .numerical
        .probabilities
        .iter()
        .find(|p| p.id == "A" && p.quantity == ProbabilityQuantity::BetterThanBaseline)
        .unwrap();
    assert!((versus.interval.lower - best.interval.lower).abs() < 1e-12);
    // Wald interval of the expected utility: se = sqrt(0.25 * 100 / 99 / 100).
    let se = (0.25_f64 * 100.0 / 99.0 / 100.0).sqrt();
    let utility = derived.numerical.utilities.iter().find(|u| u.id == "A").unwrap();
    assert_eq!(utility.interval.method, NumericalIntervalMethod::WaldNormal);
    assert!((utility.interval.lower - (0.5 - NORMAL_Q975 * se)).abs() < 1e-9);
    assert!((utility.interval.upper - (0.5 + NORMAL_Q975 * se)).abs() < 1e-9);
    assert_eq!(derived.source, SourceUncertainty::KnownLaw);
    // The published ranking-probability route carries its calibration slot.
    assert!(publish_derived_route(&derived, PublishedRoute::RankingProbability).is_ok());
}

#[test]
fn compiled_ranking_of_two_gaussian_candidates_matches_the_exact_probability() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_draws_ranking");
    // A ~ N(1, 1), B ~ N(0, 1): P(A > B) = Phi(1 / sqrt(2 (1 - rho))).
    let n = 20_000;
    let ctx = ctx();
    for rho in [0.0_f64, 0.75] {
        let design = KnownOptimumDesign {
            true_means: vec![1.0, 0.0],
            noise_sd: 1.0,
            n_draws: n,
            coupling: NoiseCoupling::SharedStream { correlation: rho },
        };
        let draws = simulate_selection_draws(
            &design,
            &StreamId::new(20_240, StreamPurpose::Selection, 3, "test_stream"),
        )
        .unwrap();
        let request = RankingRequest {
            baseline: Some("c00001".into()),
            top_k: vec![],
            batch_plan: BatchPlan::SquareRoot,
        };
        let program = compile_decision_draws_ranking(draws, request, &ctx).unwrap();
        assert_eq!(routed_unit(&program.plan_view()), "propagation_chain.decision_draws_ranking");
        let report = program.execute(&ctx).unwrap();
        let exact = norm_cdf(1.0 / (2.0 * (1.0 - rho)).sqrt());
        let a = report.statements.iter().find(|s| s.id == "c00000").unwrap();
        let versus = a.probability_better_than_baseline.unwrap();
        // Predeclared band: four reported standard errors; the reported standard error agrees
        // with the Bernoulli value sqrt(p (1 - p) / n) within 5%.
        let theory_se = (exact * (1.0 - exact) / n as f64).sqrt();
        assert!((versus.value - exact).abs() < 4.0 * versus.standard_error, "rho={rho}");
        assert!((versus.standard_error / theory_se - 1.0).abs() < 0.05, "rho={rho}");
        assert!((versus.effective_sample_size - n as f64).abs() < 1e-9);
        assert_eq!(versus.method, StandardErrorMethod::IidSampleVariance);
        // With two candidates the best probability is the same event.
        assert!((a.probability_best.value - versus.value).abs() < 1e-12);
    }
}

#[test]
fn sampled_decision_route_recovers_the_autocorrelation_time_of_an_ar1_stream() {
    antecedent::evidence_unit!("capability", "propagation_chain.decision_reliability_assessment");
    // AR(1), phi = 0.9: ESS = n (1 - phi) / (1 + phi) = n / 19; the variance of the mean is
    // sigma^2 (1 + phi) / ((1 - phi) n) with sigma^2 = 1 / (1 - phi^2).
    let (phi, n) = (0.9_f64, 200_000);
    let mut rng = StreamId::new(20_240, StreamPurpose::Source, 11, "test_stream").rng();
    let stationary_sd = (1.0 / (1.0 - phi * phi)).sqrt();
    let mut previous = stationary_sd * standard_normal(&mut rng);
    let values: Vec<f64> = (0..n)
        .map(|_| {
            previous = phi * previous + standard_normal(&mut rng);
            previous
        })
        .collect();
    let ctx = ctx();
    let route = |dependence| {
        sampled_decision_estimate(
            &values,
            None,
            dependence,
            BatchPlan::SquareRoot,
            &Functional::ExpectedUtility,
            &ctx,
        )
        .unwrap()
        .estimate
    };
    let dependent = route(WithinStreamDependence::Autocorrelated);
    let naive = route(WithinStreamDependence::Independent);
    let sigma2 = 1.0 / (1.0 - phi * phi);
    let theory_se = (sigma2 * (1.0 + phi) / ((1.0 - phi) * f64::from(n))).sqrt();
    let theory_ess = f64::from(n) * (1.0 - phi) / (1.0 + phi);
    // Predeclared 20% band: about 447 batches give the batch variance a relative standard
    // error near 7%, so the band is near three of them.
    assert!((dependent.standard_error / theory_se - 1.0).abs() < 0.20);
    assert!((dependent.effective_sample_size / theory_ess - 1.0).abs() < 0.20);
    assert!(matches!(dependent.method, StandardErrorMethod::BatchMeans { .. }));
    // Ignoring the dependence understates the error by about sqrt(19).
    assert!(dependent.standard_error > 3.0 * naive.standard_error);
    assert!((naive.effective_sample_size - f64::from(n)).abs() < 1e-9);
}

#[test]
fn selection_correction_route_selects_a_clear_optimum_and_bounds_below_its_true_value() {
    antecedent::evidence_unit!(
        "capability",
        "design_based.decision_reliability_selection_aware_evaluation"
    );
    let ctx = ctx();
    // Hand value: E max of two independent N(0, 1) = 1 / sqrt(pi).
    let unit_se = McEstimate {
        value: 0.0,
        standard_error: 1.0,
        effective_sample_size: 100.0,
        n_draws: 100,
        method: StandardErrorMethod::IidSampleVariance,
    };
    let two = [unit_se, unit_se];
    let exact =
        selection_aware_winners_curse(&two, 2, NoiseDependence::IndependentStreams, 0.0, &ctx)
            .unwrap();
    assert!((exact.bound - 1.0 / std::f64::consts::PI.sqrt()).abs() < 1e-8);
    assert!((exact.union_bound - (2.0 * 2.0_f64.ln()).sqrt()).abs() < 1e-12);

    // Known optimum: candidate 7 leads by 1.0 against a per-estimate error of 0.05.
    let mut means = vec![0.0; 12];
    means[7] = 1.0;
    let design = KnownOptimumDesign {
        true_means: means,
        noise_sd: 1.0,
        n_draws: 400,
        coupling: NoiseCoupling::SharedStream { correlation: 0.5 },
    };
    let reps = 100_u64;
    let (mut in_sample_bias, mut adjusted_bias) = (0.0, 0.0);
    for replicate in 0..reps {
        let draws = simulate_selection_draws(
            &design,
            &StreamId::new(5, StreamPurpose::Selection, replicate, "known_optimum"),
        )
        .unwrap();
        let estimates: Vec<McEstimate> = draws
            .candidates
            .iter()
            .map(|candidate| {
                sampled_decision_estimate(
                    &candidate.utilities,
                    None,
                    WithinStreamDependence::Independent,
                    BatchPlan::SquareRoot,
                    &Functional::ExpectedUtility,
                    &ctx,
                )
                .unwrap()
                .estimate
            })
            .collect();
        let (selected, in_sample) = estimates
            .iter()
            .enumerate()
            .map(|(index, e)| (index, e.value))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(selected, 7, "the clear optimum is selected in every replicate");
        let bound = selection_aware_winners_curse(
            &estimates,
            12,
            NoiseDependence::Unassessed,
            in_sample,
            &ctx,
        )
        .unwrap();
        assert!((bound.in_sample_value - in_sample).abs() < 1e-15);
        assert!((bound.adjusted_value - (in_sample - bound.bound)).abs() < 1e-12);
        in_sample_bias += in_sample - 1.0;
        adjusted_bias += bound.adjusted_value - 1.0;
    }
    // With selection certain the in-sample bias is the error of one estimate: mean 0,
    // standard error 0.005, so the predeclared band is 0.02.
    assert!((in_sample_bias / reps as f64).abs() < 0.02);
    // The adjusted value is a lower bound on the selected candidate's expected value (1.0).
    assert!(adjusted_bias / reps as f64 <= 0.02);
}

#[test]
fn compiled_derivation_publishes_the_held_out_interval_from_the_independent_stream() {
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.decision_reliability_selection_corrected_interval"
    );
    let selection = three(100);
    let validation = independent(
        &[("A", alternating(9.8, 100)), ("B", alternating(9.9, 100)), ("C", alternating(0.0, 100))],
        StreamPurpose::Validation,
    );
    let request = ReliabilityRequest {
        validation: ValidationPlan::ProvidedStream {
            kind: ValidationKind::IndependentSimulationStream,
            gap: 0,
        },
        ..ReliabilityRequest::expected_utility()
    };
    let ctx = ctx();
    let program = compile_decision_reliability_derivation(
        selection,
        Some(validation),
        request,
        IntervalRequest::marginal(0.95),
        &ctx,
    )
    .unwrap();
    let derived = program.execute(&ctx).unwrap();
    let corrected = derived.selection.corrected.as_ref().unwrap();
    let held = corrected.held_out.unwrap();
    let se = se_alternating(100);
    assert!((held.estimate - 9.8).abs() < 1e-12);
    assert!((held.lower - (9.8 - NORMAL_Q975 * se)).abs() < 1e-9);
    assert!((held.upper - (9.8 + NORMAL_Q975 * se)).abs() < 1e-9);
    // The in-sample value (10) lies above the held-out one: realized optimism 0.2.
    assert!(corrected.in_sample > held.estimate);
    assert!(publish_derived_route(&derived, PublishedRoute::SelectionCorrectedInterval).is_ok());
}
