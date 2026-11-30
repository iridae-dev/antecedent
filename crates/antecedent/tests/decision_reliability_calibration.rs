//! Point records for decision-reliability quantities whose fixtures already pin a value.
//!
//! The ranking probabilities are the enumerated four-state law. The winners-curse bound is
//! the expected maximum of two standard normals. The Wilson endpoints are the hand interval
//! at probability 1/2 and effective size 100.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::decision_reliability_programs::compile_decision_reliability_derivation;
use antecedent::analysis::input_decision_programs::compile_decision_draws_ranking;
use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    Functional, IntervalRequest, McEstimate, NoiseDependence, ProbabilityQuantity, RankingRequest,
    ReliabilityRequest, SourceParadigm, StandardErrorMethod, StreamId, StreamPurpose,
    WithinStreamDependence, derive_uncertainty, estimate, winners_curse_bound,
};
use antecedent_kernels::{NORMAL_Q975, norm_inv, standard_normal};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;

fn score_components(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for returned in map_replicates(n_sim(), |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn carrier(columns: &[(&str, Vec<f64>)]) -> DecisionDraws {
    let n = columns[0].1.len();
    let shared =
        DrawSegment::whole(StreamId::new(20_240, StreamPurpose::Selection, 0, "test_stream"), n);
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "test".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: columns
            .iter()
            .map(|(id, utilities)| CandidateDraws {
                id: (*id).to_owned(),
                utilities: utilities.clone(),
                segment: shared.clone(),
            })
            .collect(),
    }
}

#[doc = "antecedent-calibration-group 1991 grid"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.ranking_statement decision_reliability.ranking_statement.1 cov.ranking_probability.not_applicable.frequentist.none.l95.decision_reliability_matches_the_fixture.v2_validation_not_applicable.ranking"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.selection_aware_evaluation decision_reliability.selection_aware_evaluation.1 cov.winners_curse.not_applicable.frequentist.none.l95.decision_reliability_matches_the_fixture.v2_validation_not_applicable.curse"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.derived_numerical_interval decision_reliability.derived_numerical_interval.values.1 cov.wilson_interval.not_applicable.frequentist.none.l95.decision_reliability_matches_the_fixture.v2_validation_not_applicable.wilson"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn decision_reliability_matches_the_fixture() {
    let a = vec![3.0, 3.0, 2.0, 2.0];
    let b = vec![2.0, 1.0, 3.0, 2.0];
    let c = vec![1.0, 2.0, 1.0, 2.0];
    let draws = carrier(&[("A", a), ("B", b), ("C", c)]);
    let request = RankingRequest {
        baseline: Some("B".into()),
        top_k: vec![2],
        batch_plan: BatchPlan::SquareRoot,
    };
    let program = compile_decision_draws_ranking(draws, request, &ctx()).unwrap();
    score_components(
        "decision_reliability_matches_the_fixture",
        "ranking",
        "decision_reliability.ranking_statement",
        "decision_reliability.ranking_statement.1",
        "four_equally_likely_states",
        "RankingProbability",
        4,
        || {
            let report = program.execute(&ctx()).unwrap();
            let get =
                |id: &str| report.statements.iter().find(|statement| statement.id == id).unwrap();
            vec![
                get("A").probability_best.value,
                get("B").probability_best.value,
                get("C").probability_best.value,
                get("A").probability_top_k[0].estimate.value,
                get("B").probability_top_k[0].estimate.value,
                get("C").probability_top_k[0].estimate.value,
                get("A").probability_better_than_baseline.unwrap().value,
                get("C").probability_better_than_baseline.unwrap().value,
            ]
        },
        &[
            (7.0 / 12.0, 1e-12),
            (1.0 / 3.0, 1e-12),
            (1.0 / 12.0, 1e-12),
            (11.0 / 12.0, 1e-12),
            (2.0 / 3.0, 1e-12),
            (5.0 / 12.0, 1e-12),
            (0.625, 1e-12),
            (0.375, 1e-12),
        ],
    );

    let se = |s: f64| McEstimate {
        value: 0.0,
        standard_error: s,
        effective_sample_size: 100.0,
        n_draws: 100,
        method: StandardErrorMethod::IidSampleVariance,
    };
    score_components(
        "decision_reliability_matches_the_fixture",
        "curse",
        "decision_reliability.selection_aware_evaluation",
        "decision_reliability.selection_aware_evaluation.1",
        "two_unit_gaussians",
        "WinnersCurse",
        2,
        || {
            let independent = winners_curse_bound(
                &[se(1.0), se(1.0)],
                2,
                NoiseDependence::IndependentStreams,
                0.0,
            )
            .unwrap();
            vec![independent.bound, independent.union_bound]
        },
        &[(1.0 / std::f64::consts::PI.sqrt(), 1e-8), ((2.0 * 2.0_f64.ln()).sqrt(), 1e-12)],
    );

    let n = 100;
    let series_a: Vec<f64> = (0..n).map(|i| if i < 50 { 1.0 } else { 0.0 }).collect();
    let series_b: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
    let draws = carrier(&[("A", series_a), ("B", series_b)]);
    let wilson = compile_decision_reliability_derivation(
        draws,
        None,
        ReliabilityRequest {
            ranking: Some(RankingRequest {
                baseline: Some("B".into()),
                top_k: vec![],
                batch_plan: BatchPlan::SquareRoot,
            }),
            ..ReliabilityRequest::expected_utility()
        },
        IntervalRequest::marginal(0.95),
        &ctx(),
    )
    .unwrap();
    score_components(
        "decision_reliability_matches_the_fixture",
        "wilson",
        "decision_reliability.derived_numerical_interval",
        "decision_reliability.derived_numerical_interval.values.1",
        "fifty_wins_of_one_hundred",
        "WilsonInterval",
        100,
        || {
            let derived = wilson.execute(&ctx()).unwrap();
            let best = derived
                .numerical
                .probabilities
                .iter()
                .find(|p| p.id == "A" && p.quantity == ProbabilityQuantity::Best)
                .unwrap();
            vec![best.interval.lower, best.interval.upper]
        },
        &[(0.403_83, 1e-4), (0.596_17, 1e-4)],
    );
}

fn alternating(mean: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| mean + if i % 2 == 0 { 1.0 } else { -1.0 }).collect()
}

fn independent(columns: &[(&str, Vec<f64>)], purpose: StreamPurpose) -> DecisionDraws {
    let n = columns[0].1.len();
    DecisionDraws {
        utility_unit: "utility".into(),
        producer: "test".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::DeclaredIndependent,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: columns
            .iter()
            .map(|(id, utilities)| CandidateDraws {
                id: (*id).to_owned(),
                utilities: utilities.clone(),
                segment: DrawSegment::whole(StreamId::new(555, purpose, 0, *id), n),
            })
            .collect(),
    }
}

fn three(n: usize) -> DecisionDraws {
    independent(
        &[("A", alternating(10.0, n)), ("B", alternating(9.9, n)), ("C", alternating(0.0, n))],
        StreamPurpose::Selection,
    )
}

fn tail(mass: f64) -> f64 {
    -norm_inv(mass)
}

#[doc = "antecedent-calibration-group 1992 grid"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.optimality_confidence_set decision_reliability.optimality_confidence_set.values.1 cov.optimality_set.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.set"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.selection_corrected_interval decision_reliability.selection_corrected_interval.values.1 cov.selection_corrected.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.corrected"]
#[doc = "antecedent-calibration-assay capability:decision_reliability.sampled_decision decision_reliability.monte_carlo_error.1 cov.monte_carlo_error.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.monte_carlo"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn decision_interval_matches_the_fixture() {
    score_components(
        "decision_interval_matches_the_fixture",
        "set",
        "decision_reliability.optimality_confidence_set",
        "decision_reliability.optimality_confidence_set.values.1",
        "three_alternating_candidates",
        "OptimalitySet",
        100,
        || {
            let derived = derive_uncertainty(
                &three(100),
                None,
                &ReliabilityRequest::expected_utility(),
                &IntervalRequest::marginal(0.95),
                &ctx(),
            )
            .unwrap();
            let set = &derived.selection.confidence_set;
            let membership = f64::from(u8::from(
                set.members == ["A".to_owned(), "B".to_owned()] && set.excluded == ["C".to_owned()],
            ));
            vec![set.critical_value, set.level, membership]
        },
        &[(NORMAL_Q975, 1e-9), (0.95, 1e-12), (1.0, 0.0)],
    );

    let se = (1.0_f64 / 99.0).sqrt();
    let (ordinary, simultaneous) = (tail(0.025), tail(0.05 / 6.0));
    score_components(
        "decision_interval_matches_the_fixture",
        "corrected",
        "decision_reliability.selection_corrected_interval",
        "decision_reliability.selection_corrected_interval.values.1",
        "three_alternating_candidates",
        "SelectionCorrected",
        100,
        || {
            let derived = derive_uncertainty(
                &three(100),
                None,
                &ReliabilityRequest::expected_utility(),
                &IntervalRequest::marginal(0.95),
                &ctx(),
            )
            .unwrap();
            let corrected = derived.selection.corrected.as_ref().unwrap();
            vec![
                corrected.in_sample,
                corrected.standard_error,
                corrected.numerical_half_width,
                corrected.selection_extra_half_width,
                corrected.lower,
                corrected.upper,
                corrected.expected_bias_bound.unwrap(),
            ]
        },
        &[
            (10.0, 1e-12),
            (se, 1e-12),
            (ordinary * se, 1e-9),
            ((simultaneous - ordinary) * se, 1e-9),
            (10.0 - simultaneous * se, 1e-9),
            (10.0 + simultaneous * se, 1e-9),
            (0.846_284_375_3 * se, 1e-6),
        ],
    );

    let (phi, n) = (0.9_f64, 200_000_usize);
    let sigma2 = 1.0 / (1.0 - phi * phi);
    let theory_se = (sigma2 * (1.0 + phi) / ((1.0 - phi) * n as f64)).sqrt();
    let theory_ess = n as f64 * (1.0 - phi) / (1.0 + phi);
    score_components(
        "decision_interval_matches_the_fixture",
        "monte_carlo",
        "decision_reliability.sampled_decision",
        "decision_reliability.monte_carlo_error.1",
        "ar1_phi_0_9",
        "MonteCarloError",
        n as u64,
        || {
            let stream = StreamId::new(20_240, StreamPurpose::Source, 11, "test_stream");
            let mut rng = stream.rng();
            let stationary_sd = (1.0 / (1.0 - phi * phi)).sqrt();
            let mut previous = stationary_sd * standard_normal(&mut rng);
            let values: Vec<f64> = (0..n)
                .map(|_| {
                    previous = phi * previous + standard_normal(&mut rng);
                    previous
                })
                .collect();
            let dependent = estimate(
                &values,
                None,
                WithinStreamDependence::Autocorrelated,
                BatchPlan::SquareRoot,
                &Functional::ExpectedUtility,
            )
            .unwrap()
            .estimate;
            vec![dependent.standard_error, dependent.effective_sample_size]
        },
        &[(theory_se, 0.20 * theory_se), (theory_ess, 0.20 * theory_ess)],
    );
}
