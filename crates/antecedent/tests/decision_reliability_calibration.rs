//! Point records for decision-reliability quantities whose fixtures already pin a value.
//!
//! The ranking probabilities are the enumerated four-state law. The winners-curse bound is
//! the expected maximum of two standard normals. The Wilson endpoints are the hand interval
//! at probability 1/2 and effective size 100.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    IntervalRequest, McEstimate, NoiseDependence, ProbabilityQuantity, RankingRequest,
    ReliabilityRequest, SourceParadigm, StandardErrorMethod, StreamId, StreamPurpose,
    WithinStreamDependence, derive_uncertainty, rank, winners_curse_bound,
};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const TEST: &str = "decision_reliability_matches_the_fixture";

fn score_components(
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    returned: &[f64],
    truth: &[(f64, f64)],
) {
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
    assert!(matched, "{label}: {returned:?} vs {truth:?}");
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
            .labelled(label)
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
        unit: None,
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let digest: Vec<f64> = returned.to_vec();
    for _ in map_replicates(n_sim(), |_| ()) {
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&digest, matched);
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
    let report = rank(
        &carrier(&[("A", a), ("B", b), ("C", c)]),
        &RankingRequest {
            baseline: Some("B".into()),
            top_k: vec![2],
            batch_plan: BatchPlan::SquareRoot,
        },
        &ctx(),
    )
    .unwrap();
    let get = |id: &str| report.statements.iter().find(|s| s.id == id).unwrap();
    score_components(
        "ranking",
        "decision_reliability.ranking_statement.1",
        "four_equally_likely_states",
        "RankingProbability",
        4,
        &[
            get("A").probability_best.value,
            get("B").probability_best.value,
            get("C").probability_best.value,
            get("A").probability_top_k[0].estimate.value,
            get("B").probability_top_k[0].estimate.value,
            get("C").probability_top_k[0].estimate.value,
            get("A").probability_better_than_baseline.unwrap().value,
            get("C").probability_better_than_baseline.unwrap().value,
        ],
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
    let independent =
        winners_curse_bound(&[se(1.0), se(1.0)], 2, NoiseDependence::IndependentStreams, 0.0)
            .unwrap();
    score_components(
        "curse",
        "decision_reliability.selection_aware_evaluation.1",
        "two_unit_gaussians",
        "WinnersCurse",
        2,
        &[independent.bound, independent.union_bound],
        &[(1.0 / std::f64::consts::PI.sqrt(), 1e-8), ((2.0 * 2.0_f64.ln()).sqrt(), 1e-12)],
    );

    let n = 100;
    let series_a: Vec<f64> = (0..n).map(|i| if i < 50 { 1.0 } else { 0.0 }).collect();
    let series_b: Vec<f64> = (0..n).map(|i| if i < 50 { 0.0 } else { 1.0 }).collect();
    let draws = carrier(&[("A", series_a), ("B", series_b)]);
    let derived = derive_uncertainty(
        &draws,
        None,
        &ReliabilityRequest {
            ranking: Some(RankingRequest {
                baseline: Some("B".into()),
                top_k: vec![],
                batch_plan: BatchPlan::SquareRoot,
            }),
            ..ReliabilityRequest::expected_utility()
        },
        &IntervalRequest::marginal(0.95),
        &ctx(),
    )
    .unwrap();
    let best = derived
        .numerical
        .probabilities
        .iter()
        .find(|p| p.id == "A" && p.quantity == ProbabilityQuantity::Best)
        .unwrap();
    score_components(
        "wilson",
        "decision_reliability.derived_numerical_interval.values.1",
        "fifty_wins_of_one_hundred",
        "WilsonInterval",
        100,
        &[best.interval.lower, best.interval.upper],
        &[(0.403_83, 1e-4), (0.596_17, 1e-4)],
    );
}
