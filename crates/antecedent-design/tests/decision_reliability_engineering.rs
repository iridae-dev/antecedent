//! Engineering tests of the surface `decision_reliability.rs` covers. `decision_reliability.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::{
    BatchPlan, CalibrationCoordinate, CandidateCoupling, CandidateDraws, CandidateOrigin,
    CandidateSearchRecord, DecisionChoice, DecisionDraws, DecisionReliabilityArtifact,
    DecisionReliabilityExpectation, DrawSegment, Functional, KnownOptimumDesign, NoiseCoupling,
    PairCoupling, PublishedRoute, RankingRequest, ReliabilityError, ReliabilityRequest, RiskTail,
    SelectionRule, SelectionStatus, SelectionUncertainty, SourceParadigm, SourceUncertainty,
    StreamId, StreamPurpose, ThresholdSide, UncertaintyReporting, ValidationKind, ValidationPlan,
    WithinStreamDependence, assess, consume, estimate, estimate_difference, rank, select_in_sample,
    simulate_replicate, simulate_selection_draws, split_draws, support_route,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn stream(purpose: StreamPurpose, replicate: u64) -> StreamId {
    StreamId::new(20_240, purpose, replicate, "test_stream")
}

/// A shared-simulation carrier of exactly enumerated per-draw utilities.
fn carrier(columns: &[(&str, Vec<f64>)]) -> DecisionDraws {
    let n = columns[0].1.len();
    let shared = DrawSegment::whole(stream(StreamPurpose::Selection, 0), n);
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
fn enumerated_four_state_law_gives_exact_best_top_k_and_baseline_probabilities() {
    // Four equally likely states; the last is a three-way tie.
    let a = vec![3.0, 3.0, 2.0, 2.0];
    let b = vec![2.0, 1.0, 3.0, 2.0];
    let c = vec![1.0, 2.0, 1.0, 2.0];
    let request = RankingRequest {
        baseline: Some("B".into()),
        top_k: vec![2],
        batch_plan: BatchPlan::SquareRoot,
    };
    let forward = carrier(&[("A", a.clone()), ("B", b.clone()), ("C", c.clone())]);
    let reversed = carrier(&[("C", c), ("B", b), ("A", a)]);
    let report = rank(&forward, &request, &ctx()).unwrap();
    let get = |id: &str| report.statements.iter().find(|s| s.id == id).unwrap().clone();
    let tol = 1e-12;
    // P(best): A (1 + 1 + 0 + 1/3)/4, B (0 + 0 + 1 + 1/3)/4, C (0 + 0 + 0 + 1/3)/4.
    assert!((get("A").probability_best.value - 7.0 / 12.0).abs() < tol);
    assert!((get("B").probability_best.value - 1.0 / 3.0).abs() < tol);
    assert!((get("C").probability_best.value - 1.0 / 12.0).abs() < tol);
    let total: f64 = report.statements.iter().map(|s| s.probability_best.value).sum();
    assert!((total - 1.0).abs() < tol, "tie-shared best probabilities sum to one");
    // P(top 2): two slots per state, the tie shares them 2/3 each.
    assert!((get("A").probability_top_k[0].estimate.value - 11.0 / 12.0).abs() < tol);
    assert!((get("B").probability_top_k[0].estimate.value - 2.0 / 3.0).abs() < tol);
    assert!((get("C").probability_top_k[0].estimate.value - 5.0 / 12.0).abs() < tol);
    // P(better than B), ties counting one half.
    let vs = |id: &str| get(id).probability_better_than_baseline.unwrap().value;
    assert!((vs("A") - 0.625).abs() < tol && (vs("C") - 0.375).abs() < tol);
    assert!(get("B").probability_better_than_baseline.is_none());
    assert_eq!(report.best_by_expected_utility, "A");
    // Labelled as an uncalibrated diagnostic with its paradigm and coupling.
    let label = serde_json::to_value(&report.label).unwrap();
    assert_eq!(label["calibration"], "uncalibrated");
    assert_eq!(label["paradigm"], "known_law");
    assert_eq!(label["coupling"], "shared_simulation");
    // Permutation invariance of the whole report.
    assert_eq!(report, rank(&reversed, &request, &ctx()).unwrap());
}

// ---- common random numbers and effective sample size --------------------------------

// ---- risk measures ------------------------------------------------------------------

#[test]
fn enumerated_cvar_quantile_and_threshold_probability_are_exact() {
    let values = vec![7.0, 1.0, 10.0, 4.0, 2.0, 9.0, 5.0, 3.0, 8.0, 6.0];
    let go = |functional: Functional| {
        estimate(
            &values,
            None,
            WithinStreamDependence::Independent,
            BatchPlan::SquareRoot,
            &functional,
        )
        .unwrap()
        .estimate
        .value
    };
    let lower = |alpha| go(Functional::Cvar { alpha, tail: RiskTail::Lower });
    // Mean of the two smallest; the interpolated 25% tail (1 + 2 + 0.5 * 3) / 2.5.
    assert!((lower(0.2) - 1.5).abs() < 1e-12);
    assert!((lower(0.25) - 1.8).abs() < 1e-12);
    assert!((lower(1.0) - 5.5).abs() < 1e-12);
    assert!((go(Functional::Cvar { alpha: 0.2, tail: RiskTail::Upper }) - 9.5).abs() < 1e-12);
    // Nearest-rank quantile: x_(ceil(n p)).
    assert!((go(Functional::Quantile { p: 0.5 }) - 5.0).abs() < 1e-12);
    assert!((go(Functional::Quantile { p: 0.91 }) - 10.0).abs() < 1e-12);
    // P(U > 6.5) = 4/10; P(U <= 6.5) = 6/10.
    let above = Functional::ThresholdProbability { threshold: 6.5, side: ThresholdSide::Above };
    let below = Functional::ThresholdProbability { threshold: 6.5, side: ThresholdSide::AtOrBelow };
    assert!((go(above) - 0.4).abs() < 1e-12 && (go(below) - 0.6).abs() < 1e-12);
}

// ---- selection: winner's curse with a known true optimum ----------------------------

#[test]
fn in_sample_maximum_is_biased_up_and_held_out_value_is_unbiased() {
    // 20 candidates with identical true utility 0. Estimates have standard error
    // 1 / sqrt(100) = 0.1, so the selected in-sample value overstates the truth by
    // E max of 20 N(0, 0.1^2) = 1.8675 * 0.1 = 0.1867.
    let design = KnownOptimumDesign {
        true_means: vec![0.0; 20],
        noise_sd: 1.0,
        n_draws: 100,
        coupling: NoiseCoupling::SharedStream { correlation: 0.0 },
    };
    let reps = 300_u64;
    let (mut in_sample, mut held_out, mut bound) = (0.0, 0.0, 0.0);
    for replicate in 0..reps {
        let outcome = simulate_replicate(&design, 99, replicate, &ctx()).unwrap();
        in_sample += outcome.in_sample_bias;
        held_out += outcome.held_out_bias;
        bound += outcome.winners_curse_bound;
    }
    let r = reps as f64;
    let (in_sample, held_out, bound) = (in_sample / r, held_out / r, bound / r);
    // Predeclared: the in-sample bias lies in [0.17, 0.205] (the exact value 0.1867
    // with a mean-bias standard error of about 0.003), and the held-out mean bias is
    // within four standard errors, 4 * 0.1 / sqrt(300) = 0.023, of zero.
    assert!((0.17..=0.205).contains(&in_sample), "in-sample bias {in_sample}");
    assert!(held_out.abs() < 0.023, "held-out bias {held_out}");
    // The bound holds on average and is not vacuous (within a factor 1.5).
    assert!(in_sample <= bound + 0.015, "bound {bound} below bias {in_sample}");
    assert!(bound < 1.5 * in_sample, "bound {bound} is vacuous against {in_sample}");
}

// ---- adaptive generation and dependence refusals ------------------------------------

fn adaptive_carrier(record: Option<CandidateSearchRecord>) -> DecisionDraws {
    let design = KnownOptimumDesign {
        true_means: vec![0.0, 0.2, 0.4],
        noise_sd: 1.0,
        n_draws: 200,
        coupling: NoiseCoupling::SharedStream { correlation: 0.3 },
    };
    let mut draws =
        simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 0)).unwrap();
    draws.origin = CandidateOrigin::AdaptivelyGenerated;
    draws.search_record = record;
    draws
}

fn record(n_evaluated: u64, budget: u64) -> CandidateSearchRecord {
    CandidateSearchRecord {
        generator: "random_restart_hill_climb@1".into(),
        budget,
        n_evaluated,
        selection_rule: SelectionRule::MaximizeExpectedUtility,
        generator_stream: Some(stream(StreamPurpose::Source, 77)),
    }
}

#[test]
fn adaptively_generated_candidates_need_a_search_record() {
    let request = ReliabilityRequest {
        ranking: Some(RankingRequest::default()),
        ..ReliabilityRequest::expected_utility()
    };
    let err = assess(&adaptive_carrier(None), None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "candidate_search_record_required");
    let refusal = err.to_refusal();
    assert!(refusal.detail.starts_with("decision_reliability."));
    assert!(refusal.remedy.is_some(), "the refusal states what would support the request");
    // Ranking alone refuses the same way.
    let err = rank(&adaptive_carrier(None), &RankingRequest::default(), &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "candidate_search_record_required");

    // With the record the evaluation runs; the bound counts every considered candidate.
    let with_record =
        assess(&adaptive_carrier(Some(record(500, 1_000))), None, &request, &ctx()).unwrap();
    let SelectionUncertainty::Selected(assessment) = &with_record.selection_uncertainty else {
        panic!("selected");
    };
    assert_eq!(assessment.n_considered, 500);
    let curse = assessment.winners_curse.as_ref().unwrap();
    assert_eq!((curse.n_supplied, curse.padded_candidates), (3, 497));
    let retained_only = assess(
        &{
            let mut d = adaptive_carrier(Some(record(3, 1_000)));
            d.origin = CandidateOrigin::Enumerated;
            d
        },
        None,
        &ReliabilityRequest::expected_utility(),
        &ctx(),
    )
    .unwrap();
    let SelectionUncertainty::Selected(small) = &retained_only.selection_uncertainty else {
        panic!("selected");
    };
    assert!(curse.bound > 2.0 * small.winners_curse.as_ref().unwrap().bound);
    // The ranking is labelled as over the retained set of an adaptive search.
    let label = serde_json::to_value(&with_record.ranking.unwrap().label).unwrap();
    assert_eq!(label["scope"], "adaptive_retained_set");
    assert_eq!(label["n_considered"], 500);
}

#[test]
fn an_inconsistent_search_record_is_refused() {
    // Fewer evaluated than retained, and more evaluated than the budget allows.
    for bad in [record(2, 1_000), record(1_001, 1_000)] {
        let err = adaptive_carrier(Some(bad)).validate().unwrap_err();
        assert!(matches!(err, ReliabilityError::SearchRecordInconsistent { .. }));
        assert_eq!(err.reason_code(), "invalid_argument");
    }
}

#[test]
fn unknown_or_contradicted_dependence_is_refused_with_registered_codes() {
    let base = || carrier(&[("A", vec![1.0, 2.0, 3.0, 4.0]), ("B", vec![2.0, 1.0, 4.0, 3.0])]);
    let request = ReliabilityRequest::expected_utility();
    let mut unknown = base();
    unknown.coupling = CandidateCoupling::Unknown;
    let err = assess(&unknown, None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "sampling_dependence_unknown");
    let mut serial = base();
    serial.within_stream = WithinStreamDependence::Unknown;
    let err = assess(&serial, None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "sampling_dependence_unknown");
    // Declared one shared simulation, but the candidates sit on different streams.
    let mut mismatch = base();
    mismatch.candidates[1].segment = DrawSegment::whole(stream(StreamPurpose::Selection, 1), 4);
    let err = assess(&mismatch, None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "joint_law_required");
    // Declared independent, but both candidates read the same draws.
    let mut overlapping = base();
    overlapping.coupling = CandidateCoupling::DeclaredIndependent;
    let err = assess(&overlapping, None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "joint_law_required");
    // Index-pairing unrelated streams as if jointly drawn is the same refusal.
    let err = estimate_difference(
        &[1.0, 2.0, 3.0, 4.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        None,
        WithinStreamDependence::Independent,
        BatchPlan::SquareRoot,
        &Functional::ExpectedUtility,
        PairCoupling::SharedStream,
    )
    .unwrap_err();
    assert_eq!(err.reason_code(), "joint_law_required");
}

#[test]
fn validation_must_be_independent_of_the_selection_draws() {
    let design = KnownOptimumDesign {
        true_means: vec![0.0, 0.5, 1.0],
        noise_sd: 1.0,
        n_draws: 200,
        coupling: NoiseCoupling::SharedStream { correlation: 0.0 },
    };
    let selection =
        simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 0)).unwrap();
    let request = ReliabilityRequest {
        validation: ValidationPlan::ProvidedStream {
            kind: ValidationKind::IndependentSimulationStream,
            gap: 0,
        },
        ..ReliabilityRequest::expected_utility()
    };
    // The same stream coordinates: refused.
    let err = assess(&selection, Some(&selection.clone()), &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "validation_stream_not_independent");
    assert!(err.to_refusal().remedy.is_some());
    // A different replicate coordinate is a different stream: accepted, and recorded.
    let validation =
        simulate_selection_draws(&design, &stream(StreamPurpose::Validation, 0)).unwrap();
    let report = assess(&selection, Some(&validation), &request, &ctx()).unwrap();
    let SelectionUncertainty::Selected(assessment) = &report.selection_uncertainty else {
        panic!("selected");
    };
    assert_eq!(assessment.status, SelectionStatus::HeldOutValidated);
    let record = &assessment.held_out.as_ref().unwrap().record;
    assert_eq!(record.selection_segments[0].stream.purpose, StreamPurpose::Selection);
    assert_eq!(record.validation_segment.stream.purpose, StreamPurpose::Validation);
    // A shifted overlap of the selection stream is refused too.
    let mut shifted = validation.clone();
    for c in &mut shifted.candidates {
        c.segment =
            DrawSegment { stream: stream(StreamPurpose::Selection, 0), start: 100, len: 200 };
    }
    let err = assess(&selection, Some(&shifted), &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "validation_stream_not_independent");
    // A serially dependent stream cannot be split without a gap.
    let mut chain = selection.clone();
    chain.within_stream = WithinStreamDependence::Autocorrelated;
    let err = split_draws(&chain, 0.5, 0).unwrap_err();
    assert_eq!(err.reason_code(), "validation_stream_not_independent");
    assert!(split_draws(&chain, 0.5, 20).is_ok());
}

// ---- the three components stay separate; unsupported routes ------------------------------

#[test]
fn the_three_components_are_separate_fields_and_a_combined_number_is_refused() {
    let design = KnownOptimumDesign {
        true_means: vec![0.0, 0.3],
        noise_sd: 2.0,
        n_draws: 500,
        coupling: NoiseCoupling::SharedStream { correlation: 0.5 },
    };
    let mut draws =
        simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 4)).unwrap();
    // Declared posterior draws: the utility spread is source uncertainty.
    draws.source = SourceParadigm::Posterior;
    let report = assess(&draws, None, &ReliabilityRequest::expected_utility(), &ctx()).unwrap();
    let SourceUncertainty::Spread { candidates, .. } = &report.source_uncertainty else {
        panic!("posterior draws carry a spread");
    };
    let spread = &candidates[1];
    // Spread is a property of the law (sd 2.0), not of the draw count: it is about 2,
    // while the Monte Carlo standard error of the same candidate is 2 / sqrt(500).
    assert!((spread.standard_deviation - 2.0).abs() < 0.2);
    let mc = &report.monte_carlo_error.candidates[1].estimate;
    // The source spread is the empirical law's population SD; the Monte Carlo
    // error uses the Bessel-corrected sample variance on the same 500 draws.
    assert!((mc.standard_error - spread.standard_deviation / 499_f64.sqrt()).abs() < 1e-9);
    assert!(spread.standard_deviation > 20.0 * mc.standard_error);
    // Known law: no source uncertainty is reported.
    draws.source = SourceParadigm::KnownLaw;
    let known = assess(&draws, None, &ReliabilityRequest::expected_utility(), &ctx()).unwrap();
    assert_eq!(known.source_uncertainty, SourceUncertainty::KnownLaw);
    // Combined reporting refuses at the request and at the report.
    let combined = ReliabilityRequest {
        reporting: UncertaintyReporting::Combined,
        ..ReliabilityRequest::expected_utility()
    };
    let err = assess(&draws, None, &combined, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "uncertainty_components_not_combined");
    assert_eq!(
        report.combined_uncertainty().unwrap_err().reason_code(),
        "uncertainty_components_not_combined"
    );
    // The in-sample value is labelled; the unadjusted maximum is never presented bare.
    let SelectionUncertainty::Selected(assessment) = &report.selection_uncertainty else {
        panic!("selected");
    };
    let json = serde_json::to_value(&**assessment).unwrap();
    assert_eq!(json["in_sample_label"], "in_sample");
    assert_eq!(json["status"], "winners_curse_bounded");
}

#[test]
fn every_published_ranking_or_interval_route_is_reported_uncalibrated_outside_its_range() {
    // 100 draws per candidate is below the measured range (500 to 2000): no current
    // coverage record covers it, so every route is reported and not calibrated.
    let draws = gaussian_pair(0.5, 100, false);
    let report = assess(&draws, None, &ReliabilityRequest::expected_utility(), &ctx()).unwrap();
    let coordinate: &CalibrationCoordinate = &report.coordinate;
    assert_eq!(coordinate.candidate_set_size, 2);
    assert_eq!(coordinate.mc_budget, 100);
    assert_eq!(coordinate.selection_rule, "maximize_expected_utility");
    for route in PublishedRoute::ALL {
        let slot = support_route(route, coordinate).unwrap();
        assert_ne!(slot.status, antecedent_io_core::CalibrationStatus::Calibrated);
    }
}

#[test]
fn pre_specified_decisions_have_no_selection_effect_and_adaptive_ones_cannot_claim_it() {
    let draws = gaussian_pair(0.0, 400, false);
    let request = ReliabilityRequest {
        decision: DecisionChoice::PreSpecified("c00001".into()),
        ..ReliabilityRequest::expected_utility()
    };
    let report = assess(&draws, None, &request, &ctx()).unwrap();
    assert_eq!(report.decided_id, "c00001");
    assert_eq!(report.selection_uncertainty, SelectionUncertainty::NotSelected);
    let adaptive = adaptive_carrier(Some(record(10, 20)));
    let err = assess(&adaptive, None, &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "invalid_argument");
    let missing = ReliabilityRequest {
        decision: DecisionChoice::PreSpecified("absent".into()),
        ..ReliabilityRequest::expected_utility()
    };
    let absent = assess(&draws, None, &missing, &ctx()).unwrap_err();
    assert_eq!(absent.reason_code(), "invalid_argument");
}

#[test]
fn in_sample_selection_breaks_ties_by_semantic_id_and_ignores_listing_order() {
    let tied = [("b", vec![1.0, 2.0, 3.0, 4.0]), ("a", vec![1.0, 2.0, 3.0, 4.0])];
    let forward = carrier(&tied);
    let mut reversed = tied.clone();
    reversed.reverse();
    let backward = carrier(&reversed);
    let pick = |d: &DecisionDraws| {
        select_in_sample(d, &Functional::ExpectedUtility, BatchPlan::SquareRoot).unwrap()
    };
    assert_eq!(pick(&forward).selected_id, "a");
    assert_eq!(pick(&forward), pick(&backward));
}

#[test]
fn cancellation_is_a_typed_refusal_not_a_partial_result() {
    let draws = gaussian_pair(0.0, 200, false);
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let err =
        assess(&draws, None, &ReliabilityRequest::expected_utility(), &cancelled).unwrap_err();
    assert_eq!(err, ReliabilityError::Cancelled);
    assert_eq!(err.reason_code(), "cancelled_no_claim");
}

// ---- artifact -----------------------------------------------------------------------

fn sealed_artifact() -> (DecisionReliabilityArtifact, DecisionReliabilityExpectation) {
    let design = KnownOptimumDesign {
        true_means: vec![0.2, 0.0, 0.4],
        noise_sd: 1.0,
        n_draws: 300,
        coupling: NoiseCoupling::SharedStream { correlation: 0.4 },
    };
    let selection =
        simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 0)).unwrap();
    let validation =
        simulate_selection_draws(&design, &stream(StreamPurpose::Validation, 0)).unwrap();
    let request = ReliabilityRequest {
        validation: ValidationPlan::ProvidedStream {
            kind: ValidationKind::IndependentSimulationStream,
            gap: 0,
        },
        ranking: Some(RankingRequest {
            baseline: Some("c00001".into()),
            top_k: vec![2],
            batch_plan: BatchPlan::SquareRoot,
        }),
        ..ReliabilityRequest::expected_utility()
    };
    let expected = DecisionReliabilityExpectation {
        draws_digest: Some(selection.digest_hex()),
        candidate_set_digest: Some(selection.candidate_set_digest()),
        selection_stream: Some(stream(StreamPurpose::Selection, 0)),
        validation_stream: Some(stream(StreamPurpose::Validation, 0)),
        utility_unit: Some("utility".into()),
        decided_id: None,
    };
    let artifact =
        DecisionReliabilityArtifact::new(selection, Some(validation), request, &ctx()).unwrap();
    (artifact, expected)
}

#[test]
fn the_artifact_round_trips_and_is_recomputed_from_the_draws() {
    let (artifact, expected) = sealed_artifact();
    let bytes = artifact.to_bytes("decision-reliability-1", &ctx()).unwrap();
    let consumed = consume(&bytes, &expected, &ctx()).unwrap();
    assert_eq!(consumed, artifact);
    // Deterministic encoding.
    assert_eq!(bytes, artifact.to_bytes("decision-reliability-1", &ctx()).unwrap());
    // Bit-for-bit: the consumer's recomputation equals the stored report.
    let recomputed =
        assess(&consumed.draws, consumed.validation.as_ref(), &consumed.request, &ctx()).unwrap();
    assert_eq!(recomputed, consumed.report);
    // The decision is the true optimum here (index 2, true utility 0.4 against 0.2).
    assert_eq!(consumed.report.decided_id, "c00002");
}

#[test]
fn semantic_mutations_of_the_artifact_are_refused() {
    let (artifact, expected) = sealed_artifact();
    let bytes = artifact.to_bytes("decision-reliability-2", &ctx()).unwrap();
    let default = DecisionReliabilityExpectation::default();
    let reseal = |forged: &mut DecisionReliabilityArtifact| {
        forged.digest = forged.recomputed_digest().unwrap();
    };
    let message = |forged: &DecisionReliabilityArtifact,
                   expected: &DecisionReliabilityExpectation| {
        forged.verify(expected, &ctx()).unwrap_err().to_string()
    };

    // One utility changed: the digest no longer holds; resealed, the report no longer
    // recomputes.
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    forged.draws.candidates[0].utilities[0] += 1.0;
    assert!(message(&forged, &default).contains("identity_mismatch"));
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("report_mismatch"));

    // A claimed value edited.
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    forged.report.monte_carlo_error.decision.standard_error *= 0.5;
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("report_mismatch"));

    // The decision named differently, or a held-out claim removed.
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    forged.report.decided_id = "c00001".into();
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("report_mismatch"));
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    forged.validation = None;
    forged.request.validation = ValidationPlan::NoValidation;
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("report_mismatch"));

    // A stream coordinate changed (selection claimed to be another replicate), and a
    // declaration changed (independent claimed where the draws share a stream).
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    for c in &mut forged.draws.candidates {
        c.segment.stream.replicate = 9;
    }
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("report_mismatch"));
    let mut forged = DecisionReliabilityArtifact::from_bytes(&bytes).unwrap();
    forged.draws.coupling = CandidateCoupling::DeclaredIndependent;
    reseal(&mut forged);
    assert!(message(&forged, &default).contains("declared_independent_but_draws_overlap"));

    // A consistently resealed forgery (draws and report both regenerated) is caught by
    // an independently retained expectation.
    let mut other = sealed_artifact().0;
    other.draws.candidates[0].utilities[0] += 1.0;
    let rebuilt = DecisionReliabilityArtifact::new(
        other.draws.clone(),
        other.validation.clone(),
        other.request.clone(),
        &ctx(),
    )
    .unwrap();
    assert!(rebuilt.verify(&default, &ctx()).is_ok(), "internally consistent");
    assert!(message(&rebuilt, &expected).contains("draws_digest_mismatch"));
    // Wrong retained streams.
    let wrong = DecisionReliabilityExpectation {
        selection_stream: Some(stream(StreamPurpose::Selection, 5)),
        ..expected.clone()
    };
    assert!(message(&artifact, &wrong).contains("selection_stream_mismatch"));
    let wrong = DecisionReliabilityExpectation {
        validation_stream: Some(stream(StreamPurpose::Validation, 5)),
        ..expected
    };
    assert!(message(&artifact, &wrong).contains("validation_stream_mismatch"));

    // A damaged container is refused before any recomputation.
    let mut damaged = bytes.clone();
    let middle = damaged.len() / 2;
    damaged[middle] ^= 0xFF;
    assert!(DecisionReliabilityArtifact::from_bytes(&damaged).is_err());
    // A different artifact kind is not decoded.
    assert!(DecisionReliabilityArtifact::from_bytes(b"not an artifact").is_err());
}

#[test]
fn stream_identities_are_semantic_coordinates() {
    let a = stream(StreamPurpose::Selection, 0);
    assert_eq!(a.digest_hex(), stream(StreamPurpose::Selection, 0).digest_hex());
    assert_ne!(a.digest_hex(), stream(StreamPurpose::Validation, 0).digest_hex());
    assert_ne!(a.digest_hex(), stream(StreamPurpose::Selection, 1).digest_hex());
    // Draws are a function of the coordinates only: regenerating gives identical bits,
    // and another replicate gives different draws.
    let design = KnownOptimumDesign {
        true_means: vec![0.0, 1.0],
        noise_sd: 1.0,
        n_draws: 50,
        coupling: NoiseCoupling::SharedStream { correlation: 0.2 },
    };
    let first = simulate_selection_draws(&design, &a).unwrap();
    let again = simulate_selection_draws(&design, &a).unwrap();
    let other = simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 1)).unwrap();
    assert_eq!(first, again);
    assert_ne!(first.candidates[0].utilities, other.candidates[0].utilities);
    // Each candidate's stream under separate streams is its own coordinate.
    let separate = KnownOptimumDesign { coupling: NoiseCoupling::SeparateStreams, ..design };
    let drawn = simulate_selection_draws(&separate, &a).unwrap();
    assert_ne!(drawn.candidates[0].segment.stream, drawn.candidates[1].segment.stream);
    assert_eq!(drawn.coupling, CandidateCoupling::DeclaredIndependent);
}

#[test]
fn a_validation_stream_already_used_is_not_a_clean_hold_out() {
    let design = KnownOptimumDesign {
        true_means: vec![0.0, 0.5],
        noise_sd: 1.0,
        n_draws: 100,
        coupling: NoiseCoupling::SharedStream { correlation: 0.0 },
    };
    let selection =
        simulate_selection_draws(&design, &stream(StreamPurpose::Selection, 0)).unwrap();
    let mut validation =
        simulate_selection_draws(&design, &stream(StreamPurpose::Validation, 0)).unwrap();
    let request = ReliabilityRequest {
        validation: ValidationPlan::ProvidedStream {
            kind: ValidationKind::IndependentSimulationStream,
            gap: 0,
        },
        ..ReliabilityRequest::expected_utility()
    };
    let clean = assess(&selection, Some(&validation), &request, &ctx()).unwrap();
    assert_eq!(clean.dependence.validation_independent_of_selection, Some(true));
    assert_eq!(clean.dependence.repeated_evaluations, 0);
    validation.repeated_evaluations = 1;
    let err = assess(&selection, Some(&validation), &request, &ctx()).unwrap_err();
    assert_eq!(err.reason_code(), "validation_stream_not_independent");
}

#[test]
fn rank_statements_on_independently_drawn_candidates_are_refused_by_the_propagation_rule() {
    // Declared-independent candidates on separate streams have no joint law: a rank or
    // better-than probability is a nonlinear functional of it, and the rule never pairs
    // independent marginals by index.
    let separate = gaussian_pair(0.0, 200, true);
    assert_eq!(separate.coupling, CandidateCoupling::DeclaredIndependent);
    let error = rank(&separate, &RankingRequest::default(), &ctx()).unwrap_err();
    assert!(matches!(
        error,
        ReliabilityError::JointLawRequired { reason: "nonlinear_needs_aligned_joint_law" }
    ));
    assert_eq!(error.reason_code(), "joint_law_required");

    // The mean difference of the same candidates is a linear contrast: independence of
    // distinct streams supports it (variances add), so the carrier still assesses.
    assert!(assess(&separate, None, &ReliabilityRequest::expected_utility(), &ctx()).is_ok());

    // One shared simulation is an aligned joint law and ranks.
    let shared = gaussian_pair(0.5, 200, false);
    assert!(rank(&shared, &RankingRequest::default(), &ctx()).is_ok());
}

// ---------------------------------------------------------------------------
// Identity sites (assurance/identity/identity_sites.toml)
// ---------------------------------------------------------------------------

/// `DecisionDraws::canonical_order` and `digest_hex`: candidates are a set keyed by id, so
/// listing them in another order keeps both digests, and a changed utility (by bits, so
/// `-0.0` is not `0.0`) or a dropped candidate changes them. Draws are ordered: reversing a
/// candidate's utilities changes the digest. Even an unvalidated carrier that repeats an id
/// has one digest whatever the listing order.
#[test]
fn identity_site_decision_draws_are_keyed_by_candidate_id() {
    let columns = [
        ("a", vec![1.0, 2.0, 3.0, 4.0]),
        ("b", vec![0.0, 1.0, 0.0, 1.0]),
        ("c", vec![4.0, 3.0, 2.0, 1.0]),
    ];
    let base = carrier(&columns);
    let mut reversed_columns = columns.clone();
    reversed_columns.reverse();
    let reversed = carrier(&reversed_columns);
    assert_eq!(base.digest_hex(), reversed.digest_hex());
    assert_eq!(base.candidate_set_digest(), reversed.candidate_set_digest());
    assert_ne!(base.digest_hex(), carrier(&columns[1..]).digest_hex());
    let mut signed_zero = columns.clone();
    signed_zero[1].1[0] = -0.0;
    assert_ne!(base.digest_hex(), carrier(&signed_zero).digest_hex());
    let mut reordered_draws = columns.clone();
    reordered_draws[0].1.reverse();
    assert_ne!(base.digest_hex(), carrier(&reordered_draws).digest_hex());

    let repeated = [columns[0].clone(), ("a", vec![9.0, 9.0, 9.0, 9.0]), columns[1].clone()];
    let mut repeated_reversed = repeated.clone();
    repeated_reversed.reverse();
    assert!(carrier(&repeated).validate().is_err());
    assert_eq!(carrier(&repeated).digest_hex(), carrier(&repeated_reversed).digest_hex());
}
