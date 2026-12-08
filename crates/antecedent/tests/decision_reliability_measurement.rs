//! Point records for decision-reliability quantities whose fixtures already pin a value.
//!
//! The ranking probabilities are the enumerated four-state law. The winners-curse bound is
//! the expected maximum of two standard normals. The Wilson endpoints are the hand interval
//! at probability 1/2 and effective size 100.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::decision_reliability_programs::{
    compile_decision_reliability_derivation, sampled_decision_estimate,
    selection_aware_winners_curse,
};
use antecedent::analysis::input_decision_programs::compile_decision_draws_ranking;
use antecedent_core::ExecutionContext;
use antecedent_design::decision_reliability::PublishedRoute;
use antecedent_design::decision_reliability::{
    BatchPlan, CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
    Functional, IntervalRequest, McEstimate, NoiseDependence, ProbabilityQuantity, RankingRequest,
    ReliabilityRequest, SourceParadigm, StandardErrorMethod, StreamId, StreamPurpose,
    WithinStreamDependence,
};
use antecedent_kernels::{NORMAL_Q975, norm_inv, standard_normal};
use common::measurement::{
    BASE_GRID_POINT, Construction, CoverageTally, GRID_POINTS, RecordKey, SampleGrid, ScopeFacts,
    grid_for, grid_n,
};

const LEVEL: f64 = 0.95;

fn within(returned: &[f64], truth: &[(f64, f64)]) -> bool {
    returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol)
}

/// The fixture's returned values at the design's other sample sizes must match the same truth;
/// they add no record. `at` gives the sample size of a grid point and `returned` the values
/// computed at that size.
fn assert_at_other_sizes(
    label: &str,
    at: impl Fn(usize) -> usize,
    returned: impl Fn(usize) -> Vec<f64>,
    truth: impl Fn(usize) -> Vec<(f64, f64)>,
) {
    for point in (0..GRID_POINTS).filter(|point| *point != BASE_GRID_POINT) {
        let n = at(point);
        let (values, truth) = (returned(n), truth(n));
        assert!(within(&values, &truth), "{label} at {n} rows: {values:?} vs {truth:?}");
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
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
    {
        let returned = compute();
        let matched = within(&returned, truth);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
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

fn tile(pattern: &[f64], n: usize) -> Vec<f64> {
    pattern.iter().cycle().take(n).copied().collect()
}

/// Wilson interval at probability 1/2 and `n` trials.
fn wilson_half(n: usize) -> (f64, f64) {
    let n = n as f64;
    let z = NORMAL_Q975;
    let denom = 1.0 + z * z / n;
    let center = (0.5 + z * z / (2.0 * n)) / denom;
    let margin = z * (0.25 / n + z * z / (4.0 * n * n)).sqrt() / denom;
    (center - margin, center + margin)
}

#[doc = "antecedent-measurement-group 1991 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_draws_ranking decision_reliability.ranking_statement.1 cov.ranking_probability.not_applicable.frequentist.none.l95.decision_reliability_matches_the_fixture.v2_validation_not_applicable.ranking"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.derived_numerical_interval.values.1 cov.wilson_interval.not_applicable.frequentist.none.l95.decision_reliability_matches_the_fixture.v2_validation_not_applicable.wilson"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn decision_reliability_matches_the_fixture() {
    // The four-state law is tiled so each grid point is a longer copy of the same
    // frequencies. Standard factors of base 8 are 4, 8 and 16, all multiples of 4.
    let ranking_values = |n: usize| {
        let draws = carrier(&[
            ("A", tile(&[3.0, 3.0, 2.0, 2.0], n)),
            ("B", tile(&[2.0, 1.0, 3.0, 2.0], n)),
            ("C", tile(&[1.0, 2.0, 1.0, 2.0], n)),
        ]);
        let request = RankingRequest {
            baseline: Some("B".into()),
            top_k: vec![2],
            batch_plan: BatchPlan::SquareRoot,
        };
        let program = compile_decision_draws_ranking(draws, request, &ctx()).unwrap();
        let report = program.execute(&ctx()).unwrap();
        let get = |id: &str| report.statements.iter().find(|statement| statement.id == id).unwrap();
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
    };
    let ranking_truth = [
        (7.0 / 12.0, 1e-12),
        (1.0 / 3.0, 1e-12),
        (1.0 / 12.0, 1e-12),
        (11.0 / 12.0, 1e-12),
        (2.0 / 3.0, 1e-12),
        (5.0 / 12.0, 1e-12),
        (0.625, 1e-12),
        (0.375, 1e-12),
    ];
    let ranking_at = |point: usize| SampleGrid::STANDARD.n_at(point, 8);
    let n = ranking_at(BASE_GRID_POINT);
    score_components(
        "decision_reliability_matches_the_fixture",
        "ranking",
        "propagation_chain.decision_draws_ranking",
        "decision_reliability.ranking_statement.1",
        "four_equally_likely_states",
        "RankingProbability",
        n as u64,
        || ranking_values(n),
        &ranking_truth,
    );
    assert_at_other_sizes("ranking", ranking_at, ranking_values, |_| ranking_truth.to_vec());

    // Half the trials succeed. Standard factors of base 100 are 50, 100 and 200.
    let wilson_values = |n: usize| {
        let wins = n / 2;
        let series_a: Vec<f64> = (0..n).map(|i| if i < wins { 1.0 } else { 0.0 }).collect();
        let series_b: Vec<f64> = (0..n).map(|i| if i < wins { 0.0 } else { 1.0 }).collect();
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
        let derived = wilson.execute(&ctx()).unwrap();
        let best = derived
            .numerical
            .probabilities
            .iter()
            .find(|p| p.id == "A" && p.quantity == ProbabilityQuantity::Best)
            .unwrap();
        vec![best.interval.lower, best.interval.upper]
    };
    let wilson_truth = |n: usize| {
        let (lower, upper) = wilson_half(n);
        vec![(lower, 1e-4), (upper, 1e-4)]
    };
    let wilson_at = |point: usize| SampleGrid::STANDARD.n_at(point, 100);
    let n = wilson_at(BASE_GRID_POINT);
    score_components(
        "decision_reliability_matches_the_fixture",
        "wilson",
        "propagation_chain.decision_reliability_derivation",
        "decision_reliability.derived_numerical_interval.values.1",
        "fifty_wins_of_one_hundred",
        "WilsonInterval",
        n as u64,
        || wilson_values(n),
        &wilson_truth(n),
    );
    assert_at_other_sizes("wilson", wilson_at, wilson_values, wilson_truth);
}

#[doc = "antecedent-measurement-group 2001 once"]
#[doc = "antecedent-measurement-assay capability:design_based.decision_reliability_selection_aware_evaluation decision_reliability.selection_aware_evaluation.1 cov.winners_curse.not_applicable.frequentist.none.l95.decision_curse_matches_the_fixture.v2_validation_not_applicable.curse"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn decision_curse_matches_the_fixture() {
    let se = |s: f64| McEstimate {
        value: 0.0,
        standard_error: s,
        effective_sample_size: 100.0,
        n_draws: 100,
        method: StandardErrorMethod::IidSampleVariance,
    };
    score_components(
        "decision_curse_matches_the_fixture",
        "curse",
        "design_based.decision_reliability_selection_aware_evaluation",
        "decision_reliability.selection_aware_evaluation.1",
        "two_independent_unit_normals",
        "WinnersCurse",
        2,
        || {
            let bound = selection_aware_winners_curse(
                &[se(1.0), se(1.0)],
                2,
                NoiseDependence::IndependentStreams,
                0.0,
                &ctx(),
            )
            .unwrap();
            vec![bound.bound, bound.union_bound]
        },
        &[(1.0 / std::f64::consts::PI.sqrt(), 1e-8), ((2.0 * 2.0_f64.ln()).sqrt(), 1e-12)],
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

#[doc = "antecedent-measurement-group 1992 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.values.1 cov.optimality_set.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.set"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.values.1 cov.selection_corrected.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.corrected"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_assessment decision_reliability.monte_carlo_error.1 cov.monte_carlo_error.not_applicable.frequentist.none.l95.decision_interval_matches_the_fixture.v2_validation_not_applicable.monte_carlo"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[allow(clippy::too_many_lines)] // one fixture, one comparison per published value
fn decision_interval_matches_the_fixture() {
    // Even lengths, so the alternating series stays mean-centered. Standard factors
    // of base 100 are 50, 100 and 200; the standard error is 1/sqrt(n - 1).
    let rows_at = |point: usize| SampleGrid::STANDARD.n_at(point, 100);
    let derive = |rows: usize| {
        compile_decision_reliability_derivation(
            three(rows),
            None,
            ReliabilityRequest::expected_utility(),
            IntervalRequest::marginal(0.95),
            &ctx(),
        )
        .unwrap()
    };
    let set_values = |rows: usize| {
        let derived = derive(rows).execute(&ctx()).unwrap();
        let set = &derived.selection.confidence_set;
        let membership = f64::from(u8::from(
            set.members == ["A".to_owned(), "B".to_owned()] && set.excluded == ["C".to_owned()],
        ));
        vec![set.critical_value, set.level, membership]
    };
    let set_truth = |_: usize| vec![(NORMAL_Q975, 1e-9), (0.95, 1e-12), (1.0, 0.0)];
    let rows = rows_at(BASE_GRID_POINT);
    score_components(
        "decision_interval_matches_the_fixture",
        "set",
        "propagation_chain.decision_reliability_optimality_confidence_set",
        "decision_reliability.optimality_confidence_set.values.1",
        "three_alternating_candidates",
        "OptimalitySet",
        rows as u64,
        || set_values(rows),
        &set_truth(rows),
    );
    assert_at_other_sizes("set", rows_at, set_values, set_truth);

    let corrected_values = |rows: usize| {
        let derived = derive(rows).execute(&ctx()).unwrap();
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
    };
    let corrected_truth = |rows: usize| {
        let se = (1.0 / (rows as f64 - 1.0)).sqrt();
        let (ordinary, simultaneous) = (tail(0.025), tail(0.05 / 6.0));
        vec![
            (10.0, 1e-12),
            (se, 1e-12),
            (ordinary * se, 1e-9),
            ((simultaneous - ordinary) * se, 1e-9),
            (10.0 - simultaneous * se, 1e-9),
            (10.0 + simultaneous * se, 1e-9),
            (0.846_284_375_3 * se, 1e-6),
        ]
    };
    score_components(
        "decision_interval_matches_the_fixture",
        "corrected",
        "propagation_chain.decision_reliability_selection_corrected_interval",
        "decision_reliability.selection_corrected_interval.values.1",
        "three_alternating_candidates",
        "SelectionCorrected",
        rows as u64,
        || corrected_values(rows),
        &corrected_truth(rows),
    );
    assert_at_other_sizes("corrected", rows_at, corrected_values, corrected_truth);

    let phi = 0.9_f64;
    let monte_carlo_values = |n: usize| {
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
        let dependent = sampled_decision_estimate(
            &values,
            None,
            WithinStreamDependence::Autocorrelated,
            BatchPlan::SquareRoot,
            &Functional::ExpectedUtility,
            &ctx(),
        )
        .unwrap()
        .estimate;
        vec![dependent.standard_error, dependent.effective_sample_size]
    };
    let monte_carlo_truth = |n: usize| {
        let sigma2 = 1.0 / (1.0 - phi * phi);
        let theory_se = (sigma2 * (1.0 + phi) / ((1.0 - phi) * n as f64)).sqrt();
        let theory_ess = n as f64 * (1.0 - phi) / (1.0 + phi);
        vec![(theory_se, 0.20 * theory_se), (theory_ess, 0.20 * theory_ess)]
    };
    let monte_carlo_at = |point: usize| grid_for(200_000).n_at(point, 200_000);
    let n = monte_carlo_at(BASE_GRID_POINT);
    score_components(
        "decision_interval_matches_the_fixture",
        "monte_carlo",
        "propagation_chain.decision_reliability_assessment",
        "decision_reliability.monte_carlo_error.1",
        "ar1_phi_0_9",
        "MonteCarloError",
        n as u64,
        || monte_carlo_values(n),
        &monte_carlo_truth(n),
    );
    assert_at_other_sizes("monte_carlo", monte_carlo_at, monte_carlo_values, monte_carlo_truth);
}

// ---------------------------------------------------------------------------------------------
// Whole-procedure coverage of the published decision-reliability routes against a known optimum:
// draw per-candidate utilities on a stream, derive the uncertainty components, and score the
// reported statement against the truth of the known design.
//
// The design is one leading candidate (`c00000`, true utility `lead * s`) and `k - 1` equal
// candidates at zero, where `s` is the per-draw standard deviation of the candidate-specific
// noise (`sd * sqrt(1 - rho)` for a shared stream of correlation `rho`, `sd` for separate
// streams). Scored statements, one per route: the Wilson interval for the probability that the
// leader is best (shared streams only), the Wald interval of the leader's expected utility, the
// Bonferroni confidence set for the best candidate (conservative, one-sided) and the simultaneous
// selection-corrected interval (conservative, one-sided).
// ---------------------------------------------------------------------------------------------

mod decision_reliability_known_optimum {
    use super::{Construction, ExecutionContext, ScopeFacts};
    use antecedent_design::decision_reliability::{
        DerivedUncertainty, IntervalRequest, KnownOptimumDesign, NoiseCoupling,
        ProbabilityQuantity, PublishedRoute, RankingRequest, ReliabilityRequest, StreamId,
        StreamPurpose, calibration_basis, simulate_selection_draws,
    };
    use antecedent_kernels::{norm_cdf, norm_pdf};

    pub(super) const LEVEL: f64 = 0.95;
    pub(super) const BASE_BUDGET: usize = 1000;
    const SD: f64 = 1.0;
    const LEADER: &str = "c00000";

    pub(super) const SHARED: [(&str, NoiseCoupling); 2] = [
        ("shared_rho_0.0", NoiseCoupling::SharedStream { correlation: 0.0 }),
        ("shared_rho_0.5", NoiseCoupling::SharedStream { correlation: 0.5 }),
    ];
    pub(super) const ALL: [(&str, NoiseCoupling); 3] = [
        ("separate_streams", NoiseCoupling::SeparateStreams),
        ("shared_rho_0.0", NoiseCoupling::SharedStream { correlation: 0.0 }),
        ("shared_rho_0.5", NoiseCoupling::SharedStream { correlation: 0.5 }),
    ];

    pub(super) fn owner(route: PublishedRoute) -> &'static str {
        match route {
            PublishedRoute::RankingProbability => {
                "propagation_chain.decision_reliability_ranking_probability_interval"
            }
            PublishedRoute::UtilityInterval => "propagation_chain.decision_reliability_derivation",
            PublishedRoute::OptimalityConfidenceSet => {
                "propagation_chain.decision_reliability_optimality_confidence_set"
            }
            PublishedRoute::SelectionCorrectedInterval => {
                "propagation_chain.decision_reliability_selection_corrected_interval"
            }
        }
    }

    /// The published product each route's assay scores.
    pub(super) fn product(route: PublishedRoute) -> &'static str {
        match route {
            PublishedRoute::RankingProbability => "decision_reliability.ranking_probability.wilson",
            PublishedRoute::UtilityInterval => "decision_reliability.utility_interval.wald",
            PublishedRoute::OptimalityConfidenceSet => {
                "decision_reliability.optimality_confidence_set.bonferroni"
            }
            PublishedRoute::SelectionCorrectedInterval => {
                "decision_reliability.selection_corrected_interval.simultaneous"
            }
        }
    }

    fn own_sd(coupling: NoiseCoupling) -> f64 {
        match coupling {
            NoiseCoupling::SharedStream { correlation } => SD * (1.0 - correlation).sqrt(),
            NoiseCoupling::SeparateStreams => SD,
        }
    }

    /// Leader's true probability of being best per draw: composite Simpson quadrature of
    /// `phi(z) Phi(z + lead)^(k - 1)` over `[-9, 9]`.
    pub(super) fn leader_best_probability(k: usize, lead: f64) -> f64 {
        let steps = 4000_usize;
        let (lo, hi) = (-9.0_f64, 9.0_f64);
        let h = (hi - lo) / steps as f64;
        let f = |z: f64| norm_pdf(z) * norm_cdf(z + lead).powi(i32::try_from(k - 1).unwrap_or(0));
        let mut sum = f(lo) + f(hi);
        for i in 1..steps {
            let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
            sum += weight * f(lo + h * i as f64);
        }
        sum * h / 3.0
    }

    pub(super) fn leader_design(
        k: usize,
        lead_in_noise_units: f64,
        budget: usize,
        coupling: NoiseCoupling,
    ) -> KnownOptimumDesign {
        let mut true_means = vec![0.0; k];
        true_means[0] = lead_in_noise_units * own_sd(coupling);
        KnownOptimumDesign { true_means, noise_sd: SD, n_draws: budget, coupling }
    }

    fn candidate_index(id: &str) -> usize {
        id.trim_start_matches('c').parse().expect("known-optimum candidate id")
    }

    fn derive(
        design: &KnownOptimumDesign,
        run_seed: u64,
        replicate: u64,
        ranking: bool,
    ) -> Option<DerivedUncertainty> {
        let stream = StreamId::new(run_seed, StreamPurpose::Selection, replicate, "known_optimum");
        let draws = simulate_selection_draws(design, &stream).ok()?;
        let request = ReliabilityRequest {
            ranking: ranking.then(RankingRequest::default),
            ..ReliabilityRequest::expected_utility()
        };
        let ctx = ExecutionContext::for_tests(antecedent_core::derive_stream(run_seed, replicate));
        antecedent::analysis::decision_reliability_programs::compile_decision_reliability_derivation(
            draws,
            None,
            request,
            IntervalRequest::marginal(LEVEL),
            &ctx,
        )
        .ok()?
        .execute(&ctx)
        .ok()
    }

    /// What one replicate scored: the construction the runtime keyed the interval under and the
    /// scope facts, the interval, and the truth.
    pub(super) struct Scored {
        pub(super) validation: String,
        pub(super) construction: Construction,
        pub(super) scope: ScopeFacts,
        pub(super) interval: (f64, f64),
        pub(super) truth: f64,
    }

    fn bind_basis(
        route: PublishedRoute,
        derived: &DerivedUncertainty,
        functional_suffix: &str,
    ) -> Option<(Construction, ScopeFacts, String)> {
        let basis = calibration_basis(route, &derived.coordinate, LEVEL)?;
        let key = basis.key;
        Some((
            Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: key.estimator,
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: key.dependence,
                posterior: key.posterior,
                functional: format!("{}{functional_suffix}", key.functional),
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{}", owner(route))),
            },
            ScopeFacts {
                row_count: basis.scope.row_count,
                replicates_ok: basis.scope.replicates_ok,
                posterior_draws: basis.scope.posterior_draws,
                unidentified_mass: basis.scope.unidentified_mass,
            },
            key.validation,
        ))
    }

    pub(super) fn score(
        route: PublishedRoute,
        design: &KnownOptimumDesign,
        ranking_truth: Option<f64>,
        run_seed: u64,
        replicate: u64,
        suffix: &str,
    ) -> Option<Scored> {
        let ranking = route == PublishedRoute::RankingProbability;
        let derived = derive(design, run_seed, replicate, ranking)?;
        let (construction, scope, validation) = bind_basis(route, &derived, suffix)?;
        let (interval, truth) = match route {
            PublishedRoute::RankingProbability => {
                let entry =
                    derived.numerical.probabilities.iter().find(|p| {
                        p.id == LEADER && matches!(p.quantity, ProbabilityQuantity::Best)
                    })?;
                ((entry.interval.lower, entry.interval.upper), ranking_truth?)
            }
            PublishedRoute::UtilityInterval => {
                let entry = derived.numerical.utilities.iter().find(|u| u.id == LEADER)?;
                ((entry.interval.lower, entry.interval.upper), design.true_means[0])
            }
            PublishedRoute::OptimalityConfidenceSet => {
                // Membership is scored as containment of the truth in a degenerate interval:
                // the unit interval holds 0.5, the shifted one does not.
                let member = derived.selection.confidence_set.members.iter().any(|m| m == LEADER);
                ((if member { 0.0 } else { 0.75 }, 1.0), 0.5)
            }
            PublishedRoute::SelectionCorrectedInterval => {
                let corrected = derived.selection.corrected.as_ref()?;
                let truth = design.true_means[candidate_index(&corrected.selected_id)];
                ((corrected.lower, corrected.upper), truth)
            }
        };
        Some(Scored { validation, construction, scope, interval, truth })
    }

    pub(super) fn one_sided_target(route: PublishedRoute) -> &'static str {
        match route {
            PublishedRoute::OptimalityConfidenceSet => {
                "the confidence set contains the true best candidate at least at the nominal level"
            }
            _ => {
                "the simultaneous interval contains the true value of the selected candidate at least at the nominal level"
            }
        }
    }
}

/// One known-optimum design: `k` candidates, a leader `lead` noise units ahead, a per-candidate
/// Monte Carlo budget of `grid_n(base_budget)` draws, and every true utility shifted by `offset`.
#[derive(Clone, Copy)]
struct Design {
    k: usize,
    lead: f64,
    base_budget: usize,
    offset: f64,
}

/// One route at the base budget with no offset.
fn measure_decision_reliability(
    route: PublishedRoute,
    test: &'static str,
    dgp: &'static str,
    k: usize,
    lead: f64,
    couplings: &[(&'static str, antecedent_design::decision_reliability::NoiseCoupling)],
) {
    let base_budget = decision_reliability_known_optimum::BASE_BUDGET;
    measure_decision_reliability_at(
        route,
        test,
        dgp,
        Design { k, lead, base_budget, offset: 0.0 },
        couplings,
    );
}

/// One route on `design` at every coupling in `couplings`: one record per coupling, keyed by the
/// runtime coordinate. Coverage is scored against the shifted truths, so an offset far above the
/// noise measures the interval where a one-pass sum of squares would lose every digit of the
/// standard error.
fn measure_decision_reliability_at(
    route: PublishedRoute,
    test: &'static str,
    dgp: &'static str,
    design: Design,
    couplings: &[(&'static str, antecedent_design::decision_reliability::NoiseCoupling)],
) {
    use decision_reliability_known_optimum as known;
    let Design { k, lead, base_budget, offset } = design;
    let budget = grid_n(base_budget);
    let (_, interval_method) = route.record_construction();
    // The true ranking probability depends only on the fixed design, not on
    // a synthetic replicate or its random stream.
    let ranking_truth = (route == PublishedRoute::RankingProbability)
        .then(|| known::leader_best_probability(k, lead));
    for (cell, &(label, coupling)) in couplings.iter().enumerate() {
        let mut design = known::leader_design(k, lead, budget, coupling);
        design.true_means.iter_mut().for_each(|mean| *mean += offset);
        // The base-1000 designs keep the seeds they were first measured with.
        let base_salt =
            if base_budget == known::BASE_BUDGET { 0 } else { (base_budget as u64) << 20 };
        let run_seed =
            common::measurement::grid_seed(0x4d00_0000 + base_salt + (k as u64) * 64 + cell as u64);
        let mut tally = CoverageTally::for_record(
            RecordKey { test, dgp, interval: interval_method },
            known::LEVEL,
        )
        .measures("capability", known::owner(route))
        .for_product(known::product(route))
        .labelled(label);
        let scored =
            common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
                known::score(route, &design, ranking_truth, run_seed, replicate, "")
            });
        for outcome in scored {
            match outcome {
                Some(one) => {
                    tally.bind_validation(&one.construction, one.scope, &one.validation);
                    tally.record(Some(one.interval), one.truth);
                }
                None => tally.skip(),
            }
        }
        match route {
            PublishedRoute::RankingProbability | PublishedRoute::UtilityInterval => tally.assert(),
            PublishedRoute::OptimalityConfidenceSet
            | PublishedRoute::SelectionCorrectedInterval => {
                tally.assert_one_sided(
                    common::measurement::CoverageSide::Upper,
                    known::one_sided_target(route),
                );
            }
        }
    }
}

/// A named boundary of one route: `k` candidates on a shared stream of correlation 0.5 with the
/// leader `lead` noise units ahead, recorded under the route's functional plus `suffix` so it
/// never gates the route.
fn measure_decision_reliability_boundary(
    route: PublishedRoute,
    test: &'static str,
    dgp: &'static str,
    k: usize,
    lead: f64,
    suffix: &'static str,
) {
    use antecedent_design::decision_reliability::NoiseCoupling;
    use decision_reliability_known_optimum as known;
    let budget = grid_n(known::BASE_BUDGET);
    let (_, interval_method) = route.record_construction();
    let coupling = NoiseCoupling::SharedStream { correlation: 0.5 };
    let design = known::leader_design(k, lead, budget, coupling);
    let ranking_truth = (route == PublishedRoute::RankingProbability)
        .then(|| known::leader_best_probability(k, lead));
    let run_seed = common::measurement::grid_seed(0x4e00_0000 + k as u64);
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp, interval: interval_method }, known::LEVEL)
            .measures("capability", known::owner(route))
            .for_product(if route == PublishedRoute::SelectionCorrectedInterval {
                "decision_reliability.selection_corrected_interval.named_boundary"
            } else {
                "decision_reliability.named_boundaries"
            })
            .labelled("shared_rho_0.5");
    let scored = common::measurement::map_replicates(common::measurement::n_sim(), |replicate| {
        known::score(route, &design, ranking_truth, run_seed, replicate, suffix)
    });
    for outcome in scored {
        match outcome {
            Some(one) => {
                tally.bind_validation(&one.construction, one.scope, &one.validation);
                tally.record(Some(one.interval), one.truth);
            }
            None => tally.skip(),
        }
    }
    tally.emit_named_boundary();
}

#[doc = "antecedent-measurement-group 2365 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_eight_candidates_l95() {
    measure_decision_reliability(
        PublishedRoute::RankingProbability,
        "ranking_probability_eight_candidates_l95",
        "leader_plus_seven_equal_candidates_gaussian_utilities_shared_stream",
        8,
        1.5,
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2366 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_eight_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_eight_candidates_l95() {
    measure_decision_reliability(
        PublishedRoute::UtilityInterval,
        "utility_interval_eight_candidates_l95",
        "leader_plus_seven_equal_candidates_gaussian_utilities",
        8,
        1.5,
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2367 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_eight_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_eight_candidates_l95() {
    measure_decision_reliability(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_eight_candidates_l95",
        "leader_plus_seven_equal_candidates_gaussian_utilities",
        8,
        1.5,
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2368 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_eight_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_eight_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_eight_candidates_l95() {
    measure_decision_reliability(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_eight_candidates_l95",
        "leader_plus_seven_equal_candidates_gaussian_utilities",
        8,
        1.5,
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2378 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_two_candidates_l95",
        "leader_plus_one_equal_candidate_gaussian_utilities_shared_stream",
        Design {
            k: 2,
            lead: 0.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2379 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixty_four_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixty_four_candidates_l95",
        "leader_plus_sixty_three_equal_candidates_gaussian_utilities_shared_stream",
        Design {
            k: 64,
            lead: 2.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2380 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_two_candidates_l95",
        "leader_plus_one_equal_candidate_gaussian_utilities",
        Design {
            k: 2,
            lead: 0.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2381 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixty_four_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixty_four_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixty_four_candidates_l95",
        "leader_plus_sixty_three_equal_candidates_gaussian_utilities",
        Design {
            k: 64,
            lead: 2.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2382 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_two_candidates_l95",
        "leader_plus_one_equal_candidate_gaussian_utilities",
        Design {
            k: 2,
            lead: 0.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2383 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixty_four_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixty_four_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixty_four_candidates_l95",
        "leader_plus_sixty_three_equal_candidates_gaussian_utilities",
        Design {
            k: 64,
            lead: 2.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2384 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_two_candidates_l95",
        "leader_plus_one_equal_candidate_gaussian_utilities",
        Design {
            k: 2,
            lead: 0.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2385 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixty_four_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixty_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixty_four_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixty_four_candidates_l95",
        "leader_plus_sixty_three_equal_candidates_gaussian_utilities",
        Design {
            k: 64,
            lead: 2.5,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2386 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_three_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_three_candidates_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 3, lead: 1.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2387 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_three_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_three_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_three_candidates_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2388 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_three_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_three_candidates_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2389 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_three_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_three_candidates_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2390 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_five_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_five_candidates_l95",
        "leader_plus_four_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 5, lead: 1.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2391 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_five_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_five_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_five_candidates_l95",
        "leader_plus_four_equal_candidates_gaussian_utilities",
        Design { k: 5, lead: 1.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2392 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_five_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_five_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_five_candidates_l95",
        "leader_plus_four_equal_candidates_gaussian_utilities",
        Design { k: 5, lead: 1.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2393 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_five_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_five_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_five_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_five_candidates_l95",
        "leader_plus_four_equal_candidates_gaussian_utilities",
        Design { k: 5, lead: 1.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2394 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixteen_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixteen_candidates_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 16, lead: 2.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2395 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixteen_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixteen_candidates_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2396 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_candidates_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2397 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2398 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_thirty_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_thirty_two_candidates_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 32, lead: 2.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2399 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_thirty_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_thirty_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_thirty_two_candidates_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities",
        Design { k: 32, lead: 2.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2400 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_thirty_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_thirty_two_candidates_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities",
        Design { k: 32, lead: 2.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2401 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_thirty_two_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_thirty_two_candidates_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities",
        Design { k: 32, lead: 2.25, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2402 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_one_hundred_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_one_hundred_candidates_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 100, lead: 2.75, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2403 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_one_hundred_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_one_hundred_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_one_hundred_candidates_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2404 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_one_hundred_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_one_hundred_candidates_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2405 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_one_hundred_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_one_hundred_candidates_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2406 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixteen_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixteen_candidates_budget_500_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 16, lead: 2.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2407 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixteen_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixteen_candidates_budget_500_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2408 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_candidates_budget_500_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2409 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_budget_500_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2410 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixteen_candidates_budget_8000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixteen_candidates_budget_8000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 16, lead: 2.0, base_budget: 8000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2411 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixteen_candidates_budget_8000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixteen_candidates_budget_8000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 8000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2412 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_candidates_budget_8000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_candidates_budget_8000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 8000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2413 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_8000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_budget_8000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_budget_8000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 8000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2414 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixteen_candidates_budget_16000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixteen_candidates_budget_16000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 16, lead: 2.0, base_budget: 16000, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2415 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixteen_candidates_budget_16000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixteen_candidates_budget_16000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 16000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2416 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_candidates_budget_16000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_candidates_budget_16000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 16000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2417 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_16000_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_budget_16000_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_budget_16000_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 16000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2418 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.ranking_probability.wilson cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_sixteen_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::RankingProbability,
        "ranking_probability_sixteen_candidates_budget_32768_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_shared_stream",
        Design { k: 16, lead: 2.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::SHARED,
    );
}

#[doc = "antecedent-measurement-group 2419 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_derivation decision_reliability.utility_interval.wald cov.decision_reliability.not_applicable.frequentist.wald_normal.l95.utility_interval_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn utility_interval_sixteen_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::UtilityInterval,
        "utility_interval_sixteen_candidates_budget_32768_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2420 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_candidates_budget_32768_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2421 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_budget_32768_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 2.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2422 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_three_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_three_candidates_budget_500_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2423 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_three_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_three_candidates_budget_500_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2424 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_three_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_three_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_three_candidates_budget_32768_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2425 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_three_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_three_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_three_candidates_budget_32768_l95",
        "leader_plus_two_equal_candidates_gaussian_utilities",
        Design { k: 3, lead: 1.0, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2426 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_thirty_two_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_thirty_two_candidates_budget_500_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities",
        Design { k: 32, lead: 2.25, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2427 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_thirty_two_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_thirty_two_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_thirty_two_candidates_budget_500_l95",
        "leader_plus_thirty_one_equal_candidates_gaussian_utilities",
        Design { k: 32, lead: 2.25, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2428 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_one_hundred_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_one_hundred_candidates_budget_500_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2429 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_500_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_one_hundred_candidates_budget_500_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_one_hundred_candidates_budget_500_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 500, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2430 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_one_hundred_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_one_hundred_candidates_budget_32768_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2431 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_one_hundred_candidates_budget_32768_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_one_hundred_candidates_budget_32768_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_one_hundred_candidates_budget_32768_l95",
        "leader_plus_ninety_nine_equal_candidates_gaussian_utilities",
        Design { k: 100, lead: 2.75, base_budget: 32768, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2432 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_large_offset_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_large_offset_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_candidates_large_offset_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_candidates_large_offset_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_candidates_large_offset_l95",
        "leader_plus_fifteen_equal_candidates_gaussian_utilities_offset_one_billion",
        Design { k: 16, lead: 2.0, base_budget: 2000, offset: 1.0e9 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2433 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_four_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_four_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_four_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_four_candidates_l95",
        "leader_plus_three_equal_candidates_gaussian_utilities",
        Design {
            k: 4,
            lead: 2.0,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2434 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_seven_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_seven_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_seven_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_seven_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_seven_candidates_l95",
        "leader_plus_six_equal_candidates_gaussian_utilities",
        Design {
            k: 7,
            lead: 2.0,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2435 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_ten_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_ten_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_ten_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_ten_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_ten_candidates_l95",
        "leader_plus_nine_equal_candidates_gaussian_utilities",
        Design {
            k: 10,
            lead: 2.0,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2436 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_fifty_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_fifty_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_fifty_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_fifty_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_fifty_candidates_l95",
        "leader_plus_forty_nine_equal_candidates_gaussian_utilities",
        Design {
            k: 50,
            lead: 2.0,
            base_budget: decision_reliability_known_optimum::BASE_BUDGET,
            offset: 0.0,
        },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2437 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_equal_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_equal_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_equal_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_equal_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_equal_candidates_l95",
        "sixteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 0.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2438 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_optimality_confidence_set decision_reliability.optimality_confidence_set.bonferroni cov.decision_reliability.not_applicable.frequentist.bonferroni_confidence_set.l95.confidence_set_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn confidence_set_sixteen_near_tie_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::OptimalityConfidenceSet,
        "confidence_set_sixteen_near_tie_candidates_l95",
        "leader_a_tenth_above_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 0.1, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2439 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_equal_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_equal_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_equal_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_equal_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_equal_candidates_l95",
        "sixteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 0.0, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2440 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.separate_streams"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.shared_rho_0_0"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.simultaneous cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_sixteen_near_tie_candidates_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_sixteen_near_tie_candidates_l95() {
    measure_decision_reliability_at(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_sixteen_near_tie_candidates_l95",
        "leader_a_tenth_above_fifteen_equal_candidates_gaussian_utilities",
        Design { k: 16, lead: 0.1, base_budget: 2000, offset: 0.0 },
        &decision_reliability_known_optimum::ALL,
    );
}

#[doc = "antecedent-measurement-group 2441 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_selection_corrected_interval decision_reliability.selection_corrected_interval.named_boundary cov.decision_reliability.not_applicable.frequentist.simultaneous_wald_normal.l95.selection_corrected_all_equal_sixty_four_candidates_boundary_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selection_corrected_all_equal_sixty_four_candidates_boundary_l95() {
    measure_decision_reliability_boundary(
        PublishedRoute::SelectionCorrectedInterval,
        "selection_corrected_all_equal_sixty_four_candidates_boundary_l95",
        "sixty_four_equal_candidates_gaussian_utilities_shared_stream",
        64,
        0.0,
        ";boundary=all_equal",
    );
}

#[doc = "antecedent-measurement-group 2442 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.named_boundaries cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_dominant_leader_boundary_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_dominant_leader_boundary_l95() {
    measure_decision_reliability_boundary(
        PublishedRoute::RankingProbability,
        "ranking_probability_dominant_leader_boundary_l95",
        "dominant_leader_eight_candidates_gaussian_utilities_shared_stream",
        8,
        6.0,
        ";boundary=dominant_leader",
    );
}

#[doc = "antecedent-measurement-group 2443 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.decision_reliability_ranking_probability_interval decision_reliability.named_boundaries cov.decision_reliability.not_applicable.frequentist.wilson_effective_sample.l95.ranking_probability_all_equal_boundary_l95.v2_validation_not_applicable.shared_rho_0_5"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn ranking_probability_all_equal_boundary_l95() {
    measure_decision_reliability_boundary(
        PublishedRoute::RankingProbability,
        "ranking_probability_all_equal_boundary_l95",
        "eight_equal_candidates_gaussian_utilities_shared_stream",
        8,
        0.0,
        ";boundary=all_equal",
    );
}
