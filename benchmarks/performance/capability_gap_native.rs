//! Native stages and kernels on the capability-gap workflow fixtures.
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::measurement_record::ResourceProbe;
use antecedent_core::{ExecutionContext, IvBoundsQuery, Value, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::iv_bounds::IvBoundsEstimator;
use antecedent_estimate::local_polynomial_ratio::fit_local_polynomial_ratio;
use antecedent_estimate::synthetic_control::{
    exact_synthetic_unit_randomization_test, fit_augmented_synthetic_control, fit_synthetic_control,
};
use antecedent_estimate::{evaluate_exact_recovery, evaluate_recovered_effect};
use antecedent_expr::{Assignment, ExactEvaluationLimits};
use antecedent_identify::{BinaryIvLaw, binary_iv_ate_bounds};
use antecedent_io::recovery_artifact::{RecoveryArtifactWire, RecoveryConsumeLimits};
use antecedent_kernels::native_probe::{CountingAllocator, NativeProbe, set_counting};
use antecedent_stats::fitted_regime_q::{FittedRegimeRows, estimate_fitted_regime_q};
use antecedent_stats::gam::{GamOptions, GamWorkspace, PredictorMatrix, SmoothSpec, fit_gam};
use antecedent_stats::longitudinal_regime::{
    SequentialDrInputs, SubjectHistories, evaluate_g_formula_value, evaluate_regime_value,
    evaluate_sequential_dr_value, g_formula_fixed_q_pointwise_interval_95,
};
use antecedent_stats::{
    FaerBackend, gaussian_local_quadratic_bias_corrected_influence,
    gaussian_local_quadratic_influence,
};
use serde::de::DeserializeOwned;
use serde_json::Value as Json;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn field<T: DeserializeOwned>(v: &Json, key: &str) -> T {
    serde_json::from_value(v[key].clone()).unwrap()
}

fn near(value: f64, expected: f64, tolerance: f64) {
    assert!((value - expected).abs() <= tolerance, "{value} != {expected} ± {tolerance}");
}

fn sample<T>(name: &str, mut run: impl FnMut() -> T, check: impl Fn(&T)) {
    check(&run());
    let start = Instant::now();
    for _ in 0..3 {
        drop(black_box(run()));
    }
    let estimate = (start.elapsed().as_nanos() / 3).max(1);
    let iterations = (250_000 / estimate).clamp(1, 2048);
    print!("{name},{iterations}");
    for _ in 0..7 {
        let start = Instant::now();
        for _ in 0..iterations {
            drop(black_box(run()));
        }
        let elapsed = start.elapsed().as_nanos();
        print!(",{elapsed}");
    }
    set_counting(true);
    NativeProbe.begin_window();
    let before = NativeProbe.allocation();
    let value = run();
    let after = NativeProbe.allocation();
    drop(value);
    set_counting(false);
    let calls = after.map_or(0, |a| a.count) - before.map_or(0, |a| a.count);
    let bytes = after.map_or(0, |a| a.total_bytes) - before.map_or(0, |a| a.total_bytes);
    let peak =
        after.map_or(0, |a| a.peak_live_bytes).saturating_sub(before.map_or(0, |a| a.live_bytes));
    println!(",{calls},{bytes},{peak}");
}

fn responses(fixtures: &Json) {
    let a: Vec<f64> = field(&fixtures["derivative"], "a");
    let y: Vec<f64> = field(&fixtures["derivative"], "y");
    sample(
        "derivative_local_quadratic_influence",
        || gaussian_local_quadratic_influence(black_box(&a), black_box(&y), 1.0, 0.18).unwrap(),
        |fit| near(fit.point.first_derivative, 4.4, 1e-8),
    );
    sample(
        "derivative_bias_corrected_influence",
        || {
            gaussian_local_quadratic_bias_corrected_influence(
                black_box(&a),
                black_box(&y),
                1.0,
                0.18,
                None,
            )
            .unwrap()
        },
        |(fit, influence)| {
            near(fit.first_derivative, 4.4, 1e-8);
            near(fit.second_derivative, 1.4, 1e-8);
            assert_eq!(influence.len(), a.len());
        },
    );
    let mut predictors: Vec<f64> = field(&fixtures["gam"], "a");
    let b: Vec<f64> = field(&fixtures["gam"], "b");
    let y: Vec<f64> = field(&fixtures["gam"], "y");
    predictors.extend(b);
    let design = PredictorMatrix::new(&predictors, y.len(), 2);
    let specs = [SmoothSpec::new(0, 8, 0.0), SmoothSpec::new(1, 8, 0.0)];
    let options = GamOptions::default();
    let mut workspace = GamWorkspace::default();
    sample(
        "jacobian_gam_fit_fixed_penalty",
        || {
            fit_gam(
                black_box(&design),
                black_box(&y),
                &specs,
                &options,
                &FaerBackend,
                black_box(&mut workspace),
            )
            .unwrap()
        },
        |fit| {
            near(fit.smooth_derivative(0, 0.3).unwrap(), 0.6, 1e-4);
            near(fit.smooth_derivative(1, 0.5).unwrap(), 3.0, 1e-4);
        },
    );
    let gam = fit_gam(&design, &y, &specs, &options, &FaerBackend, &mut workspace).unwrap();
    sample(
        "jacobian_gam_gradient_at_coordinate",
        || {
            [
                black_box(&gam).smooth_derivative(0, 0.3).unwrap(),
                black_box(&gam).smooth_derivative(1, 0.5).unwrap(),
            ]
        },
        |v| {
            near(v[0], 0.6, 1e-4);
            near(v[1], 3.0, 1e-4);
        },
    );
    sample(
        "jacobian_gam_derivative_basis",
        || {
            [
                black_box(&gam).smooth_basis_derivative(0, 0.3).unwrap(),
                black_box(&gam).smooth_basis_derivative(1, 0.5).unwrap(),
            ]
        },
        |v| {
            for column in v {
                assert_eq!(column.len(), 8);
                near(column.iter().sum(), 0.0, 1e-8);
            }
        },
    );
}

fn quasi(fixtures: &Json) {
    for (name, kink) in [("rd", false), ("kink", true)] {
        let data = &fixtures[name];
        let x: Vec<f64> = field(data, "x");
        let y: Vec<f64> = field(data, "y");
        let t: Vec<f64> = field(data, "t");
        sample(
            if kink {
                "regression_kink_local_polynomial_rbc"
            } else {
                "fuzzy_rd_local_polynomial_rbc"
            },
            || {
                fit_local_polynomial_ratio(
                    black_box(&x),
                    black_box(&y),
                    black_box(&t),
                    0.0,
                    1.0,
                    kink,
                )
                .unwrap()
            },
            |fit| {
                near(fit.estimate, 3.0, 1e-8);
                near(fit.first_stage, if kink { 0.8 } else { 0.5 }, 1e-8);
            },
        );
    }

    let y: Vec<f64> = field(&fixtures["simplex"], "y");
    let units: Vec<String> = field(&fixtures["simplex"], "unit");
    let periods: Vec<i64> = field(&fixtures["simplex"], "time");
    sample(
        "synthetic_simplex_with_placebos",
        || {
            fit_synthetic_control(
                black_box(&y),
                black_box(&units),
                black_box(&periods),
                "treated",
                5,
            )
            .unwrap()
        },
        |fit| near(fit.effect, 5.0, 1e-5),
    );
    sample(
        "synthetic_exact_randomization",
        || {
            exact_synthetic_unit_randomization_test(
                black_box(&y),
                black_box(&units),
                black_box(&periods),
                "treated",
                5,
            )
            .unwrap()
        },
        |test| {
            assert_eq!(test.statistics.len(), 4);
            assert!((0.25..=1.0).contains(&test.p_value));
        },
    );

    let y: Vec<f64> = field(&fixtures["augmented"], "y");
    let units: Vec<String> = field(&fixtures["augmented"], "unit");
    let periods: Vec<i64> = field(&fixtures["augmented"], "time");
    sample(
        "synthetic_ridge_augmentation",
        || {
            fit_augmented_synthetic_control(
                black_box(&y),
                black_box(&units),
                black_box(&periods),
                "treated",
                4,
                1e-8,
            )
            .unwrap()
        },
        |fit| near(fit.effect, 5.0, 1e-4),
    );
}

fn instrumental_variables(fixtures: &Json, ctx: &ExecutionContext) {
    let law = BinaryIvLaw { cells: field(fixtures, "iv_cells") };
    let truth: [f64; 2] = field(fixtures, "iv_truth");
    sample(
        "iv_response_type_bounds",
        || binary_iv_ate_bounds(black_box(law)).unwrap(),
        |set| {
            near(set.lower, truth[0], 1e-9);
            near(set.upper, truth[1], 1e-9);
        },
    );

    let mut columns = [vec![], vec![], vec![]];
    for (arm, cells) in law.cells.iter().enumerate() {
        for (prob, (y, t)) in cells.iter().zip([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]) {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the product is a non-negative whole row count of at most 10 000"
            )]
            let count = (prob * 10_000.0).round() as usize;
            for (column, value) in columns.iter_mut().zip([y, t, arm as f64]) {
                column.extend(std::iter::repeat_n(value, count));
            }
        }
    }
    let data = TabularData::from_f64_columns(
        ["y", "d", "z"].into_iter().zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap();
    let var = VariableId::from_raw;
    let query = IvBoundsQuery::new(var(0), var(1), var(2));
    let point = IvBoundsEstimator::new();
    let bootstrap = IvBoundsEstimator::new().with_bootstrap_replicates(200);
    let prepared = point.prepare(&data, &query).unwrap();
    sample(
        "iv_read_binary_columns",
        || point.prepare(black_box(&data), &query).unwrap(),
        |fit| assert_eq!(fit.rows(), 20_000),
    );
    sample(
        "iv_aggregate_and_solve",
        || point.estimate(black_box(&prepared), ctx).unwrap(),
        |fit| near(fit.lower, truth[0], 1e-9),
    );
    sample(
        "iv_sample_bootstrap_200",
        || bootstrap.estimate(black_box(&prepared), ctx).unwrap(),
        |fit| assert!(fit.interval.unwrap().replicates >= 180),
    );
    sample(
        "iv_bayesian_endpoints_400",
        || point.estimate_bayesian(black_box(&prepared), 400, ctx).unwrap(),
        |fit| assert_eq!(fit.posterior.as_ref().unwrap().n_draws, 400),
    );
}

fn regimes(f: &Json, ctx: &ExecutionContext) {
    let baseline: Vec<f64> = field(f, "baseline");
    let outcome: Vec<f64> = field(f, "outcomes");
    let realized: Vec<bool> =
        field::<Vec<[bool; 2]>>(f, "treatment").into_iter().flatten().collect();
    let folds: Vec<u32> = field(f, "folds");
    let fixed: Vec<f64> = field::<Vec<[f64; 2]>>(f, "fixed").into_iter().flatten().collect();
    let q: Vec<f64> = field::<Vec<[f64; 2]>>(f, "q").into_iter().flatten().collect();
    let n = outcome.len();
    let actions = vec![true; 2 * n];
    let probability = vec![0.5; 2 * n];
    let censoring = vec![1.0; 2 * n];
    let observed = vec![true; 2 * n];
    let histories = SubjectHistories {
        treatment: &realized,
        treatment_probability: &probability,
        outcome_observed: &observed[..n],
        censoring_probability: &censoring,
        periods: 2,
        minimum_probability: 0.01,
    };
    let seq =
        SequentialDrInputs { actions: &actions, observation_history: &observed, q_predictions: &q };
    sample(
        "regime_ipw_cumulative_weights",
        || evaluate_regime_value(black_box(&outcome), &histories, &actions).unwrap(),
        |fit| near(fit.value, 5.5, 1e-10),
    );
    sample(
        "regime_g_formula_fixed_q_value",
        || {
            evaluate_g_formula_value(
                black_box(&fixed),
                &actions,
                &probability,
                &censoring,
                n,
                2,
                0.01,
            )
            .unwrap()
        },
        |fit| near(fit.value, 3.25, 1e-10),
    );
    sample(
        "regime_sequential_dr_backward_score",
        || evaluate_sequential_dr_value(black_box(&outcome), &histories, &seq).unwrap(),
        |fit| near(fit.value, 5.5, 1e-10),
    );
    let fitted = FittedRegimeRows {
        baseline: &baseline,
        actions: &realized,
        outcomes: &outcome,
        folds: &folds,
    };
    sample(
        "regime_crossfit_cells_and_refit_bootstrap_199",
        || estimate_fitted_regime_q(black_box(&fitted), [true; 2], None, 199, ctx).unwrap(),
        |fit| {
            near(fit.value, 5.5, 1e-10);
            assert_eq!(fit.replicates_ok, 199);
        },
    );
    let summary =
        evaluate_g_formula_value(&fixed, &actions, &probability, &censoring, n, 2, 0.01).unwrap();
    sample(
        "regime_fixed_q_subject_score_interval",
        || {
            g_formula_fixed_q_pointwise_interval_95(black_box(&summary), black_box(&fixed), n, 2)
                .unwrap()
        },
        |(se, bounds)| assert!(*se > 0.0 && bounds[0] < 3.25 && bounds[1] > 3.25),
    );
}

fn recovery(path: &Path, fixtures: &Json, ctx: &ExecutionContext) {
    use antecedent_estimate::recovery_sampled::{
        ObservationPattern, ObservationRow, SampledObservationInput, SampledRecoveryConfig,
        estimate_sampled_recovery,
    };
    let framed = std::fs::read(path).unwrap();
    let contents = framed.strip_prefix(b"ANTECEDENT-OBSERVATION-RECOVERY\x01").unwrap();
    let (names, artifact): (Vec<String>, Vec<u8>) = antecedent_io::from_cbor(contents).unwrap();
    let verified =
        RecoveryArtifactWire::consume_with_limits(&artifact, RecoveryConsumeLimits::default(), ctx)
            .unwrap();
    let variable = |label: &str| {
        let position = names.iter().position(|v| v == label).unwrap();
        VariableId::from_raw(u32::try_from(position).expect("a variable position fits u32"))
    };
    let treatment = variable("t");
    let outcome = variable("y");
    let observed = verified.wire.observed_law.to_law().unwrap();

    sample(
        "observation_recovery_exact_factor_evaluation",
        || {
            evaluate_exact_recovery(black_box(&verified.derivation), black_box(&observed), ctx)
                .unwrap()
        },
        |law| near(law.law().probabilities().iter().sum(), 1.0, 1e-10),
    );
    let requests = [0.0, 1.0].map(|value| Assignment::from_pairs([(treatment, Value::f64(value))]));
    let limits = ExactEvaluationLimits {
        operations: verified.wire.operation_limit,
        depth: verified.wire.depth_limit,
    };
    sample(
        "observation_recovery_two_recovered_effects",
        || {
            requests.each_ref().map(|request| {
                evaluate_recovered_effect(
                    black_box(&verified.derivation),
                    black_box(&verified.recovered),
                    request.clone(),
                    limits,
                    ctx,
                )
                .unwrap()
            })
        },
        |effects| {
            near(effects[0].mean(outcome).unwrap(), 0.32, 1e-10);
            near(effects[1].mean(outcome).unwrap(), 0.70, 1e-10);
        },
    );
    let patterns: Vec<(u64, u8, u8, u8)> = field(fixtures, "sampled_recovery");
    let input = SampledObservationInput {
        snapshot_id: "gap-v1".into(),
        rows: patterns
            .into_iter()
            .map(|(id, responses, proxies, fully)| ObservationRow {
                id,
                pattern: ObservationPattern { responses, proxies, fully },
            })
            .collect(),
    };
    let config = SampledRecoveryConfig::bca(7);
    sample(
        "observation_recovery_whole_row_bca_2000",
        || {
            estimate_sampled_recovery(
                black_box(&verified.derivation),
                black_box(&input),
                &config,
                ctx,
            )
            .unwrap()
        },
        |result| {
            assert_eq!(result.replicate_effects.len(), 2000);
            assert_eq!(result.failed_replicates, 0);
            near(result.effect, field(fixtures, "sampled_effect_truth"), 1e-10);
        },
    );
}

fn frontdoor() {
    use antecedent_core::AverageEffectQuery;
    use antecedent_graph::{Admg, DenseNodeId};
    use antecedent_identify::{IdIdentifier, IdentificationStatus, IdentificationWorkspace};

    let mut graph = Admg::with_variables(3);
    let node = DenseNodeId::from_raw;
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(2)).unwrap();
    let engine = IdIdentifier::new();
    let prepared = engine.prepare(&graph).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(2));
    let mut workspace = IdentificationWorkspace::default();
    sample(
        "frontdoor_admg_general_id",
        || {
            engine
                .identify_ate(black_box(&prepared), black_box(&query), black_box(&mut workspace))
                .unwrap()
        },
        |result| {
            assert!(matches!(result.status, IdentificationStatus::NonparametricallyIdentified));
            assert!(!result.estimands.is_empty());
        },
    );
}

fn predictive() {
    use antecedent_validate::predictive_assessment::{
        DependenceDeclaration, brier_binary, crps_ensemble_energy_sorted, variance_of_mean,
    };
    let outcomes: Vec<_> = (0..256).map(|i| i % 2 == 1).collect();
    let scores = || {
        outcomes.iter().map(|&y| brier_binary(0.75, y) - brier_binary(0.5, y)).collect::<Vec<_>>()
    };
    sample("predictive_binary_brier_score_pair_batch", scores, |differences| {
        near(differences.iter().sum::<f64>() / 256.0, 0.0625, 1e-12);
    });
    let differences = scores();
    let serial =
        DependenceDeclaration::Serial { time_index: (0..256).collect(), truncation_lag: 3 };
    let oracle = {
        let centered: Vec<_> = differences.iter().map(|d| d - 0.0625).collect();
        let covariance =
            |lag| centered.iter().skip(lag).zip(&centered).map(|(a, b)| a * b).sum::<f64>() / 256.0;
        (covariance(0)
            + (1..=3).map(|lag| 2.0 * (1.0 - lag as f64 / 4.0) * covariance(lag)).sum::<f64>())
            / 256.0
    };
    sample(
        "predictive_serial_bartlett_variance",
        || variance_of_mean(black_box(&differences), &serial, None).unwrap(),
        |v| near(*v, oracle, 1e-12),
    );
    let ensemble = [0.0, 1.0, 2.0, 3.0];
    let real: Vec<_> = (0..256).map(|i| 0.25 + f64::from(i % 4)).collect();
    sample(
        "predictive_empirical_crps_sorted_batch",
        || {
            real.iter()
                .map(|&y| crps_ensemble_energy_sorted(black_box(&ensemble), y, false))
                .sum::<f64>()
                / 256.0
        },
        |mean| near(*mean, 0.6875, 1e-12),
    );
}

fn measurement() {
    use antecedent_stats::measurement_error::{
        BinaryErrorRates, DetectionAdjusted, DetectionAnchor, DetectionData, DetectionDeclaration,
        DetectionDirection, DetectionFunction, ExposureErrorStructure, ExposureOutcomeCounts,
        FalsePositiveRate, corrected_exposure_association, detection_adjusted_prevalence,
    };
    let counts = ExposureOutcomeCounts {
        exposed_cases: 520,
        cases: 1000,
        exposed_controls: 260,
        controls: 1000,
    };
    let rates = ExposureErrorStructure::ByOutcome {
        cases: BinaryErrorRates::from_validation_counts(80, 20, 90, 10).unwrap(),
        controls: BinaryErrorRates::from_validation_counts(75, 25, 95, 5).unwrap(),
    };
    sample(
        "measurement_exposure_delta_correction",
        || corrected_exposure_association(black_box(&counts), black_box(&rates), 0.05).unwrap(),
        |result| {
            near(result.prevalence_cases, 0.6, 1e-10);
            near(result.prevalence_controls, 0.3, 1e-10);
            near(result.log_odds_ratio.exp(), 3.5, 1e-10);
        },
    );

    let x: Vec<_> = (0..1000).map(|i| f64::from(i >= 500)).collect();
    let found: Vec<_> = (0..1000).map(|i| i < 100 || (500..640).contains(&i)).collect();
    let data = DetectionData { detected: &found, covariate: &x };
    let full = DetectionDeclaration::Full(DetectionFunction::Table {
        knots: vec![0.0, 1.0],
        values: vec![0.5, 0.7],
    });
    let partial = DetectionDeclaration::Partial {
        direction: DetectionDirection::Nondecreasing,
        anchors: vec![
            DetectionAnchor { covariate: 0.0, lower: 0.4, upper: 0.6 },
            DetectionAnchor { covariate: 1.0, lower: 0.6, upper: 0.8 },
        ],
    };
    sample(
        "measurement_detection_interpolated_correction",
        || {
            detection_adjusted_prevalence(black_box(&data), &full, &FalsePositiveRate::NONE, 0.1)
                .unwrap()
        },
        |result| {
            let DetectionAdjusted::Point(point) = result else { panic!("expected point") };
            near(point.prevalence, 0.4, 1e-10);
        },
    );
    sample(
        "measurement_detection_monotone_envelope",
        || {
            detection_adjusted_prevalence(black_box(&data), &partial, &FalsePositiveRate::NONE, 0.1)
                .unwrap()
        },
        |result| {
            let DetectionAdjusted::Bounds(bounds) = result else { panic!("expected bounds") };
            near(bounds.lower, 0.24 / 0.7, 1e-10);
            near(bounds.upper, 0.24 / 0.5, 1e-10);
        },
    );
}

fn monitoring() {
    use antecedent_stats::adaptive_inference::{
        Sidedness, SpendingFunction, boundaries, first_crossing,
    };
    let fractions = [1.0 / 3.0, 2.0 / 3.0, 1.0];
    let spending = SpendingFunction::OBrienFlemingType;
    let sidedness = Sidedness::OneSidedUpper;
    sample(
        "adaptive_group_sequential_boundary_integration",
        || boundaries(black_box(&fractions), 0.025, spending, sidedness, &|| false).unwrap(),
        |boundaries| {
            for (observed, expected) in boundaries.critical.iter().zip([3.7103, 2.5114, 1.9930]) {
                near(*observed, expected, 2e-4);
            }
        },
    );
    let compiled = boundaries(&fractions, 0.025, spending, sidedness, &|| false).unwrap();
    let statistics = [1.0, 2.0, 2.5];
    sample(
        "adaptive_monitoring_boundary_crossing",
        || first_crossing(black_box(&statistics), black_box(&compiled.critical), sidedness),
        |crossing| assert_eq!(*crossing, Some(2)),
    );
}

fn reliability(ctx: &ExecutionContext) {
    use antecedent_design::decision_reliability::{
        CandidateCoupling, CandidateDraws, CandidateOrigin, DecisionDraws, DrawSegment,
        IntervalRequest, RankingRequest, ReliabilityRequest, SourceParadigm, StreamId,
        StreamPurpose, WithinStreamDependence, assess, derive_uncertainty, rank,
    };
    let segment = DrawSegment::whole(StreamId::new(1, StreamPurpose::Selection, 0, "states"), 512);
    let draws = DecisionDraws {
        utility_unit: "utility".into(),
        producer: "benchmark".into(),
        source: SourceParadigm::KnownLaw,
        coupling: CandidateCoupling::SharedSimulation,
        within_stream: WithinStreamDependence::Independent,
        weights: None,
        repeated_evaluations: 0,
        origin: CandidateOrigin::Enumerated,
        search_record: None,
        candidates: [
            ("A", [3.0, 3.0, 2.0, 2.0]),
            ("B", [2.0, 1.0, 3.0, 2.0]),
            ("C", [1.0, 2.0, 1.0, 2.0]),
        ]
        .into_iter()
        .map(|(id, u)| CandidateDraws {
            id: id.into(),
            utilities: u.repeat(128),
            segment: segment.clone(),
        })
        .collect(),
    };
    let ranking = RankingRequest::default();
    let request = ReliabilityRequest {
        ranking: Some(ranking.clone()),
        ..ReliabilityRequest::expected_utility()
    };
    sample(
        "decision_reliability_paired_draw_ranking",
        || rank(black_box(&draws), &ranking, ctx).unwrap(),
        |r| assert_eq!(r.best_by_expected_utility, "A"),
    );
    sample(
        "decision_reliability_assess",
        || assess(black_box(&draws), None, &request, ctx).unwrap(),
        |r| assert_eq!(r.decided_id, "A"),
    );
    sample(
        "decision_reliability_derive_intervals",
        || {
            derive_uncertainty(
                black_box(&draws),
                None,
                &request,
                &IntervalRequest::marginal(0.95),
                ctx,
            )
            .unwrap()
        },
        |r| {
            assert_eq!(r.decided_id, "A");
            assert_eq!(r.numerical.intervals_reported, 8);
        },
    );
}

fn main() {
    set_counting(false);
    let directory = std::env::args_os().nth(1).expect("path to the exported workflow fixtures");
    let dir = Path::new(&directory);
    let fixtures: Json =
        serde_json::from_slice(&std::fs::read(dir.join("fixtures.json")).unwrap()).unwrap();
    let ctx = ExecutionContext::for_tests(17);
    println!(
        "operation,iterations_per_batch,elapsed_ns_0,elapsed_ns_1,elapsed_ns_2,elapsed_ns_3,elapsed_ns_4,elapsed_ns_5,elapsed_ns_6,allocation_calls,allocated_bytes,peak_extra_live_bytes"
    );
    responses(&fixtures);
    quasi(&fixtures);
    instrumental_variables(&fixtures, &ctx);
    regimes(&fixtures["longitudinal"], &ctx);
    recovery(&dir.join("recovery.cbor"), &fixtures, &ctx);
    frontdoor();
    predictive();
    measurement();
    monitoring();
    reliability(&ctx);
}
