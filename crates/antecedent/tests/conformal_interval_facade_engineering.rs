//! Engineering tests of the conformal interval route: hand-derived intervals on small lattices,
//! the held-out rule, the scoped-assessment rule, standing, composition and the artifact.
//!
//! Every expected value is derived by hand in the comment above it.

#[path = "common/rolling_overlap.rs"]
mod rolling_overlap;

use antecedent::analysis::conformal_interval::{
    AssessmentOffer, ConformalIntervalAssumption, ConformalIntervalSpec, ConformalMethod,
    ConformalPredictor, ConformalPremise, ConformalVariant, CoverageBound, DeclaredLaw,
    IntervalAnnotations, IntervalShape, IntervalStanding, LawDeclaration,
    PreparedConformalInterval, ResultLaw, consume_conformal_interval_artifact,
    coverage_construction, coverage_coordinate, declare_conformal_assumption,
    declared_laws_of_predictor,
};
use antecedent::analysis::evidence_ledger::{
    Lineage, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, Outcome,
    PredictiveAssessmentConsumeLimits, PredictiveTarget, PredictorLaws,
    PreparedPredictiveAssessment, RealizedObservations, ScoreKind, ValidationDesign,
    consume_predictive_assessment_artifact, fit_declaration_from_ledger,
    observation_keys_from_ledger, predictor_law_identity,
};
use antecedent_contract::CoverageRecord;
use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_io::predictive_assessment_artifact::{
    decode_parts_for_test, encode_parts_for_test_with_identity,
};
use antecedent_stats::result_law::{
    Basis, ColumnCoordinate, Coordinates, GaussianLaw, LawEvidence, LawParts, MomentsLaw,
    NormalityBasis, OperationOrigin, ProviderSource, QuantityCoordinates, Reading, Regime, Subject,
};
use antecedent_validate::conformal_interval::detail;
use antecedent_validate::predictive_assessment::{
    PredictiveAssessmentSpec, detail as scope_detail,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn rows(from: u32, to: u32) -> Vec<ObservationId> {
    (from..to).map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

struct Ledger {
    evidence: EvidenceLedger,
    train: SourceId,
    calibration: SourceId,
    assessed: SourceId,
}

fn ledger() -> Ledger {
    let mut ledger = EvidenceLedger::new();
    let mut add = |label: &str, from: u32, to: u32| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(rows(from, to)),
            )
            .unwrap()
    };
    let train = add("train", 0, 50);
    let calibration = add("calibration", 100, 109);
    let assessed = add("assessed", 200, 204);
    Ledger { evidence: ledger, train, calibration, assessed }
}

fn target(horizon: Horizon, population: &str) -> PredictiveTarget {
    PredictiveTarget::new("outcome", horizon, population, "units")
}

fn predictor(
    model: &str,
    laws: Vec<ForecastLaw>,
    fit: FitDeclaration,
    target: PredictiveTarget,
) -> PredictorLaws {
    PredictorLaws {
        name: "m".to_owned(),
        source: LawSource::Native { model: model.to_owned() },
        target,
        laws,
        fit,
    }
}

/// The nine calibration outcomes of the split lattice: with every calibration law `N(0, 1)` the
/// absolute residuals are exactly `1, ..., 9`.
const SPLIT_OUTCOMES: [f64; 9] = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0];

fn spec_with(
    l: &Ledger,
    model: &str,
    fit: FitDeclaration,
    target_of_interval: PredictiveTarget,
    method: ConformalMethod,
    alpha: f64,
) -> ConformalIntervalSpec {
    let law_target = target(Horizon::Contemporaneous, "cohort");
    ConformalIntervalSpec {
        target: target_of_interval,
        calibration: declared_laws_of_predictor(&predictor(
            model,
            vec![ForecastLaw::gaussian(0.0, 1.0); 9],
            fit.clone(),
            law_target.clone(),
        ))
        .unwrap(),
        calibration_keys: observation_keys_from_ledger(&l.evidence, l.calibration).unwrap(),
        outcomes: SPLIT_OUTCOMES.to_vec(),
        fit: fit.clone(),
        test: declared_laws_of_predictor(&predictor(
            model,
            vec![ForecastLaw::gaussian(10.0, 1.0)],
            fit,
            law_target,
        ))
        .unwrap(),
        method,
        alpha,
    }
}

fn split_spec(l: &Ledger) -> ConformalIntervalSpec {
    let fit = fit_declaration_from_ledger(&l.evidence, &[l.train]).unwrap();
    spec_with(l, "m", fit, target(Horizon::Contemporaneous, "cohort"), ConformalMethod::Split, 0.2)
}

#[test]
fn split_conformal_on_nine_residuals_takes_the_eighth_smallest() {
    // Residuals 1..9, alpha = 0.2, n = 9: k = ceil((9 + 1) * 0.8) = 8, so the half-width is the
    // 8th smallest residual, 8. The test law is N(10, 1) with mean 10: the interval is
    // [10 - 8, 10 + 8] = [2, 18].
    let l = ledger();
    let spec = split_spec(&l);
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    assert_eq!(report.outcome.variant, ConformalVariant::Split);
    assert_eq!((report.outcome.rank, report.outcome.calibration_count), (Some(8), 9));
    assert!(close(report.outcome.width, 8.0, 1e-12));
    let interval = report.intervals()[0];
    assert_eq!(interval.shape, IntervalShape::Finite);
    assert!(close(interval.lower, 2.0, 1e-12) && close(interval.upper, 18.0, 1e-12));
    // The premise is stated on the interval, with its marginal coverage bound 1 - alpha = 0.8.
    assert_eq!(report.outcome.premise, ConformalPremise::ExchangeableFixedPredictor);
    assert!(report.assumption().contains("exchangeable"));
    assert!(matches!(
        report.outcome.coverage_lower_bound,
        CoverageBound::Computed(bound) if close(bound, 0.8, 1e-12)
    ));
    assert!(close(report.level, 0.8, 1e-12));
    // The interval applies to the identity of the laws it was calibrated on.
    let identity = predictor_law_identity(&predictor(
        "m",
        vec![ForecastLaw::gaussian(0.0, 1.0)],
        spec.fit.clone(),
        target(Horizon::Contemporaneous, "cohort"),
    ))
    .unwrap();
    assert_eq!(report.law_identity, identity);
    assert_eq!(report.standing, IntervalStanding::NotMeasured);
}

#[test]
fn calibration_observations_that_overlap_the_fit_are_refused() {
    // The model was fitted on the training rows and on the calibration rows: every one of the
    // nine calibration observations is in the fit set.
    let mut l = ledger();
    let model =
        l.evidence
            .add_source(SourceDeclaration::new("model", SourceKind::FittedModel).with_lineage(
                Lineage::DerivedFromUsedData { inputs: vec![l.train, l.calibration] },
            ))
            .unwrap();
    let fit = fit_declaration_from_ledger(&l.evidence, &[model]).unwrap();
    let spec = spec_with(
        &l,
        "m",
        fit,
        target(Horizon::Contemporaneous, "cohort"),
        ConformalMethod::Split,
        0.2,
    );
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "evidence_double_counted");
    assert_eq!(refusal.detail, detail::CALIBRATION_OVERLAPS_FIT);

    // A fit the ledger cannot decide is not read as held out.
    let undeclared = l
        .evidence
        .add_source(SourceDeclaration::new("provider_model", SourceKind::ExternalClaim))
        .unwrap();
    let fit = fit_declaration_from_ledger(&l.evidence, &[undeclared]).unwrap();
    let spec = spec_with(
        &l,
        "m",
        fit,
        target(Horizon::Contemporaneous, "cohort"),
        ConformalMethod::Split,
        0.2,
    );
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "evidence_overlap_unknown");
    assert_eq!(refusal.detail, detail::OVERLAP_UNDECIDED);
}

fn assessed_predictor(l: &Ledger, model: &str) -> (PredictiveAssessmentSpec, PredictorLaws) {
    let t = target(Horizon::Contemporaneous, "cohort");
    let predictor = predictor(
        model,
        vec![ForecastLaw::gaussian(0.0, 1.0); 4],
        FitDeclaration::NotFitted,
        t.clone(),
    );
    let keys = observation_keys_from_ledger(&l.evidence, l.assessed).unwrap();
    let outcomes = (0..4).map(|i| Outcome::Real(f64::from(i) * 0.25)).collect();
    let mut spec = PredictiveAssessmentSpec::new(
        RealizedObservations { target: t, ids: keys, outcomes },
        vec![predictor.clone()],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    (spec, predictor)
}

#[test]
fn an_assessment_is_rejected_for_another_law_population_or_horizon() {
    let l = ledger();
    let (assessment_spec, _) = assessed_predictor(&l, "m");
    let assessment = PreparedPredictiveAssessment::assess(&assessment_spec, &ctx()).unwrap();
    let offer = AssessmentOffer { record: assessment.scope(), predictor: "m" };
    let annotations = IntervalAnnotations { coverage_record: None, assessment: Some(offer) };
    let interval = |model: &str, interval_target: PredictiveTarget| {
        let spec = spec_with(
            &l,
            model,
            FitDeclaration::NotFitted,
            interval_target,
            ConformalMethod::Split,
            0.2,
        );
        PreparedConformalInterval::calibrate(&spec, &annotations, &ctx())
    };

    // The same law, population and horizon: the assessment attests the law and leaves the
    // interval's standing where it was.
    let own = interval("m", target(Horizon::Contemporaneous, "cohort")).unwrap();
    let attested = own.report().assessment.as_ref().unwrap();
    assert_eq!(attested.predictor, "m");
    assert_eq!(attested.scores, vec!["crps".to_owned()]);
    assert_eq!(own.report().standing, IntervalStanding::NotMeasured);

    // Another law identity (another model label).
    let refusal = interval("other_model", target(Horizon::Contemporaneous, "cohort")).unwrap_err();
    assert_eq!(refusal.code, "quantity_semantics_mismatch");
    assert_eq!(refusal.detail, scope_detail::SCOPE_LAW_MISMATCH);
    // Another population.
    let refusal = interval("m", target(Horizon::Contemporaneous, "sub-cohort")).unwrap_err();
    assert_eq!(refusal.detail, scope_detail::SCOPE_POPULATION_MISMATCH);
    // Another horizon.
    let refusal = interval("m", target(Horizon::Steps(2), "cohort")).unwrap_err();
    assert_eq!(refusal.detail, scope_detail::SCOPE_HORIZON_MISMATCH);
}

#[test]
fn an_assessment_with_no_law_identity_attests_nothing_until_it_is_bound() {
    let l = ledger();
    let (assessment_spec, _) = assessed_predictor(&l, "m");
    let assessment = PreparedPredictiveAssessment::assess(&assessment_spec, &ctx()).unwrap();
    let bytes = assessment.export("assessment").unwrap();
    // An artifact carries its scope: the consumed assessment is bound and attests for exactly
    // the use it names.
    let sealed = consume_predictive_assessment_artifact(
        &bytes,
        Some(assessment.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert!(sealed.scope().is_bound());
    assert_eq!(sealed.scope().digest(), assessment.scope().digest());
    // An artifact written without a scope stores no law identity: the consumed assessment is
    // unbound.
    let (mut meta, numbers, keys) = decode_parts_for_test(&bytes).unwrap();
    meta.scope = None;
    let without_scope = encode_parts_for_test_with_identity(
        &meta,
        &numbers,
        &keys,
        "assessment",
        &assessment.identity().digest,
    )
    .unwrap();
    let consumed = consume_predictive_assessment_artifact(
        &without_scope,
        Some(assessment.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert!(!consumed.scope().is_bound());
    let spec = spec_with(
        &l,
        "m",
        FitDeclaration::NotFitted,
        target(Horizon::Contemporaneous, "cohort"),
        ConformalMethod::Split,
        0.2,
    );
    let offer = AssessmentOffer { record: consumed.scope(), predictor: "m" };
    let refusal = PreparedConformalInterval::calibrate(
        &spec,
        &IntervalAnnotations { coverage_record: None, assessment: Some(offer) },
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(refusal.detail, scope_detail::SCOPE_UNBOUND);

    // Binding to the scope digest the producer retained restores the attestation; another
    // digest does not bind.
    let wrong = consumed.clone().bind_scope("not-a-scope-digest").unwrap_err();
    assert_eq!(wrong.detail, scope_detail::SCOPE_LAW_MISMATCH);
    let bound = consumed.bind_scope(&assessment.scope().digest()).unwrap();
    let offer = AssessmentOffer { record: bound.scope(), predictor: "m" };
    let prepared = PreparedConformalInterval::calibrate(
        &spec,
        &IntervalAnnotations { coverage_record: None, assessment: Some(offer) },
        &ctx(),
    )
    .unwrap();
    assert!(prepared.report().assessment.is_some());
}

fn declaration() -> LawDeclaration {
    let d = |tag: u8| SemanticDigest::from_bytes([tag; 32]);
    let quantity = QuantityCoordinates {
        population: d(2),
        regime: Regime::observed().labelled(d(3)),
        horizon: d(4),
        functional: d(5),
        units: d(6),
    };
    LawDeclaration::new(LawParts {
        declaration: d(1),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
        provider: d(7),
        source: ProviderSource::Native { mechanism_version: d(8) },
        reading: Reading::Observational,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::none(),
    })
    .expect("an observational declaration")
}

fn composed(law: ResultLaw, n: usize) -> Vec<DeclaredLaw> {
    vec![DeclaredLaw::new(law, declaration(), OperationOrigin::Form).unwrap(); n]
}

fn standard_normal() -> ResultLaw {
    ResultLaw::Gaussian(
        GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).unwrap(),
    )
}

fn composed_spec(
    l: &Ledger,
    calibration: &[DeclaredLaw],
    test_law: &ResultLaw,
    method: ConformalMethod,
    outcomes: Vec<f64>,
    alpha: f64,
) -> ConformalIntervalSpec {
    ConformalIntervalSpec {
        target: target(Horizon::Contemporaneous, "cohort"),
        calibration: calibration.to_vec(),
        calibration_keys: observation_keys_from_ledger(&l.evidence, l.calibration)
            .unwrap()
            .into_iter()
            .take(outcomes.len())
            .collect(),
        outcomes,
        fit: FitDeclaration::NotFitted,
        test: composed(test_law.clone(), 1),
        method,
        alpha,
    }
}

#[test]
fn conformalized_quantiles_need_a_declared_quantile() {
    let l = ledger();
    let method = ConformalMethod::ConformalizedQuantile {
        lower_level: 0.25,
        upper_level: 0.75,
        tolerance: 1e-9,
    };
    // A law with a mean and a covariance and no declared basis declares no quantile.
    let moments = ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap());
    let spec = composed_spec(
        &l,
        &composed(moments.clone(), 9),
        &moments,
        method.clone(),
        SPLIT_OUTCOMES.to_vec(),
        0.2,
    );
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "external_capability_missing");
    assert_eq!(refusal.detail, detail::OPERATION_NOT_DECLARED);
    // The same laws are accepted by the split method, which needs only the mean.
    let split = composed_spec(
        &l,
        &composed(moments.clone(), 9),
        &moments,
        ConformalMethod::Split,
        SPLIT_OUTCOMES.to_vec(),
        0.2,
    );
    assert!(
        PreparedConformalInterval::calibrate(&split, &IntervalAnnotations::default(), &ctx())
            .is_ok()
    );

    // A Gaussian law declares its quantile. With q = z_{0.75} = 0.6744897501960817 and
    // outcomes y_i = q + i the scores max(-q - y_i, y_i - q) are exactly i = 1..9; k = 8 gives
    // the correction 8 and the interval for N(0, 1) is [-q - 8, q + 8].
    let q = 0.674_489_750_196_081_7;
    let outcomes: Vec<f64> = (1..=9).map(|i| q + f64::from(i)).collect();
    let spec = composed_spec(
        &l,
        &composed(standard_normal(), 9),
        &standard_normal(),
        method,
        outcomes,
        0.2,
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    assert_eq!(report.outcome.variant, ConformalVariant::ConformalizedQuantile);
    assert_eq!(report.outcome.rank, Some(8));
    assert!(close(report.outcome.width, 8.0, 1e-6));
    let interval = report.intervals()[0];
    assert!(close(interval.lower, -q - 8.0, 1e-6) && close(interval.upper, q + 8.0, 1e-6));
    assert!(!interval.crossed);
}

#[test]
fn a_law_that_retains_only_draws_is_read_through_them_as_an_empirical_predictor() {
    use antecedent_stats::result_law::{AlignmentKey, DrawsLaw};
    // Every law retains the draws 0, 1, 2: its empirical mean is 1. The scores |y - 1| of the
    // outcomes 1, -2, 3, -4, 5, -6, 7, -8, 9 are 0, 3, 2, 5, 4, 7, 6, 9, 8, in order 0, 2, 3,
    // 4, 5, 6, 7, 8, 9. With alpha = 0.2 and n = 9 the rank is ceil(10 * 0.8) = 8 and the
    // half-width the 8th score, 8: the interval about the test mean 1 is [-7, 9].
    let l = ledger();
    let draws = ResultLaw::Draws(
        DrawsLaw::new(vec![0.0, 1.0, 2.0], 1, None, AlignmentKey::Unaligned).unwrap(),
    );
    let spec = composed_spec(
        &l,
        &composed(draws.clone(), 9),
        &draws,
        ConformalMethod::Split,
        SPLIT_OUTCOMES.to_vec(),
        0.2,
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    assert_eq!(report.predictor, ConformalPredictor::EmpiricalDraws);
    assert!(close(report.outcome.width, 8.0, 1e-12));
    let interval = report.intervals()[0];
    assert!(close(interval.lower, -7.0, 1e-12) && close(interval.upper, 9.0, 1e-12));
}

#[test]
fn a_law_that_declares_the_operation_through_no_form_and_retains_no_draws_is_refused() {
    use antecedent_stats::result_law::Operation;
    // A law that declares only a CDF has no mean and retains no draws: nothing is approximated.
    let l = ledger();
    let spec = {
        let mut spec = composed_spec(
            &l,
            &composed(standard_normal(), 9),
            &standard_normal(),
            ConformalMethod::Split,
            SPLIT_OUTCOMES.to_vec(),
            0.2,
        );
        let provider = DeclaredLaw::new(
            standard_normal(),
            declaration(),
            OperationOrigin::Provider { capabilities: vec![Operation::Cdf] },
        )
        .unwrap();
        spec.test = vec![provider];
        spec
    };
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.detail, detail::OPERATION_NOT_DECLARED);
}

#[test]
fn adaptive_inference_over_a_short_sequence_moves_the_level_by_hand() {
    // alpha = 0.5, gamma = 0.2, every prediction 0, outcomes 1, 3, 0:
    //   step 1: empty window, whole line, covered; level 0.5 + 0.2 * (0.5 - 0) = 0.6
    //   step 2: window {1}, rank ceil(2 * 0.4) = 1, half-width 1; |3| misses;
    //           level 0.6 + 0.2 * (0.5 - 1) = 0.5
    //   step 3: window {1, 3}, rank ceil(3 * 0.5) = 2, half-width 3; |0| is covered;
    //           level 0.5 + 0.2 * (0.5 - 0) = 0.6
    // The test interval uses the window {0, 1, 3} at level 0.6: rank ceil(4 * 0.4) = 2, so the
    // half-width is 1 and the interval for the mean 0 of N(0, 1) is [-1, 1].
    let l = ledger();
    let method = ConformalMethod::Adaptive { gamma: 0.2, window: 10, initial_alpha: None };
    let spec = composed_spec(
        &l,
        &composed(standard_normal(), 3),
        &standard_normal(),
        method,
        vec![1.0, 3.0, 0.0],
        0.5,
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    let summary = report.outcome.adaptive.unwrap();
    assert_eq!((summary.steps, summary.misses), (3, 1));
    assert!(close(summary.final_alpha, 0.6, 1e-12));
    assert!(close(summary.miss_frequency, 1.0 / 3.0, 1e-12));
    assert_eq!(report.outcome.rank, Some(2));
    let interval = report.intervals()[0];
    assert!(close(interval.lower, -1.0, 1e-12) && close(interval.upper, 1.0, 1e-12));
    assert_eq!(report.outcome.premise, ConformalPremise::BoundedStepLongRunFrequency);
    assert!(report.assumption().contains("long-run"));
    assert_eq!(report.outcome.coverage_lower_bound, CoverageBound::NotComputed);
}

#[test]
fn a_rolling_window_weights_the_latest_rows_and_states_the_weighted_premise() {
    // Residuals 1..5 in time order, window 3: weights (0, 0, 1, 1, 1), total 3, alpha 0.4.
    // Target mass 0.6 * (3 + 1) = 2.4. Ordered by score the cumulative weights are
    // 0, 0, 1, 2, 3: the first to reach 2.4 is the score 5, so the half-width is 5. No
    // distances were declared, so the coverage gap is not computed.
    let l = ledger();
    let method = ConformalMethod::Rolling { window: 3, distances: None };
    let spec = composed_spec(
        &l,
        &composed(standard_normal(), 5),
        &standard_normal(),
        method,
        vec![1.0, -2.0, 3.0, -4.0, 5.0],
        0.4,
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    assert!(close(report.outcome.width, 5.0, 1e-12));
    assert_eq!(
        report.outcome.premise,
        ConformalPremise::DeclaredWeights { distances_declared: false }
    );
    assert_eq!(
        report.assumption(),
        "the weights are fixed before the calibration outcomes are seen and the test point has \
         weight one: the rows are not assumed exchangeable, and no total-variation distances \
         were declared, so the coverage gap is not computed; conditional coverage is not claimed"
    );
    assert_eq!(report.outcome.effective_rows, 3);
    assert_eq!(report.outcome.coverage_gap, CoverageBound::NotComputed);

    let method = ConformalMethod::Rolling { window: 3, distances: Some(vec![0.25; 5]) };
    let spec = composed_spec(
        &l,
        &composed(standard_normal(), 5),
        &standard_normal(),
        method,
        vec![1.0, -2.0, 3.0, -4.0, 5.0],
        0.4,
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    assert_eq!(
        report.outcome.premise,
        ConformalPremise::DeclaredWeights { distances_declared: true }
    );
    assert_eq!(
        report.assumption(),
        "the weights are fixed before the calibration outcomes are seen and the test point has \
         weight one: the rows are not assumed exchangeable, and coverage holds up to the gap \
         sum(w_i d_i) / (sum(w) + 1), where each d_i in [0, 1] is the total variation of that \
         calibration row's law from the test law; conditional coverage is not claimed"
    );
}

fn another_population() -> LawDeclaration {
    let d = |tag: u8| SemanticDigest::from_bytes([tag; 32]);
    let quantity = QuantityCoordinates {
        population: d(22),
        regime: Regime::observed().labelled(d(3)),
        horizon: d(4),
        functional: d(5),
        units: d(6),
    };
    declaration().with_coordinates(Coordinates::uniform(ColumnCoordinate::new(quantity))).unwrap()
}

fn spec_for_population(l: &Ledger, variant: ConformalMethod) -> ConformalIntervalSpec {
    let mut spec = composed_spec(
        l,
        &composed(standard_normal(), 9),
        &standard_normal(),
        variant,
        SPLIT_OUTCOMES.to_vec(),
        0.2,
    );
    spec.test = vec![
        DeclaredLaw::new(standard_normal(), another_population(), OperationOrigin::Form).unwrap(),
    ];
    spec
}

#[test]
fn a_test_population_that_differs_is_refused_with_its_assumption_and_runs_once_declared() {
    // The test law is declared for another population than the calibration laws. Split
    // conformal needs the scores to be exchangeable across the two: the refusal supplies that as
    // an assumption to declare, and the interval runs once it is, listing the obligation.
    let l = ledger();
    let spec = spec_for_population(&l, ConformalMethod::Split);
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "bridge_assumption_missing");
    assert_eq!(refusal.detail, detail::ASSUMPTION_REQUIRED);
    assert!(refusal.message.contains("exchangeable"));

    let mut declared = spec.clone();
    declared.test = declare_conformal_assumption(
        ConformalIntervalAssumption::ScoreExchangeability,
        &spec.calibration,
        &spec.test,
    )
    .unwrap();
    let prepared =
        PreparedConformalInterval::calibrate(&declared, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let report = prepared.report();
    // The scores are 1..=9 and the half-width the 8th, 8, about the test mean 0: [-8, 8].
    let interval = report.intervals()[0];
    assert!(close(interval.lower, -8.0, 1e-12) && close(interval.upper, 8.0, 1e-12));
    let kinds: Vec<&str> = report.obligations.iter().map(|(kind, _)| kind.as_str()).collect();
    assert!(kinds.contains(&"conformal_score_exchangeability"));
    assert!(kinds.contains(&"conformal_exchangeability"));
    assert_eq!(report.reading, "observational");
}

#[test]
fn declared_weights_supply_a_difference_of_population_without_an_assumption() {
    // Equal weights of 1 on the 9 calibration rows: total 9, target mass 0.8 * 10 = 8, and the
    // cumulative weights by score are 1, 2, ..., 9, so the half-width is the 8th score, 8,
    // as for the split rank: the interval about the test mean 0 is [-8, 8].
    let l = ledger();
    let spec = spec_for_population(
        &l,
        ConformalMethod::Weighted { weights: vec![1.0; 9], distances: None },
    );
    let prepared =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    let interval = prepared.report().intervals()[0];
    assert!(close(interval.lower, -8.0, 1e-12) && close(interval.upper, 8.0, 1e-12));
    let kinds: Vec<&str> =
        prepared.report().obligations.iter().map(|(kind, _)| kind.as_str()).collect();
    assert!(kinds.contains(&"conformal_declared_weights"));
}

#[test]
fn a_regime_that_differs_needs_the_residual_invariance_even_under_declared_weights() {
    let l = ledger();
    let d = |tag: u8| SemanticDigest::from_bytes([tag; 32]);
    let quantity = QuantityCoordinates {
        population: d(2),
        regime: Regime::observed().labelled(d(33)),
        horizon: d(4),
        functional: d(5),
        units: d(6),
    };
    let other = declaration()
        .with_coordinates(Coordinates::uniform(ColumnCoordinate::new(quantity)))
        .unwrap();
    let mut spec = spec_for_population(
        &l,
        ConformalMethod::Weighted { weights: vec![1.0; 9], distances: None },
    );
    spec.test = vec![DeclaredLaw::new(standard_normal(), other, OperationOrigin::Form).unwrap()];
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.detail, detail::ASSUMPTION_REQUIRED);
    assert!(refusal.message.contains("residual law"));
}

#[test]
fn a_difference_of_units_is_refused_whatever_is_declared() {
    let l = ledger();
    let d = |tag: u8| SemanticDigest::from_bytes([tag; 32]);
    let quantity = QuantityCoordinates {
        population: d(2),
        regime: Regime::observed().labelled(d(3)),
        horizon: d(4),
        functional: d(5),
        units: d(66),
    };
    let other = declaration()
        .with_coordinates(Coordinates::uniform(ColumnCoordinate::new(quantity)))
        .unwrap();
    let mut spec = spec_for_population(&l, ConformalMethod::Split);
    spec.test = vec![DeclaredLaw::new(standard_normal(), other, OperationOrigin::Form).unwrap()];
    let refusal =
        PreparedConformalInterval::calibrate(&spec, &IntervalAnnotations::default(), &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "quantity_semantics_mismatch");
    assert_eq!(refusal.detail, detail::LAW_IDENTITY_MISMATCH);
}

#[test]
fn each_variant_publishes_under_its_own_unit_and_the_interval_names_it() {
    let l = ledger();
    let split = PreparedConformalInterval::calibrate(
        &split_spec(&l),
        &IntervalAnnotations::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(split.unit(), "propagation_chain.conformal_split_interval");
    // Two runs of one request are one program: the identity of the interval is the same.
    let again = PreparedConformalInterval::calibrate(
        &split_spec(&l),
        &IntervalAnnotations::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(split.identity(), again.identity());
    let weighted = spec_for_population(
        &l,
        ConformalMethod::Weighted { weights: vec![1.0; 9], distances: None },
    );
    let weighted =
        PreparedConformalInterval::calibrate(&weighted, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    assert_eq!(weighted.unit(), "propagation_chain.conformal_weighted_interval");
    assert_ne!(split.unit(), weighted.unit());
    // The measurement is the variant's own unit: it is reported, never inherited from another.
    let _ = (split.measurement(), weighted.measurement());
}

#[test]
fn standing_comes_only_from_a_coverage_record_at_the_intervals_own_coordinate() {
    let l = ledger();
    let spec = split_spec(&l);
    let coordinate =
        coverage_coordinate(ConformalVariant::Split, ConformalPremise::ExchangeableFixedPredictor);
    let record = |coordinate: &str, measured: bool, level: f64| CoverageRecord {
        record_id: "coverage:conformal_split".to_owned(),
        coordinate_id: coordinate.to_owned(),
        construction: coverage_construction(ConformalVariant::Split),
        nominal_level: level,
        measured,
    };
    let calibrate = |annotations: IntervalAnnotations<'_>| {
        PreparedConformalInterval::calibrate(&spec, &annotations, &ctx())
    };
    // No record: not measured.
    assert_eq!(
        calibrate(IntervalAnnotations::default()).unwrap().report().standing.label(),
        "not_measured"
    );
    // A wired but unmeasured record: still not measured.
    let wired = record(&coordinate, false, 0.8);
    let standing =
        calibrate(IntervalAnnotations { coverage_record: Some(&wired), assessment: None })
            .unwrap()
            .report()
            .standing
            .clone();
    assert_eq!(standing, IntervalStanding::NotMeasured);
    // A measured record at this coordinate and level.
    let measured = record(&coordinate, true, 0.8);
    let standing =
        calibrate(IntervalAnnotations { coverage_record: Some(&measured), assessment: None })
            .unwrap()
            .report()
            .standing
            .clone();
    assert!(matches!(standing, IntervalStanding::Measured { .. }));
    // A measured record at another level lies outside what was measured.
    let other_level = record(&coordinate, true, 0.9);
    let standing =
        calibrate(IntervalAnnotations { coverage_record: Some(&other_level), assessment: None })
            .unwrap()
            .report()
            .standing
            .clone();
    assert_eq!(standing.label(), "outside_measured_scope");
    // A record for another coordinate is refused, not annotated.
    let foreign = record("conformal_interval|adaptive|bounded_step_long_run_frequency", true, 0.8);
    let refusal =
        calibrate(IntervalAnnotations { coverage_record: Some(&foreign), assessment: None })
            .unwrap_err();
    assert_eq!(refusal.code, "quantity_semantics_mismatch");
}

#[test]
fn the_artifact_round_trips_and_replays_and_binds_its_identity() {
    let l = ledger();
    let spec = split_spec(&l);
    let coordinate =
        coverage_coordinate(ConformalVariant::Split, ConformalPremise::ExchangeableFixedPredictor);
    let measured = CoverageRecord {
        record_id: "coverage:conformal_split".to_owned(),
        coordinate_id: coordinate,
        construction: coverage_construction(ConformalVariant::Split),
        nominal_level: 0.8,
        measured: true,
    };
    let prepared = PreparedConformalInterval::calibrate(
        &spec,
        &IntervalAnnotations { coverage_record: Some(&measured), assessment: None },
        &ctx(),
    )
    .unwrap();
    let bytes = prepared.export("conformal-interval-facade").unwrap();

    let consumed =
        consume_conformal_interval_artifact(&bytes, Some(prepared.identity()), &ctx()).unwrap();
    assert_eq!(consumed.report().outcome, prepared.report().outcome);
    assert_eq!(consumed.report().standing, prepared.report().standing);
    assert_eq!(consumed.report().law_identity, prepared.report().law_identity);
    assert_eq!(consumed.identity(), prepared.identity());

    // An interval for other observations has another identity.
    let mut other_spec = split_spec(&l);
    other_spec.outcomes[0] = 2.0;
    let other =
        PreparedConformalInterval::calibrate(&other_spec, &IntervalAnnotations::default(), &ctx())
            .unwrap();
    assert_ne!(other.identity(), prepared.identity());
    let other_bytes = other.export("other").unwrap();
    assert!(
        consume_conformal_interval_artifact(&other_bytes, Some(prepared.identity()), &ctx())
            .is_err()
    );

    // Altered bytes are refused.
    let mut altered = bytes.clone();
    let middle = altered.len() / 2;
    altered[middle] ^= 0xFF;
    assert!(consume_conformal_interval_artifact(&altered, None, &ctx()).is_err());
    // A byte ceiling below the artifact refuses before decoding.
    let small = ExecutionContext::for_tests(5).with_memory_limit(Some(16));
    assert!(consume_conformal_interval_artifact(&bytes, None, &small).is_err());
}

#[test]
fn rolling_calibration_rejects_an_early_origin_fit_leak() {
    let mut l = ledger();
    let (clean, leaked, tests, _) =
        rolling_overlap::sources(|source| l.evidence.add_source(source).unwrap());
    let normal = standard_normal();
    let mut spec = composed_spec(
        &l,
        &composed(normal.clone(), 2),
        &normal,
        ConformalMethod::Rolling { window: 2, distances: None },
        vec![1.0, 2.0],
        0.4,
    );
    spec.calibration_keys = tests
        .into_iter()
        .flat_map(|source| observation_keys_from_ledger(&l.evidence, source).unwrap())
        .collect();
    let annotations = IntervalAnnotations::default();
    let result = PreparedConformalInterval::calibrate_rolling(
        spec.clone(),
        &l.evidence,
        clean,
        &annotations,
        &ctx(),
    )
    .unwrap();
    assert_eq!(result.report().outcome.calibration_count, 2);
    let refusal = PreparedConformalInterval::calibrate_rolling(
        spec,
        &l.evidence,
        leaked,
        &annotations,
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(refusal.code, "evidence_double_counted");
    assert!(refusal.message.contains("row 0"));
}
