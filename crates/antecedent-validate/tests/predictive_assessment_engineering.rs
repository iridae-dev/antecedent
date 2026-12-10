//! Engineering tests of the surface `predictive_assessment.rs` covers. `predictive_assessment.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use antecedent_core::{CausalRng, ExecutionContext};
use antecedent_kernels::standard_normal;
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, RealizedObservations,
    ScoreIntervalQuery, ScoreKind, ValidationDesign, assess_predictive_laws,
    construct_expected_score_interval, detail, expected_score_interval, legacy_assessment_identity,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

/// A key standing for a ledger-mapped observation identity.
fn key(i: u64) -> ObservationKey {
    let minted = ObservationKey::from_key("predictive-assessment-test", &i.to_le_bytes());
    ObservationKey::from_bytes(*minted.as_bytes())
}

fn target(horizon: Horizon) -> PredictiveTarget {
    PredictiveTarget::new("outcome", horizon, "cohort", "mmHg")
}

fn observations(outcomes: Vec<Outcome>, horizon: Horizon) -> RealizedObservations {
    RealizedObservations {
        target: target(horizon),
        ids: (0..outcomes.len() as u64).map(key).collect(),
        outcomes,
    }
}

fn predictor(name: &str, laws: Vec<ForecastLaw>, horizon: Horizon) -> PredictorLaws {
    PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target(horizon),
        laws,
        fit: FitDeclaration::NotFitted,
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

// -- variance under the declared dependence ---------------------------------------------

// -- calibrated and miscalibrated generators --------------------------------------------

fn gaussian_outcomes(n: usize, seed: u64) -> Vec<Outcome> {
    let mut rng = CausalRng::from_seed(seed);
    (0..n).map(|_| Outcome::Real(standard_normal(&mut rng))).collect()
}

fn gaussian_laws(n: usize, mean: f64, sd: f64) -> Vec<ForecastLaw> {
    vec![ForecastLaw::gaussian(mean, sd); n]
}

// -- score intervals at large iid case counts -------------------------------------------

const FORECAST_A: (f64, f64) = (0.3, 1.2);
const FORECAST_B: (f64, f64) = (0.0, 1.5);

/// Two fixed Gaussian forecasts against independent standard normal outcomes.
fn large_iid_spec(n: usize) -> PredictiveAssessmentSpec {
    let outcomes = gaussian_outcomes(n, 90_210);
    let mut spec = PredictiveAssessmentSpec::new(
        observations(outcomes, Horizon::Contemporaneous),
        vec![
            predictor(
                "forecast_a",
                gaussian_laws(n, FORECAST_A.0, FORECAST_A.1),
                Horizon::Contemporaneous,
            ),
            predictor(
                "forecast_b",
                gaussian_laws(n, FORECAST_B.0, FORECAST_B.1),
                Horizon::Contemporaneous,
            ),
        ],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps, ScoreKind::Log],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec
}

#[test]
fn the_cluster_count_and_serial_bandwidth_set_the_degrees_of_freedom_at_any_case_count() {
    // Many cases do not substitute for clusters: nine clusters of 2,000 cases give 8 degrees
    // of freedom (the interval is built; its calibration says it is outside the measured
    // designs).
    let n = 18_000;
    let outcomes = gaussian_outcomes(n, 61);
    let query = |name: &str| ScoreIntervalQuery {
        predictor: name.to_owned(),
        reference: None,
        score: ScoreKind::Crps,
        level: 0.95,
    };
    let clustered = |clusters: usize| {
        let size = n / clusters;
        let labels: Vec<u32> = (0..n).map(|i| u32::try_from(i / size).unwrap()).collect();
        let mut spec = PredictiveAssessmentSpec::new(
            observations(outcomes.clone(), Horizon::Contemporaneous),
            vec![predictor(
                "forecast_a",
                gaussian_laws(n, FORECAST_A.0, FORECAST_A.1),
                Horizon::Contemporaneous,
            )],
            ValidationDesign::Blocked { blocks: labels.clone() },
            vec![ScoreKind::Crps],
        );
        spec.dependence = Some(DependenceDeclaration::Cluster { labels });
        spec
    };
    let nine = clustered(9);
    let report = assess_predictive_laws(&nine, &ctx()).unwrap();
    let built = construct_expected_score_interval(&nine, &report, &query("forecast_a")).unwrap();
    assert!(close(built.interval.degrees_of_freedom, 8.0, 0.0));
    // Ten clusters give 9 degrees of freedom.
    let ten = clustered(10);
    let report = assess_predictive_laws(&ten, &ctx()).unwrap();
    let built = construct_expected_score_interval(&ten, &report, &query("forecast_a")).unwrap();
    assert_eq!(built.interval.dependence, "cluster");
    assert!(close(built.interval.degrees_of_freedom, 9.0, 0.0));

    // A serial interval needs a bandwidth inside a tenth of the cases, however many there are.
    let serial = |lag: u32| {
        let mut spec = PredictiveAssessmentSpec::new(
            observations(outcomes.clone(), Horizon::Contemporaneous),
            vec![predictor(
                "forecast_a",
                gaussian_laws(n, FORECAST_A.0, FORECAST_A.1),
                Horizon::Contemporaneous,
            )],
            ValidationDesign::HeldOutSplit,
            vec![ScoreKind::Crps],
        );
        spec.dependence = Some(DependenceDeclaration::Serial {
            time_index: (0..n as u64).collect(),
            truncation_lag: lag,
        });
        spec
    };
    let wide = serial(2_000);
    let report = assess_predictive_laws(&wide, &ctx()).unwrap();
    let built = construct_expected_score_interval(&wide, &report, &query("forecast_a")).unwrap();
    assert!(close(
        built.interval.degrees_of_freedom,
        (18_000.0_f64 / 2_001.0 - 1.0).max(1.0),
        1e-9
    ));
    let narrow = serial(26);
    let report = assess_predictive_laws(&narrow, &ctx()).unwrap();
    let built = construct_expected_score_interval(&narrow, &report, &query("forecast_a")).unwrap();
    assert_eq!(built.interval.dependence, "serial");
    assert!(close(built.interval.degrees_of_freedom, 18_000.0 / 27.0 - 1.0, 1e-9));

    // With no declared dependence, independence is never assumed at any size.
    let mut undeclared = large_iid_spec(10_000);
    undeclared.dependence = None;
    let report = assess_predictive_laws(&undeclared, &ctx()).unwrap();
    let error =
        construct_expected_score_interval(&undeclared, &report, &query("forecast_a")).unwrap_err();
    assert_eq!(error.reason_code(), "sampling_dependence_unknown");
    assert_eq!(error.detail(), detail::INTERVAL_DEPENDENCE_UNDECLARED);
}

#[test]
fn a_case_count_beyond_every_measured_record_is_reported_outside_the_measured_scope() {
    // A construction is calibrated only by a supplied record that measured it. A record that
    // measured 2,000 cases never reaches 110,000: the interval is reported and the slot is
    // not calibrated there, while the measured size is calibrated by the same record.
    let query = ScoreIntervalQuery {
        predictor: "forecast_a".to_owned(),
        reference: None,
        score: ScoreKind::Crps,
        level: 0.95,
    };
    let assessed = |n: usize| {
        let spec = large_iid_spec(n);
        let report = assess_predictive_laws(&spec, &ctx()).unwrap();
        (spec, report)
    };
    let (on_spec, on_report) = assessed(2_000);
    let (off_spec, off_report) = assessed(110_000);
    let slot_of = |spec, report| {
        let interval = expected_score_interval(spec, report, &query).unwrap();
        assert!(interval.lower < interval.upper);
        interval.calibration
    };
    antecedent_io_core::calibration_test_support::assert_status_follows_records(
        || slot_of(&on_spec, &on_report),
        || slot_of(&off_spec, &off_report),
    );
}

#[test]
fn a_predictor_with_fewer_laws_than_cases_is_refused_not_a_panic() {
    let mut spec = large_iid_spec(6);
    spec.predictors[0].laws.pop();
    let identity = legacy_assessment_identity(&spec).expect_err("the identity is refused");
    assert_eq!(identity.detail, detail::INVALID_LAW);
    let assessed = assess_predictive_laws(&spec, &ctx()).expect_err("the assessment is refused");
    assert_eq!(assessed.detail, detail::INVALID_LAW);
    spec.predictors[0].laws.clear();
    assert_eq!(legacy_assessment_identity(&spec).expect_err("no laws").detail, detail::INVALID_LAW);
}
