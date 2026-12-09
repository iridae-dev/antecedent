//! Engineering tests of the surface `predictive_assessment_facade_truth.rs` covers. `predictive_assessment_facade_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentConsumeLimits, PredictiveAssessmentReport,
    PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, PreparedPredictiveAssessment,
    RealizedObservations, ScoreIntervalQuery, ScoreKind, ValidationDesign,
    consume_predictive_assessment_artifact,
};
use antecedent_core::ExecutionContext;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(7)
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance
}

fn key(i: u64) -> ObservationKey {
    let minted = ObservationKey::from_key("predictive-assessment-facade-truth", &i.to_le_bytes());
    ObservationKey::from_bytes(*minted.as_bytes())
}

fn target() -> PredictiveTarget {
    PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "mmHg")
}

fn predictor(name: &str, laws: Vec<ForecastLaw>) -> PredictorLaws {
    PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target(),
        laws,
        fit: FitDeclaration::NotFitted,
    }
}

fn observations(outcomes: Vec<Outcome>) -> RealizedObservations {
    RealizedObservations {
        target: target(),
        ids: (0..outcomes.len() as u64).map(key).collect(),
        outcomes,
    }
}

fn mean_score(report: &PredictiveAssessmentReport, predictor: usize, kind: ScoreKind) -> f64 {
    report.predictors[predictor]
        .scores
        .iter()
        .find(|s| s.kind == kind)
        .expect("score requested")
        .mean
}

#[test]
fn a_consumed_assessment_artifact_rescores_to_the_hand_mean_crps() {
    // N(0, 1) at the outcomes 0 and 1: CRPS 0.2336949772551 and 0.6024413576276163.
    let mut spec = PredictiveAssessmentSpec::new(
        observations(vec![Outcome::Real(0.0), Outcome::Real(1.0)]),
        vec![predictor("standard_normal", vec![ForecastLaw::gaussian(0.0, 1.0); 2])],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    let prepared = PreparedPredictiveAssessment::assess(&spec, &ctx()).unwrap();
    let bytes = prepared.export("predictive-assessment-facade-truth").unwrap();
    let consumed = consume_predictive_assessment_artifact(
        &bytes,
        Some(prepared.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap();
    let want = 0.5 * (0.233_694_977_255_109 + 0.602_441_357_627_616_3);
    assert!(close(mean_score(consumed.report(), 0, ScoreKind::Crps), want, 1e-9));
    assert_eq!(consumed.report(), prepared.report());
}

/// `erf` by its Maclaurin series, adequate for the small arguments used here.
fn erf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for n in 1..80_u32 {
        let k = f64::from(n);
        term *= -x * x / k;
        sum += term / (2.0 * k + 1.0);
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

/// The closed-form CRPS of `N(0, 1)` at `y`.
fn crps_standard_normal(y: f64) -> f64 {
    let cdf = 0.5 * (1.0 + erf(y / 2.0_f64.sqrt()));
    let pdf = (-0.5 * y * y).exp() / (2.0 * std::f64::consts::PI).sqrt();
    y * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / std::f64::consts::PI.sqrt()
}

#[test]
fn the_facade_expected_score_interval_is_the_student_t_interval_of_the_mean_crps() {
    antecedent::evidence_unit!("capability", "design_based.predictive_score_interval");
    let ys = [0.0, 0.5, 1.0, -0.5, 1.5, -1.0, 0.25, 2.0];
    let n = ys.len();
    let mut spec = PredictiveAssessmentSpec::new(
        observations(ys.iter().copied().map(Outcome::Real).collect()),
        vec![predictor("a", vec![ForecastLaw::gaussian(0.0, 1.0); n])],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    let prepared = PreparedPredictiveAssessment::assess(&spec, &ctx()).unwrap();
    let interval = prepared
        .expected_score_interval_with_context(
            &ScoreIntervalQuery {
                predictor: "a".to_owned(),
                reference: None,
                score: ScoreKind::Crps,
                level: 0.95,
            },
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap();
    let scores: Vec<f64> = ys.iter().map(|y| crps_standard_normal(*y)).collect();
    let count = n as f64;
    let mean = scores.iter().sum::<f64>() / count;
    let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (count - 1.0);
    let se = (variance / count).sqrt();
    // The 0.975 quantile of Student t on 7 degrees of freedom.
    let t = 2.364_624_251_592_785;
    assert_eq!(interval.cases, n);
    assert!(close(interval.mean, mean, 1e-9));
    assert!(close(interval.standard_error, se, 1e-9));
    assert!(close(interval.degrees_of_freedom, 7.0, 1e-12));
    assert!(close(interval.lower, mean - t * se, 1e-7));
    assert!(close(interval.upper, mean + t * se, 1e-7));
}
