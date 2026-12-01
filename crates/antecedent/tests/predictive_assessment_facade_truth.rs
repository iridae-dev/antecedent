//! Truth of the predictive-assessment publishers reached through the facade: the calibration
//! diagnostics, the distribution drift, the proper scores and the score differences are
//! asserted against hand values and closed forms, and the Student-t expected-score interval
//! against its closed form.
//!
//! Hand oracles:
//! * Bernoulli `p = 0.7`: Brier `0.09` (hit) and `0.49` (miss); log `-ln 0.7` and `-ln 0.3`;
//!   the CRPS of a binary law is its Brier score.
//! * Variance of a mean difference: iid `s^2 / n`; serial with Bartlett lag 1; cluster robust
//!   with the `G / (G - 1)` correction.
//! * An overconfident forecast of unit-sd outcomes has a Kolmogorov-Smirnov PIT distance near
//!   `0.161`, a biased one near `0.383`; a 90% interval of the overconfident law covers
//!   about 59% of the outcomes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, EnsembleCrpsForm, FitDeclaration, ForecastLaw, Horizon, LawSource,
    ObservationKey, Outcome, PredictiveAssessmentConsumeLimits, PredictiveAssessmentReport,
    PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, PreparedPredictiveAssessment,
    RealizedObservations, ScoreIntervalQuery, ScoreKind, ValidationDesign, calibration_diagnostics,
    consume_predictive_assessment_artifact, distribution_drift_diagnostic, proper_score_brier,
    proper_score_case, score_difference_variance,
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

/// A deterministic standard-normal stream (xorshift and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        #[allow(clippy::cast_precision_loss, reason = "53 significant bits are kept")]
        let bits = (self.0 >> 11) as f64;
        (bits + 0.5) / 9_007_199_254_740_992.0
    }

    fn draw(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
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

fn generator_spec(n: usize) -> PredictiveAssessmentSpec {
    let mut normal = Normal(0x9e37_79b9_7f4a_7c15);
    let outcomes: Vec<Outcome> = (0..n).map(|_| Outcome::Real(normal.draw())).collect();
    let laws = |mean: f64, sd: f64| vec![ForecastLaw::gaussian(mean, sd); n];
    let mut spec = PredictiveAssessmentSpec::new(
        observations(outcomes),
        vec![
            predictor("calibrated", laws(0.0, 1.0)),
            predictor("overconfident", laws(0.0, 0.5)),
            predictor("biased", laws(1.0, 1.0)),
        ],
        ValidationDesign::SimulationStream { stream: "standard-normal".into() },
        vec![ScoreKind::Log, ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec.pit_bins = 10;
    spec.interval_levels = vec![0.5, 0.9];
    spec
}

#[test]
fn the_facade_diagnostics_flag_overconfident_and_biased_generators() {
    antecedent::evidence_unit!("capability", "predictive_assessment.calibration_diagnostics");
    let report = calibration_diagnostics(&generator_spec(2000), &ctx()).unwrap();
    let calibrated = report.predictors[0].diagnostics.pit.as_ref().unwrap();
    let overconfident = report.predictors[1].diagnostics.pit.as_ref().unwrap();
    let biased = report.predictors[2].diagnostics.pit.as_ref().unwrap();
    // Population KS distances are 0.161 (sd 0.5 forecast of unit-sd outcomes) and 0.383 (mean 1).
    assert!(overconfident.ks_distance > 0.10, "ks {}", overconfident.ks_distance);
    assert!(biased.ks_distance > 0.25, "ks {}", biased.ks_distance);
    assert!(calibrated.ks_distance < 0.05, "ks {}", calibrated.ks_distance);
    assert!(overconfident.chi_square > 10.0 * calibrated.chi_square);
    // The 90% interval of an overconfident law covers about 59% of the outcomes.
    let coverage = report.predictors[1].diagnostics.coverage.as_ref().unwrap();
    assert!(coverage[1].empirical_coverage < 0.70, "coverage {}", coverage[1].empirical_coverage);
    // Sharpness is reported separately: the overconfident law is sharper and worse.
    let sharp = report.predictors[1].diagnostics.mean_predictive_sd.unwrap();
    let honest = report.predictors[0].diagnostics.mean_predictive_sd.unwrap();
    assert!(close(sharp, 0.5, 1e-12) && close(honest, 1.0, 1e-12));
    for kind in [ScoreKind::Log, ScoreKind::Crps] {
        assert!(mean_score(&report, 0, kind) < mean_score(&report, 1, kind));
        assert!(mean_score(&report, 0, kind) < mean_score(&report, 2, kind));
    }
    assert_eq!(report.predictors[0].diagnostics.label, "diagnostic");
    assert_eq!(report.predictors[0].diagnostics.calibration, "not_measured");
}

#[test]
fn the_facade_drift_of_two_pit_windows_is_zero_for_equal_and_one_for_disjoint() {
    antecedent::evidence_unit!("capability", "predictive_assessment.distribution_drift");
    let same =
        distribution_drift_diagnostic(&[0.1, 0.4, 0.6, 0.9], &[0.1, 0.4, 0.6, 0.9], 4, &ctx())
            .unwrap();
    assert!(close(same.ks_distance, 0.0, 1e-12));
    assert!(close(same.population_stability_index, 0.0, 1e-12));
    assert_eq!(same.label, "diagnostic");
    assert_eq!(same.route, "distribution_drift");
    assert_eq!((same.reference_cases, same.comparison_cases, same.bins), (4, 4, 4));
    let moved =
        distribution_drift_diagnostic(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9], 4, &ctx()).unwrap();
    assert!(close(moved.ks_distance, 1.0, 1e-12));
    assert!(moved.population_stability_index > 1.0);
    assert_eq!((moved.reference_cases, moved.comparison_cases), (3, 3));
}

#[test]
fn the_facade_bernoulli_brier_log_and_crps_equal_their_hand_values() {
    antecedent::evidence_unit!("capability", "predictive_assessment.proper_scores");
    let law = ForecastLaw::bernoulli(0.7);
    let form = EnsembleCrpsForm::EmpiricalLaw;
    let hit = Outcome::Category(1);
    let miss = Outcome::Category(0);
    let score = |kind, outcome: &Outcome| proper_score_case(kind, form, &law, outcome, &ctx());
    assert!(close(score(ScoreKind::Brier, &hit).unwrap(), 0.09, 1e-12));
    assert!(close(score(ScoreKind::Brier, &miss).unwrap(), 0.49, 1e-12));
    assert!(close(proper_score_brier(0.7, true, &ctx()).unwrap(), 0.09, 1e-12));
    assert!(close(score(ScoreKind::Log, &hit).unwrap(), 0.356_674_943_938_732_4, 1e-12));
    assert!(close(score(ScoreKind::Log, &miss).unwrap(), 1.203_972_804_325_936, 1e-12));
    // The CRPS of a binary law is its Brier score.
    assert!(close(score(ScoreKind::Crps, &hit).unwrap(), 0.09, 1e-12));
    assert!(close(score(ScoreKind::Crps, &miss).unwrap(), 0.49, 1e-12));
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

#[test]
fn the_facade_variance_of_a_mean_difference_follows_the_declared_dependence() {
    antecedent::evidence_unit!("capability", "predictive_assessment.score_differences");
    // iid: s^2 / n = 2.5 / 5.
    let iid = score_difference_variance(
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &DependenceDeclaration::Iid,
        None,
        &ctx(),
    )
    .unwrap();
    assert!(close(iid, 0.5, 1e-12));

    // Serial with lag 1 on (1, 2, 3, 4): gamma_0 = 1.25, gamma_1 = 0.3125, weight 1/2,
    // long-run 1.25 + 2 * 0.5 * 0.3125 = 1.5625, divided by n = 4.
    let serial = DependenceDeclaration::Serial { time_index: vec![0, 1, 2, 3], truncation_lag: 1 };
    let value = score_difference_variance(&[1.0, 2.0, 3.0, 4.0], &serial, None, &ctx()).unwrap();
    assert!(close(value, 0.390_625, 1e-12));

    // Cluster: d = (1, 3 | 2, 4), mean 5/2; centred cluster sums -1 and +1; G/(G-1) = 2;
    // 2 * (1 + 1) / 16 = 1/4.
    let cluster = DependenceDeclaration::Cluster { labels: vec![0, 0, 1, 1] };
    let value =
        score_difference_variance(&[1.0, 3.0, 2.0, 4.0], &cluster, Some(&[0, 0, 1, 1]), &ctx())
            .unwrap();
    assert!(close(value, 0.25, 1e-12));

    // One cluster has no cluster-robust variance.
    let error =
        score_difference_variance(&[1.0, 3.0], &cluster, Some(&[5, 5]), &ctx()).unwrap_err();
    assert_eq!(
        error.detail(),
        antecedent_validate::predictive_assessment::detail::TOO_FEW_CLUSTERS
    );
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
    antecedent::evidence_unit!("capability", "predictive_assessment.score_interval");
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
        .expected_score_interval(&ScoreIntervalQuery {
            predictor: "a".to_owned(),
            reference: None,
            score: ScoreKind::Crps,
            level: 0.95,
        })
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
