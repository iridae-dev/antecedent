//! Point records for predictive scores whose fixtures already pin a value.
//!
//! Each row calls the published scoring function on the hand case in
//! `predictive_assessment.rs`. The tolerance is the one that test already uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent_core::ExecutionContext;
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, EnsembleCrpsForm, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, RealizedObservations,
    ScoreKind, ValidationDesign, assess_predictive_laws, brier_binary, crps_gaussian,
    distribution_drift, energy_score_weighted, log_score_gaussian, score_case, variance_of_mean,
};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const TEST: &str = "predictive_score_matches_the_fixture";
const TOL: f64 = 1e-12;

fn score_components(
    label: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    returned: &[f64],
    truth: &[f64],
) {
    let matched = returned.len() == truth.len()
        && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= TOL);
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

fn key(i: u64) -> ObservationKey {
    let minted = ObservationKey::from_key("predictive-assessment-test", &i.to_le_bytes());
    ObservationKey::from_bytes(*minted.as_bytes())
}

fn target() -> PredictiveTarget {
    PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "mmHg")
}

#[doc = "antecedent-calibration-group 1989 grid"]
#[doc = "antecedent-calibration-assay capability:predictive_assessment.proper_scores predictive_assessment.proper_scores.point.1 cov.proper_score.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.scores"]
#[doc = "antecedent-calibration-assay capability:predictive_assessment.score_differences predictive_assessment.score_differences.point.1 cov.score_difference.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.differences"]
#[doc = "antecedent-calibration-assay capability:predictive_assessment.calibration_diagnostics predictive_assessment.calibration_diagnostics.point.1 cov.calibration_diagnostic.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.diagnostics"]
#[doc = "antecedent-calibration-assay capability:predictive_assessment.distribution_drift predictive_assessment.distribution_drift.point.1 cov.distribution_drift.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.drift"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn predictive_score_matches_the_fixture() {
    let form = EnsembleCrpsForm::EmpiricalLaw;
    let bernoulli = ForecastLaw::bernoulli(0.7);
    let hit = Outcome::Category(1);
    let miss = Outcome::Category(0);
    let categorical = ForecastLaw::Categorical { probabilities: vec![0.5, 0.3, 0.2] };
    let finite = ForecastLaw::FiniteReal { support: vec![0.0, 1.0], probabilities: vec![0.5, 0.5] };
    let sample = ForecastLaw::EmpiricalSample { draws: vec![1.0, 0.0] };
    let ensemble = ForecastLaw::EmpiricalSample { draws: vec![2.0, 0.0, 1.0] };
    let case =
        |kind, law: &ForecastLaw, outcome: &Outcome| score_case(kind, form, law, outcome).unwrap();
    score_components(
        "scores",
        "predictive_assessment.proper_scores.point.1",
        "hand_score_cases",
        "ProperScore",
        1,
        &[
            crps_gaussian(0.0, 1.0, 0.0),
            crps_gaussian(0.0, 1.0, 1.0),
            log_score_gaussian(0.0, 2.0, 1.0),
            log_score_gaussian(0.0, 1.0, 0.0),
            brier_binary(0.7, true),
            case(ScoreKind::Brier, &bernoulli, &miss),
            case(ScoreKind::Log, &bernoulli, &hit),
            case(ScoreKind::Log, &bernoulli, &miss),
            case(ScoreKind::Crps, &bernoulli, &hit),
            case(ScoreKind::Brier, &categorical, &Outcome::Category(1)),
            case(ScoreKind::Log, &categorical, &Outcome::Category(2)),
            case(ScoreKind::Crps, &finite, &Outcome::Real(0.5)),
            case(ScoreKind::Crps, &sample, &Outcome::Real(0.5)),
            case(ScoreKind::Crps, &ensemble, &Outcome::Real(1.5)),
            score_case(ScoreKind::Crps, EnsembleCrpsForm::Fair, &ensemble, &Outcome::Real(1.5))
                .unwrap(),
            energy_score_weighted(&[0.0, 0.0, 1.0, 0.0], &[0.5, 0.5], 2, &[0.0, 0.0]),
        ],
        &[
            0.233_694_977_255_109,
            0.602_441_357_627_616_3,
            1.737_085_713_764_618,
            0.918_938_533_204_672_7,
            0.09,
            0.49,
            0.356_674_943_938_732_4,
            1.203_972_804_325_936,
            0.09,
            0.78,
            -(0.2_f64.ln()),
            0.25,
            0.25,
            7.0 / 18.0,
            1.0 / 6.0,
            0.25,
        ],
    );

    let serial = DependenceDeclaration::Serial { time_index: vec![0, 1, 2, 3], truncation_lag: 1 };
    let cluster = DependenceDeclaration::Cluster { labels: vec![0, 0, 1, 1] };
    score_components(
        "differences",
        "predictive_assessment.score_differences.point.1",
        "declared_dependence_variances",
        "ScoreDifference",
        5,
        &[
            variance_of_mean(&[1.0, 2.0, 3.0, 4.0, 5.0], &DependenceDeclaration::Iid, None)
                .unwrap(),
            variance_of_mean(&[1.0, 2.0, 3.0, 4.0], &serial, None).unwrap(),
            variance_of_mean(&[1.0, 3.0, 2.0, 4.0], &cluster, Some(&[0, 0, 1, 1])).unwrap(),
        ],
        &[0.5, 0.390_625, 0.25],
    );

    let outcomes = vec![
        Outcome::Category(1),
        Outcome::Category(0),
        Outcome::Category(0),
        Outcome::Category(0),
        Outcome::Category(0),
    ];
    let mut spec = PredictiveAssessmentSpec::new(
        RealizedObservations {
            target: target(),
            ids: (0..outcomes.len() as u64).map(key).collect(),
            outcomes,
        },
        vec![PredictorLaws {
            name: "event".to_owned(),
            source: LawSource::Native { model: "event".to_owned() },
            target: target(),
            laws: vec![ForecastLaw::bernoulli(0.2); 5],
            fit: antecedent_validate::predictive_assessment::FitDeclaration::NotFitted,
        }],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Brier],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec.reliability_bins = 10;
    spec.pit_bins = 2;
    let report = assess_predictive_laws(&spec, &ctx()).unwrap();
    let reliability = report.predictors[0].diagnostics.reliability.as_ref().unwrap();
    let bin = &reliability.bins[2];
    let pit = report.predictors[0].diagnostics.pit.as_ref().unwrap();
    score_components(
        "diagnostics",
        "predictive_assessment.calibration_diagnostics.point.1",
        "five_forecasts_of_0_2",
        "CalibrationDiagnostic",
        5,
        &[
            bin.mean_forecast,
            bin.observed_frequency,
            reliability.weighted_gap,
            pit.counts[0],
            pit.counts[0] + pit.counts[1],
        ],
        &[0.2, 0.2, 0.0, 4.0 * 0.5 / 0.8, 5.0],
    );

    let same = distribution_drift(&[0.1, 0.4, 0.6, 0.9], &[0.1, 0.4, 0.6, 0.9], 4).unwrap();
    let moved = distribution_drift(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9], 4).unwrap();
    score_components(
        "drift",
        "predictive_assessment.distribution_drift.point.1",
        "identical_and_shifted_windows",
        "DistributionDrift",
        4,
        &[same.ks_distance, same.population_stability_index, moved.ks_distance],
        &[0.0, 0.0, 1.0],
    );
}
