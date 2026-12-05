//! Point records for predictive scores whose fixtures already pin a value.
//!
//! Each row calls the published scoring function on the hand case in
//! `predictive_assessment.rs`. The tolerance is the one that test already uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::predictive_assessment::{
    calibration_diagnostics, distribution_drift_diagnostic, proper_score_brier, proper_score_case,
    proper_score_crps_gaussian, proper_score_energy, proper_score_log_gaussian,
    score_difference_variance,
};
use antecedent_core::ExecutionContext;
use antecedent_validate::predictive_assessment::{
    DependenceDeclaration, EnsembleCrpsForm, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws, RealizedObservations,
    ScoreKind, ValidationDesign,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const TEST: &str = "predictive_score_matches_the_fixture";
const TOL: f64 = 1e-12;

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_components(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[f64],
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test: TEST, dgp, interval: "none" }, LEVEL)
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
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, want)| (got - want).abs() <= TOL);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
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

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 1989 once"]
#[doc = "antecedent-measurement-assay capability:design_based.predictive_proper_scores predictive_assessment.proper_scores.point.1 cov.proper_score.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.scores"]
#[doc = "antecedent-measurement-assay capability:design_based.predictive_score_differences predictive_assessment.score_differences.point.1 cov.score_difference.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.differences"]
#[doc = "antecedent-measurement-assay capability:design_based.predictive_calibration_diagnostics predictive_assessment.calibration_diagnostics.point.1 cov.calibration_diagnostic.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.diagnostics"]
#[doc = "antecedent-measurement-assay capability:design_based.predictive_distribution_drift predictive_assessment.distribution_drift.point.1 cov.distribution_drift.not_applicable.frequentist.none.l95.predictive_score_matches_the_fixture.v2_validation_not_applicable.drift"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn predictive_score_matches_the_fixture() {
    let form = EnsembleCrpsForm::EmpiricalLaw;
    let bernoulli = ForecastLaw::bernoulli(0.7);
    let hit = Outcome::Category(1);
    let miss = Outcome::Category(0);
    let categorical = ForecastLaw::Categorical { probabilities: vec![0.5, 0.3, 0.2] };
    let finite = ForecastLaw::FiniteReal { support: vec![0.0, 1.0], probabilities: vec![0.5, 0.5] };
    let sample = ForecastLaw::EmpiricalSample { draws: vec![1.0, 0.0] };
    let ensemble = ForecastLaw::EmpiricalSample { draws: vec![2.0, 0.0, 1.0] };
    let case = |kind, law: &ForecastLaw, outcome: &Outcome| {
        proper_score_case(kind, form, law, outcome, &ctx()).unwrap()
    };
    score_components(
        "scores",
        "design_based.predictive_proper_scores",
        "predictive_assessment.proper_scores.point.1",
        "hand_score_cases",
        "ProperScore",
        1,
        || {
            vec![
                proper_score_crps_gaussian(0.0, 1.0, 0.0, &ctx()).unwrap(),
                proper_score_crps_gaussian(0.0, 1.0, 1.0, &ctx()).unwrap(),
                proper_score_log_gaussian(0.0, 2.0, 1.0, &ctx()).unwrap(),
                proper_score_log_gaussian(0.0, 1.0, 0.0, &ctx()).unwrap(),
                proper_score_brier(0.7, true, &ctx()).unwrap(),
                case(ScoreKind::Brier, &bernoulli, &miss),
                case(ScoreKind::Log, &bernoulli, &hit),
                case(ScoreKind::Log, &bernoulli, &miss),
                case(ScoreKind::Crps, &bernoulli, &hit),
                case(ScoreKind::Brier, &categorical, &Outcome::Category(1)),
                case(ScoreKind::Log, &categorical, &Outcome::Category(2)),
                case(ScoreKind::Crps, &finite, &Outcome::Real(0.5)),
                case(ScoreKind::Crps, &sample, &Outcome::Real(0.5)),
                case(ScoreKind::Crps, &ensemble, &Outcome::Real(1.5)),
                proper_score_case(
                    ScoreKind::Crps,
                    EnsembleCrpsForm::Fair,
                    &ensemble,
                    &Outcome::Real(1.5),
                    &ctx(),
                )
                .unwrap(),
                proper_score_energy(&[0.0, 0.0, 1.0, 0.0], &[0.5, 0.5], 2, &[0.0, 0.0], &ctx())
                    .unwrap(),
            ]
        },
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
        "design_based.predictive_score_differences",
        "predictive_assessment.score_differences.point.1",
        "declared_dependence_variances",
        "ScoreDifference",
        5,
        || {
            vec![
                score_difference_variance(
                    &[1.0, 2.0, 3.0, 4.0, 5.0],
                    &DependenceDeclaration::Iid,
                    None,
                    &ctx(),
                )
                .unwrap(),
                score_difference_variance(&[1.0, 2.0, 3.0, 4.0], &serial, None, &ctx()).unwrap(),
                score_difference_variance(
                    &[1.0, 3.0, 2.0, 4.0],
                    &cluster,
                    Some(&[0, 0, 1, 1]),
                    &ctx(),
                )
                .unwrap(),
            ]
        },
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
    score_components(
        "diagnostics",
        "design_based.predictive_calibration_diagnostics",
        "predictive_assessment.calibration_diagnostics.point.1",
        "five_forecasts_of_0_2",
        "CalibrationDiagnostic",
        5,
        || {
            let report = calibration_diagnostics(&spec, &ctx()).unwrap();
            let reliability = report.predictors[0].diagnostics.reliability.as_ref().unwrap();
            let bin = &reliability.bins[2];
            let pit = report.predictors[0].diagnostics.pit.as_ref().unwrap();
            vec![
                bin.mean_forecast,
                bin.observed_frequency,
                reliability.weighted_gap,
                pit.counts[0],
                pit.counts[0] + pit.counts[1],
            ]
        },
        &[0.2, 0.2, 0.0, 4.0 * 0.5 / 0.8, 5.0],
    );

    score_components(
        "drift",
        "design_based.predictive_distribution_drift",
        "predictive_assessment.distribution_drift.point.1",
        "identical_and_shifted_windows",
        "DistributionDrift",
        4,
        || {
            let same = distribution_drift_diagnostic(
                &[0.1, 0.4, 0.6, 0.9],
                &[0.1, 0.4, 0.6, 0.9],
                4,
                &ctx(),
            )
            .unwrap();
            let moved =
                distribution_drift_diagnostic(&[0.1, 0.2, 0.3], &[0.7, 0.8, 0.9], 4, &ctx())
                    .unwrap();
            vec![same.ks_distance, same.population_stability_index, moved.ks_distance]
        },
        &[0.0, 0.0, 1.0],
    );
}
