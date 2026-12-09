//! The interval of an expected predictive score through the facade: published inside a
//! measured coverage record and refused, with a typed reason, everywhere else.
//!
//! The measured designs (see `predictive_score_interval_measurement.rs`) are fixed
//! Gaussian forecasts against iid outcomes (400 to 1600 cases), clustered outcomes in
//! clusters of five (800 to 3200 cases) and a stationary AR(1) series (1600 to 6400
//! cases), at level 0.95, for the CRPS, the log score and the CRPS difference of two
//! forecasts. The serial CRPS mean interval was measured as a named boundary and is not
//! supported.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "case counts and simulated count outcomes are small and non-negative"
)]

use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, ObservationKey,
    Outcome, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws,
    PreparedPredictiveAssessment, RealizedObservations, ScoreIntervalQuery, ScoreKind,
    ValidationDesign,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::contract_section::CalibrationStatus;

const CLUSTER_SIZE: usize = 5;

fn key(i: u64) -> ObservationKey {
    let minted = ObservationKey::from_key("predictive-score-interval-facade", &i.to_le_bytes());
    ObservationKey::from_bytes(*minted.as_bytes())
}

/// A deterministic standard-normal stream (xorshift and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    fn draw(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[derive(Clone, Copy)]
enum Design {
    Iid,
    Serial,
    Cluster,
}

fn spec(design: Design, n: usize, fit: FitDeclaration, declare: bool) -> PredictiveAssessmentSpec {
    let mut normal = Normal(0x9e37_79b9_7f4a_7c15);
    let values: Vec<f64> = match design {
        Design::Iid => (0..n).map(|_| normal.draw()).collect(),
        Design::Serial => {
            let mut previous = normal.draw();
            (0..n)
                .map(|_| {
                    previous = 0.5 * previous + 0.75_f64.sqrt() * normal.draw();
                    previous
                })
                .collect()
        }
        Design::Cluster => {
            let mut shared = 0.0;
            (0..n)
                .map(|i| {
                    if i % CLUSTER_SIZE == 0 {
                        shared = normal.draw();
                    }
                    0.5_f64.sqrt() * shared + 0.5_f64.sqrt() * normal.draw()
                })
                .collect()
        }
    };
    let target = PredictiveTarget::new("outcome", Horizon::Steps(1), "population", "unit");
    let ids: Vec<ObservationKey> = (0..n as u64).map(key).collect();
    let fitted_on = ids.clone();
    let predictor = |name: &str, mean: f64, sd: f64, fit: FitDeclaration| PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target.clone(),
        laws: vec![ForecastLaw::Gaussian { mean, sd }; n],
        fit,
    };
    let in_sample = matches!(fit, FitDeclaration::FittedOn(_));
    let fit_a = if in_sample { FitDeclaration::FittedOn(fitted_on) } else { fit };
    let observations = RealizedObservations {
        target: target.clone(),
        ids,
        outcomes: values.into_iter().map(Outcome::Real).collect(),
    };
    let validation = match design {
        Design::Cluster => ValidationDesign::Blocked {
            blocks: (0..n).map(|i| (i / CLUSTER_SIZE) as u32).collect(),
        },
        _ => ValidationDesign::HeldOutSplit,
    };
    let mut spec = PredictiveAssessmentSpec::new(
        observations,
        vec![
            predictor("forecast_a", 0.3, 1.2, fit_a),
            predictor("forecast_b", 0.0, 1.5, FitDeclaration::NotFitted),
        ],
        validation,
        vec![ScoreKind::Crps, ScoreKind::Log],
    );
    if declare {
        spec.dependence = Some(match design {
            Design::Iid => DependenceDeclaration::Iid,
            Design::Serial => DependenceDeclaration::Serial {
                time_index: (0..n as u64).collect(),
                truncation_lag: (n as f64).cbrt().floor() as u32,
            },
            Design::Cluster => DependenceDeclaration::Cluster {
                labels: (0..n).map(|i| (i / CLUSTER_SIZE) as u32).collect(),
            },
        });
    }
    spec
}

fn assess(spec: &PredictiveAssessmentSpec) -> PreparedPredictiveAssessment {
    PreparedPredictiveAssessment::assess(spec, &ExecutionContext::for_tests(3)).expect("assessed")
}

fn mean_query(score: ScoreKind) -> ScoreIntervalQuery {
    ScoreIntervalQuery { predictor: "forecast_a".to_owned(), reference: None, score, level: 0.95 }
}

#[test]
fn an_expected_score_interval_inside_a_measured_design_is_bound_to_its_record() {
    let cases = [
        (Design::Iid, 800, "iid", "student_t_iid"),
        (Design::Cluster, 1600, "cluster", "student_t_cluster_robust"),
    ];
    for (design, n, dependence, construction) in cases {
        let prepared = assess(&spec(design, n, FitDeclaration::NotFitted, true));
        for score in [ScoreKind::Crps, ScoreKind::Log] {
            let interval = prepared
                .expected_score_interval_with_context(
                    &mean_query(score),
                    &antecedent_core::ExecutionContext::for_tests(0),
                )
                .expect("measured");
            assert!(interval.lower < interval.mean && interval.mean < interval.upper);
            assert_eq!(interval.cases, n);
            assert_eq!(interval.dependence, dependence);
            assert_eq!(interval.construction, construction);
            assert!(interval.assumptions.contains("finite variance"));
            // The interval binds the record that measured its construction; while that
            // record is owed, it is reported with no record and says it is not measured.
            match interval.calibration.status {
                CalibrationStatus::Calibrated => {
                    assert!(interval.coverage_record.starts_with("cov.predictive_score_interval."));
                    assert!(interval.coverage_record.contains(&format!(".{construction}.")));
                    assert!(!interval.calibration_sha.is_empty());
                }
                CalibrationStatus::NotMeasured => {
                    assert!(interval.coverage_record.is_empty());
                    assert!(interval.calibration_sha.is_empty());
                    assert!(interval.calibration.record_id.is_none());
                }
                other => panic!("{dependence} {score:?}: unexpected calibration status {other:?}"),
            }
        }
        let difference = prepared
            .expected_score_interval_with_context(
                &ScoreIntervalQuery {
                    predictor: "forecast_b".to_owned(),
                    reference: Some("forecast_a".to_owned()),
                    score: ScoreKind::Crps,
                    level: 0.95,
                },
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .expect("measured difference");
        assert!(difference.lower < difference.upper);
        assert_eq!(difference.reference.as_deref(), Some("forecast_a"));
    }
}

#[test]
fn the_serial_log_score_and_difference_are_measured_but_the_serial_crps_mean_is_a_boundary() {
    let prepared = assess(&spec(Design::Serial, 1600, FitDeclaration::NotFitted, true));
    prepared
        .expected_score_interval_with_context(
            &mean_query(ScoreKind::Log),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("measured");
    prepared
        .expected_score_interval_with_context(
            &ScoreIntervalQuery {
                predictor: "forecast_b".to_owned(),
                reference: Some("forecast_a".to_owned()),
                score: ScoreKind::Crps,
                level: 0.95,
            },
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("measured");
    let boundary = prepared
        .expected_score_interval_with_context(
            &mean_query(ScoreKind::Crps),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .expect("a named boundary is reported, annotated");
    assert!(boundary.lower < boundary.upper);
    // A boundary is a property of the supplied record: a record of this construction that
    // under-covers is measured below nominal, and one that does not is calibrated. The
    // shipped records are never read.
    let basis = boundary.calibration.basis.clone().expect("the interval reports its construction");
    let rows = basis.scope.row_count;
    let record = antecedent_io_core::calibration_test_support::synthetic_record(
        &basis,
        "serial_crps",
        (rows, rows),
    );
    let mut below = record;
    below.boundary = true;
    below.observed = 0.5;
    let slot_under = |records| {
        antecedent_io_core::calibration_test_support::with_calibration_records(records, || {
            prepared
                .expected_score_interval_with_context(
                    &mean_query(ScoreKind::Crps),
                    &antecedent_core::ExecutionContext::for_tests(0),
                )
                .unwrap()
                .calibration
        })
    };
    assert_eq!(slot_under(vec![record]).status, CalibrationStatus::Calibrated);
    assert_eq!(slot_under(vec![below]).status, CalibrationStatus::MeasuredBelowNominal);
    assert_eq!(slot_under(Vec::new()).status, CalibrationStatus::NotMeasured);
}

/// The frozen 60-digit evaluation of the Student-t score-interval definition
/// (`antecedent-validate/tests/oracle_data/predictive_assessment_reference.py`), which never
/// calls the code under test.
fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../antecedent-validate/tests/oracle_data/predictive_assessment_reference.json"
    ))
    .expect("frozen reference")
}

fn reference_vec(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(|v| v.as_f64().expect("number")).collect()
}

fn reference_close(got: f64, want: f64, relative: f64, what: &str) {
    assert!((got - want).abs() <= 1e-12 + relative * want.abs(), "{what}: {got} vs {want}");
}

/// The published `PreparedPredictiveAssessment::expected_score_interval` under iid, serial (a
/// shuffled time index) and cluster dependence equals the 60-digit reference: mean, standard
/// error, degrees of freedom and both end points of the mean CRPS and of the CRPS difference,
/// at two levels. The tolerances are those of the kernel reference test: the mean and standard
/// error are sums of 60-digit values (relative 1e-10 and 1e-9), the end points carry a
/// Student-t quantile evaluated to about 1e-8 (relative 1e-7).
#[test]
fn the_published_score_interval_equals_the_student_t_reference_of_the_declared_dependence() {
    antecedent::evidence_unit!("capability", "design_based.predictive_score_interval");
    let r = reference();
    let g = &r["gauss"];
    let means = reference_vec(&g["means"]);
    let mean_b = reference_vec(&g["mean_b"]);
    let outcomes: Vec<Outcome> =
        reference_vec(&g["outcomes"]).into_iter().map(Outcome::Real).collect();
    let n = means.len();
    let time_index: Vec<u64> =
        reference_vec(&g["time_index"]).into_iter().map(|v| v as u64).collect();
    let labels: Vec<u32> = reference_vec(&g["labels"]).into_iter().map(|v| v as u32).collect();
    let target = PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units");
    let predictor = |name: &str, centres: &[f64], sd: f64| PredictorLaws {
        name: name.to_owned(),
        source: LawSource::Native { model: name.to_owned() },
        target: target.clone(),
        laws: centres.iter().map(|m| ForecastLaw::gaussian(*m, sd)).collect(),
        fit: FitDeclaration::NotFitted,
    };
    for (name, dependence) in [
        ("iid", DependenceDeclaration::Iid),
        (
            "serial",
            DependenceDeclaration::Serial { time_index: time_index.clone(), truncation_lag: 3 },
        ),
        ("cluster", DependenceDeclaration::Cluster { labels: labels.clone() }),
    ] {
        let mut spec = PredictiveAssessmentSpec::new(
            RealizedObservations {
                target: target.clone(),
                ids: (0..n as u64)
                    .map(|i| {
                        let minted = ObservationKey::from_key(
                            "predictive-assessment-reference",
                            &i.to_le_bytes(),
                        );
                        ObservationKey::from_bytes(*minted.as_bytes())
                    })
                    .collect(),
                outcomes: outcomes.clone(),
            },
            vec![
                predictor("a", &means, g["sd_a"].as_f64().unwrap()),
                predictor("b", &mean_b, g["sd_b"].as_f64().unwrap()),
            ],
            ValidationDesign::SimulationStream { stream: "reference".into() },
            vec![ScoreKind::Crps],
        );
        spec.dependence = Some(dependence);
        spec.pit_bins = 8;
        spec.interval_levels = vec![0.5];
        let prepared = assess(&spec);
        for level in [0.9, 0.5] {
            let want_set = &g["intervals"][level.to_string()];
            for (suffix, reference) in [("mean", None), ("diff", Some("b".to_owned()))] {
                // The difference is a minus b: the candidate is `a`, the reference `b`.
                let query = ScoreIntervalQuery {
                    predictor: "a".into(),
                    reference,
                    score: ScoreKind::Crps,
                    level,
                };
                let got = prepared
                    .expected_score_interval_with_context(
                        &query,
                        &antecedent_core::ExecutionContext::for_tests(0),
                    )
                    .unwrap_or_else(|err| panic!("{name} {suffix} {level}: {err:?}"));
                let want = &want_set[format!("{name}_{suffix}")];
                let tag = format!("{name} {suffix} level {level}");
                assert_eq!(got.cases, n);
                reference_close(got.mean, want["mean"].as_f64().unwrap(), 1e-10, &tag);
                reference_close(got.standard_error, want["se"].as_f64().unwrap(), 1e-9, &tag);
                reference_close(got.degrees_of_freedom, want["df"].as_f64().unwrap(), 1e-13, &tag);
                reference_close(got.lower, want["lower"].as_f64().unwrap(), 1e-7, &tag);
                reference_close(got.upper, want["upper"].as_f64().unwrap(), 1e-7, &tag);
            }
        }
    }
}
