//! Engineering tests of the surface `predictive_score_interval_facade.rs` covers. `predictive_score_interval_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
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

#[allow(
    dead_code,
    reason = "a shape shared with predictive_score_interval_facade.rs, whose tests use the rest"
)]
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
fn a_design_no_record_measured_is_reported_not_calibrated() {
    // Below the measured number of cases, at another level, and for a different dependence
    // declaration at the same cases. A supplied record that measured the iid 800-case mean
    // calibrates exactly that design; the status is never read from the shipped records.
    let slot = |prepared: &PreparedPredictiveAssessment, query: &ScoreIntervalQuery| {
        prepared
            .expected_score_interval_with_context(
                query,
                &antecedent_core::ExecutionContext::for_tests(0),
            )
            .unwrap()
            .calibration
    };
    let measured = assess(&spec(Design::Iid, 800, FitDeclaration::NotFitted, true));
    let small = assess(&spec(Design::Iid, 100, FitDeclaration::NotFitted, true));
    let serial_short = assess(&spec(Design::Serial, 800, FitDeclaration::NotFitted, true));
    let crps = mean_query(ScoreKind::Crps);
    let mut ninety = mean_query(ScoreKind::Crps);
    ninety.level = 0.9;
    let log = mean_query(ScoreKind::Log);
    antecedent_io_core::calibration_test_support::assert_status_follows_records(
        || slot(&measured, &crps),
        || slot(&small, &crps),
    );
    antecedent_io_core::calibration_test_support::assert_status_follows_records(
        || slot(&measured, &crps),
        || slot(&measured, &ninety),
    );
    antecedent_io_core::calibration_test_support::assert_status_follows_records(
        || slot(&measured, &log),
        || slot(&serial_short, &log),
    );
}

#[test]
fn an_in_sample_predictor_and_an_undeclared_dependence_are_refused() {
    let in_sample = assess(&spec(Design::Iid, 800, FitDeclaration::FittedOn(Vec::new()), true));
    let refused = in_sample
        .expected_score_interval_with_context(
            &mean_query(ScoreKind::Crps),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap_err();
    assert_eq!(refused.code, "evidence_double_counted");
    assert_eq!(refused.detail, antecedent_core::reason_details::predictive_assessment::IN_SAMPLE);
    let undeclared = assess(&spec(Design::Iid, 800, FitDeclaration::NotFitted, false));
    let refused = undeclared
        .expected_score_interval_with_context(
            &mean_query(ScoreKind::Crps),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap_err();
    assert_eq!(refused.code, "sampling_dependence_unknown");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::predictive_assessment::INTERVAL_DEPENDENCE_UNDECLARED
    );
}

#[test]
fn the_unscoped_request_stays_refused() {
    let prepared = assess(&spec(Design::Iid, 800, FitDeclaration::NotFitted, true));
    let refused = prepared.request_score_interval().unwrap_err();
    assert_eq!(refused.code, "quantity_semantics_mismatch");
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::predictive_assessment::INTERVAL_NOT_SUPPORTED
    );
}
