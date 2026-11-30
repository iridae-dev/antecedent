//! Repeated-sampling coverage of the pooled interval of a measured exposure's effect, scored
//! against a planted truth, for every declaration.
//!
//! Each replicate plants a dataset, declares the measurement on the exposure, imputes the
//! exposure draws, runs the ordinary frequentist average-effect study on every completed table
//! and reports the Rubin pooled `t` interval at 0.95 (`StudyBuilder::measured_exposure` and
//! `PreparedMeasuredExposure::estimate`). A replicate whose imputation or study refuses is a
//! skip and counts as a miss.
//!
//! * shared misclassification: sensitivity 0.85, specificity 0.9, rates declared with variance
//!   `1e-4`, continuous outcome, planted effect 2;
//! * outcome-differential misclassification: cases (0.9, 0.8), controls (0.7, 0.95), each
//!   declared as a validation study's estimate (planted rate plus an error of the declared
//!   variance `1e-4`), a 0/1 outcome, truth the planted risk difference of a logistic outcome integrated over the
//!   covariate;
//! * per-unit probabilities calibrated given the covariate, planted effect 2;
//! * covariate-dependent detection `expit(-1 + 0.8 c)` of a count `c ~ Poisson(3)` with its two
//!   parameters carried with their variances, planted effect 2;
//! * three conditionally independent codings of a latent binary facet (sensitivity 0.8,
//!   specificity 0.85), planted effect 2.
//!
//! The imputation and the pooling are conservative by construction when the imputation outcome
//! model is richer than needed; coverage at or above nominal is a pass.
//!
//! Ignored tests run via `scripts/measure_calibration.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "bounded replicate indices in a calibration fixture"
)]
#![allow(clippy::cast_precision_loss, reason = "bounded simulation sizes and small indices")]

mod common;

use antecedent::StudyBuilder;
use antecedent_core::ExecutionContext;
use common::calibration::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim,
};
use common::measured_exposure_dgp::{Scenario, analyse, plant, request};

const DRAWS: usize = 12;
const ROWS: u64 = 1500;

/// One replicate's reported interval, the construction it was reported under and its row count.
struct Reading {
    interval: (f64, f64),
    construction: Construction,
    rows: u64,
}

fn construction(estimator: &str, dependence: &str) -> Construction {
    Construction {
        query: "MeasurementCorrectedFunctional".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: estimator.into(),
        interval_method: "rubin_t_interval".into(),
        se_kind: "rubin_total_variance".into(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: "measured_exposure_effect".into(),
        identification: "point".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tmeasurement.measured_exposure_effect".into()),
    }
}

/// Score `replicate` over `n_sim()` datasets against each dataset's planted truth and assert
/// nominal coverage.
fn measure(
    test: &'static str,
    dgp: &'static str,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<(Reading, f64)> + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "rubin_t_interval" },
        REPORTED_LEVEL,
    );
    let readings = map_replicates(n_sim(), |rep| replicate(grid_seed(seed_base + rep)));
    for reading in readings {
        let Some((reading, truth)) = reading else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &reading.construction,
            ScopeFacts {
                row_count: reading.rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(reading.interval), truth);
    }
    tally.assert();
}

fn measure_product(
    test: &'static str,
    dgp: &'static str,
    seed_base: u64,
    replicate: impl Fn(u64) -> Option<(Reading, f64)> + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "rubin_t_interval" },
        REPORTED_LEVEL,
    )
    .measures("capability", "measurement.measured_exposure_effect")
    .for_product("measurement.measured_exposure_effect.interval");
    let readings = map_replicates(n_sim(), |rep| replicate(grid_seed(seed_base + rep)));
    for reading in readings {
        let Some((reading, truth)) = reading else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &reading.construction,
            ScopeFacts {
                row_count: reading.rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(reading.interval), truth);
    }
    tally.assert();
}

fn replicate(
    scenario: Scenario,
    estimator: &str,
    dependence: &str,
    seed: u64,
) -> Option<(Reading, f64)> {
    let n = grid_n(ROWS as usize);
    // The study of a completed table needs the stack a prepared study result needs in a debug
    // build.
    let estimator = estimator.to_owned();
    let dependence = dependence.to_owned();
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let planted = plant(scenario, n, seed);
            let ctx = ExecutionContext::for_tests(seed);
            let study = StudyBuilder::measured_exposure(
                &planted.declaration,
                planted.columns.clone(),
                request(DRAWS, seed ^ 0x5EED),
                &ctx,
            )
            .ok()?;
            let estimate = study.estimate(|table| analyse(&planted, table, &ctx)).ok()?;
            Some((
                Reading {
                    interval: estimate.effect.interval(REPORTED_LEVEL),
                    construction: construction(&estimator, &dependence),
                    rows: n as u64,
                },
                planted.truth,
            ))
        })
        .ok()?
        .join()
        .ok()?
}

#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_shared_misclassification_rubin_l95() {
    measure(
        "measured_exposure_shared_misclassification_rubin_l95",
        "shared_misclassified_exposure_effect_2",
        0x4E11_0000,
        |seed| {
            replicate(
                Scenario::Shared,
                "measurement.measured_exposure_effect.misclassified",
                "declared_non_differential",
                seed,
            )
        },
    );
}

#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_differential_misclassification_rubin_l95() {
    measure(
        "measured_exposure_differential_misclassification_rubin_l95",
        "outcome_differential_misclassified_exposure_risk_difference",
        0x4E12_0000,
        |seed| {
            replicate(
                Scenario::DifferentialValidated,
                "measurement.measured_exposure_effect.misclassified",
                "declared_differential_by_outcome",
                seed,
            )
        },
    );
}

#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_soft_probabilities_rubin_l95() {
    measure(
        "measured_exposure_soft_probabilities_rubin_l95",
        "calibrated_exposure_probability_effect_2",
        0x4E13_0000,
        |seed| {
            replicate(
                Scenario::Soft,
                "measurement.measured_exposure_effect.soft",
                "declared_non_differential",
                seed,
            )
        },
    );
}

#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_detection_rubin_l95() {
    measure(
        "measured_exposure_detection_rubin_l95",
        "covariate_dependent_detection_effect_2",
        0x4E14_0000,
        |seed| {
            replicate(
                Scenario::Detected,
                "measurement.measured_exposure_effect.detected",
                "declared_non_differential",
                seed,
            )
        },
    );
}

#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_repeat_codings_rubin_l95() {
    measure(
        "measured_exposure_repeat_codings_rubin_l95",
        "three_binary_codings_of_a_latent_facet_effect_2",
        0x4E15_0000,
        |seed| {
            replicate(
                Scenario::Repeat,
                "measurement.measured_exposure_effect.repeat_coded",
                "declared_non_differential",
                seed,
            )
        },
    );
}

#[doc = "antecedent-calibration-group 1995 grid"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.measured_exposure_shared_rubin_interval.v2_validation_not_applicable"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.measured_exposure_differential_rubin_interval.v2_validation_not_applicable"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.measured_exposure_soft_rubin_interval.v2_validation_not_applicable"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.measured_exposure_detection_rubin_interval.v2_validation_not_applicable"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.interval cov.measurement_corrected_functional.dag.frequentist.rubin_t_interval.l95.measured_exposure_repeat_rubin_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_interval_products() {
    measure_product(
        "measured_exposure_shared_rubin_interval",
        "shared_misclassified_exposure_effect_2",
        0x4E11_0000,
        |seed| {
            replicate(
                Scenario::Shared,
                "measurement.measured_exposure_effect.misclassified",
                "declared_non_differential",
                seed,
            )
        },
    );
    measure_product(
        "measured_exposure_differential_rubin_interval",
        "outcome_differential_misclassified_exposure_risk_difference",
        0x4E12_0000,
        |seed| {
            replicate(
                Scenario::DifferentialValidated,
                "measurement.measured_exposure_effect.misclassified",
                "declared_differential_by_outcome",
                seed,
            )
        },
    );
    measure_product(
        "measured_exposure_soft_rubin_interval",
        "calibrated_exposure_probability_effect_2",
        0x4E13_0000,
        |seed| {
            replicate(
                Scenario::Soft,
                "measurement.measured_exposure_effect.soft",
                "declared_non_differential",
                seed,
            )
        },
    );
    measure_product(
        "measured_exposure_detection_rubin_interval",
        "covariate_dependent_detection_effect_2",
        0x4E14_0000,
        |seed| {
            replicate(
                Scenario::Detected,
                "measurement.measured_exposure_effect.detected",
                "declared_non_differential",
                seed,
            )
        },
    );
    measure_product(
        "measured_exposure_repeat_rubin_interval",
        "three_binary_codings_of_a_latent_facet_effect_2",
        0x4E15_0000,
        |seed| {
            replicate(
                Scenario::Repeat,
                "measurement.measured_exposure_effect.repeat_coded",
                "declared_non_differential",
                seed,
            )
        },
    );
}

/// The point product's registered check: on the cited plantings, the pooled effect is within
/// four standard errors of the planted value and the pooled moments are Rubin's rules.
fn planted_case(scenario: Scenario, rows: usize, seed: u64, draw_seed: u64) -> Option<f64> {
    let planted = plant(scenario, rows, seed);
    let ctx = ExecutionContext::for_tests(0x4D45_0001);
    let Ok(study) = StudyBuilder::measured_exposure(
        &planted.declaration,
        planted.columns.clone(),
        request(16, draw_seed),
        &ctx,
    ) else {
        return None;
    };
    let Ok(estimate) = study.estimate(|table| analyse(&planted, table, &ctx)) else {
        return None;
    };
    let effect = &estimate.effect;
    let within_band =
        (effect.pooled.point - planted.truth).abs() < 4.0 * effect.standard_error() + 0.03;
    let draws = effect.points.len() as f64;
    let mean = effect.points.iter().sum::<f64>() / draws;
    let within = effect.variances.iter().sum::<f64>() / draws;
    let between =
        effect.points.iter().map(|point| (point - mean).powi(2)).sum::<f64>() / (draws - 1.0);
    let total = within + (1.0 + 1.0 / draws) * between;
    let rubin = (effect.pooled.point - mean).abs() < 1e-12
        && (effect.pooled.within - within).abs() < 1e-12
        && (effect.pooled.between - between).abs() < 1e-12
        && (effect.pooled.total - total).abs() < 1e-12;
    (within_band && rubin).then_some(effect.pooled.point)
}

fn planted_cases() -> (Vec<f64>, bool) {
    let mut values = Vec::new();
    for (scenario, rows, seed, draw_seed) in [
        (Scenario::Shared, 3000, 11, 11 ^ 0xA5),
        (Scenario::Differential, 6000, 21, 77),
        (Scenario::Soft, 3000, 41, 41 ^ 0xA5),
        (Scenario::Detected, 3000, 51, 51 ^ 0xA5),
        (Scenario::Repeat, 3000, 61, 61 ^ 0xA5),
    ] {
        let Some(point) = planted_case(scenario, rows, seed, draw_seed) else {
            return (values, false);
        };
        values.push(point);
    }
    (values, true)
}

#[doc = "antecedent-calibration-group 1996 grid"]
#[doc = "antecedent-calibration-assay capability:measurement.measured_exposure_effect measurement.measured_exposure_effect.point.1 cov.measured_exposure_point.not_applicable.frequentist.none.l95.measured_exposure_point_matches_the_fixture.v2_validation_not_applicable.point"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn measured_exposure_point_matches_the_fixture() {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "measured_exposure_point_matches_the_fixture",
            dgp: "planted_cases_seeds_11_21_41_51_61",
            interval: "none",
        },
        REPORTED_LEVEL,
    )
    .labelled("point")
    .measures("capability", "measurement.measured_exposure_effect")
    .for_product("measurement.measured_exposure_effect.point.1");
    let construction = Construction {
        query: "MeasuredExposurePoint".into(),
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
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tmeasurement.measured_exposure_effect".into()),
    };
    let scope = ScopeFacts {
        row_count: 3000,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (values, matched) = planted_cases();
    assert!(matched, "a cited planting missed its four-standard-error or Rubin check");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, matched);
    tally.assert_exact_fixture(
        "planted_effect_within_four_pooled_standard_errors_and_rubin_rules_within_1e-12",
    );
}
