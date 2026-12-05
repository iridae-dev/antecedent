//! Coverage of an entire fixed contrast family and of learned schedule statements.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::{CausalError, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, LongitudinalCalibrationDesign, LongitudinalRegimeMethod,
    LongitudinalRegimeQuery, LongitudinalScheduleFamily, LongitudinalScheduleTarget, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::error::EstimationError;
use antecedent_stats::StatsError;
use common::measurement::{
    CoverageSide, CoverageTally, REPORTED_LEVEL, RecordKey, gaussian, grid_n, map_replicates,
    n_sim, uniform,
};
use common::measurement_bind::{bind_reported, constructions};

fn evaluate(
    subjects: usize,
    means: [f64; 4],
    target: LongitudinalScheduleTarget,
    design: LongitudinalCalibrationDesign,
    seed: u64,
) -> Option<(antecedent::PreparedStudy, antecedent::StudyResult)> {
    let mut assigned = uniform(seed, 211);
    let mut noise = gaussian(seed ^ 0xd4);
    let mut histories = Vec::with_capacity(subjects * 2);
    let mut endpoint = Vec::with_capacity(subjects);
    for _ in 0..subjects {
        let first = assigned() < 0.5;
        let second = assigned() < 0.5;
        histories.extend([first, second]);
        endpoint.push(means[2 * usize::from(first) + usize::from(second)] + noise());
    }
    let query = LongitudinalRegimeQuery {
        calibration_design: Some(design),
        outcome: VariableId::from_raw(0),
        method: LongitudinalRegimeMethod::ScheduleFamily(LongitudinalScheduleFamily {
            schedules: 0b1111,
            target,
            draws: 199,
        }),
        period_outcome_predictions: None,
        known_fixed_outcome_predictions: false,
        stabilizing_numerator_probabilities: None,
        q_predictions: None,
        observation_history: None,
        prediction_fold_ids: None,
        periods: 2,
        treatment_history: histories.into(),
        regime_actions: vec![false; subjects * 2].into(),
        treatment_probabilities: vec![0.5; subjects * 2].into(),
        censoring_probabilities: vec![1.0; subjects * 2].into(),
        outcome_observed: vec![true; subjects].into(),
        subject_ids: (0..subjects).map(|i| Arc::from(format!("schedule-{i}"))).collect(),
        fold_ids: (0..subjects).map(|i| u32::try_from(i % 2).unwrap()).collect(),
        excluded_fold_predictions: false,
        probabilities_known_by_design: true,
        minimum_probability: 0.01,
        rule_id: None,
        rule_version: None,
        rule_provenance: None,
    };
    let table = TabularData::from_f64_columns([("endpoint", endpoint.as_slice())]).unwrap();
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(table.clone())
        .query(CausalQuery::LongitudinalRegime(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    match prepared.estimate(&table, &ctx) {
        Ok(result) => Some((prepared, result)),
        Err(CausalError::Estimate(EstimationError::Stats(StatsError::Unsupported { .. }))) => None,
        Err(error) => panic!("unexpected schedule calibration failure: {error}"),
    }
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn fixed_longitudinal_schedule_family_joint_coverage() {
    let subjects = grid_n(800);
    let means = [1.0, 2.0, 3.0, 4.0];
    let observations = map_replicates(n_sim(), |seed| {
        let (prepared, result) = evaluate(
            subjects,
            means,
            LongitudinalScheduleTarget::Contrasts { reference: 0, contrasts: 0b1110 },
            LongitudinalCalibrationDesign::FixedScheduleFamily,
            seed ^ 0x5319_1020,
        )?;
        let family = result.longitudinal_regime().unwrap().schedule_family.as_ref().unwrap();
        let statistic = family
            .contrasts
            .iter()
            .map(|contrast| {
                let truth = means[contrast.schedule as usize] - means[contrast.reference as usize];
                ((contrast.difference - truth) / contrast.standard_error).abs()
            })
            .fold(0.0_f64, f64::max);
        let reported = constructions(&prepared.contract_for_result(&result).unwrap(), &result);
        Some((family.critical_value, statistic, reported))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "fixed_longitudinal_schedule_family_joint_coverage",
            dgp: "independent_fair_coin_decisions_four_known_gaussian_schedule_values",
            interval: "simultaneous_band",
        },
        REPORTED_LEVEL,
    );
    for observation in observations {
        if let Some((critical, statistic, reported)) = observation {
            bind_reported(&mut tally, &reported);
            // This event is exactly coverage of all three contrasts by the reported family.
            tally.record(Some((0.0, critical)), statistic);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

fn learned_coverage(test: &'static str, dgp: &'static str, means: [f64; 4], true_optima: &[u8]) {
    let subjects = grid_n(800);
    let observations = map_replicates(n_sim(), |seed| {
        let (prepared, result) = evaluate(
            subjects,
            means,
            LongitudinalScheduleTarget::Learn { training_fold: 0 },
            if true_optima.len() > 1 {
                LongitudinalCalibrationDesign::LearnedScheduleTiedOptima
            } else {
                LongitudinalCalibrationDesign::LearnedScheduleUniqueOptimum
            },
            seed ^ 0x5320_1020,
        )?;
        let fit = result.longitudinal_regime().unwrap();
        let family = fit.schedule_family.as_ref().unwrap();
        let learning = family.learning.as_ref().unwrap();
        let mut maximum = 0.0_f64;
        for contrast in &family.contrasts {
            if true_optima.contains(&contrast.schedule) {
                maximum = maximum.max(-contrast.difference / contrast.standard_error);
            }
            if true_optima.contains(&contrast.reference) {
                maximum = maximum.max(contrast.difference / contrast.standard_error);
            }
        }
        assert_eq!(
            maximum <= family.critical_value,
            true_optima.iter().all(|optimum| learning.optimum_set.contains(optimum))
        );
        let reported = constructions(&prepared.contract_for_result(&result).unwrap(), &result);
        Some((
            fit.value_interval_95.unwrap(),
            means[learning.selected_schedule as usize],
            family.critical_value,
            maximum,
            reported,
        ))
    });
    let mut selected =
        CoverageTally::for_record(RecordKey { test, dgp, interval: "analytic_se" }, REPORTED_LEVEL)
            .labelled("selected_value");
    let mut optima = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "simultaneous_band" },
        REPORTED_LEVEL,
    )
    .labelled("all_true_optima");
    for observation in observations {
        if let Some(([lower, upper], truth, critical, maximum, reported)) = observation {
            bind_reported(&mut selected, &reported);
            selected.record(Some((lower, upper)), truth);
            bind_reported(&mut optima, &reported);
            optima.record(Some((0.0, critical)), maximum);
        } else {
            selected.skip();
            optima.skip();
        }
    }
    selected.assert();
    optima.assert_one_sided(
        CoverageSide::Upper,
        "every_true_optimal_schedule_is_in_the_reported_set",
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_longitudinal_schedule_unique_optimum_coverage() {
    learned_coverage(
        "learned_longitudinal_schedule_unique_optimum_coverage",
        "independent_fair_coin_decisions_unique_optimal_gaussian_schedule",
        [1.0, 2.0, 3.0, 5.0],
        &[3],
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn learned_longitudinal_schedule_tied_optima_coverage() {
    learned_coverage(
        "learned_longitudinal_schedule_tied_optima_coverage",
        "independent_fair_coin_decisions_tied_optimal_gaussian_schedules",
        [1.0, 2.0, 5.0, 5.0],
        &[2, 3],
    );
}

fn score_fixed_contrasts(test: &'static str, label: &'static str, means: [f64; 4]) {
    // The fixed row admits 800 evaluation subjects; the learned rows hold out half and
    // admit 400. Base 1600 keeps every grid point inside those floors.
    let subjects = grid_n(1600);
    let observations = map_replicates(n_sim(), |seed| {
        let (prepared, result) = evaluate(
            subjects,
            means,
            LongitudinalScheduleTarget::Contrasts { reference: 0, contrasts: 0b1110 },
            LongitudinalCalibrationDesign::FixedScheduleFamily,
            seed ^ 0x5319_1021,
        )?;
        let family = result.longitudinal_regime().unwrap().schedule_family.as_ref().unwrap();
        let statistic = family
            .contrasts
            .iter()
            .map(|contrast| {
                let truth = means[contrast.schedule as usize] - means[contrast.reference as usize];
                ((contrast.difference - truth) / contrast.standard_error).abs()
            })
            .fold(0.0_f64, f64::max);
        let reported = constructions(&prepared.contract_for_result(&result).unwrap(), &result);
        Some((family.critical_value, statistic, reported))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "fixed_h2_schedule_means_1_2_3_10", interval: "simultaneous_band" },
        REPORTED_LEVEL,
    )
    .labelled(label);
    for observation in observations {
        if let Some((critical, statistic, reported)) = observation {
            bind_reported(&mut tally, &reported);
            tally.record(Some((0.0, critical)), statistic);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

fn score_selected(test: &'static str, label: &'static str, means: [f64; 4], tied: bool) {
    // The fixed row admits 800 evaluation subjects; the learned rows hold out half and
    // admit 400. Base 1600 keeps every grid point inside those floors.
    let subjects = grid_n(1600);
    let observations = map_replicates(n_sim(), |seed| {
        let (prepared, result) = evaluate(
            subjects,
            means,
            LongitudinalScheduleTarget::Learn { training_fold: 0 },
            if tied {
                LongitudinalCalibrationDesign::LearnedScheduleTiedOptima
            } else {
                LongitudinalCalibrationDesign::LearnedScheduleUniqueOptimum
            },
            seed ^ 0x5320_1021,
        )?;
        let fit = result.longitudinal_regime().unwrap();
        let family = fit.schedule_family.as_ref().unwrap();
        let selected = family.learning.as_ref().unwrap().selected_schedule;
        let reported = constructions(&prepared.contract_for_result(&result).unwrap(), &result);
        // The estimand is the trained schedule's value under the generating law.
        Some((fit.value_interval_95.unwrap(), means[selected as usize], reported))
    });
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "learned_h2_selected_schedule_value_10", interval: "analytic_se" },
        REPORTED_LEVEL,
    )
    .labelled(label);
    for observation in observations {
        if let Some(([lower, upper], truth, reported)) = observation {
            bind_reported(&mut tally, &reported);
            tally.record(Some((lower, upper)), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 1975 grid"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:fixed_h2_four_schedules_vs_never_treat_gaussian_v1:paired_schedule_score_max_t:simultaneous_95_fixed_schedule_contrasts fixed_h2_four_schedules_vs_never_treat_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.simultaneous_band.l95.graphless_schedule_known_contrasts.v2_validation_not_applicable.fixed"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:learned_h2_four_schedules_unique_gaussian_v1:held_out_schedule_value_and_paired_score_max_t:pointwise_95_selected_value_and_simultaneous_95_optimum_set learned_h2_four_schedules_selected_value_unique_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_schedule_known_contrasts.v2_validation_not_applicable.unique"]
#[doc = "antecedent-measurement-assay graphless:longitudinal_regime:learned_h2_four_schedules_tied_gaussian_v1:held_out_schedule_value_and_paired_score_max_t:pointwise_95_selected_value_and_simultaneous_95_optimum_set learned_h2_four_schedules_selected_value_tied_gaussian_v1 cov.longitudinal_regime.randomized_trial.frequentist.analytic_se.l95.graphless_schedule_known_contrasts.v2_validation_not_applicable.tied"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graphless_schedule_known_contrasts() {
    score_fixed_contrasts("graphless_schedule_known_contrasts", "fixed", [1.0, 2.0, 3.0, 10.0]);
    score_selected("graphless_schedule_known_contrasts", "unique", [1.0, 2.0, 3.0, 10.0], false);
    score_selected("graphless_schedule_known_contrasts", "tied", [1.0, 2.0, 10.0, 10.0], true);
}
