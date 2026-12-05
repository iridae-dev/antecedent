//! Independent raw native points.
//!
//! Each publisher returns its own closed form. The record for that publisher
//! scores only that form, against the same independent reference as the
//! scientific test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::support::raw_native::{
    difference_in_differences, estimate_ancova_effect, estimate_cuped_effect,
    estimate_network_interference, estimate_observational_network_exposure,
    estimate_saturation_interference, estimate_switchback_effect,
    evaluate_binary_policy_doubly_robust, evaluate_longitudinal_regime_value,
    evaluate_sequential_doubly_robust, evaluate_sequential_gformula, exact_randomization_test,
    group_time_att, randomized_cumulative_incidence_ipcw, randomized_survival_ipcw,
};
use antecedent_core::{
    AssignmentDesign, ExecutionContext, ExposureLevel, ExposureMapping,
    ExposurePropensityProvenance, InterferenceFunctional, InterferenceQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_estimate::ObservationalExposureSpec;
use antecedent_estimate::policy_value::BinaryPolicyDesign;
use antecedent_stats::ExposureProbabilityMethod;
use antecedent_stats::longitudinal_regime::{SequentialDrInputs, SubjectHistories};
use antecedent_stats::survival::{KnownCensoring, SurvivalRows};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn close(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-10
}

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_reference", interval: "none" },
        LEVEL,
    )
    .labelled("independent_reference")
    .measures("capability", unit)
    .for_product(product);
    let construction = Construction {
        query: "RawNativePoint".into(),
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
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_1e-10_of_the_independent_reference");
}

fn paired_network() -> NetworkData {
    let data = TabularData::from_f64_columns([("y", [2., 2., 8., 8.].as_slice())]).unwrap();
    let edges = [(0, 1), (1, 0), (2, 3), (3, 2)].map(|(from, to)| NetworkEdge::new(from, to, 1.));
    NetworkData::try_new(data, edges.to_vec()).unwrap()
}

fn known_censoring() -> KnownCensoring<'static> {
    KnownCensoring {
        times: &[0., 1., 2.],
        survival: &[1., 0.5, 0.5, 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        minimum_probability: 0.1,
    }
}

fn survival_rows(event_code: &'static [i64]) -> SurvivalRows<'static> {
    SurvivalRows {
        duration: &[1., 2., 2., 1., 2., 2.],
        event_code,
        treated: &[false, false, false, true, true, true],
        delayed_entry: None,
    }
}

#[doc = "antecedent-measurement-group 2041 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.difference_in_differences raw_native.difference_in_differences.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.difference_in_differences_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn difference_in_differences_matches_the_independent_reference() {
    score(
        "raw_native.difference_in_differences",
        "raw_native.difference_in_differences.point.1",
        "difference_in_differences_matches_the_independent_reference",
        8,
        || {
            let (point, evidence) = difference_in_differences(
                [2., 6., 5., 7., 11., 10., 17., 19.].into_iter(),
                &[false, false, false, false, true, true, true, true],
                &[false, false, true, true, true, false, true, true],
            )
            .unwrap();
            let passed = evidence.id == "raw_native.difference_in_differences"
                && evidence.interval == "no_interval_reported"
                && close(point, (47. / 3. - 10.) - (6. - 4.));
            (vec![point], passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2042 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.group_time_att raw_native.group_time_att.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.group_time_att_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn group_time_att_matches_the_independent_reference() {
    score(
        "raw_native.group_time_att",
        "raw_native.group_time_att.point.1",
        "group_time_att_matches_the_independent_reference",
        18,
        || {
            let subjects = [
                "a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d", "e", "e", "e", "f",
                "f", "f",
            ];
            let (points, evidence) = group_time_att(
                &[4., 8., 11., 6., 8., 15., 3., 5., 12., 4., 6., 11., 10., 11., 14., 7., 10., 14.],
                &subjects,
                &[1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
                &[2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0],
                &subjects,
            )
            .unwrap();
            let effects = points
                .iter()
                .map(|point| (point.cohort, point.period, point.effect))
                .collect::<Vec<_>>();
            let passed = evidence.id == "raw_native.group_time_att"
                && effects == [(2, 2, 3. - 2.), (2, 3, 8. - 5.5), (3, 3, 6. - 3.5)]
                && points.iter().zip([1., 1.625, 0.625]).all(|(point, squares)| {
                    (point.treated_subjects, point.comparison_subjects, point.clusters) == (2, 2, 4)
                        && close(point.standard_error, (4_f64 / 3. * squares).sqrt())
                });
            let mut values: Vec<f64> = effects.iter().map(|(_, _, effect)| *effect).collect();
            values.extend(points.iter().map(|point| point.standard_error));
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2043 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_network_interference raw_native.estimate_network_interference.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_network_interference_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_network_interference_matches_the_independent_reference() {
    score(
        "raw_native.estimate_network_interference",
        "raw_native.estimate_network_interference.point.1",
        "estimate_network_interference_matches_the_independent_reference",
        4,
        || {
            let query = InterferenceQuery::new(
                AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
                ExposureMapping::NeighborCount,
                InterferenceFunctional::ExposureContrast {
                    outcome: VariableId::from_raw(0),
                    from: ExposureLevel { own: 0., neighbors: 0. },
                    to: ExposureLevel { own: 1., neighbors: 1. },
                },
            );
            let (result, evidence) = estimate_network_interference(
                &query,
                &paired_network(),
                &[false, false, true, true],
                1,
                &ExecutionContext::production_default(1),
            )
            .unwrap();
            let passed = evidence.id == "raw_native.estimate_network_interference"
                && close(result.contrast.horvitz_thompson, (2. * 8. - 2. * 2.) / (4. * 0.25))
                && close(result.contrast.hajek, 8. - 2.)
                && close(result.minimum_exposure_probability, 0.25)
                && result.from_probability_method == ExposureProbabilityMethod::Exact
                && result.to_probability_method == ExposureProbabilityMethod::Exact;
            (
                vec![
                    result.contrast.horvitz_thompson,
                    result.contrast.hajek,
                    result.minimum_exposure_probability,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2044 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_observational_network_exposure raw_native.estimate_observational_network_exposure.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_observational_network_exposure_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_observational_network_exposure_matches_the_independent_reference() {
    score(
        "raw_native.estimate_observational_network_exposure",
        "raw_native.estimate_observational_network_exposure.point.1",
        "estimate_observational_network_exposure_matches_the_independent_reference",
        4,
        || {
            let (result, evidence) = estimate_observational_network_exposure(
                &paired_network(),
                VariableId::from_raw(0),
                &ObservationalExposureSpec {
                    assignment: &[false, false, true, true],
                    clusters: &[0, 0, 1, 1],
                    exposure: &ExposureMapping::NeighborCount,
                    from: ExposureLevel { own: 0., neighbors: 0. },
                    to: ExposureLevel { own: 1., neighbors: 1. },
                    propensity_from: &[0.5; 4],
                    propensity_to: &[0.5; 4],
                    propensity_provenance: ExposurePropensityProvenance::Known,
                },
            )
            .unwrap();
            let passed = evidence.id == "raw_native.estimate_observational_network_exposure"
                && close(result.horvitz_thompson, 6.)
                && close(result.hajek, 6.)
                && close(
                    result.cluster_robust_variance,
                    2. * (20_f64.powi(2) + 20_f64.powi(2)) / 16.,
                )
                && (result.from_exposed_units, result.to_exposed_units) == (2, 2)
                && (result.from_exposed_clusters, result.to_exposed_clusters) == (1, 1);
            (
                vec![
                    result.horvitz_thompson,
                    result.hajek,
                    result.cluster_robust_variance,
                    result.from_exposed_units as f64,
                    result.to_exposed_units as f64,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2045 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_saturation_interference raw_native.estimate_saturation_interference.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_saturation_interference_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_saturation_interference_matches_the_independent_reference() {
    score(
        "raw_native.estimate_saturation_interference",
        "raw_native.estimate_saturation_interference.point.1",
        "estimate_saturation_interference_matches_the_independent_reference",
        12,
        || {
            let assignment =
                [false, false, false, true, false, false, true, true, false, true, true, true];
            let outcomes = [1., 1., 1., 3., 2.5, 2.5, 6.5, 6.5, 4., 10., 10., 10.];
            let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
            let edges = (0..12)
                .flat_map(|from| {
                    let start = from / 3 * 3;
                    (start..start + 3)
                        .filter(move |&to| to != from)
                        .map(move |to| NetworkEdge::new(from, to, 1.))
                })
                .collect::<Vec<_>>();
            let network = NetworkData::try_new(data, edges).unwrap();
            let design = AssignmentDesign::TwoStageSaturation {
                clusters: Arc::from([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
                low_probability: 0.2,
                high_probability: 0.8,
                high_clusters: 2,
                realized_saturation: Arc::from([
                    0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8,
                ]),
            };
            let ([direct, spillover, total], evidence) = estimate_saturation_interference(
                &design,
                &ExposureMapping::NeighborFraction,
                VariableId::from_raw(0),
                [0.5, 0., 1.],
                &network,
                &assignment,
            )
            .unwrap();
            let moderate = 0.5 * (0.8 * 2. * 0.2 * 0.8 + 0.2 * 2. * 0.8 * 0.2);
            let all_same = 0.5 * (0.8_f64.powi(3) + 0.2_f64.powi(3));
            let untreated_high = 0.5 * (0.8 * 0.2 * 0.2 + 0.2 * 0.8 * 0.8);
            let compared = [
                (direct, 4., (2. * 6.5 - 2. * 2.5) / (12. * moderate)),
                (spillover, 3., (4. / untreated_high - 3. / all_same) / 12.),
                (total, 9., (30. - 3.) / (12. * all_same)),
            ];
            let mut values = Vec::new();
            let passed = evidence.id == "raw_native.estimate_saturation_interference"
                && compared.iter().all(|(point, expected, ht)| {
                    values.push(point.estimate.contrast.hajek);
                    values.push(point.estimate.contrast.horvitz_thompson);
                    close(point.estimate.contrast.hajek, *expected)
                        && close(point.estimate.contrast.horvitz_thompson, *ht)
                });
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2046 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.randomized_survival_ipcw raw_native.randomized_survival_ipcw.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.randomized_survival_ipcw_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn randomized_survival_ipcw_matches_the_independent_reference() {
    score(
        "raw_native.randomized_survival_ipcw",
        "raw_native.randomized_survival_ipcw.point.1",
        "randomized_survival_ipcw_matches_the_independent_reference",
        6,
        || {
            let ((result, min_g), evidence) = randomized_survival_ipcw(
                &survival_rows(&[1, 0, 0, 0, 1, 0]),
                &known_censoring(),
                2.,
            )
            .unwrap();
            let passed = evidence.id == "raw_native.randomized_survival_ipcw"
                && result.control == [1., 0.5, 0.5]
                && result.treated == [1., 1., 0.5]
                && close(result.rmst_control.unwrap(), 1.5)
                && close(result.rmst_treated.unwrap(), 2.)
                && result.minimum_event_risk_set_by_arm == [Some(3), Some(2)]
                && close(min_g, 0.5);
            (
                vec![
                    result.control[0],
                    result.control[1],
                    result.control[2],
                    result.treated[0],
                    result.treated[1],
                    result.treated[2],
                    result.rmst_control.unwrap(),
                    result.rmst_treated.unwrap(),
                    min_g,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2047 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.randomized_cumulative_incidence_ipcw raw_native.randomized_cumulative_incidence_ipcw.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.randomized_cumulative_incidence_ipcw_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn randomized_cumulative_incidence_ipcw_matches_the_independent_reference() {
    score(
        "raw_native.randomized_cumulative_incidence_ipcw",
        "raw_native.randomized_cumulative_incidence_ipcw.point.1",
        "randomized_cumulative_incidence_ipcw_matches_the_independent_reference",
        6,
        || {
            let ((result, min_g), evidence) = randomized_cumulative_incidence_ipcw(
                &survival_rows(&[1, 2, 0, 2, 1, 0]),
                &known_censoring(),
                2.,
                1,
            )
            .unwrap();
            let passed = evidence.id == "raw_native.randomized_cumulative_incidence_ipcw"
                && result.control == [0., 0.5, 0.5]
                && result.treated[..2] == [0., 0.]
                && close(result.treated[2], 1. / 3.)
                && result.minimum_event_risk_set_by_arm == [Some(2), Some(2)]
                && close(min_g, 0.5);
            (
                vec![
                    result.control[0],
                    result.control[1],
                    result.control[2],
                    result.treated[0],
                    result.treated[1],
                    result.treated[2],
                    min_g,
                ],
                passed,
            )
        },
    );
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
#[doc = "antecedent-measurement-group 2048 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.evaluate_binary_policy_doubly_robust raw_native.evaluate_binary_policy_doubly_robust.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.evaluate_binary_policy_doubly_robust_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evaluate_binary_policy_doubly_robust_matches_the_independent_reference() {
    score(
        "raw_native.evaluate_binary_policy_doubly_robust",
        "raw_native.evaluate_binary_policy_doubly_robust.point.1",
        "evaluate_binary_policy_doubly_robust_matches_the_independent_reference",
        2,
        || {
            let (result, evidence) = evaluate_binary_policy_doubly_robust(
                &[7., 2.],
                &BinaryPolicyDesign {
                    assignment: &[true, false],
                    actions: &[true, true],
                    propensity: &[0.5, 0.25],
                    reference: &[false, false],
                    costs: &[1.],
                    reference_costs: &[0.],
                },
                &[3., 5.],
                &[6., 4.],
            )
            .unwrap();
            let passed = evidence.id == "raw_native.evaluate_binary_policy_doubly_robust"
                && close(result.policy_value, (7. + 3.) / 2.)
                && close(result.reference_value, (3. + 1.) / 2.)
                && close(result.incremental_value, 3.)
                && close(result.relative_value_gap, -3.)
                && close(result.incremental_standard_error, 1.);
            (
                vec![
                    result.policy_value,
                    result.reference_value,
                    result.incremental_value,
                    result.relative_value_gap,
                    result.incremental_standard_error,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2049 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.evaluate_longitudinal_regime_value raw_native.evaluate_longitudinal_regime_value.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.evaluate_longitudinal_regime_value_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evaluate_longitudinal_regime_value_matches_the_independent_reference() {
    score(
        "raw_native.evaluate_longitudinal_regime_value",
        "raw_native.evaluate_longitudinal_regime_value.point.1",
        "evaluate_longitudinal_regime_value_matches_the_independent_reference",
        4,
        || {
            let (result, evidence) = evaluate_longitudinal_regime_value(
                &[4., 100., 100., 6.],
                &SubjectHistories {
                    treatment: &[true, true, true, true, false, true, true, true],
                    treatment_probability: &[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25],
                    outcome_observed: &[true, false, true, true],
                    censoring_probability: &[1., 0.5, 1., 0.5, 1., 1., 1., 1.],
                    periods: 2,
                    minimum_probability: 0.01,
                },
                &[true; 8],
            )
            .unwrap();
            let passed = evidence.id == "raw_native.evaluate_longitudinal_regime_value"
                && close(result.value, (4. * 8. + 6. * 8.) / 4.)
                && close(result.effective_sample_size, 2.)
                && close(result.matched_observed_fraction, 0.5)
                && close(result.maximum_weight, 8.);
            (
                vec![
                    result.value,
                    result.effective_sample_size,
                    result.matched_observed_fraction,
                    result.maximum_weight,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2050 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.evaluate_sequential_gformula raw_native.evaluate_sequential_gformula.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.evaluate_sequential_gformula_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evaluate_sequential_gformula_matches_the_independent_reference() {
    score(
        "raw_native.evaluate_sequential_gformula",
        "raw_native.evaluate_sequential_gformula.point.1",
        "evaluate_sequential_gformula_matches_the_independent_reference",
        2,
        || {
            let (result, evidence) = evaluate_sequential_gformula(
                &[2., 4., 1., 9.],
                &[true, false, false, true],
                &[0.5, 0.4, 0.75, 0.8],
                &[1., 0.5, 0.9, 0.8],
                2,
                2,
                0.1,
            )
            .unwrap();
            let passed = evidence.id == "raw_native.evaluate_sequential_gformula"
                && close(result.value, ((2. + 4.) + (1. + 9.)) / 2.)
                && close(result.minimum_action_probability, 1. - 0.75)
                && close(result.minimum_censoring_probability, 0.5);
            (
                vec![
                    result.value,
                    result.minimum_action_probability,
                    result.minimum_censoring_probability,
                ],
                passed,
            )
        },
    );
}

#[allow(
    clippy::manual_midpoint,
    reason = "Keep the independent oracle in the algebraic form of the reference calculation."
)]
#[doc = "antecedent-measurement-group 2051 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.evaluate_sequential_doubly_robust raw_native.evaluate_sequential_doubly_robust.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.evaluate_sequential_doubly_robust_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn evaluate_sequential_doubly_robust_matches_the_independent_reference() {
    score(
        "raw_native.evaluate_sequential_doubly_robust",
        "raw_native.evaluate_sequential_doubly_robust.point.1",
        "evaluate_sequential_doubly_robust_matches_the_independent_reference",
        2,
        || {
            let (result, evidence) = evaluate_sequential_doubly_robust(
                &[10., 20.],
                &SubjectHistories {
                    treatment: &[true, true, true, false],
                    treatment_probability: &[0.5; 4],
                    outcome_observed: &[true; 2],
                    censoring_probability: &[1., 0.5, 1., 1.],
                    periods: 2,
                    minimum_probability: 0.01,
                },
                &SequentialDrInputs {
                    actions: &[true; 4],
                    observation_history: &[true; 4],
                    q_predictions: &[2., 4., 1., 3.],
                },
            )
            .unwrap();
            let passed = evidence.id == "raw_native.evaluate_sequential_doubly_robust"
                && close(result.value, (54. + 5.) / 2.)
                && close(result.minimum_action_probability, 0.5)
                && close(result.minimum_censoring_probability, 0.5);
            (
                vec![
                    result.value,
                    result.minimum_action_probability,
                    result.minimum_censoring_probability,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2052 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_switchback_effect raw_native.estimate_switchback_effect.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_switchback_effect_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_switchback_effect_matches_the_independent_reference() {
    score(
        "raw_native.estimate_switchback_effect",
        "raw_native.estimate_switchback_effect.point.1",
        "estimate_switchback_effect_matches_the_independent_reference",
        4,
        || {
            let (result, evidence) = estimate_switchback_effect(
                &[3., 1., 5., 1.],
                &[true, false, true, false],
                &[0.5; 4],
                &["a", "a", "b", "b"],
            )
            .unwrap();
            let passed = evidence.id == "raw_native.estimate_switchback_effect"
                && close(result.effect, 3.)
                && close(
                    result.standard_error,
                    (2. * (2_f64.powi(2) + 2_f64.powi(2)) / 16.).sqrt(),
                )
                && close(result.minimum_probability, 0.5)
                && result.sequences == 2;
            (
                vec![
                    result.effect,
                    result.standard_error,
                    result.minimum_probability,
                    result.sequences as f64,
                ],
                passed,
            )
        },
    );
}

#[doc = "antecedent-measurement-group 2053 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_cuped_effect raw_native.estimate_cuped_effect.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_cuped_effect_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_cuped_effect_matches_the_independent_reference() {
    score(
        "raw_native.estimate_cuped_effect",
        "raw_native.estimate_cuped_effect.point.1",
        "estimate_cuped_effect_matches_the_independent_reference",
        4,
        || {
            let (result, evidence) = estimate_cuped_effect(
                &[1., 3., 5., 7.],
                &[0., 1., 0., 1.],
                &[false, false, true, true],
                &[0.5],
            )
            .unwrap();
            let passed = evidence.id == "raw_native.estimate_cuped_effect"
                && close(result.effect, 4.)
                && close(result.beta, 2.)
                && close(result.standard_error, (4. * 8_f64.powi(2) / 12.).sqrt());
            (vec![result.effect, result.beta, result.standard_error], passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2054 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.estimate_ancova_effect raw_native.estimate_ancova_effect.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.estimate_ancova_effect_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn estimate_ancova_effect_matches_the_independent_reference() {
    score(
        "raw_native.estimate_ancova_effect",
        "raw_native.estimate_ancova_effect.point.1",
        "estimate_ancova_effect_matches_the_independent_reference",
        8,
        || {
            let (result, evidence) = estimate_ancova_effect(
                &[2., -1., 6., 4., 9., 8., 6., 11.],
                &[false, false, false, false, true, true, true, true],
                &[&[-1., -1., 1., 1., -1., -1., 1., 1.]],
            )
            .unwrap();
            let fitted = [1.625, 1.625, 3.875, 3.875, 7.375, 7.375, 9.625, 9.625];
            let residual_sum = [2_f64, -1., 6., 4., 9., 8., 6., 11.]
                .iter()
                .zip(fitted)
                .map(|(y, pred)| (y - pred).powi(2))
                .sum::<f64>();
            let passed = evidence.id == "raw_native.estimate_ancova_effect"
                && close(result.effect, 5.75)
                && close(result.covariate_coefficients[0], 1.125)
                && (result.treated, result.control) == (4, 4)
                && close(result.hc0_variance, residual_sum / 16.);
            (vec![result.effect, result.covariate_coefficients[0], result.hc0_variance], passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2055 once"]
#[doc = "antecedent-measurement-assay capability:raw_native.exact_randomization_test raw_native.exact_randomization_test.point.1 cov.raw_native_point.not_applicable.frequentist.none.l95.exact_randomization_test_matches_the_independent_reference.v2_validation_not_applicable.independent_reference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn exact_randomization_test_matches_the_independent_reference() {
    score(
        "raw_native.exact_randomization_test",
        "raw_native.exact_randomization_test.point.1",
        "exact_randomization_test_matches_the_independent_reference",
        2,
        || {
            let (result, evidence) =
                exact_randomization_test(&[2., 3.], &[true, false], &[0.25, 0.5]).unwrap();
            let (extreme, extreme_evidence) =
                exact_randomization_test(&[2., 3.], &[true, true], &[0.25, 0.5]).unwrap();
            let passed = evidence.id == "raw_native.exact_randomization_test"
                && extreme_evidence.id == evidence.id
                && close(result.observed, 1.)
                && close(result.p_value, 1.)
                && result.allocations == 4
                && close(extreme.observed, 7.)
                && close(extreme.p_value, 0.125);
            (vec![result.observed, result.p_value, extreme.observed, extreme.p_value], passed)
        },
    );
}
