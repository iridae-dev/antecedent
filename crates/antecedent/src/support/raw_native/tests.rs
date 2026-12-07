//! Closed-form reference calculations for the dated raw native products.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

#![cfg(feature = "development")]

use std::sync::Arc;

use antecedent_core::ExposurePropensityProvenance;
use antecedent_data::{NetworkEdge, TabularData};

use super::*;

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} != {expected}");
}

fn publication(evidence: &RawNativeEvidence, expected_id: &str) {
    assert_eq!(evidence.id, expected_id);
    assert_eq!(evidence.interval, "no_interval_reported");
}

#[test]
fn difference_in_differences_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.difference_in_differences");
    let (point, evidence) = difference_in_differences(
        [2., 6., 5., 7., 11., 10., 17., 19.].into_iter(),
        &[false, false, false, false, true, true, true, true],
        &[false, false, true, true, true, false, true, true],
    )
    .unwrap();
    // Treated means 10 and 47/3, control means 4 and 6.
    close(point, (47. / 3. - 10.) - (6. - 4.));
    publication(&evidence, "raw_native.difference_in_differences");
}

#[test]
fn group_time_att_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.group_time_att");
    let subjects =
        ["a", "a", "a", "b", "b", "b", "c", "c", "c", "d", "d", "d", "e", "e", "e", "f", "f", "f"];
    let (points, evidence) = group_time_att(
        &[4., 8., 11., 6., 8., 15., 3., 5., 12., 4., 6., 11., 10., 11., 14., 7., 10., 14.],
        &subjects,
        &[1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
        &[2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0],
        &subjects,
    )
    .unwrap();
    // Period 1 is the early baseline and period 2 is the late baseline.
    assert_eq!(
        points.iter().map(|p| (p.cohort, p.period, p.effect)).collect::<Vec<_>>(),
        [(2, 2, 3. - 2.), (2, 3, 8. - 5.5), (3, 3, 6. - 3.5)],
    );
    for (point, score_sum_squares) in points.iter().zip([1., 1.625, 0.625]) {
        assert_eq!((point.treated_subjects, point.comparison_subjects, point.clusters), (2, 2, 4));
        close(point.standard_error, (4_f64 / 3. * score_sum_squares).sqrt());
    }
    publication(&evidence, "raw_native.group_time_att");
}

fn paired_network() -> NetworkData {
    let data = TabularData::from_f64_columns([("y", [2., 2., 8., 8.].as_slice())]).unwrap();
    let edges = [(0, 1), (1, 0), (2, 3), (3, 2)].map(|(from, to)| NetworkEdge::new(from, to, 1.));
    NetworkData::try_new(data, edges.to_vec()).unwrap()
}

#[test]
fn estimate_network_interference_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_network_interference");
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
    // Each of the two paired states has probability 1/4 under independent fair coins.
    close(result.contrast.horvitz_thompson, (2. * 8. - 2. * 2.) / (4. * 0.25));
    close(result.contrast.hajek, 8. - 2.);
    close(result.minimum_exposure_probability, 0.25);
    assert_eq!(result.from_probability_method, antecedent_stats::ExposureProbabilityMethod::Exact);
    assert_eq!(result.to_probability_method, antecedent_stats::ExposureProbabilityMethod::Exact);
    publication(&evidence, "raw_native.estimate_network_interference");
}

#[test]
fn estimate_observational_network_exposure_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_observational_network_exposure");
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
    // Cluster HT totals are -8 and 32 for four rows. Centering by two rows per cluster
    // gives -20 and 20. The finite-cluster correction is 2/(2-1).
    close(result.horvitz_thompson, 6.);
    close(result.hajek, 6.);
    close(result.cluster_robust_variance, 2. * (20_f64.powi(2) + 20_f64.powi(2)) / 16.);
    assert_eq!((result.from_exposed_units, result.to_exposed_units), (2, 2));
    assert_eq!((result.from_exposed_clusters, result.to_exposed_clusters), (1, 1));
    publication(&evidence, "raw_native.estimate_observational_network_exposure");
}

#[test]
fn estimate_saturation_interference_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_saturation_interference");
    let assignment = [false, false, false, true, false, false, true, true, false, true, true, true];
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
    // The observed response is y(a,e)=1+2a+3e+4ae at every requested exposure.
    // The two-stage mixing probability is 1/2 for each saturation.
    let moderate = 0.5 * (0.8 * 2. * 0.2 * 0.8 + 0.2 * 2. * 0.8 * 0.2);
    let all_same = 0.5 * (0.8_f64.powi(3) + 0.2_f64.powi(3));
    let untreated_high = 0.5 * (0.8 * 0.2 * 0.2 + 0.2 * 0.8 * 0.8);
    for (point, expected, ht) in [
        (direct, 4., (2. * 6.5 - 2. * 2.5) / (12. * moderate)),
        (spillover, 3., (4. / untreated_high - 3. / all_same) / 12.),
        (total, 9., (30. - 3.) / (12. * all_same)),
    ] {
        close(point.estimate.contrast.hajek, expected);
        close(point.estimate.contrast.horvitz_thompson, ht);
    }
    publication(&evidence, "raw_native.estimate_saturation_interference");
}

fn known_censoring() -> KnownCensoring<'static> {
    KnownCensoring {
        times: &[0., 1., 2.],
        survival: &[1., 0.5, 0.5, 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        minimum_probability: 0.1,
    }
}

fn survival_rows(event_code: &[i64]) -> SurvivalRows<'_> {
    SurvivalRows {
        duration: &[1., 2., 2., 1., 2., 2.],
        event_code,
        treated: &[false, false, false, true, true, true],
        delayed_entry: None,
    }
}

#[test]
fn randomized_survival_ipcw_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.randomized_survival_ipcw");
    let ((result, min_g), evidence) =
        randomized_survival_ipcw(&survival_rows(&[1, 0, 0, 0, 1, 0]), &known_censoring(), 2.)
            .unwrap();
    // Weighted control risk at time 1 is 2+1+1. Treated risk at time 2 is 2.
    assert_eq!(result.control, [1., 0.5, 0.5]);
    assert_eq!(result.treated, [1., 1., 0.5]);
    close(result.rmst_control.unwrap(), 1.5);
    close(result.rmst_treated.unwrap(), 2.);
    assert_eq!(result.minimum_event_risk_set_by_arm, [Some(3), Some(2)]);
    close(min_g, 0.5);
    publication(&evidence, "raw_native.randomized_survival_ipcw");
}

#[test]
fn randomized_cumulative_incidence_ipcw_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.randomized_cumulative_incidence_ipcw");
    let ((result, min_g), evidence) = randomized_cumulative_incidence_ipcw(
        &survival_rows(&[1, 2, 0, 2, 1, 0]),
        &known_censoring(),
        2.,
        1,
    )
    .unwrap();
    // Control target mass is 2/4 at time 1. The treated competing event leaves
    // survivor mass 2/3 before a target hazard of 1/2 at time 2.
    assert_eq!(result.control, [0., 0.5, 0.5]);
    assert_eq!(&result.treated[..2], [0., 0.]);
    close(result.treated[2], 1. / 3.);
    assert_eq!(result.minimum_event_risk_set_by_arm, [Some(2), Some(2)]);
    close(min_g, 0.5);
    publication(&evidence, "raw_native.randomized_cumulative_incidence_ipcw");
}

#[test]
fn evaluate_binary_policy_doubly_robust_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.evaluate_binary_policy_doubly_robust");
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
    // Policy scores are [6+2*(7-6)-1, 4-1], reference scores are [3, 5+(2-5)/.75].
    close(result.policy_value, f64::midpoint(7., 3.));
    close(result.reference_value, f64::midpoint(3., 1.));
    close(result.incremental_value, 3.);
    close(result.relative_value_gap, -3.);
    close(result.incremental_standard_error, 1.);
    publication(&evidence, "raw_native.evaluate_binary_policy_doubly_robust");
}

#[test]
fn evaluate_longitudinal_regime_value_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.evaluate_longitudinal_regime_value");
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
    // Only the first and fourth rows match and are observed. Both weigh 8.
    close(result.value, (4. * 8. + 6. * 8.) / 4.);
    close(result.effective_sample_size, 2.);
    close(result.matched_observed_fraction, 0.5);
    close(result.maximum_weight, 8.);
    publication(&evidence, "raw_native.evaluate_longitudinal_regime_value");
}

#[test]
fn evaluate_sequential_gformula_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.evaluate_sequential_gformula");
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
    close(result.value, ((2. + 4.) + (1. + 9.)) / 2.);
    close(result.minimum_action_probability, 1. - 0.75);
    close(result.minimum_censoring_probability, 0.5);
    publication(&evidence, "raw_native.evaluate_sequential_gformula");
}

#[test]
fn evaluate_sequential_doubly_robust_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.evaluate_sequential_doubly_robust");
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
    // First row: Q2* = 4 + (10-4)/.25 = 28, Q1* = 2 + (28-2)/.5 = 54.
    // Second row deviates at period 2: Q2* = 3, Q1* = 1 + (3-1)/.5 = 5.
    close(result.value, f64::midpoint(54., 5.));
    close(result.minimum_action_probability, 0.5);
    close(result.minimum_censoring_probability, 0.5);
    publication(&evidence, "raw_native.evaluate_sequential_doubly_robust");
}

#[test]
fn estimate_switchback_effect_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_switchback_effect");
    let (result, evidence) = estimate_switchback_effect(
        &[3., 1., 5., 1.],
        &[true, false, true, false],
        &[0.5; 4],
        &["a", "a", "b", "b"],
    )
    .unwrap();
    // Sequence sums are 4 and 8. The point divides their sum by the four periods.
    close(result.effect, 3.);
    close(result.standard_error, (2. * (2_f64.powi(2) + 2_f64.powi(2)) / 16.).sqrt());
    close(result.minimum_probability, 0.5);
    assert_eq!(result.sequences, 2);
    publication(&evidence, "raw_native.estimate_switchback_effect");
}

#[test]
fn estimate_cuped_effect_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_cuped_effect");
    let (result, evidence) = estimate_cuped_effect(
        &[1., 3., 5., 7.],
        &[0., 1., 0., 1.],
        &[false, false, true, true],
        &[0.5],
    )
    .unwrap();
    // Pooled slope is 2; the adjusted outcomes are [2, 2, 6, 6].
    // HT scores [-4, -4, 12, 12] have mean 4 and deviations of magnitude 8.
    close(result.effect, 4.);
    close(result.beta, 2.);
    close(result.standard_error, (4. * 8_f64.powi(2) / 12.).sqrt());
    publication(&evidence, "raw_native.estimate_cuped_effect");
}

#[test]
fn estimate_ancova_effect_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.estimate_ancova_effect");
    let (result, evidence) = estimate_ancova_effect(
        &[2., -1., 6., 4., 9., 8., 6., 11.],
        &[false, false, false, false, true, true, true, true],
        &[&[-1., -1., 1., 1., -1., -1., 1., 1.]],
    )
    .unwrap();
    // Assignment and centered x are orthogonal. Their coefficients are the arm
    // mean difference and half the difference of the x-group means.
    close(result.effect, 5.75);
    close(result.covariate_coefficients[0], 1.125);
    assert_eq!((result.treated, result.control), (4, 4));
    // HC0 for assignment is squared residuals divided by 16, because each
    // row has coefficient +1/4 or -1/4 in the arm mean difference.
    let fitted = [1.625, 1.625, 3.875, 3.875, 7.375, 7.375, 9.625, 9.625];
    let residual_sum = [2_f64, -1., 6., 4., 9., 8., 6., 11.]
        .iter()
        .zip(fitted)
        .map(|(y, pred)| (y - pred).powi(2))
        .sum::<f64>();
    close(result.hc0_variance, residual_sum / 16.);
    publication(&evidence, "raw_native.estimate_ancova_effect");
}

#[test]
fn exact_randomization_test_matches_the_independent_reference() {
    crate::evidence_unit!("capability", "raw_native.exact_randomization_test");
    let (result, evidence) =
        exact_randomization_test(&[2., 3.], &[true, false], &[0.25, 0.5]).unwrap();
    // Allocation (T,C) gives 1. The other statistics are -13/3, 5/3, and 7,
    // hence all four are at least as extreme. Use (T,T) for the non-equal tail:
    // only (T,T) attains magnitude 7 and it has probability 1/8.
    close(result.observed, 1.);
    close(result.p_value, 1.);
    assert_eq!(result.allocations, 4);
    publication(&evidence, "raw_native.exact_randomization_test");
    let (extreme, _) = exact_randomization_test(&[2., 3.], &[true, true], &[0.25, 0.5]).unwrap();
    close(extreme.observed, 7.);
    close(extreme.p_value, 0.125);
}
