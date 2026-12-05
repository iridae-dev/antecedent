//! The smoothed dose-response transport score against a 50-digit reference.
//!
//! `oracle_data/smoothed_dose_reference.py` (frozen in the JSON beside it) fits, for a recorded
//! fold assignment, the logistic source-membership model on the rows of the other folds and the
//! least-squares outcome curve on their source rows, in multiprecision arithmetic; integrates the
//! fitted curve against the Epanechnikov kernel over each target row's window by adaptive
//! quadrature cut at the basis knots; and forms the plug-in mean, the odds-weighted kernel
//! residual augmentation, their sum and the plug-in difference at half the bandwidth. The product
//! cross-fits the same nuisances through its learner interface and integrates with composite
//! Gauss-Legendre rules, so this checks the fold plumbing (each row predicted by the model that
//! excludes its fold), the knot-split quadrature, the score assembly and the odds weights, under
//! hinge knots inside the window, odds weights above ten, and an outcome offset of 1e6.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{PreparedSmoothedDose, StudyBuilder};
use antecedent_core::{ExecutionContext, SmoothedDoseTransportQuery, SmoothingKernel, VariableId};
use antecedent_estimate::{DoseBasis, SmoothedDoseInput, SmoothedDoseOptions, TrialSampling};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn input(case: &Value) -> SmoothedDoseInput {
    SmoothedDoseInput {
        features: vec![0],
        covariates: vec![floats(&case["covariate"])],
        outcome: floats(&case["outcome"]),
        dose: floats(&case["dose"]),
        dose_density: floats(&case["density"]),
        source: case["source"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect(),
        sampling: TrialSampling::NestedCohort,
        sampling_weights: None,
        cluster: None,
        serial_lag: None,
    }
}

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol * expected.abs().max(1.0),
        "{what}: {actual} vs {expected}"
    );
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn cross_fitted_smoothed_score_matches_the_multiprecision_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_response");
    let reference: Value =
        serde_json::from_str(include_str!("oracle_data/smoothed_dose_reference.json")).unwrap();
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, vec![VariableId::from_raw(0)]).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let rows = input(case);
        let grid = floats(&case["grid"]);
        let query = SmoothedDoseTransportQuery {
            outcome: VariableId::from_raw(2),
            dose: VariableId::from_raw(1),
            source_population: Arc::from("trial"),
            target_population: Arc::from("target"),
            grid: Arc::from(grid.as_slice()),
            bandwidth: case["h"].as_f64().unwrap(),
            kernel: SmoothingKernel::Epanechnikov,
            dose_support: (0.0, 4.0),
            density_provenance: Arc::from("known"),
        };
        let options = SmoothedDoseOptions {
            folds: 3,
            basis: DoseBasis {
                degree: u8::try_from(case["degree"].as_u64().unwrap()).unwrap(),
                knots: floats(&case["knots"]),
                interactions: case["interactions"].as_bool().unwrap(),
            },
            min_membership_probability: case["min_membership"].as_f64().unwrap(),
            min_local_ess: 2.0,
            min_distinct_doses: 2,
            ..SmoothedDoseOptions::default()
        };
        let ctx = ExecutionContext::for_tests(7);
        let source = rows.source.clone();
        let prepared = StudyBuilder::smoothed_dose_transport(
            diagram.clone(),
            query,
            rows,
            options,
            Vec::new(),
            &ctx,
        )
        .unwrap();
        let result = prepared.estimate(&ctx).unwrap();
        assert_eq!(result.unit().unwrap().as_str(), "design_based.smoothed_dose_response");
        let estimate = result.estimate();
        // The recorded fold ids are the product's stratified assignment: pin them, and check the
        // definition they satisfy (every fold holds both roles in balanced numbers).
        let folds = &estimate.folds.assignment;
        let pinned: Vec<u16> = case["folds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u16::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(*folds, pinned, "{name}: fold assignment");
        for fold in 0..3u16 {
            for role in [true, false] {
                let count =
                    (0..folds.len()).filter(|&i| folds[i] == fold && source[i] == role).count();
                let total = source.iter().filter(|s| **s == role).count();
                assert!(count == total / 3 || count == total.div_ceil(3), "{name}: balance");
            }
        }
        for (point, want) in estimate.grid.iter().zip(case["points"].as_array().unwrap()) {
            let at = format!("{name} dose {}", point.dose);
            assert!(point.quadrature.exact, "{at}: polynomial curve integrates exactly");
            close(point.plug_in, want["plug_in"].as_f64().unwrap(), 1e-8, &format!("{at} plug_in"));
            close(
                point.augmentation,
                want["augmentation"].as_f64().unwrap(),
                1e-6,
                &format!("{at} augmentation"),
            );
            close(
                point.estimate,
                want["estimate"].as_f64().unwrap(),
                1e-8,
                &format!("{at} estimate"),
            );
            close(
                point.smoothing_bias.half_bandwidth_difference,
                want["half_bandwidth_difference"].as_f64().unwrap(),
                1e-6,
                &format!("{at} half-bandwidth difference"),
            );
        }
        close(
            estimate.overlap.max_odds_weight,
            case["max_odds"].as_f64().unwrap(),
            1e-6,
            &format!("{name} largest odds weight"),
        );
        close(
            estimate.overlap.probability_min,
            case["membership_min"].as_f64().unwrap(),
            1e-7,
            &format!("{name} membership minimum"),
        );
    }
}

fn declared_rows(case: &Value, weighted: bool) -> SmoothedDoseInput {
    let mut rows = input(case);
    rows.sampling_weights = weighted.then(|| floats(&case["weights"]));
    rows.cluster = case["groups"].as_array().map(|groups| {
        groups.iter().map(|value| u32::try_from(value.as_u64().unwrap()).unwrap()).collect()
    });
    rows.serial_lag = case["lag"].as_u64().map(|lag| u32::try_from(lag).unwrap());
    rows
}

fn prepare_reference(
    case: &Value,
    rows: SmoothedDoseInput,
    bootstrap: u32,
    ctx: &ExecutionContext,
) -> PreparedSmoothedDose {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let diagram = SelectionDiagram::try_new(graph, vec![VariableId::from_raw(0)]).unwrap();
    let (grid, bandwidth) = if bootstrap == 0 {
        (floats(&case["grid"]), case["h"].as_f64().unwrap())
    } else {
        // The wider window gives every resample substantial dose support.
        (vec![1.5, 2.5], 0.9)
    };
    let query = SmoothedDoseTransportQuery {
        outcome: VariableId::from_raw(2),
        dose: VariableId::from_raw(1),
        source_population: Arc::from("trial"),
        target_population: Arc::from("target"),
        grid: grid.into(),
        bandwidth,
        kernel: SmoothingKernel::Epanechnikov,
        dose_support: (0.0, 4.0),
        density_provenance: Arc::from("known"),
    };
    let options = SmoothedDoseOptions {
        folds: 3,
        basis: DoseBasis {
            degree: u8::try_from(case["degree"].as_u64().unwrap()).unwrap(),
            knots: floats(&case["knots"]),
            interactions: case["interactions"].as_bool().unwrap(),
        },
        min_membership_probability: case["min_membership"].as_f64().unwrap_or(0.02),
        min_local_ess: 2.0,
        min_distinct_doses: 2,
        bootstrap,
        coverage_level: 0.95,
        ..SmoothedDoseOptions::default()
    };
    StudyBuilder::smoothed_dose_transport(diagram, query, rows, options, Vec::new(), ctx).unwrap()
}

fn assert_declared_dose(case_name: &str, unit: &str, weighted: bool) {
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/smoothed_dose_declared_reference.json"
    ))
    .unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == case_name)
        .unwrap();
    let rows = declared_rows(case, weighted);
    let ctx = ExecutionContext::for_tests(7);
    let point = prepare_reference(case, rows.clone(), 0, &ctx).estimate(&ctx).unwrap();
    assert_eq!(point.unit().unwrap().as_str(), unit);
    let estimate = point.estimate();
    let folds: Vec<u64> = estimate.folds.assignment.iter().map(|&fold| u64::from(fold)).collect();
    let expected_folds: Vec<u64> =
        case["folds"].as_array().unwrap().iter().map(|fold| fold.as_u64().unwrap()).collect();
    assert_eq!(folds, expected_folds);
    let expected = case["points"].as_array().unwrap();
    assert_eq!(estimate.grid.len(), expected.len());
    for (point, expected) in estimate.grid.iter().zip(expected) {
        for (actual, field, tolerance) in [
            (point.dose, "dose", 1e-12),
            (point.plug_in, "plug_in", 1e-8),
            (point.augmentation, "augmentation", 1e-7),
            (point.estimate, "estimate", 1e-8),
            (point.influence_se_diagnostic, "se", 1e-7),
            (point.support.effective_sample_size, "kernel_ess", 1e-9),
        ] {
            close(actual, expected[field].as_f64().unwrap(), tolerance, field);
        }
    }

    // Replicate the fixture with distinct cluster labels so the grouped and serial
    // bootstrap retain ample units even when some are absent from a draw.
    let repeat = |values: &[f64]| values.repeat(6);
    let interval_rows = SmoothedDoseInput {
        source: rows.source.repeat(6),
        covariates: rows.covariates.iter().map(|values| repeat(values)).collect(),
        outcome: repeat(&rows.outcome),
        dose: repeat(&rows.dose),
        dose_density: repeat(&rows.dose_density),
        sampling_weights: rows.sampling_weights.as_deref().map(repeat),
        cluster: rows.cluster.as_ref().map(|groups| {
            let stride = groups.iter().max().unwrap() + 1;
            (0..6).flat_map(|copy| groups.iter().map(move |id| id + copy * stride)).collect()
        }),
        ..rows
    };
    let result = prepare_reference(case, interval_rows, 199, &ctx).interval(&ctx).unwrap();
    assert_eq!(result.unit().as_str(), unit);
    assert_eq!(result.replicates().len(), 199, "{:?}", result.uncertainty_reason());
    assert_eq!(result.intervals().len(), 2);
    for (grid, interval) in result.intervals().iter().enumerate() {
        let mut draws: Vec<f64> =
            result.replicates().iter().map(|(_, values)| values[grid]).collect();
        draws.sort_by(f64::total_cmp);
        let (lower, upper) = interval.expect("the declared bootstrap should produce an interval");
        // For 199 values, the type-7 quantile indices are 198*.025 = 4.95
        // and 198*.975 = 193.05, in zero-based order.
        close(lower, 0.05 * draws[4] + 0.95 * draws[5], 1e-12, "lower percentile");
        close(upper, 0.95 * draws[193] + 0.05 * draws[194], 1e-12, "upper percentile");
    }
}

#[test]
fn weighted_dose_publication_matches_the_independent_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_weighted");
    assert_declared_dose(
        "weights_only_extreme_weight",
        "design_based.smoothed_dose_weighted",
        true,
    );
}

#[test]
fn clustered_dose_publication_matches_the_independent_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_clustered");
    assert_declared_dose("clusters_unweighted", "design_based.smoothed_dose_clustered", false);
}

#[test]
fn clustered_weighted_dose_publication_matches_the_independent_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_clustered_weighted");
    assert_declared_dose(
        "clusters_weighted",
        "design_based.smoothed_dose_clustered_weighted",
        true,
    );
}

#[test]
fn serial_dose_publication_matches_the_independent_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_serial");
    assert_declared_dose("serial_lag_5_blocks", "design_based.smoothed_dose_serial", false);
}

#[test]
fn serial_weighted_dose_publication_matches_the_independent_reference() {
    antecedent::evidence_unit!("capability", "design_based.smoothed_dose_serial_weighted");
    assert_declared_dose("serial_lag_2_blocks", "design_based.smoothed_dose_serial_weighted", true);
}
