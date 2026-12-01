//! Known-truth scores for `estimate.*` products that publish and have no assay.
//!
//! Each test calls the public estimate route on a fixed design and compares the
//! declared product with a formula written here: a compact-export mean, the
//! responder-weighted difference of arm means, or a weighted normal equation.
//! One product per test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::compact_export::{
    CALIBRATION_STATUS, CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalSchemaBuilder, ExecutionContext, MeasurementSpec,
    RoleHint, SmallRoleSet, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::randomized_missing::responder_weighted_itt;
use antecedent_estimate::{
    AnalyticSeKind, EstimationWorkspace, LinearAdjustmentAte, SamplingWeights,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;

use common::calibration::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol
}

fn score(
    unit: &str,
    product: &'static str,
    test: &'static str,
    query: &str,
    label: &str,
    rows: u64,
    output: &[f64],
    matched: bool,
    criterion: &str,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled(label)
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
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
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&output.to_vec(), matched);
    tally.assert_exact_fixture(criterion);
}

fn export_quantity(id: &str, role: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: "1".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

#[doc = "antecedent-calibration-group 2178 once"]
#[doc = "antecedent-calibration-assay capability:estimate.compact_runtime_export compact_runtime_export.1 cov.compact_runtime_export.not_applicable.frequentist.none.l95.compact_export_keeps_the_source_mean_and_label.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compact_export_keeps_the_source_mean_and_label() {
    // Stored basis f(x) = 1 + 2x with V = diag(0.04, 0.01). At x = 3, phi = (1, 3),
    // so the mean is 7 and phi'V phi = 0.04 + 0.09 = 0.13. The calibration label stays
    // the source status; the export does not upgrade it.
    let export = CompactExport::build(ExportSpec {
        response: export_quantity("y", "outcome"),
        inputs: vec![ExportInput {
            quantity: export_quantity("x", "treatment"),
            support: InputSupport::Range { lo: 0.0, hi: 10.0 },
        }],
        terms: vec![TermSpec::Intercept, TermSpec::Linear { quantity: "x".into() }],
        coefficients: vec![1.0, 2.0],
        covariance: vec![0.04, 0.0, 0.0, 0.01],
        mask: vec![],
    })
    .expect("export");
    let at_three = export.evaluate(&ExportQuery::new().with_number("x", 3.0)).expect("query");
    let want_se = 0.13_f64.sqrt();
    let matched = close(at_three.point, 7.0, 1e-12)
        && close(at_three.model_based_se, want_se, 1e-12)
        && at_three.calibration == CALIBRATION_STATUS
        && export.body().scope.calibration == CALIBRATION_STATUS;
    score(
        "estimate.compact_runtime_export",
        "compact_runtime_export.1",
        "compact_export_keeps_the_source_mean_and_label",
        "CompactRuntimeExport",
        "hand_value",
        1,
        &[at_three.point, at_three.model_based_se],
        matched,
        "mean_and_source_calibration_label",
    );
}

fn complete_trial() -> (Vec<f64>, Vec<bool>, Vec<bool>) {
    (
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        vec![true; 8],
        vec![false, false, false, false, true, true, true, true],
    )
}

fn neyman(outcome: &[f64], treated: &[bool], arm: bool) -> (f64, f64) {
    let values: Vec<f64> = outcome
        .iter()
        .zip(treated)
        .filter(|(_, flag)| **flag == arm)
        .map(|(value, _)| *value)
        .collect();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>()
        / (values.len() as f64 - 1.0)
        / values.len() as f64;
    (mean, variance)
}

#[doc = "antecedent-calibration-group 2179 once"]
#[doc = "antecedent-calibration-assay capability:estimate.randomized_missing_outcomes estimate.randomized_missing_outcomes.point.1 cov.randomized_missing.not_applicable.frequentist.none.l95.responder_point_matches_the_arm_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_point_matches_the_arm_means() {
    // No missing outcomes and no covariates: the Hajek arm means are the sample
    // means and the contrast is their difference. Control mean 2.5, treated mean 6.5.
    let (outcome, observed, treated) = complete_trial();
    let fit = responder_weighted_itt(&outcome, &observed, &treated, &[], 0).expect("point");
    let (control, _) = neyman(&outcome, &treated, false);
    let (active, _) = neyman(&outcome, &treated, true);
    let matched = close(fit.arms[0].mean, control, 1e-12)
        && close(fit.arms[1].mean, active, 1e-12)
        && close(fit.effect, active - control, 1e-12)
        && fit.arms[0].assigned == 4
        && fit.arms[1].assigned == 4;
    score(
        "estimate.randomized_missing_outcomes",
        "estimate.randomized_missing_outcomes.point.1",
        "responder_point_matches_the_arm_means",
        "RandomizedMissing",
        "hand_value",
        8,
        &[fit.effect, fit.arms[0].mean, fit.arms[1].mean],
        matched,
        "within_1e-12_of_the_arm_means",
    );
}

#[doc = "antecedent-calibration-group 2180 once"]
#[doc = "antecedent-calibration-assay capability:estimate.randomized_missing_outcomes estimate.randomized_missing_outcomes.variance.2 cov.randomized_missing_variance.not_applicable.frequentist.none.l95.responder_variance_matches_the_neyman_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_variance_matches_the_neyman_sum() {
    // The same complete trial. Each arm's influence variance is the ordinary
    // sample variance of its four outcomes divided by four, and the contrast
    // variance is the sum. Both arms have sum of squared deviations 5, so each
    // mean-variance is 5/12 and the contrast variance is 5/6.
    let (outcome, observed, treated) = complete_trial();
    let fit = responder_weighted_itt(&outcome, &observed, &treated, &[], 0).expect("variance");
    let (_, control) = neyman(&outcome, &treated, false);
    let (_, active) = neyman(&outcome, &treated, true);
    let matched = close(fit.arms[0].variance, control, 1e-12)
        && close(fit.arms[1].variance, active, 1e-12)
        && close(fit.variance, control + active, 1e-12)
        && close(fit.variance, 5.0 / 6.0, 1e-12);
    score(
        "estimate.randomized_missing_outcomes",
        "estimate.randomized_missing_outcomes.variance.2",
        "responder_variance_matches_the_neyman_sum",
        "RandomizedMissingVariance",
        "hand_value",
        8,
        &[fit.variance, fit.variance.sqrt()],
        matched,
        "within_1e-12_of_the_neyman_sum",
    );
}

fn weighted_table() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    (
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![1.0, 2.0, 1.5, 2.5, 3.0, 4.5, 5.0, 7.0],
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0],
        vec![1.0, 1.0, 2.0, 2.0, 1.0, 3.0, 1.0, 2.0],
    )
}

fn solve(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    let width = rhs.len();
    for column in 0..width {
        let pivot = (column..width)
            .max_by(|&left, &right| {
                matrix[left][column].abs().total_cmp(&matrix[right][column].abs())
            })
            .expect("pivot");
        matrix.swap(column, pivot);
        rhs.swap(column, pivot);
        for row in column + 1..width {
            let factor = matrix[row][column] / matrix[column][column];
            for cursor in column..width {
                matrix[row][cursor] -= factor * matrix[column][cursor];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = vec![0.0; width];
    for row in (0..width).rev() {
        let tail: f64 = (row + 1..width).map(|column| matrix[row][column] * solution[column]).sum();
        solution[row] = (rhs[row] - tail) / matrix[row][row];
    }
    solution
}

fn inverse(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let width = matrix.len();
    let columns: Vec<Vec<f64>> = (0..width)
        .map(|column| {
            let mut basis = vec![0.0; width];
            basis[column] = 1.0;
            solve(matrix.to_vec(), basis)
        })
        .collect();
    (0..width).map(|row| (0..width).map(|column| columns[column][row]).collect()).collect()
}

/// Treatment coefficient of weighted `y ~ 1 + t + z` and its HC1 sampling sandwich.
fn weighted_oracle(
    treatment: &[f64],
    outcome: &[f64],
    covariate: &[f64],
    weights: &[f64],
) -> (f64, f64) {
    let count = weights.len() as f64;
    let total: f64 = weights.iter().sum();
    let normalized: Vec<f64> = weights.iter().map(|weight| weight * count / total).collect();
    let design: Vec<Vec<f64>> =
        (0..weights.len()).map(|row| vec![1.0, treatment[row], covariate[row]]).collect();
    let mut gram = vec![vec![0.0; 3]; 3];
    let mut moment = vec![0.0; 3];
    for ((row, &response), &weight) in design.iter().zip(outcome).zip(&normalized) {
        for left in 0..3 {
            moment[left] += weight * row[left] * response;
            for right in 0..3 {
                gram[left][right] += weight * row[left] * row[right];
            }
        }
    }
    let beta = solve(gram.clone(), moment);
    let bread = inverse(&gram);
    let mut meat = vec![vec![0.0; 3]; 3];
    for ((row, &response), &weight) in design.iter().zip(outcome).zip(&normalized) {
        let residual = response - (0..3).map(|column| row[column] * beta[column]).sum::<f64>();
        for left in 0..3 {
            for right in 0..3 {
                let score_left = weight * row[left] * residual;
                let score_right = weight * row[right] * residual;
                meat[left][right] += score_left * score_right;
            }
        }
    }
    let factor = count / (count - 3.0);
    let variance: f64 = (0..3)
        .map(|left| {
            (0..3).map(|right| bread[1][left] * meat[left][right] * bread[right][1]).sum::<f64>()
        })
        .sum::<f64>()
        * factor;
    (beta[1], variance.sqrt())
}

fn weighted_fit() -> antecedent_estimate::EffectEstimate {
    let (treatment, outcome, covariate, weights) = weighted_table();
    let n = treatment.len();
    let mut builder = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("z", RoleHint::Context),
    ] {
        builder
            .add_variable(
                name,
                ValueType::Continuous,
                SmallRoleSet::from_hint(hint),
                None,
                None,
                MeasurementSpec::default(),
            )
            .expect("schema");
    }
    let columns = [
        (VariableId::from_raw(0), treatment.as_slice()),
        (VariableId::from_raw(1), outcome.as_slice()),
        (VariableId::from_raw(2), covariate.as_slice()),
    ]
    .into_iter()
    .map(|(id, values)| {
        OwnedColumn::Float64(
            Float64Column::new(id, Arc::<[f64]>::from(values), ValidityBitmap::all_valid(n))
                .expect("column"),
        )
    })
    .collect();
    let storage =
        OwnedColumnarStorage::try_new(builder.build().expect("schema"), columns, None, None)
            .expect("storage");
    let estimand = IdentifiedEstimand::backdoor(
        "backdoor.adjustment",
        Arc::from([VariableId::from_raw(2)]),
        ExprId::from_raw(0),
    );
    let estimator = LinearAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_se_kind(AnalyticSeKind::Hc1)
        .with_sampling_weights(SamplingWeights::new(weights).expect("weights"));
    let prepared = estimator
        .prepare(
            &TabularData::new(storage),
            &estimand,
            &AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)),
        )
        .expect("prepare");
    estimator
        .fit(
            &prepared,
            &mut EstimationWorkspace::default(),
            &ExecutionContext::for_tests(3),
            AssumptionSet::new(),
        )
        .expect("fit")
}

#[doc = "antecedent-calibration-group 2181 once"]
#[doc = "antecedent-calibration-assay capability:estimate.sampling_weights estimate.sampling_weights.point.1 cov.sampling_weights.not_applicable.frequentist.none.l95.weighted_point_matches_the_normal_equations.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_point_matches_the_normal_equations() {
    let (treatment, outcome, covariate, weights) = weighted_table();
    let (coefficient, _) = weighted_oracle(&treatment, &outcome, &covariate, &weights);
    let fit = weighted_fit();
    let matched = close(fit.ate, coefficient, 1e-8);
    score(
        "estimate.sampling_weights",
        "estimate.sampling_weights.point.1",
        "weighted_point_matches_the_normal_equations",
        "SamplingWeights",
        "hand_value",
        treatment.len() as u64,
        &[fit.ate],
        matched,
        "within_1e-8_of_the_weighted_normal_equations",
    );
}

#[doc = "antecedent-calibration-group 2182 once"]
#[doc = "antecedent-calibration-assay capability:estimate.sampling_weights estimate.sampling_weights.se.2 cov.sampling_weight_sandwich.not_applicable.frequentist.none.l95.weighted_se_matches_the_sampling_sandwich.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_se_matches_the_sampling_sandwich() {
    let (treatment, outcome, covariate, weights) = weighted_table();
    let (_, standard_error) = weighted_oracle(&treatment, &outcome, &covariate, &weights);
    let fit = weighted_fit();
    let reported = fit.se_analytic();
    let matched = close(reported, standard_error, 1e-8);
    score(
        "estimate.sampling_weights",
        "estimate.sampling_weights.se.2",
        "weighted_se_matches_the_sampling_sandwich",
        "SamplingWeightSandwich",
        "hand_value",
        treatment.len() as u64,
        &[reported],
        matched,
        "within_1e-8_of_the_hc1_sampling_sandwich",
    );
}
