//! Known-truth scores for `estimate.*` products that publish and have no assay.
//!
//! Each test calls the public estimate route and compares the declared product
//! with truth written here. A fixed design is compared with a hand value: a
//! compact-export mean, the responder-weighted difference of arm means, a weighted
//! normal equation, regression covariances and their normal and chi-square tails,
//! or a batch covariance of influence values. A repeated-sampling design draws from
//! a known generating law and scores intervals by coverage of the generating value,
//! a standard error by the normal interval it implies, or a point by its distance
//! from the generating value. One product per test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::analysis::categorical_treatment::{
    CategoricalSpecWire, CategoricalTreatment, CategoricalTreatmentRequest, CovarianceKindWire,
    LevelScaleWire, MonotonicityDirectionWire,
};
use antecedent::analysis::compact_export::{
    CALIBRATION_STATUS, CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport, TermSpec,
};
use antecedent::analysis::latent_class_effects::{
    LatentClassConfigWire, LatentClassDataWire, LatentClassEffects, LatentClassRequestWire,
};
use antecedent::analysis::latent_soft_intervention::LatentSoftInterventionRequest;
use antecedent::analysis::nonlinear_mediation::{
    MediationConfigWire, MediationDataWire, MediationPremisesWire, NonlinearMediation,
    NonlinearMediationRequestWire,
};
use antecedent::analysis::posterior_boundaries::{TrajectoryRows, trajectory_survival_bootstrap};
use antecedent::analysis::vector_treatment::{
    AdjustmentColumnRequest, ContrastWire, TreatmentRequest, VectorTreatment,
    VectorTreatmentRequest,
};
use antecedent::discovery::BayesianDiscoverParams;
use antecedent::{
    BatchStudy, BayesianConfig, EstimatorId, GraphSelectionPerImputation, InferenceMode,
    RefuteSuite, Study, estimate_with_graph_selection_per_imputation,
};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, CausalRng, CausalSchemaBuilder, ExecutionContext,
    MeasurementSpec, RoleHint, SmallRoleSet, StreamDomain, ValueType, VariableId,
};
use antecedent_data::{
    Float64Column, ImputationSpec, OwnedColumn, OwnedColumnarStorage, TabularData, ValidityBitmap,
};
use antecedent_estimate::randomized_missing::responder_weighted_itt;
use antecedent_estimate::{
    AnalyticSeKind, DmlAte, EstimationWorkspace, LinearAdjustmentAte, SamplingWeights,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_kernels::standard_normal;

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, gaussian, map_replicates, n_sim,
    stream_seed, uniform,
};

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

// ---------------------------------------------------------------------------------------------
// Independent normal tail and Holm step-down for the hand-value diagnostics below.
// ---------------------------------------------------------------------------------------------

/// Complementary error function, Numerical Recipes `erfcc`: fractional error below 1.2e-7.
fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let polynomial = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let tail = t * polynomial.exp();
    if x >= 0.0 { tail } else { 2.0 - tail }
}

fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / std::f64::consts::SQRT_2)
}

fn two_sided_p(z: f64) -> f64 {
    erfc(z.abs() / std::f64::consts::SQRT_2)
}

fn relative(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol * want.abs()
}

/// Holm step-down, written out: sort ascending, scale the k-th smallest by m - k, carry the
/// running maximum and cap at one.
fn holm(raw: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by(|left, right| raw[*left].total_cmp(&raw[*right]));
    let mut adjusted = vec![0.0; raw.len()];
    let mut running = 0.0_f64;
    for (rank, index) in order.into_iter().enumerate() {
        running = running.max(((raw.len() - rank) as f64 * raw[index]).min(1.0));
        adjusted[index] = running;
    }
    adjusted
}

// ---------------------------------------------------------------------------------------------
// Joint vector treatment: covariance, standard errors, tests and Holm values.
// ---------------------------------------------------------------------------------------------

#[doc = "antecedent-calibration-group 2238 once"]
#[doc = "antecedent-calibration-assay capability:estimate.vector_treatment vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_inference_matches_the_hand_solved_ols.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn vector_inference_matches_the_hand_solved_ols() {
    // Six rows, y on (1, t1, t2). The hand-solved fit is b = (2.75, 0.75) with residual
    // variance 3.25 / 3, so the coefficient covariance is S [[9, -3], [-3, 9]] with
    // S = 3.25 / 36. The contrasts t1 - t2 and t1 + t2 have variances 24 S and 12 S. The
    // joint Wald statistic is b'V^-1 b = 85.5 / 6.5 on two degrees of freedom, whose
    // chi-square tail is exp(-W / 2). Every p-value is a normal tail computed here.
    let column = |values: [f64; 6]| values.to_vec();
    let treatment = |name: &str, values: [f64; 6]| TreatmentRequest {
        name: name.into(),
        values: column(values),
        adjustment_set: vec![],
        row_snapshot: "snap".into(),
    };
    let request = VectorTreatmentRequest {
        outcome: column([3.0, 2.0, 5.0, 1.0, 0.0, 4.0]),
        row_snapshot: "snap".into(),
        adjustment: vec![],
        treatments: vec![
            treatment("t1", [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
            treatment("t2", [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        ],
        covariance: "model_based".into(),
        contrasts: vec![
            ContrastWire {
                name: "diff".into(),
                weights: vec![("t1".into(), 1.0), ("t2".into(), -1.0)],
            },
            ContrastWire {
                name: "sum".into(),
                weights: vec![("t1".into(), 1.0), ("t2".into(), 1.0)],
            },
        ],
    };
    let result = VectorTreatment::evaluate_with(&request, &ExecutionContext::for_tests(0))
        .expect("vector treatment")
        .report()
        .result;
    let s = 3.25 / 36.0;
    let covariance = [9.0 * s, -3.0 * s, -3.0 * s, 9.0 * s];
    let coefficients = [2.75, 0.75];
    let contrasts = [(2.0, 24.0 * s), (3.5, 12.0 * s)];
    let contrast_p: Vec<f64> = contrasts
        .iter()
        .map(|(value, variance)| two_sided_p(value / f64::sqrt(*variance)))
        .collect();
    let contrast_holm = holm(&contrast_p);
    let wald = 85.5 / 6.5;
    let mut output = result.covariance.clone();
    let mut matched = result.covariance.len() == 4
        && result.coefficients.len() == 2
        && result.contrasts.len() == 2
        && result.covariance.iter().zip(covariance).all(|(got, want)| close(*got, want, 1e-9));
    for (coefficient, (value, variance)) in
        result.coefficients.iter().zip(coefficients.iter().zip([covariance[0], covariance[3]]))
    {
        let se = variance.sqrt();
        matched &= close(coefficient.estimate, *value, 1e-9)
            && close(coefficient.standard_error, se, 1e-9)
            && close(coefficient.z, value / se, 1e-8)
            && relative(coefficient.p_value, two_sided_p(value / se), 1e-6);
        output.extend([coefficient.standard_error, coefficient.z, coefficient.p_value]);
    }
    for (index, contrast) in result.contrasts.iter().enumerate() {
        let (value, variance) = contrasts[index];
        matched &= close(contrast.estimate, value, 1e-9)
            && close(contrast.standard_error, variance.sqrt(), 1e-9)
            && relative(contrast.p_value, contrast_p[index], 1e-6)
            && relative(contrast.p_holm, contrast_holm[index], 1e-6);
        output.extend([contrast.standard_error, contrast.p_value, contrast.p_holm]);
    }
    matched &= close(result.joint_wald.statistic, wald, 1e-9)
        && result.joint_wald.degrees_of_freedom == 2
        && relative(result.joint_wald.p_value, (-wald / 2.0).exp(), 1e-9);
    output.extend([result.joint_wald.statistic, result.joint_wald.p_value]);
    score(
        "estimate.vector_treatment",
        "vector_treatment_coefficients.1",
        "vector_inference_matches_the_hand_solved_ols",
        "VectorTreatmentInference",
        "hand_value",
        6,
        &output,
        matched,
        "covariance_and_wald_within_1e-9_p_values_within_1e-6_relative",
    );
}

// ---------------------------------------------------------------------------------------------
// Categorical treatment: level and pairwise tests, Holm values, omnibus and monotonicity.
// ---------------------------------------------------------------------------------------------

/// Groups a = [1, 3], b = [4, 6, 5], c = [9, 7, 11, 9], rows interleaved, no adjustment.
/// Group means 2, 5 and 9; the residual sum of squares 12 on six degrees of freedom gives
/// sigma^2 = 2, so the group-mean variances are 1, 2/3 and 1/2.
fn categorical_request(
    scale: LevelScaleWire,
    pairwise: Vec<(String, String)>,
    monotonicity: Option<MonotonicityDirectionWire>,
) -> CategoricalTreatmentRequest {
    let rows = [
        ("c", 9.0),
        ("a", 1.0),
        ("b", 4.0),
        ("c", 7.0),
        ("b", 6.0),
        ("a", 3.0),
        ("c", 11.0),
        ("b", 5.0),
        ("c", 9.0),
    ];
    CategoricalTreatmentRequest {
        outcome: rows.iter().map(|row| row.1).collect(),
        row_snapshot: "snap".into(),
        adjustment: Vec::<AdjustmentColumnRequest>::new(),
        levels: rows.iter().map(|row| row.0.to_string()).collect(),
        spec: CategoricalSpecWire {
            declared_levels: vec!["a".into(), "b".into(), "c".into()],
            scale,
            reference: "a".into(),
            min_level_rows: 2,
            pairwise,
            monotonicity,
            covariance: CovarianceKindWire::ModelBased,
        },
    }
}

#[doc = "antecedent-calibration-group 2239 once"]
#[doc = "antecedent-calibration-assay capability:estimate.categorical_treatment categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_tests_match_the_group_mean_algebra.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn categorical_tests_match_the_group_mean_algebra() {
    // b - a = 3 with variance 1 + 2/3 = 5/3, c - a = 7 with variance 1 + 1/2 = 3/2, and the
    // pair c - b = 4 with variance 2/3 + 1/2 = 7/6. The level covariance is [[5/3, 1], [1, 3/2]]
    // and its omnibus Wald statistic is 319/9 on two degrees of freedom (tail exp(-W / 2)).
    // Holm runs over the three declared contrasts.
    let request =
        categorical_request(LevelScaleWire::Unordered, vec![("b".into(), "c".into())], None);
    let result = CategoricalTreatment::evaluate(&request).expect("categorical").report().result;
    let truth = [(3.0, 5.0 / 3.0), (7.0, 1.5), (4.0, 7.0 / 6.0)];
    let raw: Vec<f64> =
        truth.iter().map(|(value, variance)| two_sided_p(value / f64::sqrt(*variance))).collect();
    let adjusted = holm(&raw);
    let reported: Vec<(f64, f64, f64, f64, f64)> = result
        .level_contrasts
        .iter()
        .map(|c| (c.estimate, c.standard_error, c.z, c.p_value, c.p_holm))
        .chain(
            result
                .pairwise
                .iter()
                .map(|c| (c.estimate, c.standard_error, c.z, c.p_value, c.p_holm)),
        )
        .collect();
    let mut matched = reported.len() == 3 && result.family_size == 3;
    let mut output = Vec::new();
    for (index, (estimate, se, z, p, p_holm)) in reported.iter().enumerate() {
        let (value, variance) = truth[index];
        matched &= close(*estimate, value, 1e-12)
            && close(*se, f64::sqrt(variance), 1e-12)
            && close(*z, value / f64::sqrt(variance), 1e-9)
            && relative(*p, raw[index], 1e-6)
            && relative(*p_holm, adjusted[index], 1e-6);
        output.extend([*estimate, *se, *z, *p, *p_holm]);
    }
    let wald = 319.0 / 9.0;
    matched &= close(result.omnibus.statistic, wald, 1e-12)
        && result.omnibus.degrees_of_freedom == 2
        && relative(result.omnibus.p_value, (-wald / 2.0).exp(), 1e-9);
    output.extend([result.omnibus.statistic, result.omnibus.p_value]);
    score(
        "estimate.categorical_treatment",
        "categorical_treatment_contrasts.1",
        "categorical_tests_match_the_group_mean_algebra",
        "CategoricalTreatmentInference",
        "hand_value",
        9,
        &output,
        matched,
        "contrast_tests_and_omnibus_within_1e-9_p_values_within_1e-6_relative",
    );
}

#[doc = "antecedent-calibration-group 2240 once"]
#[doc = "antecedent-calibration-assay capability:estimate.categorical_treatment categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_matches_the_adjacent_steps.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn categorical_monotonicity_matches_the_adjacent_steps() {
    // Ordered a < b < c under the non-increasing null. The adjacent steps are b - a = 3
    // (variance 5/3) and c - b = 4 (variance 7/6). The oriented statistic is the minimum of
    // -z over the steps, -4 / sqrt(7/6), and the union-intersection p-value is
    // min(1, 2 Phi(T)).
    let request = categorical_request(
        LevelScaleWire::Ordered,
        vec![],
        Some(MonotonicityDirectionWire::NonIncreasing),
    );
    let result = CategoricalTreatment::evaluate(&request).expect("categorical").report().result;
    let monotonicity = result.monotonicity.expect("the declared monotonicity test");
    let steps = [(3.0, 5.0 / 3.0), (4.0, 7.0 / 6.0)];
    let statistic = steps
        .iter()
        .map(|(value, variance)| -value / f64::sqrt(*variance))
        .fold(f64::INFINITY, f64::min);
    let p_value = (2.0 * normal_cdf(statistic)).min(1.0);
    let mut matched = monotonicity.direction == MonotonicityDirectionWire::NonIncreasing
        && monotonicity.conservative
        && monotonicity.steps.len() == 2;
    let mut output = Vec::new();
    for (step, (value, variance)) in monotonicity.steps.iter().zip(steps) {
        matched &= close(step.difference, value, 1e-12)
            && close(step.standard_error, f64::sqrt(variance), 1e-12)
            && close(step.z, value / f64::sqrt(variance), 1e-9);
        output.extend([step.difference, step.standard_error, step.z]);
    }
    matched &= close(monotonicity.statistic, statistic, 1e-9)
        && relative(monotonicity.p_value, p_value, 1e-6);
    output.extend([monotonicity.statistic, monotonicity.p_value]);
    score(
        "estimate.categorical_treatment",
        "categorical_treatment_contrasts.2",
        "categorical_monotonicity_matches_the_adjacent_steps",
        "CategoricalMonotonicity",
        "hand_value",
        9,
        &output,
        matched,
        "steps_and_statistic_within_1e-9_p_value_within_1e-6_relative",
    );
}

// ---------------------------------------------------------------------------------------------
// Repeated-sampling designs: interval coverage and point accuracy against a generating law.
// ---------------------------------------------------------------------------------------------

fn sampled_construction(
    query: &str,
    graph_class: &str,
    modality: &str,
    inference: &str,
    interval: &str,
    dependence: &str,
    unit: &str,
) -> Construction {
    Construction {
        query: query.into(),
        graph_class: graph_class.into(),
        structure: "fixed".into(),
        modality: modality.into(),
        inference: inference.into(),
        estimator: String::new(),
        interval_method: interval.into(),
        se_kind: String::new(),
        dependence: dependence.into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

fn sampled_scope(rows: usize, replicates: Option<u32>) -> ScopeFacts {
    ScopeFacts {
        row_count: rows as u64,
        replicates_ok: replicates,
        posterior_draws: None,
        unidentified_mass: 0.0,
    }
}

fn coverage_tallies(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    labels: &[&str],
    unit: &str,
    product: &'static str,
) -> Vec<CoverageTally> {
    labels
        .iter()
        .map(|label| {
            CoverageTally::for_record(RecordKey { test, dgp, interval }, LEVEL)
                .labelled(*label)
                .measures("capability", unit)
                .for_product(product)
        })
        .collect()
}

/// Score each replicate's intervals against fixed truths; a replicate without its intervals
/// is a miss.
fn score_coverage(
    tallies: &mut [CoverageTally],
    runs: Vec<Option<Vec<(f64, f64)>>>,
    truths: &[f64],
    construction: &Construction,
    scope: ScopeFacts,
) {
    for run in runs {
        match run {
            Some(intervals) if intervals.len() == truths.len() => {
                for ((tally, interval), truth) in tallies.iter_mut().zip(intervals).zip(truths) {
                    tally.bind_validation(construction, scope, "not_applicable");
                    tally.record(Some(interval), *truth);
                }
            }
            _ => tallies.iter_mut().for_each(CoverageTally::skip),
        }
    }
    for tally in tallies.iter() {
        tally.assert();
    }
}

/// Normal quantile of the two-sided 95% interval built from a reported standard error.
const Z_975: f64 = 1.959_963_984_540_054;

// Nonlinear mediation: the frozen randomized quadratic Gaussian-mediator SCM.
// X uniform on {-1, 0, 1, 2, 3} (E[X] = 1), A ~ Bernoulli(1/2), M = 0.5 A + 0.5 X + 0.8 Z,
// Y = 1 + 0.8 A + 0.6 M + 0.4 M^2 + 0.3 A M + 0.7 X + 0.5 E. The natural effects are
// NDE = 0.8 + 0.3 * 0.5 * E[X] = 0.95, NIE = (0.6 + 0.3) 0.5 + 0.4 (0.25 + 2 * 0.25 E[X]) = 0.75
// and TE = 1.70.
const MEDIATION_ROWS: usize = 500;
const MEDIATION_BOOTSTRAP: u32 = 300;
const MEDIATION_TRUTH: [f64; 3] = [0.95, 0.75, 1.70];
const MEDIATION_LABELS: [&str; 3] = ["natural_direct", "natural_indirect", "total"];

fn mediation_data(seed: u64) -> MediationDataWire {
    let mut draw = uniform(seed, 0x4d45_4449);
    let mut noise = gaussian(stream_seed(seed, 0x4d45_4e5a));
    let mut data = MediationDataWire {
        treatment: vec![],
        mediator: vec![],
        outcome: vec![],
        covariate_names: vec!["x".into()],
        covariates: vec![vec![]],
    };
    for _ in 0..MEDIATION_ROWS {
        let a = if draw() < 0.5 { 1.0 } else { 0.0 };
        let x = ((draw() * 5.0).floor().min(4.0)) - 1.0;
        let m = 0.5 * a + 0.5 * x + 0.8 * noise();
        let y = 1.0 + 0.8 * a + 0.6 * m + 0.4 * m * m + 0.3 * a * m + 0.7 * x + 0.5 * noise();
        data.treatment.push(a);
        data.mediator.push(m);
        data.outcome.push(y);
        data.covariates[0].push(x);
    }
    data
}

/// Point estimates, bootstrap standard errors and percentile intervals of one replicate.
fn mediation_replicate(seed: u64) -> Option<([f64; 3], [f64; 3], [(f64, f64); 3])> {
    let request = NonlinearMediationRequestWire {
        premises: MediationPremisesWire {
            unmeasured_treatment_outcome_confounding: false,
            unmeasured_treatment_mediator_confounding: false,
            unmeasured_mediator_outcome_confounding: false,
            treatment_induced_mediator_outcome_confounders: vec![],
            cross_world_independence: true,
        },
        config: MediationConfigWire {
            estimand: "natural_effects".into(),
            outcome_degree: 2,
            quadrature_nodes: 8,
            integration_tolerance: 1e-6,
            min_arm_count: 10,
            max_support_violation: 0.25,
            bootstrap_replicates: MEDIATION_BOOTSTRAP,
            seed: stream_seed(seed, 0x4d45_4253),
        },
        data: mediation_data(seed),
    };
    let fitted =
        NonlinearMediation::estimate_with(&request, &ExecutionContext::for_tests(seed)).ok()?;
    let estimate = fitted.result();
    Some((
        [estimate.natural_direct, estimate.natural_indirect, estimate.total],
        [estimate.natural_direct_se?, estimate.natural_indirect_se?, estimate.total_se?],
        [
            estimate.natural_direct_interval?,
            estimate.natural_indirect_interval?,
            estimate.total_interval?,
        ],
    ))
}

#[doc = "antecedent-calibration-group 2242 once"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.bootstrap_se.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.natural_direct"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.bootstrap_se.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.natural_indirect"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.bootstrap_se.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.total"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mediation_bootstrap_se_covers_the_natural_effects() {
    // The bootstrap standard error is scored through the normal interval it implies: an
    // accurate SE puts the closed-form effect inside point +- 1.96 SE at the nominal rate.
    let test = "mediation_bootstrap_se_covers_the_natural_effects";
    let unit = "estimate.nonlinear_mediation";
    let mut tallies = coverage_tallies(
        test,
        "randomized_quadratic_gaussian_mediator",
        "bootstrap_se",
        &MEDIATION_LABELS,
        unit,
        "nonlinear_mediation.1",
    );
    let runs = map_replicates(n_sim(), |replicate| {
        let (points, errors, _) = mediation_replicate(stream_seed(replicate, 0x3004))?;
        Some(
            points
                .iter()
                .zip(errors)
                .map(|(point, se)| (point - Z_975 * se, point + Z_975 * se))
                .collect::<Vec<_>>(),
        )
    });
    let construction = sampled_construction(
        "NonlinearMediation",
        "NotApplicable",
        "tabular",
        "Frequentist",
        "bootstrap_se",
        "iid",
        unit,
    );
    score_coverage(
        &mut tallies,
        runs,
        &MEDIATION_TRUTH,
        &construction,
        sampled_scope(MEDIATION_ROWS, Some(MEDIATION_BOOTSTRAP)),
    );
}

#[doc = "antecedent-calibration-group 2243 once"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.natural_direct"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.natural_indirect"]
#[doc = "antecedent-calibration-assay capability:estimate.nonlinear_mediation nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.total"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mediation_percentile_interval_covers_the_natural_effects() {
    let test = "mediation_percentile_interval_covers_the_natural_effects";
    let unit = "estimate.nonlinear_mediation";
    let mut tallies = coverage_tallies(
        test,
        "randomized_quadratic_gaussian_mediator",
        "percentile_bootstrap",
        &MEDIATION_LABELS,
        unit,
        "nonlinear_mediation.2",
    );
    let runs = map_replicates(n_sim(), |replicate| {
        let (_, _, intervals) = mediation_replicate(stream_seed(replicate, 0x3005))?;
        Some(intervals.to_vec())
    });
    let construction = sampled_construction(
        "NonlinearMediation",
        "NotApplicable",
        "tabular",
        "Frequentist",
        "percentile_bootstrap",
        "iid",
        unit,
    );
    score_coverage(
        &mut tallies,
        runs,
        &MEDIATION_TRUTH,
        &construction,
        sampled_scope(MEDIATION_ROWS, Some(MEDIATION_BOOTSTRAP)),
    );
}

// Latent classes: the frozen two-class design. Class P (weight 0.6) has mean A + 0.3 X and
// class Q (weight 0.4) has mean 20 - 2 A + 0.3 X, noise SD 0.5, A ~ Bernoulli(1/2) and X
// uniform on {-1, 0, 1}. Canonical order puts Q first: effects (-2, 1), weights (0.4, 0.6)
// and the mixture-average effect 0.4 (-2) + 0.6 (1) = -0.2.
const LATENT_ROWS: usize = 400;
const LATENT_BOOTSTRAP: u32 = 200;

fn latent_class_replicate(seed: u64) -> Option<Vec<(f64, f64)>> {
    let mut draw = uniform(seed, 0x4c43_4c53);
    let mut noise = gaussian(stream_seed(seed, 0x4c43_4e5a));
    let mut data = LatentClassDataWire {
        outcome: vec![],
        treatment: vec![],
        covariate_names: vec!["x".into()],
        covariates: vec![vec![]],
    };
    for _ in 0..LATENT_ROWS {
        let in_q = draw() < 0.4;
        let a = if draw() < 0.5 { 1.0 } else { 0.0 };
        let x = ((draw() * 3.0).floor().min(2.0)) - 1.0;
        let mean = if in_q { 20.0 - 2.0 * a + 0.3 * x } else { a + 0.3 * x };
        data.outcome.push(mean + 0.5 * noise());
        data.treatment.push(a);
        data.covariates[0].push(x);
    }
    let request = LatentClassRequestWire {
        config: LatentClassConfigWire {
            classes: 2,
            seed: stream_seed(seed, 0x4c43_4253),
            restarts: 10,
            max_iterations: 500,
            tolerance: 1e-10,
            min_class_weight: 0.05,
            min_separation: 0.7,
            variance_floor: 1e-8,
            bootstrap_replicates: LATENT_BOOTSTRAP,
            initial_labels: None,
            assume_conditional_randomization: true,
        },
        data,
    };
    let fitted = LatentClassEffects::fit_with(&request, &ExecutionContext::for_tests(seed)).ok()?;
    let meta = fitted.report().meta;
    let [first, second] = meta.classes.as_slice() else {
        return None;
    };
    let normal =
        |point: f64, se: Option<f64>| se.map(|se| (point - Z_975 * se, point + Z_975 * se));
    Some(vec![
        normal(first.effect, first.effect_se)?,
        normal(second.effect, second.effect_se)?,
        normal(first.weight, first.weight_se)?,
        normal(meta.mixture_average_effect, meta.mixture_average_se)?,
    ])
}

#[doc = "antecedent-calibration-group 2244 once"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.bootstrap_se.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.effect_first"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.bootstrap_se.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.effect_second"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.bootstrap_se.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.weight_first"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.bootstrap_se.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.mixture_average"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn latent_class_bootstrap_se_covers_the_class_truth() {
    // The aligned bootstrap standard errors are scored through point +- 1.96 SE against the
    // generating class effects, the first class weight and the mixture-average effect. The
    // second weight is one minus the first and has the same interval events.
    let test = "latent_class_bootstrap_se_covers_the_class_truth";
    let unit = "estimate.latent_class_effects";
    let mut tallies = coverage_tallies(
        test,
        "two_separated_gaussian_classes",
        "bootstrap_se",
        &["effect_first", "effect_second", "weight_first", "mixture_average"],
        unit,
        "latent_class_effects.1",
    );
    let runs =
        map_replicates(n_sim(), |replicate| latent_class_replicate(stream_seed(replicate, 0x3006)));
    let construction = sampled_construction(
        "LatentClassEffects",
        "NotApplicable",
        "tabular",
        "Frequentist",
        "bootstrap_se",
        "iid",
        unit,
    );
    score_coverage(
        &mut tallies,
        runs,
        &[-2.0, 1.0, 0.4, -0.2],
        &construction,
        sampled_scope(LATENT_ROWS, Some(LATENT_BOOTSTRAP)),
    );
}

// Trajectory survival: two periods, treatment randomized with probability 1/2 at each period
// independently of history, no censoring, and a period hazard of 0.20 under treatment and
// 0.35 without. Always-treat survives both periods with 0.8^2 = 0.64 and never-treat with
// 0.65^2 = 0.4225, so the survival difference is 0.2175. The unit-period restricted mean uses
// survival at each period start, 1 + S(1): 1.8 - 1.65 = 0.15.
const TRAJECTORY_SUBJECTS: usize = 800;
const TRAJECTORY_BOOTSTRAP: u32 = 499;

fn trajectory_replicate(seed: u64) -> Option<Vec<(f64, f64)>> {
    let mut draw = uniform(seed, 0x5452_414a);
    let mut treatment = Vec::with_capacity(2 * TRAJECTORY_SUBJECTS);
    let mut event = Vec::with_capacity(2 * TRAJECTORY_SUBJECTS);
    let mut at_risk = Vec::with_capacity(2 * TRAJECTORY_SUBJECTS);
    let hazard = |treated: bool| if treated { 0.20 } else { 0.35 };
    for _ in 0..TRAJECTORY_SUBJECTS {
        let first = draw() < 0.5;
        let first_event = draw() < hazard(first);
        let second = draw() < 0.5;
        let second_event = !first_event && draw() < hazard(second);
        treatment.extend([first, second]);
        event.extend([first_event, second_event]);
        at_risk.extend([true, !first_event]);
    }
    let probability = vec![0.5; 2 * TRAJECTORY_SUBJECTS];
    let censoring = vec![1.0; 2 * TRAJECTORY_SUBJECTS];
    let rows = TrajectoryRows {
        subjects: TRAJECTORY_SUBJECTS,
        periods: 2,
        treatment: &treatment,
        event: &event,
        at_risk: &at_risk,
        treatment_probability: &probability,
        censoring_weight: &censoring,
        minimum_probability: 0.2,
    };
    let intervals = trajectory_survival_bootstrap(
        &rows,
        &[true, true],
        &[false, false],
        TRAJECTORY_BOOTSTRAP,
        stream_seed(seed, 0x5452_4253),
        &ExecutionContext::for_tests(seed),
    )
    .ok()?;
    let [survival_low, survival_high] = intervals.survival_difference;
    let [mean_low, mean_high] = intervals.restricted_mean_difference;
    Some(vec![(survival_low, survival_high), (mean_low, mean_high)])
}

#[doc = "antecedent-calibration-group 2245 once"]
#[doc = "antecedent-calibration-assay capability:estimate.trajectory_survival estimate.trajectory_survival.subject_bootstrap cov.trajectory_survival.not_applicable.frequentist.percentile_bootstrap.l95.trajectory_bootstrap_covers_the_regime_contrasts.v2_validation_not_applicable.survival_difference"]
#[doc = "antecedent-calibration-assay capability:estimate.trajectory_survival estimate.trajectory_survival.subject_bootstrap cov.trajectory_survival.not_applicable.frequentist.percentile_bootstrap.l95.trajectory_bootstrap_covers_the_regime_contrasts.v2_validation_not_applicable.restricted_mean_difference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn trajectory_bootstrap_covers_the_regime_contrasts() {
    let test = "trajectory_bootstrap_covers_the_regime_contrasts";
    let unit = "estimate.trajectory_survival";
    let mut tallies = coverage_tallies(
        test,
        "sequentially_randomized_two_period_hazards",
        "percentile_bootstrap",
        &["survival_difference", "restricted_mean_difference"],
        unit,
        "estimate.trajectory_survival.subject_bootstrap",
    );
    let runs =
        map_replicates(n_sim(), |replicate| trajectory_replicate(stream_seed(replicate, 0x3007)));
    let construction = sampled_construction(
        "TrajectorySurvival",
        "NotApplicable",
        "temporal",
        "Frequentist",
        "percentile_bootstrap",
        "whole_unit",
        unit,
    );
    score_coverage(
        &mut tallies,
        runs,
        &[0.2175, 0.15],
        &construction,
        sampled_scope(TRAJECTORY_SUBJECTS, Some(TRAJECTORY_BOOTSTRAP)),
    );
}

// DML score table: z ~ N(0, 1), t1 and t2 logistic in z, y = 2 t1 + 0.5 t2 + 0.4 t1 z + z + e.
// The conditional effect of t1 is 2 + 0.4 z, so the uniform target is 2 and the target tilted
// by exp(0.4 z) has E[z] = 0.4 and effect 2.16.
const DML_ROWS: usize = 500;

fn dml_replicate(seed: u64) -> Option<[f64; 4]> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xD31);
    let (mut t1, mut t2, mut y, mut z) =
        (vec![0.0; DML_ROWS], vec![0.0; DML_ROWS], vec![0.0; DML_ROWS], vec![0.0; DML_ROWS]);
    for i in 0..DML_ROWS {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        t1[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp()));
        t2[i] = f64::from(rng.next_f64() < 1.0 / (1.0 + (-(0.1 - 0.6 * zi)).exp()));
        y[i] = 2.0 * t1[i] + 0.5 * t2[i] + 0.4 * t1[i] * zi + zi + 0.3 * standard_normal(&mut rng);
    }
    let data = TabularData::from_f64_columns([
        ("t1", t1.as_slice()),
        ("t2", t2.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .ok()?;
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
    }
    let ctx = ExecutionContext::for_tests(seed);
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(2));
    let prepared = BatchStudy::new(data.clone(), graph)
        .estimator_spec(DmlAte::new())
        .refute(RefuteSuite::None)
        .prepare(&[query], &ctx)
        .ok()?;
    let (results, _) = prepared.estimate_scored(&data, &ctx).ok()?;
    let table = results.first()?.estimate().as_effect()?.scores.table.as_ref()?;
    // The retargeted claim and its plug-in standard error, from the raw score columns:
    // theta = sum w phi / sum w, xi_r = sqrt(n / (n - 1)) (w_r / sum w) (phi_r - theta).
    let n = table.n_rows;
    let phi: Vec<f64> = (0..n).map(|i| table.scores[n + i] - table.scores[i]).collect();
    let claim = |weights: &[f64]| {
        let total: f64 = weights.iter().sum();
        let theta = phi.iter().zip(weights).map(|(f, w)| f * w).sum::<f64>() / total;
        let correction = n as f64 / (n as f64 - 1.0);
        let variance = phi
            .iter()
            .zip(weights)
            .map(|(f, w)| correction * (w / total * (f - theta)).powi(2))
            .sum::<f64>();
        (theta, variance.sqrt())
    };
    let tilt: Vec<f64> = table
        .row_index
        .iter()
        .map(|row| (0.4 * z[usize::try_from(row.get()).expect("row index")]).exp())
        .collect();
    let (uniform_point, uniform_se) = claim(&vec![1.0; n]);
    let (tilted_point, tilted_se) = claim(&tilt);
    Some([uniform_point, uniform_se, tilted_point, tilted_se])
}

#[doc = "antecedent-calibration-group 2246 once"]
#[doc = "antecedent-calibration-assay capability:estimate.dml_score_covariance estimate.dml_score_covariance.retarget.1 cov.dml_score_retarget.dag.frequentist.none.l95.dml_scores_recover_the_retargeted_effects.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dml_scores_recover_the_retargeted_effects() {
    // One success per dataset when the uniform and the tilted claim both lie within four of
    // their plug-in standard errors of the generating effects 2 and 2.16.
    let unit = "estimate.dml_score_covariance";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "dml_scores_recover_the_retargeted_effects",
            dgp: "tilted_confounded_binary_treatment",
            interval: "none",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("estimate.dml_score_covariance.retarget.1");
    let construction = sampled_construction(
        "DmlScoreRetarget",
        "Dag",
        "tabular",
        "Frequentist",
        "none",
        "iid",
        unit,
    );
    for run in map_replicates(n_sim(), |replicate| dml_replicate(stream_seed(replicate, 0x3008))) {
        let Some(output) = run else {
            tally.skip();
            continue;
        };
        let [uniform_point, uniform_se, tilted_point, tilted_se] = output;
        let success = (uniform_point - 2.0).abs() <= 4.0 * uniform_se
            && (tilted_point - 2.16).abs() <= 4.0 * tilted_se;
        tally.bind_validation(&construction, sampled_scope(DML_ROWS, None), "not_applicable");
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("uniform_and_tilted_claims_within_four_plug_in_standard_errors");
}

// Batch joint family: two binary treatments and two outcomes confounded by one z. The
// generating equations fix the effects of t1: 2 on y1 and -1 on y2.
fn batch_two_by_two(n: usize, seed: u64) -> Option<(TabularData, Dag)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xB5);
    let (mut t1, mut t2, mut y1, mut y2, mut z) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let zi = standard_normal(&mut rng);
        z[i] = zi;
        let p1 = 1.0 / (1.0 + (-(-0.2 + 0.8 * zi)).exp());
        let p2 = 1.0 / (1.0 + (-(0.1 - 0.6 * zi)).exp());
        t1[i] = f64::from(rng.next_f64() < p1);
        t2[i] = f64::from(rng.next_f64() < p2);
        y1[i] = 2.0 * t1[i] + 0.5 * t2[i] + zi + 0.3 * standard_normal(&mut rng);
        y2[i] = -t1[i] + 1.5 * t2[i] - 0.5 * zi + 0.3 * standard_normal(&mut rng);
    }
    let data = TabularData::from_f64_columns([
        ("t1", t1.as_slice()),
        ("t2", t2.as_slice()),
        ("y1", y1.as_slice()),
        ("y2", y2.as_slice()),
        ("z", z.as_slice()),
    ])
    .ok()?;
    let mut graph = Dag::with_variables(5);
    for (from, to) in [(4, 0), (4, 1), (4, 2), (4, 3), (0, 2), (0, 3), (1, 2), (1, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).ok()?;
    }
    Some((data, graph))
}

fn batch_family(n: usize, seed: u64) -> Option<antecedent::CompletedBatch> {
    let (data, graph) = batch_two_by_two(n, seed)?;
    let ctx = ExecutionContext::for_tests(seed);
    let queries = [
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(2)),
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(3)),
    ];
    BatchStudy::new(data, graph)
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .prepare_deferred(&queries, &ctx)
        .ok()?
        .execute_retained(&ctx)
        .ok()
}

const BATCH_ROWS: usize = 500;

#[doc = "antecedent-calibration-group 2247 once"]
#[doc = "antecedent-calibration-assay capability:estimate.batch_joint_family estimate.batch_joint_family.simultaneous_interval.1 cov.batch_joint_family.dag.frequentist.simultaneous_band.l95.batch_family_band_covers_both_effects.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn batch_family_band_covers_both_effects() {
    // Joint coverage holds exactly when the member with the least slack is covered, so that
    // member's interval and truth are scored.
    let unit = "estimate.batch_joint_family";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "batch_family_band_covers_both_effects",
            dgp: "two_treatments_two_outcomes_one_confounder",
            interval: "simultaneous_band",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("estimate.batch_joint_family.simultaneous_interval.1");
    let construction = sampled_construction(
        "BatchJointFamily",
        "Dag",
        "tabular",
        "Frequentist",
        "simultaneous_band",
        "iid",
        unit,
    );
    let runs = map_replicates(n_sim(), |replicate| {
        let completed = batch_family(BATCH_ROWS, stream_seed(replicate, 0x3009))?;
        let mut members = Vec::new();
        for (result, truth) in completed.results().iter().zip([2.0, -1.0]) {
            let effect = result.estimate().as_effect()?;
            if effect.family.publication.map(|publication| publication.0)
                != Some("estimate.batch_joint_family")
            {
                return None;
            }
            let (lower, upper, level) = effect.family.simultaneous_interval?;
            if (level - LEVEL).abs() > 1e-12 {
                return None;
            }
            members.push(((lower, upper), truth));
        }
        let slack =
            |((lower, upper), truth): &((f64, f64), f64)| (truth - lower).min(upper - truth);
        members.into_iter().min_by(|left, right| slack(left).total_cmp(&slack(right)))
    });
    for run in runs {
        match run {
            Some((interval, truth)) => {
                tally.bind_validation(
                    &construction,
                    sampled_scope(BATCH_ROWS, None),
                    "not_applicable",
                );
                tally.record(Some(interval), truth);
            }
            None => tally.skip(),
        }
    }
    tally.assert();
}

#[doc = "antecedent-calibration-group 2248 once"]
#[doc = "antecedent-calibration-assay capability:estimate.batch_joint_family estimate.batch_joint_family.joint_covariance.2 cov.batch_joint_family.not_applicable.frequentist.none.l95.batch_family_covariance_matches_the_influences.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn batch_family_covariance_matches_the_influences() {
    // The joint covariance is the centered Gram matrix of the members' influence values on the
    // common rows over n (n - 1). The raw two-sided p-values use the diagonal standard errors;
    // Benjamini-Hochberg of two takes min(2 p_min, p_max) for the smaller and p_max for the
    // larger, and Benjamini-Yekutieli multiplies by 1 + 1/2 and caps at one.
    let n = 160;
    let completed = batch_family(n, 73).expect("the batch completes");
    let effects: Vec<_> = completed
        .results()
        .iter()
        .map(|result| result.estimate().as_effect().expect("an effect"))
        .collect();
    let influences: Vec<&[f64]> = effects
        .iter()
        .map(|effect| effect.scores.influence.as_deref().expect("influence values"))
        .collect();
    let rows = n as f64;
    let means: Vec<f64> =
        influences.iter().map(|column| column.iter().sum::<f64>() / rows).collect();
    let covariance = |i: usize, j: usize| {
        influences[i]
            .iter()
            .zip(influences[j])
            .map(|(x, y)| (x - means[i]) * (y - means[j]))
            .sum::<f64>()
            / (rows * (rows - 1.0))
    };
    let raw: Vec<f64> =
        (0..2).map(|i| two_sided_p(effects[i].ate / covariance(i, i).sqrt())).collect();
    let low = usize::from(raw[1] < raw[0]);
    let bh = |i: usize| if i == low { (2.0 * raw[low]).min(raw[1 - low]) } else { raw[1 - low] };
    let mut matched = effects.len() == 2 && influences.iter().all(|column| column.len() == n);
    let mut output = Vec::new();
    for (i, effect) in effects.iter().enumerate() {
        let Some(reported) = effect.joint.covariance.as_ref() else {
            matched = false;
            continue;
        };
        matched &= reported.dim == 2;
        for j in 0..2 {
            matched &= close(reported.get(i, j), covariance(i, j), 1e-12);
            output.push(reported.get(i, j));
        }
        let Some((adjusted_bh, adjusted_by)) = effect.family.adjusted_p_values else {
            matched = false;
            continue;
        };
        matched &= relative(adjusted_bh, bh(i), 1e-6)
            && relative(adjusted_by, (1.5 * bh(i)).min(1.0), 1e-6);
        output.extend([adjusted_bh, adjusted_by]);
    }
    score(
        "estimate.batch_joint_family",
        "estimate.batch_joint_family.joint_covariance.2",
        "batch_family_covariance_matches_the_influences",
        "BatchJointFamily",
        "hand_value",
        n as u64,
        &output,
        matched,
        "covariance_within_1e-12_adjusted_p_values_within_1e-6_relative",
    );
}

// Latent soft intervention: x ~ N(0, 1); baseline a = 0.4 x + 0.45 e, b = -0.3 x + 0.45 e,
// y = a + b + 0.6 e. Under the recorded action a version shifts a by 3 with probability
// 1 / (1 + exp(-1.8 x)) and b by 3 otherwise. At x = 1 the action-minus-baseline mean of y
// is 3 under either version and that of a is 3 / (1 + exp(-1.8)).
const SOFT_ROWS: usize = 1_200;

fn soft_normal(rng: &mut CausalRng) -> f64 {
    let radial = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
    radial * (std::f64::consts::TAU * rng.next_f64()).cos()
}

fn soft_replicate(seed: u64) -> Option<[f64; 2]> {
    let mut rng = CausalRng::from_seed(seed);
    let baseline = (0..SOFT_ROWS)
        .map(|_| {
            let x = soft_normal(&mut rng);
            let a = 0.4 * x + 0.45 * soft_normal(&mut rng);
            let b = -0.3 * x + 0.45 * soft_normal(&mut rng);
            let y = a + b + 0.6 * soft_normal(&mut rng);
            vec![x, a, b, y]
        })
        .collect();
    let action = (0..SOFT_ROWS)
        .map(|_| {
            let x = soft_normal(&mut rng);
            let route_a = rng.next_f64() < 1.0 / (1.0 + (-1.8 * x).exp());
            let a = 0.4 * x + 0.45 * soft_normal(&mut rng) + if route_a { 3.0 } else { 0.0 };
            let b = -0.3 * x + 0.45 * soft_normal(&mut rng) + if route_a { 0.0 } else { 3.0 };
            let y = a + b + 0.6 * soft_normal(&mut rng);
            vec![x, a, b, y]
        })
        .collect();
    let request = LatentSoftInterventionRequest {
        variables: ["x", "path_a", "path_b", "outcome"].map(String::from).to_vec(),
        edges: vec![(0, 1), (0, 2), (1, 3), (2, 3)],
        context: vec![0],
        candidates: vec![1, 2, 3],
        baseline,
        action,
        population: "independent_gaussian_trial".into(),
        randomized: true,
        version_exogenous_given_context: true,
        seed: stream_seed(seed, 0x534f_4654),
        refits: 0,
        search_operations: 41_000,
    };
    let ctx = ExecutionContext::for_tests(seed);
    let fitted = Study::prepare_latent_soft_intervention(request, &ctx).ok()?.execute(&ctx).ok()?;
    let forecast = fitted.forecast(&[1.0], &ctx).ok()?;
    let at = |name: &str| forecast.variables.iter().position(|variable| variable == name);
    Some([forecast.mean_difference[at("path_a")?], forecast.mean_difference[at("outcome")?]])
}

#[doc = "antecedent-calibration-group 2249 once"]
#[doc = "antecedent-calibration-assay capability:estimate.latent_soft_intervention estimate.latent_soft_intervention.forecast.1 cov.latent_soft_intervention.dag.frequentist.none.l95.latent_soft_forecast_recovers_the_shifted_means.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn latent_soft_forecast_recovers_the_shifted_means() {
    // One success per dataset when the forecast at x = 1 puts the outcome mean shift within
    // 0.3 of 3 and the path-a shift within 0.45 of 3 / (1 + exp(-1.8)), a version-weight error
    // of at most 0.15.
    let unit = "estimate.latent_soft_intervention";
    let path_a = 3.0 / (1.0 + (-1.8_f64).exp());
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "latent_soft_forecast_recovers_the_shifted_means",
            dgp: "two_version_gaussian_trial",
            interval: "none",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("estimate.latent_soft_intervention.forecast.1");
    let construction = sampled_construction(
        "LatentSoftIntervention",
        "Dag",
        "tabular",
        "Frequentist",
        "none",
        "iid",
        unit,
    );
    for run in map_replicates(n_sim(), |replicate| soft_replicate(stream_seed(replicate, 0x3011))) {
        let Some(output) = run else {
            tally.skip();
            continue;
        };
        let success = (output[0] - path_a).abs() <= 0.45 && (output[1] - 3.0).abs() <= 0.3;
        tally.bind_validation(&construction, sampled_scope(2 * SOFT_ROWS, None), "not_applicable");
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("path_a_shift_within_0.45_and_outcome_shift_within_0.3");
}

// Graph selection per imputation: t ~ Bernoulli(1/2) independent of z ~ N(0, 1),
// y = t + 0.8 z + e, and y missing at random given z with probability 1 / (1 + exp(1 - 0.8 z)).
// The v-structure t -> y <- z is the only DAG in its class, and every candidate adjustment
// returns the effect 1 because t is independent of z.
const SELECTION_ROWS: usize = 600;

fn selection_replicate(seed: u64) -> Option<(f64, f64)> {
    let mut draw = uniform(seed, 0x4753_454c);
    let mut noise = gaussian(stream_seed(seed, 0x4753_4e5a));
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..SELECTION_ROWS {
        let treated = if draw() < 0.5 { 1.0 } else { 0.0 };
        let covariate = noise();
        let outcome = treated + 0.8 * covariate + noise();
        let missing = draw() < 1.0 / (1.0 + (1.0 - 0.8 * covariate).exp());
        t.push(treated);
        y.push(if missing { f64::NAN } else { outcome });
        z.push(covariate);
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .ok()?;
    let variables = vec![VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)];
    let selection = GraphSelectionPerImputation::new(BayesianDiscoverParams::default(), variables);
    let spec = ImputationSpec::new()
        .with_imputations(5)
        .with_iterations(4)
        .with_seed(stream_seed(seed, 0x4753_4d49));
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let result = estimate_with_graph_selection_per_imputation(
        &data,
        spec,
        &selection,
        &ExecutionContext::for_tests(seed),
        |table, posterior| {
            Study::tabular(table.clone())
                .graph_posterior(posterior)
                .query(query.clone())
                .inference(InferenceMode::Bayesian(
                    BayesianConfig::conjugate().n_draws(300).prior_scale(30.0),
                ))
                .refute(RefuteSuite::None)
        },
    )
    .ok()?;
    let effect = result.estimate().as_effect()?;
    Some((effect.ate, effect.uncertainty.analytic.se))
}

#[doc = "antecedent-calibration-group 2250 once"]
#[doc = "antecedent-calibration-assay capability:estimate.graph_selection_per_imputation estimate.graph_selection_per_imputation.point.1 cov.graph_selection_per_imputation.not_applicable.bayesian.none.l95.graph_selection_point_recovers_the_effect.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graph_selection_point_recovers_the_effect() {
    // One success per dataset when the pooled point lies within four stacked posterior
    // standard deviations of the generating effect 1.
    let unit = "estimate.graph_selection_per_imputation";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "graph_selection_point_recovers_the_effect",
            dgp: "v_structure_outcome_missing_at_random",
            interval: "none",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("estimate.graph_selection_per_imputation.point.1");
    let construction = sampled_construction(
        "GraphSelectionPerImputation",
        "NotApplicable",
        "tabular",
        "Bayesian",
        "none",
        "iid",
        unit,
    );
    for run in
        map_replicates(n_sim(), |replicate| selection_replicate(stream_seed(replicate, 0x3012)))
    {
        let Some((point, spread)) = run else {
            tally.skip();
            continue;
        };
        let success = spread.is_finite() && (point - 1.0).abs() <= 4.0 * spread;
        tally.bind_validation(&construction, sampled_scope(SELECTION_ROWS, None), "not_applicable");
        tally.record_performance(&[point, spread][..], success);
    }
    tally.assert_performance("pooled_point_within_four_stacked_posterior_sd_of_the_effect");
}
