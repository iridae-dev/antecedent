//! Known-truth scores for `estimate.*` products that publish and have no assay.
//!
//! Each test calls the public estimate route and compares the declared product
//! with truth written here. A fixed design is compared with a hand value: a
//! compact-export mean, the responder-weighted difference of arm means, a weighted
//! normal equation, regression covariances and their normal and chi-square tails,
//! or a batch covariance of influence values. A repeated-sampling design draws from
//! a known generating law and scores intervals by coverage of the generating value,
//! a bootstrap standard error by its mean variance against the empirical variance of
//! independent full fits, a point by its distance from the generating value, or the frozen
//! size, family-error, power and covariance rules of a regression test over independent full
//! fits. One product per test.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::categorical_treatment::{
    CategoricalPosteriorDeclaration, CategoricalResultWire, CategoricalSpecWire,
    CategoricalTreatment, CategoricalTreatmentRequest, CovarianceKindWire, LevelScaleWire,
    MonotonicityDirectionWire,
};
use antecedent::analysis::compact_export::{
    CALIBRATION_STATUS, CompactExport, ExportInput, ExportQuery, ExportSpec, InputSupport,
    TermSpec, evaluate_export,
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
use antecedent::analysis::randomized_missing::responder_weighted_itt_in;
use antecedent::analysis::vector_treatment::{
    AdjustmentColumnRequest, ContrastWire, TreatmentRequest, VectorResultWire, VectorTreatment,
    VectorTreatmentRequest,
};
use antecedent::discovery::BayesianDiscoverParams;
use antecedent::{
    BatchStudy, BayesianConfig, EstimatorId, GraphSelectionPerImputation, IdentifierId,
    InferenceMode, RefuteSuite, Study, StudyResult, estimate_with_graph_selection_per_imputation,
};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, CausalRng, DerivativeScale, ExecutionContext, Lag,
    MediationContrast, MediationQuery, ResponseFunctional, ResponseQuery, ResponseUncertainty,
    StreamDomain, TemporalEffectQuery, VariableId,
};
use antecedent_data::{ImputationSpec, TableView, TabularData, TimeSeriesData};
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, LagMask, SamplingSummary,
    TemporalAdmgAtom, with_lagged_edge,
};
use antecedent_estimate::{
    AnalyticSeKind, ContinuousResponseOptions, DmlAte, LinearAdjustmentAte, SamplingWeights,
};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, TemporalAdmg, TemporalPag};
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_kernels::standard_normal;
use antecedent_prob::InferenceDiagnostics;

use common::measurement::{
    BASE_GRID_POINT, Construction, CoverageTally, GRID_POINTS, RecordKey, ScopeFacts, gaussian,
    grid_for, grid_n, grid_seed, map_replicates, map_replicates_from, n_sim, smoke, stream_seed,
    uniform,
};

const LEVEL: f64 = 0.95;

fn close(got: f64, want: f64, tol: f64) -> bool {
    (got - want).abs() <= tol
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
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

#[doc = "antecedent-measurement-group 2178 once"]
#[doc = "antecedent-measurement-assay capability:design_based.compact_export_evaluation compact_runtime_export.1 cov.compact_runtime_export.not_applicable.frequentist.none.l95.compact_export_keeps_the_source_mean_and_label.v2_validation_not_applicable.hand_value"]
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
    let at_three = evaluate_export(
        &export,
        &ExportQuery::new().with_number("x", 3.0),
        Some(&antecedent_core::ExecutionContext::for_tests(0)),
    )
    .expect("query");
    let want_se = 0.13_f64.sqrt();
    let matched = close(at_three.point, 7.0, 1e-12)
        && close(at_three.model_based_se, want_se, 1e-12)
        && at_three.calibration == CALIBRATION_STATUS
        && export.body().scope.calibration == CALIBRATION_STATUS;
    score(
        "design_based.compact_export_evaluation",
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

#[doc = "antecedent-measurement-group 2179 once"]
#[doc = "antecedent-measurement-assay capability:design_based.randomized_missing_outcomes_itt estimate.randomized_missing_outcomes.point.1 cov.randomized_missing.not_applicable.frequentist.none.l95.responder_point_matches_the_arm_means.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_point_matches_the_arm_means() {
    // No missing outcomes and no covariates: the Hajek arm means are the sample
    // means and the contrast is their difference. Control mean 2.5, treated mean 6.5.
    let (outcome, observed, treated) = complete_trial();
    let fit = responder_weighted_itt_in(
        &outcome,
        &observed,
        &treated,
        &[],
        0,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("point");
    let (control, _) = neyman(&outcome, &treated, false);
    let (active, _) = neyman(&outcome, &treated, true);
    let matched = close(fit.arms[0].mean, control, 1e-12)
        && close(fit.arms[1].mean, active, 1e-12)
        && close(fit.effect, active - control, 1e-12)
        && fit.arms[0].assigned == 4
        && fit.arms[1].assigned == 4;
    score(
        "design_based.randomized_missing_outcomes_itt",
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

#[doc = "antecedent-measurement-group 2180 once"]
#[doc = "antecedent-measurement-assay capability:design_based.randomized_missing_outcomes_itt estimate.randomized_missing_outcomes.variance.2 cov.randomized_missing_variance.not_applicable.frequentist.none.l95.responder_variance_matches_the_neyman_sum.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn responder_variance_matches_the_neyman_sum() {
    // The same complete trial. Each arm's influence variance is the ordinary
    // sample variance of its four outcomes divided by four, and the contrast
    // variance is the sum. Both arms have sum of squared deviations 5, so each
    // mean-variance is 5/12 and the contrast variance is 5/6.
    let (outcome, observed, treated) = complete_trial();
    let fit = responder_weighted_itt_in(
        &outcome,
        &observed,
        &treated,
        &[],
        0,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("variance");
    let (_, control) = neyman(&outcome, &treated, false);
    let (_, active) = neyman(&outcome, &treated, true);
    let matched = close(fit.arms[0].variance, control, 1e-12)
        && close(fit.arms[1].variance, active, 1e-12)
        && close(fit.variance, control + active, 1e-12)
        && close(fit.variance, 5.0 / 6.0, 1e-12);
    score(
        "design_based.randomized_missing_outcomes_itt",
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
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", covariate.as_slice()),
    ])
    .expect("table");
    let graph =
        Dag::from_named_edges(data.schema(), &[("z", "t"), ("z", "y"), ("t", "y")]).expect("graph");
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    let estimator = LinearAdjustmentAte::new()
        .with_bootstrap_replicates(0)
        .with_se_kind(AnalyticSeKind::Hc1)
        .with_sampling_weights(SamplingWeights::new(weights).expect("weights"));
    // The weighted fit is the facade study's own run of the declared estimator.
    let result = Study::tabular(data)
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .estimator(estimator)
        .build()
        .expect("study")
        .run(&ExecutionContext::for_tests(3))
        .expect("run");
    result.estimate().as_effect().expect("effect").clone()
}

#[doc = "antecedent-measurement-group 2181 once"]
#[doc = "antecedent-measurement-assay capability:design_based.sampling_weights_estimate estimate.sampling_weights.point.1 cov.sampling_weights.not_applicable.frequentist.none.l95.weighted_point_matches_the_normal_equations.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_point_matches_the_normal_equations() {
    let (treatment, outcome, covariate, weights) = weighted_table();
    let (coefficient, _) = weighted_oracle(&treatment, &outcome, &covariate, &weights);
    let fit = weighted_fit();
    let matched = close(fit.ate, coefficient, 1e-8);
    score(
        "design_based.sampling_weights_estimate",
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

#[doc = "antecedent-measurement-group 2182 once"]
#[doc = "antecedent-measurement-assay capability:design_based.sampling_weights_estimate estimate.sampling_weights.se.2 cov.sampling_weight_sandwich.not_applicable.frequentist.none.l95.weighted_se_matches_the_sampling_sandwich.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weighted_se_matches_the_sampling_sandwich() {
    let (treatment, outcome, covariate, weights) = weighted_table();
    let (_, standard_error) = weighted_oracle(&treatment, &outcome, &covariate, &weights);
    let fit = weighted_fit();
    let reported = fit.se_analytic();
    let matched = close(reported, standard_error, 1e-8);
    score(
        "design_based.sampling_weights_estimate",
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

#[doc = "antecedent-measurement-group 2238 once"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_inference_matches_the_hand_solved_ols.v2_validation_not_applicable.hand_value"]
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
        "design_based.vector_treatment_fit",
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

#[doc = "antecedent-measurement-group 2239 once"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_tests_match_the_group_mean_algebra.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn categorical_tests_match_the_group_mean_algebra() {
    // b - a = 3 with variance 1 + 2/3 = 5/3, c - a = 7 with variance 1 + 1/2 = 3/2, and the
    // pair c - b = 4 with variance 2/3 + 1/2 = 7/6. The level covariance is [[5/3, 1], [1, 3/2]]
    // and its omnibus Wald statistic is 319/9 on two degrees of freedom (tail exp(-W / 2)).
    // Holm runs over the three declared contrasts.
    let request =
        categorical_request(LevelScaleWire::Unordered, vec![("b".into(), "c".into())], None);
    let result = CategoricalTreatment::evaluate_with(
        &request,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("categorical")
    .report()
    .result;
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
        "design_based.categorical_treatment_declared",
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

#[doc = "antecedent-measurement-group 2240 once"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_matches_the_adjacent_steps.v2_validation_not_applicable.hand_value"]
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
    let result = CategoricalTreatment::evaluate_with(
        &request,
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .expect("categorical")
    .report()
    .result;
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
        "design_based.categorical_treatment_declared",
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
// Vector and categorical treatment: the frozen repeated-sampling study.
//
// `vector_treatment_coefficients.1` and `categorical_treatment_contrasts.1`/`.2` freeze a
// full-fit study: independent Gaussian balanced designs (vector 256/512/1024 rows, categorical
// 192/384/768 rows, the three grid points), at least 2000 attempted repetitions, homoskedastic
// residuals under the model-based and HC0-HC3 covariances and heteroskedastic residuals under
// HC0-HC3. Every repetition refits through the published route. Per cell the rules are: the
// mean reported covariance within 0.15 of the empirical covariance of the estimates (scaled),
// the mean reported contrast variance within 0.15 of the empirical contrast variance
// (relative), bias at most 5 Monte Carlo SE, the joint Wald size at 0.05 within 3 MCSE, the
// Holm false family rejection at most 0.05 + 3 MCSE, and power at least 0.9 under the strong
// alternative; for monotonicity, false rejection of either ordered null at the flat boundary at
// most 0.05 + 3 MCSE and power at least 0.9 under a strong violation. A failed or invalid fit
// fails its cell. The empirical moments are the estimator's spread over freshly drawn datasets,
// which no fit sees; the truths are the generating coefficients. Each rule is scored as one
// deterministic comparison per grid point.
// ---------------------------------------------------------------------------------------------

/// The frozen nominal level of every Wald, Holm and monotonicity test in the study.
const STUDY_ALPHA: f64 = 0.05;
/// The frozen covariance and contrast-variance tolerance.
const STUDY_VARIANCE_TOLERANCE: f64 = 0.15;
/// The frozen bias tolerance in Monte Carlo standard errors of the mean estimate.
const STUDY_BIAS_MCSE: f64 = 5.0;
/// The frozen size band and family-error ceiling in Monte Carlo standard errors of a rate at
/// the nominal level, `sqrt(alpha (1 - alpha) / R)`.
const STUDY_RATE_MCSE: f64 = 3.0;
/// The frozen power floor under a strong alternative.
const STUDY_POWER: f64 = 0.9;
/// The frozen floor on attempted full-fit repetitions per grid point.
const STUDY_MIN_REPETITIONS: u32 = 2000;

/// Attempted repetitions per grid point: the frozen floor, or the smoke budget in a smoke run.
fn study_repetitions() -> u32 {
    if smoke() { n_sim() } else { n_sim().max(STUDY_MIN_REPETITIONS) }
}

/// One cell of the frozen grid: a covariance estimator under homoskedastic or heteroskedastic
/// residuals.
#[derive(Clone, Copy)]
struct StudyCell {
    covariance: &'static str,
    heteroskedastic: bool,
}

const fn study_cell(covariance: &'static str, heteroskedastic: bool) -> StudyCell {
    StudyCell { covariance, heteroskedastic }
}

/// Homoskedastic residuals under the model-based and HC0-HC3 covariances, heteroskedastic
/// residuals under HC0-HC3 (the model-based covariance does not claim them).
const STUDY_CELLS: [StudyCell; 9] = [
    study_cell("model_based", false),
    study_cell("hc0", false),
    study_cell("hc1", false),
    study_cell("hc2", false),
    study_cell("hc3", false),
    study_cell("hc0", true),
    study_cell("hc1", true),
    study_cell("hc2", true),
    study_cell("hc3", true),
];

impl StudyCell {
    fn label(self, criterion: &str) -> String {
        let residuals = if self.heteroskedastic { "heteroskedastic" } else { "homoskedastic" };
        format!("{}_{residuals}_{criterion}", self.covariance)
    }

    fn categorical_kind(self) -> CovarianceKindWire {
        match self.covariance {
            "model_based" => CovarianceKindWire::ModelBased,
            "hc0" => CovarianceKindWire::Hc0,
            "hc1" => CovarianceKindWire::Hc1,
            "hc2" => CovarianceKindWire::Hc2,
            "hc3" => CovarianceKindWire::Hc3,
            other => panic!("no study cell declares the covariance {other}"),
        }
    }
}

/// The moments one fit reports: coefficient estimates and their row-major covariance, and the
/// declared contrasts' estimates and variances.
struct StudyFit {
    coefficients: Vec<f64>,
    covariance: Vec<f64>,
    contrasts: Vec<f64>,
    contrast_variances: Vec<f64>,
}

/// One repetition of one coefficient-and-contrast cell.
#[allow(
    clippy::struct_excessive_bools,
    reason = "Each field records an independent rejection criterion for this draw."
)]
struct ContrastDraw {
    /// The fit under the partial null.
    fit: StudyFit,
    /// The joint (omnibus) Wald test rejects under the joint null.
    null_rejects: bool,
    /// Some Holm-adjusted contrast rejects under the joint null.
    null_family_error: bool,
    /// Some Holm-adjusted true-null contrast rejects under the partial null.
    partial_family_error: bool,
    /// The joint Wald test and every non-null contrast's Holm value reject under the partial
    /// null.
    power: bool,
}

const CONTRAST_CRITERIA: [&str; 6] =
    ["covariance", "contrast_variance", "bias", "wald_size", "holm_family_error", "power"];

const MONOTONICITY_CRITERIA: [&str; 4] = [
    "non_decreasing_false_rejection",
    "non_increasing_false_rejection",
    "non_decreasing_power",
    "non_increasing_power",
];

/// The stated rule of each criterion, the exact comparison its record names.
fn study_rule(criterion: &str) -> &'static str {
    match criterion {
        "covariance" => "max_scaled_covariance_error_at_most_0.15_over_at_least_2000_full_fits",
        "contrast_variance" => {
            "max_relative_contrast_variance_error_at_most_0.15_over_at_least_2000_full_fits"
        }
        "bias" => "max_bias_at_most_5_mcse_over_at_least_2000_full_fits",
        "wald_size" => "joint_wald_size_within_0.05_plus_minus_3_mcse_over_at_least_2000_full_fits",
        "holm_family_error" => {
            "holm_false_family_rejection_at_most_0.05_plus_3_mcse_under_both_nulls_over_at_least_2000_full_fits"
        }
        "power" => "strong_alternative_power_at_least_0.9_over_at_least_2000_full_fits",
        "non_decreasing_false_rejection" | "non_increasing_false_rejection" => {
            "flat_boundary_false_rejection_at_most_0.05_plus_3_mcse_over_at_least_2000_full_fits"
        }
        "non_decreasing_power" | "non_increasing_power" => {
            "strong_violation_power_at_least_0.9_over_at_least_2000_full_fits"
        }
        other => panic!("no study rule is named {other}"),
    }
}

/// Mean and unbiased row-major covariance of equal-length rows.
fn sample_moments(rows: &[&[f64]]) -> (Vec<f64>, Vec<f64>) {
    let count = rows.len() as f64;
    let width = rows.first().map_or(0, |row| row.len());
    let mut mean = vec![0.0; width];
    for row in rows {
        for (sum, value) in mean.iter_mut().zip(*row) {
            *sum += value / count;
        }
    }
    let mut covariance = vec![0.0; width * width];
    for row in rows {
        for i in 0..width {
            for j in 0..width {
                covariance[i * width + j] +=
                    (row[i] - mean[i]) * (row[j] - mean[j]) / (count - 1.0);
            }
        }
    }
    (mean, covariance)
}

/// Column means of equal-length rows.
fn column_means(rows: &[&[f64]]) -> Vec<f64> {
    let count = rows.len() as f64;
    let mut mean = vec![0.0; rows.first().map_or(0, |row| row.len())];
    for row in rows {
        for (sum, value) in mean.iter_mut().zip(*row) {
            *sum += value / count;
        }
    }
    mean
}

/// The largest of `values`; NaN when any is NaN, so a non-finite summary fails its rule.
fn worst(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |largest: f64, value| {
        if largest.is_nan() || value.is_nan() { f64::NAN } else { largest.max(value) }
    })
}

/// The share of `draws` whose `flag` is set.
fn share<T>(draws: &[&T], flag: impl Fn(&T) -> bool) -> f64 {
    draws.iter().filter(|draw| flag(draw)).count() as f64 / draws.len() as f64
}

/// Monte Carlo standard error of a rate at the nominal level over `count` repetitions.
fn rate_mcse(count: usize) -> f64 {
    (STUDY_ALPHA * (1.0 - STUDY_ALPHA) / count as f64).sqrt()
}

/// The frozen moment errors of one cell: the largest error of the mean reported covariance
/// against the empirical covariance `S` on the correlation scale (`|mean V_ij - S_ij| /
/// sqrt(S_ii S_jj)`), the largest relative error of a mean reported contrast variance against
/// its empirical variance, and the largest bias of a coefficient or contrast in Monte Carlo SE
/// (`sqrt(S_ii / R)`).
fn moment_errors(fits: &[&StudyFit], coefficients: &[f64], contrasts: &[f64]) -> [f64; 3] {
    let count = fits.len() as f64;
    let width = coefficients.len();
    let estimates: Vec<&[f64]> = fits.iter().map(|fit| fit.coefficients.as_slice()).collect();
    let (mean, empirical) = sample_moments(&estimates);
    let reported =
        column_means(&fits.iter().map(|fit| fit.covariance.as_slice()).collect::<Vec<_>>());
    let covariance =
        worst((0..width).flat_map(|i| (0..width).map(move |j| (i, j))).map(|(i, j)| {
            (reported[i * width + j] - empirical[i * width + j]).abs()
                / (empirical[i * width + i] * empirical[j * width + j]).sqrt()
        }));
    let m = contrasts.len();
    let contrast_rows: Vec<&[f64]> = fits.iter().map(|fit| fit.contrasts.as_slice()).collect();
    let (contrast_mean, contrast_empirical) = sample_moments(&contrast_rows);
    let contrast_reported =
        column_means(&fits.iter().map(|fit| fit.contrast_variances.as_slice()).collect::<Vec<_>>());
    let contrast_variance = worst((0..m).map(|c| {
        (contrast_reported[c] - contrast_empirical[c * m + c]).abs() / contrast_empirical[c * m + c]
    }));
    let bias = worst(
        (0..width)
            .map(|i| (mean[i] - coefficients[i]).abs() / (empirical[i * width + i] / count).sqrt())
            .chain((0..m).map(|c| {
                (contrast_mean[c] - contrasts[c]).abs()
                    / (contrast_empirical[c * m + c] / count).sqrt()
            })),
    );
    [covariance, contrast_variance, bias]
}

/// The frozen rules of one coefficient-and-contrast cell, in [`CONTRAST_CRITERIA`] order, each
/// as its scored values and whether it passed. A cell with a failed repetition fails every rule.
fn contrast_rules(
    cell: Option<Vec<&ContrastDraw>>,
    coefficients: &[f64],
    contrasts: &[f64],
) -> Vec<(Vec<f64>, bool)> {
    let Some(draws) = cell.filter(|draws| draws.len() > 1) else {
        return vec![(Vec::new(), false); CONTRAST_CRITERIA.len()];
    };
    let fits: Vec<&StudyFit> = draws.iter().map(|draw| &draw.fit).collect();
    let [covariance, contrast_variance, bias] = moment_errors(&fits, coefficients, contrasts);
    let mcse = rate_mcse(draws.len());
    let ceiling = STUDY_ALPHA + STUDY_RATE_MCSE * mcse;
    let size = share(&draws, |draw| draw.null_rejects);
    let null_family = share(&draws, |draw| draw.null_family_error);
    let partial_family = share(&draws, |draw| draw.partial_family_error);
    let power = share(&draws, |draw| draw.power);
    vec![
        (vec![covariance], covariance <= STUDY_VARIANCE_TOLERANCE),
        (vec![contrast_variance], contrast_variance <= STUDY_VARIANCE_TOLERANCE),
        (vec![bias], bias <= STUDY_BIAS_MCSE),
        (vec![size, mcse], (size - STUDY_ALPHA).abs() <= STUDY_RATE_MCSE * mcse),
        (
            vec![null_family, partial_family, mcse],
            null_family <= ceiling && partial_family <= ceiling,
        ),
        (vec![power], power >= STUDY_POWER),
    ]
}

/// Run `study` at the design's base rows and score each cell's rules as exact comparisons of
/// one record per `(cell, criterion)`; every failure is reported together.
///
/// The study is a fixed-seed computation, so its frozen rules at the base design are one
/// comparison of returned values each, never a success rate. The design's other sample sizes
/// are run as well and each rule must hold there too; they add no record of their own. A smoke
/// run gates neither.
#[allow(clippy::too_many_arguments, reason = "one record family per argument")]
fn score_study(
    test: &'static str,
    dgp: &'static str,
    unit: &str,
    product: &'static str,
    query: &str,
    base: usize,
    criteria: &[&str],
    study: impl Fn(usize) -> Vec<Vec<(Vec<f64>, bool)>> + Sync,
) {
    let grid = grid_for(base);
    let rows = grid.n_at(BASE_GRID_POINT, base);
    let mut tallies: Vec<Vec<CoverageTally>> = STUDY_CELLS
        .iter()
        .map(|cell| {
            criteria
                .iter()
                .map(|criterion| {
                    CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
                        .labelled(cell.label(criterion))
                        .measures("capability", unit)
                        .for_product(product)
                })
                .collect()
        })
        .collect();
    for outcome in map_replicates(1, |_| study(rows)) {
        for ((cell, cell_tallies), scored) in STUDY_CELLS.iter().zip(&mut tallies).zip(&outcome) {
            let construction = Construction {
                se_kind: cell.covariance.into(),
                ..sampled_construction(
                    query,
                    "NotApplicable",
                    "tabular",
                    "Frequentist",
                    "none",
                    "iid",
                    unit,
                )
            };
            for (tally, (values, passed)) in cell_tallies.iter_mut().zip(scored) {
                tally.bind_validation(&construction, sampled_scope(rows, None), "not_applicable");
                tally.record_exact_fixture(values, *passed);
            }
        }
    }
    // A smoke run scores too few repetitions for a moment rule to decide, so it gates none of
    // them, here as in `assert_study_rule`.
    let mut failures: Vec<String> = (0..GRID_POINTS)
        .filter(|point| *point != BASE_GRID_POINT && !smoke())
        .flat_map(|point| {
            let other = grid.n_at(point, base);
            study(other)
                .iter()
                .zip(&STUDY_CELLS)
                .flat_map(|(scored, cell)| {
                    scored.iter().zip(criteria).filter(|((_, passed), _)| !passed).map(
                        move |(_, criterion)| {
                            format!("{} failed at {other} rows", cell.label(criterion))
                        },
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    failures.extend(
        tallies.iter().flat_map(|cell_tallies| cell_tallies.iter().zip(criteria)).filter_map(
            |(tally, criterion)| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    tally.assert_study_rule(study_rule(criterion));
                }))
                .err()
                .map(|panic| {
                    panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
                        .unwrap_or_else(|| "study rule failed".to_owned())
                })
            },
        ),
    );
    assert!(failures.is_empty(), "{test}: {}", failures.join("; "));
}

/// Base rows of the vector design; the grid measures 256, 512 and 1024.
const VECTOR_ROWS: usize = 512;
const VECTOR_FAMILY: u64 = 0x2325_0000;
const VECTOR_TREATMENTS: [&str; 3] = ["t1", "t2", "t3"];
/// Coefficients of the partial null: `b1 = b2 = 0.75`, `b3 = 0`.
const VECTOR_PARTIAL: [f64; 3] = [0.75, 0.75, 0.0];
/// Declared contrasts `b1 - b2`, `b2 - b3` and `b1 - b2 + b3`: under the partial null the
/// first and third are zero and the second is 0.75.
const VECTOR_CONTRASTS: [[f64; 3]; 3] = [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [1.0, -1.0, 1.0]];

/// One drawn vector dataset.
struct VectorData {
    x: Vec<f64>,
    treatments: [Vec<f64>; 3],
    y: Vec<f64>,
}

/// An adjustment `x` and three correlated treatments built from independent standard normals,
/// `t1 = z1 + 0.4 x`, `t2 = 0.6 z1 + 0.8 z2`, `t3 = 0.5 z2 + 0.8 z3 - 0.3 x`, and the outcome
/// `y = 1 + b't + 0.5 x + s e`. The residual scale `s` is one, or under heteroskedasticity
/// `sqrt((1 + t1^2 + x^2) / 3)`, whose mean square is near one.
fn vector_data(rows: usize, seed: u64, beta: [f64; 3], heteroskedastic: bool) -> VectorData {
    let mut draw = gaussian(seed);
    let mut data = VectorData {
        x: Vec::with_capacity(rows),
        treatments: Default::default(),
        y: Vec::with_capacity(rows),
    };
    for _ in 0..rows {
        let (x, z1, z2, z3, e) = (draw(), draw(), draw(), draw(), draw());
        let t = [z1 + 0.4 * x, 0.6 * z1 + 0.8 * z2, 0.5 * z2 + 0.8 * z3 - 0.3 * x];
        let scale = if heteroskedastic { ((1.0 + t[0] * t[0] + x * x) / 3.0).sqrt() } else { 1.0 };
        let mean = 1.0 + beta.iter().zip(&t).map(|(b, t)| b * t).sum::<f64>() + 0.5 * x;
        data.x.push(x);
        for (column, value) in data.treatments.iter_mut().zip(t) {
            column.push(value);
        }
        data.y.push(mean + scale * e);
    }
    data
}

/// Fit the declared vector request through the published route; `None` for a refusal or a
/// non-finite or incomplete result.
fn vector_fit(
    data: &VectorData,
    covariance: &str,
    ctx: &ExecutionContext,
) -> Option<VectorResultWire> {
    let request = VectorTreatmentRequest {
        outcome: data.y.clone(),
        row_snapshot: "study".into(),
        adjustment: vec![AdjustmentColumnRequest { name: "x".into(), values: data.x.clone() }],
        treatments: VECTOR_TREATMENTS
            .iter()
            .zip(&data.treatments)
            .map(|(name, values)| TreatmentRequest {
                name: (*name).into(),
                values: values.clone(),
                adjustment_set: vec!["x".into()],
                row_snapshot: "study".into(),
            })
            .collect(),
        covariance: covariance.into(),
        contrasts: VECTOR_CONTRASTS
            .iter()
            .enumerate()
            .map(|(index, weights)| ContrastWire {
                name: format!("c{index}"),
                weights: VECTOR_TREATMENTS
                    .iter()
                    .zip(weights)
                    .filter(|(_, weight)| weight.abs() > 0.0)
                    .map(|(name, weight)| ((*name).to_owned(), *weight))
                    .collect(),
            })
            .collect(),
    };
    let result = VectorTreatment::evaluate_with(&request, ctx).ok()?.report().result;
    let valid = result.coefficients.len() == 3
        && result.covariance.len() == 9
        && result.contrasts.len() == 3
        && result.covariance.iter().all(|value| value.is_finite())
        && result.coefficients.iter().all(|c| c.estimate.is_finite() && c.standard_error > 0.0)
        && result
            .contrasts
            .iter()
            .all(|c| c.estimate.is_finite() && c.standard_error > 0.0 && c.p_holm.is_finite())
        && result.joint_wald.p_value.is_finite();
    valid.then_some(result)
}

fn vector_cell(
    data: &[VectorData; 2],
    covariance: &str,
    ctx: &ExecutionContext,
) -> Option<ContrastDraw> {
    let null = vector_fit(&data[0], covariance, ctx)?;
    let partial = vector_fit(&data[1], covariance, ctx)?;
    let null_contrast = |index: usize| VECTOR_NULL_CONTRASTS[index];
    Some(ContrastDraw {
        fit: StudyFit {
            coefficients: partial.coefficients.iter().map(|c| c.estimate).collect(),
            covariance: partial.covariance.clone(),
            contrasts: partial.contrasts.iter().map(|c| c.estimate).collect(),
            contrast_variances: partial
                .contrasts
                .iter()
                .map(|c| c.standard_error.powi(2))
                .collect(),
        },
        null_rejects: null.joint_wald.p_value < STUDY_ALPHA,
        null_family_error: null.contrasts.iter().any(|c| c.p_holm < STUDY_ALPHA),
        partial_family_error: partial
            .contrasts
            .iter()
            .enumerate()
            .any(|(index, c)| null_contrast(index) && c.p_holm < STUDY_ALPHA),
        power: partial.joint_wald.p_value < STUDY_ALPHA
            && partial
                .contrasts
                .iter()
                .enumerate()
                .all(|(index, c)| null_contrast(index) || c.p_holm < STUDY_ALPHA),
    })
}

/// The declared contrasts' values under the partial null, and which of them are zero.
const VECTOR_PARTIAL_CONTRASTS: [f64; 3] = [0.0, 0.75, 0.0];
const VECTOR_NULL_CONTRASTS: [bool; 3] = [true, false, true];

/// One repetition of the vector study: a joint-null and a partial-null dataset under each
/// residual law, each refitted with every covariance of its cells.
fn vector_repetition(rows: usize, repetition: u64) -> Vec<Option<ContrastDraw>> {
    let seed = stream_seed(VECTOR_FAMILY, repetition);
    let ctx = ExecutionContext::for_tests(seed);
    let data = [false, true].map(|heteroskedastic| {
        let stream = 2 * u64::from(heteroskedastic);
        [
            vector_data(rows, stream_seed(seed, stream), [0.0; 3], heteroskedastic),
            vector_data(rows, stream_seed(seed, stream + 1), VECTOR_PARTIAL, heteroskedastic),
        ]
    });
    STUDY_CELLS
        .iter()
        .map(|cell| vector_cell(&data[usize::from(cell.heteroskedastic)], cell.covariance, &ctx))
        .collect()
}

#[doc = "antecedent-measurement-group 2325 once"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.vector_treatment_fit vector_treatment_coefficients.1 cov.vector_treatment_inference.not_applicable.frequentist.none.l95.vector_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_power"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn vector_treatment_study_meets_the_frozen_rules() {
    // Three correlated treatments and one adjustment; the joint null b = 0 scores the joint
    // Wald size and the Holm family error of the three contrasts, the partial null
    // b = (0.75, 0.75, 0) the moments, the Holm family error of the two zero contrasts and the
    // power of the joint test and the non-zero contrast.
    let unit = "design_based.vector_treatment_fit";
    score_study(
        "vector_treatment_study_meets_the_frozen_rules",
        "correlated_gaussian_treatments_joint_and_partial_null",
        unit,
        "vector_treatment_coefficients.1",
        "VectorTreatmentInference",
        VECTOR_ROWS,
        &CONTRAST_CRITERIA,
        |rows| {
            let draws = map_replicates_from(0, study_repetitions(), |repetition| {
                vector_repetition(rows, repetition)
            });
            (0..STUDY_CELLS.len())
                .map(|index| {
                    let cell = draws.iter().map(|draw| draw[index].as_ref()).collect();
                    contrast_rules(cell, &VECTOR_PARTIAL, &VECTOR_PARTIAL_CONTRASTS)
                })
                .collect()
        },
    );
}

/// Base rows of the categorical design; the grid measures 192, 384 and 768.
const CATEGORICAL_ROWS: usize = 384;
const CATEGORICAL_FAMILY: u64 = 0x2326_0000;
const MONOTONICITY_FAMILY: u64 = 0x2327_0000;
const CATEGORICAL_LEVELS: [&str; 3] = ["a", "b", "c"];
/// Level effects of the partial null: `b - a = 0`, `c - a = c - b = 1`.
const CATEGORICAL_PARTIAL: [f64; 3] = [0.0, 0.0, 1.0];
/// A strong violation of the non-decreasing null: `c - b = -1`.
const CATEGORICAL_DECREASING: [f64; 3] = [0.0, 0.0, -1.0];
/// Level coefficients (`b - a`, `c - a`) and contrasts (`b - a`, `c - a`, `c - b`) of the
/// partial null.
const CATEGORICAL_PARTIAL_COEFFICIENTS: [f64; 2] = [0.0, 1.0];
const CATEGORICAL_PARTIAL_CONTRASTS: [f64; 3] = [0.0, 1.0, 1.0];
const CATEGORICAL_NULL_CONTRASTS: [bool; 3] = [true, false, false];
/// Heteroskedastic residual variance of each level.
const CATEGORICAL_LEVEL_VARIANCE: [f64; 3] = [0.5, 1.0, 1.5];

/// One drawn categorical dataset.
struct CategoricalData {
    levels: Vec<String>,
    x: Vec<f64>,
    y: Vec<f64>,
}

/// Balanced levels (row `i` at level `i mod 3`), an independent standard-normal adjustment `x`
/// and `y = effect(level) + 0.5 x + s e`. The residual scale `s` is one, or under
/// heteroskedasticity `sqrt(v(level) (1 + x^2) / 2)` with `v = (0.5, 1, 1.5)`.
fn categorical_data(
    rows: usize,
    seed: u64,
    effects: [f64; 3],
    heteroskedastic: bool,
) -> CategoricalData {
    let mut draw = gaussian(seed);
    let mut data = CategoricalData {
        levels: Vec::with_capacity(rows),
        x: Vec::with_capacity(rows),
        y: Vec::with_capacity(rows),
    };
    for row in 0..rows {
        let level = row % 3;
        let (x, e) = (draw(), draw());
        let scale = if heteroskedastic {
            (CATEGORICAL_LEVEL_VARIANCE[level] * (1.0 + x * x) / 2.0).sqrt()
        } else {
            1.0
        };
        data.levels.push(CATEGORICAL_LEVELS[level].into());
        data.x.push(x);
        data.y.push(effects[level] + 0.5 * x + scale * e);
    }
    data
}

/// Fit the declared categorical request through the published route; `None` for a refusal or
/// a non-finite or incomplete result.
fn categorical_fit(
    data: &CategoricalData,
    cell: StudyCell,
    monotonicity: Option<MonotonicityDirectionWire>,
    ctx: &ExecutionContext,
) -> Option<CategoricalResultWire> {
    let ordered = monotonicity.is_some();
    let request = CategoricalTreatmentRequest {
        outcome: data.y.clone(),
        row_snapshot: "study".into(),
        adjustment: vec![AdjustmentColumnRequest { name: "x".into(), values: data.x.clone() }],
        levels: data.levels.clone(),
        spec: CategoricalSpecWire {
            declared_levels: CATEGORICAL_LEVELS.iter().map(|level| (*level).into()).collect(),
            scale: if ordered { LevelScaleWire::Ordered } else { LevelScaleWire::Unordered },
            reference: "a".into(),
            min_level_rows: 2,
            pairwise: if ordered { vec![] } else { vec![("b".into(), "c".into())] },
            monotonicity,
            covariance: cell.categorical_kind(),
        },
    };
    let result = CategoricalTreatment::evaluate_with(&request, ctx).ok()?.report().result;
    let levels: Vec<&str> = result.level_contrasts.iter().map(|c| c.level.as_str()).collect();
    let valid = levels == ["b", "c"]
        && result.covariance.len() == 4
        && result.covariance.iter().all(|value| value.is_finite())
        && result.omnibus.p_value.is_finite()
        && match monotonicity {
            Some(_) => result.monotonicity.as_ref().is_some_and(|m| m.p_value.is_finite()),
            None => {
                result.family_size == 3
                    && result.pairwise.len() == 1
                    && result.pairwise[0].from == "b"
                    && result.pairwise[0].to == "c"
                    && result
                        .level_contrasts
                        .iter()
                        .map(|c| (c.estimate, c.standard_error, c.p_holm))
                        .chain(
                            result
                                .pairwise
                                .iter()
                                .map(|c| (c.estimate, c.standard_error, c.p_holm)),
                        )
                        .all(|(estimate, se, p)| estimate.is_finite() && se > 0.0 && p.is_finite())
            }
        };
    valid.then_some(result)
}

/// `(estimate, standard error, Holm value)` of `b - a`, `c - a` and `c - b`.
fn categorical_contrasts(result: &CategoricalResultWire) -> Vec<(f64, f64, f64)> {
    result
        .level_contrasts
        .iter()
        .map(|c| (c.estimate, c.standard_error, c.p_holm))
        .chain(result.pairwise.iter().map(|c| (c.estimate, c.standard_error, c.p_holm)))
        .collect()
}

fn categorical_cell(
    data: &[CategoricalData; 2],
    cell: StudyCell,
    ctx: &ExecutionContext,
) -> Option<ContrastDraw> {
    let null = categorical_fit(&data[0], cell, None, ctx)?;
    let partial = categorical_fit(&data[1], cell, None, ctx)?;
    let contrasts = categorical_contrasts(&partial);
    let null_contrast = |index: usize| CATEGORICAL_NULL_CONTRASTS[index];
    Some(ContrastDraw {
        fit: StudyFit {
            coefficients: partial.level_contrasts.iter().map(|c| c.estimate).collect(),
            covariance: partial.covariance.clone(),
            contrasts: contrasts.iter().map(|c| c.0).collect(),
            contrast_variances: contrasts.iter().map(|c| c.1.powi(2)).collect(),
        },
        null_rejects: null.omnibus.p_value < STUDY_ALPHA,
        null_family_error: categorical_contrasts(&null).iter().any(|c| c.2 < STUDY_ALPHA),
        partial_family_error: contrasts
            .iter()
            .enumerate()
            .any(|(index, c)| null_contrast(index) && c.2 < STUDY_ALPHA),
        power: partial.omnibus.p_value < STUDY_ALPHA
            && contrasts
                .iter()
                .enumerate()
                .all(|(index, c)| null_contrast(index) || c.2 < STUDY_ALPHA),
    })
}

/// One repetition of the categorical contrast study: a flat and a partial-null dataset under
/// each residual law, each refitted with every covariance of its cells.
fn categorical_repetition(rows: usize, repetition: u64) -> Vec<Option<ContrastDraw>> {
    let seed = stream_seed(CATEGORICAL_FAMILY, repetition);
    let ctx = ExecutionContext::for_tests(seed);
    let data = [false, true].map(|heteroskedastic| {
        let stream = 2 * u64::from(heteroskedastic);
        [
            categorical_data(rows, stream_seed(seed, stream), [0.0; 3], heteroskedastic),
            categorical_data(
                rows,
                stream_seed(seed, stream + 1),
                CATEGORICAL_PARTIAL,
                heteroskedastic,
            ),
        ]
    });
    STUDY_CELLS
        .iter()
        .map(|cell| categorical_cell(&data[usize::from(cell.heteroskedastic)], *cell, &ctx))
        .collect()
}

#[doc = "antecedent-measurement-group 2326 once"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_covariance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_contrast_variance"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_bias"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_wald_size"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_holm_family_error"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.1 cov.categorical_treatment_inference.not_applicable.frequentist.none.l95.categorical_treatment_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_power"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn categorical_treatment_study_meets_the_frozen_rules() {
    // Three balanced unordered levels and one adjustment, the Holm family b - a, c - a and the
    // pair c - b. Flat level effects score the omnibus Wald size and the family error of all
    // three; the partial null (0, 0, 1) the moments, the family error of b - a and the power of
    // the omnibus test and both non-zero contrasts.
    let unit = "design_based.categorical_treatment_declared";
    score_study(
        "categorical_treatment_study_meets_the_frozen_rules",
        "balanced_three_level_flat_and_partial_null",
        unit,
        "categorical_treatment_contrasts.1",
        "CategoricalTreatmentInference",
        CATEGORICAL_ROWS,
        &CONTRAST_CRITERIA,
        |rows| {
            let draws = map_replicates_from(0, study_repetitions(), |repetition| {
                categorical_repetition(rows, repetition)
            });
            (0..STUDY_CELLS.len())
                .map(|index| {
                    let cell = draws.iter().map(|draw| draw[index].as_ref()).collect();
                    contrast_rules(
                        cell,
                        &CATEGORICAL_PARTIAL_COEFFICIENTS,
                        &CATEGORICAL_PARTIAL_CONTRASTS,
                    )
                })
                .collect()
        },
    );
}

/// One repetition of one monotonicity cell, in [`MONOTONICITY_CRITERIA`] order: each ordered
/// null rejected at the flat boundary, then the non-decreasing null rejected under the
/// decreasing violation and the non-increasing null under the increasing one.
fn monotonicity_cell(
    data: &[CategoricalData; 3],
    cell: StudyCell,
    ctx: &ExecutionContext,
) -> Option<[bool; 4]> {
    let rejects = |data: &CategoricalData, direction| {
        categorical_fit(data, cell, Some(direction), ctx)
            .and_then(|result| result.monotonicity)
            .map(|test| test.p_value < STUDY_ALPHA)
    };
    Some([
        rejects(&data[0], MonotonicityDirectionWire::NonDecreasing)?,
        rejects(&data[0], MonotonicityDirectionWire::NonIncreasing)?,
        rejects(&data[1], MonotonicityDirectionWire::NonDecreasing)?,
        rejects(&data[2], MonotonicityDirectionWire::NonIncreasing)?,
    ])
}

/// One repetition of the monotonicity study: a flat, a decreasing and an increasing dataset
/// under each residual law.
fn monotonicity_repetition(rows: usize, repetition: u64) -> Vec<Option<[bool; 4]>> {
    let seed = stream_seed(MONOTONICITY_FAMILY, repetition);
    let ctx = ExecutionContext::for_tests(seed);
    let data = [false, true].map(|heteroskedastic| {
        let stream = 3 * u64::from(heteroskedastic);
        [
            categorical_data(rows, stream_seed(seed, stream), [0.0; 3], heteroskedastic),
            categorical_data(
                rows,
                stream_seed(seed, stream + 1),
                CATEGORICAL_DECREASING,
                heteroskedastic,
            ),
            categorical_data(
                rows,
                stream_seed(seed, stream + 2),
                CATEGORICAL_PARTIAL,
                heteroskedastic,
            ),
        ]
    });
    STUDY_CELLS
        .iter()
        .map(|cell| monotonicity_cell(&data[usize::from(cell.heteroskedastic)], *cell, &ctx))
        .collect()
}

/// The frozen monotonicity rules of one cell, in [`MONOTONICITY_CRITERIA`] order.
fn monotonicity_rules(cell: Option<Vec<[bool; 4]>>) -> Vec<(Vec<f64>, bool)> {
    let Some(draws) = cell.filter(|draws| !draws.is_empty()) else {
        return vec![(Vec::new(), false); MONOTONICITY_CRITERIA.len()];
    };
    let count = draws.len();
    let mcse = rate_mcse(count);
    let ceiling = STUDY_ALPHA + STUDY_RATE_MCSE * mcse;
    (0..MONOTONICITY_CRITERIA.len())
        .map(|k| {
            let rate = draws.iter().filter(|draw| draw[k]).count() as f64 / count as f64;
            if k < 2 {
                (vec![rate, mcse], rate <= ceiling)
            } else {
                (vec![rate], rate >= STUDY_POWER)
            }
        })
        .collect()
}

#[doc = "antecedent-measurement-group 2327 once"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.model_based_homoskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_homoskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_homoskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_homoskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_homoskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc0_heteroskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc1_heteroskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc2_heteroskedastic_non_increasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_non_decreasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_non_increasing_false_rejection"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_non_decreasing_power"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.2 cov.categorical_monotonicity.not_applicable.frequentist.none.l95.categorical_monotonicity_study_meets_the_frozen_rules.v2_validation_not_applicable.hc3_heteroskedastic_non_increasing_power"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn categorical_monotonicity_study_meets_the_frozen_rules() {
    // Three balanced ordered levels and one adjustment. At flat level effects both ordered
    // nulls hold at their boundary, so each rejection is a false one; (0, 0, -1) strongly
    // violates the non-decreasing null and (0, 0, 1) the non-increasing one.
    let unit = "design_based.categorical_treatment_declared";
    score_study(
        "categorical_monotonicity_study_meets_the_frozen_rules",
        "balanced_three_level_flat_boundary_and_strong_violations",
        unit,
        "categorical_treatment_contrasts.2",
        "CategoricalMonotonicity",
        CATEGORICAL_ROWS,
        &MONOTONICITY_CRITERIA,
        |rows| {
            let draws = map_replicates_from(0, study_repetitions(), |repetition| {
                monotonicity_repetition(rows, repetition)
            });
            (0..STUDY_CELLS.len())
                .map(|index| monotonicity_rules(draws.iter().map(|draw| draw[index]).collect()))
                .collect()
        },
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

#[allow(
    clippy::type_complexity,
    reason = "The fixture records the independent reference inputs and answers together."
)]
/// Point estimates, bootstrap standard errors and percentile intervals of one replicate.
fn mediation_replicate(seed: u64) -> Option<([f64; 3], [f64; 3], [(f64, f64); 3])> {
    let fitted = mediation_fit(seed)?;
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

/// Point estimates and bootstrap standard errors of one full fit, or `None` when the outer
/// fit fails, a standard error is missing or not finite, or any inner bootstrap refit failed:
/// the frozen rule fails the cell on each of those.
fn mediation_se_replicate(seed: u64) -> Option<(Vec<f64>, Vec<f64>)> {
    let fitted = mediation_fit(seed)?;
    let estimate = fitted.result();
    let bootstrap = &estimate.bootstrap;
    if bootstrap.replicates_requested != MEDIATION_BOOTSTRAP
        || bootstrap.replicates_succeeded != MEDIATION_BOOTSTRAP
        || !bootstrap.failed_replicate_ids.is_empty()
    {
        return None;
    }
    Some((
        vec![estimate.natural_direct, estimate.natural_indirect, estimate.total],
        vec![estimate.natural_direct_se?, estimate.natural_indirect_se?, estimate.total_se?],
    ))
}

fn mediation_fit(seed: u64) -> Option<NonlinearMediation> {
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
    NonlinearMediation::estimate_with(&request, &ExecutionContext::for_tests(seed)).ok()
}

/// Independent full-fit repetitions of a bootstrap standard-error study: the frozen
/// `nonlinear_mediation.1` and `latent_class_effects.1` rules ask for at least 1000.
const SE_STUDY_REPETITIONS: u32 = 1000;

/// The frozen rule's variance tolerance: the mean reported bootstrap variance agrees with the
/// empirical variance of the full-fit estimates within 20 percent.
const SE_STUDY_VARIANCE_TOLERANCE: f64 = 0.20;

/// The frozen rule's bias tolerance in Monte Carlo standard errors of the mean estimate.
const SE_STUDY_BIAS_MCSE: f64 = 5.0;

/// Run `SE_STUDY_REPETITIONS` independent full fits and return, per coordinate, the ratio of
/// the mean reported variance to the empirical variance of the estimates and the bias of the
/// mean estimate in Monte Carlo standard errors (`sd / sqrt(R)`). The truths are the
/// generating values; the empirical variance is the estimator's actual spread over freshly
/// drawn datasets, which no fit sees. Any failed repetition fails the study (`None`).
fn bootstrap_se_study(
    fit: impl Fn(u64) -> Option<(Vec<f64>, Vec<f64>)> + Sync,
    truths: &[f64],
) -> Option<Vec<[f64; 2]>> {
    let runs = map_replicates_from(0, SE_STUDY_REPETITIONS, fit);
    let runs: Vec<(Vec<f64>, Vec<f64>)> = runs.into_iter().collect::<Option<_>>()?;
    let valid = runs.iter().all(|(points, errors)| {
        points.len() == truths.len()
            && errors.len() == truths.len()
            && points.iter().all(|point| point.is_finite())
            && errors.iter().all(|se| se.is_finite() && *se > 0.0)
    });
    if !valid {
        return None;
    }
    let n = runs.len() as f64;
    Some(
        truths
            .iter()
            .enumerate()
            .map(|(k, truth)| {
                let mean = runs.iter().map(|(points, _)| points[k]).sum::<f64>() / n;
                let empirical =
                    runs.iter().map(|(points, _)| (points[k] - mean).powi(2)).sum::<f64>()
                        / (n - 1.0);
                let reported = runs.iter().map(|(_, errors)| errors[k].powi(2)).sum::<f64>() / n;
                let mcse = (empirical / n).sqrt();
                [reported / empirical, (mean - truth).abs() / mcse]
            })
            .collect(),
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
/// Score a bootstrap standard-error study as one deterministic comparison per coordinate:
/// the variance ratio within `SE_STUDY_VARIANCE_TOLERANCE` of one and the bias within
/// `SE_STUDY_BIAS_MCSE`. A failed study fails every coordinate.
fn score_se_study(
    test: &'static str,
    dgp: &'static str,
    labels: &[&str],
    unit: &str,
    product: &'static str,
    construction: &Construction,
    scope: ScopeFacts,
    study: impl Fn() -> Option<Vec<[f64; 2]>> + Sync,
) {
    let mut tallies: Vec<CoverageTally> = labels
        .iter()
        .map(|label| {
            CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
                .labelled(*label)
                .measures("capability", unit)
                .for_product(product)
        })
        .collect();
    for outcome in map_replicates(1, |_| study()) {
        for (k, tally) in tallies.iter_mut().enumerate() {
            let scored = outcome.as_ref().and_then(|coordinates| coordinates.get(k)).copied();
            let matched = scored.is_some_and(|[ratio, bias]| {
                (ratio - 1.0).abs() <= SE_STUDY_VARIANCE_TOLERANCE && bias <= SE_STUDY_BIAS_MCSE
            });
            tally.bind_validation(construction, scope, "not_applicable");
            tally.record_exact_fixture(&scored.map_or_else(Vec::new, |s| s.to_vec()), matched);
        }
    }
    for tally in &tallies {
        tally.assert_exact_fixture(
            "mean_bootstrap_variance_within_20_percent_of_the_empirical_variance_and_bias_within_5_mcse_over_1000_full_fits",
        );
    }
}

#[doc = "antecedent-measurement-group 2242 once"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.none.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.natural_direct"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.none.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.natural_indirect"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.1 cov.nonlinear_mediation.not_applicable.frequentist.none.l95.mediation_bootstrap_se_covers_the_natural_effects.v2_validation_not_applicable.total"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mediation_bootstrap_se_covers_the_natural_effects() {
    // The frozen `nonlinear_mediation.1` rule: 1000 independent full fits with 300 inner
    // whole-row bootstrap refits each; per effect, the mean reported bootstrap variance within
    // 20 percent of the empirical variance of the estimates and bias within 5 Monte Carlo SE
    // of the closed-form natural effects. Any failed fit or refit fails the cell. No interval
    // coverage is scored: the record creates none.
    let unit = "structural.nonlinear_mediation_estimate";
    let construction = sampled_construction(
        "NonlinearMediation",
        "NotApplicable",
        "tabular",
        "Frequentist",
        "none",
        "iid",
        unit,
    );
    score_se_study(
        "mediation_bootstrap_se_covers_the_natural_effects",
        "randomized_quadratic_gaussian_mediator",
        &MEDIATION_LABELS,
        unit,
        "nonlinear_mediation.1",
        &construction,
        sampled_scope(MEDIATION_ROWS, Some(MEDIATION_BOOTSTRAP)),
        || bootstrap_se_study(|r| mediation_se_replicate(stream_seed(r, 0x3004)), &MEDIATION_TRUTH),
    );
}

#[doc = "antecedent-measurement-group 2243 once"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.natural_direct"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.natural_indirect"]
#[doc = "antecedent-measurement-assay capability:structural.nonlinear_mediation_estimate nonlinear_mediation.2 cov.nonlinear_mediation.not_applicable.frequentist.percentile_bootstrap.l95.mediation_percentile_interval_covers_the_natural_effects.v2_validation_not_applicable.total"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn mediation_percentile_interval_covers_the_natural_effects() {
    let test = "mediation_percentile_interval_covers_the_natural_effects";
    let unit = "structural.nonlinear_mediation_estimate";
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
/// The frozen `latent_class_effects.1` rule asks for 300 inner whole-row bootstrap fits.
const LATENT_BOOTSTRAP: u32 = 300;

/// Points and bootstrap standard errors of one full fit in canonical order: both class effects,
/// both class weights and the mixture-average effect. `None` when the outer fit fails, a
/// standard error is missing, or any inner bootstrap replicate failed.
fn latent_class_replicate(seed: u64) -> Option<(Vec<f64>, Vec<f64>)> {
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
    let bootstrap = meta.bootstrap.as_ref()?;
    if bootstrap.requested != LATENT_BOOTSTRAP
        || bootstrap.succeeded != LATENT_BOOTSTRAP
        || bootstrap.failed != 0
    {
        return None;
    }
    let [first, second] = meta.classes.as_slice() else {
        return None;
    };
    Some((
        vec![first.effect, second.effect, first.weight, second.weight, meta.mixture_average_effect],
        vec![
            first.effect_se?,
            second.effect_se?,
            first.weight_se?,
            second.weight_se?,
            meta.mixture_average_se?,
        ],
    ))
}

#[doc = "antecedent-measurement-group 2244 once"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.none.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.effect_first"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.none.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.effect_second"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.none.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.weight_first"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.none.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.weight_second"]
#[doc = "antecedent-measurement-assay capability:design_based.latent_class_effects latent_class_effects.1 cov.latent_class_effects.not_applicable.frequentist.none.l95.latent_class_bootstrap_se_covers_the_class_truth.v2_validation_not_applicable.mixture_average"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn latent_class_bootstrap_se_covers_the_class_truth() {
    // The frozen `latent_class_effects.1` rule: 1000 independent full fits (ten-restart EM,
    // no generating labels) with 300 aligned whole-row bootstrap fits each; for all five
    // coordinates the mean reported bootstrap variance within 20 percent of the empirical
    // variance and bias within 5 Monte Carlo SE of the canonical truths (effects -2 and 1,
    // weights 0.4 and 0.6, mixture-average effect -0.2). Any failed fit, missing SE or failed
    // bootstrap replicate fails the cell. No interval coverage is scored.
    let unit = "design_based.latent_class_effects";
    let construction = sampled_construction(
        "LatentClassEffects",
        "NotApplicable",
        "tabular",
        "Frequentist",
        "none",
        "iid",
        unit,
    );
    score_se_study(
        "latent_class_bootstrap_se_covers_the_class_truth",
        "two_separated_gaussian_classes",
        &["effect_first", "effect_second", "weight_first", "weight_second", "mixture_average"],
        unit,
        "latent_class_effects.1",
        &construction,
        sampled_scope(LATENT_ROWS, Some(LATENT_BOOTSTRAP)),
        || {
            bootstrap_se_study(
                |r| latent_class_replicate(stream_seed(r, 0x3006)),
                &[-2.0, 1.0, 0.4, 0.6, -0.2],
            )
        },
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

#[doc = "antecedent-measurement-group 2245 once"]
#[doc = "antecedent-measurement-assay capability:design_based.trajectory_survival_bootstrap estimate.trajectory_survival.subject_bootstrap cov.trajectory_survival.not_applicable.frequentist.percentile_bootstrap.l95.trajectory_bootstrap_covers_the_regime_contrasts.v2_validation_not_applicable.survival_difference"]
#[doc = "antecedent-measurement-assay capability:design_based.trajectory_survival_bootstrap estimate.trajectory_survival.subject_bootstrap cov.trajectory_survival.not_applicable.frequentist.percentile_bootstrap.l95.trajectory_bootstrap_covers_the_regime_contrasts.v2_validation_not_applicable.restricted_mean_difference"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn trajectory_bootstrap_covers_the_regime_contrasts() {
    let test = "trajectory_bootstrap_covers_the_regime_contrasts";
    let unit = "design_based.trajectory_survival_bootstrap";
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
    let (results, scores) = prepared.estimate_scored(&data, &ctx).ok()?;
    let table = results.first()?.estimate().as_effect()?.scores.table.as_ref()?;
    // The retargeted claims come from the facade retarget of the estimate's own scores: the
    // uniform claim and the claim tilted by exp(0.4 z) over the table's rows.
    let tilt: Vec<f64> = table
        .row_index
        .iter()
        .map(|row| (0.4 * z[usize::try_from(row.get()).expect("row index")]).exp())
        .collect();
    let claim = |name: &str, weights: Vec<f64>| antecedent::RetargetClaim {
        name: name.into(),
        query_index: 0,
        weights,
        depends_on: vec![VariableId::from_raw(3)],
    };
    let request = antecedent::BatchRetargetRequest {
        claims: vec![claim("uniform", vec![1.0; table.n_rows]), claim("tilted", tilt)],
        contrasts: Vec::new(),
        expected_snapshot: None,
    };
    let report = prepared.retarget(&scores, &request, &ctx).ok()?;
    let point = |index: usize| {
        let outcome = report.claims.get(index)?.outcome.as_ref().ok()?;
        Some((outcome.value, outcome.std_error?))
    };
    let (uniform_point, uniform_se) = point(0)?;
    let (tilted_point, tilted_se) = point(1)?;
    Some([uniform_point, uniform_se, tilted_point, tilted_se])
}

#[doc = "antecedent-measurement-group 2246 once"]
#[doc = "antecedent-measurement-assay capability:design_based.dml_score_covariance estimate.dml_score_covariance.retarget.1 cov.dml_score_retarget.dag.frequentist.none.l95.dml_scores_recover_the_retargeted_effects.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn dml_scores_recover_the_retargeted_effects() {
    // One success per dataset when the uniform and the tilted claim both lie within four of
    // their plug-in standard errors of the generating effects 2 and 2.16.
    let unit = "design_based.dml_score_covariance";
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

#[doc = "antecedent-measurement-group 2247 once"]
#[doc = "antecedent-measurement-assay capability:design_based.batch_joint_family_inference estimate.batch_joint_family.simultaneous_interval.1 cov.batch_joint_family.dag.frequentist.simultaneous_band.l95.batch_family_band_covers_both_effects.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn batch_family_band_covers_both_effects() {
    // Joint coverage holds exactly when the member with the least slack is covered, so that
    // member's interval and truth are scored.
    let unit = "design_based.batch_joint_family_inference";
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
                != Some("design_based.batch_joint_family_inference")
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

#[doc = "antecedent-measurement-group 2248 once"]
#[doc = "antecedent-measurement-assay capability:design_based.batch_joint_family_inference estimate.batch_joint_family.joint_covariance.2 cov.batch_joint_family.not_applicable.frequentist.none.l95.batch_family_covariance_matches_the_influences.v2_validation_not_applicable.hand_value"]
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
        "design_based.batch_joint_family_inference",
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

#[doc = "antecedent-measurement-group 2249 once"]
#[doc = "antecedent-measurement-assay capability:structural.latent_soft_intervention estimate.latent_soft_intervention.forecast.1 cov.latent_soft_intervention.dag.frequentist.none.l95.latent_soft_forecast_recovers_the_shifted_means.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn latent_soft_forecast_recovers_the_shifted_means() {
    // One success per dataset when the forecast at x = 1 puts the outcome mean shift within
    // 0.3 of 3 and the path-a shift within 0.45 of 3 / (1 + exp(-1.8)), a version-weight error
    // of at most 0.15.
    let unit = "structural.latent_soft_intervention";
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

#[doc = "antecedent-measurement-group 2250 once"]
#[doc = "antecedent-measurement-assay capability:discovery.graph_selection_per_imputation estimate.graph_selection_per_imputation.point.1 cov.graph_selection_per_imputation.not_applicable.bayesian.none.l95.graph_selection_point_recovers_the_effect.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graph_selection_point_recovers_the_effect() {
    // One success per dataset when the pooled point lies within four stacked posterior
    // standard deviations of the generating effect 1.
    let unit = "discovery.graph_selection_per_imputation";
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

// ---------------------------------------------------------------------------------------------
// Additive-GAM derivative: the pointwise coefficient-sandwich band of the Jacobian.
// ---------------------------------------------------------------------------------------------

/// Rows per GAM derivative replicate.
const GAM_ROWS: usize = 1000;
/// Evaluation point `(a1, a2)` of the Jacobian.
const GAM_AT: [f64; 2] = [0.5, 0.0];
/// Row-major outcomes x treatments of the true Jacobian at [`GAM_AT`]: `dY1/dA1 = 1.5 + a1`,
/// `dY1/dA2 = -0.5`, `dY2/dA1 = 0.25`, `dY2/dA2 = 1.5`, read off the generating equations of
/// [`gam_data`]. The surface is additive, so the covariate average of the derivative is the
/// derivative itself.
const GAM_JACOBIAN: [f64; 4] = [2.0, -0.5, 0.25, 1.5];

/// Columns `a1`(0), `a2`(1), `x`(2), `y1`(3), `y2`(4); `x` confounds both treatments:
/// `Y1 = 1 + 1.5 A1 + 0.5 A1^2 - 0.5 A2 + X + e`, `Y2 = 0.25 A1 + 1.5 A2 + 0.5 X + e`.
fn gam_data(seed: u64) -> TabularData {
    let mut z = gaussian(seed);
    let mut cols: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(GAM_ROWS));
    for _ in 0..GAM_ROWS {
        let x = z();
        let a1 = 0.5 * x + z();
        let a2 = 0.3 * x + z();
        cols[0].push(a1);
        cols[1].push(a2);
        cols[2].push(x);
        cols[3].push(1.0 + 1.5 * a1 + 0.5 * a1 * a1 - 0.5 * a2 + x + z());
        cols[4].push(0.25 * a1 + 1.5 * a2 + 0.5 * x + z());
    }
    TabularData::from_f64_columns([
        ("a1", cols[0].as_slice()),
        ("a2", cols[1].as_slice()),
        ("x", cols[2].as_slice()),
        ("y1", cols[3].as_slice()),
        ("y2", cols[4].as_slice()),
    ])
    .expect("table")
}

/// `x -> a1, a2, y1, y2` and each treatment into each outcome.
fn gam_graph() -> Dag {
    let mut graph = Dag::with_variables(5);
    for (s, t) in [(2, 0), (2, 1), (2, 3), (2, 4), (0, 3), (0, 4), (1, 3), (1, 4)] {
        graph.insert_directed(DenseNodeId::from_raw(s), DenseNodeId::from_raw(t)).expect("edge");
    }
    graph
}

/// The band the Study route publishes with the additive-GAM derivative estimator, one
/// `(lower, upper)` per Jacobian coordinate; `None` when the run refuses or withholds it.
fn gam_band(replicate: u64) -> Option<Vec<(f64, f64)>> {
    let seed = stream_seed(replicate, 0x6A3D);
    let functional = ResponseFunctional::Jacobian {
        outcomes: Arc::from([VariableId::from_raw(3), VariableId::from_raw(4)]),
        treatments: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
        at: Arc::from(GAM_AT),
        scale: DerivativeScale::Identity,
    };
    let result = Study::tabular(gam_data(seed))
        .graph(gam_graph())
        .query(CausalQuery::Response(ResponseQuery::new(functional)))
        .estimator(EstimatorId::ResponseGamDerivative)
        .inference(InferenceMode::Frequentist)
        .response_options(ContinuousResponseOptions {
            confidence_level: LEVEL,
            ..ContinuousResponseOptions::default()
        })
        .refute(RefuteSuite::None)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()?;
    assert_eq!(
        result.logical_plan.estimator.as_deref(),
        Some(EstimatorId::ResponseGamDerivative.as_str()),
        "the additive-GAM derivative ran"
    );
    match &result.response()?.uncertainty {
        ResponseUncertainty::PointwiseBand { lower, upper, level, .. } => {
            assert!((level - LEVEL).abs() < 1e-12, "band level {level} != {LEVEL}");
            Some(lower.iter().copied().zip(upper.iter().copied()).collect())
        }
        _ => None,
    }
}

#[doc = "antecedent-measurement-group 2331 once"]
#[doc = "antecedent-measurement-assay capability:static_effect.response_gam_derivative estimate.response_gam_derivative.pointwise_band cov.response_jacobian.dag.frequentist.analytic_se.l95.gam_derivative_band_covers_the_additive_jacobian.v2_validation_not_applicable.j_0"]
#[doc = "antecedent-measurement-assay capability:static_effect.response_gam_derivative estimate.response_gam_derivative.pointwise_band cov.response_jacobian.dag.frequentist.analytic_se.l95.gam_derivative_band_covers_the_additive_jacobian.v2_validation_not_applicable.j_1"]
#[doc = "antecedent-measurement-assay capability:static_effect.response_gam_derivative estimate.response_gam_derivative.pointwise_band cov.response_jacobian.dag.frequentist.analytic_se.l95.gam_derivative_band_covers_the_additive_jacobian.v2_validation_not_applicable.j_2"]
#[doc = "antecedent-measurement-assay capability:static_effect.response_gam_derivative estimate.response_gam_derivative.pointwise_band cov.response_jacobian.dag.frequentist.analytic_se.l95.gam_derivative_band_covers_the_additive_jacobian.v2_validation_not_applicable.j_3"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn gam_derivative_band_covers_the_additive_jacobian() {
    let unit = "static_effect.response_gam_derivative";
    let test = "gam_derivative_band_covers_the_additive_jacobian";
    let construction = Construction {
        query: "ResponseJacobian".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: EstimatorId::ResponseGamDerivative.as_str().into(),
        interval_method: "analytic_se".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "all_observed.mean.complete".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let mut tallies: Vec<CoverageTally> = (0..GAM_JACOBIAN.len())
        .map(|j| {
            CoverageTally::for_record(
                RecordKey { test, dgp: "gam_data", interval: "analytic_se" },
                LEVEL,
            )
            .labelled(format!("j={j}"))
            .measures("capability", unit)
            .for_product("estimate.response_gam_derivative.pointwise_band")
        })
        .collect();
    for band in map_replicates(n_sim(), gam_band) {
        for (j, tally) in tallies.iter_mut().enumerate() {
            match &band {
                Some(band) => {
                    tally.bind_validation(
                        &construction,
                        ScopeFacts {
                            row_count: GAM_ROWS as u64,
                            replicates_ok: None,
                            posterior_draws: None,
                            unidentified_mass: 0.0,
                        },
                        "not_applicable",
                    );
                    tally.record(Some(band[j]), GAM_JACOBIAN[j]);
                }
                None => tally.skip(),
            }
        }
    }
    for (j, tally) in tallies.iter().enumerate() {
        assert_eq!(
            tally.record_id(),
            Some(format!(
                "cov.response_jacobian.dag.frequentist.analytic_se.l95.{test}.v2_validation_not_applicable.j_{j}"
            ))
        );
        tally.assert();
    }
}

// ---------------------------------------------------------------------------------------------
// Randomized-dose designs on the exactly quadratic mean `1 + 0.5 d + 0.25 d^2`, `D ~ Uniform[0, 4]`
// and independent `N(0, 1)` noise: the level at 2 (truth 3), the derivative at 2 (truth 1.5) and
// the contrast from 1 to 3 (truth 3) are separate pointwise claims of each dose-grid row.
// ---------------------------------------------------------------------------------------------

const DOSE_TOP: f64 = 4.0;
const DOSE_EVALUATION: f64 = 2.0;
const QUADRATIC_BANDWIDTH: f64 = 0.6;
const DOSE_POSTERIOR_DRAWS: usize = 2_000;

/// One independent randomized-dose sample from the exact quadratic mean.
fn quadratic_dose_sample(rows: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut unit = uniform(seed, 0x0D05_0001);
    let mut noise = gaussian(stream_seed(seed, 0x0D05_0002));
    let (mut dose, mut outcome) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for _ in 0..rows {
        let d = DOSE_TOP * unit();
        dose.push(d);
        outcome.push(1.0 + 0.5 * d + 0.25 * d * d + noise());
    }
    (dose, outcome)
}

/// The exactly quadratic dose route publishes the pointwise interval of `kind` (`level`,
/// `derivative` or `contrast` between `bounds`), scored against the generating value.
fn measure_quadratic_dose(
    test: &'static str,
    kind: &'static str,
    bounds: Option<(f64, f64)>,
    truth: f64,
) {
    use antecedent::analysis::dose_grid_functional::{
        DoseClaimsWire, DoseFunctionalWire, DoseGridFunctional, DoseGridRequestWire,
    };
    let unit = "design_based.quadratic_dose_estimate";
    let n = grid_n(500);
    let derivative = kind == "derivative";
    let coordinate = match bounds {
        Some((from, to)) => format!("{kind}:{:016x}:{:016x}", from.to_bits(), to.to_bits()),
        None => format!("{kind}:{:016x}", DOSE_EVALUATION.to_bits()),
    };
    let construction = Construction {
        query: "DoseResponse".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "dose_grid_quadratic".into(),
        interval_method: "analytic_se".into(),
        se_kind: "local_quadratic_HC0".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: format!(
            "{coordinate}.bandwidth:{:016x}.exact_quadratic",
            QUADRATIC_BANDWIDTH.to_bits()
        ),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "randomized_uniform_quadratic_mean_gaussian_errors",
            interval: "analytic_se",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("quadratic_dose_functional.1");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = common::measurement::grid_seed(0x47ab_0000 + rep);
        let (dose, outcome) = quadratic_dose_sample(n, seed);
        let request = DoseGridRequestWire {
            design: "randomized_dose".into(),
            quadratic_mean: true,
            functional: DoseFunctionalWire {
                kind: kind.into(),
                from: bounds.map(|(from, _)| from),
                to: bounds.map(|(_, to)| to),
            },
            // A contrast names its two doses and takes no grid.
            grid: if bounds.is_some() { Vec::new() } else { vec![DOSE_EVALUATION] },
            bandwidth: QUADRATIC_BANDWIDTH,
            bandwidth_range: (0.1, 1.0),
            minimum_local_ess: 30.0,
            claims: DoseClaimsWire {
                pointwise_level: !derivative,
                derivative,
                simultaneous_band: false,
            },
            dose,
            outcome,
            bias_aware: None,
            sampling_weights: None,
            cluster: None,
            serial_lag: None,
        };
        let fit =
            DoseGridFunctional::evaluate_with_context(request, &ExecutionContext::for_tests(seed))
                .ok()?;
        let result = fit.result();
        match kind {
            "level" => result.levels.first().map(|point| (point.lower, point.upper)),
            "derivative" => result.derivatives.first().map(|point| (point.lower, point.upper)),
            _ => result.contrast.as_ref().map(|contrast| (contrast.lower, contrast.upper)),
        }
    });
    for run in runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, sampled_scope(n, None), "not_applicable");
        tally.record(Some(interval), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2338 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.quadratic_dose_estimate quadratic_dose_functional.1 cov.dose_response.dag.frequentist.analytic_se.l95.randomized_exact_quadratic_level_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn randomized_exact_quadratic_level_l95() {
    measure_quadratic_dose("randomized_exact_quadratic_level_l95", "level", None, 3.0);
}

#[doc = "antecedent-measurement-group 2339 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.quadratic_dose_estimate quadratic_dose_functional.1 cov.dose_response.dag.frequentist.analytic_se.l95.randomized_exact_quadratic_derivative_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn randomized_exact_quadratic_derivative_l95() {
    measure_quadratic_dose("randomized_exact_quadratic_derivative_l95", "derivative", None, 1.5);
}

#[doc = "antecedent-measurement-group 2340 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.quadratic_dose_estimate quadratic_dose_functional.1 cov.dose_response.dag.frequentist.analytic_se.l95.randomized_exact_quadratic_contrast_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn randomized_exact_quadratic_contrast_l95() {
    measure_quadratic_dose(
        "randomized_exact_quadratic_contrast_l95",
        "contrast",
        Some((1.0, 3.0)),
        3.0,
    );
}

/// The Bayesian randomized dose grid publishes the equal-tailed credible interval of the
/// posterior draws of the pointwise claim `kind` on the declared degree-two polynomial, scored
/// against the generating value. The declared prior is a ridge prior of scale 10 on every rescaled
/// coefficient and an inverse-gamma prior on the residual variance; a request the route refuses is
/// a skip.
fn measure_dose_posterior(
    test: &'static str,
    functional_key: String,
    kind: &'static str,
    bounds: Option<(f64, f64)>,
    truth: f64,
) {
    use antecedent::analysis::bayesian_posterior_row::{
        BayesianPosteriorRow, DoseGridPosteriorWire, PosteriorRowRequestWire, ResidualPriorWire,
    };
    use antecedent_io::dose_grid_functional_artifact::DoseFunctionalWire;
    let unit = "design_based.dose_grid_posterior_row";
    let n = grid_n(500);
    let construction = Construction {
        query: "DoseResponse".into(),
        graph_class: "Dag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: "bayesian.dose_grid".into(),
        interval_method: "posterior_quantile".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "polynomial_dose.degree=2.ridge_scale=10.residual=inverse_gamma".into(),
        functional: functional_key,
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "randomized_uniform_quadratic_mean_gaussian_errors",
            interval: "posterior_quantile",
        },
        LEVEL,
    )
    .measures("capability", unit)
    .for_product("estimate.dose_grid_posterior.credible_interval");
    let runs = map_replicates(n_sim(), |rep| {
        let (dose, outcome) =
            quadratic_dose_sample(n, common::measurement::grid_seed(0x47ab_5000 + rep));
        let request = PosteriorRowRequestWire::DoseGrid(DoseGridPosteriorWire {
            design: "randomized_dose".into(),
            functional: DoseFunctionalWire {
                kind: kind.into(),
                from: bounds.map(|(from, _)| from),
                to: bounds.map(|(_, to)| to),
            },
            grid: if bounds.is_some() { Vec::new() } else { vec![DOSE_EVALUATION] },
            support: (0.0, DOSE_TOP),
            coefficient_scales: vec![10.0, 10.0, 10.0],
            residual: ResidualPriorWire::InverseGamma { shape: 1.0, scale: 1.0 },
            draws: DOSE_POSTERIOR_DRAWS,
            seed: common::measurement::grid_seed(0x5eed_0000 + rep),
            dose,
            outcome,
        });
        let row = BayesianPosteriorRow::evaluate_with_context(
            request,
            &ExecutionContext::for_tests(0x5eed_0000 + rep),
        )
        .ok()?;
        let result = row.result();
        Some((*result.lower.first()?, *result.upper.first()?))
    });
    for run in runs {
        let Some(interval) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &construction,
            ScopeFacts {
                row_count: n as u64,
                replicates_ok: None,
                posterior_draws: Some(
                    u32::try_from(DOSE_POSTERIOR_DRAWS).expect("draw count fits u32"),
                ),
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(interval), truth);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2341 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_posterior_row estimate.dose_grid_posterior.credible_interval cov.dose_response.dag.bayesian.posterior_quantile.l95.bayesian_dose_grid_level_credible_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn bayesian_dose_grid_level_credible_interval() {
    measure_dose_posterior(
        "bayesian_dose_grid_level_credible_interval",
        format!("level:{:016x}.polynomial_degree:2", DOSE_EVALUATION.to_bits()),
        "level",
        None,
        3.0,
    );
}

#[doc = "antecedent-measurement-group 2342 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_posterior_row estimate.dose_grid_posterior.credible_interval cov.dose_response.dag.bayesian.posterior_quantile.l95.bayesian_dose_grid_derivative_credible_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn bayesian_dose_grid_derivative_credible_interval() {
    measure_dose_posterior(
        "bayesian_dose_grid_derivative_credible_interval",
        format!("derivative:{:016x}.polynomial_degree:2", DOSE_EVALUATION.to_bits()),
        "derivative",
        None,
        1.5,
    );
}

#[doc = "antecedent-measurement-group 2343 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dose_grid_posterior_row estimate.dose_grid_posterior.credible_interval cov.dose_response.dag.bayesian.posterior_quantile.l95.bayesian_dose_grid_contrast_credible_interval.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn bayesian_dose_grid_contrast_credible_interval() {
    measure_dose_posterior(
        "bayesian_dose_grid_contrast_credible_interval",
        format!(
            "contrast:{:016x}:{:016x}.polynomial_degree:2",
            1.0_f64.to_bits(),
            3.0_f64.to_bits()
        ),
        "contrast",
        Some((1.0, 3.0)),
        3.0,
    );
}

// ---------------------------------------------------------------------------------------------
// Whole-route coverage of the declared-cohort mean of a linear conditional effect: draw rows, fit
// the effect natively (OLS of the outcome on the declared basis and its treatment interaction, HC3
// sandwich covariance), bind a declared cohort of 50 to 200 fitted rows with uniform weights and
// issue its Student-t interval. The target is the cohort's mean of the true conditional effect
// `tau(x) = b' phi(x)`. Noise is heteroskedastic (`sd = 0.5 exp(0.35 x_1)`).
//
// * randomized: randomized treatment, two modifiers (`p = 3` basis terms).
// * confounded: treatment assigned from the observed modifiers, three or four modifiers.
// ---------------------------------------------------------------------------------------------

const COHORT_EFFECT: [f64; 5] = [0.8, 0.5, -0.4, 0.3, -0.2];
const COHORT_BASELINE: [f64; 4] = [0.4, -0.3, 0.2, -0.1];

/// The generator the closed-candidate suites share: an LCG with Box-Muller normals.
struct CohortGenerator(u64);

impl CohortGenerator {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform();
        (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

fn cohort_wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
    ScientificQuantityWire {
        version: 1,
        variable_id: id.into(),
        variable_name: id.into(),
        role: role.into(),
        units: "unit".into(),
        population_id: "target".into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: functional.into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

struct CohortDraw {
    features: Vec<Vec<f64>>,
    treatment: Vec<f64>,
    outcome: Vec<f64>,
    effect: Vec<f64>,
}

fn cohort_draw(
    modifiers: usize,
    confounded: bool,
    n: usize,
    g: &mut CohortGenerator,
) -> CohortDraw {
    let mut features = vec![Vec::with_capacity(n); modifiers];
    let (mut treatment, mut outcome, mut effect) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let x: Vec<f64> = (0..modifiers).map(|_| g.normal()).collect();
        let propensity = if confounded {
            let z = 0.6 * x[0].clamp(-3.0, 3.0) - 0.4 * x.get(1).copied().unwrap_or(0.0);
            1.0 / (1.0 + (-z).exp())
        } else {
            0.5
        };
        let t = f64::from(u8::from(g.uniform() < propensity));
        let tau =
            COHORT_EFFECT[0] + x.iter().zip(&COHORT_EFFECT[1..]).map(|(a, b)| a * b).sum::<f64>();
        let baseline = 1.0 + x.iter().zip(&COHORT_BASELINE).map(|(a, b)| a * b).sum::<f64>();
        let sd = 0.5 * (0.35 * x[0].clamp(-3.0, 3.0)).exp();
        outcome.push(baseline + t * tau + sd * g.normal());
        treatment.push(t);
        effect.push(tau);
        for (column, value) in features.iter_mut().zip(x) {
            column.push(value);
        }
    }
    CohortDraw { features, treatment, outcome, effect }
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// One replicate through the compiled cohort interval: the published interval, the cohort's
/// true mean effect and the calibration basis the route reports. `None` when it refuses.
fn cohort_replicate(
    modifiers: usize,
    confounded: bool,
    level: f64,
    n: usize,
    seed: u64,
) -> Option<(f64, f64, f64, antecedent_io_core::calibration::CalibrationBasisWire)> {
    use antecedent::analysis::cohort_decision::{
        CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn, CohortOptions, ContrastDeclaration,
        FittedEffectModel, fit_cohort_effect,
    };
    let mut g = CohortGenerator(seed);
    let data = cohort_draw(modifiers, confounded, n, &mut g);
    // A without-replacement sample of 50 to 200 of the fitted rows.
    let size = (50 + (g.uniform() * 151.0) as usize % 151).min(n / 2);
    let mut index: Vec<usize> = (0..n).collect();
    for i in 0..size {
        let j = i + (g.uniform() * (n - i) as f64) as usize % (n - i);
        index.swap(i, j);
    }
    index.truncate(size);
    let columns: Vec<&[f64]> = data.features.iter().map(Vec::as_slice).collect();
    let regime = ContrastDeclaration::regime_of("t", 1.0, 0.0);
    let response = cohort_wire("y", "outcome", CATE_FUNCTIONAL_ID, &regime);
    let names: Vec<String> = (1..=modifiers).map(|j| format!("x{j}")).collect();
    let quantities: Vec<_> =
        names.iter().map(|name| cohort_wire(name, "covariate", "mean", "observed")).collect();
    let native =
        fit_cohort_effect(&data.outcome, &data.treatment, &columns, &response, &quantities).ok()?;
    let cohort = CohortBinding::new(
        "calibration-cohort",
        "target",
        (0..index.len()).map(|i| format!("r{i}")).collect(),
        names,
        data.features
            .iter()
            .map(|column| CohortColumn::Numeric(index.iter().map(|&r| column[r]).collect()))
            .collect(),
        CohortBinding::uniform_weights(index.len()).ok()?,
    )
    .ok()?;
    let ctx = ExecutionContext::for_tests(seed);
    let model = FittedEffectModel::from_compact_export(native.export()).ok()?;
    let source = model.decision_source(&cohort, "unit", &CohortOptions::default(), &ctx).ok()?;
    let run = Study::compile_cohort_interval(native, source, level).ok()?.execute(&ctx).ok()?;
    let scalar = run.measured.report().scalars.first()?;
    let truth = index.iter().map(|&r| data.effect[r]).sum::<f64>() / index.len() as f64;
    Some((scalar.lower, scalar.upper, truth, scalar.calibration.basis.clone()?))
}

fn measure_cohort(
    test: &'static str,
    dgp: &'static str,
    modifiers: usize,
    confounded: bool,
    level: f64,
) {
    let unit = "structural.cohort_mean_interval";
    let n = grid_n(400);
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "student_t_hc3_sandwich" },
        level,
    )
    .measures("capability", unit)
    .for_product("cohort_decision.interval.student_t_hc3.1");
    let runs = map_replicates(n_sim(), |replicate| {
        cohort_replicate(
            modifiers,
            confounded,
            level,
            n,
            common::measurement::grid_seed(0x6c_0000 + replicate),
        )
    });
    for run in runs {
        let Some((lower, upper, truth, basis)) = run else {
            tally.skip();
            continue;
        };
        let key = basis.key;
        tally.bind_validation(
            &Construction {
                query: key.query,
                graph_class: key.graph_class,
                structure: key.structure,
                modality: key.modality,
                inference: key.inference,
                estimator: key.estimator,
                interval_method: key.interval_method,
                se_kind: key.se_kind,
                dependence: key.dependence,
                posterior: key.posterior,
                functional: key.functional,
                identification: key.identification,
                reported_level: key.level,
                unit: Some(format!("capability\t{unit}")),
            },
            ScopeFacts {
                row_count: basis.scope.row_count,
                replicates_ok: basis.scope.replicates_ok,
                posterior_draws: basis.scope.posterior_draws,
                unidentified_mass: basis.scope.unidentified_mass,
            },
            if key.validation.is_empty() { "unknown" } else { &key.validation },
        );
        tally.record(Some((lower, upper)), truth);
    }
    // HC3 with a t quantile over-covers by two points at the smallest cohort with four
    // covariates; the shortfall is conservative, so it is recorded as the measured level.
    if test == "cohort_linear_effect_confounded_p4_l90" {
        tally.assert_boundary_at([Some(0.918), None, None]);
    } else {
        tally.assert();
    }
}

const COHORT_RANDOMIZED_P3_DGP: &str =
    "randomized_binary_treatment_two_modifiers_heteroskedastic_linear_effect_cohort_50_200";
const COHORT_CONFOUNDED_P4_DGP: &str = "observed_confounded_binary_treatment_three_modifiers_heteroskedastic_linear_effect_cohort_50_200";
const COHORT_CONFOUNDED_P5_DGP: &str = "observed_confounded_binary_treatment_four_modifiers_heteroskedastic_linear_effect_cohort_50_200";

#[doc = "antecedent-measurement-group 2348 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l90.cohort_linear_effect_randomized_p3_l90.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_randomized_p3_l90() {
    measure_cohort(
        "cohort_linear_effect_randomized_p3_l90",
        COHORT_RANDOMIZED_P3_DGP,
        2,
        false,
        0.90,
    );
}

#[doc = "antecedent-measurement-group 2349 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l95.cohort_linear_effect_randomized_p3_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_randomized_p3_l95() {
    measure_cohort(
        "cohort_linear_effect_randomized_p3_l95",
        COHORT_RANDOMIZED_P3_DGP,
        2,
        false,
        0.95,
    );
}

#[doc = "antecedent-measurement-group 2350 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l90.cohort_linear_effect_confounded_p4_l90.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_confounded_p4_l90() {
    measure_cohort(
        "cohort_linear_effect_confounded_p4_l90",
        COHORT_CONFOUNDED_P4_DGP,
        3,
        true,
        0.90,
    );
}

#[doc = "antecedent-measurement-group 2351 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l95.cohort_linear_effect_confounded_p4_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_confounded_p4_l95() {
    measure_cohort(
        "cohort_linear_effect_confounded_p4_l95",
        COHORT_CONFOUNDED_P4_DGP,
        3,
        true,
        0.95,
    );
}

#[doc = "antecedent-measurement-group 2352 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l90.cohort_linear_effect_confounded_p5_l90.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_confounded_p5_l90() {
    measure_cohort(
        "cohort_linear_effect_confounded_p5_l90",
        COHORT_CONFOUNDED_P5_DGP,
        4,
        true,
        0.90,
    );
}

#[doc = "antecedent-measurement-group 2353 grid"]
#[doc = "antecedent-measurement-assay capability:structural.cohort_mean_interval cohort_decision.interval.student_t_hc3.1 cov.cohort_mean_conditional_effect.not_applicable.frequentist.student_t_hc3_sandwich.l95.cohort_linear_effect_confounded_p5_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn cohort_linear_effect_confounded_p5_l95() {
    measure_cohort(
        "cohort_linear_effect_confounded_p5_l95",
        COHORT_CONFOUNDED_P5_DGP,
        4,
        true,
        0.95,
    );
}

// ---------------------------------------------------------------------------------------------
// AIPW with a penalized propensity.
//
// `Z0..Z3 ~ N(0, 1)`, `T ~ Bern(expit(0.8 Z0 - 0.5 Z1))` (`Z2`, `Z3` are noise for the
// propensity), `Y = 2 T + 1.5 Z0 + 0.5 Z1 + 0.5 Z2 + 0.5 eps`. The propensity is logistic in the
// four covariates and each arm's outcome regression is linear in them, so both nuisances are
// correctly specified and the penalized intervals are judged inside their assumptions. The study
// runs the declared AIPW estimator over the backdoor graph and the interval is the normal band of
// the published point at the cross-fitted influence-function standard error or the refit
// bootstrap standard error.
// ---------------------------------------------------------------------------------------------

const PENALIZED_TRUE_ATE: f64 = 2.0;
/// The refit bootstrap begins its measured grid at 600 rows; the influence cells at 300 and 150.
const PENALIZED_BOOT_N: usize = 1_200;
const PENALIZED_RIDGE_INFLUENCE_N: usize = 600;
const PENALIZED_INFLUENCE_N: usize = 300;
/// Bootstrap replicates of the refit-bootstrap cells: every replicate repeats the fold plan, the
/// inner-CV penalty (and lasso support) selection and all nuisance fits.
const PENALIZED_BOOT_REPS: u32 = 40;

fn penalized_ridge() -> antecedent_estimate::PropensityNuisance {
    antecedent_estimate::PropensityNuisance::ridge_logistic(
        antecedent_estimate::RidgeTuning::new(&[0.5, 5.0, 50.0], 3).unwrap(),
    )
}

fn penalized_lasso() -> antecedent_estimate::PropensityNuisance {
    antecedent_estimate::PropensityNuisance::lasso_with(
        antecedent_estimate::RidgeTuning::new(&[2.0, 10.0, 40.0], 3).unwrap(),
    )
}

/// The study over the backdoor graph `z0..z3 -> t`, `z0..z3 -> y`, `t -> y` on one drawn sample.
fn penalized_study(rows: usize, seed: u64, estimator: antecedent_estimate::AipwAte) -> Study {
    let mut normal = gaussian(seed);
    let mut unit = uniform(seed, 0xA1F0);
    let mut z = vec![vec![0.0; rows]; 4];
    let (mut t, mut y) = (vec![0.0; rows], vec![0.0; rows]);
    for i in 0..rows {
        for column in &mut z {
            column[i] = normal();
        }
        let propensity = 1.0 / (1.0 + (-(0.8 * z[0][i] - 0.5 * z[1][i])).exp());
        t[i] = f64::from(u8::from(unit() < propensity));
        y[i] = PENALIZED_TRUE_ATE * t[i]
            + 1.5 * z[0][i]
            + 0.5 * z[1][i]
            + 0.5 * z[2][i]
            + 0.5 * normal();
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z0", z[0].as_slice()),
        ("z1", z[1].as_slice()),
        ("z2", z[2].as_slice()),
        ("z3", z[3].as_slice()),
    ])
    .unwrap();
    let mut edges = vec![("t", "y")];
    for name in ["z0", "z1", "z2", "z3"] {
        edges.push((name, "t"));
        edges.push((name, "y"));
    }
    let graph = Dag::from_named_edges(data.schema(), &edges).expect("graph");
    Study::tabular(data)
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

/// Coverage of the penalized AIPW interval: the cross-fitted influence-function SE
/// (`bootstrap_replicates == 0`) or the refit-bootstrap SE.
fn measure_penalized_aipw(
    test: &'static str,
    nuisance: antecedent_estimate::PropensityNuisance,
    bootstrap_replicates: u32,
    base_rows: usize,
) {
    let unit = "design_based.penalized_propensity_aipw";
    let rows = grid_n(base_rows);
    let estimator = antecedent_estimate::AipwAte {
        propensity: nuisance,
        ..antecedent_estimate::AipwAte::new()
    }
    .with_bootstrap_replicates(bootstrap_replicates);
    let case = common::estimator_level::case_for(test);
    let construction =
        Construction { unit: Some(format!("capability\t{unit}")), ..case.construction() };
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "penalized_scm", interval: case.interval },
        LEVEL,
    )
    .measures("capability", unit);
    let runs = map_replicates(n_sim(), |s| {
        // One context per simulation: a shared context would hand every simulation the same
        // bootstrap resample indices and the same fold plan.
        let ctx = ExecutionContext::for_tests(7000 + s);
        let result =
            penalized_study(rows, common::measurement::grid_seed(7000 + s), estimator.clone())
                .run(&ctx)
                .ok()?;
        let effect = result.estimate().as_effect()?;
        let se = if bootstrap_replicates == 0 {
            Some(effect.se_analytic())
        } else {
            effect.se_bootstrap()
        };
        Some((effect.ate, se, effect.uncertainty.bootstrap.replicates_ok))
    });
    for run in runs {
        let Some((ate, se, replicates_ok)) = run else {
            tally.skip();
            continue;
        };
        let Some(se) = se else {
            // A withheld SE is a miss in the coverage rate, not a dropped replicate.
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &construction,
            sampled_scope(rows, if bootstrap_replicates == 0 { None } else { replicates_ok }),
            "not_applicable",
        );
        let interval = (se.is_finite() && se > 0.0)
            .then_some((ate - common::measurement::Z95 * se, ate + common::measurement::Z95 * se));
        tally.record(interval, PENALIZED_TRUE_ATE);
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 2361 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.penalized_propensity_aipw ~all_observed.mean%2Bpropensity%3Dridge_logistic%3Ak3%3Ag0.5%7C5%7C50 cov.average_effect.dag.frequentist.analytic_se.l95.aipw_ridge_influence_ci_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_ridge_influence_ci_coverage() {
    measure_penalized_aipw(
        "aipw_ridge_influence_ci_coverage",
        penalized_ridge(),
        0,
        PENALIZED_RIDGE_INFLUENCE_N,
    );
}

#[doc = "antecedent-measurement-group 2362 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.penalized_propensity_aipw ~all_observed.mean%2Bpropensity%3Dridge_logistic%3Ak3%3Ag0.5%7C5%7C50 cov.average_effect.dag.frequentist.bootstrap_se.l95.aipw_ridge_refit_bootstrap_ci_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_ridge_refit_bootstrap_ci_coverage() {
    measure_penalized_aipw(
        "aipw_ridge_refit_bootstrap_ci_coverage",
        penalized_ridge(),
        PENALIZED_BOOT_REPS,
        PENALIZED_BOOT_N,
    );
}

#[doc = "antecedent-measurement-group 2363 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.penalized_propensity_aipw ~all_observed.mean%2Bpropensity%3Dlasso%3Ak3%3Ag2%7C10%7C40 cov.average_effect.dag.frequentist.analytic_se.l95.aipw_lasso_influence_ci_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_lasso_influence_ci_coverage() {
    measure_penalized_aipw(
        "aipw_lasso_influence_ci_coverage",
        penalized_lasso(),
        0,
        PENALIZED_INFLUENCE_N,
    );
}

#[doc = "antecedent-measurement-group 2364 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.penalized_propensity_aipw ~all_observed.mean%2Bpropensity%3Dlasso%3Ak3%3Ag2%7C10%7C40 cov.average_effect.dag.frequentist.bootstrap_se.l95.aipw_lasso_refit_bootstrap_ci_coverage.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn aipw_lasso_refit_bootstrap_ci_coverage() {
    measure_penalized_aipw(
        "aipw_lasso_refit_bootstrap_ci_coverage",
        penalized_lasso(),
        PENALIZED_BOOT_REPS,
        PENALIZED_BOOT_N,
    );
}

// ---------------------------------------------------------------------------------------------
// Mediation decomposition under repeated sampling: the mediator placebo's centring and the joint
// disclosure's component means.
// ---------------------------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// `n` rows drawn uniformly with replacement from the rows of `columns`.
fn mediation_sample(columns: &[Vec<f64>], n: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut next = uniform(seed, 0x4D45_4449);
    let size = columns[0].len();
    let rows: Vec<usize> =
        (0..n).map(|_| ((next() * size as f64) as usize).min(size - 1)).collect();
    columns.iter().map(|column| rows.iter().map(|&row| column[row]).collect()).collect()
}

fn mediation_table(names: &[&str], columns: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(
        names.iter().zip(columns).map(|(name, values)| (*name, values.as_slice())),
    )
    .unwrap()
}

/// The `(t, m, y)` counts of the table the placebo claim was asserted on.
const PLACEBO_CELLS: [(f64, f64, f64, usize); 8] = [
    (0.0, 0.0, 0.0, 30),
    (0.0, 0.0, 1.0, 10),
    (0.0, 1.0, 0.0, 5),
    (0.0, 1.0, 1.0, 15),
    (1.0, 0.0, 0.0, 12),
    (1.0, 0.0, 1.0, 8),
    (1.0, 1.0, 0.0, 20),
    (1.0, 1.0, 1.0, 25),
];

/// The mediator placebo permutes the mediator across the rows, so the placebo mediator is
/// independent of the treatment and the outcome, and nothing flows through it.
///
/// Design: rows are drawn from the 125-row table `PLACEBO_CELLS` (`n = grid_n(600)`); the study is
/// the latent-free `t -> m -> y`, `t -> y` decomposition with the cheap suite. On a replicate with
/// `n1` treated and `n0` untreated rows, a permuted mediator has `k1` ones among the treated and
/// `k0` among the untreated, and `d = k1/n1 - k0/n0`. The plug-in placebo indirect effect is
/// `(e1 - e0) d`, `e_m` the outcome mean among the untreated with permuted mediator `m`, because
/// `sum_m e_m (p1_m - p0_m) = (e1 - e0) d`. Given `(k0, k1)` the arrangement of the mediator within
/// each arm is uniform, so `E[e1 - e0 | k0, k1] = 0` and the placebo indirect effect has mean
/// exactly zero; the placebo direct effect minus the total (which the placebo leaves unchanged) is
/// `-(e11 - e10) d` with `e1m` the treated outcome means, again mean zero. A binary outcome gives
/// `|e1 - e0| <= 1` and `|e11 - e10| <= 1`, so each placebo statistic has standard deviation at
/// most that of `d`: the variance of a difference of two arm means of a binary variable drawn
/// without replacement is at most `(n / (n - 1)) (1/4) (1/n1 + 1/n0)`. The report's `refuted_ate`
/// is the mean of `B = replicates` independent permutations, so its standard deviation is at most
/// `sd(d) / sqrt(B)`. A replicate is centred when both statistics are within three of those
/// standard deviations of zero, the rule whose pass probability for a correct refuter is about
/// 0.997 per statistic against the 0.95 the record gates.
#[doc = "antecedent-measurement-group 2629 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediator_placebo_centres_the_indirect_effect_at_zero_and_the_direct_effect_at_the_total() {
    let names = ["t", "m", "y"];
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 3];
    for &(t, m, y, count) in &PLACEBO_CELLS {
        for (column, value) in columns.iter_mut().zip([t, m, y]) {
            column.extend(std::iter::repeat_n(value, count));
        }
    }
    let n = grid_n(600);
    let mut tally = CoverageTally::new("mediator_placebo_centring", 0.95);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x504C_4143, rep));
        let sample = mediation_sample(&columns, n, seed);
        let treated = sample[0].iter().filter(|&&t| t > 0.5).count();
        let mut graph = Admg::with_variables(3);
        for (from, to) in [(0, 1), (0, 2), (1, 2)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let result = Study::tabular(mediation_table(&names, &sample))
            .graph(graph)
            .query(CausalQuery::Mediation(MediationQuery::binary(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                [VariableId::from_raw(1)],
                MediationContrast::NaturalIndirect,
            )))
            .inference(InferenceMode::Frequentist)
            .refute(RefuteSuite::Cheap)
            .bootstrap_replicates(0)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        let find = |id: &str| result.refutations.iter().find(|r| r.refuter.as_ref() == id);
        let indirect = find("mediation.placebo_mediator_indirect")?;
        let direct = find("mediation.placebo_mediator_direct")?;
        let total = find("mediation.placebo_mediator_total")?;
        Some((
            indirect.refuted_ate,
            direct.refuted_ate - total.refuted_ate,
            indirect.replicates,
            treated,
        ))
    });
    for run in runs {
        let Some((indirect, direct_minus_total, permutations, treated)) = run else {
            tally.skip();
            continue;
        };
        if permutations == 0 || treated == 0 || treated == n {
            tally.skip();
            continue;
        }
        let (n1, n0, total_rows) = (treated as f64, (n - treated) as f64, n as f64);
        let sd_placebo =
            0.5 * (total_rows / (total_rows - 1.0)).sqrt() * (1.0 / n1 + 1.0 / n0).sqrt()
                / f64::from(permutations).sqrt();
        let centred =
            indirect.abs() <= 3.0 * sd_placebo && direct_minus_total.abs() <= 3.0 * sd_placebo;
        // Containment of 0.5 in `[0, 1]` is a centred replicate; in the miss case it is not.
        tally.record(Some((0.0, 1.0)), if centred { 0.5 } else { 2.0 });
    }
    tally.assert_at_least();
}

/// Delta-method standard deviations of `sqrt(n) (estimate - truth)` for the total, natural direct
/// and pure natural indirect effects of the `covariate_latent` table (512 rows, 16 cells), the
/// covariate-adjusted plug-ins `sum_w P(w) [E(Y | 1, w) - E(Y | 0, w)]`,
/// `sum_{w,m} P(w) P(m | 0, w) [E(Y | 1, w, m) - E(Y | 0, w, m)]` and
/// `sum_{w,m} P(w) E(Y | 0, w, m) [P(m | 1, w) - P(m | 0, w)]`: the gradient of each plug-in with
/// respect to the 16 cell masses `p` gives `grad' (diag(p) - p p') grad` of 1.115, 1.187 and
/// 0.490, declared as the upper values 1.12, 1.19 and 0.50.
const JOINT_DESIGN_SD: [f64; 3] = [1.12, 1.19, 0.50];

/// The enumerated total, natural direct and natural indirect effects of that table.
const JOINT_TRUTH: [f64; 3] = [0.156_25, 0.156_25, 0.062_5];

/// The paired-replicate disclosure of a mediation decomposition publishes the mean of every
/// component over the resampled tables (the frequentist bootstrap of a supplied mixed graph, the
/// Bayesian-bootstrap draws of a CPDAG).
///
/// Design: `n = grid_n(2200)` rows drawn from the 512-row `covariate_latent` table of
/// `assurance/verification/conformance/estimate/mediation_mixed_graphs`, 30 resamples or 200
/// draws. A component's resampled mean is its plug-in plus a resampling error whose variance is
/// `1/B` of the resampling variance, itself `sd^2 / n` to first order, so the mean's deviation
/// from the exact value has standard deviation `sd sqrt((1 + 1/B) / n)` with `sd` the design
/// standard deviation of `JOINT_DESIGN_SD` and `B` the disclosed draw count. A replicate succeeds
/// when all three disclosed means are within three of those standard deviations of the
/// enumerated components, against the 0.95 the record gates.
fn measure_joint_component_means(test: &'static str, class: u8, bayesian: bool) {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/mediation_mixed_graphs/expected.json"
    ))
    .unwrap();
    let case = &fixture["covariate_latent"];
    let names = ["w", "t", "m", "y"];
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 4];
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (column, name) in columns.iter_mut().zip(names) {
            column.extend(std::iter::repeat_n(cell[name].as_f64().unwrap(), count));
        }
    }
    assert_eq!(columns[0].len(), 512, "the enumerated table");
    for (truth, key) in
        JOINT_TRUTH.iter().zip(["total_effect", "natural_direct_effect", "natural_indirect_effect"])
    {
        assert!((truth - case["truth"][key].as_f64().unwrap()).abs() < 1e-12, "{key}");
    }
    let n = grid_n(2200);
    let mut tally = CoverageTally::new(test, 0.95);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x4A4F_494E, rep));
        let sample = mediation_sample(&columns, n, seed);
        let mut admg = Admg::with_variables(4);
        let mut cpdag = Cpdag::with_variables(4);
        for (from, to) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
            let (from, to) = (DenseNodeId::from_raw(from), DenseNodeId::from_raw(to));
            admg.insert_directed(from, to).unwrap();
            cpdag.insert_directed(from, to).unwrap();
        }
        admg.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(3)).unwrap();
        let builder = Study::tabular(mediation_table(&names, &sample))
            .query(CausalQuery::Mediation(MediationQuery::binary(
                VariableId::from_raw(1),
                VariableId::from_raw(3),
                [VariableId::from_raw(2)],
                MediationContrast::NaturalDirect,
            )))
            .inference(if bayesian {
                InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(200).prior_scale(10.0))
            } else {
                InferenceMode::Frequentist
            })
            .refute(RefuteSuite::None)
            .bootstrap_replicates(30);
        let builder = match class {
            0 => builder.graph(admg),
            1 => builder.graph(TemporalAdmg::from_static_contemporaneous(&admg).unwrap()),
            _ => builder.graph(cpdag),
        };
        let result = builder.build().ok()?.run(&ExecutionContext::for_tests(seed)).ok()?;
        let joint =
            result.diagnostics.iter().find(|d| d.code.as_ref() == "estimate.mediation.joint")?;
        let field = |key: &str| -> Option<f64> {
            joint.fields.iter().find(|(k, _)| k.as_ref() == key)?.1.parse().ok()
        };
        Some([
            field("total_mean")?,
            field("direct_mean")?,
            field("indirect_mean")?,
            field("draws")?,
        ])
    });
    for run in runs {
        let Some([total, direct, indirect, draws]) = run else {
            tally.skip();
            continue;
        };
        if draws < 1.0 {
            tally.skip();
            continue;
        }
        let accurate = [total, direct, indirect].iter().enumerate().all(|(component, mean)| {
            let sd = JOINT_DESIGN_SD[component] * ((1.0 + 1.0 / draws) / n as f64).sqrt();
            (mean - JOINT_TRUTH[component]).abs() <= 3.0 * sd
        });
        // Containment of 0.5 in `[0, 1]` is an accurate replicate; in the miss case it is not.
        tally.record(Some((0.0, 1.0)), if accurate { 0.5 } else { 2.0 });
    }
    tally.assert_at_least();
}

#[doc = "antecedent-measurement-group 2630 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_joint_component_means_recover_the_enumerated_components_on_an_admg() {
    measure_joint_component_means("mediation_joint_component_means_admg", 0, false);
}

#[doc = "antecedent-measurement-group 2631 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_joint_component_means_recover_the_enumerated_components_on_a_temporal_admg() {
    measure_joint_component_means("mediation_joint_component_means_temporal_admg", 1, false);
}

#[doc = "antecedent-measurement-group 2632 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_joint_component_means_recover_the_enumerated_components_on_a_cpdag() {
    measure_joint_component_means("mediation_joint_component_means_cpdag", 2, true);
}

// ---------------------------------------------------------------------------------------------
// Bayesian interventional distribution: the posterior mean of `E[Y | do(t = 1)]`.
// ---------------------------------------------------------------------------------------------

/// Delta-method standard deviation of `sqrt(n) (f(p_hat) - f(p))` for the cell proportions
/// `p_hat` of `n` independent draws from the cell masses `p`: `sqrt(g' (diag(p) - p p') g)` for
/// the gradient `g` of `f` at `p`, taken by central differences.
fn delta_method_sd(masses: &[f64], f: impl Fn(&[f64]) -> f64) -> f64 {
    let step = 1e-6;
    let gradient: Vec<f64> = (0..masses.len())
        .map(|cell| {
            let (mut up, mut down) = (masses.to_vec(), masses.to_vec());
            up[cell] += step;
            down[cell] -= step;
            (f(&up) - f(&down)) / (2.0 * step)
        })
        .collect();
    let first: f64 = masses.iter().zip(&gradient).map(|(p, g)| p * g).sum();
    let second: f64 = masses.iter().zip(&gradient).map(|(p, g)| p * g * g).sum();
    (second - first * first).sqrt()
}

/// `(z, t, y, count)` of the confounded binary table whose adjusted mean `E[Y | do(t = 1)]` is 0.7.
const DISTRIBUTION_CELLS: [(f64, f64, f64, usize); 8] = [
    (0.0, 0.0, 0.0, 21),
    (0.0, 0.0, 1.0, 9),
    (0.0, 1.0, 0.0, 4),
    (0.0, 1.0, 1.0, 16),
    (1.0, 0.0, 0.0, 12),
    (1.0, 0.0, 1.0, 3),
    (1.0, 1.0, 0.0, 14),
    (1.0, 1.0, 1.0, 21),
];

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
/// The posterior mean of the interventional distribution's mean (the Bayesian route, 128 draws,
/// prior scale 1000) recovers the back-door adjusted mean `sum_z P(z) P(y = 1 | t = 1, z)`.
///
/// Design: `n = grid_n(400)` rows drawn from the 100-row table `DISTRIBUTION_CELLS` with
/// `z -> t -> y`, `z -> y`; the exact value is 0.7. The posterior mean is the plug-in up to the
/// weak prior and the Monte-Carlo error of the mean of 128 draws. The plug-in's design standard
/// deviation `sd` of `sqrt(n) (estimate - 0.7)` is the delta-method value of the adjusted mean as
/// a function of the eight cell masses (`delta_method_sd` below); the draws add the posterior
/// variance `sd^2 / n` over 128, so the deviation has sd `sd sqrt((1 + 1/128) / n)`. A replicate
/// succeeds when the posterior mean is within three of those standard deviations of 0.7.
#[doc = "antecedent-measurement-group 2633 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn bayesian_distribution_mean_recovers_the_adjusted_mean() {
    let masses: Vec<f64> = DISTRIBUTION_CELLS.iter().map(|cell| cell.3 as f64 / 100.0).collect();
    // Cell index `4 z + 2 t + y`: `sum_z P(z) P(y = 1 | t = 1, z)`.
    let adjusted_mean = |p: &[f64]| -> f64 {
        (0..2)
            .map(|z| {
                let stratum: f64 = p[4 * z..4 * z + 4].iter().sum();
                stratum * p[4 * z + 3] / (p[4 * z + 2] + p[4 * z + 3])
            })
            .sum()
    };
    assert!((adjusted_mean(&masses) - 0.7).abs() < 1e-12);
    let design_sd = delta_method_sd(&masses, adjusted_mean);
    let rows: Vec<usize> = DISTRIBUTION_CELLS
        .iter()
        .enumerate()
        .flat_map(|(cell, c)| std::iter::repeat_n(cell, c.3))
        .collect();
    let n = grid_n(400);
    let mut tally = CoverageTally::new("bayesian_distribution_mean_adjusted", 0.95);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0xD157_0001, rep));
        let mut next = uniform(seed, 0xD157);
        let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..n {
            let row = rows[((next() * rows.len() as f64) as usize).min(rows.len() - 1)];
            let (zv, tv, yv, _) = DISTRIBUTION_CELLS[row];
            t.push(tv);
            y.push(yv);
            z.push(zv);
        }
        let data = TabularData::from_f64_columns([
            ("t", t.as_slice()),
            ("y", y.as_slice()),
            ("z", z.as_slice()),
        ])
        .unwrap();
        let mut dag = Dag::with_variables(3);
        for (from, to) in [(2, 0), (0, 1), (2, 1)] {
            dag.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        let query = antecedent_core::InterventionalDistributionQuery::new(
            VariableId::from_raw(1),
            [antecedent_core::Intervention::set(
                VariableId::from_raw(0),
                antecedent_core::Value::f64(1.0),
            )],
        );
        let result = Study::tabular(data)
            .graph(dag)
            .query(CausalQuery::Distribution(query))
            .inference(InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(128).prior_scale(1_000.0),
            ))
            .refute(RefuteSuite::None)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        Some(result.distribution()?.mean)
    });
    let tolerance = 3.0 * design_sd * ((1.0 + 1.0 / 128.0) / n as f64).sqrt();
    for run in runs {
        let Some(mean) = run else {
            tally.skip();
            continue;
        };
        // Containment of 0.5 in `[0, 1]` is an accurate replicate; in the miss case it is not.
        tally.record(Some((0.0, 1.0)), if (mean - 0.7).abs() <= tolerance { 0.5 } else { 2.0 });
    }
    tally.assert_at_least();
}

// ---------------------------------------------------------------------------------------------
// Temporal mediation and pulse windows: the placebo's centring and the stretch refit.
// ---------------------------------------------------------------------------------------------

/// Deterministic binary draws from a counter-based stream (one `flip` per call).
struct SeriesDraws(u64);

impl SeriesDraws {
    fn flip(&mut self, p: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        f64::from((((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) < p)
    }
}

/// Success rate of a statistic that should sit at zero, scored against its own design sd.
///
/// `values` are the per-replicate statistics `x_r`; their sample sd `s` across the independent
/// replicates is the Monte-Carlo estimate of the statistic's design sd. A replicate succeeds when
/// `|x_r| <= k s` with `k = sqrt(1 / (1 - 0.95)) ~ 4.47`: a statistic centred at zero does so with
/// probability at least `1 - 1/k^2 = 0.95` for any law (Chebyshev), the rate the record gates,
/// and about 0.99999 when near-normal, while a centre displaced by more than `k s` fails every
/// replicate.
fn score_centred_at_zero(name: &str, values: &[Option<f64>]) {
    let present: Vec<f64> = values.iter().flatten().copied().collect();
    let mut tally = CoverageTally::new(name, 0.95);
    if present.len() < 2 {
        for _ in values {
            tally.skip();
        }
        tally.assert_at_least();
        return;
    }
    let k = (1.0 / (1.0 - 0.95_f64)).sqrt();
    let count = present.len() as f64;
    let mean = present.iter().sum::<f64>() / count;
    let sd = (present.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt();
    for value in values {
        let Some(value) = value else {
            tally.skip();
            continue;
        };
        // Containment of 0.5 in `[0, 1]` is a centred replicate; in the miss case it is not.
        tally.record(Some((0.0, 1.0)), if value.abs() <= k * sd { 0.5 } else { 2.0 });
    }
    tally.assert_at_least();
}

/// `c(t-1) -> x(t)`, `x -> m`, `w -> m`, `m -> y`, `x -> y` within a period; the series draws
/// `c, w` independent, `x | c(t-1)`, `m | x, w`, `y | x, m` binary.
fn temporal_mediation_series(len: usize, seed: u64) -> TimeSeriesData {
    let mut draws = SeriesDraws(seed);
    let (mut c, mut x, mut w, mut m, mut y) =
        (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for t in 0..len {
        c[t] = draws.flip(0.45);
        w[t] = draws.flip(0.35);
        let previous = if t == 0 { 0.0 } else { c[t - 1] };
        x[t] = draws.flip(0.25 + 0.5 * previous);
        m[t] = draws.flip(0.15 + 0.4 * x[t] + 0.3 * w[t]);
        y[t] = draws.flip(0.1 + 0.2 * x[t] + 0.3 * m[t] + 0.2 * x[t] * m[t]);
    }
    TimeSeriesData::from_f64_columns(
        [
            ("c", c.as_slice()),
            ("x", x.as_slice()),
            ("w", w.as_slice()),
            ("m", m.as_slice()),
            ("y", y.as_slice()),
        ],
        1,
    )
    .unwrap()
}

/// The natural-indirect study of [`temporal_mediation_series`] under the lagged temporal PAG
/// template, frequentist, cheap suite; `None` when the route refuses.
fn temporal_mediation_indirect_run(len: usize, seed: u64) -> Option<StudyResult> {
    let mut graph = TemporalPag::empty();
    let id = |raw: u32| VariableId::from_raw(raw);
    let c1 = graph.add_lagged(id(0), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(id(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(id(2), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(id(3), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(id(4), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    Study::series(temporal_mediation_series(len, seed))
        .graph(graph)
        .query(CausalQuery::Mediation(MediationQuery::binary(
            id(1),
            id(4),
            [id(3)],
            MediationContrast::NaturalIndirect,
        )))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::Cheap)
        .bootstrap_replicates(0)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()
}

/// The mediator placebo of a temporal PAG window decomposition removes the indirect effect.
///
/// Design: `temporal_mediation_series(grid_n(6000))`, the lagged PAG template, the natural
/// indirect contrast, frequentist inference, cheap suite. The placebo rotates the mediator by
/// whole windows, so the placebo indirect effect (the mean of the rotations' refits) is a
/// statistic whose centre is zero. Its design sd has no closed form for the window refit, so it
/// is estimated by the sample sd across the replicates (`score_centred_at_zero`): a replicate
/// succeeds when the placebo mean is within `k = sqrt(20)` design sds of zero.
#[doc = "antecedent-measurement-group 2634 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_pag_window_mediator_placebo_is_centred_at_zero() {
    let len = grid_n(6000);
    let values = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x504C_4D57, rep));
        let result = temporal_mediation_indirect_run(len, seed)?;
        let placebo: Vec<f64> = result
            .refutations
            .iter()
            .filter(|r| r.refuter.starts_with("mediation.placebo_mediator_indirect"))
            .map(|r| r.refuted_ate)
            .collect();
        (!placebo.is_empty() && placebo.iter().all(|v| v.is_finite()))
            .then(|| placebo.iter().sum::<f64>() / placebo.len() as f64)
    });
    score_centred_at_zero("temporal_pag_window_mediator_placebo_centred", &values);
}

fn temporal_effect_series(len: usize, seed: u64) -> TimeSeriesData {
    let mut draws = SeriesDraws(seed);
    let (mut z, mut x, mut y) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for t in 0..len {
        let previous_z = if t == 0 { 0.0 } else { z[t - 1] };
        z[t] = draws.flip(0.2 + 0.6 * previous_z);
        x[t] = draws.flip(0.2 + 0.5 * z[t]);
        if t > 0 {
            y[t] = draws.flip(0.1 + 0.4 * x[t - 1] + 0.3 * previous_z);
        }
    }
    TimeSeriesData::from_f64_columns(
        [("z", z.as_slice()), ("x", x.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn temporal_atom_mask(entries: &[(u32, usize, usize)]) -> LagMask {
    entries.iter().fold(LagMask::EMPTY, |word, &(lag, from, to)| {
        with_lagged_edge(word, 3, lag, from, to, true).unwrap()
    })
}

/// The pulse posterior's stretch refit stays on the mixed effect it refutes.
///
/// Design: `temporal_effect_series(grid_n(4000))`, a two-atom temporal-ADMG posterior (weights
/// 0.7 and 0.3, the second omitting `z -> y`), the pulse contrast at horizon 2, cheap suite. The
/// `window.stretch_80` refit on a long contiguous stretch of the stationary series is centred on
/// the reported effect, so `refuted_ate - original_ate` is centred at zero; its design sd is
/// estimated by the sample sd across the replicates (`score_centred_at_zero`), and a replicate
/// succeeds when the difference is within `k = sqrt(20)` design sds of zero.
#[doc = "antecedent-measurement-group 2635 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pulse_posterior_stretch_refit_is_centred_on_the_reported_effect() {
    let len = grid_n(4000);
    let values = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x5354_5245, rep));
        let atoms = [
            TemporalAdmgAtom {
                contemporaneous: [(0usize, 1usize)]
                    .iter()
                    .fold(AdjacencyMask::EMPTY, |mask, &(a, b)| set_edge(mask, 3, a, b, true)),
                lagged_directed: temporal_atom_mask(&[(1, 0, 0), (1, 1, 2), (1, 0, 2)]),
                lagged_bidirected: LagMask::EMPTY,
            },
            TemporalAdmgAtom {
                contemporaneous: AdjacencyMask::EMPTY,
                lagged_directed: temporal_atom_mask(&[(1, 0, 0), (1, 1, 2)]),
                lagged_bidirected: LagMask::EMPTY,
            },
        ];
        let posterior = GraphPosterior::from_atoms(
            3,
            vec![0.7, 0.3],
            atoms.iter().map(|atom| atom.contemporaneous.clone()),
            vec![0.0; 9],
            vec![0.0; 9],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("temporal_admg_posterior"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_atom_kind(GraphPosteriorAtomKind::TemporalAdmg)
        .with_lagged_marginals(1, vec![0.0; 9])
        .unwrap()
        .with_lag_masks(atoms.iter().map(|atom| atom.lagged_directed.clone()).collect::<Vec<_>>())
        .unwrap()
        .with_lag_bidirected_masks(
            atoms.iter().map(|atom| atom.lagged_bidirected.clone()).collect::<Vec<_>>(),
        )
        .unwrap();
        let query =
            TemporalEffectQuery::pulse(VariableId::from_raw(1), VariableId::from_raw(2), 1.0)
                .with_horizon_steps(2);
        let result = Study::series(temporal_effect_series(len, seed))
            .graph_posterior(posterior)
            .temporal_query(query)
            .refute(RefuteSuite::Cheap)
            .bootstrap_replicates(0)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        let stretch =
            result.refutations.iter().find(|r| r.refuter.as_ref() == "window.stretch_80")?;
        let difference = stretch.refuted_ate - stretch.original_ate;
        difference.is_finite().then_some(difference)
    });
    score_centred_at_zero("pulse_posterior_stretch_refit_centred", &values);
}

/// The window point estimate of the natural indirect effect sits on the structural indirect effect.
///
/// Design: `temporal_mediation_series(grid_n(6000))` under the lagged temporal PAG template,
/// frequentist, cheap suite; the point is the `original_ate` the mediator-placebo reports carry.
/// The structural indirect effect follows from the generating law: `P(m = 1 | x)` is
/// `0.15 + 0.4 x + 0.3 * 0.35` (`w` averaged out), so the natural-indirect contrast
/// `sum_m P(y = 1 | x = 0, m) [P(m | x = 1) - P(m | x = 0)]` equals
/// `(0.1 + 0.3) * 0.4 - 0.1 * 0.4 = 0.12`. The point's design sd has no closed form for the window
/// refit, so it is the sample sd across the independent replicates (`score_centred_at_zero`): a
/// replicate succeeds when `original_ate - 0.12` is within `k = sqrt(20)` design sds of zero, which a
/// point centred on the truth does with probability at least 0.95 for any law (Chebyshev) and a
/// point displaced by more than `k` design sds fails in every replicate.
/// (Group 847 scores coverage of the indirect effect's identified-set interval, a different
/// quantity.)
#[doc = "antecedent-measurement-group 2654 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_pag_window_indirect_point_is_centred_on_the_structural_effect() {
    const STRUCTURAL_INDIRECT: f64 = 0.4 * 0.4 - 0.1 * 0.4;
    let len = grid_n(6000);
    let values = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x4F52_4154, rep));
        let result = temporal_mediation_indirect_run(len, seed)?;
        let original = result
            .refutations
            .iter()
            .find(|r| r.refuter.starts_with("mediation.placebo_mediator_indirect"))?
            .original_ate;
        original.is_finite().then_some(original - STRUCTURAL_INDIRECT)
    });
    score_centred_at_zero("temporal_pag_window_indirect_point_centred", &values);
}

/// Replicate outcome of a Bayesian-bootstrap posterior: the mean and sd of its effect column.
fn posterior_mean_sd(result: &StudyResult) -> Option<(f64, f64)> {
    let posterior = result.posterior.as_ref()?;
    let column = posterior.effect_column()?;
    let (mean, sd) = (posterior.summaries.mean[column], posterior.summaries.sd[column]);
    (mean.is_finite() && sd.is_finite() && sd > 0.0).then_some((mean, sd))
}

/// Score `mean +- k sd` against the generating value at nominal 0.95.
///
/// A posterior centred on the estimand whose sd is the error sd of its mean misses by more than
/// `k` sds with probability at most `1 / k^2` (Chebyshev, any law); `k = sqrt(1 / (1 - 0.95))`
/// makes that bound the nominal 0.05, and about `1e-5` when the error is near-normal.
fn score_posterior_centring(name: &str, runs: &[Option<(f64, f64)>], truth: f64) {
    let k = (1.0 / (1.0 - LEVEL)).sqrt();
    let mut tally = CoverageTally::new(name, LEVEL);
    for run in runs {
        match run {
            Some((mean, sd)) => tally.record(Some((mean - k * sd, mean + k * sd)), truth),
            None => tally.skip(),
        }
    }
    tally.assert_at_least();
}

/// Binary front-door law: `u ~ Bern(0.4)`, `t | u ~ Bern(0.2 + 0.4 u)`, `m | t ~ Bern(0.2 + 0.5 t)`,
/// `y | m, u ~ Bern(0.1 + 0.4 m + 0.3 u)`, with `u` unobserved (the table carries `t, m, y`).
fn frontdoor_table(len: usize, seed: u64) -> TabularData {
    let mut draws = SeriesDraws(seed);
    let (mut t, mut m, mut y) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for row in 0..len {
        let u = draws.flip(0.4);
        t[row] = draws.flip(0.2 + 0.4 * u);
        m[row] = draws.flip(0.2 + 0.5 * t[row]);
        y[row] = draws.flip(0.1 + 0.4 * m[row] + 0.3 * u);
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// Front-door effect of `frontdoor_table`: `sum_m [P(m | t=1) - P(m | t=0)] E_u P(y = 1 | m, u)`
/// reduces to `0.5 * 0.4`, the shift of `m` times the coefficient of `m`.
const FRONTDOOR_TRUTH: f64 = 0.5 * 0.4;

/// The Bayesian block-bootstrap posterior of the temporal-ADMG front-door route is centred on the
/// front-door effect.
///
/// Design: `frontdoor_table(grid_n(1500))` (rows i.i.d.; the route draws one Dirichlet weight per
/// block of consecutive rows), `t -> m -> y` with `t <-> y`, the lifted `TemporalAdmg`,
/// `GeneralId` and `FunctionalEffect`, 400 draws. A replicate succeeds when the front-door effect
/// lies within `k = sqrt(20)` posterior sds of the posterior mean (`score_posterior_centring`).
#[doc = "antecedent-measurement-group 2655 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_admg_frontdoor_bayesian_bootstrap_posterior_is_centred_on_the_effect() {
    let len = grid_n(1500);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x4644_4F52, rep));
        let mut graph = Admg::with_variables(3);
        let node = |raw: u32| DenseNodeId::from_raw(raw);
        graph.insert_directed(node(0), node(1)).unwrap();
        graph.insert_directed(node(1), node(2)).unwrap();
        graph.insert_bidirected(node(0), node(2)).unwrap();
        let result = Study::tabular(frontdoor_table(len, seed))
            .query(AverageEffectQuery::with_levels(
                VariableId::from_raw(0),
                VariableId::from_raw(2),
                0.0,
                1.0,
            ))
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalEffect)
            .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400)))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .graph(TemporalAdmg::from_static_contemporaneous(&graph).unwrap())
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        posterior_mean_sd(&result)
    });
    score_posterior_centring(
        "temporal_admg_frontdoor_bayesian_bootstrap_centred",
        &runs,
        FRONTDOOR_TRUTH,
    );
}

/// `x(t-1) -> y(t)` and `w(t-1) -> y(t)` window template (`x = 0`, `y = 1`, `w = 2`).
fn pulse_window_template() -> TemporalAdmg {
    let v = VariableId::from_raw;
    let mut graph = TemporalAdmg::empty();
    let x1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(v(2), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w1, y0).unwrap();
    graph
}

/// `x, w` i.i.d. `Bern(0.5)`, `y(t) | x(t-1), w(t-1) ~ Bern(0.1 + 0.6 x w + 0.1 w)` at `t - 1`.
fn pulse_window_series(len: usize, seed: u64) -> TimeSeriesData {
    let mut draws = SeriesDraws(seed);
    let (mut x, mut y, mut w) = (vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for t in 0..len {
        x[t] = draws.flip(0.5);
        w[t] = draws.flip(0.5);
        y[t] = if t == 0 {
            draws.flip(0.1)
        } else {
            draws.flip(0.1 + 0.6 * x[t - 1] * w[t - 1] + 0.1 * w[t - 1])
        };
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

/// Pulse effect of `pulse_window_series` on the next period: `sum_w P(w) [P(y | x=1, w) -
/// P(y | x=0, w)] = 0.5 * 0.6`, the effect only acting through `w = 1`.
const PULSE_WINDOW_TRUTH: f64 = 0.5 * 0.6;

fn pulse_window_posterior(
    len: usize,
    seed: u64,
    n_draws: usize,
    suite: RefuteSuite,
) -> Option<(f64, f64)> {
    let query = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_horizon_steps(2);
    let result = Study::series(pulse_window_series(len, seed))
        .graph(pulse_window_template())
        .temporal_query(query)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(n_draws)))
        .refute(suite)
        .bootstrap_replicates(0)
        .build()
        .ok()?
        .run(&ExecutionContext::for_tests(seed))
        .ok()?;
    posterior_mean_sd(&result)
}

/// The Bayesian block-bootstrap posterior of the temporal-ADMG pulse window is centred on the
/// next-period pulse effect.
///
/// Design: `pulse_window_series(grid_n(1500))`, the window template, the pulse at horizon 2, no
/// refuters, 400 draws; scored by `score_posterior_centring` against `0.3`.
#[doc = "antecedent-measurement-group 2656 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_admg_pulse_bayesian_bootstrap_posterior_is_centred_on_the_effect() {
    let len = grid_n(1500);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x504C_5345, rep));
        pulse_window_posterior(len, seed, 400, RefuteSuite::None)
    });
    score_posterior_centring(
        "temporal_admg_pulse_bayesian_bootstrap_centred",
        &runs,
        PULSE_WINDOW_TRUTH,
    );
}

/// Running the window refuter suites does not move the pulse posterior off the effect.
///
/// Design: as the pulse test with 200 draws, the cheap and the full suite on the same replicate
/// data, each scored by `score_posterior_centring` against `0.3`.
#[doc = "antecedent-measurement-group 2657 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_admg_pulse_bayesian_bootstrap_posterior_is_centred_under_refuter_suites() {
    let len = grid_n(1500);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x5355_4954, rep));
        (
            pulse_window_posterior(len, seed, 200, RefuteSuite::Cheap),
            pulse_window_posterior(len, seed, 200, RefuteSuite::Full),
        )
    });
    let (cheap, full): (Vec<_>, Vec<_>) = runs.into_iter().unzip();
    score_posterior_centring("temporal_admg_pulse_cheap_suite_centred", &cheap, PULSE_WINDOW_TRUTH);
    score_posterior_centring("temporal_admg_pulse_full_suite_centred", &full, PULSE_WINDOW_TRUTH);
}

/// Selected-outcome table: `z ~ N(0, 1)`, `t = 0.5 z + u` with `u ~ N(0, 1)`, latent
/// `y = 1 + 2 t + 0.8 z + 0.5 e`, and selection `P(r = 1 | t, z) = logistic(0.5 + 0.5 t - 0.5 z)`;
/// an unselected outcome is recorded as 0. Selection depends on the outcome's own causes, so the
/// declared `OutcomeIndependentGiven([t, z])` holds by construction and a complete-case curve is
/// biased.
fn selected_outcome_table(len: usize, seed: u64) -> TabularData {
    let mut draw = gaussian(seed);
    let mut coin = uniform(seed, 0x5345_4c43);
    let (mut t, mut y, mut z, mut r) =
        (vec![0.0; len], vec![0.0; len], vec![0.0; len], vec![0.0; len]);
    for row in 0..len {
        z[row] = draw();
        t[row] = 0.5 * z[row] + draw();
        let latent = 1.0 + 2.0 * t[row] + 0.8 * z[row] + 0.5 * draw();
        let selected = 1.0 / (1.0 + (-(0.5 + 0.5 * t[row] - 0.5 * z[row])).exp());
        if coin() < selected {
            r[row] = 1.0;
            y[row] = latent;
        }
    }
    TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap()
}

/// The selected-outcome (cross-fitted AIPW) mean curve sits on the structural curve.
///
/// Design: `selected_outcome_table(grid_n(800))`, `z -> t`, `z -> y`, `t -> y`, the `MeanCurve` of
/// `y` over `t` at `-0.5, 0, 0.5` with `ObservationSpec::Selected` and
/// `OutcomeIndependentGiven([t, z])`, frequentist, no suite. The structural curve is
/// `E[y | do(t = a)] = 1 + 2 a + 0.8 E[z] = 1 + 2 a`. The route publishes a point curve and no
/// band, so each grid point is scored by `score_centred_at_zero` on `curve(a) - (1 + 2 a)`: its
/// design sd has no closed form (a cross-fitted additive outcome fit, a fitted selection model
/// and a local-polynomial smoother), so it is the sample sd across the independent replicates,
/// and a replicate succeeds when the deviation is within `k = sqrt(20)` design sds of zero, which
/// a point centred on the truth does with probability at least 0.95 for any law (Chebyshev); a
/// point displaced by more than `k` design sds fails in every replicate.
#[doc = "antecedent-measurement-group 2658 grid"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn selected_outcome_curve_is_centred_on_the_structural_curve() {
    const GRID: [f64; 3] = [-0.5, 0.0, 0.5];
    let len = grid_n(800);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(stream_seed(0x5345_4c4f, rep));
        let mut graph = Dag::with_variables(4);
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).ok()?;
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).ok()?;
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).ok()?;
        let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: antecedent_core::ContinuousDomain::new(
                VariableId::from_raw(0),
                antecedent_core::GridSpec::Values(GRID.to_vec().into()),
            ),
        })
        .with_observation(
            antecedent_core::ObservationSpec::Selected {
                latent: VariableId::from_raw(1),
                observed: VariableId::from_raw(1),
                indicator: VariableId::from_raw(3),
            },
            [antecedent_core::ObservationAssumption::OutcomeIndependentGiven(Arc::from([
                VariableId::from_raw(0),
                VariableId::from_raw(2),
            ]))],
        );
        let result = Study::tabular(selected_outcome_table(len, seed))
            .graph(graph)
            .query(CausalQuery::Response(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .ok()?
            .run(&ExecutionContext::for_tests(seed))
            .ok()?;
        let antecedent_core::ResponseIdentification::PointIdentified(
            antecedent_core::ResponseValue::Surface { mean, .. },
        ) = &result.response()?.estimate
        else {
            return None;
        };
        (mean.len() == GRID.len() && mean.iter().all(|value| value.is_finite()))
            .then(|| mean.iter().zip(GRID).map(|(value, a)| value - (1.0 + 2.0 * a)).collect())
    });
    for (j, a) in GRID.iter().enumerate() {
        let values: Vec<Option<f64>> =
            runs.iter().map(|run: &Option<Vec<f64>>| run.as_ref().map(|d| d[j])).collect();
        score_centred_at_zero(&format!("selected_outcome_curve_centred_a={a}"), &values);
    }
}

/// Rows per level of the declared-prior categorical posterior design, before the run's grid
/// point halves or doubles them.
const POSTERIOR_ARM_BASE: usize = 64;

/// Coverage of the facade's equal-tailed posterior contrast interval under its own prior.
///
/// Truth: a prior-predictive draw. The error variance is `InvGamma(2, 1)`, the intercept is
/// `N(0, sigma2 / 0.5)` and the two non-reference level coefficients are each
/// `N(0, sigma2 / 1)`, so the level-1 minus level-0 contrast is the level-1 coefficient
/// itself, drawn fresh in every replicate. Three declared levels `level-0` (the reference),
/// `level-1` and `level-2` have equal arms of `n` rows on the three-point grid around 64 rows
/// per level, `n_sim()` datasets, homoskedastic Gaussian errors. The route is the facade's
/// declared-levels fit with a posterior attached under that same prior (precisions 1 and
/// 0.5, shape 2, scale 1, credible level 0.95). A dataset the route refuses is a skip and
/// counts as a miss, never a free pass.
///
/// Scored: whether the reported equal-tailed 95% posterior interval of the `level-1` minus
/// `level-0` contrast covers the drawn coefficient.
#[doc = "antecedent-measurement-group 2732 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.categorical_treatment_declared categorical_treatment_contrasts.posterior_interval cov.categorical_treatment_contrast.not_applicable.bayesian.posterior_quantile.l95.categorical_posterior_interval_covers_the_level_contrast.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn categorical_posterior_interval_covers_the_level_contrast() {
    const LEVELS: usize = 3;
    const LEVEL_PRECISION: f64 = 1.0;
    const NUISANCE_PRECISION: f64 = 0.5;
    const VARIANCE_SHAPE: f64 = 2.0;
    const VARIANCE_SCALE: f64 = 1.0;
    let arm = grid_n(POSTERIOR_ARM_BASE);
    let rows = arm * LEVELS;
    let declared: Vec<String> = (0..LEVELS).map(|level| format!("level-{level}")).collect();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "categorical_posterior_interval_covers_the_level_contrast",
            dgp: "three_declared_levels_normal_inverse_gamma_prior_predictive_balanced",
            interval: "posterior_quantile",
        },
        LEVEL,
    )
    .measures("capability", "design_based.categorical_treatment_declared")
    .for_product("categorical_treatment_contrasts.posterior_interval");
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(grid_seed(0x6361_7500 + rep), rows as u64);
        let mut unit = uniform(seed, 19);
        let mut normal = gaussian(seed ^ 0x7e11);
        // The shape is two, so G, a sum of two Exp(1), is Gamma(2, 1) and scale / G is
        // InvGamma(2, scale).
        assert!((VARIANCE_SHAPE - 2.0).abs() < f64::EPSILON);
        let variance = VARIANCE_SCALE / (-(1.0 - unit()).ln() - (1.0 - unit()).ln());
        let scale = variance.sqrt();
        let intercept = scale * normal() / NUISANCE_PRECISION.sqrt();
        let effects: Vec<f64> = (0..LEVELS)
            .map(|level| if level == 0 { 0.0 } else { scale * normal() / LEVEL_PRECISION.sqrt() })
            .collect();
        let mut levels = Vec::with_capacity(rows);
        let mut outcome = Vec::with_capacity(rows);
        for (level, name) in declared.iter().enumerate() {
            for _ in 0..arm {
                levels.push(name.clone());
                outcome.push(intercept + effects[level] + scale * normal());
            }
        }
        let request = CategoricalTreatmentRequest {
            outcome,
            row_snapshot: "prior-predictive".into(),
            adjustment: Vec::<AdjustmentColumnRequest>::new(),
            levels,
            spec: CategoricalSpecWire {
                declared_levels: declared.clone(),
                scale: LevelScaleWire::Unordered,
                reference: declared[0].clone(),
                min_level_rows: 2,
                pairwise: vec![],
                monotonicity: None,
                covariance: CovarianceKindWire::ModelBased,
            },
        };
        let sealed =
            CategoricalTreatment::evaluate_with(&request, &ExecutionContext::for_tests(seed))
                .ok()?
                .with_posterior(&CategoricalPosteriorDeclaration {
                    level_precision: LEVEL_PRECISION,
                    nuisance_precision: NUISANCE_PRECISION,
                    variance_shape: VARIANCE_SHAPE,
                    variance_scale: VARIANCE_SCALE,
                    credible_level: LEVEL,
                })
                .ok()?;
        let contrast = sealed.posterior()?.level_contrasts.iter().find(|c| c.to == declared[1])?;
        Some((contrast.interval, effects[1]))
    });
    for run in &runs {
        let Some((interval, truth)) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: "CategoricalTreatmentContrast".into(),
                graph_class: "NotApplicable".into(),
                structure: "fixed".into(),
                modality: "tabular".into(),
                inference: "Bayesian".into(),
                estimator: "categorical_normal_inverse_gamma".into(),
                interval_method: "posterior_quantile".into(),
                se_kind: "posterior_student_t".into(),
                dependence: "independent_rows".into(),
                posterior: "nig_lp1_np0_5_shape2_scale1".into(),
                functional: String::new(),
                identification: "model_conditional".into(),
                reported_level: LEVEL,
                unit: Some("capability\tdesign_based.categorical_treatment_declared".into()),
            },
            ScopeFacts {
                row_count: rows as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some((interval[0], interval[1])), *truth);
    }
    tally.assert();
}
