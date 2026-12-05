//! Point records for measurement corrections whose fixtures already pin a value.
//!
//! Binary, categorical, classical, repeated and latent-posterior rows use the
//! algebra in `measurement_models.rs`. Exposure, soft-exposure, detection and
//! latent-class rows use the frozen oracle in `measurement_exposure_reference.json`.
//! Each tolerance is the one that fixture already uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::StudyBuilder;
use antecedent::analysis::kernel_programs::exposure_measurement::{
    DetectionColumns, RepeatCodings, SoftExposureColumns, SoftExposureMethod,
};
use antecedent::analysis::{
    CategoricalTarget, MeasurementAnalysisBinding, MeasurementDetail, MeasurementEstimate,
    MeasurementInput, Study,
};
use antecedent_contract::{
    ExternalCapability, ExternalPosteriorKind, ExternalScientificObject, ExternalTrustState,
    PosteriorProviderContract, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, DifferentialAxis, ErrorStructure, MeasurementBinding,
    MeasurementKind, MeasurementModel, MeasurementParameters, MeasurementRoute,
    MeasurementVariable, ParameterEvidence, PosteriorReference, RepresentationVersion,
};
use antecedent_stats::measurement_error::{
    BinaryErrorRates, DetectionAdjusted, DetectionDeclaration, DetectionFunction,
    ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate, LatentClassConstraints,
    LatentClassSettings, ObservedClassSummary, TwoByTwoCounts, exposure_rates_from_validation,
};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};
use serde_json::Value;

const LEVEL: f64 = 0.95;
const TEST: &str = "measurement_point_matches_the_fixture";

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_components(
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    score_named(TEST, label, unit, product, dgp, query, rows, compute, truth);
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score_named(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    rows: u64,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn analysis_binding(structure: ErrorStructure) -> MeasurementAnalysisBinding {
    MeasurementAnalysisBinding {
        construct_id: "construct:latent".into(),
        population_id: "cohort".into(),
        regime_id: "observational".into(),
        arm_id: None,
        representation: scalar(),
        representation_mapping: None,
        assumed_structure: structure,
    }
}

fn estimate_model(model: MeasurementModel, input: MeasurementInput) -> MeasurementEstimate {
    let structure = model.structure;
    StudyBuilder::measurement_model(model, analysis_binding(structure), input, None, &ctx())
        .unwrap()
        .estimate(&ctx())
        .unwrap()
}

fn abs_tol(want: f64, relative: f64) -> f64 {
    relative * want.abs().max(1e-300)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/measurement_exposure_reference.json"
    ))
    .unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn scalar() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 }
}

fn model(
    route: MeasurementRoute,
    indicator_kind: MeasurementKind,
    structure: ErrorStructure,
    parameters: MeasurementParameters,
) -> MeasurementModel {
    MeasurementModel {
        model_id: "test-model".into(),
        route,
        indicator: MeasurementVariable {
            id: "schema:indicator".into(),
            kind: indicator_kind,
            units: "unit".into(),
        },
        construct: MeasurementVariable {
            id: "construct:latent".into(),
            kind: MeasurementKind::LatentScientific,
            units: "unit".into(),
        },
        binding: MeasurementBinding {
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure,
        parameters,
        representation: scalar(),
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

fn binary_rates(arm: Option<&str>, se: f64, sp: f64, vse: f64, vsp: f64) -> BinaryArmRates {
    BinaryArmRates {
        arm_id: arm.map(str::to_owned),
        sensitivity: se,
        specificity: sp,
        sensitivity_variance: vse,
        specificity_variance: vsp,
    }
}

fn rates(se: f64, sp: f64, se_var: f64, sp_var: f64) -> BinaryErrorRates {
    BinaryErrorRates::new(se, sp, se_var, sp_var).unwrap()
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "The reference indexes and counts are bounded by the generated fixture."
)]
#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 1988 grid"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.binary_misclassification measurement.binary_misclassification.point.1 cov.binary_prevalence.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.binary"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.probabilistic_categorical_measurement measurement.probabilistic_categorical.point.1 cov.categorical_proportion.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.categorical"]
#[doc = "antecedent-measurement-assay capability:associational.exposure_misclassification_correction measurement.exposure_misclassification.point.1 cov.exposure_log_odds.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.exposure"]
#[doc = "antecedent-measurement-assay capability:associational.soft_exposure_correction measurement.soft_exposure.point.1 cov.soft_exposure.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.soft"]
#[doc = "antecedent-measurement-assay capability:associational.detection_dependent_prevalence_correction measurement.detection_dependent_prevalence.point.1 cov.detection_prevalence.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.detection"]
#[doc = "antecedent-measurement-assay capability:associational.repeat_codings_latent_class measurement.repeat_codings_latent_class.point.1 cov.latent_coding.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.latent_class"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_point_matches_the_fixture() {
    let binary = model(
        MeasurementRoute::BinaryMisclassification,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Binary {
            rates: vec![binary_rates(None, 0.9, 0.8, 0.0001, 0.0004)],
            min_youden: 0.1,
        },
    );
    let variance = (0.41 * 0.59 / 1000.0 + 0.49 * 0.0004 + 0.09 * 0.0001) / 0.49;
    let differential = model(
        MeasurementRoute::BinaryMisclassification,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::Differential(DifferentialAxis::Arm),
        MeasurementParameters::Binary {
            rates: vec![
                binary_rates(Some("treated"), 0.9, 0.8, 0.0, 0.0),
                binary_rates(Some("control"), 0.7, 0.95, 0.0, 0.0),
            ],
            min_youden: 0.1,
        },
    );
    let table = TwoByTwoCounts {
        exposed_events: 480,
        exposed_total: 1000,
        unexposed_events: 180,
        unexposed_total: 1000,
    };
    score_components(
        "binary",
        "propagation_chain.binary_misclassification",
        "measurement.binary_misclassification.point.1",
        "prevalence_0_3_and_risk_difference_0_2",
        "BinaryPrevalence",
        1000,
        || {
            let prevalence = estimate_model(
                binary.clone(),
                MeasurementInput::BinaryPrevalence { events: 410, total: 1000 },
            );
            let risk = estimate_model(
                differential.clone(),
                MeasurementInput::BinaryRiskDifference {
                    exposed_arm_id: "treated".into(),
                    unexposed_arm_id: "control".into(),
                    table,
                },
            );
            vec![prevalence.point(), prevalence.standard_error().unwrap().powi(2), risk.point()]
        },
        &[(0.3, 1e-12), (variance, 1e-12), (0.2, 1e-12)],
    );

    let confusion = vec![0.8, 0.1, 0.0, 0.1, 0.8, 0.2, 0.1, 0.1, 0.8];
    let pi = [0.5, 0.3, 0.2];
    let mu = [1.0, 2.0, 4.0];
    let categorical = model(
        MeasurementRoute::ProbabilisticCategorical,
        MeasurementKind::ProbabilisticFeatureAssignment,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Categorical {
            levels: vec!["low".into(), "mid".into(), "high".into()],
            confusion: confusion.clone(),
            column_counts: Some(vec![400, 400, 400]),
            max_condition: 50.0,
        },
    );
    let n = 10_000.0;
    let classes: Vec<ObservedClassSummary> = (0..3)
        .map(|j| {
            let p: f64 = (0..3).map(|t| confusion[j * 3 + t] * pi[t]).sum();
            let ybar: f64 = (0..3).map(|t| confusion[j * 3 + t] * pi[t] * mu[t]).sum::<f64>() / p;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a rounded non-negative expected count of at most n rows"
            )]
            let count = (p * n).round() as u64;
            ObservedClassSummary { count, mean: ybar, variance: 1.0 }
        })
        .collect();
    score_components(
        "categorical",
        "propagation_chain.probabilistic_categorical_measurement",
        "measurement.probabilistic_categorical.point.1",
        "confusion_inversion_10_000",
        "CategoricalProportion",
        10_000,
        || {
            let point = |target| {
                estimate_model(
                    categorical.clone(),
                    MeasurementInput::Categorical { classes: classes.clone(), target },
                )
                .point()
            };
            vec![
                point(CategoricalTarget::Proportion("low".into())),
                point(CategoricalTarget::Proportion("mid".into())),
                point(CategoricalTarget::Proportion("high".into())),
                point(CategoricalTarget::OutcomeContrast {
                    first: "high".into(),
                    second: "low".into(),
                }),
            ]
        },
        &[(0.5, 1e-9), (0.3, 1e-9), (0.2, 1e-9), (3.0, 1e-6)],
    );

    let oracle = reference();
    let mut exposure_truth = Vec::new();
    for case in oracle["exposure"].as_array().unwrap() {
        let lor = case["log_odds_ratio"].as_f64().unwrap();
        exposure_truth.push((lor, abs_tol(lor, 1e-12)));
    }
    score_components(
        "exposure",
        "associational.exposure_misclassification_correction",
        "measurement.exposure_misclassification.point.1",
        "exposure_oracle_cases",
        "ExposureLogOdds",
        1,
        || {
            let mut returned = Vec::new();
            for case in oracle["exposure"].as_array().unwrap() {
                let c: Vec<u64> = case["counts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                let counts = ExposureOutcomeCounts {
                    exposed_cases: c[0],
                    cases: c[1],
                    exposed_controls: c[2],
                    controls: c[3],
                };
                let r = floats(&case["rates"]);
                let v = floats(&case["rate_variances"]);
                let structure = if case["shared"].as_bool().unwrap() {
                    ExposureErrorStructure::Shared(rates(r[0], r[1], v[0], v[1]))
                } else if case.get("validation_cases").is_some() {
                    let tuple = |key: &str| {
                        let a: Vec<u64> = case[key]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap())
                            .collect();
                        (a[0], a[1], a[2], a[3])
                    };
                    exposure_rates_from_validation(
                        tuple("validation_controls"),
                        tuple("validation_cases"),
                    )
                    .unwrap()
                } else {
                    ExposureErrorStructure::ByOutcome {
                        cases: rates(r[0], r[1], v[0], v[1]),
                        controls: rates(r[2], r[3], v[2], v[3]),
                    }
                };
                let fit = Study::compile_exposure_misclassification(counts, structure, 0.1, &ctx())
                    .unwrap()
                    .correct(&ctx())
                    .unwrap();
                let total = fit.association.variance_sampling + fit.association.variance_rates;
                let se = fit.estimate.standard_error.unwrap();
                assert!((se - total.sqrt()).abs() <= abs_tol(total.sqrt(), 1e-12));
                returned.push(fit.association.log_odds_ratio);
            }
            returned
        },
        &exposure_truth,
    );

    let soft = &oracle["soft"];
    let outcome = floats(&soft["outcome"]);
    let probability = floats(&soft["probability"]);
    let covariate = floats(&soft["covariate"]);
    let mut truth = Vec::new();
    for want in floats(&soft["coefficients"]) {
        truth.push((want, abs_tol(want, 1e-9)));
    }
    let hc0 = soft["hc0_variance"].as_f64().unwrap();
    truth.push((hc0, abs_tol(hc0, 1e-9)));
    score_components(
        "soft",
        "associational.soft_exposure_correction",
        "measurement.soft_exposure.point.1",
        "soft_exposure_oracle",
        "SoftExposure",
        outcome.len() as u64,
        || {
            let fit = Study::compile_soft_exposure_effect(
                SoftExposureColumns {
                    outcome: outcome.clone(),
                    probability: probability.clone(),
                    covariates: covariate.clone(),
                    covariate_count: 1,
                },
                SoftExposureMethod::PosteriorMean,
                &ctx(),
            )
            .unwrap()
            .correct(&ctx())
            .unwrap();
            let mut returned = fit.coefficients.clone();
            returned.push(fit.substitution.as_ref().unwrap().variance);
            returned
        },
        &truth,
    );

    let case = &oracle["logistic"];
    let hits: Vec<u64> =
        case["hits"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    let per = case["per"].as_u64().unwrap() as usize;
    let mut detected = Vec::new();
    let mut covariate = Vec::new();
    for (c, &h) in hits.iter().enumerate() {
        for k in 0..per {
            detected.push((k as u64) < h);
            covariate.push(c as f64);
        }
    }
    let prevalence = case["prevalence"].as_f64().unwrap();
    let declaration = DetectionDeclaration::Full(DetectionFunction::Logistic {
        intercept: case["intercept"].as_f64().unwrap(),
        slope: case["slope"].as_f64().unwrap(),
        intercept_variance: case["intercept_variance"].as_f64().unwrap(),
        covariance: case["covariance"].as_f64().unwrap(),
        slope_variance: case["slope_variance"].as_f64().unwrap(),
    });
    let false_positive = FalsePositiveRate {
        rate: case["false_positive"].as_f64().unwrap(),
        variance: case["false_positive_variance"].as_f64().unwrap(),
    };
    score_components(
        "detection",
        "associational.detection_dependent_prevalence_correction",
        "measurement.detection_dependent_prevalence.point.1",
        "logistic_detection_oracle",
        "DetectionPrevalence",
        detected.len() as u64,
        || {
            let result = Study::compile_detection_dependent_prevalence(
                DetectionColumns { detected: detected.clone(), covariate: covariate.clone() },
                declaration.clone(),
                false_positive,
                0.05,
                &ctx(),
            )
            .unwrap()
            .correct(&ctx())
            .unwrap();
            let DetectionAdjusted::Point(point) = result.adjusted else {
                panic!("a point is expected")
            };
            vec![point.prevalence]
        },
        &[(prevalence, abs_tol(prevalence, 1e-12))],
    );

    let mut truth = Vec::new();
    let mut units = 0_u64;
    for case in oracle["latent_class"].as_array().unwrap() {
        let counts: Vec<u64> =
            case["counts"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
        units += counts.iter().sum::<u64>();
        for want in floats(&case["prevalence"]) {
            truth.push((want, abs_tol(want, 1e-5)));
        }
    }
    score_components(
        "latent_class",
        "associational.repeat_codings_latent_class",
        "measurement.repeat_codings_latent_class.point.1",
        "latent_class_oracle",
        "LatentCoding",
        units,
        || {
            let mut returned = Vec::new();
            for case in oracle["latent_class"].as_array().unwrap() {
                let k = case["k"].as_u64().unwrap() as usize;
                let c = case["c"].as_u64().unwrap() as usize;
                let j = case["j"].as_u64().unwrap() as usize;
                let counts: Vec<u64> = case["counts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                let mut codings: Vec<u8> = Vec::new();
                let mut n = 0_usize;
                for (pattern, &count) in counts.iter().enumerate() {
                    for _ in 0..count {
                        for coding in 0..k {
                            let digit = (pattern / c.pow((k - 1 - coding) as u32)) % c;
                            codings.push(digit as u8);
                        }
                        n += 1;
                    }
                }
                let fit = Study::compile_repeat_codings(
                    RepeatCodings {
                        codings,
                        units: n,
                        coding_count: k,
                        categories: c,
                        latent_levels: j,
                    },
                    LatentClassConstraints::default(),
                    LatentClassSettings {
                        tolerance: 1e-14,
                        max_iterations: 50_000,
                        ..Default::default()
                    },
                    &ctx(),
                )
                .unwrap()
                .fit(&ctx())
                .unwrap();
                returned.extend(fit.prevalence);
            }
            returned
        },
        &truth,
    );
}

/// Eight-row factorial: latent regressor `±1`, classical error `±0.5`, outcome
/// noise `±0.7`, slope 3. The pairwise moments are exact, so regression
/// calibration returns the slope 3 (`closed_form_attenuation_is_removed_exactly`).
/// The product is that corrected point. It allocates no sample-size grid.
#[doc = "antecedent-measurement-group 2002 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.classical_measurement_error measurement.classical_continuous_error.point.1 cov.classical_slope.not_applicable.frequentist.none.l95.classical_point_matches_the_fixture.v2_validation_not_applicable.classical"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn classical_point_matches_the_fixture() {
    let mut y = Vec::new();
    let mut w = Vec::new();
    for sx in [-1.0, 1.0] {
        for su in [-1.0, 1.0] {
            for se in [-1.0, 1.0] {
                let x = sx;
                y.push(2.0 + 3.0 * x + se * 0.7);
                w.push(x + su * 0.5);
            }
        }
    }
    let prepared = model(
        MeasurementRoute::ClassicalContinuousError,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::NonDifferential,
        MeasurementParameters::ClassicalError {
            error_variance: 0.25,
            error_variance_standard_error: 0.0,
            min_reliability: 0.1,
        },
    );
    score_named(
        "classical_point_matches_the_fixture",
        "classical",
        "propagation_chain.classical_measurement_error",
        "measurement.classical_continuous_error.point.1",
        "eight_row_factorial_attenuation",
        "ClassicalSlope",
        8,
        || {
            vec![
                estimate_model(
                    prepared.clone(),
                    MeasurementInput::ClassicalLinear {
                        outcome: y.clone(),
                        regressor: w.clone(),
                        covariates: Vec::new(),
                        covariate_count: 0,
                        replicate_counts: None,
                    },
                )
                .point(),
            ]
        },
        &[(3.0, 1e-12)],
    );
}

/// Balanced one-way components on the six hand pairs, then the moment-corrected
/// slope and its influence sandwich. Both are the arithmetic in
/// `repeated_slope_interval_equals_the_hand_sandwich_with_retained_influence`
/// and `replicate_components_match_the_balanced_anova_closed_form`.
fn repeated_hand(pairs: &[(f64, f64)], y: &[f64]) -> [f64; 5] {
    let n = y.len() as f64;
    let w: Vec<f64> = pairs.iter().map(|p| 0.5 * (p.0 + p.1)).collect();
    let ssw: Vec<f64> = pairs.iter().map(|p| (p.0 - p.1) * (p.0 - p.1) / 2.0).collect();
    let s2 = ssw.iter().sum::<f64>() / n;
    let grand = pairs.iter().map(|p| p.0 + p.1).sum::<f64>() / (2.0 * n);
    let ssb: f64 = w.iter().map(|mean| 2.0 * (mean - grand) * (mean - grand)).sum();
    let msb = ssb / (n - 1.0);
    let between = (msb - s2) / 2.0;
    let icc = between / (between + s2);
    let xi: Vec<f64> = ssw.iter().map(|s| s - s2).collect();
    let shift = s2 * 0.5;
    let mw = w.iter().sum::<f64>() / n;
    let mww = w.iter().map(|v| v * v).sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mwy = w.iter().zip(y).map(|(a, b)| a * b).sum::<f64>() / n;
    let (a00, a01, a11) = (1.0, mw, mww - shift);
    let det = a00 * a11 - a01 * a01;
    let inv = [[a11 / det, -a01 / det], [-a01 / det, a00 / det]];
    let beta = [inv[0][0] * my + inv[0][1] * mwy, inv[1][0] * my + inv[1][1] * mwy];
    let mut meat = [[0.0; 2]; 2];
    let mut cross = [0.0; 2];
    for ((wi, yi), xii) in w.iter().zip(y).zip(&xi) {
        let e = yi - beta[0] - beta[1] * wi;
        let psi = [e, wi * e + s2 * 0.5 * beta[1]];
        for a in 0..2 {
            cross[a] += psi[a] * xii / n;
            for b in 0..2 {
                meat[a][b] += psi[a] * psi[b] / n;
            }
        }
    }
    let row = [
        inv[1][0] * meat[0][0] + inv[1][1] * meat[1][0],
        inv[1][0] * meat[0][1] + inv[1][1] * meat[1][1],
    ];
    let given = (row[0] * inv[1][0] + row[1] * inv[1][1]) / n;
    let c1 = inv[1][1] * beta[1] * 0.5;
    let u1 = inv[1][0] * cross[0] + inv[1][1] * cross[1];
    let v_xi = xi.iter().map(|v| v * v).sum::<f64>() / n;
    let total = given + (2.0 * c1 * u1 + c1 * c1 * v_xi) / n;
    [s2, between, icc, beta[1], total.sqrt()]
}

#[doc = "antecedent-measurement-group 2003 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.repeated_measurement_error measurement.repeated_measurements.point.1 cov.repeated_slope.not_applicable.frequentist.none.l95.repeated_point_matches_the_fixture.v2_validation_not_applicable.repeated"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn repeated_point_matches_the_fixture() {
    let pairs = [(0.2, 0.6), (1.1, 0.9), (1.8, 2.3), (2.9, 2.6), (3.4, 3.9), (4.6, 4.3)];
    let y = [1.2, 2.0, 3.1, 4.2, 5.3, 6.1];
    let hand = repeated_hand(&pairs, &y);
    let values: Vec<f64> = pairs.iter().flat_map(|p| [p.0, p.1]).collect();
    let counts = vec![2_u32; 6];
    let prepared = model(
        MeasurementRoute::RepeatedMeasurements,
        MeasurementKind::NoisyMisclassified,
        ErrorStructure::NonDifferential,
        MeasurementParameters::Repeated { min_replicated_units: 2, min_reliability: 0.1 },
    );
    score_named(
        "repeated_point_matches_the_fixture",
        "repeated",
        "propagation_chain.repeated_measurement_error",
        "measurement.repeated_measurements.point.1",
        "six_hand_pairs",
        "RepeatedSlope",
        6,
        || {
            let estimate = estimate_model(
                prepared.clone(),
                MeasurementInput::RepeatedLinear {
                    outcome: y.to_vec(),
                    replicate_values: values.clone(),
                    replicate_counts: counts.clone(),
                    covariates: Vec::new(),
                    covariate_count: 0,
                },
            );
            let MeasurementDetail::Linear(effect) = estimate.detail() else {
                panic!("the repeated route reports its linear effect");
            };
            let components = effect.components.as_ref().expect("replicate components");
            vec![
                components.within_variance,
                components.between_variance,
                components.intraclass_correlation,
                estimate.point(),
                estimate.standard_error().unwrap(),
            ]
        },
        &hand.map(|value| (value, 1e-9)),
    );
}

fn ols_slope_hc0(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let sxx: f64 = x.iter().map(|v| (v - mx) * (v - mx)).sum();
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let meat: f64 = x
        .iter()
        .zip(y)
        .map(|(a, b)| {
            let e = b - intercept - slope * a;
            (a - mx) * (a - mx) * e * e
        })
        .sum();
    (slope, meat / (sxx * sxx))
}

fn posterior_hand(draws: &[[f64; 6]; 3], y: &[f64]) -> [f64; 4] {
    let fits: Vec<(f64, f64)> = draws.iter().map(|d| ols_slope_hc0(d, y)).collect();
    let mean = fits.iter().map(|f| f.0).sum::<f64>() / 3.0;
    let within = fits.iter().map(|f| f.1).sum::<f64>() / 3.0;
    let between = fits.iter().map(|f| (f.0 - mean) * (f.0 - mean)).sum::<f64>() / 2.0;
    let rubin = (within + (1.0 + 1.0 / 3.0) * between).sqrt();
    let means: Vec<f64> = (0..6).map(|i| draws.iter().map(|d| d[i]).sum::<f64>() / 3.0).collect();
    let draw_within: f64 = draws
        .iter()
        .map(|d| d.iter().zip(&means).map(|(x, m)| (x - m) * (x - m)).sum::<f64>())
        .sum();
    let monte_carlo = draw_within / (6.0 * 2.0) / 3.0;
    let grand = means.iter().sum::<f64>() / 6.0;
    let spread = means.iter().map(|m| (m - grand) * (m - grand)).sum::<f64>() / 6.0;
    let lambda = 1.0 - monte_carlo / spread;
    let calibrated: Vec<f64> = means.iter().map(|m| grand + lambda * (m - grand)).collect();
    let (slope, variance) = ols_slope_hc0(&calibrated, y);
    [mean, rubin, slope, variance.sqrt()]
}

fn posterior_object() -> ExternalScientificObject {
    ExternalScientificObject::Posterior(PosteriorProviderContract {
        identity: ProviderObjectIdentity {
            provider_id: "vendor".into(),
            object_id: "latent-1".into(),
            version_id: "v3".into(),
            snapshot_id: "snap".into(),
            request_id: "req-1".into(),
        },
        kind: ExternalPosteriorKind::Parameter,
        quantities: vec![ScientificQuantity {
            variable_id: "construct:latent".into(),
            variable_name: "latent".into(),
            role: QuantityRole::Covariate,
            units: "unit".into(),
            population_id: "cohort".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "value".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }],
        capabilities: vec![ExternalCapability::Sample, ExternalCapability::Mean],
    })
}

fn posterior_model(conditioned: bool) -> MeasurementModel {
    model(
        MeasurementRoute::ExternalLatentPosterior,
        MeasurementKind::LearnedVectorRepresentation,
        ErrorStructure::NonDifferential,
        MeasurementParameters::ExternalPosterior {
            reference: PosteriorReference {
                provider_id: "vendor".into(),
                object_id: "latent-1".into(),
                version_id: "v3".into(),
                snapshot_id: "snap".into(),
                request_id: "req-1".into(),
            },
            conditioned_on_outcome: conditioned,
            min_draws: 2,
        },
    )
}

fn posterior_estimate(conditioned: bool, y: &[f64], draws: &[f64]) -> MeasurementEstimate {
    let object = posterior_object();
    let trust = ExternalTrustState::attest(&object, "vendor").unwrap();
    StudyBuilder::measurement_model(
        posterior_model(conditioned),
        analysis_binding(ErrorStructure::NonDifferential),
        MeasurementInput::LatentPosterior {
            outcome: y.to_vec(),
            draws: draws.to_vec(),
            draw_count: 3,
            covariates: Vec::new(),
            covariate_count: 0,
        },
        Some((&object, &trust)),
        &ctx(),
    )
    .unwrap()
    .estimate(&ctx())
    .unwrap()
}

#[doc = "antecedent-measurement-group 2004 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.external_latent_posterior_measurement measurement.external_latent_posterior.point.1 cov.posterior_slope.not_applicable.frequentist.none.l95.latent_posterior_point_matches_the_fixture.v2_validation_not_applicable.posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn latent_posterior_point_matches_the_fixture() {
    let y = [1.2, 2.0, 3.1, 4.2, 5.3, 6.1];
    let draws = [
        [0.1, 0.8, 1.6, 2.2, 3.1, 3.9],
        [0.3, 1.1, 1.4, 2.6, 2.8, 4.2],
        [0.2, 0.9, 1.9, 2.4, 3.3, 4.0],
    ];
    let flat: Vec<f64> = draws.iter().flatten().copied().collect();
    let hand = posterior_hand(&draws, &y);
    score_named(
        "latent_posterior_point_matches_the_fixture",
        "posterior",
        "propagation_chain.external_latent_posterior_measurement",
        "measurement.external_latent_posterior.point.1",
        "three_hand_imputations",
        "PosteriorSlope",
        6,
        || {
            let rubin = posterior_estimate(true, &y, &flat);
            let free = posterior_estimate(false, &y, &flat);
            vec![
                rubin.point(),
                rubin.standard_error().unwrap(),
                free.point(),
                free.standard_error().unwrap(),
            ]
        },
        &hand.map(|value| (value, 1e-9)),
    );
}
