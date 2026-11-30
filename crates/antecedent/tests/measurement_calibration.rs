//! Point records for measurement corrections whose fixtures already pin a value.
//!
//! Binary and categorical rows use the algebra in `measurement_models.rs`.
//! Exposure, soft-exposure, detection, and latent-class rows use the frozen
//! oracle in `measurement_exposure_reference.json`. Each tolerance is the one
//! that fixture already uses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::StudyBuilder;
use antecedent::analysis::kernel_programs::exposure_measurement::{
    DetectionColumns, RepeatCodings, SoftExposureColumns, SoftExposureMethod,
};
use antecedent::analysis::{
    CategoricalTarget, MeasurementAnalysisBinding, MeasurementEstimate, MeasurementInput, Study,
};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, DifferentialAxis, ErrorStructure, MeasurementBinding,
    MeasurementKind, MeasurementModel, MeasurementParameters, MeasurementRoute,
    MeasurementVariable, ParameterEvidence, RepresentationVersion,
};
use antecedent_stats::measurement_error::{
    BinaryErrorRates, DetectionAdjusted, DetectionDeclaration, DetectionFunction,
    ExposureErrorStructure, ExposureOutcomeCounts, FalsePositiveRate, LatentClassConstraints,
    LatentClassSettings, ObservedClassSummary, TwoByTwoCounts, exposure_rates_from_validation,
};
use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};
use serde_json::Value;

const LEVEL: f64 = 0.95;
const TEST: &str = "measurement_point_matches_the_fixture";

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
    for returned in map_replicates(n_sim(), |_| compute()) {
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("every_component_within_the_fixture_tolerance");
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
    let structure = model.structure.clone();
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

#[doc = "antecedent-calibration-group 1988 grid"]
#[doc = "antecedent-calibration-assay capability:measurement.binary_misclassification measurement.binary_misclassification.point.1 cov.binary_prevalence.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.binary"]
#[doc = "antecedent-calibration-assay capability:measurement.probabilistic_categorical measurement.probabilistic_categorical.point.1 cov.categorical_proportion.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.categorical"]
#[doc = "antecedent-calibration-assay capability:measurement.exposure_misclassification measurement.exposure_misclassification.point.1 cov.exposure_log_odds.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.exposure"]
#[doc = "antecedent-calibration-assay capability:measurement.soft_exposure measurement.soft_exposure.point.1 cov.soft_exposure.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.soft"]
#[doc = "antecedent-calibration-assay capability:measurement.detection_dependent_prevalence measurement.detection_dependent_prevalence.point.1 cov.detection_prevalence.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.detection"]
#[doc = "antecedent-calibration-assay capability:measurement.repeat_codings_latent_class measurement.repeat_codings_latent_class.point.1 cov.latent_coding.not_applicable.frequentist.none.l95.measurement_point_matches_the_fixture.v2_validation_not_applicable.latent_class"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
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
        "measurement.binary_misclassification",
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
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let count = (p * n).round() as u64;
            ObservedClassSummary { count, mean: ybar, variance: 1.0 }
        })
        .collect();
    score_components(
        "categorical",
        "measurement.probabilistic_categorical",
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
        "measurement.exposure_misclassification",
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
        "measurement.soft_exposure",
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
        "measurement.detection_dependent_prevalence",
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
        "measurement.repeat_codings_latent_class",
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
#[doc = "antecedent-calibration-group 2002 once"]
#[doc = "antecedent-calibration-assay capability:measurement.classical_continuous_error measurement.classical_continuous_error.point.1 cov.classical_slope.not_applicable.frequentist.none.l95.classical_point_matches_the_fixture.v2_validation_not_applicable.classical"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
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
        "measurement.classical_continuous_error",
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
