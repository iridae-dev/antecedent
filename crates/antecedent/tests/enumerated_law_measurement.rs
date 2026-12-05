//! Closed forms of two publishers.
//!
//! The eight-row factorial has `X` in `{-1, 1}`, measurement noise in `{-0.5, 0.5}`
//! and outcome noise in `{-0.7, 0.7}`. Reliability is `1 / 1.25 = 0.8`, so the
//! naive slope `2.4` corrects to `3` and the intercept stays `2`.
//! The frontdoor counts give `P(Y = 1 | do(X = 1), X' = 0)` by
//! `sum_m P(m | X = 1) P(Y = 1 | m, X' = 0)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "These fixtures retain behavioral coverage of the public compatibility entry points."
)]
#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::continuous_measurement::{
    ContinuousCorrectionSpec, CorrectionMethod, ErrorLocation, OutcomeLink,
};
use antecedent::counterfactual_id::{CounterfactualIdOptions, prepare_counterfactual_id};
use antecedent::{
    ContinuousErrorInput, MeasurementAnalysisBinding, MeasurementInput, StudyBuilder,
};
use antecedent_core::measurement_model::{
    ArmBinding, ErrorStructure, MeasurementBinding, MeasurementKind, MeasurementModel,
    MeasurementParameters, MeasurementRoute, MeasurementVariable, ParameterEvidence,
    RepresentationVersion,
};
use antecedent_core::{CounterfactualEventQuery, ExecutionContext, RegimeId, Value, VariableId};
use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const COUNTS: [u64; 8] = [30, 12, 7, 21, 9, 14, 25, 18];

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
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
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(
        &construction,
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn factorial() -> (Vec<f64>, Vec<f64>) {
    let mut y = Vec::new();
    let mut w = Vec::new();
    for sx in [-1.0, 1.0] {
        for su in [-1.0, 1.0] {
            for se in [-1.0, 1.0] {
                let x = sx;
                w.push(x + 0.5 * su);
                y.push(2.0 + 3.0 * x + 0.7 * se);
            }
        }
    }
    (y, w)
}

fn measurement_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "factorial-calibration".into(),
        route: MeasurementRoute::ClassicalContinuousError,
        indicator: MeasurementVariable {
            id: "schema:indicator".into(),
            kind: MeasurementKind::NoisyMisclassified,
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
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::ClassicalError {
            error_variance: 0.25,
            error_variance_standard_error: 0.0,
            min_reliability: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "test".into() },
    }
}

fn frontdoor_probability() -> f64 {
    let n = |x: usize, m: usize, y: usize| COUNTS[x * 4 + m * 2 + y] as f64;
    let nx = |x: usize| (0..2).flat_map(|m| (0..2).map(move |y| n(x, m, y))).sum::<f64>();
    let nxm = |x: usize, m: usize| n(x, m, 0) + n(x, m, 1);
    (0..2).map(|m| nxm(1, m) / nx(1) * n(0, m, 1) / nxm(0, m)).sum()
}

#[doc = "antecedent-measurement-group 2097 once"]
#[doc = "antecedent-measurement-assay capability:design_based.continuous_regression_calibration measurement.continuous_regression_calibration.point.1 cov.regression_calibration.not_applicable.frequentist.none.l95.regression_calibration_matches_the_factorial.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn regression_calibration_matches_the_factorial() {
    score(
        "design_based.continuous_regression_calibration",
        "measurement.continuous_regression_calibration.point.1",
        "regression_calibration_matches_the_factorial",
        "RegressionCalibration",
        8,
        || {
            let (y, w) = factorial();
            let ctx = ExecutionContext::for_tests(1);
            let input = MeasurementInput::ClassicalLinear {
                outcome: y.clone(),
                regressor: w.clone(),
                covariates: Vec::new(),
                covariate_count: 0,
                replicate_counts: None,
            };
            let binding = MeasurementAnalysisBinding {
                construct_id: "construct:latent".into(),
                population_id: "cohort".into(),
                regime_id: "observational".into(),
                arm_id: None,
                representation: RepresentationVersion {
                    coordinate_system_id: "scalar".into(),
                    version: 1,
                },
                representation_mapping: None,
                assumed_structure: ErrorStructure::NonDifferential,
            };
            let Ok(study) =
                StudyBuilder::measurement_model(measurement_model(), binding, input, None, &ctx)
            else {
                return (Vec::new(), false);
            };
            let request = ContinuousErrorInput {
                outcome: y,
                regressor: w,
                covariates: Vec::new(),
                covariate_count: 0,
                replicate_values: None,
                replicate_counts: None,
                spec: ContinuousCorrectionSpec {
                    location: ErrorLocation::Treatment,
                    link: OutcomeLink::Identity,
                    method: CorrectionMethod::RegressionCalibration,
                    bootstrap_replicates: 0,
                    seed: 31,
                },
            };
            let Ok(estimate) = study.estimate_continuous(request, &ctx) else {
                return (Vec::new(), false);
            };
            let values = vec![
                estimate.effect().coefficients[0],
                estimate.point(),
                estimate.naive_point().unwrap_or(f64::NAN),
                estimate.summary().reliability.unwrap_or(f64::NAN),
            ];
            let expected = [2.0, 3.0, 2.4, 0.8];
            let passed = values.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
            (values, passed)
        },
    );
}

#[doc = "antecedent-measurement-group 2098 once"]
#[doc = "antecedent-measurement-assay capability:structural.counterfactual_id_evaluation counterfactual.admg_exact_evaluation.values.1 cov.admg_exact.not_applicable.frequentist.none.l95.admg_exact_matches_the_count_table.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn admg_exact_matches_the_count_table() {
    score(
        "structural.counterfactual_id_evaluation",
        "counterfactual.admg_exact_evaluation.values.1",
        "admg_exact_matches_the_count_table",
        "AdmgExact",
        COUNTS.iter().sum(),
        || {
            let ctx = ExecutionContext::for_tests(3);
            let mut graph = Admg::with_variables(3);
            for (parent, child) in [(0u32, 1u32), (1, 2)] {
                if graph
                    .insert_directed(DenseNodeId::from_raw(parent), DenseNodeId::from_raw(child))
                    .is_err()
                {
                    return (Vec::new(), false);
                }
            }
            if graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).is_err()
            {
                return (Vec::new(), false);
            }
            let levels = vec![vec![0.0, 1.0], vec![0.0, 1.0], vec![0.0, 1.0]];
            let Ok(query) = CounterfactualEventQuery::effect_on_treated(
                VariableId::from_raw(0),
                1.0,
                0.0,
                VariableId::from_raw(2),
                1.0,
            ) else {
                return (Vec::new(), false);
            };
            let Ok(prepared) = prepare_counterfactual_id(
                graph,
                ["x", "m", "y"].map(str::to_owned).to_vec(),
                levels,
                &query,
                CounterfactualIdOptions::default(),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let total: u64 = COUNTS.iter().sum();
            let probabilities: Vec<f64> =
                COUNTS.iter().map(|count| *count as f64 / total as f64).collect();
            let axes: Vec<DiscreteAxis> = (0..3)
                .map(|variable| DiscreteAxis {
                    variable: VariableId::from_raw(variable),
                    values: vec![Value::f64(0.0), Value::f64(1.0)].into(),
                })
                .collect();
            let Ok(law) = ExactDiscreteLaw::try_empirical(
                "target",
                RegimeId::from_raw(0),
                [],
                axes,
                probabilities,
                "counts",
                LawTolerance::default(),
            ) else {
                return (Vec::new(), false);
            };
            let Ok(law) = law.with_empirical_counts(COUNTS.to_vec()) else {
                return (Vec::new(), false);
            };
            let Ok(effect) = prepared.evaluate(&law, &ctx) else {
                return (Vec::new(), false);
            };
            let expected = frontdoor_probability();
            let values = vec![effect.probability];
            (values, (effect.probability - expected).abs() < 1e-10)
        },
    );
}
