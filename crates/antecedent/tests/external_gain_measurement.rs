//! The clamped external fit is least squares through the origin.
//!
//! Each row is `x0 = 0.7 tanh(x1) ± 0.1` with `x1` held fixed, so the paired noise
//! cancels and the gain is `0.7`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::compiled_external_feedback::ExternalFeedbackFitRequest;
use antecedent::estimate::external_cyclic_fit::ExternalFitPolicy;
use antecedent_core::ExecutionContext;
use antecedent_model::external_mechanism::{
    DerivativeDeclaration, ExternalFeedbackSystem, ExternalFitParameter,
    ExternalMechanismImplementation, ExternalMechanismSpec, MechanismRegistry, SystemEquation,
};
use antecedent_model::nonlinear_equilibrium::{
    Activation, Clamp, Equation, EquilibriumError, RegimeRow,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const CONTENT: &[u8] = b"lab/saturating v1: p0 * tanh(x)";

struct Saturating {
    spec: ExternalMechanismSpec,
}

impl Saturating {
    fn new() -> Arc<Self> {
        let mut spec = ExternalMechanismSpec::for_content(
            "lab/saturating",
            "1",
            CONTENT,
            vec![1],
            vec!["gain".into()],
            DerivativeDeclaration::Analytic,
        );
        spec.input_lipschitz = Some(vec![0.9]);
        Arc::new(Self { spec })
    }
}

impl ExternalMechanismImplementation for Saturating {
    fn spec(&self) -> ExternalMechanismSpec {
        self.spec.clone()
    }
    fn content(&self) -> &[u8] {
        CONTENT
    }
    fn value(&self, inputs: &[f64], parameters: &[f64]) -> Result<f64, EquilibriumError> {
        Ok(parameters[0] * inputs[0].tanh())
    }
    fn input_gradient(
        &self,
        inputs: &[f64],
        parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![parameters[0] * (1.0 - inputs[0].tanh().powi(2))]))
    }
    fn parameter_gradient(
        &self,
        inputs: &[f64],
        _parameters: &[f64],
    ) -> Result<Option<Vec<f64>>, EquilibriumError> {
        Ok(Some(vec![inputs[0].tanh()]))
    }
}

fn rows() -> Vec<RegimeRow> {
    [-2.0_f64, -1.0, 0.5, 1.0, 2.0]
        .into_iter()
        .flat_map(|x| {
            [-0.1, 0.1].map(|noise| RegimeRow {
                values: vec![0.7 * x.tanh() + noise, x],
                clamps: vec![Clamp { variable: 1, value: x }],
            })
        })
        .collect()
}

fn gain(system: &ExternalFeedbackSystem) -> f64 {
    let SystemEquation::External { parameters, .. } = &system.equations[0] else {
        panic!("external equation");
    };
    parameters[0]
}

#[doc = "antecedent-measurement-group 2127 once"]
#[doc = "antecedent-measurement-assay capability:cyclic.external_feedback_fit cyclic.external_mechanisms.point.1 cov.external_gain.not_applicable.frequentist.none.l95.external_gain_matches_the_least_squares.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn external_gain_matches_the_least_squares() {
    let implementation = Saturating::new();
    let rows = rows();
    let closed = {
        let xs: Vec<f64> = rows.iter().map(|row| row.values[1].tanh()).collect();
        let ys: Vec<f64> = rows.iter().map(|row| row.values[0]).collect();
        xs.iter().zip(&ys).map(|(x, y)| x * y).sum::<f64>() / xs.iter().map(|x| x * x).sum::<f64>()
    };
    assert!((closed - 0.7).abs() < 1e-12, "{closed}");
    let mut registry = MechanismRegistry::new();
    registry.register(implementation.clone()).unwrap();
    let system = ExternalFeedbackSystem {
        equations: vec![
            SystemEquation::External {
                id: "response".into(),
                intercept: 0.0,
                parameters: vec![0.0],
                mechanism: implementation.spec(),
            },
            SystemEquation::Builtin {
                equation: Equation {
                    id: "feedback".into(),
                    intercept: 0.0,
                    weights: vec![0.2, 0.0],
                    activation: Activation::Tanh,
                    expression: None,
                    parameters: vec![],
                },
            },
        ],
        noise_covariance: vec![1.0, 0.0, 0.0, 1.0],
    };
    let ctx = ExecutionContext::for_tests(7);
    let run = Study::compile_external_feedback_fit(ExternalFeedbackFitRequest::new(
        system,
        vec![ExternalFitParameter::Parameter { equation: 0, parameter: 0 }],
        rows,
        ExternalFitPolicy::default(),
    ))
    .unwrap()
    .execute(Some(&registry), &ctx)
    .unwrap();
    let fitted = gain(&run.fit.system);
    assert!((fitted - closed).abs() < 1e-6, "{fitted} vs {closed}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "external_gain_matches_the_least_squares",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "cyclic.external_feedback_fit")
    .for_product("cyclic.external_mechanisms.point.1");
    tally.bind_validation(
        &Construction {
            query: "ExternalGain".into(),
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
            unit: Some("capability\tcyclic.external_feedback_fit".into()),
        },
        ScopeFacts {
            row_count: 1,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&vec![fitted], true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
