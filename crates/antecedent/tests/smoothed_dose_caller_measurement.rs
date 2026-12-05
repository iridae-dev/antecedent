//! The caller-learner smoothed dose matches the independent oracle.
//!
//! At doses 1, 2 and 3 the oracle estimates are `1.478086318057225`,
//! `5.122896086152956` and `9.171712667235408`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::compiled_smoothed_dose_learners::SmoothedDoseLearnersRequest;
use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent::estimate::SmoothedDoseOptions;
use antecedent_core::{ExecutionContext, SmoothedDoseTransportQuery, SmoothingKernel, VariableId};
use antecedent_estimate::{DoseBasis, SmoothedDoseInput, TrialSampling};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_learn::{LearnerFactory, PredictionTask, resolve_for};
use serde_json::Value;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const ORACLE: [f64; 3] = [1.478_086_318_057_225, 5.122_896_086_152_956, 9.171_712_667_235_408];

fn case() -> Value {
    serde_json::from_str::<Value>(include_str!(
        "../../antecedent-estimate/tests/oracle_data/smoothed_dose_declared_reference.json"
    ))
    .unwrap()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "weights_only_extreme_weight")
        .unwrap()
        .clone()
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(3);
    for (from, to) in [(0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    SelectionDiagram::try_new(graph, vec![VariableId::from_raw(0)]).unwrap()
}

#[doc = "antecedent-measurement-group 2128 once"]
#[doc = "antecedent-measurement-assay capability:design_based.smoothed_dose_learner_transport transport.smoothed_dose_caller_learners.values.1 cov.smoothed_dose.not_applicable.frequentist.none.l95.smoothed_dose_matches_the_oracle.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn smoothed_dose_matches_the_oracle() {
    let case = case();
    let options = SmoothedDoseOptions {
        folds: 3,
        basis: DoseBasis {
            degree: u8::try_from(case["degree"].as_u64().unwrap()).unwrap(),
            knots: floats(&case["knots"]),
            interactions: case["interactions"].as_bool().unwrap(),
        },
        min_membership_probability: 0.02,
        min_local_ess: 2.0,
        min_distinct_doses: 2,
        ..SmoothedDoseOptions::default()
    };
    let outcome: Arc<dyn LearnerFactory> =
        Arc::from(resolve_for(options.outcome, PredictionTask::Regression).unwrap());
    let membership: Arc<dyn LearnerFactory> =
        Arc::from(resolve_for(options.membership, PredictionTask::BinaryProbability).unwrap());
    let learners = LearnerFactories::new(outcome, membership, "library learners").unwrap();
    let rows = SmoothedDoseInput {
        features: vec![0],
        covariates: vec![floats(&case["covariate"])],
        outcome: floats(&case["outcome"]),
        dose: floats(&case["dose"]),
        dose_density: floats(&case["density"]),
        source: case["source"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect(),
        sampling: TrialSampling::NestedCohort,
        sampling_weights: Some(floats(&case["weights"])),
        cluster: None,
        serial_lag: None,
    };
    let query = SmoothedDoseTransportQuery {
        outcome: VariableId::from_raw(2),
        dose: VariableId::from_raw(1),
        source_population: Arc::from("trial"),
        target_population: Arc::from("target"),
        grid: Arc::from(floats(&case["grid"]).as_slice()),
        bandwidth: case["h"].as_f64().unwrap(),
        kernel: SmoothingKernel::Epanechnikov,
        dose_support: (0.0, 4.0),
        density_provenance: Arc::from("known"),
    };
    let ctx = ExecutionContext::for_tests(7);
    let run = Study::compile_smoothed_dose_learners(
        SmoothedDoseLearnersRequest::new(diagram(), query, rows, options, learners),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let got: Vec<f64> = run.estimate.grid.iter().map(|point| point.estimate).collect();
    assert!(
        got.iter().zip(ORACLE).all(|(a, b)| (a - b).abs() <= 1e-8 * b.abs().max(1.0)),
        "{got:?} vs {ORACLE:?}"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "smoothed_dose_matches_the_oracle", dgp: "hand_value", interval: "none" },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.smoothed_dose_learner_transport")
    .for_product("transport.smoothed_dose_caller_learners.values.1");
    tally.bind_validation(
        &Construction {
            query: "SmoothedDose".into(),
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
            unit: Some("capability\tdesign_based.smoothed_dose_learner_transport".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
