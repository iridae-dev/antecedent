//! The noise-free trial contrast is 2.
//!
//! Source rows follow `1 + 2 t` exactly, so the transported contrast is 2.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::compiled_trial_aipw_learners::TrialAipwLearnersRequest;
use antecedent::analysis::declared_learners::LearnerFactories;
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_estimate::{
    LearnerSpec, LinearSpec, LogisticSpec, TrialAipwInput, TrialAipwOptions, TrialSampling,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_learn::{LearnerFactory, PredictionTask, resolve_for};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(values: &[f64]) {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "trial_aipw_matches_the_noise_free_contrast",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.trial_aipw_learner_transport")
    .for_product("transport.trial_aipw_caller_learners.point.1");
    tally.bind_validation(
        &Construction {
            query: "TrialContrast".into(),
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
            unit: Some("capability\tdesign_based.trial_aipw_learner_transport".into()),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn learners() -> LearnerFactories {
    let outcome: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(LearnerSpec::Linear(LinearSpec::default()), PredictionTask::Regression)
            .unwrap(),
    );
    let membership: Arc<dyn LearnerFactory> = Arc::from(
        resolve_for(
            LearnerSpec::Logistic(LogisticSpec::default()),
            PredictionTask::BinaryProbability,
        )
        .unwrap(),
    );
    LearnerFactories::new(outcome, membership, "outcome=linear;membership=logistic").unwrap()
}

/// A randomized source trial whose outcome is `1 + 2 t` exactly. Target rows carry no outcome.
fn input() -> TrialAipwInput {
    TrialAipwInput {
        features: vec![],
        covariates: vec![],
        outcome: (0..200)
            .map(|i| if i < 120 { 1.0 + 2.0 * f64::from(i % 2) } else { 0.0 })
            .collect(),
        treatment: (0..200).map(|i| i % 2 == 1).collect(),
        source: (0..200).map(|i| i < 120).collect(),
        randomization: vec![0.5; 200],
        sampling: TrialSampling::IndependentSamples,
    }
}

#[doc = "antecedent-measurement-group 2126 once"]
#[doc = "antecedent-measurement-assay capability:design_based.trial_aipw_learner_transport transport.trial_aipw_caller_learners.point.1 cov.trial_contrast.not_applicable.frequentist.none.l95.trial_aipw_matches_the_noise_free_contrast.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn trial_aipw_matches_the_noise_free_contrast() {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram =
        SelectionDiagram::try_new(graph, Vec::<antecedent_core::VariableId>::new()).unwrap();
    let query = TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: VariableId::from_raw(1),
            treatment: ContinuousDomain::new(
                VariableId::from_raw(0),
                GridSpec::Values(Arc::from([0.0, 1.0])),
            ),
        }),
        "trial",
        "target",
        [VariableId::from_raw(0)],
    );
    let ctx = ExecutionContext::for_tests(11);
    let estimate = Study::compile_trial_aipw_learners(
        TrialAipwLearnersRequest::new(
            diagram,
            query,
            input(),
            TrialAipwOptions {
                outcome: LearnerSpec::Linear(LinearSpec::default()),
                membership: LearnerSpec::Logistic(LogisticSpec::default()),
                folds: 3,
                bootstrap: 0,
                ..TrialAipwOptions::default()
            },
            learners(),
        ),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap()
    .estimate
    .estimate;
    assert!((estimate - 2.0).abs() < 1e-10, "{estimate}");
    score(&[estimate]);
}
