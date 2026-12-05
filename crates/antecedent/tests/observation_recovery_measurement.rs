//! Binary observation recovery against the enumerated full law.
//!
//! Treatment `X0`, outcome `X1`, confounder `O`, with `R0 <- O` and `R1 <- X0`.
//! The recovered `P(X, O)` is the joint of those mechanisms, and each
//! intervention `P(X1 = 1 | do(X0))` is that joint with `X0` set.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::sync::Arc;

use antecedent::StudyBuilder;
use antecedent_core::{ExecutionContext, Value};
use antecedent_expr::{Assignment, ExactEvaluationLimits};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{RecoveredEffectQuery, RecoveryLimits};
use recovery_scm::{MModel, v};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const EDGES: [(u32, u32); 3] = [(2, 0), (2, 1), (0, 1)];

fn model() -> MModel {
    MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 17).expect("model")
}

fn effect(model: &MModel) -> RecoveredEffectQuery {
    let mut graph = Admg::empty();
    for node in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(node))).unwrap();
    }
    for (from, to) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    RecoveredEffectQuery { graph, outcomes: Arc::from([v(1)]), treatments: Arc::from([v(0)]) }
}

fn p_one(point: &antecedent_expr::ExactDistribution) -> f64 {
    point.probabilities[point.atoms.iter().position(|atom| atom[0].as_f64() == Some(1.0)).unwrap()]
}

#[doc = "antecedent-measurement-group 2107 once"]
#[doc = "antecedent-measurement-assay capability:design_based.observation_recovery_estimate recovery.binary_observation.values.1 cov.observation_recovery.not_applicable.frequentist.none.l95.recovery_matches_the_enumerated_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn recovery_matches_the_enumerated_law() {
    let unit = "design_based.observation_recovery_estimate";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "recovery_matches_the_enumerated_law",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("recovery.binary_observation.values.1");
    let ctx = ExecutionContext::for_tests(1);
    let model = model();
    let result = StudyBuilder::observation_recovery(
        model.graph.clone(),
        &model.query(),
        model.catalog(),
        Some(effect(&model)),
        RecoveryLimits::default(),
        antecedent::RecoveryEvaluation {
            observed: model.observed_law(),
            requests: [0.0, 1.0]
                .iter()
                .map(|level| Assignment::from_pairs([(v(0), Value::f64(*level))]))
                .collect(),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx,
    )
    .expect("prepared")
    .estimate(&ctx)
    .expect("estimate");
    let truth = model.truth();
    let mut values = result.recovered().law().probabilities().to_vec();
    let effects: Vec<f64> = result.effects().iter().map(p_one).collect();
    let recovered_matches = values.len() == truth.len()
        && values.iter().zip(&truth).all(|(got, want)| (got - want).abs() < 1e-12);
    let effects_match = effects.len() == 2
        && effects
            .iter()
            .zip([0usize, 1])
            .all(|(got, level)| (got - model.interventional(1, 0, level)).abs() < 1e-12);
    assert!(recovered_matches && effects_match, "{values:?} {effects:?} vs {truth:?}");
    values.extend(effects);
    tally.bind_validation(
        &Construction {
            query: "ObservationRecovery".into(),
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
            row_count: truth.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
