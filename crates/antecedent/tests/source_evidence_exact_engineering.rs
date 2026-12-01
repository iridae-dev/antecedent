//! Engineering tests of the surface `source_evidence_exact.rs` covers. `source_evidence_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent::analysis::source_evidence::SourceEvidence;
use antecedent::{RefuteSuite, Study};
use antecedent_contract::{CompositionStage, ResponseCoordinateLabels, ScientificQuantity};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::decision_artifact::contract_to_json;
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::Value;

fn source() -> SourceEvidence {
    let treatment: Vec<f64> = (0_u32..240).map(|i| (f64::from(i) / 17.).sin()).collect();
    let outcome: Vec<f64> = treatment.iter().map(|t| 1. + 2. * t).collect();
    let data =
        TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())])
            .unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let ctx = ExecutionContext::for_tests(51);
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.5].into()),
        ),
    });
    let prepared = Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let bytes = prepared
        .encode_contracted_result_with_quantity_labels(
            &result,
            "source-evidence-exact",
            &ctx,
            Some(&ResponseCoordinateLabels {
                outcome_units: "score",
                population_id: "target",
                transform_id: "identity",
            }),
        )
        .unwrap();
    SourceEvidence::from_result(&bytes).unwrap()
}

fn contract(c: &[ScientificQuantity]) -> DecisionContract {
    let action = |id: &str, inputs: Vec<ScientificQuantity>, utility: UtilityExpr| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs,
        utility,
    };
    DecisionContract {
        actions: vec![
            action(
                "a0",
                vec![c[0].clone(), c[1].clone()],
                UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Input(1)),
            ),
            action(
                "a1",
                vec![c[1].clone(), c[0].clone()],
                UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(0)),
            ),
            action(
                "a2",
                vec![c[1].clone()],
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(2.0)),
            ),
        ],
        utility_units: "score".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

fn wire(q: &ScientificQuantity) -> Value {
    serde_json::to_value(ScientificQuantityWire::from(q)).unwrap()
}

#[test]
fn contributors_are_the_coordinates_each_utility_reads_in_input_order() {
    let source = source();
    let c = source.coordinates().to_vec();
    let projected = source
        .project(
            &contract_to_json(&contract(&c)).unwrap(),
            &["a0".into(), "a1".into(), "a2".into()],
        )
        .unwrap();
    let summary = projected.summary();
    let contributors = summary["action_contributors"].as_array().unwrap();
    let got: Vec<(String, Vec<Value>)> = contributors
        .iter()
        .map(|entry| {
            (
                entry["action_id"].as_str().unwrap().to_owned(),
                entry["source_coordinates"].as_array().unwrap().clone(),
            )
        })
        .collect();
    assert_eq!(
        got,
        vec![
            ("a0".to_owned(), vec![wire(&c[0]), wire(&c[1])]),
            ("a1".to_owned(), vec![wire(&c[1]), wire(&c[0])]),
            ("a2".to_owned(), vec![wire(&c[1])]),
        ]
    );
}

#[test]
fn the_provenance_chain_has_the_hand_listed_links_before_and_after_projection() {
    let source = source();
    let c = source.coordinates().to_vec();
    let before = source.provenance_chain().unwrap();
    assert_eq!(before.links().len(), 5);
    let stages: BTreeSet<CompositionStage> =
        before.stages_behind("claim").unwrap().into_iter().collect();
    assert_eq!(
        stages,
        BTreeSet::from([
            CompositionStage::Claim,
            CompositionStage::Evidence,
            CompositionStage::CausalContract,
            CompositionStage::Data
        ])
    );

    let projected =
        source.project(&contract_to_json(&contract(&c)).unwrap(), &["a0".into()]).unwrap();
    let after = projected.provenance_chain().unwrap();
    assert_eq!(after.links().len(), 7);
    let stages: BTreeSet<CompositionStage> =
        after.stages_behind("claim").unwrap().into_iter().collect();
    assert_eq!(
        stages,
        BTreeSet::from([
            CompositionStage::Claim,
            CompositionStage::Transformation,
            CompositionStage::DecisionContract,
            CompositionStage::Evidence,
            CompositionStage::CausalContract,
            CompositionStage::Data
        ])
    );
    let projection =
        after.links().iter().find(|l| l.stage == CompositionStage::Transformation).unwrap();
    assert_eq!(projection.parents.len(), 2);
    let parent_stages: BTreeSet<CompositionStage> = projection
        .parents
        .iter()
        .map(|p| after.links().iter().find(|l| &l.id == p).unwrap().stage)
        .collect();
    assert_eq!(
        parent_stages,
        BTreeSet::from([CompositionStage::Evidence, CompositionStage::DecisionContract])
    );
}
