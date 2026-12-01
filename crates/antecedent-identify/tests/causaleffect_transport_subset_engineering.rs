//! Engineering tests of the surface `causaleffect_transport_subset.rs` covers. `causaleffect_transport_subset.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    ContinuousDomain, GridSpec, ResponseFunctional, ResponseQuery, TransportQuery, VariableId,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{TransportFormula, TransportIdentification, TransportIdentifier};

fn dense(graph: &Admg, id: VariableId) -> DenseNodeId {
    graph
        .dense_of_static(id)
        .unwrap_or_else(|| panic!("transport fixture has no static node {}", id.raw()))
}

fn mean_curve_query(treatment: VariableId, outcome: VariableId) -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome,
            treatment: ContinuousDomain::new(
                treatment,
                GridSpec::Values(Arc::from([0.0_f64, 1.0])),
            ),
        }),
        "source",
        "target",
        [treatment],
    )
}

fn fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/causaleffect_transport_subset/expected.json"
    ))
    .unwrap()
}

/// The two actual R formula forms, including the target-domain star and sum.
/// Other forms require a reviewed comparator rather than a guessed class.
fn oracle_shape(expression: &str) -> Option<(&'static str, &'static [&'static str])> {
    match expression {
        "P^*(Y|X)" => Some(("direct", &[])),
        "\\sum_{Z}P^*(Y|Z,X)P^*(Z)" => Some(("standardize", &["Z"])),
        _ => None,
    }
}

#[test]
fn corrupted_oracle_expressions_cannot_borrow_local_formula_labels() {
    for expression in ["P^*(X|Y)", "\\sum_{Z}P^*(Y|Z,X)P^*(Z)"] {
        let mut changed = fixture();
        changed["cases"][0]["oracle"]["expression"] = expression.into();
        changed["reference"]["outputs"]["direct_irrelevant_selection"] = expression.into();
        assert!(std::panic::catch_unwind(|| assert_frozen_fixture(&changed)).is_err());
    }
}

fn assert_frozen_fixture(fixture: &serde_json::Value) {
    let cases = fixture["cases"].as_array().unwrap();
    let oracle_outputs = &fixture["reference"]["outputs"];
    assert_eq!(cases.len(), 2);

    for case in cases {
        let id = case["id"].as_str().unwrap();
        let ante = &case["antecedent"];
        let nodes = ante["nodes"].as_array().unwrap();
        let mut graph = Admg::with_variables(u32::try_from(nodes.len()).unwrap());
        for edge in ante["directed"].as_array().unwrap() {
            let from = nodes.iter().position(|n| n.as_str() == edge[0].as_str()).unwrap();
            let to = nodes.iter().position(|n| n.as_str() == edge[1].as_str()).unwrap();
            graph
                .insert_directed(
                    dense(&graph, VariableId::from_raw(u32::try_from(from).unwrap())),
                    dense(&graph, VariableId::from_raw(u32::try_from(to).unwrap())),
                )
                .unwrap();
        }
        let selection: Vec<VariableId> = ante["selection_targets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| {
                let idx = nodes.iter().position(|n| n.as_str() == name.as_str()).unwrap();
                VariableId::from_raw(u32::try_from(idx).unwrap())
            })
            .collect();
        let treatment_name = ante["treatment"].as_str().unwrap();
        let outcome_name = ante["outcome"].as_str().unwrap();
        let treatment = VariableId::from_raw(
            u32::try_from(nodes.iter().position(|n| n.as_str() == Some(treatment_name)).unwrap())
                .unwrap(),
        );
        let outcome = VariableId::from_raw(
            u32::try_from(nodes.iter().position(|n| n.as_str() == Some(outcome_name)).unwrap())
                .unwrap(),
        );
        let diagram = SelectionDiagram::try_new(graph, selection).unwrap();
        let result = TransportIdentifier::new()
            .identify(&diagram, &mean_curve_query(treatment, outcome))
            .unwrap();

        let expected = &case["expected"];
        let expression = case["oracle"]["expression"].as_str().unwrap();
        let (oracle_kind, oracle_over) =
            oracle_shape(expression).expect("unreviewed R formula form");
        assert_eq!(expected["formula_kind"].as_str().unwrap(), oracle_kind, "{id}");

        assert_eq!(
            expected["transportable"].as_bool().unwrap(),
            matches!(result, TransportIdentification::Transportable { .. }),
            "{id}"
        );
        match result {
            TransportIdentification::Transportable { formula, certificate } => {
                assert_eq!(certificate.rule.as_ref(), expected["rule"].as_str().unwrap(), "{id}");
                match (oracle_kind, formula) {
                    ("direct", TransportFormula::Direct(_)) => {}
                    ("standardize", TransportFormula::Standardize { over, .. }) => {
                        let expected_over: Vec<_> = expected["over"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_str().unwrap())
                            .collect();
                        let got: Vec<_> = over
                            .iter()
                            .map(|vid| nodes[vid.as_usize()].as_str().unwrap())
                            .collect();
                        assert_eq!(got, expected_over, "{id}");
                        assert_eq!(
                            got.as_slice(),
                            oracle_over,
                            "{id}: actual R summation variables"
                        );
                    }
                    (kind, _) => panic!("{id}: unexpected formula variant for kind {kind}"),
                }
            }
            TransportIdentification::NotCertified(refusal) => {
                panic!("{id}: expected transportable, got refusal: {}", refusal.reason);
            }
            TransportIdentification::MissingEvidence(missing) => {
                panic!("{id}: expected transportable, got missing evidence: {}", missing.reason);
            }
        }
        assert_eq!(
            case["oracle"]["expression"].as_str().unwrap(),
            oracle_outputs[id].as_str().unwrap(),
            "{id}: fixture oracle expression drifted from reference.outputs"
        );
    }
}

/// The fixture above only exercises the frozen causaleffect oracle, which we only ever
/// invoked for cases inside Antecedent's certified sID subset (see the crate README).
/// It therefore never checks the fail-closed `NotCertified` path, which is the entire
/// point of the conservative design in `TransportIdentifier::identify`.
///
/// This test is NOT oracle-backed: fabricating a causaleffect expression for a case we
/// never ran through the R package would misrepresent a black-box parity claim. Instead
/// it constructs, directly in Rust, a selection diagram with a two-node c-component
/// (`Z <-> Y` with `Z` also a directed parent of `Y`) whose relevant selection node `Z`
/// reaches the outcome `Y`. This lies outside every implemented sound rule:
/// - not `transport.sid.direct` (selection reaches the outcome);
/// - not `transport.sid.standardize` (the standardizer `Z` has a bidirected neighbor,
///   so it is not an exogenous singleton district);
/// - not `transport.sid.s_admissible` (Z and Y share a district, so no subset of
///   standardizers m-separates the outcome from the selection node);
/// - not `transport.sid.singleton_c_components` (the district containing Z and Y has
///   two nodes, so `district_count < node_count`).
///
/// See `assurance/verification/conformance/response/causaleffect_transport_subset/README.md` for what is and
/// is not oracle-backed in this file.
#[test]
fn multinode_c_component_outside_certified_subset_is_not_certified() {
    let nodes = ["X", "Z", "Y"];
    let x = VariableId::from_raw(0);
    let z = VariableId::from_raw(1);
    let y = VariableId::from_raw(2);

    let mut graph = Admg::with_variables(u32::try_from(nodes.len()).unwrap());
    graph.insert_directed(dense(&graph, x), dense(&graph, y)).unwrap();
    graph.insert_directed(dense(&graph, z), dense(&graph, y)).unwrap();
    graph.insert_bidirected(dense(&graph, z), dense(&graph, y)).unwrap();

    let diagram = SelectionDiagram::try_new(graph, [z]).unwrap();
    let result = TransportIdentifier::new().identify(&diagram, &mean_curve_query(x, y)).unwrap();

    match result {
        TransportIdentification::NotCertified(refusal) => {
            assert_eq!(
                &*refusal.reason, "transport.sid.multinode_c_component_not_implemented",
                "expected the general multi-node c-component refusal, got {}",
                refusal.reason
            );
        }
        TransportIdentification::Transportable { .. } => {
            panic!(
                "diagram was constructed to fall outside every certified rule; \
                 a Transportable result here would be an unsound (over-)claim"
            );
        }
        TransportIdentification::MissingEvidence(missing) => {
            panic!(
                "diagram was constructed with a source experiment; missing evidence \
                 ({}) is the wrong refusal",
                missing.reason
            );
        }
    }
}
