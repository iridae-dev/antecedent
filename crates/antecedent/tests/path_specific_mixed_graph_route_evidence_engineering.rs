//! Engineering tests of the surface `path_specific_mixed_graph_route_evidence.rs` covers. `path_specific_mixed_graph_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{RefuteSuite, Study};
use antecedent_core::{CausalQuery, ExecutionContext, PathSpecificEffectQuery, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, Cpdag, DenseNodeId};
use serde_json::Value;

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/path_specific_mixed_graphs/expected.json"
    ))
    .unwrap()
}

fn expand(case: &Value) -> TabularData {
    let columns: Vec<&str> =
        case["columns"].as_array().unwrap().iter().map(|column| column.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in case["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (index, name) in columns.iter().enumerate() {
            values[index].extend(std::iter::repeat_n(cell[name].as_f64().unwrap(), count));
        }
    }
    // The rows are read in a fixed interleaved order, so that consecutive rows (the blocks a
    // TemporalAdmg draw weights together) do not follow the sorted cells of the table.
    let rows = values[0].len();
    let order: Vec<usize> = (0..rows).map(|row| (row * 97) % rows).collect();
    assert_eq!(order.iter().collect::<std::collections::BTreeSet<_>>().len(), rows);
    let shuffled: Vec<Vec<f64>> =
        values.iter().map(|column| order.iter().map(|&row| column[row]).collect()).collect();
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(&shuffled).map(|(name, values)| (*name, values.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(case: &Value, name: &str) -> u32 {
    let index = case["columns"]
        .as_array()
        .unwrap()
        .iter()
        .position(|column| column.as_str() == Some(name))
        .unwrap();
    u32::try_from(index).unwrap()
}

fn query(case: &Value) -> PathSpecificEffectQuery {
    let query = &case["query"];
    PathSpecificEffectQuery::binary(
        VariableId::from_raw(node(case, query["treatment"].as_str().unwrap())),
        VariableId::from_raw(node(case, query["outcome"].as_str().unwrap())),
    )
    .with_path_nodes(
        query["path_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|name| VariableId::from_raw(node(case, name.as_str().unwrap())))
            .collect::<Vec<_>>(),
    )
    .with_max_len(4)
}

fn edges(case: &Value, graph: &Value, key: &str) -> Vec<(DenseNodeId, DenseNodeId)> {
    graph[key]
        .as_array()
        .map(|list| {
            list.iter()
                .map(|edge| {
                    (
                        DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                        DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

fn admg(case: &Value) -> Admg {
    let graph = &case["graph"];
    let mut admg =
        Admg::with_variables(u32::try_from(case["columns"].as_array().unwrap().len()).unwrap());
    for (from, to) in edges(case, graph, "directed_edges") {
        admg.insert_directed(from, to).unwrap();
    }
    for (left, right) in edges(case, graph, "bidirected_edges") {
        admg.insert_bidirected(left, right).unwrap();
    }
    admg
}

/// The class whose completions disagree publishes the identified set the generator derives: the
/// generating completion's effect below, the adjusted completion's above, and the completion with
/// no directed path through the selected child as unidentified mass.
#[test]
fn a_collider_class_publishes_the_enumerated_identified_set() {
    let fixture = pin();
    let case = &fixture["collider_class"];
    let mut cpdag = Cpdag::with_variables(4);
    for edge in case["cpdag"]["directed_edges"].as_array().unwrap() {
        cpdag
            .insert_directed(
                DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
            )
            .unwrap();
    }
    for edge in case["cpdag"]["undirected_edges"].as_array().unwrap() {
        cpdag
            .insert_undirected(
                DenseNodeId::from_raw(node(case, edge[0].as_str().unwrap())),
                DenseNodeId::from_raw(node(case, edge[1].as_str().unwrap())),
            )
            .unwrap();
    }
    let result = Study::tabular(expand(case))
        .graph(cpdag)
        .query(CausalQuery::PathSpecific(query(case)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(2_125))
        .unwrap();
    let mixture = result.structural_response.as_ref().expect("a partially identified class");
    let set = mixture.identified_set.as_ref().expect("an identified set over the completions");
    let truth = &case["truth"];
    // The completion with no selected path identifies a structural zero. The reference
    // still independently pins the generating and adjusted completion values.
    let generating = fixture["routed_markov"]["truth"]["path_specific_effect"].as_f64().unwrap();
    assert!(generating > 0.0);
    assert!((set.lower[0] - truth["identified_set_lower"].as_f64().unwrap()).abs() < 1e-9);
    assert!((set.upper[0] - truth["identified_set_upper"].as_f64().unwrap()).abs() < 1e-9);
    assert!(
        (mixture.unidentified_mass - truth["unidentified_mass"].as_f64().unwrap()).abs() < 1e-12,
        "the structurally zero completion is identified: {}",
        mixture.unidentified_mass
    );
}

/// A latent common cause of the selected child and the complementary child puts both in one
/// district: the path is a recanting district and is refused, never estimated.
#[test]
fn a_recanting_district_is_refused_with_a_typed_reason() {
    let fixture = pin();
    let case = &fixture["district_admg"];
    let mut graph = admg(case);
    graph
        .insert_bidirected(
            DenseNodeId::from_raw(node(case, "a")),
            DenseNodeId::from_raw(node(case, "b")),
        )
        .unwrap();
    let study = Study::tabular(expand(case))
        .graph(graph)
        .query(CausalQuery::PathSpecific(query(case)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .expect("the study builds; identification refuses at run");
    let error = study.run(&ExecutionContext::for_tests(2_126)).unwrap_err();
    assert!(
        matches!(&error, antecedent::CausalError::NotIdentified { .. })
            && error.reason_code() == Some("effect_not_identified"),
        "{error}"
    );
}

/// The case's table with every count multiplied by `scale`, the same law on more rows.
fn scaled(case: &Value, scale: u64) -> Value {
    let mut case = case.clone();
    for cell in case["contingency_table"].as_array_mut().unwrap() {
        let count = cell["count"].as_u64().unwrap();
        cell["count"] = Value::from(count * scale);
    }
    case
}

/// On the exact-law table the refuter states run and pass, and the cross-world placebo is
/// declared not run: the district formula sums the selected child out, so permuting its column
/// cannot move the effect. A bootstrap refit on the unscaled table can also
/// refuse when a required probability cell is empty.
#[test]
fn the_validation_states_run_on_the_exact_law_and_decline_what_they_cannot_check() {
    let fixture = pin();
    let refused = |result: &antecedent::StudyResult| -> Vec<String> {
        result
            .diagnostics
            .iter()
            .filter(|d| d.code.as_ref() == "refute.functional.refuter_refused")
            .flat_map(|d| d.fields.iter())
            .filter(|(key, _)| key.as_ref() == "refuter")
            .map(|(_, value)| value.to_string())
            .collect()
    };
    for (scale, suite, expected) in
        [(1, RefuteSuite::Full, 4), (40, RefuteSuite::Cheap, 3), (40, RefuteSuite::Full, 5)]
    {
        let case = scaled(&fixture["district_admg"], scale);
        let result = Study::tabular(expand(&case))
            .graph(admg(&case))
            .query(CausalQuery::PathSpecific(query(&case)))
            .refute(suite)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(5))
            .unwrap();
        assert_eq!(result.refutations.len(), expected, "scale {scale} {suite:?}");
        for report in &result.refutations {
            assert!(report.passed, "scale {scale} {suite:?}: {}", report.refuter);
            assert!((report.original_ate - 0.125).abs() < 1e-12);
        }
        assert!(
            refused(&result).iter().any(|refuter| refuter == "target.cross_world_placebo"),
            "scale {scale} {suite:?}"
        );
        if scale == 1 {
            assert!(
                !refused(&result).is_empty(),
                "the refused bootstrap is recorded as a refused refuter"
            );
        }
    }
}
