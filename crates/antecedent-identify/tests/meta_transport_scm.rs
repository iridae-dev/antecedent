//! Independent finite SCM enumeration for classical meta-transportability.
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)] // Exhaustive three-bit coordinates.
use antecedent_core::{
    ExecutionContext, VariableId,
};
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_identify::{
    ClassicalTransportResult, MetaSource, MetaTransportQuery, SidLimits, identify_meta_transport,
    verify_meta_s_hedge, verify_meta_transport,
};
use std::sync::Arc;
fn v(n: u32) -> VariableId {
    VariableId::from_raw(n)
}
fn d(n: u32) -> DenseNodeId {
    DenseNodeId::from_raw(n)
}

#[test]
fn four_node_meta_conformance_has_no_unchecked_obstructions() {
    let ctx = ExecutionContext::for_tests(17);
    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    let mut positives = 0;
    let mut negatives = 0;
    for directed in 0..64usize {
        for bidirected in 0..64usize {
            let mut graph = Admg::with_variables(4);
            for (edge, (a, b)) in edges.iter().enumerate() {
                if directed & (1 << edge) != 0 {
                    graph.insert_directed(d(*a), d(*b)).unwrap();
                }
                if bidirected & (1 << edge) != 0 {
                    graph.insert_bidirected(d(*a), d(*b)).unwrap();
                }
            }
            for (a, b) in [(2, 4), (4, 8), (6, 9), (15, 15), (0, 15)] {
                let query = MetaTransportQuery {
                    outcomes: Arc::from([v(3)]),
                    treatments: Arc::from([v(0)]),
                    target: Arc::from("target"),
                    sources: [("a", a), ("b", b)]
                        .into_iter()
                        .map(|(population, mask)| MetaSource {
                            population: population.into(),
                            selections: (0..4).filter(|n| mask & (1 << n) != 0).collect(),
                        })
                        .collect(),
                };
                match identify_meta_transport(&graph, &query, SidLimits::default(), &ctx).unwrap() {
                    ClassicalTransportResult::Identified(proof) => {
                        verify_meta_transport(&graph, &query, &proof, SidLimits::default(), &ctx)
                            .unwrap();
                        positives += 1;
                    }
                    ClassicalTransportResult::ProvenNonTransportable(witness) => {
                        verify_meta_s_hedge(&graph, &query, &witness, &ctx).unwrap();
                        negatives += 1;
                    }
                    ClassicalTransportResult::NotCertified => {
                        panic!("unchecked four-node obstruction: {directed} {bidirected} {a} {b}")
                    }
                }
            }
        }
    }
    assert!(positives > 1000 && negatives > 1000);
}
