//! Selection frequencies of a tabulated structure search.
//!
//! Six resamples were requested and five returned a structure: the reference
//! chain three times, one collider, and one sparse graph. The chain's frequency
//! is `3/5`, the pair `0-1` is in every success, the pair `1-2` is in four, and
//! the pair `0-2` is in none. The `1-2` marks split `3/5` undirected and `1/5`
//! directed. A reference absent from both of two successes has frequency 0.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use antecedent::analysis::published_stability_frequencies;
use antecedent_core::{ExecutionContext, NodeRef, VariableId};
use antecedent_discovery::selective::{DiscoveredStructure, StructureNode};
use antecedent_graph::Cpdag;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn node(v: u32) -> NodeRef {
    NodeRef::Static(VariableId::from_raw(v))
}

fn cpdag(edges: &[(u32, u32, bool)]) -> DiscoveredStructure {
    let mut graph = Cpdag::empty();
    let ids: Vec<_> = (0..3).map(|v| graph.add_node(node(v)).unwrap()).collect();
    for &(a, b, directed) in edges {
        if directed {
            graph.insert_directed(ids[a as usize], ids[b as usize]).unwrap();
        } else {
            graph.insert_undirected(ids[a as usize], ids[b as usize]).unwrap();
        }
    }
    DiscoveredStructure::from_cpdag(&graph)
}

fn static_node(v: u32) -> StructureNode {
    StructureNode::from_node_ref(node(v))
}

#[doc = "antecedent-measurement-group 2151 once"]
#[doc = "antecedent-measurement-assay capability:discovery.structure_stability_frequencies discovery.structure_posterior.stability_frequencies cov.stability_frequencies.not_applicable.frequentist.none.l95.frequencies_match_the_hand_counts.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn frequencies_match_the_hand_counts() {
    antecedent::evidence_unit!("capability", "discovery.structure_stability_frequencies");
    let ctx = ExecutionContext::for_tests(3);
    let chain = cpdag(&[(0, 1, false), (1, 2, false)]);
    let collider = cpdag(&[(0, 1, true), (2, 1, true)]);
    let sparse = cpdag(&[(0, 1, false)]);
    let resamples = [chain.clone(), chain.clone(), chain.clone(), collider, sparse.clone()];
    let mixed = published_stability_frequencies(chain.clone(), &resamples, 6, &ctx).unwrap();
    let pair = mixed
        .edges
        .iter()
        .find(|edge| (edge.a, edge.b) == (static_node(1), static_node(2)))
        .unwrap();
    let absent =
        published_stability_frequencies(chain, &[sparse.clone(), sparse], 2, &ctx).unwrap();
    let missing = absent
        .edges
        .iter()
        .find(|edge| (edge.a, edge.b) == (static_node(1), static_node(2)))
        .unwrap();
    let got = vec![
        f64::from(mixed.requested),
        f64::from(mixed.succeeded),
        f64::from(mixed.failed),
        mixed.reference_frequency,
        mixed.adjacency_frequency(static_node(0), static_node(1)),
        mixed.adjacency_frequency(static_node(2), static_node(1)),
        mixed.adjacency_frequency(static_node(0), static_node(2)),
        pair.marks[0].frequency,
        pair.marks[1].frequency,
        absent.reference_frequency,
        missing.frequency,
    ];
    let want = [6.0, 5.0, 1.0, 0.6, 1.0, 0.8, 0.0, 0.6, 0.2, 0.0, 0.0];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "frequencies_match_the_hand_counts",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "discovery.structure_stability_frequencies")
    .for_product("discovery.structure_posterior.stability_frequencies");
    tally.bind_validation(
        &Construction {
            query: "StabilityFrequencies".into(),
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
            unit: Some("capability\tdiscovery.structure_stability_frequencies".into()),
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
