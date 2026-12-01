//! Bounded DAG completions of a supplied CPDAG.
//!
//! The expected completion sets come from an independent brute force: every
//! orientation of the skeleton, filtered to the acyclic, v-structure-preserving
//! ones that keep the CPDAG's directed edges. Nothing here reuses the library's
//! enumeration.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

use antecedent_core::{
    ExecutionContext, SearchLimits, VariableId,
};
use antecedent_graph::{Cpdag, DenseNodeId};
use antecedent_identify::sid::cpdag_completion::{
    CpdagCompletionInput, CpdagEnumeration, enumerate_cpdag_completions,
};

const BIG: SearchLimits = SearchLimits { operations: 1_000_000, depth: 64 };

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

type Edges = Vec<(u32, u32)>;

struct Case {
    name: &'static str,
    nodes: u32,
    undirected: Edges,
    directed: Edges,
    total: usize,
}

fn cases() -> Vec<Case> {
    let case = |name, nodes, undirected: &[(u32, u32)], directed: &[(u32, u32)], total| Case {
        name,
        nodes,
        undirected: undirected.to_vec(),
        directed: directed.to_vec(),
        total,
    };
    vec![
        case("chain", 3, &[(0, 1), (1, 2)], &[], 3),
        case("collider", 3, &[], &[(0, 1), (2, 1)], 1),
        case("triangle", 3, &[(0, 1), (1, 2), (0, 2)], &[], 6),
        // An undirected tree has one completion per root.
        case("star_five", 5, &[(0, 1), (0, 2), (0, 3), (0, 4)], &[], 5),
        case("collider_and_pair", 5, &[(3, 4)], &[(0, 2), (1, 2)], 2),
        // A 3-path (3 completions) beside a triangle (6): 18.
        case("six_nodes", 6, &[(0, 1), (1, 2), (3, 4), (4, 5), (3, 5)], &[], 18),
    ]
}

fn cpdag(case: &Case) -> Cpdag {
    let mut graph = Cpdag::with_variables(case.nodes);
    for (a, b) in &case.undirected {
        graph.insert_undirected(d(*a), d(*b)).unwrap();
    }
    for (a, b) in &case.directed {
        graph.insert_directed(d(*a), d(*b)).unwrap();
    }
    graph
}

fn acyclic(nodes: u32, edges: &[(u32, u32)]) -> bool {
    let mut indegree = vec![0_usize; nodes as usize];
    for (_, child) in edges {
        indegree[*child as usize] += 1;
    }
    let mut ready = (0..nodes).filter(|i| indegree[*i as usize] == 0).collect::<Vec<_>>();
    let mut seen = 0;
    while let Some(node) = ready.pop() {
        seen += 1;
        for (parent, child) in edges {
            if *parent == node {
                indegree[*child as usize] -= 1;
                if indegree[*child as usize] == 0 {
                    ready.push(*child);
                }
            }
        }
    }
    seen == nodes as usize
}

/// Every orientation of the skeleton that keeps the CPDAG's directed edges, has
/// no directed cycle and has exactly the CPDAG's unshielded colliders.
fn oracle(case: &Case) -> BTreeSet<Edges> {
    let skeleton = case
        .undirected
        .iter()
        .chain(&case.directed)
        .map(|(a, b)| (*a.min(b), *a.max(b)))
        .collect::<Vec<_>>();
    let adjacent = |x: u32, y: u32| skeleton.contains(&(x.min(y), x.max(y)));
    let colliders = |edges: &[(u32, u32)]| {
        let mut out = BTreeSet::new();
        for (x, y) in edges {
            for (z, y2) in edges {
                if y == y2 && x < z && !adjacent(*x, *z) {
                    out.insert((*x, *y, *z));
                }
            }
        }
        out
    };
    let target = colliders(&case.directed);
    let mut result = BTreeSet::new();
    for mask in 0..(1_u32 << skeleton.len()) {
        let edges = skeleton
            .iter()
            .enumerate()
            .map(|(i, (a, b))| if (mask >> i) & 1 == 1 { (*a, *b) } else { (*b, *a) })
            .collect::<Vec<_>>();
        let keeps_directed = case.directed.iter().all(|e| edges.contains(e));
        if keeps_directed && colliders(&edges) == target && acyclic(case.nodes, &edges) {
            let mut sorted = edges;
            sorted.sort_unstable();
            result.insert(sorted);
        }
    }
    result
}

fn raw(edges: &[(VariableId, VariableId)]) -> Edges {
    edges.iter().map(|(a, b)| (a.raw(), b.raw())).collect()
}

fn enumerate(case: &Case) -> CpdagEnumeration {
    enumerate_cpdag_completions(
        &CpdagCompletionInput::new(cpdag(case)),
        BIG,
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn found(enumeration: &CpdagEnumeration) -> BTreeSet<Edges> {
    enumeration.completions.iter().map(|c| raw(&c.edges)).collect()
}

fn case_named(name: &str) -> Case {
    cases().into_iter().find(|c| c.name == name).unwrap()
}

#[test]
fn cpdag_enumerated_truth_sets() {
    for case in cases() {
        let enumeration = enumerate(&case);
        let expected = oracle(&case);
        assert_eq!(expected.len(), case.total, "{}: the oracle count", case.name);
        assert_eq!(found(&enumeration), expected, "{}: completion sets", case.name);
        assert_eq!(enumeration.completions.len(), case.total, "{}", case.name);
        assert!(enumeration.is_exportable() && enumeration.not_enumerated == 0, "{}", case.name);
        assert_eq!(enumeration.total(), case.total);
        // Identities are 64 hex characters, distinct, and in ascending order.
        let ids =
            enumeration.completions.iter().map(|c| c.identity.to_string()).collect::<Vec<_>>();
        assert!(ids.iter().all(|id| id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit())));
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "{}: identity order", case.name);
        // Each completion's edge list is sorted and keeps the CPDAG's directed edges.
        for completion in &enumeration.completions {
            let edges = raw(&completion.edges);
            assert!(edges.windows(2).all(|w| w[0] < w[1]));
            assert!(case.directed.iter().all(|e| edges.contains(e)));
        }
    }
    // The chain's three completions, by name.
    let chain = found(&enumerate(&case_named("chain")));
    let expected: BTreeSet<Edges> =
        [vec![(0, 1), (1, 2)], vec![(1, 0), (1, 2)], vec![(1, 0), (2, 1)]].into_iter().collect();
    assert_eq!(chain, expected);
}

