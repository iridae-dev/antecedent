//! Engineering tests of the surface `obligations_exact.rs` covers. `obligations_exact.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../src/identity_laws.rs"]
#[allow(dead_code, reason = "each fixture uses a subset of the shared laws")]
mod identity_laws;

use antecedent_core::{AssumptionSet, AverageEffectQuery, CausalQuery, VariableId};
use antecedent_design::obligation_adapters::identification_failure_obligations;
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_identify::{DerivationTrace, IdentificationPerformanceRecord, IdentificationResult};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn graph(nodes: u32, edges: &[(u32, u32)]) -> Admg {
    let mut dag = Dag::with_variables(nodes);
    for (a, b) in edges {
        dag.insert_directed(DenseNodeId::from_raw(*a), DenseNodeId::from_raw(*b)).unwrap();
    }
    Admg::from_dag(&dag).unwrap()
}

fn failed(treatment: u32, outcome: u32) -> IdentificationResult {
    IdentificationResult::not_identified(
        CausalQuery::average_effect(AverageEffectQuery::binary_ate(v(treatment), v(outcome))),
        DerivationTrace::default(),
        AssumptionSet::new(),
        IdentificationPerformanceRecord::default(),
    )
}

/// The observed variables are a set: listing them in another order or repeating one gives the
/// same obligations, including the unmeasured-confounder set (sorted, deduplicated) that names
/// the panel obligations.
#[test]
fn site_identification_failure_obligations_read_observed_as_a_set() {
    let g = graph(6, &[(0, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 2), (0, 5)]);
    let run = |observed: &[VariableId]| {
        identification_failure_obligations(&failed(0, 1), &g, observed, "pop", None).unwrap()
    };
    let base = run(&[v(0), v(1)]);
    assert!(!base.is_empty());
    assert_eq!(run(&[v(1), v(0)]), base);
    assert_eq!(run(&[v(0), v(1), v(0)]), base);
    // Observing a confounder changes what is owed.
    assert_ne!(run(&[v(0), v(1), v(2)]), base);
    let observed = [v(0), v(1), v(2)];
    identity_laws::set_laws(&observed, |items| {
        identification_failure_obligations(&failed(0, 1), &g, items, "pop", None).ok().map(|owed| {
            owed.into_iter().map(|obligation| obligation.provenance.proof_step).collect::<Vec<_>>()
        })
    });
}
