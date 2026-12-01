//! Engineering tests of the surface `checked_temporal_class_effect_route_evidence.rs` covers. `checked_temporal_class_effect_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures_common/mod.rs"]
mod common;

use antecedent::{AcceptedGraph, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_graph::{TemporalCpdag, TemporalPag};
use common::fixtures::{confounded_cpdag, confounded_series};

#[allow(
    dead_code,
    reason = "a shape shared with checked_temporal_class_effect_route_evidence.rs, whose tests use the rest"
)]
enum SourceGraph {
    Cpdag(TemporalCpdag),
    Pag(TemporalPag),
}

fn explicit(graph: &SourceGraph) -> AcceptedGraph {
    match graph {
        SourceGraph::Cpdag(graph) => graph.clone().into(),
        SourceGraph::Pag(graph) => graph.clone().into(),
    }
}

fn query(multi_step: bool) -> TemporalEffectQuery {
    let treatment = VariableId::from_raw(0);
    let outcome = VariableId::from_raw(1);
    if multi_step {
        TemporalEffectQuery::sustained(treatment, outcome, -2, 1.0)
            .with_policy(TemporalPolicy::sustained(-2, -1))
            .with_horizon_steps(1)
    } else {
        TemporalEffectQuery::pulse(treatment, outcome, 1.0)
            .with_policy(TemporalPolicy::pulse(-1))
            .with_horizon_steps(1)
    }
}

#[test]
fn temporal_class_preparation_honors_context_after_a_warm_process_envelope() {
    struct CancelIdentification(antecedent_core::CancellationToken);
    impl antecedent_core::ProgressSink for CancelIdentification {
        fn report(&self, _fraction: f64, stage: &str) {
            if stage == "identify.compute" {
                self.0.cancel();
            }
        }
    }
    // One graph and one effect coordinate keep the cache, memory-limit and cancellation contract
    // at plumbing size; the full coordinate grid is exercised by the test above.
    let graph = SourceGraph::Cpdag(confounded_cpdag());
    let multi_step = false;
    let query = query(multi_step);
    let identifier = antecedent_identify::GeneralizedAdjustmentIdentifier::new();
    // Warm the actual context-free lower-crate memo with exactly these premises.
    match &graph {
        SourceGraph::Cpdag(graph) => {
            identifier.identify_temporal_cpdag_envelope(graph, &query).unwrap();
        }
        SourceGraph::Pag(graph) => {
            identifier.identify_temporal_pag_envelope(graph, &query).unwrap();
        }
    }
    let data = confounded_series(200, 0.0, 0.0, 977);
    let study = Study::series(data.clone())
        .graph(explicit(&graph))
        .query(CausalQuery::TemporalEffect(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let mut normal = ExecutionContext::for_tests(979);
    normal.cache_policy = antecedent_core::CachePolicy::enabled(Some(4_000_000));
    let prepared = study.prepare(&normal).unwrap();
    let expected = prepared.estimate_series(&data, &normal).unwrap();
    let mut disabled = ExecutionContext::for_tests(979);
    disabled.cache_policy = antecedent_core::CachePolicy::disabled();
    let uncached = study.prepare(&disabled).unwrap();
    assert_eq!(uncached.contract().unwrap().identities, prepared.contract().unwrap().identities);
    assert_eq!(
        uncached.estimate_series(&data, &disabled).unwrap().effect().to_bits(),
        expected.effect().to_bits()
    );
    let limited = ExecutionContext::for_tests(979).with_memory_limit(Some(1));
    assert!(matches!(study.prepare(&limited), Err(antecedent::CausalError::Resource { .. })));
    let mut cancelled = ExecutionContext::for_tests(979);
    cancelled.progress =
        Some(std::sync::Arc::new(CancelIdentification(cancelled.cancellation.clone())));
    assert!(matches!(study.prepare(&cancelled), Err(antecedent::CausalError::Cancelled { .. })));
}
