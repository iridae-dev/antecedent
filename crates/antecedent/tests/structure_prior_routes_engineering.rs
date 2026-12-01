//! Engineering tests of the surface `structure_prior_routes.rs` covers. `structure_prior_routes.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "these tests call the direct discovery functions the compiled route is compared with"
)]
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "integration test with deterministic fixtures and bitwise comparisons"
)]

use std::sync::Arc;

use antecedent::discovery::{
    BayesianDiscoverParams, EdgePriors, GraphPrior, SoftTiers,
};
use antecedent::DiscoverySpec;
use antecedent_core::VariableId;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn three() -> Vec<VariableId> {
    vec![v(0), v(1), v(2)]
}

/// Per-edge probabilities on two pairs and a soft order that puts `z` before `t` and `y`.
fn declared() -> BayesianDiscoverParams {
    let tiers: Vec<Arc<[VariableId]>> = vec![Arc::from(vec![v(0)]), Arc::from(vec![v(1), v(2)])];
    let prior = GraphPrior::uniform()
        .with_edge_priors(EdgePriors::new(vec![(v(0), v(1), 0.2), (v(1), v(2), 0.7)]))
        .with_soft_tiers(SoftTiers::with_log_penalty(tiers, 1.5));
    BayesianDiscoverParams { prior, ..BayesianDiscoverParams::default() }
}

#[test]
fn the_search_variants_that_take_a_prior_each_carry_it() {
    let params = declared();
    let schedule = antecedent::discovery::GraphMcmcSchedule::default();
    let statement = |spec: &DiscoverySpec| {
        spec.query(three())
            .unwrap()
            .method
            .structure_prior()
            .map(antecedent_core::StructurePriorSpec::statement)
    };
    let expected = statement(&DiscoverySpec::exact_dag_posterior(params.clone()));
    assert!(expected.is_some());
    for spec in [
        DiscoverySpec::exact_dag_marginals(params.clone()),
        DiscoverySpec::order_mcmc(params.clone(), schedule, false),
        DiscoverySpec::structure_mcmc(params.clone(), schedule),
        DiscoverySpec::dbn_posterior(params.clone(), 1, false, schedule),
        DiscoverySpec::exact_dag_posterior(params.clone()).equivalence_classes(),
    ] {
        assert_eq!(statement(&spec), expected, "{}", spec.method().id());
    }
}

