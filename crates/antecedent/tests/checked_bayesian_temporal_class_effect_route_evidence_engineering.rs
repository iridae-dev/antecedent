//! Engineering tests of the surface `checked_bayesian_temporal_class_effect_route_evidence.rs` covers. `checked_bayesian_temporal_class_effect_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::too_many_lines, reason = "one loop covers every supported coordinate")]

#[path = "fixtures_common/mod.rs"]
mod common;

use antecedent::analysis::RetainedOperation;
use antecedent::{AcceptedGraph, BayesianConfig, ClassPrior, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalCpdag, TemporalPag};
use common::fixtures::{chain_pag_series, confounded_cpdag, confounded_series};

const DRAWS: usize = 96;

#[allow(
    dead_code,
    reason = "a shape shared with checked_bayesian_temporal_class_effect_route_evidence.rs, whose tests use the rest"
)]
enum SourceGraph {
    Cpdag(TemporalCpdag),
    Pag(TemporalPag),
}

fn series(graph: &SourceGraph, seed: u64) -> TimeSeriesData {
    match graph {
        SourceGraph::Cpdag(_) => confounded_series(640, 0.0, 0.0, seed),
        SourceGraph::Pag(_) => chain_pag_series(640, 0.0, seed),
    }
}

fn structure(graph: &SourceGraph, accepted: bool) -> AcceptedGraph {
    match (graph, accepted) {
        (SourceGraph::Cpdag(graph), true) => AcceptedGraph::from(graph.clone()),
        (SourceGraph::Cpdag(graph), false) => graph.clone().into(),
        (SourceGraph::Pag(graph), true) => AcceptedGraph::from(graph.clone()),
        (SourceGraph::Pag(graph), false) => graph.clone().into(),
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

fn inference() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).prior_scale(100.0))
}

#[test]
fn bayesian_temporal_class_effect_retains_a_caller_supplied_class_mass() {
    let ctx = ExecutionContext::for_tests(9_772);
    let graph = SourceGraph::Cpdag(confounded_cpdag());
    let data = series(&graph, 979);
    let query = query(false);
    let builder = Study::series(data.clone())
        .graph(structure(&graph, true))
        .query(CausalQuery::TemporalEffect(query.clone()))
        .inference(inference())
        .class_prior(ClassPrior::from_ordered([0.25, 0.75]).unwrap())
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = builder.prepare(&ctx).unwrap();
    drop(builder);
    let RetainedOperation::BayesianTemporalClassEffect(plan) = prepared.retained_operation() else {
        panic!("sealed plan")
    };
    assert!(plan.class_prior_supplied);
    assert_eq!(plan.completion_count, 2);
    let result = prepared.estimate_series(&data, &ctx).unwrap();
    // That the class-mass mixture sits at the mass-weighted completion truth, and its interval
    // covers it, is measured by `class_prior_mixture_functional_nominal_90_coverage`
    // (group 264) in `mixture_interval_measurement.rs`.
    assert!(
        result.estimate().as_effect().unwrap().ate.is_finite(),
        "class-mass mixture {}",
        result.estimate().as_effect().unwrap().ate
    );
    assert!(result.posterior.is_some(), "a class mass supports one mixed posterior");
}
