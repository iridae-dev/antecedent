//! Engineering tests of the surface `rpcmci_regime_learning.rs` covers. `rpcmci_regime_learning.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::discovery::{
    BackgroundKnowledge, DiscoverParams, MultiDatasetConstraints, RegimeCountPolicy,
    RpcmciDiscoveryResult, RpcmciLearning,
};
use antecedent::discovery_defaults::resolve_ci;
use antecedent::prelude::{ExecutionContext, TimeSeriesData, VariableId};
use antecedent::{CompiledExecution, DiscoveredStructure, DiscoverySpec, Study};
use antecedent_core::CausalRng;
use antecedent_graph::{Endpoint, NodeRef, TemporalCpdag};

fn params() -> DiscoverParams {
    DiscoverParams {
        max_lag: 1,
        alpha: 0.01,
        fdr: None,
        ci: resolve_ci("parcorr", None).unwrap(),
        multi_dataset: MultiDatasetConstraints::default(),
        max_cond_size: 2,
        knowledge: BackgroundKnowledge::default(),
    }
}

fn variable(index: u32) -> VariableId {
    VariableId::from_raw(index)
}

fn known_series(rows: usize, split: Option<usize>, seed: u64) -> TimeSeriesData {
    let mut random = CausalRng::from_seed(seed);
    let mut noise = || (0..12).map(|_| random.next_f64()).sum::<f64>() - 6.0;
    let mut x = vec![0.0; rows];
    let mut y = vec![0.0; rows];
    for t in 1..rows {
        if split.is_some_and(|cut| t >= cut) {
            y[t] = 2.5 + noise();
            x[t] = -2.0 + 0.9 * (y[t - 1] - 2.5) + 0.18 * noise();
        } else {
            x[t] = noise();
            y[t] = 0.95 * x[t - 1] + 0.18 * noise();
        }
    }
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

fn run(data: TimeSeriesData, count: RegimeCountPolicy) -> CompiledExecution {
    let options = RpcmciLearning { starts: 4, switch_penalty: 18.0, ..RpcmciLearning::new(count) };
    let spec = DiscoverySpec::rpcmci_learn(params(), Some(48), options, "parcorr").unwrap();
    let study =
        Study::series(data).discovery(spec, vec![variable(0), variable(1)]).build().unwrap();
    CompiledExecution::run(&study, &ExecutionContext::production(71, 1)).unwrap()
}

fn result(execution: &CompiledExecution) -> &RpcmciDiscoveryResult {
    let DiscoveredStructure::Regimes(result) = &execution.result().discovery().unwrap().structure
    else {
        panic!("expected per-regime graphs")
    };
    result
}

fn link(graph: &TemporalCpdag, x: VariableId, y: VariableId) -> bool {
    let has_node = |node: NodeRef, var, lag| matches!(node, NodeRef::Lagged { variable, lag: which } if variable == var && which.raw() == lag);
    graph.edges().into_iter().any(|edge| {
        let a = graph.nodes()[edge.a.as_usize()];
        let b = graph.nodes()[edge.b.as_usize()];
        (has_node(a, x, 1)
            && has_node(b, y, 0)
            && edge.at_a == Endpoint::Tail
            && edge.at_b == Endpoint::Arrow)
            || (has_node(b, x, 1)
                && has_node(a, y, 0)
                && edge.at_b == Endpoint::Tail
                && edge.at_a == Endpoint::Arrow)
    })
}

#[test]
fn stationary_series_declares_one_regime_and_short_counts_are_infeasible() {
    let fit = run(known_series(132, None, 493), RegimeCountPolicy::Bic { max_regimes: 4 });
    let selected = result(&fit);
    let diag = selected.learning.as_ref().unwrap();
    assert_eq!(diag.selected_count, 1);
    assert_eq!(diag.infeasible_counts, [3, 4]);
    assert!(diag.converged);
    assert!(selected.assignments.regimes.iter().all(|label| label.raw() == 0));
    assert!(link(&selected.graphs.graphs[0].1, variable(0), variable(1)));
    assert_eq!(diag.graph_agreement, [None]);
}

#[test]
fn learned_duration_search_charges_admission_before_allocating_candidates() {
    use antecedent_core::execution::AdmissionPool;
    use antecedent_discovery::{DiscoveryError, DiscoveryWorkspace, Rpcmci};
    let data = known_series(450, Some(195), 1279);
    let ctx = ExecutionContext::for_tests(71).with_admission(AdmissionPool::fixed(1, 1024));
    let result = Rpcmci::default().learn_kernel(
        &data,
        &[variable(0), variable(1)],
        RpcmciLearning::new(RegimeCountPolicy::Fixed(2)),
        &mut DiscoveryWorkspace::default(),
        &ctx,
    );
    assert!(matches!(result, Err(DiscoveryError::Resource(_))));
}
