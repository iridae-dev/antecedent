//! Fuzz the identification kernels the study compiler runs on a graph class: the
//! `GeneralizedAdjustmentIdentifier` envelopes over CPDAGs, PAGs and their temporal forms, the
//! derivative-pair, response, distribution, path-specific and transport envelopes, and the joint
//! responses on a DAG or an ADMG; and the two study-compiler entries around them, the experiment
//! planner (`plan_experiment` on a fuzzed `PlanningRequest`) and the applicability gate
//! (`refuse_if_not_applicable_in` on a fuzzed coordinate). Each arm builds a small graph with any edge marks from the bytes
//! (cycles, repeated and self edges included, refused as the graph's own errors) and a query over
//! its variables, and calls the kernel, which must return a result or a typed error and never
//! panic. The first byte picks the arm.
//!
//! Discarded results carry no cheap contractual invariant, so this target checks the absence of
//! panics and undefined behaviour only.
#![no_main]

#[path = "../common/invariants.rs"]
mod invariants;

use std::sync::Arc;

use antecedent_core::{
    AverageEffectQuery, CausalQuery, Intervention, InterventionalDistributionQuery, Lag,
    MediationContrast, MediationQuery, PathSpecificEffectQuery, ResponseFunctional, ResponseQuery,
    TemporalEffectQuery, TransportQuery, Value, VariableId,
};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalDag, TemporalPag};
use antecedent_identify::{GeneralizedAdjustmentIdentifier, temporal_pag_mediation_window};
use libfuzzer_sys::fuzz_target;

/// The compile-recipe table: every matrix coordinate the support axes span.
const RECIPES: &str = include_str!("../../support/generated/matrix_recipes.toml");

/// At most this many variables: the class searches enumerate completions.
const MAX_VARIABLES: u32 = 6;

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn byte(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    fn below(&mut self, n: u32) -> u32 {
        u32::from(self.byte()) % n.max(1)
    }

    fn level(&mut self) -> f64 {
        match self.byte() % 5 {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => -1.0,
            3 => 0.0,
            _ => 1.0,
        }
    }
}

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

/// Variable count and the directed pairs the bytes ask for.
fn pairs(r: &mut Reader<'_>) -> (u32, Vec<(u32, u32)>) {
    let n = 2 + r.below(MAX_VARIABLES - 1);
    let edges = (0..r.below(12)).map(|_| (r.below(n), r.below(n))).collect();
    (n, edges)
}

fn dag(r: &mut Reader<'_>) -> (u32, Dag) {
    let (n, edges) = pairs(r);
    let mut graph = Dag::with_variables(n);
    for (a, b) in edges {
        let _ = graph.insert_directed(node(a), node(b));
    }
    (n, graph)
}

fn pag(r: &mut Reader<'_>) -> (u32, Pag) {
    let (n, edges) = pairs(r);
    let mut graph = Pag::with_variables(n);
    for (a, b) in edges {
        let _ = match r.byte() % 4 {
            0 => graph.insert_directed(node(a), node(b)),
            1 => graph.insert_circle_arrow(node(a), node(b)),
            2 => graph.insert_circle_circle(node(a), node(b)),
            _ => graph.insert_bidirected(node(a), node(b)),
        };
    }
    (n, graph)
}

fn admg(r: &mut Reader<'_>) -> (u32, Admg) {
    let (n, edges) = pairs(r);
    let mut graph = Admg::with_variables(n);
    for (a, b) in edges {
        let _ = if r.byte().is_multiple_of(3) {
            graph.insert_bidirected(node(a), node(b))
        } else {
            graph.insert_directed(node(a), node(b))
        };
    }
    (n, graph)
}

type LaggedGraph = (Vec<(u32, u32)>, Vec<(usize, usize)>);

/// Lagged nodes `(variable, lag)` for `n` variables and up to two lags, and the edges between them.
fn lagged_edges(r: &mut Reader<'_>, n: u32) -> LaggedGraph {
    let nodes: Vec<(u32, u32)> =
        (0..n).flat_map(|v| (0..=r.below(3)).map(move |lag| (v, lag))).collect();
    let count = nodes.len() as u32;
    let edges =
        (0..r.below(12)).map(|_| (r.below(count) as usize, r.below(count) as usize)).collect();
    (nodes, edges)
}

fn temporal_pag(r: &mut Reader<'_>, n: u32) -> TemporalPag {
    let (nodes, edges) = lagged_edges(r, n);
    let mut graph = TemporalPag::empty();
    let ids: Vec<_> = nodes
        .iter()
        .filter_map(|(v, lag)| graph.add_lagged(var(*v), Lag::from_raw(*lag)).ok())
        .collect();
    for (a, b) in edges {
        if let (Some(&a), Some(&b)) = (ids.get(a), ids.get(b)) {
            let _ = if r.flag() {
                graph.insert_directed(a, b)
            } else {
                graph.insert_circle_arrow(a, b)
            };
        }
    }
    graph
}

fn temporal_dag(r: &mut Reader<'_>, n: u32) -> TemporalDag {
    let (nodes, edges) = lagged_edges(r, n);
    let mut graph = TemporalDag::empty();
    let ids: Vec<_> = nodes
        .iter()
        .filter_map(|(v, lag)| graph.add_lagged(var(*v), Lag::from_raw(*lag)).ok())
        .collect();
    for (a, b) in edges {
        if let (Some(&a), Some(&b)) = (ids.get(a), ids.get(b)) {
            let _ = graph.insert_directed(a, b);
        }
    }
    graph
}

impl Reader<'_> {
    fn flag(&mut self) -> bool {
        self.byte() & 1 == 1
    }
}

fn average(r: &mut Reader<'_>, n: u32) -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(var(r.below(n)), var(r.below(n)))
}

fn response(r: &mut Reader<'_>, n: u32) -> ResponseQuery {
    let outcome = var(r.below(n));
    let interventions: Vec<Intervention> = (0..1 + r.below(2))
        .map(|_| Intervention::set(var(r.below(n)), Value::f64(r.level())))
        .collect();
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome,
        interventions: Arc::from(interventions),
    })
}

fn class_query(r: &mut Reader<'_>, n: u32) -> CausalQuery {
    if r.flag() {
        CausalQuery::path_specific(PathSpecificEffectQuery::binary(
            var(r.below(n)),
            var(r.below(n)),
        ))
    } else {
        CausalQuery::distribution(InterventionalDistributionQuery::new(
            var(r.below(n)),
            [Intervention::set(var(r.below(n)), Value::f64(r.level()))],
        ))
    }
}

fn transport(r: &mut Reader<'_>, n: u32) -> (Vec<VariableId>, TransportQuery) {
    let targets: Vec<VariableId> = (0..r.below(3)).map(|_| var(r.below(n))).collect();
    let experiments: Vec<VariableId> = (0..r.below(2)).map(|_| var(r.below(n))).collect();
    let query = TransportQuery::new(response(r, n), "source", "target", experiments);
    (targets, query)
}

fn temporal_effect(r: &mut Reader<'_>, n: u32) -> TemporalEffectQuery {
    TemporalEffectQuery::pulse(var(r.below(n)), var(r.below(n)), r.level())
        .with_horizon_steps(r.below(4))
}

fuzz_target!(|data: &[u8]| {
    let mut r = Reader(data);
    let id = GeneralizedAdjustmentIdentifier::new();
    match r.byte() % 11 {
        0 => {
            let (n, graph) = dag(&mut r);
            let cpdag = Cpdag::from_dag(&graph);
            invariants::checked(id.identify_cpdag_envelope(&cpdag, &average(&mut r, n)));
            invariants::checked(id.identify_cpdag_derivative_pairs(&cpdag, &response(&mut r, n)));
            invariants::checked(id.identify_cpdag_response_envelope(&cpdag, &response(&mut r, n)));
            invariants::checked(id.identify_cpdag_response_general(&cpdag, &response(&mut r, n)));
        }
        1 => {
            let (n, graph) = dag(&mut r);
            let cpdag = Cpdag::from_dag(&graph);
            invariants::checked(
                id.identify_cpdag_path_specific_envelope(&cpdag, &class_query(&mut r, n)),
            );
            invariants::checked(
                id.identify_cpdag_distribution_envelope(&cpdag, &class_query(&mut r, n)),
            );
            let (targets, query) = transport(&mut r, n);
            let _ = id.identify_cpdag_transport_envelope(&cpdag, &targets, &query);
        }
        2 => {
            let (n, graph) = pag(&mut r);
            invariants::checked(id.identify_pag_envelope(&graph, &average(&mut r, n)));
            invariants::checked(id.identify_pag_derivative_pairs(&graph, &response(&mut r, n)));
            invariants::checked(id.identify_pag_response_envelope(&graph, &response(&mut r, n)));
            invariants::checked(id.identify_pag_response_general(&graph, &response(&mut r, n)));
        }
        3 => {
            let (n, graph) = pag(&mut r);
            invariants::checked(
                id.identify_pag_path_specific_envelope(&graph, &class_query(&mut r, n)),
            );
            invariants::checked(
                id.identify_pag_distribution_envelope(&graph, &class_query(&mut r, n)),
            );
            let (targets, query) = transport(&mut r, n);
            let _ = id.identify_pag_transport_envelope(&graph, &targets, &query);
        }
        4 => {
            let (n, graph) = dag(&mut r);
            let _ = id.identify_joint_dag_response(&graph, &response(&mut r, n));
        }
        5 => {
            let (n, graph) = admg(&mut r);
            let _ = id.identify_joint_admg_response(&graph, &response(&mut r, n));
        }
        6 => {
            let n = 2 + r.below(3);
            let graph =
                antecedent_graph::TemporalCpdag::from_temporal_dag(&temporal_dag(&mut r, n));
            let _ = id.identify_temporal_cpdag_envelope(&graph, &temporal_effect(&mut r, n));
        }
        7 => {
            let n = 2 + r.below(3);
            let graph = temporal_pag(&mut r, n);
            let _ = id.identify_temporal_pag_envelope(&graph, &temporal_effect(&mut r, n));
        }
        9 => {
            use antecedent::analysis::planning::{
                PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal,
                PlanningRequest, plan_experiment,
            };
            let design = PlannedDesign::Cluster {
                mean_cluster_size: f64::from(r.byte()) / 4.0,
                icc: r.level(),
                cluster_size_cv: r.level(),
            };
            let request = PlanningRequest::new(
                design,
                PlanningAssumptions::continuous(r.level()).with_effect(r.level()),
                PlanningCriterion::Power { target: f64::from(r.byte()) / 255.0 },
                PlanningGoal::Evaluate { units: u64::from(r.byte()) },
            );
            let _ = plan_experiment(&request, &antecedent_core::ExecutionContext::for_tests(0));
        }
        10 => {
            // A coordinate of the generated recipe table (with a recipe, not applicable or
            // refused), one of its axes swapped for another coordinate's.
            let coordinates: Vec<&str> = RECIPES
                .lines()
                .filter_map(|line| line.strip_prefix('"')?.split('"').next())
                .collect();
            let pick = |r: &mut Reader<'_>| {
                let at = (usize::from(r.byte()) << 8 | usize::from(r.byte())) % coordinates.len();
                coordinates[at].split('/').collect::<Vec<_>>()
            };
            let mut fields = pick(&mut r);
            let other = pick(&mut r);
            let axis = r.below(6) as usize;
            if axis < fields.len() && axis < other.len() {
                fields[axis] = other[axis];
            }
            if let Some(cell) = antecedent::support_cell_from_coordinate(&fields.join(":")) {
                let _ = antecedent::support::refuse_if_not_applicable_in(
                    cell,
                    &antecedent_core::ExecutionContext::for_tests(0),
                );
            }
        }
        _ => {
            let n = 2 + r.below(3);
            let graph = temporal_pag(&mut r, n);
            let effect = temporal_effect(&mut r, n);
            let contrast = match r.byte() % 3 {
                0 => MediationContrast::NaturalIndirect,
                1 => MediationContrast::NaturalDirect,
                _ => MediationContrast::Total,
            };
            let mediators: Vec<VariableId> = (0..r.below(3)).map(|_| var(r.below(n))).collect();
            let query =
                MediationQuery::binary(effect.treatment, effect.outcome, mediators, contrast);
            if let Ok(window) = temporal_pag_mediation_window(&graph, &effect, &query, n) {
                let _ = id.identify_temporal_pag_path_specific_envelope(&graph, &window);
            }
        }
    }
});
