//! Engineering tests of the surface `temporal_class_point_queries.rs` covers. `temporal_class_point_queries.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, DerivativeScale, DerivativeWeighting, ExecutionContext,
    Intervention, InterventionalDistributionQuery, Lag, NestedCounterfactualQuery, NodeRef,
    PathSpecificEffectQuery, ResponseFunctional, ResponseQuery,
    ResponseValue, TemporalEffectQuery, TemporalPolicy, TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary,
};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;

fn series_from(columns: &[(&'static str, Vec<f64>)]) -> TimeSeriesData {
    let refs: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, values.as_slice())).collect();
    TimeSeriesData::from_f64_columns(refs, 1).unwrap()
}

fn with_witness(series_columns: Vec<(&'static str, Vec<f64>)>) -> TimeSeriesData {
    let n = series_columns[0].1.len();
    let mut columns = series_columns;
    columns.push(("r", (0..n).map(|t| ((t as f64) * 0.17).cos()).collect()));
    series_from(&columns)
}

fn conditional_columns() -> Vec<(&'static str, Vec<f64>)> {
    let n = 80;
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 0..n {
        x[t] = ((t as f64) * 0.37).sin();
        w[t] = if t % 2 == 0 { 0.0 } else { 1.0 };
        if t > 0 {
            y[t] = 1.5 * x[t - 1] + 0.2 * w[t] + 0.8 * x[t - 1] * w[t];
        }
    }
    vec![("x", x), ("y", y), ("w", w)]
}

fn conditional_dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

fn derivative_columns() -> Vec<(&'static str, Vec<f64>)> {
    let n = 80;
    let mut x = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut v = vec![0.0; n];
    for t in 0..n {
        x[t] = 1.0 + ((t as f64) * 0.37).sin();
        b[t] = if t % 2 == 0 { 0.0 } else { 1.0 };
        if t > 0 {
            y[t] = 3.0 + 2.0 * x[t - 1] + 0.5 * b[t - 1];
            v[t] = 1.0 + x[t - 1] - b[t - 1];
        }
    }
    vec![("x", x), ("b", b), ("y", y), ("v", v)]
}

fn cross_columns() -> Vec<(&'static str, Vec<f64>)> {
    let n = 200;
    let mut x = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 0..n {
        x[t] = ((t as f64) * 0.37).sin();
        if t > 0 {
            let shock = if t % 2 == 0 { 0.3 } else { -0.3 };
            m[t] = 0.5 * x[t - 1] + shock;
            y[t] = 1.5 * x[t - 1] + 4.0 * m[t];
        }
    }
    vec![("x", x), ("m", m), ("y", y)]
}

fn cross_dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, m0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

fn directed_pag(dag: &TemporalDag) -> TemporalPag {
    let mut pag = TemporalPag::empty();
    let mut ids = Vec::new();
    for node in dag.nodes() {
        let NodeRef::Lagged { variable, lag } = *node else {
            panic!("temporal dag nodes are lagged");
        };
        ids.push(pag.add_lagged(variable, lag).unwrap());
    }
    for edge in dag.edges() {
        pag.insert_directed(ids[edge.a.as_usize()], ids[edge.b.as_usize()]).unwrap();
    }
    let witness = dag
        .nodes()
        .iter()
        .filter_map(|node| match node {
            NodeRef::Lagged { variable, .. } => Some(variable.raw()),
            _ => None,
        })
        .max()
        .unwrap()
        + 1;
    let r1 = pag.add_lagged(VariableId::from_raw(witness), Lag::from_raw(1)).unwrap();
    let treatment = dag
        .nodes()
        .iter()
        .position(|node| {
            matches!(
                node,
                NodeRef::Lagged { variable, lag } if variable.raw() == 0 && *lag == Lag::from_raw(1)
            )
        })
        .unwrap();
    pag.insert_directed(r1, ids[treatment]).unwrap();
    pag
}

fn bind(builder: StudyBuilder, dag: &TemporalDag, pag: bool, accepted: bool) -> StudyBuilder {
    if pag {
        let graph = directed_pag(dag);
        if accepted { builder.graph(AcceptedGraph::from(graph)) } else { builder.graph(graph) }
    } else {
        let graph = TemporalCpdag::from_temporal_dag(dag);
        if accepted { builder.graph(AcceptedGraph::from(graph)) } else { builder.graph(graph) }
    }
}

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1u64 << (from * n + to)
}

fn posterior_masks(
    base_n: usize,
    lag_edges: &[(usize, usize)],
    contemporaneous: &[(usize, usize)],
    pag: bool,
) -> (usize, AdjacencyMask, u64) {
    let n = if pag { base_n + 1 } else { base_n };
    let mut lag_mask = 0u64;
    for &(from, to) in lag_edges {
        lag_mask |= lag_bit(n, from, to);
    }
    let mut adjacency = AdjacencyMask::EMPTY;
    for &(from, to) in contemporaneous {
        adjacency = set_edge(adjacency, n, from, to, true);
    }
    if pag {
        adjacency = set_edge(adjacency, n, base_n, 0, true);
    }
    (n, adjacency, lag_mask)
}

fn class_posterior(n: usize, adjacency: AdjacencyMask, lag_mask: u64, pag: bool) -> GraphPosterior {
    let cell = n * n;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal-class-point"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(if pag { GraphPosteriorAtomKind::Pag } else { GraphPosteriorAtomKind::Cpdag })
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

fn bayes(builder: StudyBuilder, bayesian: bool) -> StudyBuilder {
    if bayesian {
        builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().prior_scale(1_000.0).n_draws(8),
        ))
    } else {
        builder
    }
}

fn conditional_query(sustained: bool) -> TemporalEffectQuery {
    let base = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
        .with_effect_modifiers([VariableId::from_raw(2)]);
    if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    }
}

#[test]
fn temporal_class_points_refuse_a_weighted_series_they_would_fit_unweighted() {
    let columns = conditional_columns();
    let data = series_from(&columns);
    let weights: Vec<f64> =
        (0..columns[0].1.len()).map(|i| if i % 4 == 0 { 0.0 } else { 2.0 }).collect();
    let weighted = data.with_weights(Arc::from(weights)).unwrap();
    let builder = bind(
        Study::series(weighted)
            .query(CausalQuery::TemporalEffect(conditional_query(false)))
            .refute(RefuteSuite::None),
        &conditional_dag(),
        false,
        false,
    );
    let error = builder
        .build()
        .map_err(|error| error.to_string())
        .and_then(|study| {
            study.run(&ExecutionContext::for_tests(11)).map_err(|error| error.to_string())
        })
        .expect_err("a weighted series cannot be fit without its weights");
    assert!(
        error.contains(antecedent_core::reason_details::sampling_weights::ROUTE_UNSUPPORTED),
        "{error}"
    );
}

fn attach(functional: ResponseFunctional) -> ResponseQuery {
    ResponseQuery::new(functional)
        .with_temporal(TemporalResponseSpec::new([1], TemporalPolicy::pulse(-1), Some(1)).unwrap())
}

fn derivative_values() -> Vec<(&'static str, ResponseFunctional)> {
    let point = |scale| ResponseFunctional::PointDerivative {
        outcome: VariableId::from_raw(2),
        treatment: VariableId::from_raw(0),
        at: 2.0,
        order: 1,
        scale,
    };
    vec![
        ("point", point(DerivativeScale::Identity)),
        ("elasticity", point(DerivativeScale::LogLog)),
        ("semi_treatment", point(DerivativeScale::LogTreatment)),
        ("semi_outcome", point(DerivativeScale::LogOutcome)),
        (
            "average",
            ResponseFunctional::AverageDerivative {
                outcome: VariableId::from_raw(2),
                treatment: VariableId::from_raw(0),
                weighting: DerivativeWeighting::Observed,
            },
        ),
        (
            "jacobian",
            ResponseFunctional::Jacobian {
                outcomes: Arc::from([VariableId::from_raw(2), VariableId::from_raw(3)]),
                treatments: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
                at: Arc::from([2.0, 1.0]),
                scale: DerivativeScale::Identity,
            },
        ),
        (
            "directional",
            ResponseFunctional::DirectionalDerivative {
                outcomes: Arc::from([VariableId::from_raw(2), VariableId::from_raw(3)]),
                treatments: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
                at: Arc::from([2.0, 1.0]),
                direction: Arc::from([1.0, 2.0]),
            },
        ),
    ]
}

#[test]
fn temporal_class_posterior_vector_derivatives_retain_values_and_encode() {
    let columns = derivative_columns();
    for (name, functional) in derivative_values()
        .into_iter()
        .filter(|(name, _)| matches!(*name, "jacobian" | "directional"))
    {
        for pag in [false, true] {
            for bayesian in [false, true] {
                let data = if pag { with_witness(columns.clone()) } else { series_from(&columns) };
                let (n, adjacency, lag) =
                    posterior_masks(4, &[(0, 2), (1, 2), (0, 3), (1, 3)], &[], pag);
                let builder = Study::series(data)
                    .query(CausalQuery::Response(attach(functional.clone())))
                    .refute(RefuteSuite::None)
                    .graph_posterior(class_posterior(n, adjacency, lag, pag));
                let ctx = ExecutionContext::for_tests(11);
                let prepared = bayes(builder, bayesian).build().unwrap().prepare(&ctx).unwrap();
                let result = prepared.estimate_retained(&ctx).unwrap();
                let structural = result.structural_response.as_ref().expect("retained atoms");
                assert!(
                    (structural.identified_mass - 1.0).abs() < 1e-12,
                    "{name} pag={pag} bayesian={bayesian}: {structural:?}"
                );
                assert!(structural.unevaluable_mass.abs() < 1e-12);
                assert!(structural.atoms.iter().any(|atom| matches!(
                    atom.value.as_ref(),
                    Some(ResponseValue::Vector(_) | ResponseValue::Jacobian { .. })
                )));
                assert!(structural.identified_set.is_none(), "a vector has no scalar envelope");
                let artifact = prepared
                    .encode_contracted_result(&result, "class-vector-derivative", &ctx)
                    .unwrap();
                let consumed = antecedent_io::replay_analysis_result(&artifact).unwrap();
                assert!(consumed.contract.is_some());
                assert!(consumed.body.response.is_some());
            }
        }
    }
}

fn cross_queries() -> Vec<(&'static str, CausalQuery)> {
    let x = VariableId::from_raw(0);
    let m = VariableId::from_raw(1);
    let y = VariableId::from_raw(2);
    vec![
        (
            "nested",
            CausalQuery::NestedCounterfactual(NestedCounterfactualQuery::new(x, m, y).unwrap()),
        ),
        (
            "path",
            CausalQuery::PathSpecific(PathSpecificEffectQuery::binary(x, y).with_path_nodes([m])),
        ),
        (
            "counterfactual",
            CausalQuery::Counterfactual(
                CounterfactualQuery::new(y, Arc::from([Intervention::set(x, Value::f64(1.0))]))
                    .with_control_level(0.0),
            ),
        ),
        (
            "distribution",
            CausalQuery::Distribution(InterventionalDistributionQuery::new(
                y,
                [Intervention::set(x, Value::f64(1.0))],
            )),
        ),
    ]
}

#[test]
fn temporal_class_nested_contract_encodes() {
    let dag = cross_dag();
    let (_, query) = cross_queries().into_iter().find(|(key, _)| *key == "nested").unwrap();
    let ctx = ExecutionContext::for_tests(11);
    let study = bind(
        Study::series(series_from(&cross_columns())).query(query).refute(RefuteSuite::None),
        &dag,
        false,
        false,
    )
    .build()
    .unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let result = prepared.estimate_retained(&ctx).unwrap();
    let encoded = prepared.encode_contracted_result(&result, "nested-class", &ctx);
    let bytes = encoded.unwrap_or_else(|e| panic!("{e:?}"));
    // The sealed artifact is consumable and its verified contract names the nested query.
    let consumed = antecedent_io::replay_analysis_result(&bytes).unwrap();
    let contract = consumed.contract.as_ref().expect("verified contract");
    let labels: std::collections::HashMap<_, _> =
        antecedent_io::executed_functional_labels(&contract.target.query).into_iter().collect();
    assert_eq!(labels["query_kind"], "nested_counterfactual", "{labels:?}");
}

