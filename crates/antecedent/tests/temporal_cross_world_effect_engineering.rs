//! Engineering tests of the surface `temporal_cross_world_effect.rs` covers. `temporal_cross_world_effect.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention,
    InterventionalDistributionQuery, Lag, NestedCounterfactualQuery, PathSpecificEffectQuery,
    Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalCpdag, TemporalDag, ensure_lagged};

/// Slopes (without the intercept) of the ordinary-least-squares fit of `y` on `[1, columns...]`,
/// solved from the normal equations by Gauss-Jordan elimination with partial pivoting. An
/// independent reference for the route's own regressions on the same rows.
#[allow(
    clippy::needless_range_loop,
    reason = "a small dense solve reads clearest with explicit indices"
)]
fn ols_slopes(columns: &[&[f64]], y: &[f64]) -> Vec<f64> {
    let k = columns.len() + 1;
    let row = |i: usize| -> Vec<f64> {
        std::iter::once(1.0).chain(columns.iter().map(|column| column[i])).collect()
    };
    let mut a = vec![vec![0.0; k + 1]; k];
    for i in 0..y.len() {
        let x = row(i);
        for r in 0..k {
            for c in 0..k {
                a[r][c] += x[r] * x[c];
            }
            a[r][k] += x[r] * y[i];
        }
    }
    for p in 0..k {
        let pivot = (p..k).max_by(|&u, &v| a[u][p].abs().total_cmp(&a[v][p].abs())).unwrap();
        a.swap(p, pivot);
        for r in 0..k {
            if r != p {
                let factor = a[r][p] / a[p][p];
                for c in p..=k {
                    let value = a[p][c];
                    a[r][c] -= factor * value;
                }
            }
        }
    }
    (1..k).map(|j| a[j][k] / a[j][j]).collect()
}

fn series() -> TimeSeriesData {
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
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, m0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

fn queries() -> Vec<(&'static str, CausalQuery, f64)> {
    let x = VariableId::from_raw(0);
    let m = VariableId::from_raw(1);
    let y = VariableId::from_raw(2);
    vec![
        (
            "nested",
            CausalQuery::NestedCounterfactual(NestedCounterfactualQuery::new(x, m, y).unwrap()),
            1.5,
        ),
        (
            "path",
            CausalQuery::PathSpecific(PathSpecificEffectQuery::binary(x, y).with_path_nodes([m])),
            2.0,
        ),
        (
            "counterfactual",
            CausalQuery::Counterfactual(
                CounterfactualQuery::new(y, Arc::from([Intervention::set(x, Value::f64(1.0))]))
                    .with_control_level(0.0),
            ),
            3.5,
        ),
        (
            "distribution",
            CausalQuery::Distribution(InterventionalDistributionQuery::new(
                y,
                [Intervention::set(x, Value::f64(1.0))],
            )),
            3.5,
        ),
    ]
}

#[test]
fn nested_and_path_adjust_for_a_declared_confounder_and_recover_the_structural_effect() {
    let n = 80;
    let mut x = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for t in 1..n {
        z[t] = if t % 2 == 0 { 0.4 } else { -0.4 };
        x[t] = 0.5 * z[t] + ((t as f64) * 0.2).sin();
        let shock = if t % 3 == 0 { 0.3 } else { -0.2 };
        m[t] = 0.5 * x[t - 1] + shock;
        y[t] = 1.5 * x[t - 1] + 4.0 * m[t] + z[t - 1];
    }
    let data = TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap();
    let mut confounded = TemporalDag::empty();
    let z1 = ensure_lagged(&mut confounded, VariableId::from_raw(3), Lag::from_raw(1)).unwrap();
    let x1 = ensure_lagged(&mut confounded, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut confounded, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut confounded, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    confounded.insert_directed(z1, x1).unwrap();
    confounded.insert_directed(z1, y0).unwrap();
    confounded.insert_directed(x1, m0).unwrap();
    confounded.insert_directed(x1, y0).unwrap();
    confounded.insert_directed(m0, y0).unwrap();
    let ctx = ExecutionContext::for_tests(11);
    for (key, query, structural) in queries() {
        let result = Study::series(data.clone())
            .graph(confounded.clone())
            .query(query)
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(&ctx)
            .unwrap()
            .estimate_retained(&ctx)
            .unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!(ate.is_finite(), "{key}");
        if matches!(key, "nested" | "path") {
            // z[t-1] confounds x[t-1] and y[t]: the unadjusted regression gives 1.652 for the
            // nested effect. The generating SCM (y = 1.5 x[t-1] + 4 m + z[t-1], m = 0.5 x[t-1]
            // + shock) has nested direct effect 3/2 and path effect (1/2)(4) = 2. The shock is a
            // fixed pattern, so the adjusted regression of y is exact (slopes 1.5 on x[t-1], 4
            // on m), while the x -> m slope is the least-squares slope of this very table: the
            // path effect is compared with the product of the two slopes solved here from the
            // normal equations on the same rows (t = 1..n), at numerical tolerance.
            if key == "nested" {
                assert!(
                    (ate - structural).abs() < 1e-8,
                    "{key}: {ate} vs structural effect {structural}"
                );
            } else {
                let rows = 1..n;
                let lagged_x: Vec<f64> = rows.clone().map(|t| x[t - 1]).collect();
                let lagged_z: Vec<f64> = rows.clone().map(|t| z[t - 1]).collect();
                let mediator: Vec<f64> = rows.clone().map(|t| m[t]).collect();
                let outcome: Vec<f64> = rows.map(|t| y[t]).collect();
                let edge = ols_slopes(&[&lagged_x, &lagged_z], &mediator)[0];
                let onward = ols_slopes(&[&lagged_x, &mediator, &lagged_z], &outcome)[1];
                assert!((onward - 4.0).abs() < 1e-8, "m -> y slope {onward}");
                assert!(
                    (ate - edge * onward).abs() < 1e-8,
                    "{key}: {ate} vs product of least-squares edges {}",
                    edge * onward
                );
            }
        }
        let rule = result
            .identification
            .arena
            .derivation(result.estimand.functional)
            .map(|meta| meta.rule.to_string());
        match key {
            "nested" => {
                assert_eq!(rule.as_deref(), Some("temporal.cross_world.direct_slope"));
                assert!(!result.estimand.adjustment_set.is_empty(), "{key}");
            }
            "path" => {
                assert_eq!(rule.as_deref(), Some("temporal.cross_world.mediator_edge_product"));
                assert!(!result.estimand.adjustment_set.is_empty(), "{key}");
            }
            "counterfactual" | "distribution" => {
                assert_eq!(rule.as_deref(), Some("backdoor.adjustment"));
            }
            _ => panic!("{key}"),
        }
    }
}

#[test]
fn cross_world_artifacts_are_consumed_with_the_point_they_publish() {
    let data = series();
    let graph = graph();
    let ctx = ExecutionContext::for_tests(11);
    for (key, query, _) in queries() {
        for bayesian in [false, true] {
            let builder = Study::series(data.clone()).query(query.clone()).graph(graph.clone());
            let builder = builder.refute(RefuteSuite::None);
            let builder = if bayesian {
                builder.inference(InferenceMode::Bayesian(
                    BayesianConfig::conjugate().prior_scale(1_000.0).n_draws(8),
                ))
            } else {
                builder
            };
            let prepared = builder.build().unwrap().prepare(&ctx).unwrap();
            let result = prepared.estimate_retained(&ctx).unwrap();
            let bytes = prepared
                .encode_contracted_result(&result, "temporal-cross-world", &ctx)
                .unwrap_or_else(|error| panic!("{key} bayesian={bayesian}: {error}"));
            let consumed = antecedent_io::replay_analysis_result(&bytes).unwrap();
            assert_eq!(consumed.body.estimate, Some(result.effect()), "{key} bayesian={bayesian}");
            assert!(consumed.contract.is_some(), "{key} bayesian={bayesian}");
        }
    }
}

/// `x → m1 → m2 → y` with a direct `x → y` edge: `m1 = 0.5 x_{t-1} + shock`, `m2 = 2 m1 +
/// shock`, `y = 1.5 x_{t-1} + 3 m2`, so the path through both mediators is `0.5 · 2 · 3`.
fn chain_columns() -> [Vec<f64>; 4] {
    let n = 400;
    let mut x = vec![0.0; n];
    let mut m1 = vec![0.0; n];
    let mut m2 = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 0..n {
        x[t] = ((t as f64) * 0.37).sin();
        if t > 0 {
            let first_shock = if t % 2 == 0 { 0.3 } else { -0.3 };
            m1[t] = 0.5 * x[t - 1] + first_shock;
            m2[t] = 2.0 * m1[t] + 0.2 * ((t as f64) * 1.3).cos();
            y[t] = 1.5 * x[t - 1] + 3.0 * m2[t];
        }
    }
    [x, m1, m2, y]
}

fn chain_series() -> TimeSeriesData {
    let [x, m1, m2, y] = chain_columns();
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("m1", m1.as_slice()), ("m2", m2.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn chain_graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m1 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let m2 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(3), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, m1).unwrap();
    graph.insert_directed(m1, m2).unwrap();
    graph.insert_directed(m2, y0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph
}

#[test]
fn a_multi_node_path_is_the_product_of_the_edge_coefficients_along_it() {
    let ids = [1, 2].map(VariableId::from_raw);
    let query = |nodes: [VariableId; 2]| {
        CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(VariableId::from_raw(0), VariableId::from_raw(3))
                .with_path_nodes(nodes),
        )
    };
    let ctx = ExecutionContext::for_tests(13);
    let run = |nodes: [VariableId; 2], class: bool| {
        Study::series(chain_series())
            .query(query(nodes))
            .graph(if class {
                AcceptedGraph::from(TemporalCpdag::from_temporal_dag(&chain_graph()))
            } else {
                AcceptedGraph::from(chain_graph())
            })
            .refute(RefuteSuite::None)
            .build()
            .unwrap()
            .prepare(&ctx)
            .and_then(|prepared| prepared.estimate_retained(&ctx))
    };
    for class in [false, true] {
        let result = run(ids, class).unwrap();
        let ate = result.estimate().as_effect().unwrap().ate;
        // The product of the three edge slopes along the chain, each the least-squares slope of
        // this very table on the rows t = 1..n (the route's regressions: m1 on x[t-1], m2 on
        // [x[t-1], m1], y on [x[t-1], m1, m2]), solved here from the normal equations.
        let [x, m1, m2, y] = chain_columns();
        let n = x.len();
        let x_lagged: Vec<f64> = (1..n).map(|t| x[t - 1]).collect();
        let (m1, m2, y) = (&m1[1..], &m2[1..], &y[1..]);
        let first = ols_slopes(&[&x_lagged], m1)[0];
        let second = ols_slopes(&[&x_lagged, m1], m2)[1];
        let third = ols_slopes(&[&x_lagged, m1, m2], y)[2];
        assert!((third - 3.0).abs() < 1e-8, "m2 -> y slope {third}");
        let product = first * second * third;
        assert!((ate - product).abs() < 1e-8, "two-node path {ate} vs edge product {product}");
        assert_eq!(result.estimand.mediators.as_ref(), &ids);
        assert!(matches!(
            result.identification.arena.node(result.estimand.functional),
            antecedent_expr::ExprNode::Product(_)
        ));
        // Listed against the graph's causal order, the nodes are not a directed chain.
        let reversed =
            run([ids[1], ids[0]], class).expect_err("a reversed node order is not a chain");
        assert_eq!(
            reversed.detail(),
            Some(antecedent_core::reason_details::temporal_path::NODES_NOT_CAUSALLY_ORDERED),
            "{reversed}"
        );
    }
}
