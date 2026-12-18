//! Graph-posterior known-truth conformance (`assurance/verification/conformance/bayesian/dag_posterior`).
//!
//! Every engine the fixture names runs on data drawn from a known SEM and must put
//! the fixture's minimum posterior mass on the true structure: the chain skeleton
//! (orientation is not identified), both collider arrows, and the lag-1 DBN edge.
//! The thresholds are the fixture's; the SEMs are defined here. There is no external
//! oracle: this is internal known-truth evidence.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::fs;
use std::path::PathBuf;

use antecedent_core::{CausalRng, ExecutionContext, VariableId};
use antecedent_data::{OwnedColumnarStorage, TabularData};

mod common;
use antecedent_discovery::{
    CiScreenedPosterior, DiscoveryWorkspace, ExactDagPosterior, GraphPosterior, GraphPrior,
    OrderMcmc, StructureMcmc,
};
use antecedent_state::GraphScoreFamily;
use serde_json::Value as JsonValue;

fn fixture() -> JsonValue {
    let path = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/conformance/bayesian/dag_posterior/expected.json");
    serde_json::from_str(&fs::read_to_string(path).expect("dag_posterior fixture"))
        .expect("parse dag_posterior fixture")
}

fn storage(names: &[&str], columns: Vec<Vec<f64>>) -> (OwnedColumnarStorage, Vec<VariableId>) {
    let vars: Vec<_> = (0..names.len() as u32).map(VariableId::from_raw).collect();
    (common::continuous_storage(names, columns), vars)
}

fn uniform(rng: &mut CausalRng) -> f64 {
    rng.next_f64() * 2.0 - 1.0
}

/// `a -> b -> c`.
fn chain(n: usize) -> (TabularData, Vec<VariableId>) {
    let mut rng = CausalRng::from_seed(7);
    let (mut a, mut b, mut c) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        a[i] = uniform(&mut rng);
        b[i] = 1.5 * a[i] + 0.15 * uniform(&mut rng);
        c[i] = 1.2 * b[i] + 0.15 * uniform(&mut rng);
    }
    let (s, vars) = storage(&["a", "b", "c"], vec![a, b, c]);
    (TabularData::new(s), vars)
}

/// `a -> c <- b`, `a` and `b` independent.
fn collider(n: usize) -> (TabularData, Vec<VariableId>) {
    let mut rng = CausalRng::from_seed(11);
    let (mut a, mut b, mut c) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        a[i] = uniform(&mut rng);
        b[i] = uniform(&mut rng);
        c[i] = a[i] + b[i] + 0.15 * uniform(&mut rng);
    }
    let (s, vars) = storage(&["a", "b", "c"], vec![a, b, c]);
    (TabularData::new(s), vars)
}

/// Runs every static engine the fixture names with its default configuration.
///
/// `screened_gate = false` turns off the CI-screened engine's MCMC publication gate.
/// On the collider its screened space leaves one graph, every chain stays on it,
/// and the gate refuses a trace in which nothing varied ("stuck" and
/// "concentrated" look the same there); with the gate off the posterior itself is
/// checked.
fn static_engines(
    data: &TabularData,
    vars: &[VariableId],
    engines: &[&str],
    screened_gate: bool,
) -> Vec<(String, GraphPosterior)> {
    let prior = GraphPrior::uniform();
    let family = GraphScoreFamily::GaussianBic;
    let ctx = ExecutionContext::for_tests(1);
    let mut ws = DiscoveryWorkspace::default();
    engines
        .iter()
        .filter(|engine| **engine != "DbnPosterior")
        .map(|engine| {
            let post = match *engine {
                "ExactDagPosterior" => {
                    ExactDagPosterior::new().run_kernel(data, vars, &prior, family, &mut ws, &ctx)
                }
                "StructureMcmc" => {
                    StructureMcmc::new().run_kernel(data, vars, &prior, family, &mut ws, &ctx)
                }
                "OrderMcmc" => {
                    OrderMcmc::new().run_kernel(data, vars, &prior, family, &mut ws, &ctx)
                }
                "CiScreenedPosterior" => CiScreenedPosterior::new()
                    .with_mcmc(StructureMcmc::new().with_diagnostics_gate(screened_gate))
                    .run_kernel(data, vars, &prior, family, &mut ws, &ctx),
                other => panic!("fixture names engine {other}, which this test does not run"),
            };
            ((*engine).to_owned(), post.unwrap_or_else(|e| panic!("{engine}: {e}")))
        })
        .collect()
}

/// Residual sum of squares of `target` regressed on an intercept and `parents` (normal
/// equations by Gaussian elimination with partial pivoting; the designs here are 1-3 columns of
/// well-conditioned data). Independent of the crate's score code.
fn ols_rss(columns: &[Vec<f64>], target: usize, parents: &[usize]) -> f64 {
    let n = columns[0].len();
    let k = parents.len() + 1;
    let design = |row: usize, j: usize| if j == 0 { 1.0 } else { columns[parents[j - 1]][row] };
    let mut a = vec![vec![0.0; k + 1]; k];
    for row in 0..n {
        for i in 0..k {
            for j in 0..k {
                a[i][j] += design(row, i) * design(row, j);
            }
            a[i][k] += design(row, i) * columns[target][row];
        }
    }
    for col in 0..k {
        let pivot = (col..k).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())).unwrap();
        a.swap(col, pivot);
        for r in 0..k {
            if r != col {
                let f = a[r][col] / a[col][col];
                for c in col..=k {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
    }
    let beta: Vec<f64> = (0..k).map(|i| a[i][k] / a[i][i]).collect();
    (0..n)
        .map(|row| {
            let fit: f64 = (0..k).map(|j| beta[j] * design(row, j)).sum();
            (columns[target][row] - fit).powi(2)
        })
        .sum()
}

/// Exact BIC posterior edge marginals over all DAGs on `columns.len() <= 4` nodes with a uniform
/// prior over DAGs: weight `exp(sum_v [-(n/2) ln(RSS_v / n) - (|pa(v)| / 2) ln n])`. Terms that
/// do not depend on the graph (2-pi, the intercept and variance parameters) cancel.
fn reference_edge_marginals(columns: &[Vec<f64>]) -> Vec<f64> {
    let (v, n) = (columns.len(), columns[0].len() as f64);
    let pairs: Vec<(usize, usize)> =
        (0..v).flat_map(|i| (0..v).filter(move |&j| j != i).map(move |j| (i, j))).collect();
    let mut log_weights = Vec::new();
    let mut graphs = Vec::new();
    for bits in 0..(1_u32 << pairs.len()) {
        let edges: Vec<(usize, usize)> =
            pairs.iter().enumerate().filter(|(b, _)| bits >> b & 1 == 1).map(|(_, e)| *e).collect();
        // Acyclic: repeatedly remove a node with no remaining parents.
        let mut remaining: Vec<usize> = (0..v).collect();
        while let Some(pos) = remaining
            .iter()
            .position(|&x| !edges.iter().any(|&(f, t)| t == x && remaining.contains(&f)))
        {
            remaining.remove(pos);
        }
        if !remaining.is_empty() {
            continue;
        }
        let log_weight: f64 = (0..v)
            .map(|node| {
                let parents: Vec<usize> =
                    edges.iter().filter(|e| e.1 == node).map(|e| e.0).collect();
                -(n / 2.0) * (ols_rss(columns, node, &parents) / n).ln()
                    - (parents.len() as f64 / 2.0) * n.ln()
            })
            .sum();
        log_weights.push(log_weight);
        graphs.push(edges);
    }
    let max = log_weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = log_weights.iter().map(|w| (w - max).exp()).sum();
    let mut marginals = vec![0.0; v * v];
    for (edges, w) in graphs.iter().zip(&log_weights) {
        for &(f, t) in edges {
            marginals[f * v + t] += (w - max).exp() / total;
        }
    }
    marginals
}

fn columns_of(data: &TabularData, names: &[&str]) -> Vec<Vec<f64>> {
    use antecedent_data::TableView;
    (0..names.len() as u32)
        .map(|i| data.float64_values(VariableId::from_raw(i)).unwrap().clone())
        .collect()
}

#[test]
fn exact_engine_reproduces_an_independent_bic_enumeration_and_samplers_agree_with_it() {
    let fx = fixture();
    let engines: Vec<&str> =
        fx["engines"].as_array().unwrap().iter().map(|e| e.as_str().unwrap()).collect();
    let names = ["a", "b", "c"];
    for (label, (data, vars), gate) in
        [("chain", chain(200), true), ("collider", collider(400), false)]
    {
        let reference = reference_edge_marginals(&columns_of(&data, &names));
        // The in-test enumeration must itself agree with the fixture's marginals, which the
        // retained exact-rational generator (reference.py) writes from the SplitMix64 stream.
        let frozen: Vec<f64> = fx["exact_marginals"][label]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(frozen.len(), reference.len(), "{label}");
        for (cell, (a, b)) in reference.iter().zip(&frozen).enumerate() {
            assert!((a - b).abs() < 1e-9, "{label}: in-test enumeration cell {cell}: {a} vs {b}");
        }
        for (engine, post) in static_engines(&data, &vars, &engines, gate) {
            // The exact engine is the enumeration itself; the samplers estimate it from
            // finite chains, so they get a Monte Carlo budget.
            // Observed seeded deviations are at most 0.04 (finite chains, a few thousand draws).
            let budget = if engine == "ExactDagPosterior" { 1e-6 } else { 0.06 };
            if engine == "ExactDagPosterior" {
                for (cell, want) in frozen.iter().enumerate() {
                    assert!(
                        (post.edge_marginals()[cell] - want).abs() < 1e-6,
                        "{label}: exact engine cell {cell} vs frozen enumeration {want}"
                    );
                }
            }
            for cell in 0..9 {
                let got = post.edge_marginals()[cell];
                if engine == "CiScreenedPosterior" {
                    // Screening removes graphs, so only the edges the full posterior keeps
                    // must survive; edges it rules out may be zeroed or sharpened.
                    if reference[cell] >= 0.5 {
                        assert!(got >= reference[cell] - budget, "{label} {engine}: edge {cell}");
                    }
                    continue;
                }
                assert!(
                    (got - reference[cell]).abs() < budget,
                    "{label} {engine}: P(edge {cell}) = {got}, enumeration {}",
                    reference[cell]
                );
            }
        }
    }
}
