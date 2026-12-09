//! Engineering tests of the surface `graph_posterior_wide.rs` covers. `graph_posterior_wide.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    reason = "test scaffolding indexes small matrices by node"
)]

use std::collections::HashSet;
use std::sync::Arc;

use antecedent_core::{CausalRng, ExecutionContext, Lag, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{dag_from_adjacency_mask, mask_is_dag, parents_of};
use antecedent_discovery::{
    AdjacencyMask, DiscoveryConstraints, DiscoveryWorkspace, EXACT_MARGINAL_MAX_NODES,
    ExactDagPosterior, GraphPosterior, GraphPrior, LaggedLink, OrderMcmc, StructureMcmc,
    exact_dag_marginals,
};
use antecedent_state::GraphScoreFamily;

mod common;

fn uniform(rng: &mut CausalRng) -> f64 {
    rng.next_f64() * 2.0 - 1.0
}

fn table(names: &[String], columns: &[Vec<f64>]) -> (TabularData, Vec<VariableId>) {
    let storage = common::continuous_storage(names, columns.to_vec());
    let variables = (0..names.len()).map(|i| VariableId::from_raw(i as u32)).collect();
    (TabularData::new(storage), variables)
}

/// `a -> c <- b`, `c -> d -> e`, `a -> e`: a collider with a tail, informative but not
/// degenerate at 120 rows.
fn five_variable_columns(rows: usize) -> Vec<Vec<f64>> {
    let mut rng = CausalRng::from_seed(2024);
    let mut cols = vec![vec![0.0; rows]; 5];
    for r in 0..rows {
        let a = uniform(&mut rng);
        let b = uniform(&mut rng);
        let c = 0.8 * a + 0.8 * b + 0.8 * uniform(&mut rng);
        let d = 0.7 * c + 0.8 * uniform(&mut rng);
        let e = 0.6 * d + 0.4 * a + 0.8 * uniform(&mut rng);
        for (col, v) in cols.iter_mut().zip([a, b, c, d, e]) {
            col[r] = v;
        }
    }
    cols
}

/// Roots `x_0..x_{k-1}` (variables `0..k`) and children `y_j = coef (x_j + x_{j+1 mod k}) + noise`
/// (variables `k..2k`). Every edge sits in an unshielded collider, so the skeleton fixes the
/// orientation of the full structure.
fn ring_columns(k: usize, coef: f64, rows: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = CausalRng::from_seed(seed);
    let mut cols = vec![vec![0.0; rows]; 2 * k];
    for r in 0..rows {
        for j in 0..k {
            cols[j][r] = uniform(&mut rng);
        }
        for j in 0..k {
            cols[k + j][r] = coef * (cols[j][r] + cols[(j + 1) % k][r]) + uniform(&mut rng);
        }
    }
    cols
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("v{i}")).collect()
}

fn max_parents(limit: usize) -> GraphPrior {
    GraphPrior::uniform()
        .with_constraints(DiscoveryConstraints { max_parents: Some(limit), ..Default::default() })
}

fn link(vars: &[VariableId], from: usize, to: usize) -> LaggedLink {
    LaggedLink {
        source: vars[from],
        source_lag: Lag::CONTEMPORANEOUS,
        target: vars[to],
        target_lag: Lag::CONTEMPORANEOUS,
    }
}

fn run_structure(
    engine: &StructureMcmc,
    data: &TabularData,
    vars: &[VariableId],
    prior: &GraphPrior,
    seed: u64,
) -> GraphPosterior {
    engine
        .run_kernel(
            data,
            vars,
            prior,
            GraphScoreFamily::GaussianBic,
            &mut DiscoveryWorkspace::default(),
            &ExecutionContext::for_tests(seed),
        )
        .unwrap()
}

fn run_order(
    engine: &OrderMcmc,
    data: &TabularData,
    vars: &[VariableId],
    prior: &GraphPrior,
    seed: u64,
) -> GraphPosterior {
    engine
        .run_kernel(
            data,
            vars,
            prior,
            GraphScoreFamily::GaussianBic,
            &mut DiscoveryWorkspace::default(),
            &ExecutionContext::for_tests(seed),
        )
        .unwrap_or_else(|error| {
            panic!("order MCMC n_vars={} config={engine:?}: {error}", vars.len())
        })
}

/// Every cell within `0.03 + 5 x` its own Monte-Carlo standard error of the reference.
fn assert_marginals_match(label: &str, post: &GraphPosterior, exact: &[f64]) {
    let mcse = post.edge_mcse().expect("a sampled posterior carries edge MCSE");
    for (cell, (&got, &want)) in post.edge_marginals().iter().zip(exact).enumerate() {
        let band = 0.03 + 5.0 * mcse[cell];
        assert!(
            (got - want).abs() <= band,
            "{label}: cell {cell} (from {} to {}) is {got}, exact {want}, band {band}",
            cell / post.n_vars(),
            cell % post.n_vars()
        );
    }
}

/// The per-edge chain diagnostics agree with the summary the publication gate reads.
fn assert_chain_diagnostics_consistent(label: &str, post: &GraphPosterior) {
    let cells = post.n_vars() * post.n_vars();
    let rhat = post.edge_rhat().expect("per-edge R-hat");
    let ess = post.edge_ess().expect("per-edge ESS");
    assert_eq!((rhat.len(), ess.len()), (cells, cells), "{label}");
    let rhat_max = post.diagnostics().rhat_max.expect("R-hat summary");
    let worst = rhat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Cells that never varied report 1, so the worst cell is the summary or 1.
    assert!(
        worst >= rhat_max - 1e-9 && worst <= rhat_max.max(1.0) + 1e-9,
        "{label}: max edge R-hat {worst} vs {rhat_max}"
    );
    let ess_min = post.diagnostics().ess_bulk_min.expect("ESS summary");
    let smallest = ess.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(smallest <= ess_min + 1e-9, "{label}: min edge ESS {smallest} vs {ess_min}");
}

#[test]
fn mcmc_matches_exhaustive_enumeration_on_five_variables() {
    let cols = five_variable_columns(120);
    let (data, vars) = table(&names(5), &cols);
    let prior = GraphPrior::uniform();
    let exact = ExactDagPosterior::new()
        .run_kernel(
            &data,
            &vars,
            &prior,
            GraphScoreFamily::GaussianBic,
            &mut DiscoveryWorkspace::default(),
            &ExecutionContext::for_tests(1),
        )
        .unwrap();
    assert_eq!(exact.n_graphs(), 29_281 - exact.rejected_invalid() as usize);
    let support: HashSet<AdjacencyMask> = exact.atoms().iter().cloned().collect();
    assert!(exact.atoms().iter().all(|mask| mask_is_dag(mask, 5)));

    let structure =
        StructureMcmc::new().with_schedule(4, 1000, 8000, 1).with_diagnostics_gate(false);
    let post = run_structure(&structure, &data, &vars, &prior, 11);
    assert_marginals_match("structure", &post, exact.edge_marginals());
    assert!(post.atoms().iter().all(|mask| support.contains(mask)));
    assert_chain_diagnostics_consistent("structure", &post);

    let order = OrderMcmc::new().with_schedule(4, 1000, 8000, 1).with_diagnostics_gate(false);
    let post = run_order(&order, &data, &vars, &prior, 12);
    assert_marginals_match("order", &post, exact.edge_marginals());
    assert!(post.atoms().iter().all(|mask| support.contains(mask)));
    assert_chain_diagnostics_consistent("order", &post);
}

/// `ln` Gaussian-BIC local score of `node` on `parents` plus an intercept:
/// `-n/2 (1 + ln 2π + ln σ²) - (|pa| + 1)/2 ln n`, `σ² = SSE / n`. Normal equations with
/// partial pivoting; deliberately not the library's Gram/Cholesky path.
fn local_bic(cols: &[Vec<f64>], node: usize, parents: &[usize]) -> f64 {
    let n = cols[0].len();
    let q = parents.len() + 1;
    let design = |row: usize, k: usize| if k == 0 { 1.0 } else { cols[parents[k - 1]][row] };
    let mut a = vec![vec![0.0; q + 1]; q];
    for row in 0..n {
        for i in 0..q {
            for j in 0..q {
                a[i][j] += design(row, i) * design(row, j);
            }
            a[i][q] += design(row, i) * cols[node][row];
        }
    }
    for col in 0..q {
        let pivot = (col..q).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs())).unwrap();
        a.swap(col, pivot);
        for row in 0..q {
            if row != col {
                let f = a[row][col] / a[col][col];
                for k in col..=q {
                    let sub = f * a[col][k];
                    a[row][k] -= sub;
                }
            }
        }
    }
    let beta: Vec<f64> = (0..q).map(|i| a[i][q] / a[i][i]).collect();
    let sse: f64 = (0..n)
        .map(|row| {
            let fit: f64 = (0..q).map(|k| beta[k] * design(row, k)).sum();
            (cols[node][row] - fit).powi(2)
        })
        .sum();
    let nf = n as f64;
    -0.5 * nf * (1.0 + (2.0 * std::f64::consts::PI).ln() + (sse / nf).ln())
        - 0.5 * (q + 1) as f64 * nf.ln()
}

/// The gate is not a formality at this size: a schedule far shorter than the published one is
/// refused rather than published.
#[test]
fn a_short_twelve_variable_schedule_is_refused_by_the_gate() {
    let k = 6;
    let n = 2 * k;
    let cols = ring_columns(k, 0.13, 300, 9);
    let (data, vars) = table(&names(n), &cols);
    for err in [
        StructureMcmc::new()
            .with_schedule(2, 20, 40, 1)
            .run_kernel(
                &data,
                &vars,
                &max_parents(3),
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(3),
            )
            .unwrap_err(),
        OrderMcmc::new()
            .with_schedule(2, 20, 40, 1)
            .run_kernel(
                &data,
                &vars,
                &max_parents(3),
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(3),
            )
            .unwrap_err(),
    ] {
        assert!(err.to_string().contains("diagnostics gate"), "{err}");
    }
}

/// Sixteen variables: 240 edge bits, the most the inline words of an adjacency hold.
#[test]
fn structure_mcmc_runs_on_sixteen_variables() {
    let k = 8;
    let n = 2 * k;
    let cols = ring_columns(k, 0.6, 400, 13);
    let (data, vars) = table(&names(n), &cols);
    let structure = StructureMcmc::new().with_schedule(2, 300, 300, 1).with_diagnostics_gate(false);
    let post = run_structure(&structure, &data, &vars, &max_parents(3), 4);
    assert_eq!(post.n_vars(), 16);
    assert_eq!(post.edge_marginals().len(), 256);
    assert!(post.atoms().iter().all(|mask| mask_is_dag(mask, n)));
    assert!(post.atoms().iter().any(|mask| mask.words()[1] != 0), "edge bits past word 0");
    let top = post.atoms()[0].clone();
    assert!(dag_from_adjacency_mask(&top, n).is_ok());
}

/// Eighteen variables: the 306 edge bits no longer fit the inline words, and a parent set is a
/// node set wider than sixteen bits. Both samplers run (order MCMC's subset DP is beyond its work
/// budget at eighteen nodes, so it hands the graph to structure MCMC and says so), every atom is a
/// DAG within the parent cap, and an edge required between the two highest nodes is in every
/// atom, which puts its bit past the inline words.
#[test]
fn samplers_run_on_eighteen_variables_past_the_inline_words() {
    let k = 9;
    let n = 2 * k;
    let cols = ring_columns(k, 0.6, 400, 13);
    let (data, vars) = table(&names(n), &cols);
    let mut prior = max_parents(3);
    prior.constraints.required = Arc::from([link(&vars, n - 1, n - 2)]);

    let structure = StructureMcmc::new().with_schedule(2, 300, 300, 1).with_diagnostics_gate(false);
    let order = OrderMcmc::new().with_schedule(2, 300, 300, 1).with_diagnostics_gate(false);
    for (label, post) in [
        ("structure", run_structure(&structure, &data, &vars, &prior, 4)),
        ("order", run_order(&order, &data, &vars, &prior, 5)),
    ] {
        assert_eq!(post.n_vars(), n, "{label}");
        if label == "order" {
            assert_eq!(post.algorithm().map(|a| &**a), Some("order_mcmc_via_structure_mcmc"));
        }
        assert_eq!(post.edge_marginals().len(), n * n, "{label}");
        assert!(
            post.atoms().iter().all(|mask| {
                mask_is_dag(mask, n)
                    && mask.has_edge(n, n - 1, n - 2)
                    && mask.words().len() > 4
                    && (0..n).all(|v| parents_of(mask, n, v).len() <= 3)
            }),
            "{label}"
        );
        assert!((post.edge_marginals()[(n - 1) * n + (n - 2)] - 1.0).abs() < 1e-12, "{label}");
        let keys: HashSet<u64> = post.graph_keys().iter().copied().collect();
        let masks: HashSet<AdjacencyMask> = post.atoms().iter().cloned().collect();
        assert_eq!(keys.len(), masks.len(), "{label}: one graph key per distinct graph");
    }
}

// ---------------------------------------------------------------------------------------------
// Exact marginals by dynamic programming, against enumeration and against the samplers.
// ---------------------------------------------------------------------------------------------

/// Seven variables of a connected linear model with a collider at `x2`: roots `x0`, `x1`;
/// `x2 <- x0, x1`; `x3 <- x2`; `x4 <- x3, x0`; `x5 <- x4`; `x6 <- x5, x2`. The first `n` are used.
fn tractable_columns(n: usize, rows: usize, seed: u64) -> Vec<Vec<f64>> {
    assert!((5..=7).contains(&n));
    let mut rng = CausalRng::from_seed(seed);
    let mut cols = vec![vec![0.0; rows]; 7];
    for r in 0..rows {
        let x0 = uniform(&mut rng);
        let x1 = uniform(&mut rng);
        let x2 = 0.7 * x0 + 0.7 * x1 + 0.6 * uniform(&mut rng);
        let x3 = 0.8 * x2 + 0.6 * uniform(&mut rng);
        let x4 = 0.6 * x3 + 0.5 * x0 + 0.6 * uniform(&mut rng);
        let x5 = 0.7 * x4 + 0.6 * uniform(&mut rng);
        let x6 = 0.6 * x5 + 0.5 * x2 + 0.6 * uniform(&mut rng);
        for (col, value) in cols.iter_mut().zip([x0, x1, x2, x3, x4, x5, x6]) {
            col[r] = value;
        }
    }
    cols.truncate(n);
    cols
}

/// Every labelled DAG visited once, by assigning each node its parent set in turn: the state
/// is the ancestors and descendants of every node, so a parent set that would close a cycle is
/// never offered. The mass of each `(node, parent set)` is the total weight of the DAGs that
/// give the node that set, kept relative to the best weight seen so far.
struct Enumeration {
    n: usize,
    log_factor: Vec<Vec<f64>>,
    mass: Vec<Vec<f64>>,
    top: f64,
    chosen: [usize; 8],
}

impl Enumeration {
    fn visit(&mut self, node: usize, weight: f64, descendants: [usize; 8], ancestors: [usize; 8]) {
        // A parent of `node` can be neither `node` itself nor one of its descendants.
        let allowed = ((1usize << self.n) - 1) & !descendants[node] & !(1 << node);
        let mut parents = allowed;
        loop {
            let factor = self.log_factor[node][parents];
            if factor > f64::NEG_INFINITY {
                self.chosen[node] = parents;
                if node + 1 == self.n {
                    self.record(weight + factor);
                } else {
                    let (below, above) = Self::add_edges(descendants, ancestors, node, parents);
                    self.visit(node + 1, weight + factor, below, above);
                }
            }
            if parents == 0 {
                break;
            }
            parents = (parents - 1) & allowed;
        }
    }

    /// The closure after the edges `parent -> node` for every parent in the set.
    fn add_edges(
        mut descendants: [usize; 8],
        mut ancestors: [usize; 8],
        node: usize,
        parents: usize,
    ) -> ([usize; 8], [usize; 8]) {
        let below = (1 << node) | descendants[node];
        let mut rest = parents;
        while rest != 0 {
            let parent = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let above = (1 << parent) | ancestors[parent];
            let mut sinks = below;
            while sinks != 0 {
                ancestors[sinks.trailing_zeros() as usize] |= above;
                sinks &= sinks - 1;
            }
            let mut sources = above;
            while sources != 0 {
                descendants[sources.trailing_zeros() as usize] |= below;
                sources &= sources - 1;
            }
        }
        (descendants, ancestors)
    }

    fn record(&mut self, log_weight: f64) {
        if log_weight > self.top {
            let scale = (self.top - log_weight).exp();
            for row in &mut self.mass {
                for cell in row.iter_mut() {
                    *cell *= scale;
                }
            }
            self.top = log_weight;
        }
        let weight = (log_weight - self.top).exp();
        for node in 0..self.n {
            self.mass[node][self.chosen[node]] += weight;
        }
    }
}

/// `P(i -> j)` of the uniform-prior Gaussian-BIC posterior with at most `max_parents` parents,
/// by visiting every DAG, scored by [`local_bic`] (an implementation that shares no code with
/// the library).
fn enumerated_marginals(cols: &[Vec<f64>], max_parents: usize) -> Vec<f64> {
    let n = cols.len();
    let mut log_factor = vec![vec![f64::NEG_INFINITY; 1 << n]; n];
    for (node, row) in log_factor.iter_mut().enumerate() {
        for (parents, slot) in row.iter_mut().enumerate() {
            if parents & (1 << node) != 0 || parents.count_ones() as usize > max_parents {
                continue;
            }
            let list: Vec<usize> = (0..n).filter(|p| (parents >> p) & 1 == 1).collect();
            *slot = local_bic(cols, node, &list);
        }
    }
    let mut walk = Enumeration {
        n,
        log_factor,
        mass: vec![vec![0.0; 1 << n]; n],
        top: f64::NEG_INFINITY,
        chosen: [0; 8],
    };
    walk.visit(0, 0.0, [0; 8], [0; 8]);
    let total: f64 = walk.mass[0].iter().sum();
    let mut marginals = vec![0.0; n * n];
    for target in 0..n {
        for (parents, mass) in walk.mass[target].iter().enumerate() {
            for source in (0..n).filter(|s| (parents >> s) & 1 == 1) {
                marginals[source * n + target] += mass / total;
            }
        }
    }
    marginals
}

fn assert_close(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (cell, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-9, "{label}: cell {cell} is {g}, enumeration {w}");
    }
}

/// The dynamic programme (and, up to six variables, the library's enumerating engine) against
/// the independent enumeration, cell by cell.
fn assert_exact_posterior_matches_enumeration(n: usize, seed: u64) {
    let cols = tractable_columns(n, 1000, seed);
    let (data, vars) = table(&names(n), &cols);
    let prior = GraphPrior::uniform();
    let reference = enumerated_marginals(&cols, n - 1);
    let total_edge_mass: f64 = reference.iter().sum();
    assert!(total_edge_mass > 0.5, "the posterior is not degenerate: {reference:?}");
    let dp = exact_dag_marginals(
        &data,
        &vars,
        &prior,
        GraphScoreFamily::GaussianBic,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    assert_eq!(dp.n_vars, n);
    assert_close(&format!("dynamic programme, {n} variables"), &dp.edge_marginals, &reference);
    if n <= 6 {
        let engine = ExactDagPosterior::new()
            .run_kernel(
                &data,
                &vars,
                &prior,
                GraphScoreFamily::GaussianBic,
                &mut DiscoveryWorkspace::default(),
                &ExecutionContext::for_tests(1),
            )
            .unwrap();
        assert_close(
            &format!("enumerating engine, {n} variables"),
            engine.edge_marginals(),
            &reference,
        );
    }
}

#[test]
fn exact_marginals_equal_an_independent_enumeration_on_five_and_six_variables() {
    assert_exact_posterior_matches_enumeration(5, 4_604_603);
    assert_exact_posterior_matches_enumeration(6, 4_604_604);
}

#[test]
fn exact_marginals_respect_the_parent_cap_and_refuse_beyond_their_size() {
    let cols = tractable_columns(6, 1000, 77);
    let (data, vars) = table(&names(6), &cols);
    let capped = max_parents(2);
    let dp = exact_dag_marginals(
        &data,
        &vars,
        &capped,
        GraphScoreFamily::GaussianBic,
        &ExecutionContext::for_tests(1),
    )
    .unwrap();
    assert_close("parent cap of two", &dp.edge_marginals, &enumerated_marginals(&cols, 2));

    let too_wide = EXACT_MARGINAL_MAX_NODES + 1;
    let cols: Vec<Vec<f64>> = (0..too_wide).map(|i| cols[i % cols.len()].clone()).collect();
    let (data, vars) = table(&names(too_wide), &cols);
    let refused = exact_dag_marginals(
        &data,
        &vars,
        &max_parents(3),
        GraphScoreFamily::GaussianBic,
        &ExecutionContext::for_tests(1),
    )
    .unwrap_err();
    let text = refused.to_string();
    assert!(text.contains("search.operations"), "{text}");
    assert!(text.contains("exact marginal recursion"), "{text}");
    assert!(!text.contains("at most"), "{text}");
}
