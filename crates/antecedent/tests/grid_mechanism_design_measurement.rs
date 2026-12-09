//! Repeated-sampling coverage of the mechanism and design coordinates on every graph class,
//! structure route and validation mode they are offered under: anomaly and change attribution
//! (`gcm.fit`, `gcm.fit.bayesian`, `gcm.attribution.bayesian`), the per-unit counterfactual's
//! mean effect (`gcm.fit`), the trial-to-target transported effect (`transport.trial_ipw`,
//! `transport.trial_bayesian_bootstrap`) and the network-interference exposure contrast
//! (`interference.ht_hajek`, `interference.cluster_neyman`, `interference.observational_ipw`,
//! `interference.bayesian_gaussian`, `interference.cluster_bayesian_bootstrap`).
//!
//! One test measures one coordinate: a query, a graph class, an inference mode, an estimator and
//! a structure family (a given graph, or a graph posterior). The validation modes and, for a
//! given graph, its accepted twin are sibling executions of that coordinate: the driver
//! (`common/grid_cell.rs`) measures the first listed execution on every replicate and requires
//! every sibling to report its interval bit for bit.
//!
//! Every truth is the exact population value of the reported functional:
//!
//! * Anomaly attribution scores the target against a fixed reference equal to the target's true
//!   marginal location and scale. The standardized deviation is then standard normal, the
//!   two-sided tail probability `U = 2Φ(−|z|)` is uniform, and the mean score `E[−log U]` is
//!   exactly 1 whatever the structure.
//! * Change attribution contrasts two stacked populations (or two time ranges of one series)
//!   that differ only in the target's intercept, so the total change of the target's mean is the
//!   intercept shift.
//! * The counterfactual's mean effect of `do(a = 1)` against `do(a = 0)` on a linear outcome is
//!   the outcome's coefficient on `a`.
//! * The transported effect is `E[τ(x) | S = 0]`: `1 − 2·E[x σ(0.5x)]` when trial membership
//!   depends on the effect modifier `x` (computed by quadrature of the closed-form integrand),
//!   and the constant effect when membership is random.
//! * Every interference contrast is a constant structural effect of the stated exposure change.
//!   The two-stage saturation Welch interval is the exception the cell driver cannot score: the
//!   effect standard error is not a number, and the published interval is the cluster t interval
//!   on `interference_inference`.
//!
//! A graph posterior holds one atom, except where one atom publishes no interval: a frequentist
//! counterfactual's interval over a posterior is the spread of the mixture of several atoms
//! re-run on shared resampled tables, so that posterior holds two atoms that both identify the
//! same effect.
//!
//! The driver scores the reported 0.95 interval and the 0.90 interval of the same execution: a
//! posterior-quantile interval re-summarized from the retained draws, a normal interval re-formed
//! from the published standard error.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "test scaffolding indexes rows with small integers and keeps one design table in one body"
)]

mod common;
#[path = "common/grid_cell.rs"]
mod grid_cell;

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, CausalPosterior, InferenceMode, InterferenceSpec, RefuteSuite,
    Study, StudyBuilder, StudyResult, TransportTrialSpec,
};
use antecedent_core::{
    AnomalyAttributionQuery, AnomalyReference, AssignmentDesign, CausalQuery,
    ChangeAttributionQuery, ContinuousDomain, CounterfactualQuery, DeclaredSamplingDesign,
    ExecutionContext, ExposureLevel, ExposureMapping, ExposurePropensityProvenance, GridSpec,
    InterferenceFunctional, InterferenceQuery, Intervention, Lag, PopulationSelector,
    ResponseFunctional, ResponseQuery, TransportQuery, Value, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData, TimeSeriesData};
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, LagMask, SamplingSummary, adjacency_mask_from_admg,
    adjacency_mask_from_cpdag, adjacency_masks_from_pag, set_edge, with_lagged_edge,
};
use antecedent_graph::{
    Admg, Cpdag, Dag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalAdmg,
    TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged,
};
use antecedent_prob::InferenceDiagnostics;
use common::measurement::{
    Construction, CoverageTally, GRID_POINTS, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian,
    grid_for, grid_n, grid_seed, map_replicates, n_sim, smoke_budget, stream_seed, unit_uniform,
};
use common::measurement_bind::constructions;
use common::reported::{GATE_LEVEL, posterior_pair, published_scalar_interval, scalar_normal_pair};
use common::static_dgp::{sigmoid, uniform};
use grid_cell::{
    Cell, IntervalPair, PointTolerance, ScalarAccuracy, Target, measure, measure_at,
    measure_published_scalar, measure_refusable, run_variant, sharing_base,
};

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn table(columns: &[&str], values: &[Vec<f64>]) -> TabularData {
    TabularData::from_f64_columns(
        columns.iter().zip(values).map(|(name, col)| (*name, col.as_slice())),
    )
    .unwrap()
}

fn series(columns: &[&str], values: &[Vec<f64>]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns(
        columns.iter().zip(values).map(|(name, col)| (*name, col.as_slice())),
        1,
    )
    .unwrap()
}

fn sampling() -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic("grid_mechanism_design_atom"),
        rejected_invalid: 0,
    }
}

/// Directed edges `from -> to` packed into one adjacency word on `nodes` variables.
fn directed_mask(nodes: usize, edges: &[(usize, usize)]) -> u64 {
    edges.iter().fold(0_u64, |mask, &(from, to)| set_edge(mask, nodes, from, to, true))
}

/// A graph posterior of one or more atoms of `kind` over `nodes` variables: contemporaneous
/// adjacency words, optional PAG circle words, and lag-one directed edges shared by every atom
/// (a lagged temporal-ADMG atom also carries an empty lagged latent-confounder set).
fn posterior(
    nodes: usize,
    weights: &[f64],
    atoms: Vec<u64>,
    kind: GraphPosteriorAtomKind,
    circles: Option<u64>,
    lags: &[(usize, usize)],
) -> GraphPosterior {
    let temporal_admg = kind == GraphPosteriorAtomKind::TemporalAdmg;
    let count = atoms.len();
    let mut graph = GraphPosterior::new(
        nodes,
        weights.to_vec(),
        atoms,
        vec![0.0; nodes * nodes],
        vec![0.0; nodes * nodes],
        sampling(),
    )
    .unwrap()
    .with_atom_kind(kind);
    if let Some(circles) = circles {
        graph = graph.with_mark_masks(vec![circles; count]).unwrap();
    }
    if !lags.is_empty() {
        let lagged = lags.iter().fold(LagMask::EMPTY, |mask, &(from, to)| {
            with_lagged_edge(mask, nodes, 1, from, to, true).unwrap()
        });
        graph = graph
            .with_lagged_marginals(1, vec![0.0; nodes * nodes])
            .unwrap()
            .with_lag_masks(vec![lagged; count])
            .unwrap();
        if temporal_admg {
            graph = graph.with_lag_bidirected_masks(vec![LagMask::EMPTY; count]).unwrap();
        }
    }
    graph
}

// ---------------------------------------------------------------- structures

/// The graph class of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Dag,
    Cpdag,
    Pag,
    Admg,
    TemporalDag,
    TemporalCpdag,
    TemporalPag,
    TemporalAdmg,
}

impl Class {
    fn atom_kind(self) -> GraphPosteriorAtomKind {
        match self {
            Self::Dag | Self::TemporalDag => GraphPosteriorAtomKind::Dag,
            Self::Cpdag | Self::TemporalCpdag => GraphPosteriorAtomKind::Cpdag,
            Self::Pag | Self::TemporalPag => GraphPosteriorAtomKind::Pag,
            Self::Admg => GraphPosteriorAtomKind::Admg,
            Self::TemporalAdmg => GraphPosteriorAtomKind::TemporalAdmg,
        }
    }
}

/// How an execution is given its structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Via {
    Explicit,
    Accepted,
    Posterior,
}

use Via::{Accepted, Explicit, Posterior};

/// One execution of a coordinate: its structure route and validation mode.
type Variant = (Via, RefuteSuite);

/// The inference mode of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Frequentist,
    Bayesian,
}

/// A given structure in its own class.
enum Structure {
    Dag(Dag),
    Cpdag(Cpdag),
    Pag(Pag),
    Admg(Admg),
    TemporalDag(TemporalDag),
    TemporalCpdag(TemporalCpdag),
    TemporalPag(TemporalPag),
    TemporalAdmg(TemporalAdmg),
}

macro_rules! supplied {
    ($builder:expr, $graph:expr, $accepted:expr) => {
        if $accepted {
            $builder.graph(AcceptedGraph::from($graph.clone()))
        } else {
            $builder.graph($graph.clone())
        }
    };
}

impl Structure {
    fn bind(&self, builder: StudyBuilder, accepted: bool) -> StudyBuilder {
        match self {
            Self::Dag(g) => supplied!(builder, g, accepted),
            Self::Cpdag(g) => supplied!(builder, g, accepted),
            Self::Pag(g) => supplied!(builder, g, accepted),
            Self::Admg(g) => supplied!(builder, g, accepted),
            Self::TemporalDag(g) => supplied!(builder, g, accepted),
            Self::TemporalCpdag(g) => supplied!(builder, g, accepted),
            Self::TemporalPag(g) => supplied!(builder, g, accepted),
            Self::TemporalAdmg(g) => supplied!(builder, g, accepted),
        }
    }
}

/// The structure of a coordinate: a given graph (explicit or accepted) or a graph posterior.
enum Graph {
    Given(Structure),
    Posterior(Box<GraphPosterior>),
}

impl Graph {
    fn attach(&self, builder: StudyBuilder, via: Via) -> StudyBuilder {
        match (self, via) {
            (Self::Posterior(graph), Posterior) => builder.graph_posterior((**graph).clone()),
            (Self::Given(structure), Explicit) => structure.bind(builder, false),
            (Self::Given(structure), Accepted) => structure.bind(builder, true),
            (Self::Given(_), Posterior) | (Self::Posterior(_), Explicit | Accepted) => {
                panic!("a coordinate's variants share its structure family")
            }
        }
    }
}

fn dag(nodes: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(nodes);
    for &(from, to) in edges {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    graph
}

fn admg(nodes: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(nodes);
    for &(from, to) in directed {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    for &(left, right) in bidirected {
        graph.insert_bidirected(d(left), d(right)).unwrap();
    }
    graph
}

fn marked(a: DenseNodeId, b: DenseNodeId, at_a: Endpoint, at_b: Endpoint) -> MarkedEdge {
    MarkedEdge { a, b, at_a, at_b, middle: MiddleMark::Empty }
}

/// The data a study reads.
enum Rows {
    Table(TabularData),
    Series(TimeSeriesData),
}

impl Rows {
    fn builder(&self) -> StudyBuilder {
        match self {
            Self::Table(data) => Study::tabular(data.clone()),
            Self::Series(data) => Study::series(data.clone()),
        }
    }
}

fn execute(test: &str, builder: StudyBuilder, variant: Variant, seed: u64) -> (Study, StudyResult) {
    execute_in(test, builder, variant, &ExecutionContext::for_tests(seed))
}

fn execute_in(
    test: &str,
    builder: StudyBuilder,
    (via, suite): Variant,
    ctx: &ExecutionContext,
) -> (Study, StudyResult) {
    let study =
        builder.refute(suite).build().unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"));
    let result =
        run_variant(&study, ctx).unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"));
    (study, result)
}

fn published_scalar(
    cell: Cell,
    target: &Target,
    run: impl Fn(u64, usize) -> (Study, StudyResult) + Sync,
    column: impl Fn(&StudyResult) -> Option<usize> + Sync,
    point: fn(&StudyResult) -> f64,
    unit_sd: f64,
) {
    measure_published_scalar(
        cell,
        target,
        run,
        |result| {
            let interval = if cell.interval == "none" {
                None
            } else {
                published_scalar_interval(result, column(result))
            };
            vec![[interval, None]]
        },
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(unit_sd),
            criterion: "absolute_published_scalar_error_within_three_design_standard_errors",
            point,
        },
    );
}

fn mean_anomaly(result: &StudyResult) -> f64 {
    let [anomaly] = result.anomaly().expect("published anomaly scores") else {
        panic!("the design publishes one anomaly target");
    };
    anomaly.scores.iter().sum::<f64>() / anomaly.scores.len() as f64
}

fn total_change(result: &StudyResult) -> f64 {
    result.change_attribution().expect("published change attribution").total_change
}

// ================================================================ attribution

/// Residual scale of every attribution target.
const NOISE: f64 = 0.7;
/// The anomaly target's intercept: the fixed reference's center.
const CENTER: f64 = 1.0;
/// The anomaly mean score against the target's true location and scale: `E[−log U]` for a
/// uniform two-sided tail probability `U`, i.e. the mean of an `Exp(1)` variable.
const ANOMALY_TRUTH: f64 = 1.0;
/// Intercepts of the baseline and comparison populations of a change attribution.
const BASELINE: f64 = 1.0;
const COMPARISON: f64 = 3.0;
/// Rows of an anomaly design.
const N_ANOMALY: usize = 1000;
/// Rows of each population of a change design.
const N_POPULATION: usize = 600;
fn grid_rows(base: usize) -> usize {
    smoke_budget(grid_n(base), grid_for(base).n_at(0, base))
}
/// Posterior draws of a Bayesian attribution.
fn attribution_draws() -> usize {
    smoke_budget(400, 40)
}
/// Circular-block bootstrap replicates of a frequentist attribution interval.
fn attribution_replicates() -> u32 {
    u32::try_from(smoke_budget(200, 50)).unwrap()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttrKind {
    Anomaly,
    Change,
}

/// The data laws of the attribution designs. In every law the target is the last column and
/// `c` is its intercept (constant for an anomaly design, the population's for a change design);
/// `e` is a fresh standard normal draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Law {
    /// `z, y`: `y = c + 2z + 0.7e`.
    Chain,
    /// `z, w, y`: `y = c + z + w + 0.7e`.
    Collider,
    /// `a, b, t`: a latent `u` moves `a = u + e` and `b = u + e`; `t = c + a + b + 0.7e`.
    ConfoundedCollider,
    /// `x, y`: a latent `u` moves `x = u + e` and `y = c + u + 0.7e`.
    ConfoundedPair,
    /// Series `x, y`: `y_t = c + 2x_{t−1} + 0.7e`.
    LagChain,
    /// Series `x, y`: a latent `u_t` moves `x_t = u_t + e` and `y_t = c + 2x_{t−1} + u_t + 0.7e`.
    LagConfoundedPair,
    /// Series `a, b, t`: a latent `u_t` moves `a_t = u_t + e`, `b_t = u_t + e`;
    /// `t_t = c + a_{t−1} + b_{t−1} + 0.7e`.
    LagConfoundedCollider,
    /// Series `a, b, t`: `t_t = c + a_{t−1} + b_t + 0.7e`.
    LagMixed,
}

impl Law {
    fn name(self) -> &'static str {
        match self {
            Self::Chain => "attribution_chain",
            Self::Collider => "attribution_collider",
            Self::ConfoundedCollider => "attribution_confounded_collider",
            Self::ConfoundedPair => "attribution_confounded_pair",
            Self::LagChain => "attribution_lag_chain",
            Self::LagConfoundedPair => "attribution_lag_confounded_pair",
            Self::LagConfoundedCollider => "attribution_lag_confounded_collider",
            Self::LagMixed => "attribution_lag_mixed",
        }
    }

    fn columns(self) -> &'static [&'static str] {
        match self {
            Self::Chain => &["z", "y"],
            Self::Collider => &["z", "w", "y"],
            Self::ConfoundedPair | Self::LagChain | Self::LagConfoundedPair => &["x", "y"],
            Self::ConfoundedCollider | Self::LagConfoundedCollider | Self::LagMixed => {
                &["a", "b", "t"]
            }
        }
    }

    fn target(self) -> u32 {
        self.columns().len() as u32 - 1
    }

    fn is_series(self) -> bool {
        matches!(
            self,
            Self::LagChain | Self::LagConfoundedPair | Self::LagConfoundedCollider | Self::LagMixed
        )
    }

    /// Exact variance of the target's (stationary) marginal law.
    fn target_variance(self) -> f64 {
        let noise = NOISE * NOISE;
        match self {
            // 4·Var z (or 4·Var x_{t−1}) plus the residual.
            Self::Chain | Self::LagChain => 4.0 + noise,
            Self::Collider | Self::LagMixed => 2.0 + noise,
            // Var(a + b) = Var(2u + e1 + e2) = 4 + 2.
            Self::ConfoundedCollider | Self::LagConfoundedCollider => 6.0 + noise,
            Self::ConfoundedPair => 1.0 + noise,
            // 4·Var x_{t−1} = 4·2, plus Var u_t = 1 (independent of x_{t−1}).
            Self::LagConfoundedPair => 8.0 + 1.0 + noise,
        }
    }

    /// `rows` rows of the law, the target's intercept `intercept(row)`. A series starts from a
    /// draw of its stationary law, so every row's target has the stated marginal law.
    fn rows(self, rows: usize, intercept: impl Fn(usize) -> f64, seed: u64) -> Rows {
        let mut g = gaussian(seed);
        let width = self.columns().len();
        let mut cols: Vec<Vec<f64>> = (0..width).map(|_| Vec::with_capacity(rows)).collect();
        let mut previous: [f64; 2] = match self {
            Self::LagChain | Self::LagMixed => [g(), 0.0],
            Self::LagConfoundedPair => {
                let u = g();
                [u + g(), 0.0]
            }
            Self::LagConfoundedCollider => {
                let u = g();
                [u + g(), u + g()]
            }
            _ => [0.0, 0.0],
        };
        for i in 0..rows {
            let c = intercept(i);
            match self {
                Self::Chain => {
                    let z = g();
                    cols[0].push(z);
                    cols[1].push(c + 2.0 * z + NOISE * g());
                }
                Self::Collider => {
                    let (z, w) = (g(), g());
                    cols[0].push(z);
                    cols[1].push(w);
                    cols[2].push(c + z + w + NOISE * g());
                }
                Self::ConfoundedCollider => {
                    let u = g();
                    let (a, b) = (u + g(), u + g());
                    cols[0].push(a);
                    cols[1].push(b);
                    cols[2].push(c + a + b + NOISE * g());
                }
                Self::ConfoundedPair => {
                    let u = g();
                    cols[0].push(u + g());
                    cols[1].push(c + u + NOISE * g());
                }
                Self::LagChain => {
                    let x = g();
                    cols[0].push(x);
                    cols[1].push(c + 2.0 * previous[0] + NOISE * g());
                    previous[0] = x;
                }
                Self::LagConfoundedPair => {
                    let u = g();
                    let x = u + g();
                    cols[0].push(x);
                    cols[1].push(c + 2.0 * previous[0] + u + NOISE * g());
                    previous[0] = x;
                }
                Self::LagConfoundedCollider => {
                    let u = g();
                    let (a, b) = (u + g(), u + g());
                    cols[0].push(a);
                    cols[1].push(b);
                    cols[2].push(c + previous[0] + previous[1] + NOISE * g());
                    previous = [a, b];
                }
                Self::LagMixed => {
                    let (a, b) = (g(), g());
                    cols[0].push(a);
                    cols[1].push(b);
                    cols[2].push(c + previous[0] + b + NOISE * g());
                    previous[0] = a;
                }
            }
        }
        if self.is_series() {
            Rows::Series(series(self.columns(), &cols))
        } else {
            Rows::Table(table(self.columns(), &cols))
        }
    }
}

/// `z -> y`.
fn chain_dag() -> Dag {
    dag(2, &[(0, 1)])
}

/// `z -> y <- w` (columns `z, w, y`): the compelled collider, a class of one DAG.
fn collider_cpdag() -> Cpdag {
    Cpdag::from_dag(&dag(3, &[(0, 2), (1, 2)]))
}

/// `a -> t <- b` with `a <-> b`.
fn confounded_collider_admg() -> Admg {
    admg(3, &[(0, 2), (1, 2)], &[(0, 1)])
}

/// The given structure of an attribution coordinate and the law it is measured on.
fn attribution_given(class: Class) -> (Law, Structure) {
    let lag = || Lag::from_raw(1);
    let now = || Lag::CONTEMPORANEOUS;
    match class {
        Class::Dag => (Law::Chain, Structure::Dag(chain_dag())),
        Class::Cpdag => (Law::Collider, Structure::Cpdag(collider_cpdag())),
        // `z o-> y`: one completion is the chain, the other a confounded pair whose mechanism a
        // hedge leaves unidentified; the identified member publishes the posterior.
        Class::Pag => {
            let mut pag = Pag::with_variables(2);
            pag.insert_marked(marked(d(0), d(1), Endpoint::Circle, Endpoint::Arrow)).unwrap();
            (Law::Chain, Structure::Pag(pag))
        }
        Class::Admg => (Law::ConfoundedCollider, Structure::Admg(confounded_collider_admg())),
        Class::TemporalDag => {
            let mut graph = TemporalDag::empty();
            let parent = ensure_lagged(&mut graph, v(0), lag()).unwrap();
            let child = ensure_lagged(&mut graph, v(1), now()).unwrap();
            graph.insert_directed(parent, child).unwrap();
            (Law::LagChain, Structure::TemporalDag(graph))
        }
        Class::TemporalCpdag => {
            let mut graph = TemporalCpdag::empty();
            let parent = graph.add_lagged(v(0), lag()).unwrap();
            let child = graph.add_lagged(v(1), now()).unwrap();
            graph.insert_directed(parent, child).unwrap();
            (Law::LagChain, Structure::TemporalCpdag(graph))
        }
        Class::TemporalPag => {
            let mut graph = TemporalPag::empty();
            let parent = graph.add_lagged(v(0), lag()).unwrap();
            let child = graph.add_lagged(v(1), now()).unwrap();
            graph.insert_marked(marked(parent, child, Endpoint::Circle, Endpoint::Arrow)).unwrap();
            (Law::LagChain, Structure::TemporalPag(graph))
        }
        // `a_{t−1} -> t_t <- b_{t−1}` with `a <-> b` in every period.
        Class::TemporalAdmg => {
            let mut graph = TemporalAdmg::empty();
            let a = graph.add_lagged(v(0), lag()).unwrap();
            let b = graph.add_lagged(v(1), lag()).unwrap();
            let t = graph.add_lagged(v(2), now()).unwrap();
            graph.insert_directed(a, t).unwrap();
            graph.insert_directed(b, t).unwrap();
            graph.insert_bidirected(a, b).unwrap();
            (Law::LagConfoundedCollider, Structure::TemporalAdmg(graph))
        }
    }
}

/// The one-atom graph posterior of an attribution coordinate and the law it is measured on.
fn attribution_posterior(class: Class) -> (Law, GraphPosterior) {
    let kind = class.atom_kind();
    // Both directed bits of a pair: a bidirected edge.
    let confounded = directed_mask(2, &[(0, 1), (1, 0)]);
    match class {
        Class::Dag => {
            (Law::Chain, posterior(2, &[1.0], vec![directed_mask(2, &[(0, 1)])], kind, None, &[]))
        }
        Class::Cpdag => {
            let atom = adjacency_mask_from_cpdag(&collider_cpdag()).unwrap();
            (Law::Collider, posterior(3, &[1.0], vec![atom], kind, None, &[]))
        }
        Class::Pag => {
            (Law::ConfoundedPair, posterior(2, &[1.0], vec![confounded], kind, Some(0), &[]))
        }
        Class::Admg => (
            Law::ConfoundedCollider,
            posterior(
                3,
                &[1.0],
                vec![adjacency_mask_from_admg(&confounded_collider_admg()).unwrap()],
                kind,
                None,
                &[],
            ),
        ),
        Class::TemporalDag | Class::TemporalCpdag => {
            (Law::LagChain, posterior(2, &[1.0], vec![0], kind, None, &[(0, 1)]))
        }
        // `x_t <-> y_t` and `x_{t−1} -> y_t`.
        Class::TemporalPag => (
            Law::LagConfoundedPair,
            posterior(2, &[1.0], vec![confounded], kind, Some(0), &[(0, 1)]),
        ),
        // `b_t -> t_t` and `a_{t−1} -> t_t`.
        Class::TemporalAdmg => (
            Law::LagMixed,
            posterior(3, &[1.0], vec![directed_mask(3, &[(1, 2)])], kind, None, &[(0, 2)]),
        ),
    }
}

/// Measure one attribution coordinate.
fn attribution(
    test: &'static str,
    family: u64,
    kind: AttrKind,
    class: Class,
    mode: Mode,
    variants: &[Variant],
) {
    let (law, graph) = if variants[0].0 == Posterior {
        let (law, graph) = attribution_posterior(class);
        (law, Graph::Posterior(Box::new(graph)))
    } else {
        let (law, structure) = attribution_given(class);
        (law, Graph::Given(structure))
    };
    let target = v(law.target());
    let (truth, estimator) = match (kind, mode) {
        (AttrKind::Anomaly, Mode::Bayesian) => (ANOMALY_TRUTH, "gcm.fit.bayesian"),
        (AttrKind::Change, Mode::Bayesian) => (COMPARISON - BASELINE, "gcm.attribution.bayesian"),
        (AttrKind::Anomaly, Mode::Frequentist) => (ANOMALY_TRUTH, "gcm.fit"),
        (AttrKind::Change, Mode::Frequentist) => (COMPARISON - BASELINE, "gcm.fit"),
    };
    let cell = Cell {
        test,
        dgp: law.name(),
        interval: match mode {
            // The given temporal DAG uses whole-procedure circular-block bootstrap over the
            // lag-aligned times. The remaining frequentist anomaly routes publish a point.
            Mode::Frequentist
                if matches!(class, Class::TemporalDag) && variants[0].0 != Posterior =>
            {
                "circular_block_se"
            }
            Mode::Frequentist => "none",
            Mode::Bayesian => "posterior_quantile",
        },
        estimator,
        variants: variants.len(),
    };
    let inference = match mode {
        Mode::Frequentist => InferenceMode::Frequentist,
        Mode::Bayesian => {
            InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(attribution_draws()))
        }
    };
    // Anomaly (truth 1, `n >= 500` rows): the mean of the rows' scores, each `E[-log U]` of a
    // standard-normal tail probability, an `Exp(1)` variable (sd 1; serially correlated at most
    // .21 on the lag laws); the fitted mechanism's scale error adds about `.9`: `unit_sd = 2`,
    // tolerance `3 * 2 / sqrt(500) = .27`.
    // Change (truth 2, `n = 2 pop >= 600` rows): the difference of the populations' mean
    // targets, `Var = 2 sigma^2 / pop = 4 sigma^2 / n`, so `2 sigma` on the `sqrt(n)` scale with
    // `sigma^2 = law.target_variance()` (4.49 chain, 2.49 collider, 6.49 confounded collider,
    // 9.49 lag-confounded pair), inflated by 1.2 for the lag laws' serial correlation:
    // `unit_sd = 2.4 sigma`, at most 7.4 and tolerance at most `.91` at n = 600, below 2.
    let unit_sd = match kind {
        AttrKind::Anomaly => 2.0,
        AttrKind::Change => 2.4 * law.target_variance().sqrt(),
    };
    published_scalar(
        cell,
        &Target::labelled("published", truth),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let (rows, query) = match kind {
                AttrKind::Anomaly => (
                    law.rows(grid_rows(N_ANOMALY), |_| CENTER, seed),
                    CausalQuery::AnomalyAttribution(
                        AnomalyAttributionQuery::new([target], 1_000_000).with_reference(
                            AnomalyReference::fixed(CENTER, law.target_variance().sqrt()),
                        ),
                    ),
                ),
                AttrKind::Change => {
                    let pop = grid_rows(N_POPULATION);
                    let query = ChangeAttributionQuery::new(
                        target,
                        PopulationSelector::TimeRange { start: 0, end: pop },
                        PopulationSelector::TimeRange { start: pop, end: 2 * pop },
                    );
                    // These small laws have a short coalition lattice. Refit the exact
                    // Shapley target for the newly added validation assays.
                    let query = if variants[variant].1 == RefuteSuite::None {
                        query
                    } else {
                        query.with_allocation(antecedent_core::AllocationMethod::Shapley {
                            approximation: antecedent_core::ShapleyConfig::exact(),
                        })
                    };
                    (
                        law.rows(2 * pop, |i| if i < pop { BASELINE } else { COMPARISON }, seed),
                        CausalQuery::ChangeAttribution(query),
                    )
                }
            };
            let mut builder = graph
                .attach(rows.builder(), variants[variant].0)
                .query(query)
                .inference(inference.clone());
            if mode == Mode::Frequentist {
                let replicates = if cell.interval == "none" { 0 } else { attribution_replicates() };
                builder = builder.bootstrap_replicates(replicates);
            }
            execute(test, builder, variants[variant], seed)
        },
        |_| (mode == Mode::Bayesian).then_some(0),
        match kind {
            AttrKind::Anomaly => mean_anomaly,
            AttrKind::Change => total_change,
        },
        unit_sd,
    );
}

// ============================================================= counterfactual

/// The outcome's coefficient on `a`: the mean effect of `do(a = 1)` against `do(a = 0)`.
const CF_EFFECT: f64 = 1.5;
/// Rows of a counterfactual design.
const N_COUNTERFACTUAL: usize = 500;
/// Posterior draws of a Bayesian counterfactual.
fn cf_draws() -> usize {
    smoke_budget(400, 40)
}
/// Shared resampled tables behind a frequentist mixture's standard error.
fn cf_replicates() -> u32 {
    u32::try_from(smoke_budget(100, 50)).unwrap()
}

/// Columns `a, z, w, y`: `a, z, w ~ N(0,1)` independent, `y = 0.5 + 1.5a + z + e`. `w` is an
/// independent covariate with no effect on `y`.
fn counterfactual_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: Vec<Vec<f64>> = (0..4).map(|_| Vec::with_capacity(n)).collect();
    for _ in 0..n {
        let (a, z, w) = (g(), g(), g());
        cols[0].push(a);
        cols[1].push(z);
        cols[2].push(w);
        cols[3].push(0.5 + CF_EFFECT * a + z + g());
    }
    table(&["a", "z", "w", "y"], &cols)
}

/// `a -> y <- z`, and with `with_w` also `w -> y` (its coefficient is zero): both are causal
/// structures of [`counterfactual_data`] with the same effect of `a` on `y`.
fn counterfactual_dag(with_w: bool) -> Dag {
    let mut graph = Dag::with_variables(4);
    for &(from, to) in counterfactual_edges(with_w) {
        graph.insert_directed(d(from as u32), d(to as u32)).unwrap();
    }
    graph
}

/// The edges of [`counterfactual_dag`].
fn counterfactual_edges(with_w: bool) -> &'static [(usize, usize)] {
    if with_w { &[(0, 3), (1, 3), (2, 3)] } else { &[(0, 3), (1, 3)] }
}

fn counterfactual_atom(class: Class, with_w: bool) -> u64 {
    match class {
        Class::Dag => directed_mask(4, counterfactual_edges(with_w)),
        Class::Cpdag => {
            adjacency_mask_from_cpdag(&Cpdag::from_dag(&counterfactual_dag(with_w))).unwrap()
        }
        other => panic!("no counterfactual coordinate on {other:?}"),
    }
}

/// Measure one counterfactual coordinate.
fn counterfactual(test: &'static str, family: u64, class: Class, mode: Mode, variants: &[Variant]) {
    let graph = match (variants[0].0, mode) {
        (Posterior, Mode::Bayesian) => Graph::Posterior(Box::new(posterior(
            4,
            &[1.0],
            vec![counterfactual_atom(class, false)],
            class.atom_kind(),
            None,
            &[],
        ))),
        // One atom publishes no frequentist interval: two atoms that identify the same effect.
        (Posterior, Mode::Frequentist) => Graph::Posterior(Box::new(posterior(
            4,
            &[0.6, 0.4],
            vec![counterfactual_atom(class, false), counterfactual_atom(class, true)],
            class.atom_kind(),
            None,
            &[],
        ))),
        (_, _) => Graph::Given(match class {
            Class::Dag => Structure::Dag(counterfactual_dag(false)),
            Class::Cpdag => Structure::Cpdag(Cpdag::from_dag(&counterfactual_dag(false))),
            other => panic!("no counterfactual coordinate on {other:?}"),
        }),
    };
    let cell = Cell {
        test,
        dgp: "counterfactual_data",
        interval: match mode {
            Mode::Frequentist => "bootstrap_se",
            Mode::Bayesian => "posterior_quantile",
        },
        estimator: "gcm.fit",
        variants: variants.len(),
    };
    let query = CausalQuery::Counterfactual(
        CounterfactualQuery::new(v(3), Arc::from([Intervention::set(v(0), Value::f64(1.0))]))
            .with_control_level(0.0),
    );
    // Law (`counterfactual_data`): `y = .5 + 1.5 a + z + e` with `a, z` standard normal (rows
    // 250 to 1000, tolerance at the smallest 250). The mean unit contrast is the coefficient of
    // `a`: residual sd 1 with `z` in the mechanism over `sd(a) = 1`, so 1; a mechanism that
    // leaves `z` in the error has sd `sqrt(2) = 1.41`: `unit_sd = 1.5`, tolerance
    // `3 * 1.5 / sqrt(250) = .285`, against the truth 1.5.
    published_scalar(
        cell,
        &Target::labelled("published", CF_EFFECT),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let data = counterfactual_data(grid_rows(N_COUNTERFACTUAL), seed);
            let builder =
                graph.attach(Study::tabular(data), variants[variant].0).query(query.clone());
            let builder = match mode {
                Mode::Frequentist => builder
                    .inference(InferenceMode::Frequentist)
                    .bootstrap_replicates(cf_replicates()),
                Mode::Bayesian => builder.inference(InferenceMode::Bayesian(
                    BayesianConfig::laplace().n_draws(cf_draws()),
                )),
            };
            execute(test, builder, variants[variant], seed)
        },
        |result| {
            (mode == Mode::Bayesian).then(|| {
                result
                    .posterior
                    .as_ref()
                    .and_then(CausalPosterior::effect_column)
                    .expect("published posterior counterfactual contrast")
            })
        },
        StudyResult::effect,
        1.5,
    );
}

// ================================================================ transport

/// Rows of a frequentist transport design (trial and target drawn together).
const N_TRANSPORT: usize = 1000;
/// Trial rows, and as many target rows, of a Bayesian transport design.
const N_TRANSPORT_EACH: usize = 2000;
/// Posterior draws of the Bayesian bootstrap.
const TRANSPORT_DRAWS: usize = 1000;
/// The constant effect of the random-membership design.
const DIRECT_EFFECT: f64 = 1.5;

/// Columns `a(0), y(1), trial(2), s(3), e(4), x(5)` of every transport design.
const TRANSPORT_COLUMNS: [&str; 6] = ["a", "y", "trial", "s", "e", "x"];

/// Population `x ~ N(0,1)`. With `modified`, trial membership is `S | x ~ Bern(σ(0.5x))` and
/// the outcome `y = 1 + a(1 + x) + x + ε`, so the effect `τ(x) = 1 + x` is modified by the
/// covariate whose law differs between trial and target; otherwise membership is `Bern(1/2)`
/// independent of `x` and `y = 1 + 1.5a + ε`.
fn selection_probability(x: f64, modified: bool) -> f64 {
    if modified { sigmoid(0.5 * x) } else { 0.5 }
}

fn transport_outcome(a: f64, x: f64, noise: f64, modified: bool) -> f64 {
    if modified { 1.0 + a * (1.0 + x) + x + noise } else { 1.0 + DIRECT_EFFECT * a + noise }
}

fn push_transport_row(cols: &mut [Vec<f64>], trial: bool, a: f64, y: f64, s: f64, x: f64) {
    for (col, value) in cols.iter_mut().zip([a, y, f64::from(u8::from(trial)), s, 0.5, x]) {
        col.push(value);
    }
}

/// `n` independent population rows: each joins the trial with its selection probability; a
/// trial row is randomized `a ~ Bern(1/2)` (known, column `e`) and observed; a target row
/// carries no treatment or outcome.
fn transport_iid(n: usize, seed: u64, modified: bool) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: Vec<Vec<f64>> = (0..6).map(|_| Vec::with_capacity(n)).collect();
    for i in 0..n {
        let x = g();
        let s = selection_probability(x, modified);
        let trial = unit_uniform(stream_seed(seed, 2 * i as u64)) < s;
        let a = if trial {
            f64::from(u8::from(unit_uniform(stream_seed(seed, 2 * i as u64 + 1)) < 0.5))
        } else {
            0.0
        };
        let noise = g();
        let y = if trial { transport_outcome(a, x, noise, modified) } else { 0.0 };
        push_transport_row(&mut cols, trial, a, y, s, x);
    }
    table(&TRANSPORT_COLUMNS, &cols)
}

/// One population draw of `x` conditional on membership: rejection from the population law with
/// acceptance probability `s(x)` (trial) or `1 − s(x)` (target).
fn member_x(
    g: &mut impl FnMut() -> f64,
    u: &mut impl FnMut() -> f64,
    trial: bool,
    modified: bool,
) -> f64 {
    loop {
        let x = g();
        let s = selection_probability(x, modified);
        let accept = u();
        if (trial && accept < s) || (!trial && accept >= s) {
            return x;
        }
    }
}

/// `n` trial rows drawn from `x | S = 1` and `n` target rows from `x | S = 0`, interleaved.
///
/// The Bayesian bootstrap conditions on the trial and target sizes, and the trial-to-target
/// weighting divides the selection-odds-weighted trial sum by the target size. With both sizes
/// fixed in the population ratio `P(S = 1) / P(S = 0)` (one: `E[σ(0.5x)] = 1/2` by symmetry),
/// the weighting's expectation is exactly `E[τ(x) | S = 0]` and the only sampling variation is
/// the trial rows' — the uncertainty the posterior propagates. The target rows enter the
/// weighting only through their count.
fn transport_fixed(n: usize, seed: u64, modified: bool) -> TabularData {
    let mut g = gaussian(seed);
    let mut u = uniform(stream_seed(seed, 0x7A5E));
    let mut cols: Vec<Vec<f64>> = (0..6).map(|_| Vec::with_capacity(2 * n)).collect();
    for _ in 0..n {
        let x = member_x(&mut g, &mut u, false, modified);
        push_transport_row(&mut cols, false, 0.0, 0.0, selection_probability(x, modified), x);
        let x = member_x(&mut g, &mut u, true, modified);
        let a = f64::from(u8::from(u() < 0.5));
        let y = transport_outcome(a, x, g(), modified);
        push_transport_row(&mut cols, true, a, y, selection_probability(x, modified), x);
    }
    table(&TRANSPORT_COLUMNS, &cols)
}

/// `E[τ(x) | S = 0] = 1 − 2·E[x σ(0.5x)]` for `x ~ N(0,1)`, by the trapezoid rule on
/// `[−12, 12]`.
fn transport_truth() -> f64 {
    let steps = 240_000;
    let h = 24.0 / f64::from(steps);
    let mut acc = 0.0;
    for k in 0..=steps {
        let x = -12.0 + h * f64::from(k);
        let w = if k == 0 || k == steps { 0.5 } else { 1.0 };
        let phi = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
        acc += w * x * sigmoid(0.5 * x) * phi;
    }
    1.0 - 2.0 * acc * h
}

/// `a -> y <- x` on the six transport columns.
fn transport_dag() -> Dag {
    dag(6, &[(0, 1), (5, 1)])
}

fn transport_admg() -> Admg {
    admg(6, &[(0, 1), (5, 1)], &[])
}

/// `a o-o y`: every completion, and every ADMG sharing its m-separation model, certifies the
/// direct formula when no selection target is declared.
fn transport_pag() -> Pag {
    let mut pag = Pag::with_variables(6);
    pag.insert_circle_circle(d(0), d(1)).unwrap();
    pag
}

/// A lagged edge over the aligned outcome table. A transport treatment occupies its own
/// column. A fixed-network context can have two occurrences of the same outcome.
fn lagged_design_context(class: Class, columns: u32, outcome: u32) -> Structure {
    macro_rules! context {
        ($graph:ty, $variant:ident) => {{
            let mut graph = <$graph>::empty();
            let from = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
            for id in 0..columns {
                if id == 0 && outcome != 0 {
                    continue;
                }
                let node = graph.add_lagged(v(id), Lag::CONTEMPORANEOUS).unwrap();
                if id == outcome {
                    graph.insert_directed(from, node).unwrap();
                }
            }
            Structure::$variant(graph)
        }};
    }
    match class {
        Class::TemporalDag => context!(TemporalDag, TemporalDag),
        Class::TemporalCpdag => context!(TemporalCpdag, TemporalCpdag),
        Class::TemporalPag => context!(TemporalPag, TemporalPag),
        _ => panic!("no lagged design context on {class:?}"),
    }
}

/// Measure one transport coordinate. The Pag coordinates are measured on the random-membership
/// design with no selection target (the direct formula); every other class on the
/// effect-modified design with the covariate `x` as the selection target (an S-admissible
/// standardization over `x`).
fn transport(test: &'static str, family: u64, class: Class, mode: Mode, variants: &[Variant]) {
    let aligned = matches!(class, Class::TemporalDag | Class::TemporalCpdag | Class::TemporalPag);
    let modified = !aligned && class != Class::Pag;
    let selection: Arc<[VariableId]> = if modified { Arc::from([v(5)]) } else { Arc::from([]) };
    let graph = if variants[0].0 == Posterior {
        let kind = class.atom_kind();
        Graph::Posterior(Box::new(match class {
            Class::Dag => {
                posterior(6, &[1.0], vec![directed_mask(6, &[(0, 1), (5, 1)])], kind, None, &[])
            }
            Class::Admg | Class::TemporalAdmg => posterior(
                6,
                &[1.0],
                vec![adjacency_mask_from_admg(&transport_admg()).unwrap()],
                kind,
                None,
                &[],
            ),
            Class::Cpdag => posterior(
                6,
                &[1.0],
                vec![adjacency_mask_from_cpdag(&Cpdag::from_dag(&transport_dag())).unwrap()],
                kind,
                None,
                &[],
            ),
            Class::Pag => {
                let (adjacency, circles) = adjacency_masks_from_pag(&transport_pag()).unwrap();
                posterior(6, &[1.0], vec![adjacency], kind, Some(circles), &[])
            }
            Class::TemporalDag | Class::TemporalCpdag | Class::TemporalPag => {
                posterior(6, &[1.0], vec![0], kind, None, &[(0, 1)])
            }
        }))
    } else {
        Graph::Given(match class {
            Class::Dag => Structure::Dag(transport_dag()),
            Class::Admg => Structure::Admg(transport_admg()),
            Class::TemporalAdmg => Structure::TemporalAdmg(
                TemporalAdmg::from_static_contemporaneous(&transport_admg()).unwrap(),
            ),
            Class::Cpdag => Structure::Cpdag(Cpdag::from_dag(&transport_dag())),
            Class::Pag => Structure::Pag(transport_pag()),
            Class::TemporalDag | Class::TemporalCpdag | Class::TemporalPag => {
                lagged_design_context(class, 6, 1)
            }
        })
    };
    let truth = if modified { transport_truth() } else { DIRECT_EFFECT };
    let (dgp, estimator, interval, inference) = match mode {
        Mode::Frequentist => (
            if modified { "transport_iid_modified" } else { "transport_iid_random_membership" },
            "transport.trial_ipw",
            "analytic_se",
            InferenceMode::Frequentist,
        ),
        Mode::Bayesian => (
            if modified { "transport_fixed_modified" } else { "transport_fixed_random_membership" },
            "transport.trial_bayesian_bootstrap",
            "posterior_quantile",
            InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(TRANSPORT_DRAWS)),
        ),
    };
    let cell = Cell { test, dgp, interval, estimator, variants: variants.len() };
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(1),
        treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    let query = CausalQuery::Transport(TransportQuery::new(response, "trial", "target", [v(0)]));
    // Law (`transport_iid`, `transport_fixed`): the trial arm is `Bern(1/2)`, `y = 1 + a (1 + x)
    // + x + e` (modified) or `1 + 1.5 a + e`, the target-weighted contrast `sum_trial odds * 2 (2a - 1) y / n_target`; the
    // influence function of that contrast has the following `sqrt(n)`-scale sd, found by
    // quadrature (fixed design, `n = 2 * 1000` rows at the smallest point) and by simulating the
    // population law (iid design, 500 rows at the smallest point; the Hajek normalisation is
    // the same to 2%):
    // - random membership (truth 1.5): iid 6.4, fixed 5.7;
    // - modified (truth .772): iid 6.1, fixed 5.9.
    // `unit_sd = 7` in every case. Tolerance at the smallest grid point: iid `3 * 7 / sqrt(500) =
    // .94` (below 1.5; above the modified truth .772: the zero estimator passes there, the
    // contrast is intrinsically that noisy at 500 rows) and fixed `3 * 7 / sqrt(2000) = .47`.
    published_scalar(
        cell,
        &Target::labelled("published", truth),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let data = match mode {
                Mode::Frequentist => transport_iid(grid_n(N_TRANSPORT), seed, modified),
                Mode::Bayesian => transport_fixed(grid_n(N_TRANSPORT_EACH), seed, modified),
            };
            let builder = graph
                .attach(Study::tabular(data), variants[variant].0)
                .query(query.clone())
                .selection_targets(Arc::clone(&selection))
                .transport_trial(TransportTrialSpec {
                    trial: v(2),
                    selection_probability: v(3),
                    treatment_probability: v(4),
                })
                .inference(inference.clone())
                .bootstrap_replicates(0);
            let builder = if aligned {
                builder
                    .sampling_design(DeclaredSamplingDesign::DependentTimeSeries)
                    .score_dependence(antecedent_estimate::ScoreDependence::NeweyWest { lag: 2 })
            } else {
                builder
            };
            execute(test, builder, variants[variant], seed)
        },
        |_| (mode == Mode::Bayesian).then_some(0),
        |result| result.transport().expect("published transported contrast").ipw,
        7.0,
    );
}

// ============================================================== interference

/// Units of a ring design.
const RING_UNITS: usize = 400;
/// Two-unit clusters of a cluster or observed-exposure design.
const CLUSTERS: usize = 200;
/// The direct effect `(own 0, neighbors 0) -> (own 1, neighbors 0)` of the ring designs.
const RING_DIRECT: f64 = 2.0;
/// The ring designs' effect of each treated neighbor.
const RING_NEIGHBOR: f64 = 0.5;
/// The total effect `(0, 0) -> (1, 1)` of a cluster-randomized design.
const CLUSTER_EFFECT: f64 = 3.0;
/// Own and neighbor effects of the observed-exposure design: the `(0, 0) -> (1, 1)` contrast is
/// their sum.
const OWN_EFFECT: f64 = 2.0;
const NEIGHBOR_EFFECT: f64 = 1.5;
/// Posterior draws of a Bayesian interference execution.
const INTERFERENCE_DRAWS: usize = 2_000;
/// Diffuse isotropic prior of the conjugate Gaussian exposure model.
const PRIOR_SCALE: f64 = 50.0;
/// Measured coverage of the Horvitz–Thompson contrast's conservative Young bound: the bound
/// replaces the unobservable joint-exposure covariance by an upper bound, and with an exposure
/// probability of 1/8 dividing every scored outcome its interval is about twenty times the
/// effect wide. Every replicate covers.
const YOUNG_BOUND_MEASURED: [f64; GRID_POINTS] = [1.0; GRID_POINTS];

/// The interference estimator a coordinate measures, each on the design that routes to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Design {
    /// Bernoulli assignment on a ring, fixed potential outcomes: `interference.ht_hajek`.
    HtHajek,
    /// Complete randomization of two-unit clusters: `interference.cluster_neyman`.
    ClusterNeyman,
    /// Supplied known exposure probabilities on two-unit clusters:
    /// `interference.observational_ipw`.
    Observational,
    /// Bernoulli assignment on a ring, Gaussian outcomes: `interference.bayesian_gaussian`.
    BayesianGaussian,
    /// Complete randomization of two-unit clusters under Bayesian inference:
    /// `interference.cluster_bayesian_bootstrap`.
    ClusterBootstrap,
}

fn ring_edges(units: usize) -> Vec<NetworkEdge> {
    let n = units as u64;
    (0..n)
        .flat_map(|i| {
            [NetworkEdge::new((i + 1) % n, i, 1.0), NetworkEdge::new((i + n - 1) % n, i, 1.0)]
        })
        .collect()
}

fn pair_edges(clusters: usize) -> Vec<NetworkEdge> {
    (0..clusters as u64)
        .flat_map(|c| {
            [NetworkEdge::new(2 * c, 2 * c + 1, 1.0), NetworkEdge::new(2 * c + 1, 2 * c, 1.0)]
        })
        .collect()
}

fn treated_neighbors(assignment: &[bool], i: usize) -> f64 {
    let n = assignment.len();
    f64::from(u8::from(assignment[(i + 1) % n]) + u8::from(assignment[(i + n - 1) % n]))
}

/// The unit table: the outcome alone, or with the two covariate columns a graph posterior's
/// atoms are drawn over.
fn unit_table(y: &[f64], covariates: bool) -> TabularData {
    if !covariates {
        return TabularData::from_f64_columns([("y", y)]).unwrap();
    }
    let z: Vec<f64> = (0..y.len()).map(|row| (row % 2) as f64).collect();
    let w: Vec<f64> = (0..y.len()).map(|row| ((row / 2) % 2) as f64).collect();
    TabularData::from_f64_columns([("y", y), ("z", z.as_slice()), ("w", w.as_slice())]).unwrap()
}

/// Exactly `k / 2` of `k` clusters treated, uniformly over the allocations.
fn complete_randomization(k: usize, seed: u64) -> Vec<bool> {
    let mut order: Vec<usize> = (0..k).collect();
    for i in (1..k).rev() {
        let j = ((unit_uniform(stream_seed(seed, i as u64)) * (i + 1) as f64) as usize).min(i);
        order.swap(i, j);
    }
    let mut treated = vec![false; k];
    for &cluster in &order[..k / 2] {
        treated[cluster] = true;
    }
    treated
}

impl Design {
    fn estimator(self) -> &'static str {
        match self {
            Self::HtHajek => "interference.ht_hajek",
            Self::ClusterNeyman => "interference.cluster_neyman",
            Self::Observational => "interference.observational_ipw",
            Self::BayesianGaussian => "interference.bayesian_gaussian",
            Self::ClusterBootstrap => "interference.cluster_bayesian_bootstrap",
        }
    }

    fn dgp(self) -> &'static str {
        match self {
            Self::HtHajek => "ring_fixed_outcomes",
            Self::BayesianGaussian => "ring_gaussian_outcomes",
            Self::ClusterNeyman | Self::ClusterBootstrap => "paired_cluster_randomization",
            Self::Observational => "paired_known_exposure",
        }
    }

    fn bayesian(self) -> bool {
        matches!(self, Self::BayesianGaussian | Self::ClusterBootstrap)
    }

    fn truth(self) -> f64 {
        match self {
            Self::HtHajek | Self::BayesianGaussian => RING_DIRECT,
            Self::ClusterNeyman | Self::ClusterBootstrap => CLUSTER_EFFECT,
            Self::Observational => OWN_EFFECT + NEIGHBOR_EFFECT,
        }
    }

    fn inference(self) -> InferenceMode {
        match self {
            Self::HtHajek | Self::ClusterNeyman | Self::Observational => InferenceMode::Frequentist,
            Self::BayesianGaussian => InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(INTERFERENCE_DRAWS).prior_scale(PRIOR_SCALE),
            ),
            // The cluster bootstrap reads no prior: its prior is the vanishing-concentration
            // Dirichlet process on the cluster law.
            Self::ClusterBootstrap => {
                InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(INTERFERENCE_DRAWS))
            }
        }
    }

    /// One replicate's unit outcomes, query and spec.
    ///
    /// * Ring designs: a ring of units, unit `i` exposed to `i − 1` and `i + 1`; each replicate
    ///   draws a fresh Bernoulli(1/2) assignment. [`Self::HtHajek`] keeps the finite population's
    ///   potential outcomes `y_i(own, k) = α_i + 2·own + 0.5·k` fixed (`α_i` drawn once);
    ///   [`Self::BayesianGaussian`] draws `y_i = 1 + 2·own + 0.5·k + ε_i`, the estimator's own
    ///   Gaussian exposure model. Both contrasts `(0, 0) -> (1, 0)` are 2.
    /// * Cluster designs: two-unit clusters with mutual edges; each replicate draws cluster
    ///   effects `α_c ~ N(0,1)`, unit noise and a complete randomization of half the clusters;
    ///   `y = α_c + 0.5ε + 3·treated`. The total effect `(0, 0) -> (1, 1)` is 3 for every unit.
    /// * Observed exposure: two-unit clusters, each unit's own treatment a fair coin, so the
    ///   exposures `(0, 0)` and `(1, 1)` each have known probability 1/4;
    ///   `y = α_c + 0.5ε + 2·own + 1.5·neighbor`. The contrast `(0, 0) -> (1, 1)` is 3.5.
    fn draw(
        self,
        seed: u64,
        covariates: bool,
    ) -> (TabularData, InterferenceQuery, InterferenceSpec) {
        let contrast = |from: ExposureLevel, to: ExposureLevel| {
            InterferenceFunctional::ExposureContrast { outcome: v(0), from, to }
        };
        let none = ExposureLevel { own: 0.0, neighbors: 0.0 };
        let direct = ExposureLevel { own: 1.0, neighbors: 0.0 };
        let total = ExposureLevel { own: 1.0, neighbors: 1.0 };
        let (y, assignment, edges, query) = match self {
            Self::HtHajek | Self::BayesianGaussian => {
                let units = grid_n(RING_UNITS);
                let assignment: Vec<bool> =
                    (0..units).map(|i| unit_uniform(stream_seed(seed, i as u64)) < 0.5).collect();
                let y: Vec<f64> = if self == Self::HtHajek {
                    let mut g = gaussian(0x1F7E_A1FA);
                    (0..units)
                        .map(|i| {
                            let alpha = 1.0 + 0.5 * (i as f64).sin() + 0.5 * g();
                            alpha
                                + RING_DIRECT * f64::from(u8::from(assignment[i]))
                                + RING_NEIGHBOR * treated_neighbors(&assignment, i)
                        })
                        .collect()
                } else {
                    let mut g = gaussian(stream_seed(seed, 0x9E37_79B9));
                    (0..units)
                        .map(|i| {
                            1.0 + RING_DIRECT * f64::from(u8::from(assignment[i]))
                                + RING_NEIGHBOR * treated_neighbors(&assignment, i)
                                + g()
                        })
                        .collect()
                };
                let query = InterferenceQuery::new(
                    AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
                    ExposureMapping::NeighborCount,
                    contrast(none, direct),
                );
                (y, assignment, ring_edges(units), query)
            }
            Self::ClusterNeyman | Self::ClusterBootstrap => {
                let k = grid_n(CLUSTERS);
                let treated = complete_randomization(k, stream_seed(seed, 0xC1));
                let mut g = gaussian(seed);
                let mut y = Vec::with_capacity(2 * k);
                let mut assignment = Vec::with_capacity(2 * k);
                for &arm in &treated {
                    let alpha = g();
                    for _ in 0..2 {
                        y.push(alpha + 0.5 * g() + CLUSTER_EFFECT * f64::from(u8::from(arm)));
                        assignment.push(arm);
                    }
                }
                let labels: Vec<u32> = (0..2 * k).map(|unit| (unit / 2) as u32).collect();
                let query = InterferenceQuery::new(
                    AssignmentDesign::ClusterRandomization {
                        clusters: Arc::from(labels),
                        treated_clusters: k / 2,
                    },
                    ExposureMapping::NeighborFraction,
                    contrast(none, total),
                );
                (y, assignment, pair_edges(k), query)
            }
            Self::Observational => {
                let k = grid_n(CLUSTERS);
                let units = 2 * k;
                let assignment: Vec<bool> =
                    (0..units).map(|i| unit_uniform(stream_seed(seed, i as u64)) < 0.5).collect();
                let mut g = gaussian(seed);
                let mut y = Vec::with_capacity(units);
                for c in 0..k {
                    let alpha = g();
                    for unit in [2 * c, 2 * c + 1] {
                        y.push(
                            alpha
                                + 0.5 * g()
                                + OWN_EFFECT * f64::from(u8::from(assignment[unit]))
                                + NEIGHBOR_EFFECT * f64::from(u8::from(assignment[unit ^ 1])),
                        );
                    }
                }
                let labels: Vec<u32> = (0..units).map(|unit| (unit / 2) as u32).collect();
                let query = InterferenceQuery::new(
                    AssignmentDesign::ObservedExposure {
                        clusters: Arc::from(labels),
                        propensity_from: Arc::from(vec![0.25; units]),
                        propensity_to: Arc::from(vec![0.25; units]),
                        provenance: ExposurePropensityProvenance::Known,
                        assume_network_exchangeability: true,
                    },
                    ExposureMapping::NeighborCount,
                    contrast(none, total),
                );
                (y, assignment, pair_edges(k), query)
            }
        };
        let units = unit_table(&y, covariates);
        let network = NetworkData::try_new(units.clone(), edges).unwrap();
        (units, query, InterferenceSpec { network, assignment: Arc::from(assignment) })
    }
}

/// Measure one interference coordinate. The exposure contrast is identified by the known
/// assignment mechanism and the exposure mapping, so the structure binds only the unit schema: a
/// given structure is the one-variable graph of its class over the outcome, a graph posterior one
/// atom of its kind over the outcome and two covariates.
fn interference(
    test: &'static str,
    family: u64,
    class: Class,
    design: Design,
    variants: &[Variant],
) {
    let on_posterior = variants[0].0 == Posterior;
    let temporal = matches!(class, Class::TemporalDag | Class::TemporalCpdag | Class::TemporalPag);
    let graph = if on_posterior {
        let lags: &[(usize, usize)] = if temporal { &[(0, 0)] } else { &[] };
        let atom = directed_mask(3, &[(0, 1)]);
        Graph::Posterior(Box::new(posterior(3, &[1.0], vec![atom], class.atom_kind(), None, lags)))
    } else {
        Graph::Given(match class {
            Class::Dag => Structure::Dag(Dag::with_variables(1)),
            Class::Admg => Structure::Admg(Admg::with_variables(1)),
            Class::TemporalAdmg => Structure::TemporalAdmg(
                TemporalAdmg::from_static_contemporaneous(&Admg::with_variables(1)).unwrap(),
            ),
            Class::Cpdag => Structure::Cpdag(Cpdag::with_variables(1)),
            Class::Pag => Structure::Pag(Pag::with_variables(1)),
            Class::TemporalDag | Class::TemporalCpdag | Class::TemporalPag => {
                lagged_design_context(class, 1, 0)
            }
        })
    };
    let student_interval = matches!(design, Design::ClusterNeyman | Design::Observational);
    let cell = Cell {
        test,
        dgp: design.dgp(),
        interval: if student_interval {
            "student_analytic"
        } else if design.bayesian() {
            "posterior_quantile"
        } else {
            "analytic_se"
        },
        estimator: design.estimator(),
        variants: variants.len(),
    };
    let inference = design.inference();
    let run = |rep: u64, variant: usize| {
        let seed = stream_seed(family, rep);
        let (units, query, spec) = design.draw(seed, on_posterior);
        let builder = graph
            .attach(Study::tabular(units), variants[variant].0)
            .query(CausalQuery::Interference(query))
            .interference(spec)
            .inference(inference.clone());
        let ctx = ExecutionContext::for_tests(seed);
        execute_in(test, builder, variants[variant], &ctx)
    };
    if design == Design::BayesianGaussian {
        let target = Target::labelled("published", design.truth()).with_products(
            "interference.exposure_contrast",
            "interference.exposure_contrast.point_accuracy",
        );
        // Law (`ring_gaussian_outcomes`): `y = 1 + 2 own + .5 k + e`, `e ~ N(0, 1)`, `own` fair
        // coin (variance .25), `k` the treated neighbors (variance .5, independent of `own`),
        // `n = grid_n(400) >= 200`. The additive model's own coefficient has `sqrt(n)`-scale sd
        // `1 / sqrt(.25) = 2`; a model saturated in `(own, k)` estimates the contrast from the
        // `k = 0` cells (`n / 8` rows each): `sqrt(1 / .125 + 1 / .125) = 4`; `unit_sd = 4`,
        // tolerance `3 * 4 / sqrt(200) = .85` at the smallest grid point, against the truth 2.
        published_scalar(cell, &target, run, |_| Some(0), StudyResult::effect, 4.0);
        return;
    }
    if student_interval {
        let target = Target::new(design.truth()).with_products(
            "exposure_contrast_pointwise_95_student_interval",
            "exposure_contrast.point_accuracy",
        );
        measure_refusable(
            cell,
            &[target],
            |rep, variant| {
                let (study, result) = run(rep, variant);
                result.interference_inference()?.interval.as_ref()?;
                Some((study, result))
            },
            |result| {
                let interval = result.interference_inference().unwrap().interval.as_ref().unwrap();
                let midpoint = f64::midpoint(interval.lower, interval.upper);
                let half = antecedent_stats::student_t_ppf(
                    f64::midpoint(1.0, GATE_LEVEL),
                    interval.degrees_of_freedom,
                ) * interval.standard_error;
                vec![[
                    Some((interval.lower, interval.upper)),
                    Some((midpoint - half, midpoint + half)),
                ]]
            },
        );
        return;
    }
    let score = |result: &StudyResult| -> Vec<IntervalPair> {
        if design.bayesian() {
            vec![posterior_pair(result, 0)]
        } else {
            vec![scalar_normal_pair(result)]
        }
    };
    let targets = Target::scalar(design.truth());
    if design == Design::HtHajek {
        measure_at(
            cell,
            &targets,
            run,
            score,
            &[[YOUNG_BOUND_MEASURED.map(Some), YOUNG_BOUND_MEASURED.map(Some)]],
        );
    } else {
        measure(cell, &targets, run, score);
    }
}

// ===================================================================== tests

macro_rules! coverage_tests {
    ($(
        $(#[$attr:meta])*
        $name:ident: $family:literal,
        $($runner:ident($($arg:expr),+ $(,)?) [$(($via:ident, $suite:ident)),+ $(,)?]),+;
    )+) => {$(
        $(#[$attr])*
        #[test]
        #[ignore = "measurement: run via assurance/measurement.sh"]
        fn $name() {
            sharing_base(|| {$(
                $runner(
                    stringify!($name),
                    $family,
                    $($arg),+,
                    &[$(($via, RefuteSuite::$suite)),+],
                );
            )+});
        }
    )+};
}

coverage_tests! {
    #[doc = "antecedent-measurement-group 1262 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.dag.bayesian.posterior_quantile.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.bayesian.none.l95.anomaly_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_dag_graph_posterior_bayesian_coverage: 0x4D45_0001,
        attribution(AttrKind::Anomaly, Class::Dag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        attribution(AttrKind::Anomaly, Class::Dag, Mode::Bayesian) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1264 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    anomaly_attribution_pag_given_bayesian_coverage: 0x4D45_0004,
        attribution(AttrKind::Anomaly, Class::Pag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1263 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.bayesian.none.l95.anomaly_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_cpdag_graph_posterior_bayesian_coverage: 0x4D45_0003,
        attribution(AttrKind::Anomaly, Class::Cpdag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        attribution(AttrKind::Anomaly, Class::Cpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1265 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.pag.bayesian.posterior_quantile.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.bayesian.none.l95.anomaly_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_pag_graph_posterior_bayesian_coverage: 0x4D45_0005,
        attribution(AttrKind::Anomaly, Class::Pag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1266 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.admg.bayesian.posterior_quantile.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.bayesian.none.l95.anomaly_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_admg_graph_posterior_bayesian_coverage: 0x4D45_0007,
        attribution(AttrKind::Anomaly, Class::Admg, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        attribution(AttrKind::Anomaly, Class::Admg, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1267 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.frequentist.circular_block_se.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    anomaly_attribution_temporal_dag_given_frequentist_coverage: 0x4D45_0009,
        attribution(AttrKind::Anomaly, Class::TemporalDag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1268 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_dag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.bayesian.none.l95.anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_cpdag_graph_posterior_bayesian_coverage: 0x4D45_000C,
        attribution(AttrKind::Anomaly, Class::TemporalCpdag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        attribution(AttrKind::Anomaly, Class::TemporalDag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Anomaly, Class::TemporalDag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        attribution(AttrKind::Anomaly, Class::TemporalCpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1269 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    anomaly_attribution_temporal_pag_given_bayesian_coverage: 0x4D45_000D,
        attribution(AttrKind::Anomaly, Class::TemporalPag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1270 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_pag.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.bayesian.none.l95.anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_pag_graph_posterior_bayesian_coverage: 0x4D45_000E,
        attribution(AttrKind::Anomaly, Class::TemporalPag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1271 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    anomaly_attribution_temporal_admg_given_bayesian_coverage: 0x4D45_000F,
        attribution(AttrKind::Anomaly, Class::TemporalAdmg, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1272 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference cov.anomaly_attribution.temporal_admg.bayesian.posterior_quantile.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Bayesian/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.bayesian.none.l95.anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_admg_graph_posterior_bayesian_coverage: 0x4D45_0010,
        attribution(AttrKind::Anomaly, Class::TemporalAdmg, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1273 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_dag_graph_posterior_bayesian_coverage: 0x4D45_0012,
        attribution(AttrKind::Change, Class::Dag, Mode::Bayesian) [
            (Posterior, None),
        ],
        attribution(AttrKind::Change, Class::Dag, Mode::Bayesian) [
            (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1274 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_cpdag_graph_posterior_bayesian_coverage: 0x4D45_0014,
        attribution(AttrKind::Change, Class::Cpdag, Mode::Bayesian) [
            (Posterior, None),
        ],
        attribution(AttrKind::Change, Class::Cpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1275 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    change_attribution_pag_given_bayesian_coverage: 0x4D45_0015,
        attribution(AttrKind::Change, Class::Pag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1276 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_pag_graph_posterior_bayesian_coverage: 0x4D45_0016,
        attribution(AttrKind::Change, Class::Pag, Mode::Bayesian) [
            (Posterior, None),
        ];
    #[doc = "antecedent-measurement-group 1277 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_admg_graph_posterior_bayesian_coverage: 0x4D45_0018,
        attribution(AttrKind::Change, Class::Admg, Mode::Bayesian) [
            (Posterior, None),
        ],
        attribution(AttrKind::Change, Class::Admg, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1278 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/none change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/none change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    change_attribution_temporal_dag_given_frequentist_coverage: 0x4D45_001A,
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1279 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_dag_graph_posterior_bayesian_coverage: 0x4D45_001B,
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Bayesian) [
            (Posterior, None),
        ],
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ],
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ],
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Bayesian) [
            (Posterior, None),
        ];
    #[doc = "antecedent-measurement-group 1280 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    change_attribution_temporal_pag_given_bayesian_coverage: 0x4D45_001E,
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1281 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_pag_graph_posterior_bayesian_coverage: 0x4D45_001F,
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Bayesian) [
            (Posterior, None),
        ];
    #[doc = "antecedent-measurement-group 1282 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    change_attribution_temporal_admg_given_bayesian_coverage: 0x4D45_0020,
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Bayesian) [
            (Explicit, None), (Accepted, None),
        ];
    #[doc = "antecedent-measurement-group 1283 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/none change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_admg_graph_posterior_bayesian_coverage: 0x4D45_0021,
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Bayesian) [
            (Posterior, None),
        ];
    #[doc = "antecedent-measurement-group 1284 grid"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/full counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/full counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/full counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/none counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/none counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/none counterfactual.mean_ite cov.counterfactual.cpdag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Bayesian/full counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/full counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/full counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/none counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/none counterfactual.mean_ite cov.counterfactual.dag.bayesian.posterior_quantile.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.bayesian.none.l95.counterfactual_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    counterfactual_cpdag_graph_posterior_bayesian_coverage: 0x4D45_0026,
        counterfactual(Class::Cpdag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        counterfactual(Class::Dag, Mode::Bayesian) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        counterfactual(Class::Dag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        counterfactual(Class::Cpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1285 grid"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/cheap counterfactual.mean_ite cov.counterfactual.cpdag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/full counterfactual.mean_ite cov.counterfactual.cpdag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/none counterfactual.mean_ite cov.counterfactual.cpdag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/graph_posterior/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/cheap#mechanism_refit_bootstrap_interval counterfactual.mean_ite cov.counterfactual.dag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/cheap#mechanism_refit_bootstrap_interval counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/full#mechanism_refit_bootstrap_interval counterfactual.mean_ite cov.counterfactual.dag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/full#mechanism_refit_bootstrap_interval counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/none#mechanism_refit_bootstrap_interval counterfactual.mean_ite cov.counterfactual.dag.frequentist.bootstrap_se.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay construction:Counterfactual/Dag/graph_posterior/Frequentist/none#mechanism_refit_bootstrap_interval counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    counterfactual_cpdag_graph_posterior_frequentist_coverage: 0x4D45_0027,
        counterfactual(Class::Cpdag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        counterfactual(Class::Dag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1286 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_dag_graph_posterior_bayesian_coverage: 0x4D45_002A,
        transport(Class::Dag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        transport(Class::Cpdag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        transport(Class::Admg, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1287 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.admg.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.admg.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.cpdag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.dag.frequentist.analytic_se.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.frequentist.none.l95.transport_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_cpdag_graph_posterior_frequentist_coverage: 0x4D45_002F,
        transport(Class::Cpdag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        transport(Class::Dag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::Dag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        transport(Class::Cpdag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::Admg, Mode::Frequentist) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        transport(Class::Admg, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1288 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    transport_pag_given_bayesian_coverage: 0x4D45_0030,
        transport(Class::Pag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1289 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.pag.bayesian.posterior_quantile.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.bayesian.none.l95.transport_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_pag_graph_posterior_bayesian_coverage: 0x4D45_0032,
        transport(Class::Pag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1290 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.pag.frequentist.analytic_se.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Pag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.pag.frequentist.none.l95.transport_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_pag_graph_posterior_frequentist_coverage: 0x4D45_0033,
        transport(Class::Pag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        transport(Class::Pag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1291 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.admg.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Admg/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.admg.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.cpdag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Cpdag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.cpdag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.dag.bayesian.posterior_quantile.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/Dag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.dag.bayesian.none.l95.transport_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    transport_admg_given_bayesian_coverage: 0x4D45_0034,
        transport(Class::Admg, Mode::Bayesian) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        transport(Class::Dag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::Cpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1292 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
    transport_temporal_admg_given_bayesian_coverage: 0x4D45_0038,
        transport(Class::TemporalAdmg, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1293 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.published"]
    transport_temporal_admg_given_frequentist_coverage: 0x4D45_0039,
        transport(Class::TemporalAdmg, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2337 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_admg.frequentist.analytic_se.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.frequentist.none.l95.transport_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_temporal_admg_graph_posterior_frequentist_coverage: 0x4D450115,
        transport(Class::TemporalAdmg, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1294 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_admg.bayesian.posterior_quantile.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalAdmg/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_admg.bayesian.none.l95.transport_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    transport_temporal_admg_graph_posterior_bayesian_coverage: 0x4D45_003A,
        transport(Class::TemporalAdmg, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1295 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_dag_given_bayesian_gaussian_coverage.v2_validation_none.v2_structure_accepted.published"]
    interference_dag_given_bayesian_gaussian_coverage: 0x4D45_003C,
        interference(Class::Dag, Design::BayesianGaussian) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        interference(Class::Cpdag, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Pag, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Admg, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalAdmg, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2332 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.dag.bayesian.posterior_quantile.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.dag.bayesian.none.l95.interference_dag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    interference_dag_graph_posterior_bayesian_gaussian_coverage: 0x4D450110,
        interference(Class::Dag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2333 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.cpdag.bayesian.posterior_quantile.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.cpdag.bayesian.none.l95.interference_cpdag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    interference_cpdag_graph_posterior_bayesian_gaussian_coverage: 0x4D450111,
        interference(Class::Cpdag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2334 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.pag.bayesian.posterior_quantile.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.pag.bayesian.none.l95.interference_pag_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    interference_pag_graph_posterior_bayesian_gaussian_coverage: 0x4D450112,
        interference(Class::Pag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2335 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.admg.bayesian.posterior_quantile.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.admg.bayesian.none.l95.interference_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    interference_admg_graph_posterior_bayesian_gaussian_coverage: 0x4D450113,
        interference(Class::Admg, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2336 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_admg.bayesian.posterior_quantile.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_admg.bayesian.none.l95.interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
    interference_temporal_admg_graph_posterior_bayesian_gaussian_coverage: 0x4D450114,
        interference(Class::TemporalAdmg, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    interference_pag_graph_posterior_cluster_bayesian_bootstrap_coverage: 0x4D45_0056,
        interference(Class::Pag, Design::ClusterBootstrap) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Dag, Design::ClusterBootstrap) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        interference(Class::Dag, Design::ClusterBootstrap) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Cpdag, Design::ClusterBootstrap) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Cpdag, Design::ClusterBootstrap) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Pag, Design::ClusterBootstrap) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Admg, Design::ClusterBootstrap) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Admg, Design::ClusterBootstrap) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::TemporalAdmg, Design::ClusterBootstrap) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalAdmg, Design::ClusterBootstrap) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1297 grid"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_admg_given_observational_ipw_coverage.v2_validation_none.v2_structure_graph_posterior"]
    interference_admg_given_observational_ipw_coverage: 0x4D45_005E,
        interference(Class::Admg, Design::Observational) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Dag, Design::Observational) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        interference(Class::Dag, Design::Observational) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Cpdag, Design::Observational) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Cpdag, Design::Observational) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Pag, Design::Observational) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Pag, Design::Observational) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Admg, Design::Observational) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::TemporalAdmg, Design::Observational) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalAdmg, Design::Observational) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1298 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Frequentist/cheap ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Frequentist/full ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/accepted/Frequentist/none ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Frequentist/cheap ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Frequentist/full ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/explicit/Frequentist/none ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Frequentist/cheap ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Frequentist/full ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Admg/graph_posterior/Frequentist/none ~ cov.interference_query.admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Frequentist/cheap ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Frequentist/full ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/accepted/Frequentist/none ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Frequentist/cheap ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Frequentist/full ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/explicit/Frequentist/none ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Frequentist/cheap ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Frequentist/full ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Cpdag/graph_posterior/Frequentist/none ~ cov.interference_query.cpdag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Frequentist/cheap ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Frequentist/full ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/accepted/Frequentist/none ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Frequentist/cheap ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/explicit/Frequentist/full ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Frequentist/cheap ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Frequentist/full ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Dag/graph_posterior/Frequentist/none ~ cov.interference_query.dag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Frequentist/cheap ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Frequentist/full ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/accepted/Frequentist/none ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Frequentist/cheap ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Frequentist/full ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/explicit/Frequentist/none ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Frequentist/cheap ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Frequentist/full ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/Pag/graph_posterior/Frequentist/none ~ cov.interference_query.pag.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Frequentist/cheap ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Frequentist/full ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/accepted/Frequentist/none ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Frequentist/cheap ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Frequentist/full ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/explicit/Frequentist/none ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Frequentist/cheap ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Frequentist/full ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalAdmg/graph_posterior/Frequentist/none ~ cov.interference_query.temporal_admg.frequentist.analytic_se.l95.interference_temporal_admg_graph_posterior_ht_hajek_coverage.v2_validation_none.v2_structure_graph_posterior"]
    interference_temporal_admg_graph_posterior_ht_hajek_coverage: 0x4D45_006B,
        interference(Class::TemporalAdmg, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Dag, Design::HtHajek) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        interference(Class::Dag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Cpdag, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Cpdag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Pag, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Pag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Admg, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Admg, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::TemporalAdmg, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1299 grid"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.cpdag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.pag.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay graphless:interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.temporal_admg.frequentist.student_analytic.l95.interference_temporal_admg_graph_posterior_cluster_neyman_coverage.v2_validation_none.v2_structure_graph_posterior"]
    interference_temporal_admg_graph_posterior_cluster_neyman_coverage: 0x4D45_006C,
        interference(Class::TemporalAdmg, Design::ClusterNeyman) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Dag, Design::ClusterNeyman) [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ],
        interference(Class::Dag, Design::ClusterNeyman) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Cpdag, Design::ClusterNeyman) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Cpdag, Design::ClusterNeyman) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Pag, Design::ClusterNeyman) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Pag, Design::ClusterNeyman) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::Admg, Design::ClusterNeyman) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::Admg, Design::ClusterNeyman) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        interference(Class::TemporalAdmg, Design::ClusterNeyman) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];

    #[doc = "antecedent-measurement-group 1857 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Dag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.dag.frequentist.none.l95.anomaly_attribution_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_dag_frequentist_point_accuracy: 0x4D450100,
        attribution(AttrKind::Anomaly, Class::Dag, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::Dag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1858 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Admg/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.admg.frequentist.none.l95.anomaly_attribution_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_admg_frequentist_point_accuracy: 0x4D450101,
        attribution(AttrKind::Anomaly, Class::Admg, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::Admg, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1859 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Cpdag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.cpdag.frequentist.none.l95.anomaly_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_cpdag_frequentist_point_accuracy: 0x4D450102,
        attribution(AttrKind::Anomaly, Class::Cpdag, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::Cpdag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1860 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/Pag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.pag.frequentist.none.l95.anomaly_attribution_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_pag_frequentist_point_accuracy: 0x4D450103,
        attribution(AttrKind::Anomaly, Class::Pag, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::Pag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1861 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalDag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_dag.frequentist.none.l95.anomaly_attribution_temporal_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_dag_frequentist_point_accuracy: 0x4D450104,
        attribution(AttrKind::Anomaly, Class::TemporalDag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1862 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalAdmg/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_admg.frequentist.none.l95.anomaly_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_admg_frequentist_point_accuracy: 0x4D450105,
        attribution(AttrKind::Anomaly, Class::TemporalAdmg, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::TemporalAdmg, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1863 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalCpdag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_cpdag.frequentist.none.l95.anomaly_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_cpdag_frequentist_point_accuracy: 0x4D450106,
        attribution(AttrKind::Anomaly, Class::TemporalCpdag, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::TemporalCpdag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1864 grid"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/accepted/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/explicit/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Frequentist/cheap mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Frequentist/full mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:AnomalyAttribution/TemporalPag/graph_posterior/Frequentist/none mean_anomaly_score.fixed_reference.point_accuracy cov.anomaly_attribution.temporal_pag.frequentist.none.l95.anomaly_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    anomaly_attribution_temporal_pag_frequentist_point_accuracy: 0x4D450107,
        attribution(AttrKind::Anomaly, Class::TemporalPag, Mode::Frequentist) [(Explicit, None), (Explicit, Cheap), (Explicit, Full), (Accepted, None), (Accepted, Cheap), (Accepted, Full)],
        attribution(AttrKind::Anomaly, Class::TemporalPag, Mode::Frequentist) [(Posterior, None), (Posterior, Cheap), (Posterior, Full)];

    #[doc = "antecedent-measurement-group 1865 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_dag_frequentist_point_accuracy: 0x4D450108,
        attribution(AttrKind::Change, Class::Dag, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::Dag, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1866 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_admg_frequentist_point_accuracy: 0x4D450109,
        attribution(AttrKind::Change, Class::Admg, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::Admg, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1867 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_cpdag_frequentist_point_accuracy: 0x4D45010A,
        attribution(AttrKind::Change, Class::Cpdag, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::Cpdag, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1868 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_pag_frequentist_point_accuracy: 0x4D45010B,
        attribution(AttrKind::Change, Class::Pag, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::Pag, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1869 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_dag_frequentist_point_accuracy: 0x4D45010C,
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1870 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_admg_frequentist_point_accuracy: 0x4D45010D,
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1871 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_cpdag_frequentist_point_accuracy: 0x4D45010E,
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Frequentist) [(Posterior, None)];

    #[doc = "antecedent-measurement-group 1872 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Frequentist/none change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_frequentist_point_accuracy.v2_validation_none.v2_structure_graph_posterior.published"]
    change_attribution_temporal_pag_frequentist_point_accuracy: 0x4D45010F,
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Frequentist) [(Explicit, None), (Accepted, None)],
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Frequentist) [(Posterior, None)];
}

/// Constant-coefficient half of the saturation coverage law: own effect 2, neighbor effect 3,
/// interaction 1. A direct contrast at neighbor exposure 1/2 is 2.5, a pure spillover is 3, and
/// the total contrast is 6. Outcome noise stays; the coefficients do not vary by cluster.
#[derive(Clone, Copy)]
struct SaturationContrast {
    label: &'static str,
    from: (f64, f64),
    to: (f64, f64),
    truth: f64,
}

const SATURATION_CONTRASTS: [SaturationContrast; 3] = [
    SaturationContrast { label: "direct", from: (0.0, 0.5), to: (1.0, 0.5), truth: 2.5 },
    SaturationContrast { label: "spillover", from: (0.0, 0.0), to: (0.0, 1.0), truth: 3.0 },
    SaturationContrast { label: "total", from: (0.0, 0.0), to: (1.0, 1.0), truth: 6.0 },
];

fn saturation_splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn saturation_uniform(state: &mut u64) -> f64 {
    (saturation_splitmix(state) >> 11) as f64 / (1_u64 << 53) as f64
}

fn saturation_noise(state: &mut u64) -> f64 {
    (0..12).map(|_| saturation_uniform(state)).sum::<f64>() - 6.0
}

/// One declared exposure contrast through the study route. `None` when the route withholds the
/// Welch interval.
fn saturation_contrast(
    clusters: usize,
    edges: &[NetworkEdge],
    assignment: &[bool],
    realized: &[f64],
    outcomes: &[f64],
    contrast: &SaturationContrast,
    seed: u64,
) -> Option<((f64, f64), Construction, ScopeFacts, &'static str)> {
    let data = TabularData::from_f64_columns([("y", outcomes)]).ok()?;
    let network = NetworkData::try_new(data.clone(), edges.to_vec()).ok()?;
    let cluster_ids = (0..clusters).flat_map(|id| [u32::try_from(id).expect("cluster id"); 3]);
    let query = InterferenceQuery::new(
        AssignmentDesign::TwoStageSaturation {
            clusters: Arc::from(cluster_ids.collect::<Vec<_>>()),
            low_probability: 0.2,
            high_probability: 0.8,
            high_clusters: clusters / 2,
            realized_saturation: Arc::from(realized),
        },
        ExposureMapping::NeighborFraction,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: contrast.from.0, neighbors: contrast.from.1 },
            to: ExposureLevel { own: contrast.to.0, neighbors: contrast.to.1 },
        },
    );
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(RefuteSuite::None)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let inference = result.interference_inference()?;
    assert_eq!(inference.method, "saturation_cluster_neyman_welch");
    let interval = inference.interval.as_ref()?;
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("interference.saturation_exact"));
    let estimate = result.interference()?.contrast.horvitz_thompson;
    let critical = antecedent_stats::student_t_ppf(0.975, interval.degrees_of_freedom);
    let half = critical * interval.standard_error;
    assert!(
        (interval.lower - (estimate - half)).abs() < 1e-6
            && (interval.upper - (estimate + half)).abs() < 1e-6,
        "the published interval is not the Welch interval of the Horvitz–Thompson estimate"
    );
    let contract = prepared.contract_for_result(&result).expect("execution contract");
    let reported = constructions(&contract, &result);
    let (mut construction, scope, validation) =
        reported.into_iter().next().expect("a runtime calibration basis");
    assert_eq!(construction.estimator, "interference.saturation_exact");
    match construction.interval_method.as_str() {
        "none" => {
            construction.interval_method = "student_analytic".into();
            construction.se_kind = "saturation_cluster_neyman_welch".into();
            construction.dependence = "cluster".into();
        }
        "student_analytic" => {
            assert_eq!(construction.dependence, "cluster");
        }
        other => panic!("saturation runtime interval method {other}"),
    }
    Some(((interval.lower, interval.upper), construction, scope, validation))
}

fn saturation_draw(clusters: usize, seed: u64) -> (Vec<bool>, Vec<f64>, Vec<f64>) {
    let mut state = seed;
    let mut permutation = (0..clusters).collect::<Vec<_>>();
    for index in (1..clusters).rev() {
        permutation.swap(index, saturation_splitmix(&mut state) as usize % (index + 1));
    }
    let mut high = vec![false; clusters];
    for &cluster in &permutation[..clusters / 2] {
        high[cluster] = true;
    }
    let rows = clusters * 3;
    let mut assignment = vec![false; rows];
    let mut realized = vec![0.0; rows];
    let mut cluster_noise = vec![0.0; clusters];
    let mut noise = vec![0.0; rows];
    for cluster in 0..clusters {
        cluster_noise[cluster] = 0.5 * saturation_noise(&mut state);
        for within in 0..3 {
            let index = cluster * 3 + within;
            let probability = if high[cluster] { 0.8 } else { 0.2 };
            realized[index] = probability;
            assignment[index] = saturation_uniform(&mut state) < probability;
            noise[index] = 0.25 * saturation_noise(&mut state);
        }
    }
    let outcomes = (0..rows)
        .map(|index| {
            let cluster = index / 3;
            let within = index % 3;
            let first = cluster * 3;
            let left = f64::from(assignment[first + (within + 1) % 3]);
            let right = f64::from(assignment[first + (within + 2) % 3]);
            let neighbor = f64::midpoint(left, right);
            let own = f64::from(assignment[index]);
            5.0 + 2.0 * own
                + 3.0 * neighbor
                + own * neighbor
                + cluster_noise[cluster]
                + noise[index]
        })
        .collect();
    (assignment, realized, outcomes)
}

fn saturation_edges(clusters: usize) -> Vec<NetworkEdge> {
    (0..clusters)
        .flat_map(|cluster| {
            (0..3).flat_map(move |within| {
                let first = cluster * 3;
                [
                    NetworkEdge::new(
                        u64::try_from(first + (within + 1) % 3).expect("row id"),
                        u64::try_from(first + within).expect("row id"),
                        1.0,
                    ),
                    NetworkEdge::new(
                        u64::try_from(first + (within + 2) % 3).expect("row id"),
                        u64::try_from(first + within).expect("row id"),
                        2.0,
                    ),
                ]
            })
        })
        .collect()
}

#[doc = "antecedent-measurement-group 1954 grid"]
#[doc = "antecedent-measurement-assay graphless:interference:two_stage_saturation:saturation_cluster_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.saturation_exposure_contrast_intervals.v2_validation_none.direct"]
#[doc = "antecedent-measurement-assay graphless:interference:two_stage_saturation:saturation_cluster_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.saturation_exposure_contrast_intervals.v2_validation_none.spillover"]
#[doc = "antecedent-measurement-assay graphless:interference:two_stage_saturation:saturation_cluster_neyman_welch:exposure_contrast_pointwise_95_student_interval exposure_contrast_pointwise_95_student_interval cov.interference_query.dag.frequentist.student_analytic.l95.saturation_exposure_contrast_intervals.v2_validation_none.total"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn saturation_exposure_contrast_intervals() {
    let clusters = grid_n(160);
    let edges = saturation_edges(clusters);
    let runs = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x5A70_0001 + rep);
        let (assignment, realized, outcomes) = saturation_draw(clusters, seed);
        SATURATION_CONTRASTS.map(|contrast| {
            saturation_contrast(
                clusters,
                &edges,
                &assignment,
                &realized,
                &outcomes,
                &contrast,
                seed,
            )
        })
    });
    for (index, contrast) in SATURATION_CONTRASTS.iter().enumerate() {
        let structural = 2.0 * (contrast.to.0 - contrast.from.0)
            + 3.0 * (contrast.to.1 - contrast.from.1)
            + (contrast.to.0 * contrast.to.1 - contrast.from.0 * contrast.from.1);
        assert!(
            antecedent_test_support::within(structural, contrast.truth, 0.0),
            "{structural} vs {}",
            contrast.truth
        );
        let mut tally = CoverageTally::for_record(
            RecordKey {
                test: "saturation_exposure_contrast_intervals",
                dgp: "constant_coefficient_two_stage_saturation",
                interval: "student_analytic",
            },
            REPORTED_LEVEL,
        )
        .labelled(contrast.label)
        .for_product("exposure_contrast_pointwise_95_student_interval");
        for run in &runs {
            match &run[index] {
                Some((interval, construction, scope, validation)) => {
                    tally.bind_validation(construction, *scope, validation);
                    tally.record(Some(*interval), contrast.truth);
                }
                None => tally.skip(),
            }
        }
        tally.assert();
    }
}

coverage_tests! {
    #[doc = "antecedent-measurement-group 2659 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.frequentist.none.l95.change_attribution_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_dag_graph_posterior_frequentist_validation_measurement: 0x4D45_0200,
        attribution(AttrKind::Change, Class::Dag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Dag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2660 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.dag.bayesian.posterior_quantile.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Dag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.dag.bayesian.none.l95.change_attribution_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_dag_graph_posterior_bayesian_validation_measurement: 0x4D45_0201,
        attribution(AttrKind::Change, Class::Dag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Dag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2661 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.frequentist.none.l95.change_attribution_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_admg_graph_posterior_frequentist_validation_measurement: 0x4D45_0202,
        attribution(AttrKind::Change, Class::Admg, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Admg, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2662 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.admg.bayesian.posterior_quantile.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Admg/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.admg.bayesian.none.l95.change_attribution_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_admg_graph_posterior_bayesian_validation_measurement: 0x4D45_0203,
        attribution(AttrKind::Change, Class::Admg, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Admg, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2663 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.frequentist.none.l95.change_attribution_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_cpdag_graph_posterior_frequentist_validation_measurement: 0x4D45_0204,
        attribution(AttrKind::Change, Class::Cpdag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Cpdag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2664 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.cpdag.bayesian.posterior_quantile.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Cpdag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.cpdag.bayesian.none.l95.change_attribution_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_cpdag_graph_posterior_bayesian_validation_measurement: 0x4D45_0205,
        attribution(AttrKind::Change, Class::Cpdag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Cpdag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2665 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.frequentist.none.l95.change_attribution_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_pag_graph_posterior_frequentist_validation_measurement: 0x4D45_0206,
        attribution(AttrKind::Change, Class::Pag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Pag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2666 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.pag.bayesian.posterior_quantile.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/Pag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.pag.bayesian.none.l95.change_attribution_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_pag_graph_posterior_bayesian_validation_measurement: 0x4D45_0207,
        attribution(AttrKind::Change, Class::Pag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::Pag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2667 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/cheap change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/full change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/cheap change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/full change_attribution.mechanism_total cov.change_attribution.temporal_dag.frequentist.circular_block_se.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.frequentist.none.l95.change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_dag_graph_posterior_frequentist_validation_measurement: 0x4D45_0208,
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2668 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_dag.bayesian.posterior_quantile.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalDag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_dag.bayesian.none.l95.change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_dag_graph_posterior_bayesian_validation_measurement: 0x4D45_0209,
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalDag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2669 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.frequentist.none.l95.change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_admg_graph_posterior_frequentist_validation_measurement: 0x4D45_020A,
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2670 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_admg.bayesian.posterior_quantile.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalAdmg/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_admg.bayesian.none.l95.change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_admg_graph_posterior_bayesian_validation_measurement: 0x4D45_020B,
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalAdmg, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2671 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.frequentist.none.l95.change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_cpdag_graph_posterior_frequentist_validation_measurement: 0x4D45_020C,
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2672 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_cpdag.bayesian.posterior_quantile.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalCpdag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_cpdag.bayesian.none.l95.change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_cpdag_graph_posterior_bayesian_validation_measurement: 0x4D45_020D,
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalCpdag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2673 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Frequentist/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Frequentist/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.frequentist.none.l95.change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_pag_graph_posterior_frequentist_validation_measurement: 0x4D45_020E,
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Frequentist) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Frequentist) [
            (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2674 grid"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/explicit/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/accepted/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/cheap change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/full change_attribution.mechanism_total cov.change_attribution.temporal_pag.bayesian.posterior_quantile.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:ChangeAttribution/TemporalPag/graph_posterior/Bayesian/full change_attribution.mechanism_total.point_accuracy cov.change_attribution.temporal_pag.bayesian.none.l95.change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    change_attribution_temporal_pag_graph_posterior_bayesian_validation_measurement: 0x4D45_020F,
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Bayesian) [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        attribution(AttrKind::Change, Class::TemporalPag, Mode::Bayesian) [
            (Posterior, Cheap), (Posterior, Full),
        ];

}

coverage_tests! {
    #[doc = "antecedent-measurement-group 2675 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_dag.frequentist.analytic_se.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.frequentist.none.l95.transport_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_dag_graph_posterior_frequentist_measurement: 0x4D45_0220,
        transport(Class::TemporalDag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalDag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2676 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_dag.bayesian.posterior_quantile.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalDag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_dag.bayesian.none.l95.transport_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_dag_graph_posterior_bayesian_measurement: 0x4D45_0221,
        transport(Class::TemporalDag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalDag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2677 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.frequentist.analytic_se.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.frequentist.none.l95.transport_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_cpdag_graph_posterior_frequentist_measurement: 0x4D45_0222,
        transport(Class::TemporalCpdag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalCpdag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2678 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_cpdag.bayesian.posterior_quantile.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalCpdag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_cpdag.bayesian.none.l95.transport_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_cpdag_graph_posterior_bayesian_measurement: 0x4D45_0223,
        transport(Class::TemporalCpdag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalCpdag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2679 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/none transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/full transport.target_mean_contrast cov.transport_query.temporal_pag.frequentist.analytic_se.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Frequentist/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.frequentist.none.l95.transport_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_pag_graph_posterior_frequentist_measurement: 0x4D45_0224,
        transport(Class::TemporalPag, Mode::Frequentist) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalPag, Mode::Frequentist) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2680 grid"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/explicit/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/accepted/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/none transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/none transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/cheap transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/cheap transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/full transport.target_mean_contrast cov.transport_query.temporal_pag.bayesian.posterior_quantile.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:TransportQuery/TemporalPag/graph_posterior/Bayesian/full transport.target_mean_contrast.point_accuracy cov.transport_query.temporal_pag.bayesian.none.l95.transport_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    transport_query_temporal_pag_graph_posterior_bayesian_measurement: 0x4D45_0225,
        transport(Class::TemporalPag, Mode::Bayesian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        transport(Class::TemporalPag, Mode::Bayesian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2681 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Frequentist/none ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Frequentist/cheap ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Frequentist/full ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Frequentist/none ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Frequentist/cheap ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Frequentist/full ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Frequentist/none ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Frequentist/cheap ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Frequentist/full ~ cov.interference_query.temporal_dag.frequentist.analytic_se.l95.interference_query_temporal_dag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior"]
    interference_query_temporal_dag_graph_posterior_frequentist_measurement: 0x4D45_0226,
        interference(Class::TemporalDag, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalDag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2682 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_dag.bayesian.posterior_quantile.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalDag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_dag.bayesian.none.l95.interference_query_temporal_dag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    interference_query_temporal_dag_graph_posterior_bayesian_measurement: 0x4D45_0227,
        interference(Class::TemporalDag, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalDag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2683 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Frequentist/none ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Frequentist/cheap ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Frequentist/full ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Frequentist/none ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Frequentist/cheap ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Frequentist/full ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Frequentist/none ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Frequentist/cheap ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Frequentist/full ~ cov.interference_query.temporal_cpdag.frequentist.analytic_se.l95.interference_query_temporal_cpdag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior"]
    interference_query_temporal_cpdag_graph_posterior_frequentist_measurement: 0x4D45_0228,
        interference(Class::TemporalCpdag, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalCpdag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2684 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_cpdag.bayesian.posterior_quantile.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalCpdag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_cpdag.bayesian.none.l95.interference_query_temporal_cpdag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    interference_query_temporal_cpdag_graph_posterior_bayesian_measurement: 0x4D45_0229,
        interference(Class::TemporalCpdag, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalCpdag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2685 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Frequentist/none ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Frequentist/cheap ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Frequentist/full ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Frequentist/none ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Frequentist/cheap ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Frequentist/full ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Frequentist/none ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Frequentist/cheap ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Frequentist/full ~ cov.interference_query.temporal_pag.frequentist.analytic_se.l95.interference_query_temporal_pag_graph_posterior_frequentist_measurement.v2_validation_full.v2_structure_graph_posterior"]
    interference_query_temporal_pag_graph_posterior_frequentist_measurement: 0x4D45_022A,
        interference(Class::TemporalPag, Design::HtHajek) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalPag, Design::HtHajek) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

    #[doc = "antecedent-measurement-group 2686 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/explicit/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/accepted/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_accepted.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/none interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/none interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_none.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/cheap interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/cheap interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/full interference.exposure_contrast cov.interference_query.temporal_pag.bayesian.posterior_quantile.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    #[doc = "antecedent-measurement-assay matrix:InterferenceQuery/TemporalPag/graph_posterior/Bayesian/full interference.exposure_contrast.point_accuracy cov.interference_query.temporal_pag.bayesian.none.l95.interference_query_temporal_pag_graph_posterior_bayesian_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
    interference_query_temporal_pag_graph_posterior_bayesian_measurement: 0x4D45_022B,
        interference(Class::TemporalPag, Design::BayesianGaussian) [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        interference(Class::TemporalPag, Design::BayesianGaussian) [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];

}
