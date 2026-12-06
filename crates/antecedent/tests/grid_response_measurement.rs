//! Repeated-sampling coverage of the cross-fitted response estimators on every graph
//! class, structure route and validation mode they are offered under.
//!
//! Each fixed graph, inference and validation variant is run on every replicate.
//! CoverageTally scores the published 95% interval and the point estimate independently.
//!
//! Every law has a closed-form population truth:
//!
//! * [`point_data`]: `X ~ N(0,1)`, `A = 0.5X + N(0,1)`, `Y = 5 + 2 sin A + X + N(0,1)`, so
//!   `m(a) = 5 + 2 sin a`, `m'(a) = 2 cos a` and `E[m'(A)] = 2 exp(-Var(A)/2)`.
//! * [`gam_data`]: two treatments confounded by `X`, `Y1` quadratic in `A1`, `Y2`
//!   linear; the Jacobian at `(0.5, 0)` is `[[2, -0.5], [0.25, 1.5]]`.
//! * [`class_point_data`] and [`class_gam_data`]: the same response laws on the six
//!   columns `a, z, y, r, v, w` of the class graphs, where `r` is an exogenous cause of
//!   `a`, `z` confounds `a` and the outcomes, `w` causes `z` and a latent cause moves
//!   both `w` and `y`. `a` is independent of that latent cause given `z`, and the
//!   outcome is additive in `a`, so every valid adjustment set returns the same
//!   structural derivative.
//! * The mean-curve laws are linear in the dose (`m(a) = 1 + 2a`, or `m(a) = a` on
//!   [`cpdag_data`]).
//!
//! A graph posterior holds one atom: one identified atom publishes its own sampling
//! interval, whereas a mixture over atoms is a distribution over graphs.
//!
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "test scaffolding compares exact constants and keeps one design table in one body"
)]

mod common;
#[path = "common/grid_cell.rs"]
mod grid_cell;

use std::sync::Arc;

use antecedent::{
    AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, DerivativeScale, DerivativeWeighting, ExecutionContext,
    GridSpec, Lag, ResponseFunctional as F, ResponseQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{
    AdjacencyMask, adjacency_mask_from_admg, adjacency_mask_from_cpdag, adjacency_masks_from_pag,
    set_edge,
};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{
    Admg, Cpdag, Dag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TemporalAdmg,
};
use antecedent_prob::InferenceDiagnostics;
use common::measurement::{
    REPORTED_LEVEL, gaussian, grid_for, grid_n, grid_point, smoke_budget, stream_seed,
};
use common::static_dgp::response_data;
use grid_cell::{
    Cell, PointTolerance, Target, measure_published_response, run_variant, sharing_base,
};

/// Base sample size of the derivative designs.
const N_DERIVATIVE: usize = 1000;
/// Base sample size of the mean-curve designs.
const N_CURVE: usize = 500;
/// The estimator's refusal of a log-outcome scale on data whose posterior does not keep the
/// fitted response positive; a refused replicate is a skipped one.
const POSITIVE_RESPONSE_REFUSAL: &str = "requires a positive fitted response";
/// Fixed bandwidth of the local-polynomial point derivative.
const BANDWIDTH: f64 = 0.35;
/// Evaluation dose of the point derivative, the Jacobian's first treatment and the class
/// Jacobian's only treatment.
const AT: f64 = 0.5;
/// Posterior draws of a Bayesian execution.
const DRAWS: usize = 200;
/// Resamples of the whole-procedure stability check a full validation runs
/// (`stability_replicates`). It is read by validation only, so every sibling carries the
/// same count.
const STABILITY_REPLICATES: u32 = 12;
/// Bootstrap replicates of a derivative study. Only a front-door derivative's Frequentist
/// whole-procedure interval reads them; every other derivative interval here is analytic or
/// posterior.
const DERIVATIVE_BOOTSTRAP_REPLICATES: u32 = 12;
/// Doses of the mean curve.
const CURVE_GRID: [f64; 3] = [-1.0, 0.0, 1.0];

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn ids(xs: &[u32]) -> Arc<[VariableId]> {
    xs.iter().map(|&x| v(x)).collect()
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(name, col)| (*name, *col))).unwrap()
}

// ------------------------------------------------------------------ data laws

/// Structural mean `m(a) = E[Y | do(A = a)] = 5 + 2 sin a` of [`point_data`] and
/// [`class_point_data`] (every other cause of the outcome has mean zero).
fn mu(a: f64) -> f64 {
    5.0 + 2.0 * a.sin()
}

fn mu_prime(a: f64) -> f64 {
    2.0 * a.cos()
}

/// `E[m'(A)] = 2 E[cos A] = 2 exp(-variance / 2)` for `A ~ N(0, variance)`.
fn average_slope(variance: f64) -> f64 {
    2.0 * (-0.5 * variance).exp()
}

/// Columns `a`(0), `x`(1), `y`(2): `X ~ N(0,1)`, `A = 0.5X + N(0,1)`,
/// `Y = 5 + 2 sin A + X + N(0,1)`; `Var(A) = 1.25`.
fn point_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut a, mut x, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        x[i] = g();
        a[i] = 0.5 * x[i] + g();
        y[i] = mu(a[i]) + x[i] + g();
    }
    table(&[("a", &a), ("x", &x), ("y", &y)])
}

const POINT_EDGES: [(usize, usize); 3] = [(1, 0), (1, 2), (0, 2)];
const POINT_TREATMENT_VARIANCE: f64 = 1.25;

/// Columns `a1`(0), `a2`(1), `x`(2), `y1`(3), `y2`(4); `X` confounds both treatments:
/// `A1 = 0.5X + e`, `A2 = 0.3X + e`, `Y1 = 1 + 1.5 A1 + 0.5 A1² − 0.5 A2 + X + e`,
/// `Y2 = 0.25 A1 + 1.5 A2 + 0.5 X + e`.
fn gam_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let x = g();
        let a1 = 0.5 * x + g();
        let a2 = 0.3 * x + g();
        cols[0].push(a1);
        cols[1].push(a2);
        cols[2].push(x);
        cols[3].push(1.0 + 1.5 * a1 + 0.5 * a1 * a1 - 0.5 * a2 + x + g());
        cols[4].push(0.25 * a1 + 1.5 * a2 + 0.5 * x + g());
    }
    table(&[
        ("a1", &cols[0]),
        ("a2", &cols[1]),
        ("x", &cols[2]),
        ("y1", &cols[3]),
        ("y2", &cols[4]),
    ])
}

const GAM_EDGES: [(usize, usize); 8] =
    [(2, 0), (2, 1), (2, 3), (2, 4), (0, 3), (0, 4), (1, 3), (1, 4)];
/// The second treatment's evaluation dose.
const GAM_AT_SECOND: f64 = 0.0;
/// Row-major (outcomes × treatments) Jacobian of [`gam_data`] at `(AT, GAM_AT_SECOND)`:
/// `dY1/dA1 = 1.5 + A1 = 2`.
const GAM_JACOBIAN: [f64; 4] = [2.0, -0.5, 0.25, 1.5];
const GAM_DIRECTION: [f64; 2] = [1.0, 2.0];
/// `GAM_JACOBIAN · GAM_DIRECTION`.
const GAM_DIRECTIONAL: [f64; 2] = [1.0, 3.25];

/// The exogenous and confounding part of the class laws: returns `(z, r, w, latent)` with
/// `latent ~ N(0,1)`, `w = latent + e`, `r ~ N(0,1)`, `z = 0.5 w + e`.
fn class_causes(g: &mut impl FnMut() -> f64) -> (f64, f64, f64, f64) {
    let latent = g();
    let w = latent + g();
    let r = g();
    let z = 0.5 * w + g();
    (z, r, w, latent)
}

/// `Var(A)` of the class laws, `A = 0.5 z + 0.5 r + e` with `Var(z) = 0.25·2 + 1`.
const CLASS_TREATMENT_VARIANCE: f64 = 0.25 * 1.5 + 0.25 + 1.0;

fn class_table(cols: &[Vec<f64>; 6]) -> TabularData {
    table(&[
        ("a", &cols[0]),
        ("z", &cols[1]),
        ("y", &cols[2]),
        ("r", &cols[3]),
        ("v", &cols[4]),
        ("w", &cols[5]),
    ])
}

/// Columns `a, z, y, r, v, w` (indices 0..=5): [`class_causes`], `a = 0.5 z + 0.5 r + e`,
/// `y = 5 + 2 sin a + z + 0.5 latent + e`, `v = 1 + 0.25 a − 0.5 z + e`.
///
/// `a` depends on the latent cause only through `z`, so adjusting for `z` (with or
/// without `r` or `w`) leaves `m(a) = 5 + 2 sin a`.
fn class_point_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let (z, r, w, latent) = class_causes(&mut g);
        let a = 0.5 * z + 0.5 * r + g();
        cols[0].push(a);
        cols[1].push(z);
        cols[2].push(mu(a) + z + 0.5 * latent + g());
        cols[3].push(r);
        cols[4].push(1.0 + 0.25 * a - 0.5 * z + g());
        cols[5].push(w);
    }
    class_table(&cols)
}

/// [`class_point_data`] with a quadratic outcome: `y = 1 + 1.5 a + 0.5 a² + z +
/// 0.5 latent + e`, `v = 0.25 a − 0.5 z + e`; `dy/da = 1.5 + a`, `dv/da = 0.25`.
fn class_gam_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let (z, r, w, latent) = class_causes(&mut g);
        let a = 0.5 * z + 0.5 * r + g();
        cols[0].push(a);
        cols[1].push(z);
        cols[2].push(1.0 + 1.5 * a + 0.5 * a * a + z + 0.5 * latent + g());
        cols[3].push(r);
        cols[4].push(0.25 * a - 0.5 * z + g());
        cols[5].push(w);
    }
    class_table(&cols)
}

/// Jacobian of [`class_gam_data`]'s outcomes `(y, v)` in `a` at [`AT`].
const CLASS_JACOBIAN: [f64; 2] = [1.5 + AT, 0.25];
const CLASS_DIRECTION: f64 = 2.0;

/// `r -> a <- z`, `a -> y`, `z -> y`, `a -> v`, `z -> v` over the class columns: a
/// v-structure at `a`, so every edge is compelled and the class has one completion.
const CLASS_EDGES: [(usize, usize); 6] = [(3, 0), (1, 0), (0, 2), (1, 2), (0, 4), (1, 4)];

fn class_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(6);
    for (from, to) in CLASS_EDGES {
        g.insert_directed(d(from as u32), d(to as u32)).unwrap();
    }
    g
}

/// The class edges as a PAG with no circles: `a -> y` is visible because `r` points into
/// `a` and is not adjacent to `y`.
fn class_pag() -> Pag {
    let mut g = Pag::with_variables(6);
    for (from, to) in CLASS_EDGES {
        g.insert_directed(d(from as u32), d(to as u32)).unwrap();
    }
    g
}

/// The class edges plus `w -> z` and the latent common cause of `w` and `y` (`w <-> y`).
fn class_admg() -> Admg {
    let mut g = Admg::with_variables(6);
    for (from, to) in CLASS_EDGES {
        g.insert_directed(d(from as u32), d(to as u32)).unwrap();
    }
    g.insert_directed(d(5), d(1)).unwrap();
    g.insert_bidirected(d(5), d(2)).unwrap();
    g
}

/// [`class_admg`] as a `TemporalAdmg` over one contemporaneous node per class column
/// (variable order). Each variable appears once, so the graph projects to
/// [`class_admg`] and a tabular execution runs the static response estimators on it.
fn class_temporal_admg() -> TemporalAdmg {
    let mut g = TemporalAdmg::empty();
    let nodes: Vec<DenseNodeId> =
        (0..6).map(|i| g.add_lagged(v(i), Lag::CONTEMPORANEOUS).unwrap()).collect();
    for (from, to) in CLASS_EDGES {
        g.insert_directed(nodes[from], nodes[to]).unwrap();
    }
    g.insert_directed(nodes[5], nodes[1]).unwrap();
    g.insert_bidirected(nodes[5], nodes[2]).unwrap();
    g
}

/// Columns `t, y, z`: `t` and `z` independent standard normals, `y = 1 + 2t + 0.8 z + e`,
/// matching the one-atom posterior `t -> y`; `m(a) = 1 + 2a`.
fn independent_response_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        t[i] = g();
        z[i] = g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z)])
}

/// `z -> t`, `z -> y`, `t -> y` over [`response_data`]'s columns `t, y, z`.
const RESPONSE_EDGES: [(usize, usize); 3] = [(2, 0), (2, 1), (0, 1)];
/// `t -> y` over [`independent_response_data`]'s columns.
const INDEPENDENT_EDGES: [(usize, usize); 1] = [(0, 1)];

/// Columns `t, y, z, w`: `z, w ~ N(0,1)`, `t = 0.8 z + e`, `y = t + z + e`. Both
/// orientations of `w — z` in [`agreeing_cpdag`] adjust `{z}`, so `m(a) = a`.
fn cpdag_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        w[i] = g();
        t[i] = 0.8 * z[i] + g();
        y[i] = t[i] + z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z), ("w", &w)])
}

/// `z -> t`, `z -> y`, `t -> y`, `w — z` over [`cpdag_data`]'s columns.
fn agreeing_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(4);
    g.insert_directed(d(2), d(0)).unwrap();
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(3), d(2)).unwrap();
    g
}

/// Columns `t, y, z, r`: `z, r ~ N(0,1)`, `t = 0.5 z + 0.4 r + e`,
/// `y = 1 + 2t + 0.8 z + e`; every completion of [`agreeing_pag`] adjusts `{z}`, so
/// `m(a) = 1 + 2a`.
fn pag_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        r[i] = g();
        t[i] = 0.5 * z[i] + 0.4 * r[i] + g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z), ("r", &r)])
}

/// `r o-> t`, `z o-> t`, `z -> y`, `t -> y` over [`pag_data`]'s columns: `t -> y` is
/// visible in every MAG completion.
fn agreeing_pag() -> Pag {
    let mut pag = Pag::with_variables(4);
    for (a, b, at_a, at_b) in [
        (3, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 1, Endpoint::Tail, Endpoint::Arrow),
        (0, 1, Endpoint::Tail, Endpoint::Arrow),
    ] {
        pag.insert_marked(MarkedEdge { a: d(a), b: d(b), at_a, at_b, middle: MiddleMark::Empty })
            .unwrap();
    }
    pag
}

// ---------------------------------------------------------------- structures

/// The graph class of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Dag,
    Cpdag,
    Pag,
    Admg,
    TemporalAdmg,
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

/// A law's rows at a sample size and seed.
type Generator = fn(usize, u64) -> TabularData;

/// The structure of a design, as a given graph and as a one-atom graph posterior.
enum Structure {
    Dag {
        nodes: usize,
        edges: &'static [(usize, usize)],
    },
    Cpdag(Cpdag),
    /// A PAG whose marks are all tails and arrowheads: its atom is the directed edges.
    DirectedPag(Pag, &'static [(usize, usize)]),
    /// A PAG with circle marks: its atom carries the mark mask.
    MarkedPag(Pag),
    Admg(Admg),
    /// The latent-confounded class graph as a temporal-class atom (a graph posterior) or,
    /// given, as [`class_temporal_admg`].
    TemporalAdmg(Admg),
}

fn directed_mask(nodes: usize, edges: &[(usize, usize)]) -> AdjacencyMask {
    edges
        .iter()
        .fold(AdjacencyMask::EMPTY, |mask, &(from, to)| set_edge(mask, nodes, from, to, true))
}

impl Structure {
    fn dag(nodes: usize, edges: &[(usize, usize)]) -> Dag {
        let mut graph = Dag::with_variables(nodes as u32);
        for &(from, to) in edges {
            graph.insert_directed(d(from as u32), d(to as u32)).unwrap();
        }
        graph
    }

    fn posterior(&self) -> GraphPosterior {
        let (nodes, atom, kind, marks) = match self {
            Self::Dag { nodes, edges } => (*nodes, directed_mask(*nodes, edges), None, None),
            Self::Cpdag(graph) => (
                graph.node_count(),
                adjacency_mask_from_cpdag(graph).unwrap(),
                Some(GraphPosteriorAtomKind::Cpdag),
                None,
            ),
            Self::DirectedPag(graph, edges) => (
                graph.node_count(),
                directed_mask(graph.node_count(), edges),
                Some(GraphPosteriorAtomKind::Pag),
                None,
            ),
            Self::MarkedPag(graph) => {
                let (adjacency, marks) = adjacency_masks_from_pag(graph).unwrap();
                (graph.node_count(), adjacency, Some(GraphPosteriorAtomKind::Pag), Some(marks))
            }
            Self::Admg(graph) => (
                graph.node_count(),
                adjacency_mask_from_admg(graph).unwrap(),
                Some(GraphPosteriorAtomKind::Admg),
                None,
            ),
            Self::TemporalAdmg(graph) => (
                graph.node_count(),
                adjacency_mask_from_admg(graph).unwrap(),
                Some(GraphPosteriorAtomKind::TemporalAdmg),
                None,
            ),
        };
        let posterior = GraphPosterior::from_atoms(
            nodes,
            vec![1.0],
            vec![atom],
            vec![0.0; nodes * nodes],
            vec![0.0; nodes * nodes],
            SamplingSummary {
                ess: 1.0,
                diagnostics: InferenceDiagnostics::analytic("single_atom_response"),
                rejected_invalid: 0,
            },
        )
        .unwrap();
        let posterior = match kind {
            Some(kind) => posterior.with_atom_kind(kind),
            None => posterior,
        };
        match marks {
            Some(marks) => posterior.with_mark_atoms(vec![marks]).unwrap(),
            None => posterior,
        }
    }

    fn attach(&self, builder: StudyBuilder, via: Via) -> StudyBuilder {
        match (self, via) {
            (_, Posterior) => builder.graph_posterior(self.posterior()),
            (Self::Dag { nodes, edges }, Explicit) => builder.graph(Self::dag(*nodes, edges)),
            (Self::Dag { nodes, edges }, Accepted) => {
                builder.graph(AcceptedGraph::from(Self::dag(*nodes, edges)))
            }
            (Self::Cpdag(graph), Explicit) => builder.graph(graph.clone()),
            (Self::Cpdag(graph), Accepted) => builder.graph(AcceptedGraph::from(graph.clone())),
            (Self::DirectedPag(graph, _) | Self::MarkedPag(graph), Explicit) => {
                builder.graph(graph.clone())
            }
            (Self::DirectedPag(graph, _) | Self::MarkedPag(graph), Accepted) => {
                builder.graph(AcceptedGraph::from(graph.clone()))
            }
            (Self::Admg(graph), Explicit) => builder.graph(graph.clone()),
            (Self::Admg(graph), Accepted) => builder.graph(AcceptedGraph::from(graph.clone())),
            (Self::TemporalAdmg(_), Explicit) => builder.graph(class_temporal_admg()),
            (Self::TemporalAdmg(_), Accepted) => {
                builder.graph(AcceptedGraph::from(class_temporal_admg()))
            }
        }
    }
}

// ------------------------------------------------------------------- designs

/// The inference mode of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Frequentist,
    Bayesian,
}

impl Mode {
    fn inference(self) -> InferenceMode {
        match self {
            Self::Frequentist => InferenceMode::Frequentist,
            Self::Bayesian => {
                InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(smoke_budget(DRAWS, 40)))
            }
        }
    }

    /// `IntervalMethod::as_str()` of the interval the mode reports for these estimators:
    /// the influence-function interval, or the quantiles of the posterior draws.
    fn interval(self) -> &'static str {
        match self {
            Self::Frequentist => "analytic_se",
            Self::Bayesian => "posterior_quantile",
        }
    }
}

/// The query of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Query {
    Point,
    Elasticity,
    /// The outcome-log semi-elasticity `m'(a) / m(a)`.
    SemiElasticity,
    Average,
    Jacobian,
    Directional,
    Curve,
}

/// Everything one coordinate executes and scores.
struct Design {
    /// The generator's name.
    dgp: &'static str,
    data: Generator,
    base_n: usize,
    structure: Structure,
    functional: F,
    bandwidth: Option<f64>,
    estimator: &'static str,
    /// Reported coordinates scored, in `targets` order.
    scored: Vec<usize>,
    targets: Vec<Target>,
}

fn point(outcome: u32, scale: DerivativeScale) -> F {
    F::PointDerivative { outcome: v(outcome), treatment: v(0), at: AT, order: 1, scale }
}

/// The mean-curve design of `class` under a given graph or a graph posterior.
fn curve_design(class: Class, posterior: bool) -> Design {
    let (dgp, data, structure, truth): (_, Generator, _, fn(f64) -> f64) = match (class, posterior)
    {
        (Class::Dag, false) => (
            "response_data",
            response_data,
            Structure::Dag { nodes: 3, edges: &RESPONSE_EDGES },
            |a| 1.0 + 2.0 * a,
        ),
        (Class::Dag, true) => (
            "independent_response_data",
            independent_response_data,
            Structure::Dag { nodes: 3, edges: &INDEPENDENT_EDGES },
            |a| 1.0 + 2.0 * a,
        ),
        (Class::Cpdag, _) => ("cpdag_data", cpdag_data, Structure::Cpdag(agreeing_cpdag()), |a| a),
        (Class::Pag, _) => {
            ("pag_data", pag_data, Structure::MarkedPag(agreeing_pag()), |a| 1.0 + 2.0 * a)
        }
        (Class::Admg | Class::TemporalAdmg, _) => {
            panic!("no mean-curve coordinate is measured here for {class:?}")
        }
    };
    Design {
        dgp,
        data,
        base_n: N_CURVE,
        structure,
        functional: F::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(CURVE_GRID.to_vec().into())),
        },
        bandwidth: None,
        estimator: "response.kennedy_dr",
        scored: (0..CURVE_GRID.len()).collect(),
        targets: CURVE_GRID.iter().map(|&a| Target::labelled(format!("a={a}"), truth(a))).collect(),
    }
}

/// The design of `query` on `class`: the plain-DAG laws for a DAG, the six-column class
/// laws otherwise.
fn design(class: Class, query: Query, posterior: bool) -> Design {
    if query == Query::Curve {
        return curve_design(class, posterior);
    }
    let dag = class == Class::Dag;
    let vector = matches!(query, Query::Jacobian | Query::Directional);
    let (dgp, data): (_, Generator) = match (dag, vector) {
        (true, false) => ("point_data", point_data),
        (true, true) => ("gam_data", gam_data),
        (false, false) => ("class_point_data", class_point_data),
        (false, true) => ("class_gam_data", class_gam_data),
    };
    let structure = match class {
        Class::Dag if vector => Structure::Dag { nodes: 5, edges: &GAM_EDGES },
        Class::Dag => Structure::Dag { nodes: 3, edges: &POINT_EDGES },
        Class::Cpdag => Structure::Cpdag(class_cpdag()),
        Class::Pag => Structure::DirectedPag(class_pag(), &CLASS_EDGES),
        Class::Admg => Structure::Admg(class_admg()),
        Class::TemporalAdmg => Structure::TemporalAdmg(class_admg()),
    };
    // The scalar outcome is column `y` (2) in both scalar laws.
    let treatment_variance = if dag { POINT_TREATMENT_VARIANCE } else { CLASS_TREATMENT_VARIANCE };
    let (functional, bandwidth, estimator, scored, targets) = match query {
        Query::Point => (
            point(2, DerivativeScale::Identity),
            Some(BANDWIDTH),
            "response.kennedy_dr",
            vec![0],
            Target::scalar(mu_prime(AT)),
        ),
        Query::Elasticity => (
            point(2, DerivativeScale::LogLog),
            Some(BANDWIDTH),
            "response.kennedy_dr",
            vec![0],
            Target::scalar(AT * mu_prime(AT) / mu(AT)),
        ),
        Query::SemiElasticity => (
            point(2, DerivativeScale::LogOutcome),
            Some(BANDWIDTH),
            "response.kennedy_dr",
            vec![0],
            Target::scalar(mu_prime(AT) / mu(AT)),
        ),
        Query::Average => (
            F::AverageDerivative {
                outcome: v(2),
                treatment: v(0),
                weighting: DerivativeWeighting::Observed,
            },
            None,
            "response.riesz_ade",
            vec![0],
            Target::scalar(average_slope(treatment_variance)),
        ),
        Query::Jacobian if dag => (
            F::Jacobian {
                outcomes: ids(&[3, 4]),
                treatments: ids(&[0, 1]),
                at: Arc::from([AT, GAM_AT_SECOND]),
                scale: DerivativeScale::Identity,
            },
            None,
            "response.gam_derivative",
            // Three of the four row-major coordinates: both partials of `y1` and the
            // own-treatment partial of `y2`.
            vec![0, 1, 3],
            vec![
                Target::labelled("dy1/da1", GAM_JACOBIAN[0]),
                Target::labelled("dy1/da2", GAM_JACOBIAN[1]),
                Target::labelled("dy2/da2", GAM_JACOBIAN[3]),
            ],
        ),
        Query::Jacobian => (
            F::Jacobian {
                outcomes: ids(&[2, 4]),
                treatments: ids(&[0]),
                at: Arc::from([AT]),
                scale: DerivativeScale::Identity,
            },
            None,
            "response.gam_derivative",
            vec![0, 1],
            vec![
                Target::labelled("dy/da", CLASS_JACOBIAN[0]),
                Target::labelled("dv/da", CLASS_JACOBIAN[1]),
            ],
        ),
        Query::Directional if dag => (
            F::DirectionalDerivative {
                outcomes: ids(&[3, 4]),
                treatments: ids(&[0, 1]),
                at: Arc::from([AT, GAM_AT_SECOND]),
                direction: Arc::from(GAM_DIRECTION),
            },
            None,
            "response.gam_derivative",
            vec![0, 1],
            vec![
                Target::labelled("y1", GAM_DIRECTIONAL[0]),
                Target::labelled("y2", GAM_DIRECTIONAL[1]),
            ],
        ),
        Query::Directional => (
            F::DirectionalDerivative {
                outcomes: ids(&[2, 4]),
                treatments: ids(&[0]),
                at: Arc::from([AT]),
                direction: Arc::from([CLASS_DIRECTION]),
            },
            None,
            "response.gam_derivative",
            vec![0, 1],
            vec![
                Target::labelled("y", CLASS_DIRECTION * CLASS_JACOBIAN[0]),
                Target::labelled("v", CLASS_DIRECTION * CLASS_JACOBIAN[1]),
            ],
        ),
        Query::Curve => unreachable!("handled above"),
    };
    Design {
        dgp,
        data,
        base_n: N_DERIVATIVE,
        structure,
        functional,
        bandwidth,
        estimator,
        scored,
        targets,
    }
}

// ----------------------------------------------------------------- execution

/// Build and run one execution of `design` at interval `level`.
fn execute(
    design: &Design,
    mode: Mode,
    (via, suite): Variant,
    data: &TabularData,
    seed: u64,
    level: f64,
) -> Option<(Study, StudyResult)> {
    // The stability resamples belong to the derivative refuters; the curve refuters
    // take none.
    let replicates = if matches!(design.functional, F::MeanCurve { .. }) {
        0
    } else {
        DERIVATIVE_BOOTSTRAP_REPLICATES
    };
    let study = design
        .structure
        .attach(Study::tabular(data.clone()), via)
        .query(CausalQuery::Response(ResponseQuery::new(design.functional.clone())))
        .response_options(ContinuousResponseOptions {
            bandwidth: design.bandwidth,
            confidence_level: level,
            ..ContinuousResponseOptions::default()
        })
        .inference(mode.inference())
        .refute(suite)
        .bootstrap_replicates(replicates)
        .stability_replicates(STABILITY_REPLICATES)
        .build()
        .unwrap_or_else(|e| panic!("{} {via:?} {suite:?}: {e}", design.dgp));
    match run_variant(&study, &ExecutionContext::for_tests(seed)) {
        Ok(result) => Some((study, result)),
        // The one documented refusal: a log-outcome scale whose posterior puts more mass at
        // a non-positive fitted response than a tail of the interval holds.
        Err(e) if e.to_string().contains(POSITIVE_RESPONSE_REFUSAL) => {
            eprintln!("{} {via:?} {suite:?}: replicate refused: {e}", design.dgp);
            None
        }
        Err(e) => panic!("{} {via:?} {suite:?}: {e}", design.dgp),
    }
}

/// The point-accuracy tolerance of a coordinate: `3 * unit_sd / sqrt(n)` over the design's rows
/// (`n/2` of the base: 500 rows for the derivative laws, 250 for the curve laws), with a relative
/// floor where the estimator's fixed smoothing leaves a bias proportional to the truth.
///
/// `unit_sd` is the large-sample sd of `sqrt(n) * (estimate - truth)`, derived per estimator
/// from the influence function of the cross-fitted (doubly robust) estimator, with a margin
/// of about 30-40% for the nuisance fits.
///
/// * Point derivative (`response.kennedy_dr`, Gaussian local quadratic at `h = .35`,
///   `a = .5`): the pseudo-outcome variance is `sigma^2 E[(p(a) / pi(a | x))^2 | a]` =
///   `1 * 1.10` on [`point_data`] (`A | X ~ N(.5 X, 1)`) and `1.21 * 1.66` on the class laws
///   (`y` residual variance given `z`, `A | z, r ~ N(.5 z + .5 r, 1)`); the slope's variance is
///   `var * .0705 / (n h^3 p(a))` with `p(.5) = .323` (DAG) and `.290` (class), so the sd is
///   `2.4` and `3.4`; `unit_sd = 3.5` and `5.0`. The fixed bandwidth's smoothing bias is
///   `h^2 / 2 * m'''(.5) = -.11` (6% of the truth `2 cos .5 = 1.755`): `relative = .25`.
///   Tolerance at n = 500: `max(.44, .47)` (DAG) and `max(.44, .67)` (class), below 1.755.
/// * Elasticity (truth `.5 * 1.755 / 5.959 = .147`): delta method on `a m' / m`: the slope
///   enters with weight `.5 / 5.959 = .084`: `unit_sd = .4` (DAG), `.6` (class); `relative = .25`.
///   Tolerance at n = 500: `.054` and `.080`, below `.147`.
/// * Semi-elasticity (truth `1.755 / 5.959 = .295`): slope weight `1 / 5.959 = .168` and the
///   level's own error: `unit_sd = .75` (DAG), `1.0` (class); `relative = .25`. Tolerance at
///   n = 500: `.10` and `.134`, below `.295`.
/// * Average derivative (`response.riesz_ade`, root-n): influence function
///   `alpha (y - mu) + m'(A, X) - theta` with `Var(alpha) = 1`: variance
///   `sigma^2 + Var(2 cos A) = 1 + 1.02` (DAG) and `1.21 + 1.29` (class), sd `1.42` and `1.58`;
///   `unit_sd = 2.5`, no bias. Tolerance at n = 500: `.335`, below the truths `1.07` and `.89`.
/// * GAM Jacobian and directional derivative (`response.gam_derivative`): the penalized fit
///   has the sd of the parametric coefficient combination, inflated for the spline: DAG law
///   (`sigma = 1`, `var(a1 | x) = var(a2 | x) = 1`, quadratic in `a1`): `dy1/da1` `1.15`,
///   `dy1/da2` and `dy2/da2` `1`, the directional `(1, 2)` combinations `2.3`; class law
///   (`sigma = 1.1` on `y`, 1 on `v`): `dy/da` `1.26`, `dv/da` `1`, the directional (x2)
///   `2.5` and `2`. `unit_sd = 2` for the DAG Jacobian, `1.6` for the class Jacobian, `3` and
///   `3.2` for the directional ones; the spline's shrinkage is `relative = .15`. Tolerance at
///   n = 500: `.27` (smallest DAG Jacobian truth `.5`), `.21` (class `dv/da = .25`), `.40`
///   (DAG directional, smallest truth 1), `.43` (class directional `dv = .5`).
/// * Mean curve (`response.kennedy_dr`, local quadratic, normal-reference bandwidth
///   `1.06 sd(t) n^(-1/5)`): pointwise variance `var * .282 / (n h p(a))` with `var` the
///   pseudo-outcome variance at `a = +-1`: DAG `1.12`, PAG `1.25`, CPDAG `3.85` (its treatment
///   `t = .8 z + e` has the heavier weights `p(a) / pi(a | z)`); sds `2.2`, `2.2`, `3.7` at
///   n = 1000, so `unit_sd = 2.5`, `2.5`, `4.3`. The curves are linear: no bias. Tolerance at
///   n = 250: `.47` (DAG, PAG; truths -1, 1, 3) and `.82` (CPDAG; truths -1, 0, 1).
fn point_tolerance(class: Class, query: Query) -> PointTolerance {
    let dag = class == Class::Dag;
    let (unit_sd, relative) = match query {
        Query::Point => (if dag { 3.5 } else { 5.0 }, 0.25),
        Query::Elasticity => (if dag { 0.4 } else { 0.6 }, 0.25),
        Query::SemiElasticity => (if dag { 0.75 } else { 1.0 }, 0.25),
        Query::Average => (2.5, 0.0),
        Query::Jacobian => (if dag { 2.0 } else { 1.6 }, 0.15),
        Query::Directional => (if dag { 3.0 } else { 3.2 }, 0.15),
        Query::Curve => (if class == Class::Cpdag { 4.3 } else { 2.5 }, 0.0),
    };
    PointTolerance { unit_sd, relative }
}

/// Measure each fixed variant of a query and structure coordinate.
fn measure_coordinate(
    test: &'static str,
    family: u64,
    class: Class,
    query: Query,
    mode: Mode,
    variants: &[Variant],
) {
    let design = design(class, query, variants[0].0 == Posterior);
    let cell = Cell {
        test,
        dgp: design.dgp,
        interval: mode.interval(),
        estimator: design.estimator,
        variants: variants.len(),
    };
    measure_published_response(
        cell,
        &design.targets,
        |_| design.targets.iter().map(|target| target.truth).collect(),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let base = design.base_n;
            let n = smoke_budget(grid_n(base), grid_for(base).n_at(0, base) + grid_point());
            let data = (design.data)(n, seed);
            execute(&design, mode, variants[variant], &data, seed, REPORTED_LEVEL)
        },
        &design.scored,
        point_tolerance(class, query),
    );
}

macro_rules! coverage_tests {
    ($(
        $(#[$attr:meta])*
        $name:ident: $family:literal,
        $($class:ident, $query:ident, $mode:ident, [$(($via:ident, $suite:ident)),+ $(,)?]),+;
    )+) => {$(
        $(#[$attr])*
        #[test]
        #[ignore = "measurement: run via assurance/measurement.sh"]
        fn $name() {
            sharing_base(|| {$(
                measure_coordinate(
                    stringify!($name),
                    $family,
                    Class::$class,
                    Query::$query,
                    Mode::$mode,
                    &[$(($via, RefuteSuite::$suite)),+],
                );
            )+});
        }
    )+};
}

coverage_tests! {
    #[doc = "antecedent-measurement-group 1001 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    point_derivative_dag_given_frequentist_coverage: 0x52E5_0000,
        Dag, Point, Frequentist, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2460 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.point_derivative.dag.frequentist.analytic_se.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.dag.frequentist.none.l95.point_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_dag_graph_posterior_frequentist_coverage: 0x52E5_0400,
        Dag, Point, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1002 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.point_derivative.dag.bayesian.posterior_quantile.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.dag.bayesian.none.l95.point_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_dag_graph_posterior_bayesian_coverage: 0x52E5_0003,
        Dag, Point, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Point, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1003 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.point_derivative.cpdag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.point_derivative.pag.frequentist.analytic_se.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.frequentist.none.l95.point_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_cpdag_graph_posterior_frequentist_coverage: 0x52E5_0006,
        Cpdag, Point, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Point, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Point, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Point, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1004 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.point_derivative.cpdag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.cpdag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.point_derivative.pag.bayesian.posterior_quantile.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.pag.bayesian.none.l95.point_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_pag_graph_posterior_bayesian_coverage: 0x52E5_000B,
        Pag, Point, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Point, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, Point, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Pag, Point, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1005 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.point_derivative.admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.point_derivative.temporal_admg.frequentist.analytic_se.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.frequentist.none.l95.point_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_temporal_admg_graph_posterior_frequentist_coverage: 0x52E5_0010,
        TemporalAdmg, Point, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Point, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Point, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Point, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1006 grid"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.point_derivative.admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.point_derivative.temporal_admg.bayesian.posterior_quantile.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:PointDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.point_derivative.temporal_admg.bayesian.none.l95.point_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    point_derivative_temporal_admg_graph_posterior_bayesian_coverage: 0x52E5_0011,
        TemporalAdmg, Point, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Point, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Point, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Point, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1007 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Frequentist/full all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Frequentist/full all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.elasticity.dag.frequentist.analytic_se.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.dag.frequentist.none.l95.plain_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_dag_graph_posterior_frequentist_coverage: 0x52E5_0014,
        Dag, Elasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Elasticity, Frequentist, [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1008 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Bayesian/full all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/full all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/none all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.elasticity.dag.bayesian.posterior_quantile.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.dag.bayesian.none.l95.plain_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_dag_graph_posterior_bayesian_coverage: 0x52E5_0015,
        Dag, Elasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Elasticity, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1009 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.elasticity.cpdag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/full all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/full all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/none all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.elasticity.pag.bayesian.posterior_quantile.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.bayesian.none.l95.plain_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_cpdag_graph_posterior_bayesian_coverage: 0x52E5_0019,
        Cpdag, Elasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Elasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Elasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Elasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1010 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.elasticity.cpdag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.cpdag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/full all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/full all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.elasticity.pag.frequentist.analytic_se.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.pag.frequentist.none.l95.plain_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_pag_graph_posterior_frequentist_coverage: 0x52E5_001C,
        Pag, Elasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Elasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, Elasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Pag, Elasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1011 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/full all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/full all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.elasticity.admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.elasticity.temporal_admg.frequentist.analytic_se.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.frequentist.none.l95.plain_elasticity_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_admg_graph_posterior_frequentist_coverage: 0x52E5_0020,
        Admg, Elasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Elasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        TemporalAdmg, Elasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Elasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1012 grid"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/full all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/full all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/none all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.elasticity.admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.elasticity.temporal_admg.bayesian.posterior_quantile.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:Elasticity/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.elasticity.temporal_admg.bayesian.none.l95.plain_elasticity_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    plain_elasticity_admg_graph_posterior_bayesian_coverage: 0x52E5_0021,
        Admg, Elasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Elasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        TemporalAdmg, Elasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Elasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1013 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Frequentist/full all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/full all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/none all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    semi_elasticity_dag_given_frequentist_coverage: 0x52E5_0024,
        Dag, SemiElasticity, Frequentist, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2461 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.semi_elasticity.dag.frequentist.analytic_se.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.frequentist.none.l95.semi_elasticity_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_dag_graph_posterior_frequentist_coverage: 0x52E5_0401,
        Dag, SemiElasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1014 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Bayesian/full all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/full all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.semi_elasticity.dag.bayesian.posterior_quantile.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.dag.bayesian.none.l95.semi_elasticity_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_dag_graph_posterior_bayesian_coverage: 0x52E5_0027,
        Dag, SemiElasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, SemiElasticity, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1015 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.semi_elasticity.cpdag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/full all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/full all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/none all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.semi_elasticity.pag.bayesian.posterior_quantile.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.bayesian.none.l95.semi_elasticity_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_cpdag_graph_posterior_bayesian_coverage: 0x52E5_002B,
        Cpdag, SemiElasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, SemiElasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, SemiElasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, SemiElasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1016 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/full all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/full all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/none all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    semi_elasticity_pag_given_frequentist_coverage: 0x52E5_002C,
        Pag, SemiElasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, SemiElasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2462 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.semi_elasticity.cpdag.frequentist.analytic_se.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.cpdag.frequentist.none.l95.semi_elasticity_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_cpdag_graph_posterior_frequentist_coverage: 0x52E5_0402,
        Cpdag, SemiElasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2463 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.semi_elasticity.pag.frequentist.analytic_se.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.pag.frequentist.none.l95.semi_elasticity_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_pag_graph_posterior_frequentist_coverage: 0x52E5_0403,
        Pag, SemiElasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1017 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/full all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/full all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/none all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.semi_elasticity.admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.frequentist.analytic_se.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.frequentist.none.l95.semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_temporal_admg_graph_posterior_frequentist_coverage: 0x52E5_0034,
        TemporalAdmg, SemiElasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, SemiElasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, SemiElasticity, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, SemiElasticity, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1018 grid"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/full all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/full all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/none all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.semi_elasticity.admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.semi_elasticity.temporal_admg.bayesian.posterior_quantile.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:SemiElasticity/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.semi_elasticity.temporal_admg.bayesian.none.l95.semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    semi_elasticity_temporal_admg_graph_posterior_bayesian_coverage: 0x52E5_0035,
        TemporalAdmg, SemiElasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, SemiElasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, SemiElasticity, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, SemiElasticity, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1019 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.average_derivative.dag.frequentist.analytic_se.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.dag.frequentist.none.l95.average_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_dag_graph_posterior_frequentist_coverage: 0x52E5_0038,
        Dag, Average, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Average, Frequentist, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1020 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.average_derivative.dag.bayesian.posterior_quantile.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.dag.bayesian.none.l95.average_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_dag_graph_posterior_bayesian_coverage: 0x52E5_0039,
        Dag, Average, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Average, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1021 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    average_derivative_cpdag_given_frequentist_coverage: 0x52E5_003A,
        Cpdag, Average, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Average, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2464 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.average_derivative.cpdag.frequentist.analytic_se.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.frequentist.none.l95.average_derivative_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_cpdag_graph_posterior_frequentist_coverage: 0x52E5_0404,
        Cpdag, Average, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2465 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.average_derivative.pag.frequentist.analytic_se.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.frequentist.none.l95.average_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_pag_graph_posterior_frequentist_coverage: 0x52E5_0405,
        Pag, Average, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1022 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.average_derivative.cpdag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.cpdag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.average_derivative.pag.bayesian.posterior_quantile.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.pag.bayesian.none.l95.average_derivative_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_cpdag_graph_posterior_bayesian_coverage: 0x52E5_003D,
        Cpdag, Average, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Average, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Average, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Average, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1023 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.average_derivative.admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.average_derivative.temporal_admg.bayesian.posterior_quantile.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.bayesian.none.l95.average_derivative_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_admg_graph_posterior_bayesian_coverage: 0x52E5_0045,
        Admg, Average, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Average, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        TemporalAdmg, Average, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Average, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1024 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.dag.frequentist.analytic_se.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.frequentist.none.l95.response_jacobian_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy2_da2"]
    response_jacobian_dag_graph_posterior_frequentist_coverage: 0x52E5_004A,
        Dag, Jacobian, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Jacobian, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1025 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy1_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.dag.bayesian.posterior_quantile.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy2_da2"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.dag.bayesian.none.l95.response_jacobian_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy2_da2"]
    response_jacobian_dag_graph_posterior_bayesian_coverage: 0x52E5_004B,
        Dag, Jacobian, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Jacobian, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1026 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    response_jacobian_cpdag_given_frequentist_coverage: 0x52E5_004C,
        Cpdag, Jacobian, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Pag, Jacobian, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2466 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.cpdag.frequentist.analytic_se.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.frequentist.none.l95.response_jacobian_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    response_jacobian_cpdag_graph_posterior_frequentist_coverage: 0x52E5_0406,
        Cpdag, Jacobian, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2467 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.pag.frequentist.analytic_se.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.frequentist.none.l95.response_jacobian_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    response_jacobian_pag_graph_posterior_frequentist_coverage: 0x52E5_0407,
        Pag, Jacobian, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1027 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.cpdag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.cpdag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.pag.bayesian.posterior_quantile.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.pag.bayesian.none.l95.response_jacobian_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    response_jacobian_pag_graph_posterior_bayesian_coverage: 0x52E5_0053,
        Pag, Jacobian, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Jacobian, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, Jacobian, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Pag, Jacobian, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1028 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_jacobian.temporal_admg.frequentist.analytic_se.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.frequentist.none.l95.response_jacobian_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    response_jacobian_temporal_admg_graph_posterior_frequentist_coverage: 0x52E5_0058,
        TemporalAdmg, Jacobian, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Jacobian, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Jacobian, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Jacobian, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1029 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dv_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_jacobian.temporal_admg.bayesian.posterior_quantile.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    #[doc = "antecedent-measurement-assay matrix:ResponseJacobian/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_jacobian.temporal_admg.bayesian.none.l95.response_jacobian_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.dy_da"]
    response_jacobian_temporal_admg_graph_posterior_bayesian_coverage: 0x52E5_0059,
        TemporalAdmg, Jacobian, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Jacobian, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Jacobian, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Jacobian, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1030 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_full.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.dag.frequentist.analytic_se.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.frequentist.none.l95.directional_derivative_dag_graph_posterior_frequentist_coverage.v2_validation_none.y2"]
    directional_derivative_dag_graph_posterior_frequentist_coverage: 0x52E5_005C,
        Dag, Directional, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Directional, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1031 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_full.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y1"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.dag.bayesian.posterior_quantile.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y2"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Dag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.dag.bayesian.none.l95.directional_derivative_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y2"]
    directional_derivative_dag_graph_posterior_bayesian_coverage: 0x52E5_005D,
        Dag, Directional, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Dag, Directional, Bayesian, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1032 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.cpdag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.pag.frequentist.analytic_se.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.frequentist.none.l95.directional_derivative_pag_graph_posterior_frequentist_coverage.v2_validation_none.y"]
    directional_derivative_pag_graph_posterior_frequentist_coverage: 0x52E5_0064,
        Pag, Directional, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Directional, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, Directional, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Pag, Directional, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1033 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.cpdag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Cpdag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.cpdag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.pag.bayesian.posterior_quantile.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Pag/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.pag.bayesian.none.l95.directional_derivative_pag_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    directional_derivative_pag_graph_posterior_bayesian_coverage: 0x52E5_0065,
        Pag, Directional, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Cpdag, Directional, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Cpdag, Directional, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Pag, Directional, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1034 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.directional_derivative.temporal_admg.bayesian.posterior_quantile.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.bayesian.none.l95.directional_derivative_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.y"]
    directional_derivative_temporal_admg_graph_posterior_bayesian_coverage: 0x52E5_006B,
        TemporalAdmg, Directional, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        Admg, Directional, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Directional, Bayesian, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        TemporalAdmg, Directional, Bayesian, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1035 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a__1"]
    response_curve_dag_given_frequentist_coverage: 0x52E5_006C,
        Dag, Curve, Frequentist, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1036 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.dag.frequentist.none.l95.response_curve_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    response_curve_dag_graph_posterior_frequentist_coverage: 0x52E5_006D,
        Dag, Curve, Frequentist, [
            (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1037 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.a__1"]
    response_curve_cpdag_given_frequentist_coverage: 0x52E5_006E,
        Cpdag, Curve, Frequentist, [
            (Accepted, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1038 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.cpdag.frequentist.none.l95.response_curve_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    response_curve_cpdag_graph_posterior_frequentist_coverage: 0x52E5_006F,
        Cpdag, Curve, Frequentist, [
            (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1039 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.a__1"]
    response_curve_pag_given_frequentist_coverage: 0x52E5_0070,
        Pag, Curve, Frequentist, [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 1040 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.pag.frequentist.none.l95.response_curve_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.a__1"]
    response_curve_pag_graph_posterior_frequentist_coverage: 0x52E5_0071,
        Pag, Curve, Frequentist, [
            (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1041 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
    average_derivative_temporal_admg_given_frequentist_coverage: 0x52E5_0078,
        TemporalAdmg, Average, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Average, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2468 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.average_derivative.admg.frequentist.analytic_se.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.admg.frequentist.none.l95.average_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_admg_graph_posterior_frequentist_coverage: 0x52E5_0408,
        Admg, Average, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2469 grid"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.average_derivative.temporal_admg.frequentist.analytic_se.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:AverageDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.average_derivative.temporal_admg.frequentist.none.l95.average_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
    average_derivative_temporal_admg_graph_posterior_frequentist_coverage: 0x52E5_0409,
        TemporalAdmg, Average, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 1042 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_cheap.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_full.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_given_frequentist_coverage.v2_validation_none.y"]
    directional_derivative_temporal_admg_given_frequentist_coverage: 0x52E5_007C,
        TemporalAdmg, Directional, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        Admg, Directional, Frequentist, [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2470 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.admg.frequentist.analytic_se.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/Admg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.admg.frequentist.none.l95.directional_derivative_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    directional_derivative_admg_graph_posterior_frequentist_coverage: 0x52E5_040A,
        Admg, Directional, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    #[doc = "antecedent-measurement-group 2471 grid"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.v"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.directional_derivative.temporal_admg.frequentist.analytic_se.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    #[doc = "antecedent-measurement-assay matrix:DirectionalDerivative/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.directional_derivative.temporal_admg.frequentist.none.l95.directional_derivative_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.y"]
    directional_derivative_temporal_admg_graph_posterior_frequentist_coverage: 0x52E5_040B,
        TemporalAdmg, Directional, Frequentist, [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
}
