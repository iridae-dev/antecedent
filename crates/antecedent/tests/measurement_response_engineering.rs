//! Engineering tests of the surface `measurement_response.rs` covers. `measurement_response.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, Intervention, ResponseFunctional,
    ResponseQuery, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{
    Cpdag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TieredBackground, WithinTier,
};
use common::measurement::{gaussian, stream_seed, unit_uniform};
use common::reported::{REPORTED_LEVEL, response_band, response_normal_pair, response_scalar};
// The continuous response law is shared with the Bayesian static suite;
// one owner, so both measurements of it run on the same replicate data.
use common::static_dgp::response_data;

// ---------------------------------------------------------------- emission

/// Fixed facts of one measured coordinate.
///
/// The construction a record describes (query, graph class, inference,
/// estimator, SE kind, dependence, posterior, identification) is never
/// declared here: it is read from the runtime by [`bind`]. What stays is the
/// record's provenance (the DGP and the interval method the tally scores),
/// plus the sample size and the estimator / graph class the tests assert on.
#[allow(
    dead_code,
    reason = "a shape shared with measurement_response.rs, whose tests use the rest"
)]
#[derive(Clone, Copy)]
struct Cell {
    /// Graph class, for assertion messages only.
    graph_class: &'static str,
    /// Estimator the study is pinned to resolve to.
    estimator: &'static str,
    /// Interval method the tally scores, as the runtime reports it.
    interval_method: &'static str,
    /// Bare name of this file's data-generating function.
    dgp: &'static str,
    n: u64,
}

// ---------------------------------------------------------------- helpers

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(name, col)| (*name, *col))).unwrap()
}

const GRID: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];

fn level_query(level: f64) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(1),
        interventions: Arc::from([Intervention::set(v(0), Value::f64(level))]),
    })
}

fn curve_query() -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(1),
        treatment: ContinuousDomain::new(v(0), GridSpec::Values(GRID.to_vec().into())),
    })
}

/// The facade's default Bayesian configuration (Python `Bayesian()`):
/// Laplace backend, 1000 draws, prior scale 10.
fn bayes() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

/// Accepted or explicit structure for the same class graph.
#[derive(Clone)]
enum Structure {
    Cpdag(Cpdag),
    Pag(Pag),
}

#[derive(Clone, Copy)]
struct Run {
    accepted: bool,
    suite: RefuteSuite,
    /// `Some(level)` sets only `ContinuousResponseOptions::confidence_level`.
    level: Option<f64>,
}

const DEFAULT_RUN: Run = Run { accepted: false, suite: RefuteSuite::None, level: None };

/// Build and run the class-aware study, keeping the [`Study`] so the scored
/// replicate can be bound to its coverage record.
fn run_class(
    data: &TabularData,
    graph: &Structure,
    query: ResponseQuery,
    inference: InferenceMode,
    run: Run,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let builder = Study::tabular(data.clone());
    let builder = match (graph, run.accepted) {
        (Structure::Cpdag(g), false) => builder.graph(g.clone()),
        (Structure::Cpdag(g), true) => builder.graph(AcceptedGraph::from(g.clone())),
        (Structure::Pag(g), false) => builder.graph(g.clone()),
        (Structure::Pag(g), true) => builder.graph(AcceptedGraph::from(g.clone())),
    };
    let mut builder =
        builder.query(CausalQuery::Response(query)).inference(inference).refute(run.suite);
    if let Some(level) = run.level {
        builder = builder.response_options(ContinuousResponseOptions {
            confidence_level: level,
            ..ContinuousResponseOptions::default()
        });
    }
    let study = builder.build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

fn mean_z(data: &TabularData) -> f64 {
    let z = data.float64_values(data.schema().id_of("z").unwrap()).unwrap();
    z.iter().sum::<f64>() / z.len() as f64
}

// ====================================================== graph-posterior level

/// Atom weights of the graph posterior below, over
/// [`common::static_dgp::response_data`]: atom A (`t -> y`) and atom B (`z -> y`,
/// `t -> y`, with `z` not a cause of `t`) both identify `E[Y | do(T = 1)]` by the same
/// empty adjustment set, so both estimate `E[Y | T = 1] = 3 + 0.8·0.3 = 3.24`; atom C
/// (`y -> t`) is unidentified. The atoms name one estimand, so the frozen-weight aggregate
/// over the identified atoms is defined and its population value is [`GP_TRUTH`] `= 3.24`.
/// Atoms that adjust differently name different estimands and publish no aggregate.
const GP_WEIGHTS: [f64; 3] = [0.5, 0.3, 0.2];
const GP_TRUTH: f64 = 3.0 + 0.8 * 0.3;

fn graph_posterior() -> GraphPosterior {
    use antecedent_discovery::adjacency_mask::set_edge;
    let direct = set_edge(0, 3, 0, 1, true);
    let same_adjustment = set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    GraphPosterior::from_atoms(
        3,
        GP_WEIGHTS.to_vec(),
        vec![direct, same_adjustment, unidentified],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0 / GP_WEIGHTS.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("measurement_response"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

/// Build and run the graph-posterior study, keeping the [`Study`] so the
/// scored replicate can be bound to its coverage record.
fn run_graph_posterior(
    data: TabularData,
    suite: RefuteSuite,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let study = Study::tabular(data)
        .graph_posterior(graph_posterior())
        .query(CausalQuery::Response(level_query(1.0)))
        .refute(suite)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

// ================================================= Bayesian class responses

/// `z -> t`, `z -> y`, `t -> y`, `w — z` (columns `t, y, z, w`); data from
/// `z ~ N(0,1)`, `w ~ N(0,1)`, `t = 0.8 z + e`, `y = t + z + e`. Both
/// orientations of `w — z` adjust `{z}`, so the two completions return the
/// same posterior. The Bayesian response holds the empirical covariate law
/// fixed, so its target is the sample-covariate level `a + z̄`.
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

fn agreeing_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(4);
    g.insert_directed(d(2), d(0)).unwrap();
    g.insert_directed(d(2), d(1)).unwrap();
    g.insert_directed(d(0), d(1)).unwrap();
    g.insert_undirected(d(3), d(2)).unwrap();
    g
}

/// `r o-> t`, `z o-> t`, `z -> y`, `t -> y` (columns `t, y, z, r`), the PAG
/// of `assurance/verification/conformance/response/class_aware_envelope/pag_identified.json`: `t -> y`
/// is visible in every MAG completion and every completion adjusts `{z}`.
/// Data: `z, r ~ N(0,1)`, `t = 0.5 z + 0.4 r + e`, `y = 1 + 2t + 0.8 z + e`;
/// sample-covariate target `1 + 2a + 0.8 z̄`.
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

#[allow(
    dead_code,
    reason = "a shape shared with measurement_response.rs, whose tests use the rest"
)]
struct ClassCase {
    cell: Cell,
    graph: fn() -> Structure,
    data: fn(usize, u64) -> TabularData,
    /// Sample-covariate level at `a` given `z̄`.
    truth: fn(f64, f64) -> f64,
    family: u64,
}

fn cpdag_case() -> ClassCase {
    ClassCase {
        cell: Cell {
            graph_class: "Cpdag",
            estimator: "response.bayesian",
            interval_method: "posterior_quantile",
            dgp: "cpdag_data",
            n: 500,
        },
        graph: || Structure::Cpdag(agreeing_cpdag()),
        data: cpdag_data,
        truth: |a, z_bar| a + z_bar,
        family: 0x110_0010,
    }
}

fn pag_case() -> ClassCase {
    ClassCase {
        cell: Cell {
            graph_class: "Pag",
            estimator: "response.bayesian",
            interval_method: "posterior_quantile",
            dgp: "pag_data",
            n: 500,
        },
        graph: || Structure::Pag(agreeing_pag()),
        data: pag_data,
        truth: |a, z_bar| 1.0 + 2.0 * a + 0.8 * z_bar,
        family: 0x110_0020,
    }
}

// ================================ Frequentist class graph-posterior responses

// ============================================ CoDetermined joint intervention

/// Same-tier joint law of `numeric_pins::same_tier_joint_dgp` (columns
/// `z, t1, t2, y`; tiers `{z} | {t1, t2} | {y}`, within-tier CoDetermined): a
/// latent drives both treatments but not the outcome,
/// `P(t1 = 1) = σ(−0.2 + 0.9z + 0.7ℓ)`, `P(t2 = 1) = σ(−0.1 + 0.8z + 0.65ℓ)`,
/// `y = 1.2 t1 + 0.8 t2 + 1.5 t1 t2 + 0.55 z + 0.3 e`.
/// `E[Y | do(t1 = 1, t2 = 1)] = 3.5`.
fn codetermined_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut z, mut t1, mut t2, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    for i in 0..n {
        let zi = g();
        let latent = g();
        z[i] = zi;
        let u1 = unit_uniform(stream_seed(seed, 2 * i as u64));
        let u2 = unit_uniform(stream_seed(seed, 2 * i as u64 + 1));
        t1[i] = f64::from(u1 < sigmoid(-0.2 + 0.9 * zi + 0.7 * latent));
        t2[i] = f64::from(u2 < sigmoid(-0.1 + 0.8 * zi + 0.65 * latent));
        y[i] = 1.2 * t1[i] + 0.8 * t2[i] + 1.5 * t1[i] * t2[i] + 0.55 * zi + 0.3 * g();
    }
    table(&[("z", &z), ("t1", &t1), ("t2", &t2), ("y", &y)])
}

/// Build and run the same-tier joint study, keeping the [`Study`] so the
/// scored replicate can be bound to its coverage record.
fn run_codetermined(data: TabularData, seed: u64) -> Option<(Study, StudyResult)> {
    let schema = data.schema().clone();
    let background = TieredBackground::from_named(
        &schema,
        &[vec!["z"], vec!["t1", "t2"], vec!["y"]],
        WithinTier::CoDetermined,
    )
    .unwrap();
    let query = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: schema.id_of("y").unwrap(),
        interventions: Arc::from([
            Intervention::set(schema.id_of("t1").unwrap(), Value::f64(1.0)),
            Intervention::set(schema.id_of("t2").unwrap(), Value::f64(1.0)),
        ]),
    });
    let study = Study::tabular(data)
        .tiered_background(background)
        .unwrap()
        .query(CausalQuery::Response(query))
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

// ------------------------------------------------------------ fast shape pins

/// Every coordinate above publishes the interval its coverage test scores.
#[test]
fn static_response_coordinates_publish_the_scored_interval() {
    let seed = 7;
    let (_, gp) = run_graph_posterior(response_data(300, seed), RefuteSuite::None, seed)
        .expect("graph-posterior run");
    assert!(response_scalar(&gp).is_some_and(|(_, _, level, _)| level == REPORTED_LEVEL));
    // The published interval is the point estimate plus or minus the two-sided normal 0.975
    // quantile (1.959964) times the reported standard error, and the estimate lies within five
    // standard errors of the population value of the frozen-weight aggregate.
    let (lo, hi, _, se) = response_scalar(&gp).expect("graph-posterior scalar band");
    let estimate = f64::midpoint(lo, hi);
    assert!(se > 0.0 && se < 0.5, "graph-posterior se {se}");
    assert!((hi - lo - 2.0 * 1.959_964 * se).abs() < 1e-5, "normal-quantile width {lo} {hi} {se}");
    assert!(
        (estimate - GP_TRUTH).abs() < 5.0 * se,
        "graph-posterior estimate {estimate} vs {GP_TRUTH}"
    );
    let (_, codetermined) =
        run_codetermined(codetermined_data(600, seed), seed).expect("CoDetermined run");
    assert!(response_normal_pair(&codetermined)[0].is_some());
    let (clo, chi, _, cse) = response_scalar(&codetermined).expect("CoDetermined scalar band");
    let cestimate = f64::midpoint(clo, chi);
    assert!((chi - clo - 2.0 * 1.959_964 * cse).abs() < 1e-5, "normal-quantile width");
    assert!((cestimate - 3.5).abs() < 5.0 * cse, "CoDetermined estimate {cestimate} vs 3.5");
    for case in [cpdag_case(), pag_case()] {
        let data = (case.data)(300, seed);
        let (_, result) =
            run_class(&data, &(case.graph)(), level_query(1.0), bayes(), DEFAULT_RUN, seed)
                .expect("class-aware level run");
        assert!(
            response_scalar(&result).is_some_and(|(_, _, level, _)| level == REPORTED_LEVEL),
            "{}: agreeing completions publish the shared posterior interval",
            case.cell.graph_class
        );
        let (lo, hi, _, _) = response_scalar(&result).expect("class-aware scalar band");
        let estimate = f64::midpoint(lo, hi);
        let truth = (case.truth)(1.0, mean_z(&data));
        assert!(
            lo < truth && truth < hi + 0.5 * (hi - lo) && (estimate - truth).abs() < (hi - lo),
            "{}: estimate {estimate} and band ({lo}, {hi}) near the sample-covariate truth {truth}",
            case.cell.graph_class
        );
        let (_, curve) =
            run_class(&data, &(case.graph)(), curve_query(), bayes(), DEFAULT_RUN, seed)
                .expect("class-aware curve run");
        assert!(response_band(&curve).is_some(), "{}: curve band", case.cell.graph_class);
    }
}
