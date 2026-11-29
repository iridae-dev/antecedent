//! Repeated-sampling coverage of the static response coordinates that had
//! no coverage evidence: the Frequentist graph-posterior intervention level,
//! the Bayesian class-aware (CPDAG / PAG) intervention level and response
//! curve, and the `CoDetermined` same-tier joint intervention level.
//!
//! Every test scores exactly the interval the study reports by default (no
//! response options, no bootstrap or draw overrides, the facade's default
//! Bayesian configuration) at its published level 0.95, and the same
//! construction at the gate's level 0.90 from the same replicates (see
//! `common::reported`). Every tally is keyed as a coverage record through
//! [`keyed`], this file's one emission point; a record declares only its
//! provenance (test, DGP, interval method) and the construction it describes
//! is read from the runtime, bound off every scored execution.
//!
//! Class-aware Bayesian responses publish a band only when every contributing
//! completion returns the same response (they share the adjustment set, so
//! the per-completion posteriors are one posterior). The DGPs below therefore
//! use classes whose identified completions all adjust the same set; a class
//! with disagreeing completions publishes the unbanded identified set, which
//! has no interval to score.
//!
//! Ignored tests run via `scripts/measure_calibration.sh` (release build).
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
    ResponseIdentification, ResponseQuery, ResponseValue, Value, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_discovery::GraphPosteriorAtomKind;
use antecedent_discovery::adjacency_mask::{adjacency_mask_from_cpdag, adjacency_masks_from_pag};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{
    Cpdag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag, TieredBackground, WithinTier,
};
use common::calibration::{
    CoverageTally, GRID_POINTS, PRECISION_N_SIM, RecordKey, gaussian, grid_n, map_replicates,
    n_sim, stream_seed, unit_uniform,
};
use common::calibration_bind::{bind, bind_all};
use common::reported::{
    GATE_LEVEL, REPORTED_LEVEL, gate, gate_at, n_sim_at_least, record_pair, response_band,
    response_normal_pair, response_posterior_pairs, response_scalar, skip_pair,
};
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

/// This file's single coverage-record emission point: every tally is created
/// here, so re-keying the record is one edit. `test` is the name of the
/// `#[test] fn` that emits the record.
fn keyed(test: &'static str, cell: Cell, level: f64) -> CoverageTally {
    CoverageTally::for_record(
        RecordKey { test, dgp: cell.dgp, interval: cell.interval_method },
        level,
    )
}

/// The reported-level and gate-level tallies of one coordinate. The two
/// records differ by level, so neither needs a label.
fn keyed_pair(test: &'static str, cell: Cell) -> [CoverageTally; 2] {
    [keyed(test, cell, REPORTED_LEVEL), keyed(test, cell, GATE_LEVEL)]
}

/// Label distinguishing the records one band test emits per grid coordinate.
fn band_label(a: f64) -> String {
    format!("a={a}")
}

/// Bind one execution to both levels of a coordinate's tally pair.
fn bind_pair(tallies: &mut [CoverageTally; 2], study: &Study, result: &StudyResult) {
    let [reported, gate_level] = tallies;
    bind_all(&mut [reported, gate_level], study, result);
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

fn scalar_value(result: &StudyResult) -> Option<f64> {
    match &result.response()?.estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(v)) => Some(*v),
        _ => None,
    }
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
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("calibration_response"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

/// A one-atom posterior for the Bayesian response calibration coordinate. The
/// atom is `T -> Y` with isolated `Z`; the DGP randomizes `T` independently of
/// `Z`, so the posterior target at level `a` is exactly `1 + 2a`.
fn single_atom_response_posterior() -> GraphPosterior {
    use antecedent_discovery::adjacency_mask::set_edge;
    let direct = set_edge(0, 3, 0, 1, true);
    GraphPosterior::from_atoms(
        3,
        vec![1.0],
        vec![direct],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("gp_response_bayes"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn graph_posterior_bayesian_response_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        // T and Z are independent, matching the one-atom T -> Y graph.
        t[i] = g();
        z[i] = g();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z)])
}

fn run_graph_posterior_bayesian_response(
    data: TabularData,
    level: Option<f64>,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let mut builder = Study::tabular(data)
        .graph_posterior(single_atom_response_posterior())
        .query(CausalQuery::Response(level_query(1.0)))
        .inference(bayes())
        .refute(RefuteSuite::None);
    if let Some(level) = level {
        builder = builder.response_options(ContinuousResponseOptions {
            confidence_level: level,
            ..ContinuousResponseOptions::default()
        });
    }
    let study = builder.build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

const GP_BAYES_CELL: Cell = Cell {
    graph_class: "Dag",
    estimator: "response.bayesian",
    interval_method: "posterior_quantile",
    dgp: "graph_posterior_bayesian_response_data",
    n: 500,
};

/// Coordinate-specific design for the previously `not_measured` Bayesian
/// `InterventionResponse / Dag / graph_posterior` coordinate. This deliberately
/// uses a single posterior atom: multi-atom Bayesian aggregate intervals are
/// withheld by the runtime, so treating graph dispersion as a sampling band
/// would measure the wrong object.
#[doc = "antecedent-calibration-group 484 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.intervention_response.dag.bayesian.posterior_quantile.l90.intervention_response_dag_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.intervention_response.dag.bayesian.posterior_quantile.l95.intervention_response_dag_graph_posterior_bayesian_nominal_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_dag_graph_posterior_bayesian_nominal_coverage() {
    let mut tallies = keyed_pair(
        "intervention_response_dag_graph_posterior_bayesian_nominal_coverage",
        GP_BAYES_CELL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_BA01, rep);
        let data = graph_posterior_bayesian_response_data(grid_n(GP_BAYES_CELL.n as usize), seed);
        let truth = 3.0; // E[Y | do(T = 1)] under the registered one-atom SCM.
        let reported = run_graph_posterior_bayesian_response(data, None, seed)?;
        let pair = response_posterior_pairs(&reported.1)?.into_iter().next()?;
        if rep == 0 {
            assert_eq!(reported.1.logical_plan.estimator.as_deref(), Some(GP_BAYES_CELL.estimator));
            assert!(pair[0].is_some(), "single identified posterior atom must publish a band");
            assert!(pair[1].is_some(), "gate-level interval must be derivable from retained draws");
        }
        Some((reported, pair, truth))
    });
    for scored in &runs {
        let Some(((reported_study, reported), pair, truth)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, reported_study, reported);
        record_pair(&mut tallies, *pair, *truth);
    }
    gate(&tallies, &[None, None]);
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

const GP_CELL: Cell = Cell {
    graph_class: "Dag",
    estimator: "response.intervention_gcomp",
    interval_method: "analytic_se",
    dgp: "response_data",
    n: 500,
};

/// Joint-IF scalar interval of the frozen-weight graph-posterior aggregate
/// `E[Y | do(T = 1)]` over two identified atoms that share one estimand.
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_dag_graph_posterior_frequentist_nominal_coverage() {
    let mut tallies = keyed_pair(
        "intervention_response_dag_graph_posterior_frequentist_nominal_coverage",
        GP_CELL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0001, rep);
        let data = response_data(grid_n(500), seed);
        let (study, result) = run_graph_posterior(data.clone(), RefuteSuite::None, seed)?;
        let pair = response_normal_pair(&result);
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(GP_CELL.estimator),
                "the default graph-posterior level estimator"
            );
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_ref() == "estimate.response.graph_posterior.joint_if_se"),
                "the multi-atom SE must come from the joint IF combiner"
            );
            // Validation cheap / full share the reported interval.
            for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
                let (_, other) =
                    run_graph_posterior(data.clone(), suite, seed).expect("validated run");
                assert_eq!(response_scalar(&other), response_scalar(&result), "{suite:?}");
            }
        }
        Some((study, result, pair))
    });
    for scored in &runs {
        let Some((study, result, pair)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, study, result);
        record_pair(&mut tallies, *pair, GP_TRUTH);
    }
    gate(&tallies, &[None, None]);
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
/// of `conformance/response/class_aware_envelope/pag_identified.json`: `t -> y`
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

fn single_class_graph_posterior(graph: &Structure) -> GraphPosterior {
    let (atom_kind, adjacency, mark_masks) = match graph {
        Structure::Cpdag(graph) => {
            (GraphPosteriorAtomKind::Cpdag, vec![adjacency_mask_from_cpdag(graph).unwrap()], None)
        }
        Structure::Pag(graph) => {
            let (adjacency, marks) = adjacency_masks_from_pag(graph).unwrap();
            (GraphPosteriorAtomKind::Pag, vec![adjacency], Some(vec![marks]))
        }
    };
    let posterior = GraphPosterior::from_atoms(
        4,
        vec![1.0],
        adjacency,
        vec![0.0; 16],
        vec![0.0; 16],
        SamplingSummary {
            ess: 1.0,
            diagnostics: antecedent_prob::InferenceDiagnostics::analytic("gp_class_response"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(atom_kind);
    if let Some(marks) = mark_masks { posterior.with_mark_atoms(marks).unwrap() } else { posterior }
}

/// Repeated-sampling evidence for a one-atom class-posterior response. The
/// class DGPs have a sample-covariate truth and every completion agrees; this
/// measures within-class Bayesian uncertainty without scoring outer graph
/// dispersion as an interval.
fn graph_posterior_class_level_coverage(case: &ClassCase, mut tallies: [CoverageTally; 2]) {
    let posterior = single_class_graph_posterior(&(case.graph)());
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(case.family ^ 0x4750, rep);
        let data = (case.data)(grid_n(case.cell.n as usize), seed);
        let truth = (case.truth)(1.0, mean_z(&data));
        let study = Study::tabular(data)
            .graph_posterior(posterior.clone())
            .query(CausalQuery::Response(level_query(1.0)))
            .inference(bayes())
            .refute(RefuteSuite::None)
            .build()
            .ok()?;
        let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
        let pair = response_posterior_pairs(&result)?.into_iter().next()?;
        if rep == 0 {
            assert_eq!(result.logical_plan.estimator.as_deref(), Some(case.cell.estimator));
            assert!(pair[0].is_some(), "identified class posterior must publish its interval");
            assert!(pair[1].is_some(), "gate interval must be derivable from retained draws");
            let structural = result.structural_response.as_ref().expect("posterior atom evidence");
            assert_eq!(structural.atoms.len(), 1);
        }
        Some((study, result, pair, truth))
    });
    for scored in &runs {
        let Some((study, result, pair, truth)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, study, result);
        record_pair(&mut tallies, *pair, *truth);
    }
    gate(&tallies, &[None, None]);
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_cpdag_graph_posterior_bayesian_nominal_coverage() {
    let test = "intervention_response_cpdag_graph_posterior_bayesian_nominal_coverage";
    let case = cpdag_case();
    let tallies = keyed_pair(test, case.cell);
    graph_posterior_class_level_coverage(&case, tallies);
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_pag_graph_posterior_bayesian_nominal_coverage() {
    let test = "intervention_response_pag_graph_posterior_bayesian_nominal_coverage";
    let case = pag_case();
    let tallies = keyed_pair(test, case.cell);
    graph_posterior_class_level_coverage(&case, tallies);
}

// ================================ Frequentist class graph-posterior responses

/// Build and run a Frequentist single-atom class graph-posterior response,
/// keeping the [`Study`] so the scored replicate can be bound to its record.
///
/// A single identified class atom routes through
/// `class_posterior_response::execute_class_graph_posterior_response`, whose
/// Frequentist branch scores each atom with the influence-function SE
/// (`evaluate_class_atom_response_frequentist`); with one atom the reported
/// uncertainty is that atom's own uncertainty — a Scalar `analytic_se`
/// interval for an intervention level, a `PointwiseBand` `analytic_se` for a
/// curve. (A multi-atom Frequentist curve withholds the band, so this stays
/// single-atom.)
fn run_freq_class_graph_posterior(
    data: &TabularData,
    posterior: &GraphPosterior,
    query: ResponseQuery,
    level: Option<f64>,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    run_class_graph_posterior(data, posterior, query, InferenceMode::Frequentist, level, seed)
}

/// [`run_freq_class_graph_posterior`] under any inference mode.
fn run_class_graph_posterior(
    data: &TabularData,
    posterior: &GraphPosterior,
    query: ResponseQuery,
    inference: InferenceMode,
    level: Option<f64>,
    seed: u64,
) -> Option<(Study, StudyResult)> {
    let mut builder = Study::tabular(data.clone())
        .graph_posterior(posterior.clone())
        .query(CausalQuery::Response(query))
        .inference(inference)
        .refute(RefuteSuite::None);
    if let Some(level) = level {
        builder = builder.response_options(ContinuousResponseOptions {
            confidence_level: level,
            ..ContinuousResponseOptions::default()
        });
    }
    let study = builder.build().ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

const CPDAG_GP_FREQ_IR_CELL: Cell = Cell {
    graph_class: "Cpdag",
    estimator: "response.intervention_gcomp",
    interval_method: "analytic_se",
    dgp: "cpdag_data",
    n: 500,
};

/// Frequentist single-atom CPDAG graph-posterior `E[Y | do(T = 1)]`.
///
/// Truth is the population marginal, not the sample-covariate level the
/// Bayesian class response targets: the influence-function SE already accounts
/// for standardizing over the sample (see the Ready PAG Frequentist tests).
/// Under `cpdag_data` (`y = t + z + e`, `z ~ N(0,1)`, `t = 0.8 z + e`) the
/// identified CPDAG completion adjusts `{z}`, so
/// `E[Y | do(T = 1)] = 1 + E[z] = 1.0`.
const CPDAG_GP_FREQ_IR_TRUTH: f64 = 1.0;

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_cpdag_graph_posterior_frequentist_nominal_coverage() {
    let test = "intervention_response_cpdag_graph_posterior_frequentist_nominal_coverage";
    let mut tallies = keyed_pair(test, CPDAG_GP_FREQ_IR_CELL);
    let posterior = single_class_graph_posterior(&Structure::Cpdag(agreeing_cpdag()));
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0F51, rep);
        let data = cpdag_data(grid_n(CPDAG_GP_FREQ_IR_CELL.n as usize), seed);
        let (study, result) =
            run_freq_class_graph_posterior(&data, &posterior, level_query(1.0), None, seed)?;
        let pair = response_normal_pair(&result);
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(CPDAG_GP_FREQ_IR_CELL.estimator),
                "the default class graph-posterior intervention estimator"
            );
            assert!(
                response_scalar(&result).is_some(),
                "a single identified class atom publishes its analytic-SE scalar interval"
            );
            assert!(pair[0].is_some() && pair[1].is_some(), "both levels derive from the SE");
            let structural = result.structural_response.as_ref().expect("posterior atom evidence");
            assert_eq!(structural.atoms.len(), 1, "the graph posterior is single-atom");
        }
        Some((study, result, pair))
    });
    for scored in &runs {
        let Some((study, result, pair)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, study, result);
        record_pair(&mut tallies, *pair, CPDAG_GP_FREQ_IR_TRUTH);
    }
    gate(&tallies, &[None, None]);
}

const CPDAG_GP_FREQ_CURVE_CELL: Cell = Cell {
    graph_class: "Cpdag",
    estimator: "response.kennedy_dr",
    interval_method: "analytic_se",
    dgp: "cpdag_data",
    n: 500,
};

/// Per grid point `a`, the population dose-response of `cpdag_data`
/// (`y = t + z + e`, `z ~ N(0,1)`): the identified completion adjusts `{z}`,
/// so `E[Y | do(T = a)] = a + E[z] = a`. Frequentist truth is the population
/// marginal (the IF SE standardizes over the sample).
fn cpdag_gp_freq_curve_truth(a: f64) -> f64 {
    a
}

/// Frequentist single-atom CPDAG graph-posterior pointwise band of `m(a)` on
/// [`GRID`]. The band's five coordinates move together, so this measures at
/// [`PRECISION_N_SIM`] replicates. The reported 0.95 band and the facade's own
/// 0.90 band come from two runs of the same data and seed.
#[doc = "antecedent-calibration-group 493 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l90.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.cpdag.frequentist.analytic_se.l95.response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage() {
    let test = "response_curve_cpdag_graph_posterior_frequentist_pointwise_nominal_coverage";
    let cell = CPDAG_GP_FREQ_CURVE_CELL;
    let mut tallies: Vec<CoverageTally> = GRID
        .iter()
        .flat_map(|&a| {
            let label = band_label(a);
            [
                keyed(test, cell, REPORTED_LEVEL).labelled(label.clone()),
                keyed(test, cell, GATE_LEVEL).labelled(label),
            ]
        })
        .collect();
    let posterior = single_class_graph_posterior(&Structure::Cpdag(agreeing_cpdag()));
    let runs = map_replicates(n_sim_at_least(PRECISION_N_SIM), |rep| {
        let seed = stream_seed(0x110_0F62, rep);
        let data = cpdag_data(grid_n(cell.n as usize), seed);
        let reported = run_freq_class_graph_posterior(&data, &posterior, curve_query(), None, seed);
        let gate_run = run_freq_class_graph_posterior(
            &data,
            &posterior,
            curve_query(),
            Some(GATE_LEVEL),
            seed,
        );
        let (Some((reported_study, reported)), Some((gate_study, gate_run))) = (reported, gate_run)
        else {
            return None;
        };
        let bands = [response_band(&reported), response_band(&gate_run)];
        if rep == 0 {
            assert_eq!(
                reported.logical_plan.estimator.as_deref(),
                Some(cell.estimator),
                "the default class graph-posterior curve estimator"
            );
            let band = bands[0].as_ref().expect("single-atom class GP publishes its analytic band");
            assert_eq!(band.0.len(), GRID.len(), "one band coordinate per grid point");
            assert!(bands[1].is_some(), "the gate-level band is the facade's own construction");
            let structural =
                reported.structural_response.as_ref().expect("posterior atom evidence");
            assert_eq!(structural.atoms.len(), 1, "the graph posterior is single-atom");
        }
        Some(((reported_study, reported), (gate_study, gate_run), bands))
    });
    for scored in &runs {
        let Some(((reported_study, reported), (gate_study, gate_run), bands)) = scored else {
            for tally in &mut tallies {
                tally.skip();
            }
            continue;
        };
        {
            let (mut at_reported, mut at_gate) = (Vec::new(), Vec::new());
            for (i, tally) in tallies.iter_mut().enumerate() {
                if i % 2 == 0 {
                    at_reported.push(tally);
                } else {
                    at_gate.push(tally);
                }
            }
            bind_all(&mut at_reported, reported_study, reported);
            bind_all(&mut at_gate, gate_study, gate_run);
        }
        for (j, &a) in GRID.iter().enumerate() {
            let truth = cpdag_gp_freq_curve_truth(a);
            for (k, level) in [REPORTED_LEVEL, GATE_LEVEL].into_iter().enumerate() {
                let interval = bands[k].as_ref().map(|(lower, upper, published)| {
                    assert!((published - level).abs() < 1e-12, "published level {published}");
                    (lower[j], upper[j])
                });
                tallies[2 * j + k].record(interval, truth);
            }
        }
    }
    gate_at(&tallies, &CPDAG_GP_FREQ_CURVE_MEASURED);
}

// These linear-Gaussian, supported mean-curve designs target nominal coverage.
// Historical empirical misses do not define an out-of-scope DGP boundary.
const CPDAG_GP_FREQ_CURVE_MEASURED: [[Option<f64>; 3]; 10] = [[None; 3]; 10];

/// A single-atom graph posterior's pointwise band of `m(a)` on [`GRID`], at the
/// level the study reports and again at the gate's level on the same data and
/// seed. `truth(a, z̄)` is the level the band targets: the sample-covariate
/// curve for a Bayesian response, the population curve for a Frequentist one.
///
/// A band's five coordinates move together, so this measures at
/// [`PRECISION_N_SIM`] replicates.
fn graph_posterior_curve_coverage(
    test: &'static str,
    cell: Cell,
    posterior: &GraphPosterior,
    inference: fn() -> InferenceMode,
    data: fn(usize, u64) -> TabularData,
    truth: fn(f64, f64) -> f64,
    family: u64,
) {
    let mut tallies: Vec<CoverageTally> = GRID
        .iter()
        .flat_map(|&a| {
            let label = band_label(a);
            [
                keyed(test, cell, REPORTED_LEVEL).labelled(label.clone()),
                keyed(test, cell, GATE_LEVEL).labelled(label),
            ]
        })
        .collect();
    let runs = map_replicates(n_sim_at_least(PRECISION_N_SIM), |rep| {
        let seed = stream_seed(family, rep);
        let data = data(grid_n(cell.n as usize), seed);
        let z_bar = mean_z(&data);
        let reported =
            run_class_graph_posterior(&data, posterior, curve_query(), inference(), None, seed);
        let gate_run = run_class_graph_posterior(
            &data,
            posterior,
            curve_query(),
            inference(),
            Some(GATE_LEVEL),
            seed,
        );
        let (Some((reported_study, reported)), Some((gate_study, gate_run))) = (reported, gate_run)
        else {
            return None;
        };
        let bands = [response_band(&reported), response_band(&gate_run)];
        if rep == 0 {
            assert!(bands[0].is_some(), "a single identified atom must publish its band");
            assert!(bands[1].is_some(), "the gate-level band is the facade's own construction");
            let structural =
                reported.structural_response.as_ref().expect("posterior atom evidence");
            assert_eq!(structural.atoms.len(), 1, "the graph posterior is single-atom");
        }
        Some(((reported_study, reported), (gate_study, gate_run), bands, z_bar))
    });
    for scored in &runs {
        let Some(((reported_study, reported), (gate_study, gate_run), bands, z_bar)) = scored
        else {
            for tally in &mut tallies {
                tally.skip();
            }
            continue;
        };
        {
            let (mut at_reported, mut at_gate) = (Vec::new(), Vec::new());
            for (i, tally) in tallies.iter_mut().enumerate() {
                if i % 2 == 0 {
                    at_reported.push(tally);
                } else {
                    at_gate.push(tally);
                }
            }
            bind_all(&mut at_reported, reported_study, reported);
            bind_all(&mut at_gate, gate_study, gate_run);
        }
        for (j, &a) in GRID.iter().enumerate() {
            for (k, level) in [REPORTED_LEVEL, GATE_LEVEL].into_iter().enumerate() {
                let interval = bands[k].as_ref().map(|(lower, upper, published)| {
                    assert!((published - level).abs() < 1e-12, "published level {published}");
                    (lower[j], upper[j])
                });
                tallies[2 * j + k].record(interval, truth(a, *z_bar));
            }
        }
    }
    gate_at(&tallies, &[[None; GRID_POINTS]; 2 * GRID.len()]);
}

/// The class-aware and plain graph-posterior curve cells below score a
/// single-atom posterior: one identified atom publishes its own band, whereas a
/// multi-atom curve is withheld (Frequentist) or a distribution over graphs
/// (Bayesian), neither of which is a sampling band.
fn dag_curve_cell(estimator: &'static str, interval_method: &'static str) -> Cell {
    Cell {
        graph_class: "Dag",
        estimator,
        interval_method,
        dgp: "graph_posterior_bayesian_response_data",
        n: 500,
    }
}

#[doc = "antecedent-calibration-group 494 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l90.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.dag.bayesian.posterior_quantile.l95.response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage() {
    graph_posterior_curve_coverage(
        "response_curve_dag_graph_posterior_bayesian_pointwise_nominal_coverage",
        dag_curve_cell("response.bayesian", "posterior_quantile"),
        &single_atom_response_posterior(),
        bayes,
        graph_posterior_bayesian_response_data,
        |a, _| 1.0 + 2.0 * a,
        0x110_BA02,
    );
}

#[doc = "antecedent-calibration-group 495 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l90.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Dag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.dag.frequentist.analytic_se.l95.response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage() {
    graph_posterior_curve_coverage(
        "response_curve_dag_graph_posterior_frequentist_pointwise_nominal_coverage",
        dag_curve_cell("response.kennedy_dr", "analytic_se"),
        &single_atom_response_posterior(),
        || InferenceMode::Frequentist,
        graph_posterior_bayesian_response_data,
        |a, _| 1.0 + 2.0 * a,
        0x110_F002,
    );
}

#[doc = "antecedent-calibration-group 496 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage() {
    let case = cpdag_case();
    graph_posterior_curve_coverage(
        "response_curve_cpdag_graph_posterior_bayesian_pointwise_nominal_coverage",
        case.cell,
        &single_class_graph_posterior(&(case.graph)()),
        bayes,
        case.data,
        case.truth,
        case.family ^ 0x4750,
    );
}

#[doc = "antecedent-calibration-group 497 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage() {
    let case = pag_case();
    graph_posterior_curve_coverage(
        "response_curve_pag_graph_posterior_bayesian_pointwise_nominal_coverage",
        case.cell,
        &single_class_graph_posterior(&(case.graph)()),
        bayes,
        case.data,
        case.truth,
        case.family ^ 0x4750,
    );
}

/// Frequentist single-atom PAG graph-posterior cells: the population law of
/// [`pag_data`] (`y = 1 + 2t + 0.8z + e`, `E[z] = 0`) gives `E[Y | do(T = a)] =
/// 1 + 2a`, and the influence-function SE standardizes over the sample.
const PAG_GP_FREQ_CELL: Cell = Cell {
    graph_class: "Pag",
    estimator: "response.kennedy_dr",
    interval_method: "analytic_se",
    dgp: "pag_data",
    n: 500,
};

#[doc = "antecedent-calibration-group 498 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l90.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l90.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l90.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l90.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l90.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.pag.frequentist.analytic_se.l95.response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage.v2_validation_none.v2_structure_graph_posterior.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage() {
    graph_posterior_curve_coverage(
        "response_curve_pag_graph_posterior_frequentist_pointwise_nominal_coverage",
        PAG_GP_FREQ_CELL,
        &single_class_graph_posterior(&Structure::Pag(agreeing_pag())),
        || InferenceMode::Frequentist,
        pag_data,
        |a, _| 1.0 + 2.0 * a,
        0x110_0F72,
    );
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_pag_graph_posterior_frequentist_nominal_coverage() {
    let test = "intervention_response_pag_graph_posterior_frequentist_nominal_coverage";
    let cell = Cell { estimator: "response.intervention_gcomp", ..PAG_GP_FREQ_CELL };
    let mut tallies = keyed_pair(test, cell);
    let posterior = single_class_graph_posterior(&Structure::Pag(agreeing_pag()));
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0F71, rep);
        let data = pag_data(grid_n(cell.n as usize), seed);
        let (study, result) =
            run_freq_class_graph_posterior(&data, &posterior, level_query(1.0), None, seed)?;
        let pair = response_normal_pair(&result);
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(cell.estimator),
                "the default class graph-posterior intervention estimator"
            );
            assert!(pair[0].is_some() && pair[1].is_some(), "both levels derive from the SE");
            let structural = result.structural_response.as_ref().expect("posterior atom evidence");
            assert_eq!(structural.atoms.len(), 1, "the graph posterior is single-atom");
        }
        Some((study, result, pair))
    });
    for scored in &runs {
        let Some((study, result, pair)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, study, result);
        // E[Y | do(T = 1)] = 1 + 2 under the population law of `pag_data`.
        record_pair(&mut tallies, *pair, 3.0);
    }
    gate(&tallies, &[None, None]);
}

/// Bayesian class-aware `E[Y | do(T = 1)]`: the 0.95 interval the study
/// reports, and the facade's own 0.90 interval on the same data and seed.
fn class_level_coverage(test: &'static str, case: &ClassCase) {
    let mut tallies = keyed_pair(test, case.cell);
    let graph = (case.graph)();
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(case.family, rep);
        let data = (case.data)(grid_n(case.cell.n as usize), seed);
        let truth = (case.truth)(1.0, mean_z(&data));
        let reported = run_class(&data, &graph, level_query(1.0), bayes(), DEFAULT_RUN, seed);
        let gate_run = run_class(
            &data,
            &graph,
            level_query(1.0),
            bayes(),
            Run { level: Some(GATE_LEVEL), ..DEFAULT_RUN },
            seed,
        );
        let (Some((reported_study, reported)), Some((gate_study, gate_run))) = (reported, gate_run)
        else {
            return None;
        };
        let at_reported = response_scalar(&reported);
        let at_gate = response_scalar(&gate_run);
        if rep == 0 {
            assert_eq!(reported.logical_plan.estimator.as_deref(), Some(case.cell.estimator));
            let structural = reported.structural_response.as_ref().expect("completion atoms");
            assert!(structural.atoms.len() > 1, "the class must enumerate several completions");
            assert!(at_reported.is_some(), "agreeing completions must publish their band");
            assert_eq!(scalar_value(&reported), scalar_value(&gate_run), "same posterior");
            let (_, accepted) = run_class(
                &data,
                &graph,
                level_query(1.0),
                bayes(),
                Run { accepted: true, ..DEFAULT_RUN },
                seed,
            )
            .expect("accepted structure");
            assert_eq!(response_scalar(&accepted), at_reported, "accepted = explicit");
        }
        Some(((reported_study, reported), (gate_study, gate_run), at_reported, at_gate, truth))
    });
    for scored in &runs {
        let Some(((reported_study, reported), (gate_study, gate_run), at_reported, at_gate, truth)) =
            scored
        else {
            skip_pair(&mut tallies);
            continue;
        };
        bind(&mut tallies[0], reported_study, reported);
        bind(&mut tallies[1], gate_study, gate_run);
        for (tally, (interval, level)) in
            tallies.iter_mut().zip([(*at_reported, REPORTED_LEVEL), (*at_gate, GATE_LEVEL)])
        {
            if let Some((_, _, published, _)) = interval {
                assert!((published - level).abs() < 1e-12, "published level {published}");
            }
            tally.record(interval.map(|(lo, hi, _, _)| (lo, hi)), *truth);
        }
    }
    gate(&tallies, &[None, None]);
}

/// Bayesian class-aware pointwise band of `m(a)` on [`GRID`].
///
/// A band's five coordinates move together, so this test measures at
/// [`PRECISION_N_SIM`] replicates (see `common::reported::n_sim_at_least`).
fn class_curve_coverage(
    test: &'static str,
    case: &ClassCase,
    measured: &[[Option<f64>; GRID_POINTS]],
) {
    let mut tallies: Vec<CoverageTally> = GRID
        .iter()
        .flat_map(|&a| {
            let label = band_label(a);
            [
                keyed(test, case.cell, REPORTED_LEVEL).labelled(label.clone()),
                keyed(test, case.cell, GATE_LEVEL).labelled(label),
            ]
        })
        .collect();
    let graph = (case.graph)();
    let runs = map_replicates(n_sim_at_least(PRECISION_N_SIM), |rep| {
        let seed = stream_seed(case.family ^ 0x0C, rep);
        let data = (case.data)(grid_n(case.cell.n as usize), seed);
        let z_bar = mean_z(&data);
        let reported = run_class(&data, &graph, curve_query(), bayes(), DEFAULT_RUN, seed);
        let gate_run = run_class(
            &data,
            &graph,
            curve_query(),
            bayes(),
            Run { level: Some(GATE_LEVEL), ..DEFAULT_RUN },
            seed,
        );
        let (Some((reported_study, reported)), Some((gate_study, gate_run))) = (reported, gate_run)
        else {
            return None;
        };
        let bands = [response_band(&reported), response_band(&gate_run)];
        if rep == 0 {
            assert!(bands[0].is_some(), "agreeing completions must publish their band");
            let (_, accepted) = run_class(
                &data,
                &graph,
                curve_query(),
                bayes(),
                Run { accepted: true, ..DEFAULT_RUN },
                seed,
            )
            .expect("accepted structure");
            assert_eq!(response_band(&accepted), bands[0], "accepted = explicit");
        }
        Some(((reported_study, reported), (gate_study, gate_run), bands, z_bar))
    });
    for scored in &runs {
        let Some(((reported_study, reported), (gate_study, gate_run), bands, z_bar)) = scored
        else {
            for tally in &mut tallies {
                tally.skip();
            }
            continue;
        };
        {
            // Every coordinate's tally scores the band of its own execution:
            // the even tallies the reported-level run, the odd ones the
            // facade's own gate-level run.
            let (mut at_reported, mut at_gate) = (Vec::new(), Vec::new());
            for (i, tally) in tallies.iter_mut().enumerate() {
                if i % 2 == 0 {
                    at_reported.push(tally);
                } else {
                    at_gate.push(tally);
                }
            }
            bind_all(&mut at_reported, reported_study, reported);
            bind_all(&mut at_gate, gate_study, gate_run);
        }
        for (j, &a) in GRID.iter().enumerate() {
            let truth = (case.truth)(a, *z_bar);
            for (k, level) in [REPORTED_LEVEL, GATE_LEVEL].into_iter().enumerate() {
                let interval = bands[k].as_ref().map(|(lower, upper, published)| {
                    assert!((published - level).abs() < 1e-12, "published level {published}");
                    (lower[j], upper[j])
                });
                tallies[2 * j + k].record(interval, truth);
            }
        }
    }
    gate_at(&tallies, measured);
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_cpdag_bayesian_nominal_coverage() {
    class_level_coverage("intervention_response_cpdag_bayesian_nominal_coverage", &cpdag_case());
}

#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_pag_bayesian_nominal_coverage() {
    class_level_coverage("intervention_response_pag_bayesian_nominal_coverage", &pag_case());
}

#[doc = "antecedent-calibration-group 489 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l90.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Cpdag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.cpdag.bayesian.posterior_quantile.l95.response_curve_cpdag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_cpdag_bayesian_pointwise_nominal_coverage() {
    class_curve_coverage(
        "response_curve_cpdag_bayesian_pointwise_nominal_coverage",
        &cpdag_case(),
        &CPDAG_CURVE_MEASURED,
    );
}

// Supported linear-Gaussian Bayesian curves are checked at nominal, without
// defining boundaries from earlier finite-Monte-Carlo coverage misses.
const CPDAG_CURVE_MEASURED: [[Option<f64>; 3]; 10] = [[None; 3]; 10];

#[doc = "antecedent-calibration-group 490 grid"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l90.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a_1"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__0_5"]
#[doc = "antecedent-calibration-assay matrix:ResponseCurve/Pag/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.pag.bayesian.posterior_quantile.l95.response_curve_pag_bayesian_pointwise_nominal_coverage.v2_validation_none.a__1"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn response_curve_pag_bayesian_pointwise_nominal_coverage() {
    class_curve_coverage(
        "response_curve_pag_bayesian_pointwise_nominal_coverage",
        &pag_case(),
        &PAG_CURVE_MEASURED,
    );
}

const PAG_CURVE_MEASURED: [[Option<f64>; 3]; 10] = [[None; 3]; 10];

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

const CODETERMINED_CELL: Cell = Cell {
    graph_class: "CoDetermined",
    estimator: "cell.aipw",
    interval_method: "analytic_se",
    dgp: "codetermined_data",
    n: 1200,
};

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

/// `cell.aipw` joint cell mean on the `CoDetermined` closure, the study default
/// for a same-tier joint intervention.
#[doc = "antecedent-calibration-group 491 grid"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/CoDetermined/explicit/Frequentist/none all_observed.mean.complete cov.intervention_response.co_determined.frequentist.analytic_se.l90.intervention_response_codetermined_frequentist_nominal_coverage.v2_validation_none"]
#[doc = "antecedent-calibration-assay matrix:InterventionResponse/CoDetermined/explicit/Frequentist/none all_observed.mean.complete cov.intervention_response.co_determined.frequentist.analytic_se.l95.intervention_response_codetermined_frequentist_nominal_coverage.v2_validation_none"]
#[test]
#[ignore = "calibration: run via scripts/measure_calibration.sh"]
fn intervention_response_codetermined_frequentist_nominal_coverage() {
    let mut tallies = keyed_pair(
        "intervention_response_codetermined_frequentist_nominal_coverage",
        CODETERMINED_CELL,
    );
    let runs = map_replicates(n_sim(), |rep| {
        let seed = stream_seed(0x110_0030, rep);
        let (study, result) = run_codetermined(codetermined_data(grid_n(1200), seed), seed)?;
        if rep == 0 {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(CODETERMINED_CELL.estimator),
                "the default same-tier joint estimator"
            );
        }
        Some((study, result))
    });
    for scored in &runs {
        let Some((study, result)) = scored else {
            skip_pair(&mut tallies);
            continue;
        };
        bind_pair(&mut tallies, study, result);
        record_pair(&mut tallies, response_normal_pair(result), 3.5);
    }
    gate(&tallies, &[None, None]);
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
