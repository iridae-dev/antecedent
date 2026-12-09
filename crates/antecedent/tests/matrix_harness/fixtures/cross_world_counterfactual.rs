//! The counterfactual (effect on the treated) and the nested natural direct effect on a static
//! graph class: a DAG, an ADMG, a temporal ADMG, a CPDAG and a PAG, supplied, accepted or as a
//! graph posterior, on both inference sides and under every validation suite.
//!
//! * A supplied or accepted DAG is the three-column Gaussian design of
//!   `assurance/verification/conformance/estimate/cross_world_dag_validation`: the counterfactual
//!   mean unit effect `2 * 1.5 = 3` of the structural slope, and the natural direct effect `0.3`
//!   of the mediation design, each closed form read from the equations that generated the data.
//! * An ADMG, a temporal ADMG, a CPDAG and a PAG are held to the exact functionals of the
//!   enumerated count tables of
//!   `assurance/verification/conformance/estimate/cross_world_class_truth`. On a latent-confounded
//!   class the counterfactual is the population-level cross-world mean decided by ID*; on a
//!   CPDAG it is the per-unit route on every DAG completion, whose values publish as an identified
//!   set with no sampling interval. The natural direct effect is the path-specific effect along
//!   the edges that avoid the mediator.
//! * A graph posterior is held to the posterior-weighted mean of each atom's own closed form
//!   (`cross_world_counterfactual_posterior` for the counterfactual, `cross_world_class_truth` for
//!   the nested effect): an atom the identifier refuses is unidentified posterior mass, never
//!   redistributed.
//!
//! Factored from `cross_world_class_truth.rs`, `cross_world_dag_validation_truth.rs`,
//! `cross_world_counterfactual_posterior_truth.rs` and `cross_world_posterior_truth.rs`.
//! The planted anticipation and weak-effect sub-studies of the DAG and ADMG sources are kept
//! (they are single cheap studies); the per-family tests keep the retained-plan replays.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, InferenceMode, IntoGraphInput, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, IdentificationStatus, IntervalMethod,
    Intervention, NestedCounterfactualQuery, ResponseValue, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, adjacency_mask_from_admg,
    adjacency_mask_from_cpdag, set_edge,
};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

fn class_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/cross_world_class_truth/expected.json"
    ))
    .unwrap()
}

fn posterior_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/cross_world_counterfactual_posterior/expected.json"
    ))
    .unwrap()
}

fn dag_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/cross_world_dag_validation/expected.json"
    ))
    .unwrap()
}

fn expected(pin: &serde_json::Value, case: &str) -> f64 {
    pin["cases"][case]["expected"].as_f64().unwrap()
}

fn number(value: &serde_json::Value, path: &[&str]) -> f64 {
    path.iter().fold(value, |node, key| &node[*key]).as_f64().unwrap()
}

fn d(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The columns of a count table: every cell repeated `count` times.
fn table(pin: &serde_json::Value, name: &str) -> TabularData {
    let spec = &pin["tables"][name];
    let names: Vec<String> = spec["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c.as_str().unwrap().to_owned())
        .collect();
    let mut data: Vec<Vec<f64>> = vec![Vec::new(); names.len()];
    for cell in spec["counts"].as_array().unwrap() {
        let levels: Vec<f64> =
            cell["levels"].as_array().unwrap().iter().map(|l| l.as_f64().unwrap()).collect();
        for _ in 0..cell["count"].as_u64().unwrap() {
            for (column, level) in data.iter_mut().zip(&levels) {
                column.push(*level);
            }
        }
    }
    TabularData::from_f64_columns(
        names.iter().zip(&data).map(|(name, column)| (name.as_str(), column.as_slice())),
    )
    .unwrap()
}

/// `x` on a grid, `y = intercept + slope x` exactly (the line of the fixture).
#[allow(clippy::cast_precision_loss, reason = "small exact row indices")]
fn line_table(pin: &serde_json::Value) -> TabularData {
    let line = &pin["line"];
    let (rows, intercept, slope) = (
        line["rows"].as_u64().unwrap(),
        line["intercept"].as_f64().unwrap(),
        line["slope"].as_f64().unwrap(),
    );
    let x: Vec<f64> = (0..rows).map(|i| i as f64 / 20.0 - 2.0).collect();
    let y: Vec<f64> = x.iter().map(|x| intercept + slope * x).collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
}

fn admg_of(n: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    for &(a, b) in bidirected {
        graph.insert_bidirected(d(a), d(b)).unwrap();
    }
    graph
}

fn pag_of(n: u32, directed: &[(u32, u32)]) -> Pag {
    let mut graph = Pag::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    graph
}

fn cpdag_of(n: u32, directed: &[(u32, u32)], undirected: &[(u32, u32)]) -> Cpdag {
    let mut graph = Cpdag::with_variables(n);
    for &(a, b) in directed {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    for &(a, b) in undirected {
        graph.insert_undirected(d(a), d(b)).unwrap();
    }
    graph
}

fn dag_of(edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(3);
    for &(a, b) in edges {
        graph.insert_directed(d(a), d(b)).unwrap();
    }
    graph
}

fn counterfactual(treatment: u32, outcome: u32) -> CausalQuery {
    CausalQuery::Counterfactual(CounterfactualQuery::new(
        v(outcome),
        Arc::from([Intervention::set(v(treatment), Value::f64(1.0))]),
    ))
}

fn nested(treatment: u32, mediator: u32, outcome: u32) -> CausalQuery {
    CausalQuery::NestedCounterfactual(
        NestedCounterfactualQuery::new(v(treatment), v(mediator), v(outcome)).unwrap(),
    )
}

fn inference(bayesian: bool, draws: usize) -> InferenceMode {
    if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
    } else {
        InferenceMode::Frequentist
    }
}

fn attach(
    builder: StudyBuilder,
    graph: impl IntoGraphInput + Into<AcceptedGraph>,
    accepted: bool,
) -> StudyBuilder {
    if accepted { builder.graph(graph.into()) } else { builder.graph(graph) }
}

fn report<'a>(result: &'a StudyResult, refuter: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == refuter)
}

fn required<'a>(result: &'a StudyResult, refuter: &str) -> &'a RefutationReport {
    report(result, refuter).unwrap_or_else(|| {
        let refused = refused_refuters(result);
        panic!("no `{refuter}` ran: {refused:?}")
    })
}

/// The refuters a result reports as not run, read from the typed `refuter` field.
fn refused_refuters(result: &StudyResult) -> Vec<String> {
    result
        .diagnostics
        .iter()
        .filter(|d| d.code.as_ref() == "refute.functional.refuter_refused")
        .flat_map(|d| {
            d.fields
                .iter()
                .filter(|(key, _)| key.as_ref() == "refuter")
                .map(|(_, value)| value.to_string())
        })
        .collect()
}

/// Seeded standard-normal stream (xorshift64* uniforms, Box-Muller).
struct Normals(u64);

impl Normals {
    #[allow(clippy::cast_precision_loss, reason = "53-bit uniform mantissa")]
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let (u, w) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

/// Columns `z, t, y` with `y = 1 + slope t + z` and a small deterministic wiggle.
fn outcome_table(slope: f64) -> TabularData {
    let n = 240_u32;
    let z: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.37).sin()).collect();
    let t: Vec<f64> = (0..n).zip(&z).map(|(i, z)| 0.6 * z + (f64::from(i) * 0.91).cos()).collect();
    let mut noise = Normals(20_241_029);
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + slope * t + z + 0.4 * noise.next()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// Orthonormal centred columns (unit RMS), orthogonal to the centred `t` and to each other.
#[allow(clippy::cast_precision_loss, reason = "row counts far below 2^52")]
fn orthogonal_noise(n: usize, t: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let center = |v: &mut Vec<f64>| {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        for x in v.iter_mut() {
            *x -= mean;
        }
    };
    let mut tc = t.to_vec();
    center(&mut tc);
    let mut gaussian = Normals(7_654_321);
    let mut a: Vec<f64> = (0..n).map(|_| gaussian.next()).collect();
    center(&mut a);
    let k = dot(&a, &tc) / dot(&tc, &tc);
    a.iter_mut().zip(&tc).for_each(|(x, y)| *x -= k * y);
    let mut b: Vec<f64> = (0..n).map(|_| gaussian.next()).collect();
    center(&mut b);
    let kt = dot(&b, &tc) / dot(&tc, &tc);
    let ka = dot(&b, &a) / dot(&a, &a);
    for i in 0..n {
        b[i] -= kt * tc[i] + ka * a[i];
    }
    let unit = |v: &mut Vec<f64>| {
        let rms = (dot(v, v) / v.len() as f64).sqrt();
        for x in v.iter_mut() {
            *x /= rms;
        }
    };
    unit(&mut a);
    unit(&mut b);
    (a, b)
}

/// Columns `t, m, y`: `m = 0.8 t + 0.5 a`, `y = 0.3 t + 1.2 m + 0.5 (c a + sqrt(1 - c^2) b)`.
#[allow(clippy::cast_precision_loss, reason = "small exact row indices")]
fn mediation_table(coupling: f64) -> TabularData {
    let n = 600;
    let t: Vec<f64> = (0..n).map(|i| (i % 2) as f64 + 0.3 * (i as f64 * 0.91).sin()).collect();
    let (a, b) = orthogonal_noise(n, &t);
    let m: Vec<f64> = t.iter().zip(&a).map(|(t, a)| 0.8 * t + 0.5 * a).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            0.3 * t[i]
                + 1.2 * m[i]
                + 0.5 * (coupling * a[i] + (1.0_f64 - coupling * coupling).sqrt() * b[i])
        })
        .collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

// ---------------------------------------------------------------------------------------------
// A supplied or accepted DAG.
// ---------------------------------------------------------------------------------------------

fn dag_counterfactual_builder(
    data: TabularData,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) -> StudyBuilder {
    let pin = dag_pin();
    let query = CounterfactualQuery::new(
        v(2),
        Arc::from([Intervention::set(
            v(1),
            Value::f64(number(&pin, &["counterfactual", "active_level"])),
        )]),
    )
    .with_control_level(number(&pin, &["counterfactual", "control_level"]));
    attach(Study::tabular(data), dag_of(&[(0, 1), (0, 2), (1, 2)]), accepted)
        .query(CausalQuery::Counterfactual(query))
        .inference(inference(bayesian, 64))
        .refute(suite)
        .bootstrap_replicates(0)
}

fn dag_nested_builder(
    data: TabularData,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) -> StudyBuilder {
    attach(Study::tabular(data), dag_of(&[(0, 1), (0, 2), (1, 2)]), accepted)
        .query(nested(0, 1, 2))
        .inference(inference(bayesian, 64))
        .refute(suite)
        .bootstrap_replicates(0)
}

fn dag_run(case: &Case, is_nested: bool) -> Run {
    let (accepted, bayesian, suite) = (case.accepted(), case.bayesian(), case.suite());
    if is_nested {
        let builder = dag_nested_builder(mediation_table(0.0), accepted, bayesian, suite);
        Run::new(builder, 25, move |case, result| {
            assert_dag_nested(case, result, accepted, bayesian, suite);
        })
    } else {
        let builder = dag_counterfactual_builder(outcome_table(2.0), accepted, bayesian, suite);
        Run::new(builder, 24, move |case, result| {
            assert_dag_counterfactual(case, result, accepted, bayesian, suite);
        })
    }
}

#[allow(
    clippy::if_not_else,
    reason = "The order follows the independent fixture cases, with their matching oracle first."
)]
fn assert_dag_counterfactual(
    case: &Case,
    clean: &StudyResult,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) {
    let label = case.label();
    let pin = dag_pin();
    let truth = number(&pin, &["counterfactual", "mean_unit_effect"]);
    let null_truth = number(&pin, &["counterfactual", "null_slope_mean_unit_effect"]);
    let tolerance = number(&pin, &["counterfactual", "absolute_tolerance"]);
    let mean = clean.counterfactual().unwrap().mean_ite;
    assert!((mean - truth).abs() < tolerance, "{label}: {mean} vs {truth}");
    if suite == RefuteSuite::None {
        assert!(clean.refutations.is_empty(), "{label}");
        return;
    }
    // The permuted treatment carries no slope: the refitted effect is centred on zero.
    let placebo = required(clean, "target.placebo_treatment");
    assert!(placebo.passed, "{label}");
    assert!(placebo.refuted_ate.abs() < 0.1, "{label}: {}", placebo.refuted_ate);
    assert!(placebo.replicates >= 30, "{label}");
    // The clean case is robust to the cross-world dependence; the planted null is not.
    assert!(required(clean, "target.cross_world_sensitivity").passed, "{label}");
    let ctx = ExecutionContext::for_tests(24);
    let null = dag_counterfactual_builder(outcome_table(0.0), accepted, bayesian, suite)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap_or_else(|error| panic!("{label}: planted null: {error}"));
    let null_mean = null.counterfactual().unwrap().mean_ite;
    assert!((null_mean - null_truth).abs() < tolerance, "{label}: {null_mean}");
    assert!(!required(&null, "target.cross_world_sensitivity").passed, "{label}");
    if suite == RefuteSuite::Full {
        let outcome = required(clean, "target.placebo_outcome");
        assert!(outcome.passed, "{label}");
        assert!(outcome.refuted_ate.abs() < 0.1, "{label}: {}", outcome.refuted_ate);
        assert!(outcome.replicates >= 60, "{label}");
        if !bayesian {
            let bootstrap = required(clean, "target.bootstrap_stability");
            assert!(bootstrap.passed, "{label}");
            assert!((bootstrap.refuted_ate - truth).abs() < tolerance, "{label}");
        } else {
            // Gaussian disturbances: the posterior predictive check passes the clean case.
            assert!(required(clean, "target.posterior_predictive").passed, "{label}");
        }
    }
}

fn natural_direct(result: &StudyResult) -> f64 {
    result.estimate().as_effect().unwrap().ate
}

fn assert_dag_nested(
    case: &Case,
    clean: &StudyResult,
    accepted: bool,
    bayesian: bool,
    suite: RefuteSuite,
) {
    let label = case.label();
    let pin = dag_pin();
    let direct = number(&pin, &["nested", "structural_direct_effect"]);
    let total = number(&pin, &["nested", "total_effect"]);
    let read = number(&pin, &["nested", "shared_exogenous_read_under_coupling"]);
    let tolerance = number(&pin, &["nested", "absolute_tolerance"]);
    let coupling = number(&pin, &["nested", "error_coupling"]);
    let clean_direct = natural_direct(clean);
    assert!((clean_direct - direct).abs() < tolerance, "{label}: {clean_direct}");
    if suite == RefuteSuite::None {
        assert!(clean.refutations.is_empty(), "{label}");
        return;
    }
    // The planted coupling moves the shared-exogenous read to the pinned value.
    let ctx = ExecutionContext::for_tests(25);
    let planted = dag_nested_builder(mediation_table(coupling), accepted, bayesian, suite)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap_or_else(|error| panic!("{label}: planted coupling: {error}"));
    let planted_direct = natural_direct(&planted);
    assert!((planted_direct - read).abs() < tolerance, "{label}: {planted_direct}");
    assert!(required(clean, "target.cross_world_sensitivity").passed, "{label}");
    assert!(!required(&planted, "target.cross_world_sensitivity").passed, "{label}");
    // The treatment placebo removes the direct and indirect paths; the mediator placebo returns
    // the total effect.
    let placebo = required(clean, "target.placebo_treatment");
    assert!(placebo.passed && placebo.refuted_ate.abs() < 0.1, "{label}");
    let cross = required(clean, "target.cross_world_placebo");
    assert!(cross.passed, "{label}");
    assert!((cross.refuted_ate - total).abs() < 0.1, "{label}: {}", cross.refuted_ate);
    if !bayesian {
        let subset = required(clean, "target.subset_stability");
        assert!(subset.passed, "{label}");
        assert!((subset.refuted_ate - subset.original_ate).abs() < 0.05, "{label}");
    }
    if suite == RefuteSuite::Full {
        let outcome = required(clean, "target.placebo_outcome");
        assert!(outcome.passed && outcome.refuted_ate.abs() < 0.1, "{label}");
        if bayesian {
            assert!(required(clean, "target.posterior_predictive").passed, "{label}");
        } else {
            let bootstrap = required(clean, "target.bootstrap_stability");
            assert!(bootstrap.passed, "{label}");
            assert!((bootstrap.refuted_ate - bootstrap.original_ate).abs() < 0.05, "{label}");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// An ADMG, a temporal ADMG, a CPDAG or a PAG, supplied or accepted.
// ---------------------------------------------------------------------------------------------

/// The structure of a class design.
enum Structure {
    Admg(Admg),
    TemporalAdmg(TemporalAdmg),
    Cpdag(Cpdag),
    Pag(Pag),
}

impl Structure {
    fn bind(self, builder: StudyBuilder, accepted: bool) -> StudyBuilder {
        match self {
            Self::Admg(graph) => attach(builder, graph, accepted),
            Self::TemporalAdmg(graph) => attach(builder, graph, accepted),
            Self::Cpdag(graph) => attach(builder, graph, accepted),
            Self::Pag(graph) => attach(builder, graph, accepted),
        }
    }
}

/// A class design: its data, structure, query and the exact functional of its count table.
struct Design {
    data: TabularData,
    structure: Structure,
    query: CausalQuery,
    truth: f64,
    tolerance: f64,
}

fn class_design(class: G, is_nested: bool) -> Result<Design, String> {
    let pin = class_pin();
    let front_door = || table(&pin, "front_door");
    Ok(match (is_nested, class) {
        (false, G::Admg) => Design {
            data: front_door(),
            structure: Structure::Admg(admg_of(3, &[(0, 1), (1, 2)], &[(0, 2)])),
            query: counterfactual(0, 2),
            truth: expected(&pin, "admg_counterfactual"),
            tolerance: 1e-9,
        },
        (false, G::TemporalAdmg) => Design {
            data: front_door(),
            structure: Structure::TemporalAdmg(
                TemporalAdmg::from_static_contemporaneous(&admg_of(
                    3,
                    &[(0, 1), (1, 2)],
                    &[(0, 2)],
                ))
                .unwrap(),
            ),
            query: counterfactual(0, 2),
            truth: expected(&pin, "admg_counterfactual"),
            tolerance: 1e-9,
        },
        (false, G::Pag) => Design {
            data: table(&pin, "side_path_chain"),
            structure: Structure::Pag(pag_of(4, &[(0, 1), (0, 2), (2, 3), (1, 3)])),
            query: counterfactual(1, 3),
            truth: expected(&pin, "pag_counterfactual"),
            tolerance: 1e-9,
        },
        (false, G::Cpdag) => Design {
            data: line_table(&pin),
            structure: Structure::Cpdag(cpdag_of(2, &[], &[(0, 1)])),
            query: counterfactual(0, 1),
            truth: pin["line"]["mean"].as_f64().unwrap(),
            tolerance: 1e-6,
        },
        (true, G::Admg) => Design {
            data: front_door(),
            structure: Structure::Admg(admg_of(3, &[(0, 1), (0, 2), (1, 2)], &[])),
            query: nested(0, 1, 2),
            truth: expected(&pin, "admg_natural_direct"),
            tolerance: 1e-9,
        },
        (true, G::TemporalAdmg) => Design {
            data: front_door(),
            structure: Structure::TemporalAdmg(
                TemporalAdmg::from_static_contemporaneous(&admg_of(
                    3,
                    &[(0, 1), (0, 2), (1, 2)],
                    &[],
                ))
                .unwrap(),
            ),
            query: nested(0, 1, 2),
            truth: expected(&pin, "admg_natural_direct"),
            tolerance: 1e-9,
        },
        (true, G::Pag) => Design {
            data: table(&pin, "mediated_two_parents"),
            structure: Structure::Pag(pag_of(5, &[(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)])),
            query: nested(2, 3, 4),
            truth: expected(&pin, "pag_natural_direct"),
            tolerance: 1e-9,
        },
        (true, G::Cpdag) => Design {
            data: table(&pin, "two_mediators"),
            structure: Structure::Cpdag(cpdag_of(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], &[])),
            query: nested(0, 1, 3),
            truth: expected(&pin, "cpdag_path_specific"),
            tolerance: 1e-9,
        },
        (_, other) => return Err(format!("no cross-world class design for {other:?}")),
    })
}

fn class_tolerance(class: G, exact: f64, bayesian: bool) -> f64 {
    if bayesian && class != G::Cpdag {
        0.03
    } else if bayesian {
        0.05
    } else {
        exact
    }
}

fn class_run(case: &Case, is_nested: bool) -> Result<Run, String> {
    let class = case.graph_class();
    let Design { data, structure, query, truth, tolerance } =
        class_design(class, is_nested).map_err(|_| case.no_design())?;
    let (accepted, bayesian) = (case.accepted(), case.bayesian());
    let builder = structure
        .bind(Study::tabular(data), accepted)
        .query(query)
        .inference(inference(bayesian, 200))
        .refute(case.suite())
        .bootstrap_replicates(0);
    let seed = if case.suite() == RefuteSuite::None { 5 } else { 8 };
    Ok(Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let tol = class_tolerance(class, tolerance, bayesian);
        assert!((result.effect() - truth).abs() <= tol, "{label}: {} vs {truth}", result.effect());
        if class == G::Cpdag && !is_nested {
            assert_cpdag_counterfactual(case, result);
        }
        if class == G::Pag && !bayesian && case.suite() == RefuteSuite::None {
            assert_pag_single_value(&label, result, truth);
        }
        if class == G::Cpdag && is_nested && !bayesian && case.suite() == RefuteSuite::None {
            assert_cpdag_nested_completions(case);
        }
        if case.suite() != RefuteSuite::None {
            assert_class_refuters(case, result, class, is_nested);
            if class == G::Admg && !case.accepted() && case.suite() == RefuteSuite::Cheap {
                assert_weak_effect_flagged(case, is_nested);
            }
        }
    }))
}

/// The scalar value of every identified completion a class result examined.
fn completion_values(result: &StudyResult) -> Vec<f64> {
    let mixture =
        result.structural_response.as_ref().expect("a class result keeps its completions");
    mixture
        .atoms
        .iter()
        .filter_map(|atom| match atom.value {
            Some(ResponseValue::Scalar(value)) => Some(value),
            _ => None,
        })
        .collect()
}

fn range(values: &[f64]) -> (f64, f64) {
    (
        values.iter().copied().fold(f64::INFINITY, f64::min),
        values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    )
}

/// A frequentist class result publishes no sampling interval: the interval binding is the `None`
/// method and the identified set carries no sampling interval beside it.
fn assert_identified_set_without_sampling_interval(
    result: &StudyResult,
    values: &[f64],
    label: &str,
) {
    assert_eq!(
        result.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::None),
        "{label}: a class result reports no sampling interval"
    );
    assert!(result.posterior.is_none(), "{label}");
    let mixture = result.structural_response.as_ref().expect(label);
    assert!(mixture.identified_set_interval.is_none(), "{label}: no sampling interval on the set");
    let set = mixture.identified_set.as_ref().expect(label);
    let (low, high) = range(values);
    assert!((set.lower[0] - low).abs() < 1e-6, "{label}: lower {:?} vs {low}", set.lower);
    assert!((set.upper[0] - high).abs() < 1e-6, "{label}: upper {:?} vs {high}", set.upper);
}

/// The CPDAG of a noiseless line `x - y`: the completion `x -> y` has slope 2 and `y -> x` has
/// slope 0, so the completions disagree. The published identified set is exactly the set of the
/// completions' values and contains the generating graph's value.
fn assert_cpdag_counterfactual(case: &Case, result: &StudyResult) {
    let label = case.label();
    let pin = class_pin();
    let slope = pin["line"]["slope"].as_f64().unwrap();
    // The completions x -> y and y -> x disagree: the enumeration-weighted mean with the
    // identified set between their values.
    let mixture = result.structural_response.as_ref().expect(&label);
    assert_eq!(mixture.atoms.len(), 2, "{label}");
    let set = mixture.identified_set.as_ref().expect(&label);
    let want: Vec<f64> = pin["line"]["identified_set"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_f64().unwrap())
        .collect();
    assert!((set.lower[0] - want[0]).abs() < 1e-6, "{label}: {:?}", set.lower);
    assert!((set.upper[0] - want[1]).abs() < 1e-6, "{label}: {:?}", set.upper);
    // The generating graph is `x -> y`: its value is in the set.
    assert!(set.lower[0] <= slope + 1e-6 && slope <= set.upper[0] + 1e-6, "{label}");
    if !case.bayesian() && case.suite() == RefuteSuite::None {
        let mut values = completion_values(result);
        values.sort_by(f64::total_cmp);
        assert_eq!(values.len(), 2, "{label}");
        assert!(values[0].abs() < 1e-6 && (values[1] - slope).abs() < 1e-6, "{label}: {values:?}");
        assert_identified_set_without_sampling_interval(result, &values, &label);
    }
}

/// A PAG whose every completion identifies the query publishes one functional: the set of the
/// completions' values is that single value and no sampling interval is published.
fn assert_pag_single_value(label: &str, result: &StudyResult, truth: f64) {
    assert_eq!(
        result.interval().as_ref().map(|binding| binding.method),
        Some(IntervalMethod::None),
        "{label}: a class result reports no sampling interval"
    );
    assert!(result.posterior.is_none(), "{label}");
    if let Some(mixture) = result.structural_response.as_ref() {
        assert!(mixture.identified_set_interval.is_none(), "{label}");
        if let Some(set) = mixture.identified_set.as_ref() {
            assert!((set.upper[0] - set.lower[0]).abs() <= 1e-9, "{label}: one value");
        }
        for value in completion_values(result) {
            assert!((value - truth).abs() <= 1e-9, "{label}: completion {value}");
        }
    }
}

/// The complete CPDAG on `x, m, y` has six DAG completions, one per order. The design is a
/// balanced count table: binary `x`, `u` uniform on `0..4`, `m = 1` when `u + 2 x >= 3` (so
/// `P(m = 1 | x = 0) = 1/4`, `P(m = 1 | x = 1) = 3/4`, and every `(x, m)` cell is observed), and
/// `y = x + 2 m`. The natural direct effect of `x` on `y` is 1 when `m` precedes `y`, 2 when `y`
/// precedes `m` (`x < y < m`: the whole effect `1 + 2 (3/4 - 1/4)` avoids `m`), and 0 in the three
/// orders where `y` precedes `x`. The generating graph `x -> m -> y`, `x -> y` has value 1.
fn assert_cpdag_nested_completions(case: &Case) {
    let label = format!("{} six completions", case.label());
    let (mut x, mut m) = (Vec::new(), Vec::new());
    for _ in 0..10 {
        for a in [0.0_f64, 1.0] {
            for b in [0.0_f64, 1.0, 2.0, 3.0] {
                x.push(a);
                m.push(if b + 2.0 * a >= 3.0 { 1.0 } else { 0.0 });
            }
        }
    }
    let y: Vec<f64> = x.iter().zip(&m).map(|(a, b)| a + 2.0 * b).collect();
    let data = TabularData::from_f64_columns([
        ("x", x.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let result =
        attach(Study::tabular(data), cpdag_of(3, &[], &[(0, 1), (1, 2), (0, 2)]), case.accepted())
            .query(nested(0, 1, 2))
            .inference(inference(false, 200))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
            .run(&ExecutionContext::for_tests(5))
            .unwrap();
    let mut values = completion_values(&result);
    values.sort_by(f64::total_cmp);
    assert_eq!(values.len(), 6, "{label}: {values:?}");
    let want = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0];
    for (got, want) in values.iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{label}: {values:?}");
    }
    assert_identified_set_without_sampling_interval(&result, &values, &label);
    let set = result.structural_response.as_ref().unwrap().identified_set.as_ref().unwrap();
    assert!(set.lower[0] <= 1.0 + 1e-6 && 1.0 <= set.upper[0] + 1e-6, "{label}");
}

/// The refuters of cheap and full validation on the exact functional of a class design.
fn assert_class_refuters(case: &Case, result: &StudyResult, class: G, is_nested: bool) {
    let label = case.label();
    let suite = case.suite();
    // The permuted treatment removes the effect the identified functional reads.
    let placebo = required(result, "target.placebo_treatment");
    assert!(placebo.passed, "{label}: {}", placebo.refuted_ate);
    assert!(placebo.refuted_ate.abs() < 0.1, "{label}: {}", placebo.refuted_ate);
    if suite == RefuteSuite::Full {
        let outcome = required(result, "target.placebo_outcome");
        assert!(outcome.passed && outcome.refuted_ate.abs() < 0.05, "{label}");
        if !case.bayesian() {
            let bootstrap = required(result, "target.bootstrap_stability");
            assert!(bootstrap.passed, "{label}");
            assert!((bootstrap.refuted_ate - bootstrap.original_ate).abs() < 0.02, "{label}");
        }
    }
    // The cross-world sensitivity range reads the treatment's parents in a supplied ADMG; every
    // other class says in a typed diagnostic that it did not run.
    if class == G::Admg {
        assert!(required(result, "target.cross_world_sensitivity").passed, "{label}");
    } else {
        assert!(report(result, "target.cross_world_sensitivity").is_none(), "{label}");
        assert!(
            refused_refuters(result).iter().any(|name| name.contains("cross_world_sensitivity")),
            "{label}"
        );
        // The mediator placebo reads one supplied Dag or Admg too: a class or temporal graph is
        // refused before either of its mediator guards.
        if is_nested {
            assert!(report(result, "target.cross_world_placebo").is_none(), "{label}");
            assert!(
                refused_refuters(result).iter().any(|name| name.contains("cross_world_placebo")),
                "{label}"
            );
        }
    }
}

/// A weak effect on the treated is sign-fragile under the cross-world dependence, so the planted
/// weak table is flagged by the sensitivity range for the counterfactual; the weak natural direct
/// effect of the same table is only checked against its exact value (its range stays one-signed).
fn assert_weak_effect_flagged(case: &Case, is_nested: bool) {
    let label = case.label();
    let pin = class_pin();
    let (name, query, graph, truth_case) = if is_nested {
        (
            "NestedCounterfactualEffect",
            nested(0, 1, 2),
            admg_of(3, &[(0, 1), (0, 2), (1, 2)], &[]),
            "admg_natural_direct_weak",
        )
    } else {
        (
            "Counterfactual",
            counterfactual(0, 2),
            admg_of(3, &[(0, 1), (1, 2)], &[(0, 2)]),
            "admg_counterfactual_weak",
        )
    };
    let null = attach(Study::tabular(table(&pin, "weak_front_door")), graph, false)
        .query(query)
        .inference(inference(case.bayesian(), 200))
        .refute(RefuteSuite::Cheap)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(9))
        .unwrap();
    assert!(
        (null.effect() - expected(&pin, truth_case)).abs() < 0.03,
        "{label} {name}: {}",
        null.effect()
    );
    if !is_nested {
        let flagged = required(&null, "target.cross_world_sensitivity");
        assert!(!flagged.passed, "{label} {name}: sign-fragile");
    }
}

// ---------------------------------------------------------------------------------------------
// A graph posterior.
// ---------------------------------------------------------------------------------------------

fn dag_mask(n: usize, edges: &[(usize, usize)]) -> u64 {
    edges.iter().fold(0_u64, |m, &(a, b)| set_edge(m, n, a, b, true))
}

fn sampling() -> SamplingSummary {
    SamplingSummary {
        ess: 1.0,
        diagnostics: InferenceDiagnostics::analytic("x"),
        rejected_invalid: 0,
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
fn gp(n: usize, kind: GraphPosteriorAtomKind, w: &[f64], masks: Vec<u64>) -> GraphPosterior {
    let mut g = GraphPosterior::new(
        n,
        w.to_vec(),
        masks.clone(),
        vec![0.0; n * n],
        vec![0.0; n * n],
        sampling(),
    )
    .unwrap()
    .with_atom_kind(kind);
    if kind == GraphPosteriorAtomKind::Pag {
        g = g.with_mark_masks(vec![0; masks.len()]).unwrap();
    }
    g
}

/// A graph posterior with its data, query and the posterior-weighted truth.
struct Mixture {
    graphs: GraphPosterior,
    data: TabularData,
    query: CausalQuery,
    expected: f64,
    tolerance: f64,
    unidentified: f64,
}

/// The counterfactual's posterior designs: the front-door and unconfounded ADMGs beside a directed
/// cycle (no member of any class), a PAG whose reverse-causal atom hides the treatment edge, a
/// CPDAG over the noiseless line whose completions disagree, and the Gaussian DAG chain.
fn counterfactual_mixture(class: G) -> Result<Mixture, String> {
    let pin = posterior_pin();
    let expected_mean = pin["posterior"]["expected"].as_f64().unwrap();
    let unidentified = pin["posterior"]["unidentified_mass"].as_f64().unwrap();
    let front_door = (&[(0, 1), (1, 2)][..], &[(0, 2)][..]);
    let unconfounded = (&[(0, 1), (0, 2), (1, 2)][..], &[][..]);
    let cyclic = dag_mask(3, &[(0, 1), (1, 2), (2, 0)]);
    let w = [0.5, 0.3, 0.2];
    let admg_masks = || -> Vec<u64> {
        let mut masks: Vec<u64> = [front_door, unconfounded]
            .iter()
            .map(|(directed, bidirected)| {
                adjacency_mask_from_admg(&admg_of(3, directed, bidirected)).unwrap()
            })
            .collect();
        masks.push(cyclic);
        masks
    };
    Ok(match class {
        G::Admg | G::TemporalAdmg => Mixture {
            graphs: gp(
                3,
                if class == G::Admg {
                    GraphPosteriorAtomKind::Admg
                } else {
                    GraphPosteriorAtomKind::TemporalAdmg
                },
                &w,
                admg_masks(),
            ),
            data: table(&pin, "front_door"),
            query: counterfactual(0, 2),
            expected: expected_mean,
            tolerance: 1e-9,
            unidentified,
        },
        G::Pag => {
            // One identified atom carries the whole conditional value.
            let visible = [(0, 1), (0, 2), (2, 3), (1, 3)]
                .iter()
                .fold(0_u64, |m, &(x, z)| set_edge(m, 4, x, z, true));
            let reverse = [(1, 0), (0, 2), (2, 3), (1, 3)]
                .iter()
                .fold(0_u64, |m, &(x, z)| set_edge(m, 4, x, z, true));
            Mixture {
                graphs: gp(4, GraphPosteriorAtomKind::Pag, &[0.8, 0.2], vec![visible, reverse]),
                data: table(&pin, "side_path_chain"),
                query: counterfactual(1, 3),
                expected: expected(&pin, "pag_counterfactual"),
                tolerance: 1e-9,
                unidentified: 0.2,
            }
        }
        G::Cpdag => {
            let line = cpdag_of(2, &[], &[(0, 1)]);
            Mixture {
                graphs: gp(
                    2,
                    GraphPosteriorAtomKind::Cpdag,
                    &[1.0],
                    vec![adjacency_mask_from_cpdag(&line).unwrap()],
                ),
                data: line_table(&pin),
                query: counterfactual(0, 1),
                expected: pin["line"]["mean"].as_f64().unwrap(),
                tolerance: 1e-6,
                unidentified: 0.0,
            }
        }
        G::Dag => Mixture {
            graphs: gp(
                3,
                GraphPosteriorAtomKind::Dag,
                &w,
                vec![
                    dag_mask(3, &[(0, 1), (0, 2), (1, 2)]),
                    dag_mask(3, &[(0, 2), (1, 2)]),
                    cyclic,
                ],
            ),
            // The generating equations of the cross-world DAG validation fixture.
            data: outcome_table(2.0),
            query: CausalQuery::Counterfactual(
                CounterfactualQuery::new(
                    v(2),
                    Arc::from([Intervention::set(v(1), Value::f64(1.5))]),
                )
                .with_control_level(0.0),
            ),
            expected: pin["gaussian"]["expected"].as_f64().unwrap(),
            tolerance: pin["gaussian"]["tolerance"].as_f64().unwrap(),
            unidentified,
        },
        other => return Err(format!("no counterfactual posterior design for {other:?}")),
    })
}

/// The nested effect's posterior designs: the Markov and the mediator-free graphs beside a
/// directed cycle, and a PAG whose reverse-causal atom hides the treatment edge.
fn nested_mixture(class: G) -> Result<Mixture, String> {
    let pin = class_pin();
    let expected_mean = pin["posterior"]["expected"].as_f64().unwrap();
    let unidentified = pin["posterior"]["unidentified_mass"].as_f64().unwrap();
    let a = [(0, 1), (0, 2), (1, 2)];
    let b = [(0, 2), (1, 2)];
    let cyclic = dag_mask(3, &[(0, 1), (1, 2), (2, 0)]);
    let w = [0.5, 0.3, 0.2];
    let discrete = |kind, masks: Vec<u64>| Mixture {
        graphs: gp(3, kind, &w, masks),
        data: table(&pin, "front_door"),
        query: nested(0, 1, 2),
        expected: expected_mean,
        tolerance: 1e-9,
        unidentified,
    };
    let admg_masks = || {
        vec![
            adjacency_mask_from_admg(&admg_of(3, &a, &[])).unwrap(),
            adjacency_mask_from_admg(&admg_of(3, &b, &[])).unwrap(),
            cyclic,
        ]
    };
    let dag_of_edges = |edges: &[(u32, u32)]| {
        let mut dag = Dag::with_variables(3);
        for &(from, to) in edges {
            dag.insert_directed(d(from), d(to)).unwrap();
        }
        dag
    };
    Ok(match class {
        G::Admg => discrete(GraphPosteriorAtomKind::Admg, admg_masks()),
        G::TemporalAdmg => discrete(GraphPosteriorAtomKind::TemporalAdmg, admg_masks()),
        G::Cpdag => discrete(
            GraphPosteriorAtomKind::Cpdag,
            vec![
                adjacency_mask_from_cpdag(&Cpdag::from_dag(&dag_of_edges(&a))).unwrap(),
                adjacency_mask_from_cpdag(&Cpdag::from_dag(&dag_of_edges(&b))).unwrap(),
                cyclic,
            ],
        ),
        G::Dag => discrete(
            GraphPosteriorAtomKind::Dag,
            vec![dag_mask(3, &[(0, 1), (0, 2), (1, 2)]), dag_mask(3, &[(0, 2), (1, 2)]), cyclic],
        ),
        G::Pag => {
            let visible = [(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
                .iter()
                .fold(0_u64, |m, &(x, z)| set_edge(m, 5, x, z, true));
            let reverse = [(2, 0), (1, 3), (2, 3), (2, 4), (3, 4)]
                .iter()
                .fold(0_u64, |m, &(x, z)| set_edge(m, 5, x, z, true));
            Mixture {
                graphs: gp(5, GraphPosteriorAtomKind::Pag, &[0.8, 0.2], vec![visible, reverse]),
                data: table(&pin, "mediated_two_parents"),
                query: nested(2, 3, 4),
                expected: expected(&pin, "pag_natural_direct"),
                tolerance: 1e-9,
                unidentified,
            }
        }
        other => return Err(format!("no nested posterior design for {other:?}")),
    })
}

fn posterior_run(case: &Case, is_nested: bool) -> Result<Run, String> {
    let class = case.graph_class();
    let Mixture { graphs, data, query, expected, tolerance, unidentified } =
        if is_nested { nested_mixture(class) } else { counterfactual_mixture(class) }
            .map_err(|_| case.no_design())?;
    let bayesian = case.bayesian();
    let builder = Study::tabular(data)
        .graph_posterior(graphs)
        .query(query)
        .inference(inference(bayesian, 100))
        .refute(case.suite())
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 3, move |case, result| {
        let label = case.label();
        let tolerance = if bayesian { tolerance.max(0.03) } else { tolerance };
        assert!(
            (result.effect() - expected).abs() <= tolerance,
            "{label}: {} vs {expected}",
            result.effect()
        );
        // The refused atom is unidentified posterior mass, not redistributed.
        let mixture = result.structural_response.as_ref().expect(&label);
        let missing = if is_nested {
            mixture.unidentified_mass
        } else {
            mixture.unidentified_mass + mixture.unevaluable_mass
        };
        assert!((missing - unidentified).abs() < 1e-9, "{label}");
        if unidentified > 0.0 {
            let status = result.identification.status;
            assert_eq!(status, IdentificationStatus::GraphDependent, "{label}");
        }
        if case.suite() == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        assert!(!result.refutations.is_empty(), "{label}: no refuter ran");
        if is_nested {
            assert!(required(result, "target.placebo_treatment").passed, "{label}");
        }
        // A mixed verdict passes only if every contributing atom passes.
        assert!(
            result.refutations.iter().all(|r| r.passed),
            "{label}: {:?}",
            result
                .refutations
                .iter()
                .filter(|r| !r.passed)
                .map(|r| format!("{} {:?}", r.refuter, r.failure_condition))
                .collect::<Vec<_>>()
        );
    }))
}

/// The cross-world cases of a query and a static graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let is_nested = match case.query() {
        Q::Counterfactual => false,
        Q::NestedCounterfactualEffect => true,
        _ => return Err(case.no_design()),
    };
    if case.graph_posterior() {
        return posterior_run(case, is_nested);
    }
    match case.graph_class() {
        G::Dag => Ok(dag_run(case, is_nested)),
        G::Admg | G::TemporalAdmg | G::Cpdag | G::Pag => class_run(case, is_nested),
        _ => Err(case.no_design()),
    }
}
