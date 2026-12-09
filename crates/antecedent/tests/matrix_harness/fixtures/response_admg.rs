//! Response curves and intervention levels on a latent-free `Admg` and on a contemporaneous
//! `TemporalAdmg` (each variable once, so identification is the static ADMG functional).
//!
//! Three designs, each with a closed form derived without the engine:
//!
//! * The front-door table of `assurance/verification/conformance/estimate/admg_frontdoor_functional`
//!   for the general-identification plug-in (`functional.effect`) under every structure: the
//!   interventional mean `E[Y | do(t)] = sum_m P(m | t) sum_t' P(t') P(Y = 1 | t', m)` is evaluated
//!   from the enumerated counts alone (`0.314` at `t = 0` and `0.596` at `t = 1`, the fixture's
//!   contrast `0.282`). A graph posterior reads the same table with identical identified atoms.
//! * The derivative design of the static response estimators: `y = 5 + 2 a - 0.5 b` with `a` and
//!   `b` deterministic independent causes, so `E[y | do(a = x)] = 5 + 2 x - 0.5 mean(b)`, for the
//!   kernel-weighted curve and the conjugate Bayesian curve.
//! * The level design: `z` a centred grid, `t` a coprime-stride permutation of it and
//!   `y = 1 + 2 t`, so `E[y | do(t = L)] = 1 + 2 L`, for the additive g-computation (exact) and
//!   the conjugate Bayesian level (six Monte-Carlo standard errors of at least 2 000 draws of a
//!   posterior whose sd is at most 0.1).
//!
//! Factored from `response_cells_known_truth.rs`, `admg_response_known_truth.rs`,
//! `admg_frontdoor_validation_known_truth.rs`, `admg_posterior_response.rs`,
//! `response_curve_validation_known_truth.rs`, `response_curve_validation_routes_known_truth.rs`,
//! `response_curve_posterior_validation_truth.rs` and `temporal_admg_route_evidence.rs`. A source
//! that held a design to one validation tier serves the others: the truth does not depend on the
//! suite, and the suite's reports are asserted on the tiers that run them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds small deterministic fixtures"
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, IdentifierId, InferenceMode, RefuteSuite, Study,
    StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, GridSpec, Intervention, Lag, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseValue, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::adjacency_mask_from_admg;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary,
};
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

/// Attach a structure to a builder: the graph itself (explicit) or wrapped as accepted.
macro_rules! attach {
    ($builder:expr, $graph:expr, $accepted:expr) => {
        if $accepted { $builder.graph(AcceptedGraph::from($graph)) } else { $builder.graph($graph) }
    };
}

fn report<'a>(result: &'a StudyResult, name: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

/// The published values of a response: a surface's means or a scalar level, from a point
/// identification or from the one identified member of a graph-dependent result.
fn published(result: &StudyResult) -> Vec<f64> {
    let values = |value: &ResponseValue| match value {
        ResponseValue::Surface { mean, .. } => Some(mean.to_vec()),
        ResponseValue::Scalar(value) => Some(vec![*value]),
        _ => None,
    };
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(value) => values(value),
        ResponseIdentification::GraphDependent(parts) if parts.len() == 1 => values(&parts[0].1),
        _ => None,
    }
    .expect("a point-identified response")
}

fn assert_values(label: &str, got: &[f64], truth: &[f64], tolerance: f64) {
    assert_eq!(got.len(), truth.len(), "{label}: value count");
    for (got, want) in got.iter().zip(truth) {
        assert!(
            (got - want).abs() < tolerance,
            "{label}: published {got} vs closed form {want} (tolerance {tolerance})"
        );
    }
}

// ------------------------------------------------------------------------ prepare

/// The `Admg` and `TemporalAdmg` response cases of a query and graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if !matches!(case.graph_class(), G::Admg | G::TemporalAdmg) {
        return Err(case.no_design());
    }
    match (case.estimator, case.query()) {
        (EstimatorId::FunctionalEffect, _) => frontdoor(case),
        (EstimatorId::ResponseKennedyDr | EstimatorId::ResponseBayesian, Q::ResponseCurve) => {
            derivative_curve(case)
        }
        (
            EstimatorId::ResponseInterventionGcomp | EstimatorId::ResponseBayesian,
            Q::InterventionResponse,
        ) => linear_level(case),
        _ => Err(case.no_design()),
    }
}

// ------------------------------------------------------------------------ front door

const FRONTDOOR_DRAWS: usize = 1_024;

struct Frontdoor {
    pin: serde_json::Value,
    data: TabularData,
    admg: Admg,
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

/// The enumerated front-door table and its graph.
fn frontdoor_design() -> Frontdoor {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap();
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            values[i].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    let data = TabularData::from_f64_columns(pairs).unwrap();
    let mut admg = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    Frontdoor { pin, data, admg }
}

/// Hand front-door adjustment on the enumerated table, written from the formula
/// `E[Y | do(t)] = sum_m P(m | t) sum_t' P(t') P(Y = 1 | t', m)` over the fixture counts.
fn frontdoor_interventional_mean(pin: &serde_json::Value, level: f64) -> f64 {
    let mut count = BTreeMap::<(u8, u8, u8), f64>::new();
    for cell in pin["contingency_table"].as_array().unwrap() {
        let key = |name: &str| {
            u8::try_from(
                cell[name].as_u64().unwrap_or_else(|| cell[name].as_f64().unwrap().round() as u64),
            )
            .unwrap()
        };
        *count.entry((key("t"), key("m"), key("y"))).or_default() +=
            cell["count"].as_u64().unwrap() as f64;
    }
    let c = |t: u8, m: u8, y: u8| count.get(&(t, m, y)).copied().unwrap_or(0.0);
    let total: f64 = count.values().sum();
    let t_total = |t: u8| {
        (0..2).flat_map(|m| (0..2).map(move |y| (m, y))).map(|(m, y)| c(t, m, y)).sum::<f64>()
    };
    let tm = |t: u8, m: u8| c(t, m, 0) + c(t, m, 1);
    let level = level as u8;
    (0..2u8)
        .map(|m| {
            let p_m = tm(level, m) / t_total(level);
            let inner: f64 = (0..2u8).map(|t| (t_total(t) / total) * (c(t, m, 1) / tm(t, m))).sum();
            p_m * inner
        })
        .sum()
}

/// Monte-Carlo plus prior tolerance of a Bayesian posterior mean of a level of binary
/// proportions on `N` table rows: each level has sd at most `2 / sqrt(N)`, the mean of `DRAWS`
/// independent draws lies within `5 sd / sqrt(DRAWS)` of the posterior mean, which differs from
/// the plug-in truth by at most the nonlinearity bias `sd^2` (the prior is made negligible with
/// `prior_scale = 1e6`).
fn bayesian_tolerance(pin: &serde_json::Value) -> f64 {
    let rows: u64 = pin["contingency_table"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["count"].as_u64().unwrap())
        .sum();
    let sd = 2.0 / (rows as f64).sqrt();
    5.0 * sd / (FRONTDOOR_DRAWS as f64).sqrt() + sd * sd
}

fn frontdoor_posterior(admg: &Admg, kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = admg.node_count();
    let key = adjacency_mask_from_admg(admg).unwrap();
    let masks: [AdjacencyMask; 2] = [key.clone(), key];
    GraphPosterior::from_atoms(
        n,
        vec![0.65, 0.35],
        masks.to_vec(),
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic(
                "response_curve_posterior_validation_truth",
            ),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

fn mean_outcome(data: &TabularData, outcome: usize) -> f64 {
    let column = match &data.storage().columns()[outcome] {
        antecedent_data::OwnedColumn::Float64(column) => column.values.to_vec(),
        _ => unreachable!("float columns"),
    };
    column.iter().sum::<f64>() / column.len() as f64
}

/// `functional.effect` on the front-door table under every structure and both inferences: the
/// level `E[Y | do(t = 1)]` or the curve on the grid `[0, 1]` equals the hand front-door formula.
fn frontdoor(case: &Case) -> Result<Run, String> {
    let design = frontdoor_design();
    let truth_at = |level: f64| frontdoor_interventional_mean(&design.pin, level);
    let (curve, truth) = match case.query() {
        Q::ResponseCurve => (true, vec![truth_at(0.0), truth_at(1.0)]),
        _ => (false, vec![truth_at(1.0)]),
    };
    assert!(
        ((truth_at(1.0) - truth_at(0.0))
            - design.pin["frequentist"]["expected_ate"].as_f64().unwrap())
        .abs()
            < 1e-12,
        "the hand formula reproduces the fixture's enumerated oracle"
    );
    let query = if curve {
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }))
    } else {
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: v(2),
            interventions: Arc::from([Intervention::set(v(0), Value::f64(1.0))]),
        }))
    };
    let tolerance = if case.bayesian() { bayesian_tolerance(&design.pin) } else { 1e-9 };
    let inference = if case.bayesian() {
        InferenceMode::Bayesian(
            BayesianConfig::conjugate().n_draws(FRONTDOOR_DRAWS).prior_scale(1_000_000.0),
        )
    } else {
        InferenceMode::Frequentist
    };
    let temporal = case.graph_class() == G::TemporalAdmg;
    let flat = mean_outcome(&design.data, 2);
    let base = Study::tabular(design.data.clone()).query(query).inference(inference);
    let posterior_fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/response_curve_posterior_refuter_states/expected.json"
    ))
    .unwrap();
    let (builder, seed) = if case.graph_posterior() {
        let kind = if temporal {
            GraphPosteriorAtomKind::TemporalAdmg
        } else {
            GraphPosteriorAtomKind::Admg
        };
        (base.graph_posterior(frontdoor_posterior(&design.admg, kind)).bootstrap_replicates(0), 21)
    } else {
        let base = base
            .identifier(IdentifierId::GeneralId)
            .estimator(EstimatorId::FunctionalEffect)
            .bootstrap_replicates(if curve && case.suite() != RefuteSuite::None {
                if case.bayesian() { 24 } else { 30 }
            } else {
                0
            });
        let builder = if temporal {
            let lifted = TemporalAdmg::from_static_contemporaneous(&design.admg).unwrap();
            attach!(base, lifted, case.accepted())
        } else {
            attach!(base, design.admg.clone(), case.accepted())
        };
        (builder, if curve { 918 } else { 3 })
    };
    Ok(Run::new(builder, seed, move |case, result| {
        let label = case.label();
        assert_values(&label, &published(result), &truth, tolerance);
        if case.graph_posterior() {
            if let Some(mixture) = result.structural_response.as_ref() {
                assert!(
                    mixture.unidentified_mass.abs() < 1e-12,
                    "{label}: unidentified mass {}",
                    mixture.unidentified_mass
                );
            }
            if curve && case.suite() != RefuteSuite::None {
                assert_posterior_curve_reports(case, result, &posterior_fixture, flat);
            }
            return;
        }
        if case.suite() == RefuteSuite::None {
            return;
        }
        if curve {
            for name in ["curve.support", "curve.placebo_treatment"] {
                let found =
                    report(result, name).unwrap_or_else(|| panic!("{label}: no {name} report"));
                assert!(found.passed, "{label}: {name}: {:?}", found.failure_condition);
            }
            assert_eq!(
                report(result, "curve.data_subset").is_some(),
                case.suite() == RefuteSuite::Full,
                "{label}"
            );
            assert!(report(result, "curve.random_common_cause").is_none(), "{label}");
            if !temporal {
                // The plug-in has no adjustment set to extend, and that is stated.
                assert!(
                    result.diagnostics.iter().any(|d| d.code.as_ref()
                        == "refute.curve.check_not_applicable"
                        && d.fields.iter().any(|(key, value)| {
                            key.as_ref() == "check" && value.as_ref() == "random_common_cause"
                        })),
                    "{label}: the inapplicable random common cause is not stated"
                );
            }
        } else if temporal {
            assert!(
                result.refutations.iter().any(|r| r.refuter.as_ref() == "overlap.assessment"),
                "{label}: {:?}",
                result.refutations
            );
        }
    }))
}

/// The refuter contract of a graph-posterior curve: the named reports ran and passed, the
/// placebo treatment is flat at the mean outcome, and the atom support is the identified mass 1.
fn assert_posterior_curve_reports(
    case: &Case,
    result: &StudyResult,
    fixture: &serde_json::Value,
    flat: f64,
) {
    let label = case.label();
    let contract = &fixture["refuter_contract"];
    let null_level = fixture["tolerance"]["placebo_level"].as_f64().unwrap();
    let listed = |key: &str, name: &str| {
        contract[key].as_array().unwrap().iter().any(|entry| entry.as_str() == Some(name))
    };
    let key = if case.bayesian() { "Bayesian_admg" } else { "Frequentist" };
    let suite = if case.suite() == RefuteSuite::Cheap { "cheap" } else { "full" };
    for name in contract[key][suite].as_array().unwrap() {
        let name = name.as_str().unwrap();
        assert!(
            result.refutations.iter().any(|report| report.refuter.as_ref() == name),
            "{label}: refuter {name} did not run"
        );
    }
    for report in &result.refutations {
        let name = report.refuter.as_ref();
        assert!(report.passed, "{label}: {name} flags the clean law");
        if listed("flat_expected", name) {
            assert!(
                (report.refuted_ate - flat).abs() < null_level,
                "{label}: {name} must be flat at the mean outcome {flat}, got {}",
                report.refuted_ate
            );
        }
        if name == "curve.atom_support" {
            assert!((report.original_ate - 1.0).abs() < 1e-12, "{label}");
        }
    }
}

// ------------------------------------------------------------------------ cell designs

/// A graph over contemporaneous nodes `0..n` (variable id order) with the directed `edges`.
fn temporal_graph(n: u32, edges: &[(u32, u32)]) -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let nodes: Vec<_> =
        (0..n).map(|i| graph.add_lagged(v(i), Lag::CONTEMPORANEOUS).unwrap()).collect();
    for &(from, to) in edges {
        graph.insert_directed(nodes[from as usize], nodes[to as usize]).unwrap();
    }
    graph
}

fn admg_graph(n: u32, edges: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(n);
    for &(from, to) in edges {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

const N_DERIVATIVE: usize = 800;
const GRID: [f64; 3] = [1.5, 2.0, 2.5];
/// Edges `a -> y`, `a -> v`, `b -> y`, `b -> v` over `a = 0, b = 1, y = 2, v = 3`.
const DERIVATIVE_EDGES: [(u32, u32); 4] = [(0, 2), (0, 3), (1, 2), (1, 3)];

/// `y = 5 + 2 a - 0.5 b` with `a` and `b` deterministic independent causes of the outcome, so
/// `E[y | do(a = level)] = 5 + 2 level - 0.5 mean(b)`; returns the table and `mean(b)`.
fn derivative_table() -> (TabularData, f64) {
    let n = N_DERIVATIVE;
    let a: Vec<f64> =
        (0..n).map(|i| 2.0 + (i as f64 * 0.71).sin() + 0.2 * (i as f64 * 0.13).cos()).collect();
    let b: Vec<f64> = (0..n).map(|i| (i as f64 * 1.13).cos()).collect();
    let y: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 5.0 + 2.0 * a - 0.5 * b).collect();
    let w: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 1.0 + 0.25 * a + 1.5 * b).collect();
    let mean_b = b.iter().sum::<f64>() / n as f64;
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
        ("v", w.as_slice()),
    ])
    .unwrap();
    (data, mean_b)
}

/// `ResponseCurve` by `response.kennedy_dr` (the kernel-weighted local fit is unbiased on the
/// linear surface) and `response.bayesian` (six Monte-Carlo standard errors of at least 2 000
/// draws of a posterior whose sd is at most 0.1) on the derivative design's levels.
fn derivative_curve(case: &Case) -> Result<Run, String> {
    let (data, mean_b) = derivative_table();
    let truth: Vec<f64> = GRID.iter().map(|g| 5.0 + 2.0 * g - 0.5 * mean_b).collect();
    let base = Study::tabular(data)
        .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from(GRID))),
        })))
        .estimator(case.estimator)
        .bootstrap_replicates(0);
    let base = if case.graph_class() == G::TemporalAdmg {
        attach!(base, temporal_graph(4, &DERIVATIVE_EDGES), case.accepted())
    } else {
        attach!(base, admg_graph(4, &DERIVATIVE_EDGES), case.accepted())
    };
    let (builder, tolerance) = if case.bayesian() {
        (
            base.inference(InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(4_000).prior_scale(1_000.0),
            )),
            6.0 * 0.1 / 2_000_f64.sqrt(),
        )
    } else {
        (base, 0.01)
    };
    Ok(Run::new(builder, 806, move |case, result| {
        assert_values(&case.label(), &published(result), &truth, tolerance);
    }))
}

const N_LEVEL: usize = 400;
const LEVEL: f64 = 0.5;
/// Edges `z -> t`, `z -> y`, `t -> y` over `t = 0, y = 1, z = 2`.
const LEVEL_EDGES: [(u32, u32); 3] = [(2, 0), (2, 1), (0, 1)];

/// `z` a centred grid, `t` a coprime-stride permutation of it, `y = 1 + 2 t`. The plug-in
/// outcome GAM leaves the treatment smooth unpenalized (exact on a linear dose effect) but
/// roughness-penalizes the adjustment smooth, so the outcome law has no `z` term.
fn level_table() -> (TabularData, f64) {
    let n1 = (N_LEVEL - 1) as f64;
    let z: Vec<f64> = (0..N_LEVEL).map(|i| -1.0 + 2.0 * i as f64 / n1).collect();
    let t: Vec<f64> =
        (0..N_LEVEL).map(|i| -1.0 + 2.0 * ((i * 173 + 37) % N_LEVEL) as f64 / n1).collect();
    let y: Vec<f64> = t.iter().map(|t| 1.0 + 2.0 * t).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    (data, 1.0 + 2.0 * LEVEL)
}

/// `InterventionResponse` by `response.intervention_gcomp` (exact on the linear law) and
/// `response.bayesian` on the level design.
fn linear_level(case: &Case) -> Result<Run, String> {
    let (data, truth) = level_table();
    let base = Study::tabular(data)
        .query(CausalQuery::Response(ResponseQuery::new(
            ResponseFunctional::InterventionResponse {
                outcome: v(1),
                interventions: Arc::from([Intervention::set(v(0), Value::f64(LEVEL))]),
            },
        )))
        .estimator(case.estimator)
        .bootstrap_replicates(0);
    let base = if case.graph_class() == G::TemporalAdmg {
        attach!(base, temporal_graph(3, &LEVEL_EDGES), case.accepted())
    } else {
        attach!(base, admg_graph(3, &LEVEL_EDGES), case.accepted())
    };
    let (builder, tolerance) = if case.bayesian() {
        (
            base.inference(InferenceMode::Bayesian(
                BayesianConfig::conjugate().n_draws(4_000).prior_scale(1_000.0),
            )),
            6.0 * 0.1 / 2_000_f64.sqrt(),
        )
    } else {
        (base, 1e-6)
    };
    Ok(Run::new(builder, 52, move |case, result| {
        assert_values(&case.label(), &published(result), &[truth], tolerance);
    }))
}
