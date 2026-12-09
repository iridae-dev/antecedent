//! Response curves and intervention levels on the static `Dag`, `Cpdag` and `Pag` structures.
//!
//! Every design has a closed-form interventional mean, derived without the engine:
//!
//! * `ResponseCurve` on a `Dag`: the linear law `Y = 1 + 2 T + 0.8 Z + 0.3 e` of
//!   `assurance/verification/conformance/response/curve_refuter_states` (confounded by `Z`), whose
//!   interventional mean at level `x` is `1 + 2 x + 0.8 mean(Z)`; under a graph posterior the
//!   `Z`-free static law of `response/curve_refuter_route_states`, `1 + 2 x`.
//! * `ResponseCurve` on a `Cpdag` and a `Pag`: the same fixture's balanced table, where `Z` is
//!   independent of `T`, so every completion of the class identifies the line `1 + 2 x`; under a
//!   graph posterior the sampled tables of `estimate/response_curve_posterior_refuter_states`
//!   (curve `a` on the CPDAG law, `1 + 2 a` on the PAG law).
//! * `InterventionResponse` on a `Dag`: the exact level of
//!   `response/intervention_response` for the additive g-computation, the analytic joint-cell
//!   mean of a symmetric cell design for the cell AIPW, and the clean wave law of
//!   `estimate/bayesian_level_refuter_states` for the posterior level (`3 + 1.5 mean(z)`); under a
//!   frequentist graph posterior the three-atom design of `bayesian/known_truth_mixtures`.
//! * `InterventionResponse` on a `Cpdag` and a `Pag`: the completions' closed-form levels of
//!   `estimate/intervention_response_class_refuter_states` (the completion that adjusts the
//!   confounder gives 3, the one that does not gives the association); under a graph posterior
//!   the class atoms of `bayesian/known_truth_mixtures`.
//!
//! Factored from `response_curve_validation_known_truth.rs`,
//! `response_curve_validation_routes_known_truth.rs`, `response_curve_posterior_validation_truth.rs`,
//! `dag_response_validation_known_truth.rs`, `bayesian_intervention_response_refuter_truth.rs`,
//! `intervention_response_class_validation_truth.rs`, `class_explicit_known_truth.rs` and
//! `class_posterior_known_truth.rs`. A source that held one design to a single validation tier
//! serves the other tiers here: the truth does not depend on the suite, and the suite's own
//! reports are asserted on the tiers that run them.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds small deterministic fixtures"
)]

use std::sync::Arc;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, GridSpec, Intervention, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseValue, Value, VariableId,
};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{
    AdjacencyMask, adjacency_mask_from_cpdag, adjacency_masks_from_pag, set_edge,
};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Cpdag, Dag, DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

// ------------------------------------------------------------------------ shared helpers

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn number(document: &serde_json::Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

fn curve_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/curve_refuter_states/expected.json"
    ))
    .expect("curve_refuter_states fixture parses")
}

fn route_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/curve_refuter_route_states/expected.json"
    ))
    .expect("curve_refuter_route_states fixture parses")
}

fn mixtures_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap()
}

/// Attach a structure to a builder: the graph itself (explicit) or wrapped as accepted.
macro_rules! attach {
    ($builder:expr, $graph:expr, $accepted:expr) => {
        if $accepted { $builder.graph(AcceptedGraph::from($graph)) } else { $builder.graph($graph) }
    };
}

fn bayesian(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
}

fn curve_query(outcome: u32, treatment: u32, grid: &[f64]) -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(outcome),
        treatment: ContinuousDomain::new(v(treatment), GridSpec::Values(Arc::from(grid.to_vec()))),
    }))
}

fn level_query(outcome: u32, treatment: u32, level: f64) -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(outcome),
        interventions: Arc::from([Intervention::set(v(treatment), Value::f64(level))]),
    }))
}

fn report<'a>(result: &'a StudyResult, name: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn reports<'a>(
    result: &'a StudyResult,
    name: &'a str,
) -> impl Iterator<Item = &'a RefutationReport> {
    result.refutations.iter().filter(move |report| report.refuter.as_ref() == name)
}

/// The published curve of a response: a point surface, the midpoint of an identified set of
/// curves (the completions of an equivalence class), or the curve of the identified atoms.
fn published(result: &StudyResult) -> Vec<f64> {
    let surface = |value: &ResponseValue| match value {
        ResponseValue::Surface { mean, .. } => Some(mean.to_vec()),
        ResponseValue::Scalar(value) => Some(vec![*value]),
        ResponseValue::Envelope(envelope) => Some(
            envelope
                .lower
                .iter()
                .zip(envelope.upper.iter())
                .map(|(lower, upper)| 0.5 * (lower + upper))
                .collect(),
        ),
        _ => None,
    };
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(value)
        | ResponseIdentification::PartiallyIdentified(value) => surface(value),
        ResponseIdentification::GraphDependent(parts) if parts.len() == 1 => surface(&parts[0].1),
        _ => result
            .structural_response
            .as_ref()
            .and_then(|mixture| mixture.conditional_on_identified.as_ref())
            .and_then(surface),
    }
    .expect("a published curve")
}

fn assert_curve_within(label: &str, result: &StudyResult, grid: &[f64], truth: &[f64], band: f64) {
    let values = published(result);
    assert_eq!(values.len(), grid.len(), "{label}: the curve is published on every grid point");
    for ((value, x), want) in values.iter().zip(grid).zip(truth) {
        assert!(
            (value - want).abs() <= band,
            "{label}: curve {value} vs closed form {want} at {x}"
        );
    }
}

/// The reports a table design's curve carries on a correctly specified law: support, the
/// placebo treatment and the random common cause pass, and the data subset runs exactly under
/// the full suite. The scalar contrast refuters do not apply to a curve.
fn assert_table_reports(case: &Case, result: &StudyResult, subset_replicates: bool) {
    if case.suite() == RefuteSuite::None {
        return;
    }
    for name in ["curve.support", "curve.placebo_treatment", "curve.random_common_cause"] {
        let found = report(result, name).unwrap_or_else(|| panic!("no `{name}` report"));
        assert!(found.passed, "{name}: {:?}", found.failure_condition);
    }
    let subset = report(result, "curve.data_subset");
    assert_eq!(subset.is_some(), case.suite() == RefuteSuite::Full);
    if let Some(subset) = subset {
        assert!(subset.passed, "data_subset: {:?}", subset.failure_condition);
        if subset_replicates {
            assert!(subset.replicates >= 8, "data_subset replicates {}", subset.replicates);
        }
    }
    assert!(report(result, "placebo.treatment").is_none());
}

// ------------------------------------------------------------------------ prepare

/// The static response cases of a query and graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    match (case.query(), case.graph_class()) {
        (Q::ResponseCurve, G::Dag) if case.graph_posterior() => dag_curve_posterior(case),
        (Q::ResponseCurve, G::Dag) => dag_curve(case),
        (Q::ResponseCurve, G::Cpdag | G::Pag) if case.graph_posterior() => {
            class_curve_posterior(case)
        }
        (Q::ResponseCurve, G::Cpdag | G::Pag) => class_curve(case),
        (Q::InterventionResponse, G::Dag) if case.graph_posterior() => dag_level_posterior(case),
        (Q::InterventionResponse, G::Dag) => dag_level(case),
        (Q::InterventionResponse, G::Cpdag | G::Pag) if case.graph_posterior() => {
            class_level_posterior(case)
        }
        (Q::InterventionResponse, G::Cpdag | G::Pag) => class_level(case),
        _ => Err(case.no_design()),
    }
}

// ------------------------------------------------------------------------ Dag curve

/// A 64-bit linear congruential stream: `uniform` is `(state >> 11) / 2^53`, `gauss` is the sum
/// of twelve uniforms minus six.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / 9_007_199_254_740_992.0
    }

    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

const CURVE_ROWS: u32 = 600;

/// Columns `z`, `t`, `y` (ids 0, 1, 2) of the curve fixture's law; returns the table and `mean(z)`.
fn confounded_table() -> (TabularData, f64) {
    let mut stream = Stream(20_240_611);
    let z: Vec<f64> = (0..CURVE_ROWS).map(|i| (f64::from(i) / 17.0).sin()).collect();
    let t: Vec<f64> = (0..CURVE_ROWS)
        .map(|i| 0.6 * z[i as usize] + 0.8 * (f64::from(i) * 1.13).cos() + 0.4 * stream.gauss())
        .collect();
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + 0.8 * z + 0.3 * stream.gauss()).collect();
    let mean_z = z.iter().sum::<f64>() / f64::from(CURVE_ROWS);
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (data, mean_z)
}

fn confounded_dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (source, target) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(d(source), d(target)).unwrap();
    }
    graph
}

/// `ResponseCurve x Dag x {explicit, accepted}`: the adjusted curve of the curve fixture's
/// confounded law at every grid point, and the reports of the validation suite.
fn dag_curve(case: &Case) -> Result<Run, String> {
    let bayes = match case.estimator {
        EstimatorId::ResponseKennedyDr => false,
        EstimatorId::ResponseBayesian => true,
        _ => return Err(case.no_design()),
    };
    let pin = curve_pin();
    let (data, mean_z) = confounded_table();
    let grid = floats(&pin["grid"]);
    let band = number(&pin, "curve_absolute_tolerance");
    let truth: Vec<f64> = grid
        .iter()
        .map(|x| {
            number(&pin, "intercept")
                + number(&pin, "treatment_coefficient") * x
                + number(&pin, "confounder_coefficient") * mean_z
        })
        .collect();
    let builder = attach!(Study::tabular(data), confounded_dag(), case.accepted())
        .query(curve_query(2, 1, &grid))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.4), ..Default::default() })
        .bootstrap_replicates(0);
    let builder = if bayes { builder.inference(bayesian(256)) } else { builder };
    let seed = if bayes { 916 } else { 913 };
    Ok(Run::new(builder, seed, move |case, result| {
        assert_curve_within(&case.label(), result, &grid, &truth, band);
        assert_table_reports(case, result, !bayes);
    }))
}

/// The chain `z -> t -> y` as an adjacency mask over `(t, y, z)`.
fn chain_mask() -> u64 {
    set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true)
        .to_word()
        .expect("a three-variable graph fits one word")
}

/// `1 + 2 x` law of the static table: `z = sin(.37 i)`, `t = .5 z + .8 sin(.61 i) + .3 e`,
/// `y = 1 + 2 t + .3 e`.
fn static_table(pin: &serde_json::Value) -> TabularData {
    let n = usize::try_from(pin["static_table"]["rows"].as_u64().unwrap()).unwrap();
    let mut stream = Stream(pin["static_table"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let t: Vec<f64> =
        (0..n).map(|i| 0.5 * z[i] + 0.8 * (i as f64 * 0.61).sin() + 0.3 * stream.gauss()).collect();
    let y: Vec<f64> = t.iter().map(|t| 1.0 + 2.0 * t + 0.3 * stream.gauss()).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

/// A posterior of identical `Dag` atoms (`z -> t -> y`), weights 0.6 and 0.4.
fn chain_posterior() -> GraphPosterior {
    let weights = vec![0.6, 0.4];
    let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    GraphPosterior::from_atoms(
        3,
        weights,
        vec![chain_mask(), chain_mask()],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_dag"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Dag)
    .with_algorithm("known_truth_fixture")
}

/// The reports a route that runs an executor of its own carries: support and the placebo
/// treatment pass, the data subset runs exactly under the full suite, and the random common cause
/// is not applicable because the certified structure fixes the covariates.
fn assert_route_reports(case: &Case, result: &StudyResult) {
    if case.suite() == RefuteSuite::None {
        return;
    }
    for name in ["curve.support", "curve.placebo_treatment"] {
        let found = report(result, name).unwrap_or_else(|| panic!("no `{name}` report"));
        assert!(found.passed, "{name}: {:?}", found.failure_condition);
    }
    let subset = report(result, "curve.data_subset");
    assert_eq!(subset.is_some(), case.suite() == RefuteSuite::Full);
    if let Some(subset) = subset {
        assert!(subset.passed, "data_subset: {:?}", subset.failure_condition);
    }
    assert!(report(result, "curve.random_common_cause").is_none());
    assert!(
        result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.curve.check_not_applicable"
            && d.fields.iter().any(|(key, value)| {
                key.as_ref() == "check" && value.as_ref() == "random_common_cause"
            })),
        "the inapplicable random common cause is not stated"
    );
}

/// `ResponseCurve x Dag x graph_posterior`: a posterior of one identified chain graph over the
/// route fixture's static table, whose curve is `1 + 2 x`.
fn dag_curve_posterior(case: &Case) -> Result<Run, String> {
    let pin = route_pin();
    let data = static_table(&pin);
    let grid = floats(&pin["static_table"]["grid"]);
    let band = number(&pin, "curve_absolute_tolerance");
    let truth: Vec<f64> = grid.iter().map(|x| 1.0 + 2.0 * x).collect();
    let builder = Study::tabular(data)
        .graph_posterior(chain_posterior())
        .query(curve_query(1, 0, &grid))
        .bootstrap_replicates(0);
    let builder = if case.bayesian() { builder.inference(bayesian(256)) } else { builder };
    Ok(Run::new(builder, 936, move |case, result| {
        assert_curve_within(&case.label(), result, &grid, &truth, band);
        assert_route_reports(case, result);
    }))
}

// ------------------------------------------------------------------------ class curve

/// Treatment levels crossed with `z = +-1` and noise `+-0.2` under the curve fixture's law, so
/// `Z` is independent of `T` and every completion of a class identifies the same curve.
fn balanced_table(pin: &serde_json::Value) -> (TabularData, f64) {
    let (intercept, slope, z_coefficient) = (
        number(pin, "intercept"),
        number(pin, "treatment_coefficient"),
        number(pin, "confounder_coefficient"),
    );
    let (mut z, mut t, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..31_u32 {
        let level = -1.5 + 3.0 * f64::from(k) / 30.0;
        for (zv, e) in [(1.0, 0.2), (1.0, -0.2), (-1.0, 0.2), (-1.0, -0.2)] {
            z.push(zv);
            t.push(level);
            y.push(intercept + slope * level + z_coefficient * zv + e);
        }
    }
    let mean_z = z.iter().sum::<f64>() / z.len() as f64;
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (data, mean_z)
}

/// `t - z` undirected with `z -> y` and `t -> y`: completions `z -> t` (adjust for `z`) and
/// `t -> z` (adjust for nothing), over `(z, t, y)`.
fn two_completion_cpdag() -> Cpdag {
    let mut g = Cpdag::with_variables(3);
    g.insert_directed(d(0), d(2)).unwrap();
    g.insert_directed(d(1), d(2)).unwrap();
    g.insert_undirected(d(0), d(1)).unwrap();
    g
}

/// A PAG `z -> t -> y` with `z` not adjacent to `y`: a visible treatment edge, one completion.
fn oriented_pag() -> Pag {
    let mut g = Pag::with_variables(3);
    for (source, target) in [(0, 1), (1, 2)] {
        g.insert_directed(d(source), d(target)).unwrap();
    }
    g
}

/// `ResponseCurve x {Cpdag, Pag} x {explicit, accepted}`: the published curve (or the midpoint of
/// the completions' envelope, each bound of which is also checked) is the line `1 + 2 x`.
fn class_curve(case: &Case) -> Result<Run, String> {
    let pin = curve_pin();
    let (data, mean_z) = balanced_table(&pin);
    let grid = floats(&pin["grid"]);
    let truth: Vec<f64> = grid
        .iter()
        .map(|x| {
            number(&pin, "intercept")
                + number(&pin, "treatment_coefficient") * x
                + number(&pin, "confounder_coefficient") * mean_z
        })
        .collect();
    let base = Study::tabular(data);
    let builder = match case.graph_class() {
        G::Cpdag => attach!(base, two_completion_cpdag(), case.accepted()),
        G::Pag => attach!(base, oriented_pag(), case.accepted()),
        _ => return Err(case.no_design()),
    }
    .query(curve_query(2, 1, &grid))
    .response_options(ContinuousResponseOptions { bandwidth: Some(0.6), ..Default::default() })
    .bootstrap_replicates(0);
    let builder = if case.bayesian() { builder.inference(bayesian(256)) } else { builder };
    Ok(Run::new(builder, 917, move |case, result| {
        let label = case.label();
        // A class publishes the envelope of its completions' curves; the band is wider than the
        // fixture's single-graph band because the midpoint is judged on 124 rows.
        assert_curve_within(&label, result, &grid, &truth, 0.25);
        // Both completions identify the same line, so each bound of an envelope must lie within
        // the band of the closed form, not only its midpoint.
        if let ResponseIdentification::PartiallyIdentified(ResponseValue::Envelope(envelope)) =
            &result.response().expect("response payload").estimate
        {
            for ((lower, upper), expected) in
                envelope.lower.iter().zip(envelope.upper.iter()).zip(&truth)
            {
                assert!(
                    (lower - expected).abs() <= 0.25 && (upper - expected).abs() <= 0.25,
                    "{label}: envelope [{lower}, {upper}] vs {expected}"
                );
            }
        }
        if case.suite() != RefuteSuite::None {
            // Each completion is refuted against its own adjustment estimand: every report of
            // every name passes, and each name is present.
            for name in ["curve.support", "curve.placebo_treatment", "curve.random_common_cause"] {
                let mut found = reports(result, name).peekable();
                assert!(found.peek().is_some(), "{label}: no {name}");
                for each in found {
                    assert!(each.passed, "{label}: {name}: {:?}", each.failure_condition);
                }
            }
            assert_eq!(
                reports(result, "curve.data_subset").count() > 0,
                case.suite() == RefuteSuite::Full,
                "{label}"
            );
        }
    }))
}

// ------------------------------------------------------------------------ class curve posterior

struct Stream2(u64);

impl Stream2 {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos()
    }
}

/// Columns `t, y, z, w`: `t = 0.8 z + e`, `y = t + z + e`; the curve is `a` in expectation.
fn cpdag_curve_table() -> TabularData {
    let mut stream = Stream2(5);
    let n = 1500;
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = stream.normal();
        w[i] = stream.normal();
        t[i] = 0.8 * z[i] + stream.normal();
        y[i] = t[i] + z[i] + stream.normal();
    }
    TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("w", w.as_slice()),
    ])
    .unwrap()
}

fn cpdag_curve_graph() -> Cpdag {
    let mut graph = Cpdag::with_variables(4);
    graph.insert_directed(d(2), d(0)).unwrap();
    graph.insert_directed(d(2), d(1)).unwrap();
    graph.insert_directed(d(0), d(1)).unwrap();
    graph.insert_undirected(d(3), d(2)).unwrap();
    graph
}

/// Columns `t, y, z, r`: `t = 0.5 z + 0.4 r + e`, `y = 1 + 2 t + 0.8 z + e`.
fn pag_table(seed: u64, n: usize) -> TabularData {
    let mut stream = Stream2(seed);
    let (mut t, mut y, mut z, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = stream.normal();
        r[i] = stream.normal();
        t[i] = 0.5 * z[i] + 0.4 * r[i] + stream.normal();
        y[i] = 1.0 + 2.0 * t[i] + 0.8 * z[i] + stream.normal();
    }
    TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
        ("r", r.as_slice()),
    ])
    .unwrap()
}

/// `r o-> t`, `z o-> t`, `z -> y`, `t -> y` over `(t, y, z, r)`.
fn circle_pag() -> Pag {
    let mut graph = Pag::with_variables(4);
    for (a, b, at_a, at_b) in [
        (3, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 0, Endpoint::Circle, Endpoint::Arrow),
        (2, 1, Endpoint::Tail, Endpoint::Arrow),
        (0, 1, Endpoint::Tail, Endpoint::Arrow),
    ] {
        graph
            .insert_marked(MarkedEdge { a: d(a), b: d(b), at_a, at_b, middle: MiddleMark::Empty })
            .unwrap();
    }
    graph
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
/// Two atoms of weight 0.65 and 0.35 over the same graph.
fn pair_posterior(
    n: usize,
    kind: GraphPosteriorAtomKind,
    atoms: [AdjacencyMask; 2],
    marks: Option<[AdjacencyMask; 2]>,
) -> GraphPosterior {
    let posterior = GraphPosterior::from_atoms(
        n,
        vec![0.65, 0.35],
        atoms.to_vec(),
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
    .with_atom_kind(kind);
    match marks {
        Some(marks) => posterior.with_mark_atoms(marks.to_vec()).unwrap(),
        None => posterior,
    }
}

fn mean_outcome(data: &TabularData, outcome: usize) -> f64 {
    let column = match &data.storage().columns()[outcome] {
        antecedent_data::OwnedColumn::Float64(column) => column.values.to_vec(),
        _ => unreachable!("float columns"),
    };
    column.iter().sum::<f64>() / column.len() as f64
}

/// `ResponseCurve x {Cpdag, Pag} x graph_posterior`: the identified curve of the class law on the
/// grid `[0, 1]`, and the refuter contract of the fixture on the tiers that run refuters.
fn class_curve_posterior(case: &Case) -> Result<Run, String> {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/response_curve_posterior_refuter_states/expected.json"
    ))
    .unwrap();
    let pag = case.graph_class() == G::Pag;
    let (data, posterior, truth) = if pag {
        let (key, marks) = adjacency_masks_from_pag(&circle_pag()).unwrap();
        (
            pag_table(6, 1500),
            pair_posterior(
                4,
                GraphPosteriorAtomKind::Pag,
                [key.clone(), key],
                Some([marks.clone(), marks]),
            ),
            floats(&fixture["closed_form"]["pag_curve"]),
        )
    } else {
        let key = adjacency_mask_from_cpdag(&cpdag_curve_graph()).unwrap();
        (
            cpdag_curve_table(),
            pair_posterior(4, GraphPosteriorAtomKind::Cpdag, [key.clone(), key], None),
            floats(&fixture["closed_form"]["cpdag_curve"]),
        )
    };
    let tolerance = fixture["tolerance"]["sampled_curve"].as_f64().unwrap();
    let null_level = fixture["tolerance"]["placebo_level"].as_f64().unwrap();
    let flat = mean_outcome(&data, 1);
    let grid = [0.0, 1.0];
    let builder = Study::tabular(data)
        .graph_posterior(posterior)
        .query(curve_query(1, 0, &grid))
        .bootstrap_replicates(0);
    let builder = if case.bayesian() { builder.inference(bayesian(64)) } else { builder };
    Ok(Run::new(builder, 21, move |case, result| {
        let label = case.label();
        assert_curve_within(&label, result, &grid, &truth, tolerance);
        if case.suite() == RefuteSuite::None {
            return;
        }
        let contract = &fixture["refuter_contract"];
        let listed = |key: &str, name: &str| {
            contract[key].as_array().unwrap().iter().any(|entry| entry.as_str() == Some(name))
        };
        let key = if case.bayesian() { "Bayesian_class" } else { "Frequentist" };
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
    }))
}

// ------------------------------------------------------------------------ Dag level

/// The exact deterministic design of `response/intervention_response`: `z = sin(i / 17)`,
/// `t = z + cos(i / 11)`, `y = 1 + 2 t + 0.8 z`, with `E[y | do(t = level)] = 1 + 2 level + 0.8
/// mean(z)`; returns the table, the level, its truth and the fixture's tolerance.
fn gcomp_design() -> (TabularData, f64, f64, f64) {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/intervention_response/expected.json"
    ))
    .unwrap();
    let n = usize::try_from(fixture["generation"]["n"].as_u64().unwrap()).unwrap();
    let z: Vec<f64> = (0..n).map(|i| (i as f64 / 17.0).sin()).collect();
    let treatment: Vec<f64> = (0..n).map(|i| z[i] + (i as f64 / 11.0).cos()).collect();
    let outcome: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * treatment[i] + 0.8 * z[i]).collect();
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let level = fixture["contract"]["intervention"]["value"].as_f64().unwrap();
    // The fixture's `true_response` and its stated formula agree on this exact design.
    let mean_z = z.iter().sum::<f64>() / n as f64;
    let truth = fixture["contract"]["true_response"].as_f64().unwrap();
    assert!((truth - (1.0 + 2.0 * level + 0.8 * mean_z)).abs() < 1e-12);
    (data, level, truth, fixture["tolerance"]["truth_absolute"].as_f64().unwrap())
}

/// `z -> t`, `z -> y`, `t -> y` over `(t, y, z)`.
fn level_dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    graph
}

/// `Y = 2 + 1.5 a d + 0.25 z +/- 0.1` with `z` cycling over a symmetric grid inside every
/// `(a, d)` cell, so the joint level `E[Y | do(a = 1, d = 1)]` is `2 + 1.5 + 0.25 * 0 = 3.5`.
fn cell_design() -> TabularData {
    let grid = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let (mut a, mut dose, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (ai, di) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
        for row in 0..200usize {
            let zi = grid[row % grid.len()];
            let noise = if (row / grid.len()) % 2 == 0 { 0.1 } else { -0.1 };
            a.push(ai);
            dose.push(di);
            z.push(zi);
            y.push(2.0 + 1.5 * ai * di + 0.25 * zi + noise);
        }
    }
    TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("d", dose.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap()
}

/// The clean wave law of `estimate/bayesian_level_refuter_states`: `y = 1 + 2 t + 1.5 z + noise`
/// with `z_i = sin(0.37 i)` and `P(t = 1 | z) = 0.5 + 0.25 z`.
struct WaveStream(u64);

impl WaveStream {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, w) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * w).cos()
    }
}

fn wave_table(rows: usize, seed: u64) -> TabularData {
    let mut stream = WaveStream(seed);
    let z: Vec<f64> = (0..rows).map(|i| (0.37 * i as f64).sin()).collect();
    let t: Vec<f64> = z
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let u = (i as f64 * 0.618_033_988_749_894_9).fract();
            f64::from(u < 0.5 + 0.25 * z)
        })
        .collect();
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + 1.5 * z + 0.5 * stream.normal()).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

/// The same chain as a two-atom Dag posterior of weight 0.6 / 0.4 (both atoms identical).
fn wave_posterior() -> GraphPosterior {
    let mask = set_edge(set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true), 3, 0, 1, true)
        .to_word()
        .expect("a three-variable graph fits one word");
    let weights = vec![0.6, 0.4];
    let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
    GraphPosterior::from_atoms(
        3,
        weights,
        vec![mask, mask],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess,
            diagnostics: InferenceDiagnostics::analytic("bayesian_level_refuter_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Dag)
    .with_algorithm("bayesian_level_refuter_truth")
}

/// The level a point-identified response publishes, read from the response payload and, where
/// the route publishes none, from its effect.
fn level_value(result: &StudyResult) -> f64 {
    result.response().map_or(result.estimate().as_effect().unwrap().ate, |r| match &r.estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => *value,
        _ => result.estimate().as_effect().unwrap().ate,
    })
}

fn scalar_level(result: &StudyResult) -> f64 {
    if let Some(structural) = result.structural_response.as_ref() {
        match structural.conditional_on_identified.as_ref() {
            Some(ResponseValue::Scalar(value)) => return *value,
            other => panic!("expected a scalar pooled level, got {other:?}"),
        }
    }
    match &result.response().expect("response payload").estimate {
        ResponseIdentification::PointIdentified(ResponseValue::Scalar(value)) => *value,
        other => panic!("expected a point-identified scalar level, got {other:?}"),
    }
}

/// The Bayesian level study's refuter state on the clean wave law: the level is the closed form,
/// every refuter the fixture names for the tier runs and passes, and a full study adds the
/// refitted prior-grid level (a level, not the dose coefficient).
fn assert_wave_refuters(case: &Case, result: &StudyResult, fixture: &serde_json::Value) {
    let level = fixture["level"]["value"].as_f64().unwrap();
    let tolerance = fixture["tolerance"]["level"].as_f64().unwrap();
    let got = scalar_level(result);
    assert!((got - level).abs() < tolerance, "level {got} vs closed form {level}");
    let expected: Vec<String> = match case.suite() {
        RefuteSuite::None => return,
        RefuteSuite::Cheap => floats_str(&fixture["refuter_contract"]["cheap"]),
        _ => floats_str(&fixture["refuter_contract"]["full"]),
    };
    let names: Vec<&str> = result.refutations.iter().map(|r| r.refuter.as_ref()).collect();
    assert_eq!(names.len(), expected.len(), "{names:?}");
    for name in &expected {
        let found = report(result, name).unwrap_or_else(|| panic!("refuter {name}: {names:?}"));
        assert!(found.passed, "{name} flags the clean law");
    }
    let checks =
        usize::try_from(fixture["refuter_contract"]["predictive_checks"].as_u64().unwrap())
            .unwrap();
    assert_eq!(result.predictive_checks.len(), checks);
    if let Some(grid) = report(result, "prior_sensitivity") {
        let band = fixture["tolerance"]["prior_grid_level"].as_f64().unwrap();
        assert!((grid.refuted_ate - grid.original_ate).abs() < band, "grid {}", grid.refuted_ate);
        assert!((grid.refuted_ate - 2.0).abs() > 0.5, "the grid is a level");
    }
}

fn floats_str(value: &serde_json::Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_owned()).collect()
}

fn wave_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/bayesian_level_refuter_states/expected.json"
    ))
    .unwrap()
}

/// `InterventionResponse x Dag x {explicit, accepted}`: the additive g-computation against the
/// closed-form level (the overlap refuter runs under cheap and full), the cell AIPW against the
/// analytic joint-cell mean (the cell-versus-control contrast is E-valued), and the posterior
/// level against the wave law's closed form with its refuter states.
fn dag_level(case: &Case) -> Result<Run, String> {
    if case.bayesian() {
        let fixture = wave_fixture();
        let rows = usize::try_from(fixture["design"]["rows"].as_u64().unwrap()).unwrap();
        let builder = attach!(Study::tabular(wave_table(rows, 41)), level_dag(), case.accepted())
            .query(level_query(1, 0, 1.0))
            .inference(bayesian(256))
            .bootstrap_replicates(0);
        return Ok(Run::new(builder, 5, move |case, result| {
            assert_wave_refuters(case, result, &fixture);
        }));
    }
    match case.estimator {
        EstimatorId::ResponseInterventionGcomp => {
            let (data, level, truth, tolerance) = gcomp_design();
            let builder = attach!(Study::tabular(data), level_dag(), case.accepted())
                .query(level_query(1, 0, level))
                .estimator(EstimatorId::ResponseInterventionGcomp)
                .bootstrap_replicates(0);
            Ok(Run::new(builder, 52, move |case, result| {
                let value = level_value(result);
                assert!((value - truth).abs() <= tolerance, "level {value} vs {truth}");
                if case.suite() != RefuteSuite::None {
                    assert!(
                        result.refutations.iter().any(|r| r.refuter.as_ref().contains("overlap")),
                        "overlap must run on the intervention level"
                    );
                }
            }))
        }
        EstimatorId::CellAipw => {
            let mut graph = Dag::with_variables(4);
            for (from, to) in [(3, 0), (3, 1), (3, 2), (0, 2), (1, 2)] {
                graph.insert_directed(d(from), d(to)).unwrap();
            }
            let query = CausalQuery::Response(ResponseQuery::new(
                ResponseFunctional::InterventionResponse {
                    outcome: v(2),
                    interventions: Arc::from([
                        Intervention::set(v(0), Value::f64(1.0)),
                        Intervention::set(v(1), Value::f64(1.0)),
                    ]),
                },
            ));
            let truth = 2.0 + 1.5 + 0.25 * 0.0;
            let builder = attach!(Study::tabular(cell_design()), graph, case.accepted())
                .query(query)
                .estimator(EstimatorId::CellAipw)
                .bootstrap_replicates(0);
            Ok(Run::new(builder, 207, move |case, result| {
                let value = level_value(result);
                assert!((value - truth).abs() < 0.05, "cell mean {value} vs {truth}");
                if case.suite() != RefuteSuite::None {
                    assert!(
                        result
                            .refutations
                            .iter()
                            .any(|r| r.refuter.as_ref() == "sensitivity.evalue"),
                        "the cell-versus-control contrast is E-valued"
                    );
                }
            }))
        }
        _ => Err(case.no_design()),
    }
}

// ------------------------------------------------------------------------ class posterior (mixtures)

fn sampling(weights: &[f64]) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
        diagnostics: InferenceDiagnostics::analytic("class_posterior_known_truth"),
        rejected_invalid: 0,
    }
}

/// The fixture's `static_response` design; `z_slope` is the fixture's 0.5 (confounded) or 0
/// (`Z` independent of `T`, so `E[Y | do(t)] = 1 + 2t`).
fn response_data(pin: &serde_json::Value, z_slope: f64) -> TabularData {
    let levels = usize::try_from(pin["treatment_levels"].as_u64().unwrap()).unwrap();
    let span = pin["treatment_span"].as_f64().unwrap();
    let offset = pin["z_offset"].as_f64().unwrap();
    let noise = pin["outcome_noise"].as_f64().unwrap();
    let (mut t, mut y, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..levels {
        let tv = -span + 2.0 * span * k as f64 / (levels - 1) as f64;
        for (z_sign, e_sign) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let zv = z_slope * tv + z_sign * offset;
            t.push(tv);
            z.push(zv);
            y.push(1.0 + 2.0 * tv + 1.5 * zv + e_sign * noise);
        }
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn dag_cpdag_of(edges: &[(u32, u32)]) -> Cpdag {
    let mut g = Dag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    Cpdag::from_dag(&g)
}

fn cpdag_atoms(weights: &[f64]) -> GraphPosterior {
    let graphs =
        [dag_cpdag_of(&[(0, 1)]), dag_cpdag_of(&[(0, 1), (2, 0), (2, 1)]), dag_cpdag_of(&[(1, 0)])];
    let masks: Vec<_> = graphs.iter().map(|g| adjacency_mask_from_cpdag(g).unwrap()).collect();
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Cpdag)
}

fn pag_of(edges: &[(u32, u32)]) -> Pag {
    let mut g = Pag::with_variables(3);
    for &(a, b) in edges {
        g.insert_directed(d(a), d(b)).unwrap();
    }
    g
}

fn pag_atoms(weights: &[f64]) -> GraphPosterior {
    let (mut masks, mut marks) = (Vec::new(), Vec::new());
    for graph in [pag_of(&[(2, 0), (0, 1)]), pag_of(&[(1, 0)])] {
        let (adj, mark) = adjacency_masks_from_pag(&graph).unwrap();
        masks.push(adj);
        marks.push(mark);
    }
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        masks,
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(marks)
    .unwrap()
}

fn dag_atoms(weights: &[f64]) -> GraphPosterior {
    let direct = set_edge(0, 3, 0, 1, true);
    let adjusted = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 2, 0, true), 3, 2, 1, true);
    let unidentified = set_edge(0, 3, 1, 0, true);
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![direct, adjusted, unidentified],
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
}

fn level_atom_values(value: &ResponseValue) -> Vec<f64> {
    match value {
        ResponseValue::Scalar(v) => vec![*v],
        ResponseValue::Surface { mean, .. } => mean.to_vec(),
        other => panic!("expected a scalar or surface response, got {other:?}"),
    }
}

/// Values of the atoms that identified the query, in publication order.
fn identified_atoms(result: &StudyResult) -> Vec<Vec<f64>> {
    result
        .structural_response
        .as_ref()
        .expect("structural response")
        .atoms
        .iter()
        .filter_map(|atom| atom.value.as_ref().map(level_atom_values))
        .collect()
}

fn assert_matches_some_atom(label: &str, atoms: &[Vec<f64>], truth: &[f64], tolerance: f64) {
    assert!(
        atoms.iter().any(|atom| {
            atom.len() == truth.len()
                && atom.iter().zip(truth).all(|(got, want)| (got - want).abs() < tolerance)
        }),
        "{label}: no atom matches the closed form {truth:?}; atoms {atoms:?}"
    );
}

fn assert_unidentified_mass(label: &str, result: &StudyResult, truth: f64) {
    let mass = result.structural_response.as_ref().unwrap().unidentified_mass;
    assert!((mass - truth).abs() < 1e-9, "{label}: unidentified mass {mass} vs {truth}");
}

fn mixtures_inference(case: &Case, resp: &serde_json::Value) -> (InferenceMode, f64) {
    if case.bayesian() {
        let draws = usize::try_from(resp["bayesian_n_draws"].as_u64().unwrap()).unwrap();
        (
            InferenceMode::Bayesian(
                BayesianConfig::conjugate()
                    .n_draws(draws)
                    .prior_scale(resp["bayesian_prior_scale"].as_f64().unwrap()),
            ),
            resp["bayesian_abs_tolerance"].as_f64().unwrap(),
        )
    } else {
        (InferenceMode::Frequentist, resp["frequentist_abs_tolerance"].as_f64().unwrap())
    }
}

/// `InterventionResponse x Dag x graph_posterior x Frequentist`: the atoms' published levels
/// equal the closed forms `1 + 2.75 t` and `1 + 2 t` at the fixture's level, and the reverse
/// causal atom's mass stays unidentified. A Bayesian posterior runs the wave law of the Bayesian
/// level fixture with the same identical-atom posterior.
fn dag_level_posterior(case: &Case) -> Result<Run, String> {
    if case.bayesian() {
        let fixture = wave_fixture();
        let rows = usize::try_from(fixture["design"]["rows"].as_u64().unwrap()).unwrap();
        let builder = Study::tabular(wave_table(rows, 41))
            .graph_posterior(wave_posterior())
            .query(level_query(1, 0, 1.0))
            .inference(bayesian(256))
            .bootstrap_replicates(0);
        return Ok(Run::new(builder, 5, move |case, result| {
            assert_wave_refuters(case, result, &fixture);
        }));
    }
    let pin = mixtures_pin();
    let resp = &pin["static_response"];
    let weights = floats(&resp["posterior_weights"]);
    let grid = floats(&resp["treatment_grid"]);
    let direct = floats(&resp["identified_atom_curve_direct"]);
    let adjusted = floats(&resp["identified_atom_curve_adjusted"]);
    let level = resp["intervention_level"].as_f64().unwrap();
    let index = grid.iter().position(|&x| (x - level).abs() < 1e-12).unwrap();
    let unidentified = resp["expected_unidentified_mass"].as_f64().unwrap();
    let tolerance = resp["frequentist_abs_tolerance"].as_f64().unwrap();
    let seed = resp["seed"].as_u64().unwrap();
    let data = response_data(resp, resp["z_slope"].as_f64().unwrap());
    let builder = Study::tabular(data)
        .graph_posterior(dag_atoms(&weights))
        .query(level_query(1, 0, level))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let atoms = identified_atoms(result);
        assert_eq!(atoms.len(), 2, "{label}");
        assert_matches_some_atom(&label, &atoms, &[direct[index]], tolerance);
        assert_matches_some_atom(&label, &atoms, &[adjusted[index]], tolerance);
        assert_unidentified_mass(&label, result, unidentified);
    }))
}

/// `InterventionResponse x {Cpdag, Pag} x graph_posterior` on the mixture design:
/// the confounded CPDAG atoms publish the direct curve `1 + 2.75 t` and the adjusted `1 + 2 t`,
/// the PAG atom on the `Z`-independent design the adjusted one, and the reverse-causal atom's
/// mass stays unidentified at the fixture's 0.2.
fn class_level_posterior(case: &Case) -> Result<Run, String> {
    let pin = mixtures_pin();
    let resp = &pin["static_response"];
    let weights = floats(&resp["posterior_weights"]);
    let grid = floats(&resp["treatment_grid"]);
    let direct = floats(&resp["identified_atom_curve_direct"]);
    let adjusted = floats(&resp["identified_atom_curve_adjusted"]);
    let unidentified = resp["expected_unidentified_mass"].as_f64().unwrap();
    let level = resp["intervention_level"].as_f64().unwrap();
    let index = grid.iter().position(|&x| (x - level).abs() < 1e-12).unwrap();
    let seed = resp["seed"].as_u64().unwrap();
    let (inference, tolerance) = mixtures_inference(case, resp);
    let pag = case.graph_class() == G::Pag;
    let (data, posterior) = if pag {
        let pag_weights = [weights[0] + weights[1], weights[2]];
        (response_data(resp, 0.0), pag_atoms(&pag_weights))
    } else {
        (response_data(resp, resp["z_slope"].as_f64().unwrap()), cpdag_atoms(&weights))
    };
    let builder = Study::tabular(data)
        .graph_posterior(posterior)
        .query(level_query(1, 0, level))
        .inference(inference)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let atoms = identified_atoms(result);
        if pag {
            assert_eq!(atoms.len(), 1, "{label}: one identified atom");
        } else {
            assert_eq!(atoms.len(), 2, "{label}: two identified atoms");
            assert_matches_some_atom(&label, &atoms, &[direct[index]], tolerance);
        }
        assert_matches_some_atom(&label, &atoms, &[adjusted[index]], tolerance);
        assert_unidentified_mass(&label, result, unidentified);
    }))
}

// ------------------------------------------------------------------------ class level (explicit)

const CLASS_LEVEL_FIXTURE: &str = include_str!(
    "../../../../../assurance/verification/conformance/estimate/intervention_response_class_refuter_states/expected.json"
);

/// Columns `z, t, y`: `t = 0.6 z + e`, `y = 1 + 2 t + z + 0.5 u`.
fn cpdag_level_table() -> TabularData {
    let mut stream = Stream2(13);
    let n = 800;
    let z: Vec<f64> = (0..n).map(|_| stream.normal()).collect();
    let t: Vec<f64> = z.iter().map(|z| 0.6 * z + stream.normal()).collect();
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + z + 0.5 * stream.normal()).collect();
    TabularData::from_f64_columns([("z", z.as_slice()), ("t", t.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// `z - t` undirected, both into `y`: one completion adjusts `z`, the other adjusts nothing.
fn level_cpdag() -> Cpdag {
    let mut graph = Cpdag::with_variables(3);
    graph.insert_undirected(d(0), d(1)).unwrap();
    graph.insert_directed(d(0), d(2)).unwrap();
    graph.insert_directed(d(1), d(2)).unwrap();
    graph
}

#[allow(
    clippy::match_wildcard_for_single_variants,
    reason = "Unexpected identification variants must report the full observed verdict."
)]
/// Every level the response publishes: a point, the ends of an identified set, or the levels of
/// the completions a graph-dependent result keeps apart.
fn levels(result: &StudyResult) -> Vec<f64> {
    fn of(value: &ResponseValue) -> Vec<f64> {
        match value {
            ResponseValue::Scalar(value) => vec![*value],
            ResponseValue::Surface { mean, .. } => mean.to_vec(),
            ResponseValue::Envelope(envelope) => {
                envelope.lower.iter().chain(envelope.upper.iter()).copied().collect()
            }
            _ => Vec::new(),
        }
    }
    match &result.response().expect("response").estimate {
        ResponseIdentification::PointIdentified(value)
        | ResponseIdentification::PartiallyIdentified(value) => of(value),
        ResponseIdentification::GraphDependent(parts) => {
            parts.iter().flat_map(|(_, value)| of(value)).collect()
        }
        other => panic!("unexpected identification {other:?}"),
    }
}

/// `InterventionResponse x {Cpdag, Pag} x {explicit, accepted}`: every class has a completion
/// that adjusts for the confounder, so the published levels carry the adjusted level 3 and each
/// is the adjusted level or (for a CPDAG) the association of the completion that does not adjust;
/// the plugin-level suite reads each completion's own level.
fn class_level(case: &Case) -> Result<Run, String> {
    let document: serde_json::Value = serde_json::from_str(CLASS_LEVEL_FIXTURE).unwrap();
    let pag = case.graph_class() == G::Pag;
    let builder = if pag {
        attach!(Study::tabular(pag_table(5, 500)), circle_pag(), case.accepted())
            .query(level_query(1, 0, 1.0))
    } else {
        attach!(Study::tabular(cpdag_level_table()), level_cpdag(), case.accepted())
            .query(level_query(2, 1, 1.0))
    };
    let builder = builder
        .inference(if case.bayesian() { bayesian(64) } else { InferenceMode::Frequentist })
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 13, move |case, result| {
        let label = case.label();
        let closed = |key: &str| document["closed_form"][key].as_f64().unwrap();
        let tolerance = |key: &str| document["tolerance"][key].as_f64().unwrap();
        let (adjusted_level, unadjusted) = (closed("adjusted_level"), closed("static_unadjusted"));
        let (level_tolerance, null, stability) =
            (tolerance("level"), tolerance("null_refuter"), tolerance("stability"));
        let published = levels(result);
        assert!(
            published.iter().any(|level| (level - adjusted_level).abs() < level_tolerance),
            "{label}: no published level {published:?} is the adjusted level {adjusted_level}"
        );
        for level in &published {
            assert!(
                (level - adjusted_level).abs() < level_tolerance
                    || (!pag && (level - unadjusted).abs() < level_tolerance),
                "{label}: level {level} is neither {adjusted_level} nor {unadjusted}"
            );
        }
        if case.suite() == RefuteSuite::None {
            return;
        }
        assert!(
            result.diagnostics.iter().any(|d| d.code.as_ref() == "refute.response.class_state"),
            "{label}: the refute.response.class_state disclosure"
        );
        let contract = &document["refuter_contract"];
        let inference = if case.bayesian() { "Bayesian" } else { "Frequentist" };
        let suite = if case.suite() == RefuteSuite::Cheap { "cheap" } else { "full" };
        for name in contract[inference]["static"][suite].as_array().unwrap() {
            let name = name.as_str().unwrap();
            assert!(
                result.refutations.iter().any(|report| report.refuter.as_ref() == name),
                "{label}: refuter {name} did not run"
            );
        }
        let listed = |key: &str, name: &str| {
            contract[key].as_array().unwrap().iter().any(|entry| entry.as_str() == Some(name))
        };
        // The refuters read each completion's own level.
        let originals = [adjusted_level, unadjusted];
        for report in &result.refutations {
            let name = report.refuter.as_ref();
            if matches!(name, "prior_predictive" | "posterior_predictive" | "prior_sensitivity") {
                continue;
            }
            assert!(
                originals.iter().any(|want| (report.original_ate - want).abs() < level_tolerance),
                "{label}: {name} reads {} which is no completion's closed form {originals:?}",
                report.original_ate
            );
            if !listed("verdict_not_asserted", name) {
                assert!(report.passed, "{label}: {name} flags the clean law");
            }
            if listed("null_expected", name) {
                assert!(report.refuted_ate.abs() < null, "{label}: {name} must sit at 0");
            }
            if listed("original_expected", name) {
                assert!(
                    (report.refuted_ate - report.original_ate).abs() < stability,
                    "{label}: {name} moved {} to {}",
                    report.original_ate,
                    report.refuted_ate
                );
            }
        }
        for report in &result.refutations {
            if report.refuter.as_ref() == "posterior_predictive" {
                assert!(report.passed, "{label}: the posterior check flags the clean law");
            }
        }
    }))
}
