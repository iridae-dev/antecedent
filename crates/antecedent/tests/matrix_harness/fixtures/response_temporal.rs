//! Response curves and intervention levels on the temporal structures `TemporalDag`,
//! `TemporalCpdag` and `TemporalPag`, over a time series.
//!
//! * `ResponseCurve`: the linear laws of
//!   `assurance/verification/conformance/response/curve_refuter_route_states`, each with
//!   deterministic near-Gaussian noise. The lag-one series law `y_t = 1.2 + 1.8 x_{t-1} + 0.3 e`
//!   has the interventional mean curve `1.2 + 1.8 x` for a `TemporalDag`; the class law
//!   `y_t = 1.4 x_{t-1} + 0.6 z_{t-1} + 0.3 e` has `1.4 x + 0.6 mean(z)` for a `TemporalCpdag` and
//!   a `TemporalPag`. A graph posterior over the same atoms reads the same series.
//! * `InterventionResponse` on an explicit or accepted structure: the completions' closed-form
//!   levels of `estimate/intervention_response_class_refuter_states` (the completion that adjusts
//!   the confounder gives 3, the one that does not gives the association 3.209), and the unit
//!   contrast witness each completion's refuters run on.
//! * `InterventionResponse` on a graph posterior: the law `defect_t = 0.9 pressure_{t-1}` of
//!   `bayesian/known_truth_mixtures` (`temporal_effect`) for `TemporalDag` atoms, whose level at
//!   dose 1 is 0.9, and the class law of `estimate/temporal_class_posterior_response_truth`
//!   (`y_i = 1.4 t_{i-1} + 0.6 z_{i-1} + w_i`) for class atoms.
//!
//! Factored from `response_curve_validation_routes_known_truth.rs`,
//! `intervention_response_class_validation_truth.rs`,
//! `checked_temporal_graph_posterior_response_route_evidence.rs`,
//! `temporal_class_bayesian_envelope.rs` and `temporal_class_envelope_numeric_pins.rs`. A source
//! that held a design to one validation tier serves the others: the truth does not depend on the
//! suite, and the suite's reports are asserted on the tiers that run them.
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
    AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, GridSpec, Intervention, Lag, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseUncertainty, ResponseValue, TemporalPolicy,
    TemporalResponseSpec, Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, temporal_cpdag_from_dbn_masks,
    temporal_pag_from_dbn_masks,
};
use antecedent_graph::{MiddleMark, TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

fn var(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn route_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/curve_refuter_route_states/expected.json"
    ))
    .expect("curve_refuter_route_states fixture parses")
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

fn report<'a>(result: &'a StudyResult, name: &str) -> Option<&'a RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1u64 << (from * n + to)
}

fn atom_kind(class: G) -> Option<GraphPosteriorAtomKind> {
    Some(match class {
        G::TemporalDag => GraphPosteriorAtomKind::Dag,
        G::TemporalCpdag => GraphPosteriorAtomKind::Cpdag,
        G::TemporalPag => GraphPosteriorAtomKind::Pag,
        _ => return None,
    })
}

// ------------------------------------------------------------------------ prepare

/// The temporal response cases of a query and graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if !matches!(case.graph_class(), G::TemporalDag | G::TemporalCpdag | G::TemporalPag) {
        return Err(case.no_design());
    }
    match (case.query(), case.graph_posterior()) {
        (Q::ResponseCurve, false) => curve(case),
        (Q::ResponseCurve, true) => curve_posterior(case),
        (Q::InterventionResponse, false) => level(case),
        (Q::InterventionResponse, true) => level_posterior(case),
        _ => Err(case.no_design()),
    }
}

// ------------------------------------------------------------------------ curve designs

/// A 64-bit linear congruential stream: `uniform` is `(state >> 11) / 2^53`, `gauss` is the sum
/// of twelve uniforms minus six.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / 9_007_199_254_740_992.0
    }

    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

fn pinned_usize(value: &serde_json::Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).expect("pinned count fits usize")
}

/// Law 1: `x_t = 4 u - 2`, `y_t = 1.2 + 1.8 x_{t-1} + 0.3 e`.
fn lag_series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = pinned_usize(&pin["lag_series"]["rows"]);
    let mut stream = Lcg(pin["lag_series"]["seed"].as_u64().unwrap());
    let x: Vec<f64> = (0..n).map(|_| 4.0 * stream.uniform() - 2.0).collect();
    let mut y = vec![0.0; n];
    for i in 1..n {
        y[i] = 1.2 + 1.8 * x[i - 1] + 0.3 * stream.gauss();
    }
    TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

/// Law 2: `z_t = sin(.37 t)`, `x_t = cos(.61 t) + .3 e`, `y_t = 1.4 x_{t-1} + .6 z_{t-1} + .3 e`.
/// Returns the series and `mean(z)` over the lag-aligned rows.
fn curve_class_series(pin: &serde_json::Value) -> (TimeSeriesData, f64) {
    let n = pinned_usize(&pin["class_series"]["rows"]);
    let mut stream = Lcg(pin["class_series"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.61).cos() + 0.3 * stream.gauss()).collect();
    let mut y = vec![0.0; n];
    for i in 1..n {
        y[i] = 1.4 * x[i - 1] + 0.6 * z[i - 1] + 0.3 * stream.gauss();
    }
    let mean_z = z[..n - 1].iter().sum::<f64>() / (n - 1) as f64;
    let data = TimeSeriesData::from_f64_columns(
        [("t", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap();
    (data, mean_z)
}

/// `x@1 -> y`.
fn lag_graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).unwrap();
    let y = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x, y).unwrap();
    graph
}

fn variables() -> Vec<VariableId> {
    vec![var(0), var(1), var(2)]
}

/// `t@1 -> y`, `z@1 -> y` with no contemporaneous structure.
fn temporal_cpdag() -> TemporalCpdag {
    let lag = lag_bit(3, 0, 1) | lag_bit(3, 2, 1);
    temporal_cpdag_from_dbn_masks(0, lag, 3, 1, &variables()).unwrap()
}

/// `z -> t`, `z -> y` contemporaneously and `t@1 -> y`.
fn temporal_pag() -> TemporalPag {
    let contemporaneous = set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true)
        .to_word()
        .expect("a three-variable graph fits one word");
    temporal_pag_from_dbn_masks(contemporaneous, lag_bit(3, 0, 1), 0, 3, 1, &variables()).unwrap()
}

fn response_spec(history: Option<u32>) -> TemporalResponseSpec {
    TemporalResponseSpec::new(vec![1], TemporalPolicy::pulse(-1), history).unwrap()
}

fn curve_query(grid: &[f64], history: Option<u32>) -> CausalQuery {
    CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: var(1),
            treatment: ContinuousDomain::new(var(0), GridSpec::Values(Arc::from(grid.to_vec()))),
        })
        .with_temporal(response_spec(history)),
    )
}

/// One-atom posterior over the lag-one `TemporalDag` (`x@1 -> y`) with all mass on that atom.
fn dbn_posterior() -> GraphPosterior {
    let lag = lag_bit(2, 0, 1);
    GraphPosterior::from_atoms(
        2,
        vec![1.0],
        vec![0],
        vec![0.0; 4],
        vec![0.0; 4],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_dbn"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0, 1.0, 0.0, 0.0])
    .unwrap()
    .with_lag_masks(vec![lag])
    .unwrap()
}

/// One-atom class posterior (`t@1 -> y`, `z@1 -> y` for a Cpdag; the oriented PAG otherwise).
fn class_posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = 3;
    let (contemporaneous, lag) = match kind {
        GraphPosteriorAtomKind::Pag => {
            (set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true), lag_bit(3, 0, 1))
        }
        _ => (antecedent_discovery::AdjacencyMask::EMPTY, lag_bit(3, 0, 1) | lag_bit(3, 2, 1)),
    };
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("curve_validation_class"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(1, vec![0.0; n * n])
    .unwrap()
    .with_lag_masks(vec![lag])
    .unwrap()
}

/// The published curve paired with its grid: a curve on fewer points than the grid fails rather
/// than letting a truncated zip pass vacuously.
fn published(result: &StudyResult) -> Vec<f64> {
    let surface = |value: &ResponseValue| match value {
        ResponseValue::Surface { mean, .. } => Some(mean.to_vec()),
        // An identified set of curves (the completions of an equivalence class): its midpoint.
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
        _ => result
            .structural_response
            .as_ref()
            .and_then(|mixture| mixture.conditional_on_identified.as_ref())
            .and_then(surface),
    }
    .expect("a published curve")
}

fn assert_curve(
    label: &str,
    result: &StudyResult,
    grid: &[f64],
    truth: impl Fn(f64) -> f64,
    band: f64,
) {
    let values = published(result);
    assert_eq!(values.len(), grid.len(), "{label}: the curve is published on every grid point");
    for (value, x) in values.iter().zip(grid) {
        assert!(
            (value - truth(*x)).abs() <= band,
            "{label}: curve {value} vs {} at {x}",
            truth(*x)
        );
    }
}

/// The reports every route must carry on a correctly specified design, by suite: support and the
/// placebo treatment pass, the data subset runs exactly under the full suite, and the random
/// common cause is not applicable (the certified graph fixes the covariates).
fn assert_curve_reports(case: &Case, result: &StudyResult) {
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

/// `ResponseCurve x {TemporalDag, TemporalCpdag, TemporalPag} x {explicit, accepted}`.
fn curve(case: &Case) -> Result<Run, String> {
    let pin = route_pin();
    let band = pin["curve_absolute_tolerance"].as_f64().unwrap();
    let (builder, seed, grid, mean_z, history) = match case.graph_class() {
        G::TemporalDag => {
            let base = Study::series(lag_series(&pin));
            let builder = if case.accepted() {
                base.graph(AcceptedGraph::temporal_dag(lag_graph()))
            } else {
                base.graph(lag_graph())
            };
            (builder, 931, floats(&pin["lag_series"]["grid"]), 0.0, None)
        }
        class => {
            let (data, mean_z) = curve_class_series(&pin);
            let base = Study::series(data);
            let builder = if class == G::TemporalPag {
                attach!(base, temporal_pag(), case.accepted())
            } else {
                attach!(base, temporal_cpdag(), case.accepted())
            };
            (builder, 933, floats(&pin["class_series"]["grid"]), mean_z, Some(1))
        }
    };
    let builder = builder.query(curve_query(&grid, history)).bootstrap_replicates(0);
    let builder = if case.bayesian() { builder.inference(bayesian(256)) } else { builder };
    let dag = case.graph_class() == G::TemporalDag;
    Ok(Run::new(builder, seed, move |case, result| {
        let truth = |x: f64| if dag { 1.2 + 1.8 * x } else { 1.4 * x + 0.6 * mean_z };
        assert_curve(&case.label(), result, &grid, truth, band);
        assert_curve_reports(case, result);
    }))
}

/// `ResponseCurve x {TemporalDag, TemporalCpdag, TemporalPag} x graph_posterior`: one-atom
/// posteriors over the same series; a class posterior's atoms are the class of their kind.
fn curve_posterior(case: &Case) -> Result<Run, String> {
    let pin = route_pin();
    let band = pin["curve_absolute_tolerance"].as_f64().unwrap();
    let kind = atom_kind(case.graph_class()).ok_or_else(|| case.no_design())?;
    let dag = kind == GraphPosteriorAtomKind::Dag;
    let (builder, grid, mean_z, history, seed) = if dag {
        (
            Study::series(lag_series(&pin)).graph_posterior(dbn_posterior()),
            floats(&pin["lag_series"]["grid"]),
            0.0,
            None,
            934,
        )
    } else {
        let (data, mean_z) = curve_class_series(&pin);
        (
            Study::series(data).graph_posterior(class_posterior(kind)),
            floats(&pin["class_series"]["grid"]),
            mean_z,
            Some(1),
            935,
        )
    };
    let builder = builder.query(curve_query(&grid, history)).bootstrap_replicates(0);
    let builder = if case.bayesian() { builder.inference(bayesian(256)) } else { builder };
    Ok(Run::new(builder, seed, move |case, result| {
        let truth = |x: f64| if dag { 1.2 + 1.8 * x } else { 1.4 * x + 0.6 * mean_z };
        assert_curve(&case.label(), result, &grid, truth, band);
        assert_curve_reports(case, result);
    }))
}

// ------------------------------------------------------------------------ level designs

const CLASS_LEVEL_FIXTURE: &str = include_str!(
    "../../../../../assurance/verification/conformance/estimate/intervention_response_class_refuter_states/expected.json"
);

struct Xorshift(u64);

impl Xorshift {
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

/// Series `t, y`: `y_i = 1 + 2 t_{i-1} + 0.5 u`.
fn tdag_series() -> TimeSeriesData {
    let mut stream = Xorshift(17);
    let n: usize = 400;
    let t: Vec<f64> = (0..n).map(|_| stream.normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * i.checked_sub(1).map_or(0.0, |j| t[j]) + 0.5 * stream.normal())
        .collect();
    TimeSeriesData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice())], 1).unwrap()
}

/// Series `t, y, z, r` (the last only when `with_r`).
fn level_class_series(with_r: bool) -> TimeSeriesData {
    let mut stream = Xorshift(1);
    let n = 500;
    let (mut t, mut y, mut z, mut r) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        r[i] = stream.normal();
        z[i] = 0.4 * r[i] + stream.normal();
        t[i] = 0.3 + 0.5 * r[i] + 0.2 * z[i] + 0.7 * stream.normal();
        if i > 0 {
            y[i] = 1.0 + 2.0 * t[i - 1] + 0.6 * z[i - 1] + 0.3 * stream.normal();
        }
    }
    let mut named: Vec<(&str, &[f64])> =
        vec![("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())];
    if with_r {
        named.push(("r", r.as_slice()));
    }
    TimeSeriesData::from_f64_columns(named, 1).unwrap()
}

/// `x@-1 -> y`, `z@-1 -> y`, `z@-1 - x@-1` undirected.
fn level_tcpdag() -> TemporalCpdag {
    let mut graph = TemporalCpdag::empty();
    let t1 = graph.add_lagged(var(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(var(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(var(2), Lag::from_raw(1)).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_undirected(z1, t1).unwrap();
    graph
}

/// Shielded `z@-1 o-o t@-1` with `r@-1 -> {z, t}@-1` and both into `y`: directed MAG completions
/// identify, the latent `z <-> t` completion does not.
fn level_tpag() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let t1 = graph.add_lagged(var(0), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(var(1), Lag::CONTEMPORANEOUS).unwrap();
    let z1 = graph.add_lagged(var(2), Lag::from_raw(1)).unwrap();
    let r1 = graph.add_lagged(var(3), Lag::from_raw(1)).unwrap();
    graph.insert_directed(r1, z1).unwrap();
    graph.insert_directed(r1, t1).unwrap();
    graph.insert_circle_circle_with_middle(z1, t1, MiddleMark::Empty).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph
}

fn level_query(history: Option<u32>) -> CausalQuery {
    CausalQuery::Response(
        ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: var(1),
            interventions: Arc::from([Intervention::set(var(0), Value::f64(1.0))]),
        })
        .with_temporal(response_spec(history)),
    )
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

/// `InterventionResponse x {TemporalDag, TemporalCpdag, TemporalPag} x {explicit, accepted}`:
/// every class has a completion that adjusts for the confounder, so the published levels carry
/// the adjusted level 3 and each is the adjusted level or (for a class) the association of the
/// completion that does not adjust; the Pulse-native suite runs on each completion's own witness.
fn level(case: &Case) -> Result<Run, String> {
    let document: serde_json::Value = serde_json::from_str(CLASS_LEVEL_FIXTURE).unwrap();
    let class = case.graph_class();
    let base = match class {
        G::TemporalDag => Study::series(tdag_series()),
        G::TemporalCpdag => Study::series(level_class_series(false)),
        _ => Study::series(level_class_series(true)),
    };
    let builder = match class {
        G::TemporalDag if case.accepted() => base.graph(AcceptedGraph::temporal_dag(lag_graph())),
        G::TemporalDag => base.graph(lag_graph()),
        G::TemporalCpdag => attach!(base, level_tcpdag(), case.accepted()),
        _ => attach!(base, level_tpag(), case.accepted()),
    };
    let builder = builder
        .query(level_query(None))
        .inference(if case.bayesian() { bayesian(64) } else { InferenceMode::Frequentist })
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 13, move |case, result| {
        let label = case.label();
        let closed = |key: &str| document["closed_form"][key].as_f64().unwrap();
        let tolerance = |key: &str| document["tolerance"][key].as_f64().unwrap();
        let (adjusted_level, unadjusted) =
            (closed("adjusted_level"), closed("temporal_unadjusted"));
        let (adjusted_witness, witness_unadjusted) =
            (closed("adjusted_witness"), closed("temporal_witness_unadjusted"));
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
                    || (matches!(class, G::TemporalCpdag | G::TemporalPag)
                        && (level - unadjusted).abs() < level_tolerance),
                "{label}: level {level} is neither {adjusted_level} nor {unadjusted}"
            );
        }
        if case.suite() == RefuteSuite::None {
            return;
        }
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "refute.temporal_response.pulse_witness_state"),
            "{label}: the refute.temporal_response.pulse_witness_state disclosure"
        );
        let contract = &document["refuter_contract"];
        let inference = if case.bayesian() { "Bayesian" } else { "Frequentist" };
        let suite = if case.suite() == RefuteSuite::Cheap { "cheap" } else { "full" };
        for name in contract[inference]["temporal"][suite].as_array().unwrap() {
            let name = name.as_str().unwrap();
            assert!(
                result.refutations.iter().any(|report| report.refuter.as_ref() == name),
                "{label}: refuter {name} did not run"
            );
        }
        let listed = |key: &str, name: &str| {
            contract[key].as_array().unwrap().iter().any(|entry| entry.as_str() == Some(name))
        };
        // The refuters read each completion's own witness effect.
        let originals = [adjusted_witness, witness_unadjusted];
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

// ------------------------------------------------------------------------ level, graph posterior

/// `defect_t = 0.9 pressure_{t-1}` on uniform white-noise pressure: the law of
/// `bayesian/known_truth_mixtures` `temporal_effect`.
fn dbn_series(n: usize, seed: u64) -> TimeSeriesData {
    let mut pressure = vec![0.0; n];
    let mut defect = vec![0.0; n];
    let mut state = seed;
    for t in 0..n {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = (state >> 33) as f64 / (1u64 << 31) as f64;
        pressure[t] = u * 2.0 - 1.0;
        if t > 0 {
            defect[t] = 0.9 * pressure[t - 1];
        }
    }
    TimeSeriesData::from_f64_columns(
        [("pressure", pressure.as_slice()), ("defect", defect.as_slice())],
        1,
    )
    .unwrap()
}

/// Two `TemporalDag` atoms from the known-truth pin: the lag-one effect graph and an
/// autoregressive atom whose finite-history certification fails, so its posterior weight stays
/// unidentified.
fn mixture_dbn_posterior(pin: &serde_json::Value) -> GraphPosterior {
    let weights = floats(&pin["posterior_weights"]);
    let identified_c = pin["identified_atom"]["contemporaneous_mask"].as_u64().unwrap();
    let unidentified_c = pin["unidentified_atom"]["contemporaneous_mask"].as_u64().unwrap();
    let identified_l = pin["identified_atom"]["lag_mask"].as_u64().unwrap();
    let unidentified_l = pin["unidentified_atom"]["lag_mask"].as_u64().unwrap();
    let lagged = floats(&pin["lagged_edge_marginals"]);
    GraphPosterior::from_atoms(
        2,
        weights.clone(),
        vec![identified_c, unidentified_c],
        vec![0.0; 4],
        vec![0.0; 4],
        SamplingSummary {
            ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
            diagnostics: InferenceDiagnostics::analytic("known_truth_mixtures"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, lagged)
    .unwrap()
    .with_lag_masks(vec![identified_l, unidentified_l])
    .unwrap()
}

/// The law of `estimate/temporal_class_posterior_response_truth`
/// (`y_i = 1.4 t_{i-1} + 0.6 z_{i-1} + w_i`).
fn posterior_class_series() -> TimeSeriesData {
    let n = 48usize;
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for i in 0..n {
        let phase = f64::from(u32::try_from(i).unwrap()) * 0.37;
        z[i] = phase.sin();
        t[i] = f64::from(u8::from(phase.cos() > 0.0));
        if i > 0 {
            y[i] = 1.4 * t[i - 1] + 0.6 * z[i - 1] + 0.1 * (phase * 1.7).sin();
        }
    }
    TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap()
}

/// Every evaluated atom lies within tolerance of the known level; an identified-set envelope must
/// bracket it at both ends. A Bayesian atom adds four Monte-Carlo standard errors of its band.
fn assert_atoms_match_level(
    result: &StudyResult,
    level: &[f64],
    tolerance: f64,
    draws: Option<u32>,
    label: &str,
) {
    let mixture = result.structural_response.as_ref().expect("posterior response mixture");
    let mut checked = 0;
    for atom in mixture.atoms.iter().filter(|atom| atom.value.is_some()) {
        let bounds: Vec<(f64, f64)> = match atom.value.as_ref().unwrap() {
            ResponseValue::Surface { mean, .. } => mean.iter().map(|&m| (m, m)).collect(),
            ResponseValue::Scalar(value) => vec![(*value, *value)],
            ResponseValue::Envelope(envelope) => {
                envelope.lower.iter().zip(envelope.upper.iter()).map(|(&l, &u)| (l, u)).collect()
            }
            other => panic!("{label}: unexpected atom value {other:?}"),
        };
        assert_eq!(bounds.len(), level.len(), "{label}: cells");
        for (cell, &(lower, upper)) in bounds.iter().enumerate() {
            let monte_carlo = match (draws, atom.response.as_ref().map(|r| &r.uncertainty)) {
                (
                    Some(n_draws),
                    Some(ResponseUncertainty::PointwiseBand { lower: lo, upper: hi, .. }),
                ) => 4.0 * ((hi[cell] - lo[cell]) / (2.0 * 1.96)) / f64::from(n_draws).sqrt(),
                _ => 0.0,
            };
            let tolerance = tolerance + monte_carlo;
            assert!(
                (lower - level[cell]).abs() < tolerance && (upper - level[cell]).abs() < tolerance,
                "{label} cell {cell}: atom [{lower}, {upper}] vs level {} (tolerance {tolerance})",
                level[cell]
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "{label}: no evaluated atom to check");
}

/// `InterventionResponse x {TemporalDag, TemporalCpdag, TemporalPag} x graph_posterior`: each
/// evaluated atom publishes the known level at dose 1 (0.9 on the pressure law, the class
/// posterior's pinned level otherwise) and the unidentified atom's mass is the fixture's.
fn level_posterior(case: &Case) -> Result<Run, String> {
    let kind = atom_kind(case.graph_class()).ok_or_else(|| case.no_design())?;
    let draws: Option<u32> = case.bayesian().then_some(64);
    let inference = if case.bayesian() {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(64).prior_scale(1_000_000.0))
    } else {
        InferenceMode::Frequentist
    };
    let (builder, level, tolerance, unidentified): (StudyBuilder, Vec<f64>, f64, f64) = if kind
        == GraphPosteriorAtomKind::Dag
    {
        let pin: serde_json::Value = serde_json::from_str(include_str!(
                "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
            ))
            .unwrap();
        let temporal = &pin["temporal_effect"];
        let n = pinned_usize(&temporal["n"]);
        let seed = temporal["seed"].as_u64().unwrap();
        (
            Study::series(dbn_series(n, seed)).graph_posterior(mixture_dbn_posterior(temporal)),
            vec![0.9],
            temporal["effect_abs_tolerance"].as_f64().unwrap(),
            temporal["expected_unidentified_mass"].as_f64().unwrap(),
        )
    } else {
        let truth: serde_json::Value = serde_json::from_str(include_str!(
                "../../../../../assurance/verification/conformance/estimate/temporal_class_posterior_response_truth/expected.json"
            ))
            .unwrap();
        (
            Study::series(posterior_class_series()).graph_posterior(class_posterior(kind)),
            floats(&truth["horizon_1"]["level"]["set"]),
            0.1,
            0.0,
        )
    };
    let builder = builder.query(level_query(Some(1))).inference(inference).bootstrap_replicates(0);
    Ok(Run::new(builder, 211, move |case, result| {
        let label = case.label();
        assert_atoms_match_level(result, &level, tolerance, draws, &label);
        let mixture = result.structural_response.as_ref().unwrap();
        assert!(
            (mixture.unidentified_mass - unidentified).abs() < 1e-12,
            "{label}: unidentified mass {}",
            mixture.unidentified_mass
        );
        if case.suite() != RefuteSuite::None {
            assert!(
                !result.refutations.is_empty()
                    || result.diagnostics.iter().any(|d| {
                        d.code.as_ref() == "refute.dbn_posterior.intervention_pulse_suite"
                            || d.code.as_ref() == "refute.envelope.temporal_class_graph_posterior"
                    }),
                "{label}: the Pulse-native suite must run on the retained atoms"
            );
        }
    }))
}
