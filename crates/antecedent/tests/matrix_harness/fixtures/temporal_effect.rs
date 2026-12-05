//! Pulse and sustained effects of a stationary temporal template, on a `TemporalDag`,
//! `TemporalCpdag` and `TemporalPag`.
//!
//! The case's estimator and structure pick the design:
//!
//! * a supplied or accepted `TemporalDag` ([`dag`], one design per estimator) and a supplied or
//!   accepted `TemporalCpdag` or `TemporalPag` ([`class`], the completions of the class mixed);
//! * a graph posterior over atoms of the class: the lag-one law of
//!   `assurance/verification/conformance/bayesian/known_truth_mixtures` (`defect_t = 0.9
//!   pressure_(t-1)`, effect 0.9, the autoregressive atom's mass unidentified at 0.3) and, for
//!   the PAG atoms that need a visibility witness, the least-squares slope implied by
//!   `y_t = 1.4 t_(t-1) + w_t`, factored from `temporal_class_posterior_known_truth.rs` and
//!   `manufacturing_temporal.rs`;
//! * `temporal.sequential.gcomp` on a multi-step sustained schedule, on every class and
//!   structure: `y_t = 1 + 2 x_(t-1) + 3 x_(t-2) + 0.5 w_t`, whose effect over lags `-2..-1` is
//!   `2 + 3 = 5`, from `temporal_sequential_gcomp_multistep_known_truth.rs`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "test scaffolding builds deterministic series and compares closed-form constants"
)]

#[path = "temporal_effect_class.rs"]
mod class;
#[path = "temporal_effect_dag.rs"]
mod dag;

use antecedent::support::{SupportGraphClass as G, SupportQuery as Q};
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, RefuteSuite, Study, StudyBuilder,
    StudyResult,
};
use antecedent_core::{CausalQuery, Lag, TemporalEffectQuery, TemporalPolicy, VariableId};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge;
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;

use crate::matrix_harness::{Case, Run};

/// The pulse and sustained cases of a class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    if !matches!(case.query(), Q::PulseEffect | Q::SustainedEffect) {
        return Err(case.no_design());
    }
    if case.estimator == EstimatorId::TemporalSequentialGcomp {
        return if case.query() == Q::SustainedEffect {
            Ok(sequential(case))
        } else {
            Err(case.no_design())
        };
    }
    if case.graph_posterior() {
        return posterior(case);
    }
    match case.graph_class() {
        G::TemporalDag => dag::prepare(case),
        G::TemporalCpdag | G::TemporalPag => class::prepare(case),
        _ => Err(case.no_design()),
    }
}

fn var(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

// ---------------------------------------------------------------------------
// A graph posterior over atoms of the class.
// ---------------------------------------------------------------------------

fn mixtures() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/bayesian/known_truth_mixtures/expected.json"
    ))
    .unwrap()
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1u64 << (from * n + to)
}

fn sampling(weights: &[f64]) -> SamplingSummary {
    SamplingSummary {
        ess: 1.0 / weights.iter().map(|w| w * w).sum::<f64>(),
        diagnostics: InferenceDiagnostics::analytic("temporal_class_posterior_known_truth"),
        rejected_invalid: 0,
    }
}

/// `pressure` iid uniform on [-1, 1], `defect_t = 0.9 pressure_{t-1}` (fixture generator).
fn pressure_defect_series(pin: &serde_json::Value) -> TimeSeriesData {
    let n = usize::try_from(pin["n"].as_u64().unwrap()).unwrap();
    let mut state = pin["seed"].as_u64().unwrap();
    let mut pressure = vec![0.0; n];
    let mut defect = vec![0.0; n];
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

/// Structural coefficient of the PAG series: `y_t = PAG_COEFFICIENT t_{t-1} + w_t`.
const PAG_COEFFICIENT: f64 = 1.4;

/// `t` iid uniform on [-1, 1], `z` a distractor, `y_t = 1.4 t_{t-1} + 0.1 sin(1.7 s)` on 400 rows.
/// Returns the series, the exact least-squares slope of `y_t` on `t_{t-1}` implied by the
/// structural equation, `1.4 + cov(t_{t-1}, w) / var(t_{t-1})` (the atom keeps only
/// `t@-1 -> y`, so the identified adjustment is empty and the estimator is that slope), and a
/// Bayesian tolerance `5 * sigma_w / (sqrt(n) sd_x) / sqrt(draws) + 1e-3` derived from the
/// slope's sampling sd and the draw count.
fn pag_series(draws: usize) -> (TimeSeriesData, f64, f64) {
    let n = 400usize;
    let mut state = 12_345u64;
    let (mut t, mut y, mut z, mut w) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        t[i] = ((state >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0;
        z[i] = (i as f64 * 0.37).sin();
        w[i] = 0.1 * (i as f64 * 0.37 * 1.7).sin();
        if i > 0 {
            y[i] = PAG_COEFFICIENT * t[i - 1] + w[i];
        }
    }
    let rows = n - 1;
    let x: Vec<f64> = (0..rows).map(|i| t[i]).collect();
    let noise: Vec<f64> = (1..n).map(|i| w[i]).collect();
    let m = rows as f64;
    let (mx, mw) = (x.iter().sum::<f64>() / m, noise.iter().sum::<f64>() / m);
    let var_x = x.iter().map(|v| (v - mx).powi(2)).sum::<f64>() / m;
    let cov_xw = x.iter().zip(&noise).map(|(a, b)| (a - mx) * (b - mw)).sum::<f64>() / m;
    let var_w = noise.iter().map(|v| (v - mw).powi(2)).sum::<f64>() / m;
    let slope = PAG_COEFFICIENT + cov_xw / var_x;
    let sd_slope = (var_w / (m * var_x)).sqrt();
    let tolerance = 5.0 * sd_slope / (draws as f64).sqrt() + 1e-3;
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
        1,
    )
    .unwrap();
    (data, slope, tolerance)
}

fn visible_pag_contemp() -> u64 {
    // z -> t and z -> y at lag 0: unfolding puts an arrowhead into t@-1 (a visibility witness).
    set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true)
        .to_word()
        .expect("a three-variable graph fits one word")
}

/// Atoms read from the fixture's masks: the identified lag-one graph and the autoregressive
/// graph that stays unidentified (`NotCertified`).
fn fixture_posterior(
    kind: Option<GraphPosteriorAtomKind>,
    pin: &serde_json::Value,
    variables: usize,
) -> GraphPosterior {
    let weights = floats(&pin["posterior_weights"]);
    let contemporaneous = [
        pin["identified_atom"]["contemporaneous_mask"].as_u64().unwrap(),
        pin["unidentified_atom"]["contemporaneous_mask"].as_u64().unwrap(),
    ];
    let lags = [
        pin["identified_atom"]["lag_mask"].as_u64().unwrap(),
        pin["unidentified_atom"]["lag_mask"].as_u64().unwrap(),
    ];
    let cells = variables * variables;
    let mut posterior = GraphPosterior::from_atoms(
        variables,
        weights.clone(),
        contemporaneous.to_vec(),
        vec![0.0; cells],
        vec![0.0; cells],
        sampling(&weights),
    )
    .unwrap();
    if let Some(kind) = kind {
        posterior = posterior.with_atom_kind(kind);
    }
    posterior
        .with_lagged_marginals(1, floats(&pin["lagged_edge_marginals"]))
        .unwrap()
        .with_lag_masks(lags.to_vec())
        .unwrap()
}

fn pag_posterior(weights: &[f64]) -> GraphPosterior {
    let identified = lag_bit(3, 0, 1);
    let autoregressive = identified | lag_bit(3, 0, 0);
    GraphPosterior::from_atoms(
        3,
        weights.to_vec(),
        vec![visible_pag_contemp(), visible_pag_contemp()],
        vec![0.0; 9],
        vec![0.0; 9],
        sampling(weights),
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_lagged_marginals(1, vec![0.0; 9])
    .unwrap()
    .with_lag_masks(vec![identified, autoregressive])
    .unwrap()
}

fn pulse() -> TemporalEffectQuery {
    TemporalEffectQuery::pulse(var(0), var(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
}

fn sustained() -> TemporalEffectQuery {
    TemporalEffectQuery::sustained(var(0), var(1), 0, 1.0)
        .with_policy(TemporalPolicy::sustained(-1, -1))
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
}

const POSTERIOR_DRAWS: usize = 64;

fn bayes(draws: usize) -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws).prior_scale(1_000_000.0))
}

/// The unidentified mass a result states: on its structural mixture, or for a Bayesian result
/// that publishes the mixed posterior, on the posterior (`manufacturing_temporal.rs`).
fn unidentified_mass(result: &StudyResult) -> f64 {
    match (result.structural_response.as_ref(), result.posterior.as_ref()) {
        (Some(mixture), _) => mixture.unidentified_mass,
        (None, Some(posterior)) => posterior.unidentified_mass,
        (None, None) => panic!("neither a structural mixture nor a posterior states the mass"),
    }
}

fn posterior(case: &Case) -> Result<Run, String> {
    let (frequentist, bayesian) = match (case.bayesian(), case.estimator) {
        (false, EstimatorId::TemporalLinearAdjustment) => (true, false),
        (true, EstimatorId::BayesianTemporalGcomp) => (false, true),
        _ => return Err(case.no_design()),
    };
    debug_assert_ne!(frequentist, bayesian);
    let fixture = mixtures();
    let pin = &fixture["temporal_effect"];
    let weights = floats(&pin["posterior_weights"]);
    let query = if case.query() == Q::SustainedEffect { sustained() } else { pulse() };
    let inference = if bayesian { bayes(POSTERIOR_DRAWS) } else { InferenceMode::Frequentist };
    let (data, gp) = match case.graph_class() {
        // The DAG-atom posterior on a series runs the `TemporalDag` cell.
        G::TemporalDag => (pressure_defect_series(pin), fixture_posterior(None, pin, 2)),
        G::TemporalCpdag => (
            pressure_defect_series(pin),
            fixture_posterior(Some(GraphPosteriorAtomKind::Cpdag), pin, 2),
        ),
        G::TemporalPag => (pag_series(POSTERIOR_DRAWS).0, pag_posterior(&weights)),
        _ => return Err(case.no_design()),
    };
    let builder = Study::series(data)
        .graph_posterior(gp)
        .query(CausalQuery::TemporalEffect(query))
        .inference(inference)
        .bootstrap_replicates(0);
    Ok(Run::new(builder, 1, move |case, result| {
        let fixture = mixtures();
        let pin = &fixture["temporal_effect"];
        let unidentified_truth = pin["expected_unidentified_mass"].as_f64().unwrap();
        let (truth, band) = if case.graph_class() == G::TemporalPag {
            // The least-squares slope implied by the structural equation.
            let (_, slope, bayes_tolerance) = pag_series(POSTERIOR_DRAWS);
            (slope, if bayesian { bayes_tolerance } else { 1e-6 })
        } else {
            // The structural coefficient of the lag-one law.
            (
                pin["expected_effect_given_identified"].as_f64().unwrap(),
                pin["effect_abs_tolerance"].as_f64().unwrap(),
            )
        };
        let ate = result.estimate().as_effect().unwrap().ate;
        assert!((ate - truth).abs() < band, "{:?}: {ate} vs {truth}", case.graph_class());
        assert!(
            (unidentified_mass(result) - unidentified_truth).abs() < 1e-12,
            "unidentified mass"
        );
        if case.graph_class() == G::TemporalDag && case.suite() != RefuteSuite::None {
            // The refuters mix across the contributing atoms.
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.code.as_ref() == "refute.envelope.effect_mixture"),
                "cheap and full must mix effect refuters across contributing atoms"
            );
            if bayesian {
                assert!(!result.predictive_checks.is_empty());
                if case.suite() == RefuteSuite::Full {
                    assert!(result.posterior.as_ref().unwrap().prior_sensitivity.is_some());
                }
            }
        }
    }))
}

// ---------------------------------------------------------------------------
// temporal.sequential.gcomp on a multi-step sustained schedule.
// ---------------------------------------------------------------------------

const TRUTH: f64 = 5.0;
const FREQUENTIST_TOLERANCE: f64 = 1e-8;
const BAYESIAN_BOUND: f64 = 0.02;

/// Columns `x, y, w, r`. The binary treatment cycles `0, 0, 1`, the binary modifier
/// alternates, and `r`, the cause of the treatment that gives a PAG its visible edges, is a
/// nuisance cycle; the modifier does not interact with the treatment. The frequentist series is
/// noise-free; the Bayesian one carries a deterministic period-5 disturbance of amplitude 0.02
/// that keeps the residual variance positive.
fn sequential_series(disturbance: f64) -> TimeSeriesData {
    let n = 120usize;
    let x = (0..n).map(|i| if i % 3 == 2 { 1.0 } else { 0.0 }).collect::<Vec<_>>();
    let w = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect::<Vec<_>>();
    let r = (0..n).map(|i| [0.0, 1.0, 2.0, -1.0, 0.0, 3.0, -2.0][i % 7]).collect::<Vec<_>>();
    let pattern = [1.0, -1.0, 0.5, -0.5, 0.0];
    let y = (0..n)
        .map(|i| {
            1.0 + 2.0 * i.checked_sub(1).map_or(0.0, |j| x[j])
                + 3.0 * i.checked_sub(2).map_or(0.0, |j| x[j])
                + 0.5 * w[i]
                + disturbance * pattern[i % 5]
        })
        .collect::<Vec<_>>();
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice()), ("r", r.as_slice())],
        1,
    )
    .unwrap()
}

/// `r_{t-1} -> x_{t-1}`, `r_{t-2} -> x_{t-2}`, `x_{t-1} -> y_t`, `x_{t-2} -> y_t`, `w_t -> y_t`.
fn sequential_dag() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let r1 = ensure_lagged(&mut graph, var(3), Lag::from_raw(1)).unwrap();
    let r2 = ensure_lagged(&mut graph, var(3), Lag::from_raw(2)).unwrap();
    let x1 = ensure_lagged(&mut graph, var(0), Lag::from_raw(1)).unwrap();
    let x2 = ensure_lagged(&mut graph, var(0), Lag::from_raw(2)).unwrap();
    let y0 = ensure_lagged(&mut graph, var(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = ensure_lagged(&mut graph, var(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(r1, x1).unwrap();
    graph.insert_directed(r2, x2).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(x2, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

/// The same edges; an arrowhead into each treatment lag makes `x -> y` visible.
fn sequential_pag() -> TemporalPag {
    let mut graph = TemporalPag::empty();
    let r1 = graph.add_lagged(var(3), Lag::from_raw(1)).unwrap();
    let r2 = graph.add_lagged(var(3), Lag::from_raw(2)).unwrap();
    let x1 = graph.add_lagged(var(0), Lag::from_raw(1)).unwrap();
    let x2 = graph.add_lagged(var(0), Lag::from_raw(2)).unwrap();
    let y0 = graph.add_lagged(var(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(var(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(r1, x1).unwrap();
    graph.insert_directed(r2, x2).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(x2, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

/// One-atom posterior over `(x, y, w, r)`: `w_t -> y_t`, `r_t -> x_t` and the lag-1 and lag-2
/// edges `x -> y`.
fn sequential_posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let n = 4;
    let contemporaneous =
        set_edge(set_edge(0, n, 2, 1, true), n, 3, 0, true).to_word().expect("one word");
    // Lag `l` edge `from -> to` is bit `(l - 1) * 16 + from * 4 + to`.
    let mask = (1_u64 << 1) | (1_u64 << 17);
    let mut marginals = vec![0.0; 2 * n * n];
    marginals[1] = 1.0;
    marginals[17] = 1.0;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![contemporaneous],
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("sequential_multistep_known_truth"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(2, marginals)
    .unwrap()
    .with_lag_masks(vec![mask])
    .unwrap()
}

fn sequential_query() -> CausalQuery {
    CausalQuery::TemporalEffect(
        TemporalEffectQuery::sustained(var(0), var(1), 0, 1.0)
            .with_policy(TemporalPolicy::sustained(-2, -1)),
    )
}

/// Posterior mean for a Bayesian result, else the point estimate, else the identified envelope.
fn ends(result: &StudyResult, bayesian: bool) -> (f64, f64) {
    if bayesian
        && let Some(posterior) = &result.posterior
        && let Some(column) = posterior.effect_column()
    {
        let mean = posterior.summaries.mean[column];
        return (mean, mean);
    }
    let ate = result.estimate().as_effect().unwrap().ate;
    if ate.is_finite() {
        return (ate, ate);
    }
    let set = result
        .structural_response
        .as_ref()
        .and_then(|mixture| mixture.identified_set.as_ref())
        .expect("an identified set");
    (set.lower[0], set.upper[0])
}

fn sequential(case: &Case) -> Run {
    let (data, tolerance) = if case.bayesian() {
        (sequential_series(0.02), BAYESIAN_BOUND)
    } else {
        (sequential_series(0.0), FREQUENTIST_TOLERANCE)
    };
    let inference = if case.bayesian() {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(100).prior_scale(1_000.0))
    } else {
        InferenceMode::Frequentist
    };
    let base: StudyBuilder = Study::series(data);
    let builder = if case.graph_posterior() {
        base.graph_posterior(sequential_posterior(match case.graph_class() {
            G::TemporalCpdag => GraphPosteriorAtomKind::Cpdag,
            G::TemporalPag => GraphPosteriorAtomKind::Pag,
            _ => GraphPosteriorAtomKind::Dag,
        }))
    } else {
        match (case.graph_class(), case.accepted()) {
            (G::TemporalDag, false) => base.graph(sequential_dag()),
            (G::TemporalDag, true) => base.graph(AcceptedGraph::from(sequential_dag())),
            (G::TemporalCpdag, false) => {
                base.graph(TemporalCpdag::from_temporal_dag(&sequential_dag()))
            }
            (G::TemporalCpdag, true) => {
                base.graph(AcceptedGraph::from(TemporalCpdag::from_temporal_dag(&sequential_dag())))
            }
            (_, false) => base.graph(sequential_pag()),
            (_, true) => base.graph(AcceptedGraph::temporal_pag(sequential_pag())),
        }
    };
    let builder = builder
        .query(sequential_query())
        .estimator(EstimatorId::TemporalSequentialGcomp)
        .inference(inference)
        .bootstrap_replicates(0);
    Run::new(builder, 31, move |case, result| {
        assert!(!result.logical_plan.plan_id.is_empty(), "the result names its logical plan");
        let (low, high) = ends(result, case.bayesian());
        assert!(
            (low - TRUTH).abs() < tolerance && (high - TRUTH).abs() < tolerance,
            "value [{low}, {high}] vs {TRUTH}"
        );
    })
}
