//! The derivative queries on a temporal DAG, CPDAG and PAG at one horizon: a supplied or accepted
//! lagged template, and a graph posterior over atoms of the class.
//!
//! The class of the lagged template `x(t-1), b(t-1) -> y(t), v(t)` has one completion, so the
//! Pulse witness of a class is that completion's. Two lag-one linear designs share the structural
//! law `y(t) = 3 + 2 x(t-1) + 0.5 b(t-1)`, `v(t) = 1 + x(t-1) - b(t-1)`:
//!
//! * validation none, fixed structure: the noise-free 80-step series of
//!   `assurance/verification/conformance/estimate/temporal_derivative` (a covariate `b`
//!   alternating, so `E[b] = 1/2`), the pinned slopes of `temporal_derivative_effect.rs` on the
//!   DAG and `temporal_class_point_queries.rs` on the CPDAG and PAG (a witness `r(t-1)` into the
//!   treatment makes every treatment-to-outcome edge visible in the PAG);
//! * validation cheap and full on a fixed structure, and every suite over a graph posterior: the
//!   400-step series with a deterministic near-Gaussian noise stream of
//!   `assurance/verification/conformance/estimate/temporal_derivative_refuter_states`, the refuter
//!   states of `temporal_derivative_refuter_known_truth.rs`,
//!   `temporal_class_derivative_known_truth.rs` and
//!   `temporal_graph_posterior_derivative_known_truth.rs`.
//!
//! The semi-elasticity is read on the log-treatment scale. The frequentist estimator is the
//! temporal g-computation and the Bayesian one the temporal Bayesian response.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "the deterministic fixture preserves its exact values and bounded setup"
)]

use std::sync::Arc;

use antecedent::support::SupportGraphClass as G;
use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study, StudyBuilder};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, IntervalMethod, Lag, ResponseFunctional,
    ResponseQuery, TemporalPolicy, TemporalResponseSpec, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_discovery::adjacency_mask::set_edge as set_class_edge;
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary,
};
use antecedent_graph::{NodeRef, TemporalCpdag, TemporalDag, TemporalPag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use serde_json::Value;

use super::derivative_common::{
    Key, assert_predictive_checks, assert_support_and_difference, number, numbers, published,
    report, require_temporal,
};
use crate::matrix_harness::{Case, Run};

fn refuter_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_derivative_refuter_states/expected.json"
    ))
    .expect("temporal_derivative_refuter_states fixture parses")
}

fn slope_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/temporal_derivative/expected.json"
    ))
    .expect("temporal_derivative fixture parses")
}

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// The noise-free 80-step series: `x = 1 + sin(.37 t)`, `b` alternating, `y(t)` and `v(t)` exact
/// linear in `x(t-1)` and `b(t-1)`; `r` is the witness of the PAG.
fn exact_series(witness: bool) -> TimeSeriesData {
    let n = 80;
    let mut x = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut w = vec![0.0; n];
    for t in 0..n {
        x[t] = 1.0 + ((t as f64) * 0.37).sin();
        b[t] = if t % 2 == 0 { 0.0 } else { 1.0 };
        if t > 0 {
            y[t] = 3.0 + 2.0 * x[t - 1] + 0.5 * b[t - 1];
            w[t] = 1.0 + x[t - 1] - b[t - 1];
        }
    }
    let r: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).cos()).collect();
    let mut columns: Vec<(&str, &[f64])> =
        vec![("x", x.as_slice()), ("b", b.as_slice()), ("y", y.as_slice()), ("v", w.as_slice())];
    if witness {
        columns.push(("r", r.as_slice()));
    }
    TimeSeriesData::from_f64_columns(columns, 1).unwrap()
}

/// The 400-step lag-one linear law with a deterministic near-Gaussian noise stream (twelve
/// uniforms of one 64-bit LCG stream minus six, drawn for `b`, `x`, then `y` and `v`).
fn noisy_series(witness: bool) -> TimeSeriesData {
    let n = 400;
    let mut state = 20_240_607_u64;
    let mut gauss = || {
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            sum += (state >> 11) as f64 / 9_007_199_254_740_992.0;
        }
        sum - 6.0
    };
    let mut x = vec![0.0; n];
    let mut b = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut w = vec![0.0; n];
    for t in 0..n {
        b[t] = if gauss() > 0.0 { 1.0 } else { 0.0 };
        x[t] = 1.0 + 0.8 * ((t as f64) * 0.37).sin() + 0.3 * gauss();
        if t > 0 {
            y[t] = 3.0 + 2.0 * x[t - 1] + 0.5 * b[t - 1] + 0.3 * gauss();
            w[t] = 1.0 + x[t - 1] - b[t - 1] + 0.3 * gauss();
        }
    }
    let r: Vec<f64> = (0..n).map(|t| ((t as f64) * 0.17).cos()).collect();
    let mut columns: Vec<(&str, &[f64])> =
        vec![("x", x.as_slice()), ("b", b.as_slice()), ("y", y.as_slice()), ("v", w.as_slice())];
    if witness {
        columns.push(("r", r.as_slice()));
    }
    TimeSeriesData::from_f64_columns(columns, 1).unwrap()
}

/// `x(t-1) -> y(t)`, `b(t-1) -> y(t)`, `x(t-1) -> v(t)`, `b(t-1) -> v(t)`.
fn template() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, v(0), Lag::from_raw(1)).unwrap();
    let b1 = ensure_lagged(&mut graph, v(1), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, v(2), Lag::CONTEMPORANEOUS).unwrap();
    let v0 = ensure_lagged(&mut graph, v(3), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(b1, y0).unwrap();
    graph.insert_directed(x1, v0).unwrap();
    graph.insert_directed(b1, v0).unwrap();
    graph
}

/// The lagged template as a PAG with no circles, plus a witness `r(t-1)` pointing into the
/// treatment and not adjacent to an outcome, so every treatment-to-outcome edge is visible.
fn directed_pag(dag: &TemporalDag) -> TemporalPag {
    let mut pag = TemporalPag::empty();
    let mut ids = Vec::new();
    for node in dag.nodes() {
        let NodeRef::Lagged { variable, lag } = *node else {
            panic!("temporal dag nodes are lagged");
        };
        ids.push(pag.add_lagged(variable, lag).unwrap());
    }
    for edge in dag.edges() {
        pag.insert_directed(ids[edge.a.as_usize()], ids[edge.b.as_usize()]).unwrap();
    }
    let r1 = pag.add_lagged(v(4), Lag::from_raw(1)).unwrap();
    let treatment = dag
        .nodes()
        .iter()
        .position(|node| {
            matches!(
                node,
                NodeRef::Lagged { variable, lag } if variable.raw() == 0 && *lag == Lag::from_raw(1)
            )
        })
        .unwrap();
    pag.insert_directed(r1, ids[treatment]).unwrap();
    pag
}

fn functional(key: Key, at: f64) -> ResponseFunctional {
    let point = |scale| ResponseFunctional::PointDerivative {
        outcome: v(2),
        treatment: v(0),
        at,
        order: 1,
        scale,
    };
    match key {
        Key::Point => point(DerivativeScale::Identity),
        Key::Elasticity => point(DerivativeScale::LogLog),
        Key::SemiTreatment => point(DerivativeScale::LogTreatment),
        Key::Average => ResponseFunctional::AverageDerivative {
            outcome: v(2),
            treatment: v(0),
            weighting: DerivativeWeighting::Observed,
        },
        Key::Jacobian => ResponseFunctional::Jacobian {
            outcomes: Arc::from([v(2), v(3)]),
            treatments: Arc::from([v(0), v(1)]),
            at: Arc::from([at, 1.0]),
            scale: DerivativeScale::Identity,
        },
        Key::Directional => ResponseFunctional::DirectionalDerivative {
            outcomes: Arc::from([v(2), v(3)]),
            treatments: Arc::from([v(0), v(1)]),
            at: Arc::from([at, 1.0]),
            direction: Arc::from([1.0, 2.0]),
        },
    }
}

/// Whether the unit-step difference of the levels applies (an identity-scale first derivative or
/// the Jacobian).
const fn has_difference(key: Key) -> bool {
    matches!(key, Key::Point | Key::Average | Key::Jacobian)
}

/// The series study of a functional at the horizon-one Pulse policy.
fn series_study(data: TimeSeriesData, functional: ResponseFunctional) -> StudyBuilder {
    let query = ResponseQuery::new(functional)
        .with_temporal(TemporalResponseSpec::new([1], TemporalPolicy::pulse(-1), Some(1)).unwrap());
    Study::series(data).query(CausalQuery::Response(query))
}

/// The class's lagged template on a fixed structure.
fn bind(builder: StudyBuilder, case: &Case) -> Result<StudyBuilder, String> {
    macro_rules! with {
        ($graph:expr) => {
            if case.accepted() {
                builder.graph(AcceptedGraph::from($graph))
            } else {
                builder.graph($graph)
            }
        };
    }
    Ok(match case.graph_class() {
        G::TemporalDag => with!(template()),
        G::TemporalCpdag => with!(TemporalCpdag::from_temporal_dag(&template())),
        G::TemporalPag => with!(directed_pag(&template())),
        _ => return Err(case.no_design()),
    })
}

const BASE: usize = 4;
/// `x(t-1) -> y(t)`, `b(t-1) -> y(t)`, `x(t-1) -> v(t)`, `b(t-1) -> v(t)` over the columns
/// `x, b, y, v`.
const LAGGED: [(usize, usize); 4] = [(0, 2), (1, 2), (0, 3), (1, 3)];

fn lag_bit(n: usize, from: usize, to: usize) -> u64 {
    1_u64 << (from * n + to)
}

/// A `TemporalDag` posterior of one template: its lagged edges and no contemporaneous edge, so
/// the contemporaneous mask is empty.
fn dbn_posterior() -> GraphPosterior {
    let n = BASE;
    let adjacency: Vec<u64> = vec![0];
    let lag_masks: Vec<u64> =
        vec![LAGGED.iter().fold(0_u64, |mask, &(f, to)| mask | lag_bit(n, f, to))];
    let cell = n * n;
    GraphPosterior::new(
        n,
        vec![1.0],
        adjacency,
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_graph_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(lag_masks)
    .unwrap()
}

/// One class atom (a `TemporalCpdag`, or a `TemporalPag` with a witness `r` into the treatment).
fn class_posterior(pag: bool) -> GraphPosterior {
    let n = if pag { BASE + 1 } else { BASE };
    let lag_mask = LAGGED.iter().fold(0_u64, |mask, &(f, to)| mask | lag_bit(n, f, to));
    let mut adjacency = AdjacencyMask::EMPTY;
    if pag {
        adjacency = set_class_edge(adjacency, n, BASE, 0, true);
    }
    let cell = n * n;
    GraphPosterior::from_atoms(
        n,
        vec![1.0],
        vec![adjacency],
        vec![0.0; cell],
        vec![0.0; cell],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("temporal_class_posterior_derivative"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(if pag { GraphPosteriorAtomKind::Pag } else { GraphPosteriorAtomKind::Cpdag })
    .with_lagged_marginals(1, vec![0.0; cell])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap()
}

/// The noise-free series on a fixed structure, no refuters: every published component within
/// the measured band of the pinned slope, the linear-derivative diagnostic, and the interval the
/// inference mode publishes on the DAG.
fn exact(case: &Case, key: Key) -> Result<Run, String> {
    let dag = case.graph_class() == G::TemporalDag;
    let pag = case.graph_class() == G::TemporalPag;
    let pin = slope_pin();
    let builder = bind(series_study(exact_series(pag), functional(key, 2.0)), case)?;
    let builder = if case.bayesian() {
        builder.inference(InferenceMode::Bayesian(
            BayesianConfig::conjugate().prior_scale(1_000.0).n_draws(8),
        ))
    } else {
        builder
    };
    let truths = numbers(&pin, key.pin());
    // Per-key tolerances at about three times the deviation observed over both inference modes
    // and both graph inputs on the DAG: the kernel-weighted local slope of the single treatment
    // reads 2.0033 (a 0.0033 local-confounding term of the alternating covariate; the
    // elasticity and log-scale readings inherit it), while the multivariate Jacobian and
    // directional derivatives are exact least-squares coefficients of this noiseless linear
    // series. A class's completion-weighted mean keeps the 0.02 band the class test observes.
    let tolerance = if dag {
        match key {
            Key::Point | Key::Average => 0.01,
            Key::SemiTreatment => 0.02,
            Key::Elasticity => 0.003,
            Key::Jacobian | Key::Directional => 1e-9,
        }
    } else {
        number(&pin, "tolerance").min(0.02)
    };
    Ok(Run::new(builder, 11, move |case, result| {
        let label = case.label();
        let got = published(result, &label);
        assert_eq!(got.len(), truths.len(), "{label}");
        for (got, want) in got.iter().zip(&truths) {
            assert!((got - want).abs() < tolerance, "{label}: {got} != {want}");
        }
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.code.as_ref() == "estimate.temporal.linear_derivative"),
            "{label}"
        );
        assert!(result.posterior.is_none(), "{label}");
        assert!(result.refutations.is_empty(), "{label}");
        if dag {
            // Bayesian: the credible band of the joint slope-posterior draws. Frequentist: the
            // shared circular-block band, withheld when this exact-fit series leaves the
            // replicates without spread.
            let method = result.interval().as_ref().map(|binding| binding.method);
            if case.bayesian() {
                assert_eq!(method, Some(IntervalMethod::PosteriorQuantile), "{label}");
            } else {
                assert!(
                    matches!(method, Some(IntervalMethod::CircularBlockSe | IntervalMethod::None)),
                    "{label}: {method:?}"
                );
            }
        }
    }))
}

/// The noisy series under the cheap or full suite, on a fixed structure or over a graph
/// posterior of the class: the published value within the fixture's band of the closed form and
/// every refuter state of the clean design.
fn refuted(case: &Case, key: Key) -> Result<Run, String> {
    let class = case.graph_class();
    let pin = refuter_pin();
    let at = number(&pin, "at");
    let pag = class == G::TemporalPag;
    let (builder, seed, floor) = if case.graph_posterior() {
        let gp = match class {
            G::TemporalDag => dbn_posterior(),
            G::TemporalCpdag => class_posterior(false),
            G::TemporalPag => class_posterior(true),
            _ => return Err(case.no_design()),
        };
        (series_study(noisy_series(pag), functional(key, at)).graph_posterior(gp), 821, 0.15)
    } else {
        // The class tests carry the witness column on the CPDAG as well; the DAG's has none.
        let data = noisy_series(class != G::TemporalDag);
        (bind(series_study(data, functional(key, at)), case)?, 812, 0.1)
    };
    let draws = if case.graph_posterior() { 99 } else { 24 };
    let builder = builder.bootstrap_replicates(0).inference(if case.bayesian() {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws))
    } else {
        InferenceMode::Frequentist
    });
    let truths = numbers(&pin, key.pin());
    let value_band = number(&pin, "value_relative_tolerance");
    let difference_band = number(&pin, "finite_difference_relative_tolerance");
    let slope = number(&pin, "point");
    Ok(Run::new(builder, seed, move |case, result| {
        let label = case.label();
        let suite = case.suite();
        if case.graph_posterior() {
            assert_eq!(
                result.logical_plan.estimator.as_deref(),
                Some(case.estimator.as_str()),
                "{label}"
            );
            if let (Some(mixture), G::TemporalDag) =
                (result.structural_response.as_ref(), case.graph_class())
            {
                assert!((mixture.identified_mass - 1.0).abs() < 1e-9, "{label}");
            }
        }
        let values = published(result, &label);
        assert_eq!(values.len(), truths.len(), "{label}");
        for (value, truth) in values.iter().zip(&truths) {
            let band = (value_band * truth.abs()).max(floor);
            assert!(
                (value - truth).abs() <= band,
                "{label}: published {value} vs closed-form {truth}"
            );
        }
        if suite == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        assert_support_and_difference(result, &label, has_difference(key), slope, difference_band);
        for name in ["placebo.treatment", "data.subset"] {
            let check = report(result, name);
            assert_eq!(check.is_some(), suite == RefuteSuite::Full, "{label}: {name}");
            if let Some(check) = check {
                assert!(check.passed, "{label}: {name}: {:?}", check.failure_condition);
            }
        }
        if case.bayesian() {
            assert_predictive_checks(result, &label, suite, false, true);
        } else if suite == RefuteSuite::Full {
            let stability = report(result, "bootstrap.ci_coverage")
                .unwrap_or_else(|| panic!("{label}: no circular-block stability"));
            assert!(stability.passed, "{label}");
        }
    }))
}

/// The derivative cases of the temporal DAG, CPDAG and PAG classes.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let key = Key::of(case.query()).ok_or_else(|| case.no_design())?;
    require_temporal(case)?;
    // A posterior of every suite, and a fixed structure under the cheap and full suites, read
    // the noisy series; a fixed structure without refuters reads the exact one.
    if case.graph_posterior() || case.suite() != RefuteSuite::None {
        refuted(case, key)
    } else {
        exact(case, key)
    }
}
