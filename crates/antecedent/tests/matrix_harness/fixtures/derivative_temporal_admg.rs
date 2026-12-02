//! The derivative queries on a supplied or accepted temporal ADMG at one horizon, and over a
//! graph posterior of temporal ADMG atoms.
//!
//! The series is the confounded lag-one law of
//! `assurance/verification/conformance/response/temporal_admg_derivative_states`: the observed
//! confounder `z(t-1)` separates the treatment `x(t-1)` from the latent cause of `w(t-1)` and
//! `y(t)`, so the structural slope is the coefficient of `x(t-1)` in the regression of `y(t)` on
//! `(1, x(t-1), z(t-1), w(t-1))`, which the fixture's reference solves in exact rational
//! arithmetic. The published value is compared with the fixture and never with the confounded
//! slope; the refuter states are those of `temporal_admg_derivative_known_truth.rs` (support, the
//! unit-step difference of the identified levels, the sensitivity reports, Bayesian predictive
//! checks and prior sensitivity). A fixed structure runs the lagged template on the series with
//! the temporal response estimator of its inference mode; a graph posterior over temporal ADMG
//! atoms reads the contemporaneous projection on a table, the design of
//! `class_graph_posterior_derivative_known_truth.rs`.
//!
//! The semi-elasticity is read on the log-treatment scale.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "test scaffolding builds small fixtures and one scenario is kept in one body"
)]

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, EstimatorSpec, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, DerivativeScale, DerivativeWeighting, Lag, ResponseFunctional as F, ResponseQuery,
    TemporalPolicy, TemporalResponseSpec, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::TemporalAdmg;
use serde_json::Value;

use super::derivative_class;
use super::derivative_common::{
    Key, assert_predictive_checks, assert_support_and_difference, number, published, report,
    require_temporal,
};
use crate::matrix_harness::{Case, Run};

const N: usize = 600;
const X: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;
const W: u32 = 3;

fn pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/temporal_admg_derivative_states/expected.json"
    ))
    .expect("temporal_admg_derivative_states fixture parses")
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

/// `w = sin(1.7 t + .3) + .8 l`, `z = cos(.41 t) + .5 w`, `x = 2 + .6 z + sin(.71 t) + .2 cos(.13
/// t)`, `y(t) = 5 + 2 x(t-1) + 3 z(t-1) + .7 l(t-1) + .5 e` with the latent `l = cos(.77 t + 2)`
/// and `e` the sum of twelve uniforms of one 64-bit LCG stream minus six, one draw per `t >= 1`.
/// Returns the columns `x, y, z, w` as a series.
fn series() -> TimeSeriesData {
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
    let mut x = vec![0.0; N];
    let mut y = vec![0.0; N];
    let mut z = vec![0.0; N];
    let mut w = vec![0.0; N];
    let mut latent = vec![0.0; N];
    for t in 0..N {
        let clock = t as f64;
        latent[t] = (clock * 0.77 + 2.0).cos();
        w[t] = (clock * 1.7 + 0.3).sin() + 0.8 * latent[t];
        z[t] = (clock * 0.41).cos() + 0.5 * w[t];
        x[t] = 2.0 + 0.6 * z[t] + (clock * 0.71).sin() + 0.2 * (clock * 0.13).cos();
    }
    for t in 1..N {
        y[t] = 5.0 + 2.0 * x[t - 1] + 3.0 * z[t - 1] + 0.7 * latent[t - 1] + 0.5 * gauss();
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

/// `z(t-1) -> x(t-1)`, `z(t-1) -> y(t)`, `x(t-1) -> y(t)`, `w(t-1) -> z(t-1)` and a latent common
/// cause of `w(t-1)` and `y(t)`.
fn template() -> TemporalAdmg {
    let mut graph = TemporalAdmg::empty();
    let x1 = graph.add_lagged(v(X), Lag::from_raw(1)).unwrap();
    let z1 = graph.add_lagged(v(Z), Lag::from_raw(1)).unwrap();
    let w1 = graph.add_lagged(v(W), Lag::from_raw(1)).unwrap();
    let y0 = graph.add_lagged(v(Y), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(z1, x1).unwrap();
    graph.insert_directed(z1, y0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w1, z1).unwrap();
    graph.insert_bidirected(w1, y0).unwrap();
    graph
}

fn point(scale: DerivativeScale, at: f64) -> F {
    F::PointDerivative { outcome: v(Y), treatment: v(X), at, order: 1, scale }
}

fn functional(key: Key, at: f64) -> F {
    match key {
        Key::Point => point(DerivativeScale::Identity, at),
        Key::Elasticity => point(DerivativeScale::LogLog, at),
        Key::SemiTreatment => point(DerivativeScale::LogTreatment, at),
        Key::Average => F::AverageDerivative {
            outcome: v(Y),
            treatment: v(X),
            weighting: DerivativeWeighting::Observed,
        },
        Key::Jacobian => F::Jacobian {
            outcomes: Arc::from([v(Y)]),
            treatments: Arc::from([v(X)]),
            at: Arc::from([at]),
            scale: DerivativeScale::Identity,
        },
        Key::Directional => F::DirectionalDerivative {
            outcomes: Arc::from([v(Y)]),
            treatments: Arc::from([v(X)]),
            at: Arc::from([at]),
            direction: Arc::from([1.0]),
        },
    }
}

/// The derivative cases of the temporal ADMG class.
///
/// On a fixed structure the lagged template is answered by the temporal response estimator of the
/// inference mode. The functional's static response estimator, which the recipe also admits, runs
/// on the contemporaneous projection ([`prepare_projection`]).
pub fn prepare(case: &Case) -> Result<Run, String> {
    if case.graph_posterior() {
        return derivative_class::prepare_posterior(case);
    }
    let key = Key::of(case.query()).ok_or_else(|| case.no_design())?;
    if case.estimator == key.static_estimator() {
        return Ok(prepare_projection(case, key));
    }
    require_temporal(case)?;
    let pin = pin();
    let slope = number(&pin, "slope_y");
    let truths = match key {
        Key::Elasticity => vec![number(&pin, "elasticity")],
        Key::SemiTreatment => vec![number(&pin, "semi_treatment")],
        _ => vec![slope],
    };
    let query = ResponseQuery::new(functional(key, number(&pin, "at"))).with_temporal(
        TemporalResponseSpec::new(vec![1_u32], TemporalPolicy::pulse(-1), None).unwrap(),
    );
    let builder = Study::series(series()).query(CausalQuery::Response(query));
    let builder = if case.accepted() {
        builder.graph(AcceptedGraph::from(template()))
    } else {
        builder.graph(template())
    };
    let builder = builder.bootstrap_replicates(12).inference(if case.bayesian() {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(24))
    } else {
        InferenceMode::Frequentist
    });
    let band = number(&pin, "value_relative_tolerance");
    let difference_band = number(&pin, "finite_difference_relative_tolerance");
    let confounded = number(&pin, "naive_y");
    Ok(Run::new(builder, 816, move |case, result| {
        let label = case.label();
        let suite = case.suite();
        let values = published(result, &label);
        assert_eq!(values.len(), truths.len(), "{label}");
        for (value, truth) in values.iter().zip(&truths) {
            assert!(
                (value - truth).abs() <= (band * truth.abs()).max(0.1),
                "{label}: published {value} vs fixture {truth}"
            );
        }
        // The confounded slope is not what a route publishes.
        if matches!(key, Key::Point | Key::Average) {
            assert!((values[0] - confounded).abs() > 0.3, "{label}");
        }
        if suite == RefuteSuite::None {
            assert!(result.refutations.is_empty(), "{label}");
            return;
        }
        // The unit-step difference of the identified levels applies to an identity-scale first
        // derivative.
        let has_difference = matches!(key, Key::Point | Key::Average | Key::Jacobian);
        assert_support_and_difference(result, &label, has_difference, truths[0], difference_band);
        for name in ["sensitivity.evalue"]
            .into_iter()
            .chain((suite == RefuteSuite::Full).then_some("sensitivity.nonparametric"))
        {
            let check = report(result, name).unwrap_or_else(|| panic!("{label}: no {name} report"));
            assert!(check.passed, "{label}: {name}: {:?}", check.failure_condition);
        }
        if case.bayesian() {
            assert_predictive_checks(result, &label, suite, false, true);
        }
    }))
}

// ------------------------------------------------------------------ the contemporaneous projection

/// Rows of the projection design.
const N_PROJECTION: usize = 800;
/// The evaluation point of the projection design.
const AT: f64 = 2.0;

/// The static response estimators on a temporal ADMG whose nodes are all contemporaneous (each
/// variable once): without a bidirected edge it projects to the back-door DAG, so the selected
/// static estimator runs on tabular data. Factored from `response_cells_known_truth.rs`.
///
/// `y = 5 + 2 a - 0.5 b`, `v = 1 + 0.25 a + 1.5 b` with `a` and `b` deterministic, independent
/// causes of both (variable ids `a = 0, b = 1, y = 2, v = 3`). The derivative of `y` in `a` is 2
/// at every point, so the identity derivative and the average derivative are 2, the elasticity is
/// `2 at / E[y | do(a = at)]` with `E[y | do(a)] = 5 + 2 a - 0.5 mean(b)` from the rows, the
/// log-treatment semi-elasticity is `2 at`, and the Jacobian of `(y, v)` in `(a, b)` at
/// `(at, 0)` is `(2, -0.5, 0.25, 1.5)`, its product with the direction `(1, 2)` being
/// `(1, 3.25)`. The surface is linear, so the kernel-weighted local fit, the additive GAM and the
/// Riesz average derivative are unbiased on it; the tolerances are the source's.
fn prepare_projection(case: &Case, key: Key) -> Run {
    let n = N_PROJECTION;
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
    let level = 5.0 + 2.0 * AT - 0.5 * mean_b;
    let point =
        |scale| F::PointDerivative { outcome: v(2), treatment: v(0), at: AT, order: 1, scale };
    let (functional, truth, tolerance): (F, Vec<f64>, f64) = match key {
        Key::Point => (point(DerivativeScale::Identity), vec![2.0], 0.01),
        Key::Elasticity => (point(DerivativeScale::LogLog), vec![2.0 * AT / level], 0.01),
        Key::SemiTreatment => (point(DerivativeScale::LogTreatment), vec![2.0 * AT], 0.01),
        Key::Average => (
            F::AverageDerivative {
                outcome: v(2),
                treatment: v(0),
                weighting: DerivativeWeighting::Observed,
            },
            vec![2.0],
            0.08,
        ),
        Key::Directional => (
            F::DirectionalDerivative {
                outcomes: Arc::from([v(2), v(3)]),
                treatments: Arc::from([v(0), v(1)]),
                at: Arc::from([AT, 0.0]),
                direction: Arc::from([1.0, 2.0]),
            },
            vec![2.0 * 1.0 - 0.5 * 2.0, 0.25 * 1.0 + 1.5 * 2.0],
            1e-6,
        ),
        Key::Jacobian => (
            F::Jacobian {
                outcomes: Arc::from([v(2), v(3)]),
                treatments: Arc::from([v(0), v(1)]),
                at: Arc::from([AT, 0.0]),
                scale: DerivativeScale::Identity,
            },
            vec![2.0, -0.5, 0.25, 1.5],
            1e-6,
        ),
    };
    let mut graph = TemporalAdmg::empty();
    let nodes: Vec<_> =
        (0..4).map(|i| graph.add_lagged(v(i), Lag::CONTEMPORANEOUS).unwrap()).collect();
    for (from, to) in [(0, 2), (0, 3), (1, 2), (1, 3)] {
        graph.insert_directed(nodes[from], nodes[to]).unwrap();
    }
    let builder = Study::tabular(data);
    let builder = if case.accepted() {
        builder.graph(AcceptedGraph::from(graph))
    } else {
        builder.graph(graph)
    };
    let builder = builder
        .query(CausalQuery::Response(ResponseQuery::new(functional)))
        .estimator(case.estimator)
        .inference(if case.bayesian() {
            InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(64))
        } else {
            InferenceMode::Frequentist
        })
        .response_options(ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..ContinuousResponseOptions::default()
        });
    let builder =
        if case.suite() == RefuteSuite::None { builder } else { builder.bootstrap_replicates(12) };
    Run::new(builder, 805, move |case, result| {
        let label = case.label();
        let values = published(result, &label);
        assert_eq!(values.len(), truth.len(), "{label}: value count");
        for (got, want) in values.iter().zip(&truth) {
            assert!(
                (got - want).abs() < tolerance,
                "{label}: published {got} vs closed form {want}"
            );
        }
    })
}
