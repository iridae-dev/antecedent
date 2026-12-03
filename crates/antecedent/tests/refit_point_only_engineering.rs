//! A refit read only for its point runs under `ExecutionContext::with_point_only`, which skips
//! the Frequentist resampling interval. The point never reads the interval's draws, so the target
//! vector of a run under the flag is bit-identical to the one the full run publishes.
//!
//! Each route below publishes a resampling interval (except interference, whose interval is
//! analytic): the full run and the point-only run are compared coordinate by coordinate with
//! `to_bits()`, and the interval the full run publishes is checked to be absent from the other.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "row indices and uniform draws of small synthetic fixtures"
)]

use std::sync::Arc;

use antecedent::analysis::target_validation::result_target_values;
use antecedent::{InferenceMode, InterferenceSpec, RefuteSuite, Study, StudyBuilder, StudyResult};
use antecedent_core::{
    AssignmentDesign, AverageEffectQuery, CausalQuery, ContinuousDomain, ExecutionContext,
    ExposureLevel, ExposureMapping, GridSpec, InterferenceFunctional, InterferenceQuery, Lag,
    MediationContrast, MediationQuery, PathSpecificEffectQuery, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData, TimeSeriesData};
use antecedent_graph::{Admg, Dag, DenseNodeId, TemporalDag, ensure_lagged};

const REPLICATES: u32 = 49;
const BURN: usize = 10;

fn var(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

/// A uniform stream in `[0, 1)` (64-bit LCG, top 53 bits).
fn uniforms(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / 9_007_199_254_740_992.0
    }
}

/// A standard-normal stream (Irwin-Hall of twelve uniforms).
fn gaussians(seed: u64) -> impl FnMut() -> f64 {
    let mut u = uniforms(seed);
    move || (0..12).map(|_| u()).sum::<f64>() - 6.0
}

fn lagged(values: &[f64], row: usize, lag: usize) -> f64 {
    row.checked_sub(lag).map_or(0.0, |i| values[i])
}

fn series(columns: &[(&str, &[f64])]) -> TimeSeriesData {
    let trimmed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, &values[BURN..])).collect();
    TimeSeriesData::from_f64_columns(trimmed, 1).unwrap()
}

/// `((variable, lag), (variable, lag))` edges of a temporal template.
fn temporal_dag(edges: &[((u32, u32), (u32, u32))]) -> TemporalDag {
    let mut graph = TemporalDag::empty();
    for &((from, from_lag), (to, to_lag)) in edges {
        let a = ensure_lagged(&mut graph, var(from), Lag::from_raw(from_lag)).unwrap();
        let b = ensure_lagged(&mut graph, var(to), Lag::from_raw(to_lag)).unwrap();
        graph.insert_directed(a, b).unwrap();
    }
    graph
}

/// What the full run's interval publishes: the effect, the response band and the mediation
/// decomposition, as text.
fn interval_record(result: &StudyResult) -> String {
    format!(
        "{:?} {:?} {:?}",
        result.estimate().as_effect().map(|effect| &effect.uncertainty),
        result.response().map(|response| &response.uncertainty),
        result.mediation(),
    )
}

/// Run `study` with and without the flag; the target vectors agree bit for bit. With
/// `resamples`, the full run's interval is one the point-only run does not publish.
fn assert_point_only(label: &str, builder: StudyBuilder, seed: u64, resamples: bool) {
    let study =
        builder.refute(RefuteSuite::None).build().unwrap_or_else(|e| panic!("{label}: {e}"));
    let ctx = ExecutionContext::for_tests(seed);
    let full = study.run(&ctx).unwrap_or_else(|e| panic!("{label}: {e}"));
    let point = study.run(&ctx.with_point_only()).unwrap_or_else(|e| panic!("{label}: {e}"));
    let (family, labels, values) = result_target_values(&full).unwrap();
    let (point_family, point_labels, point_values) = result_target_values(&point).unwrap();
    assert_eq!(family, point_family, "{label}");
    assert_eq!(labels, point_labels, "{label}");
    assert!(!values.is_empty() && values.iter().all(|v| v.is_finite()), "{label}: {values:?}");
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&values), bits(&point_values), "{label}: {values:?} vs {point_values:?}");
    if resamples {
        assert_ne!(
            interval_record(&full),
            interval_record(&point),
            "{label}: the point-only run still published the resampling interval"
        );
    }
}

#[test]
fn average_effect_bootstrap_point_is_unchanged_without_the_interval() {
    let mut g = gaussians(11);
    let n = 400;
    let b: Vec<f64> = (0..n).map(|_| g()).collect();
    let a: Vec<f64> = b.iter().map(|b| 0.6 * b + g()).collect();
    let y: Vec<f64> = a.iter().zip(&b).map(|(a, b)| 1.0 + 2.0 * a - 0.5 * b + g()).collect();
    let data = TabularData::from_f64_columns([
        ("a", a.as_slice()),
        ("b", b.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(1, 0), (1, 2), (0, 2)] {
        graph.insert_directed(node(from), node(to)).unwrap();
    }
    let builder = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::AverageEffect(AverageEffectQuery::with_levels(
            var(0),
            var(2),
            0.0,
            1.0,
        )))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(REPLICATES);
    assert_point_only("average effect bootstrap", builder, 21, true);
}

/// Columns `x, m, y`: `m(t) = .5 x(t-1) + e`, `y(t) = 1.5 x(t-1) + 4 m(t) + e`.
fn cross_world_series(rows: usize, seed: u64) -> TimeSeriesData {
    let mut g = gaussians(seed);
    let x: Vec<f64> = (0..rows).map(|_| g()).collect();
    let mut m = vec![0.0; rows];
    let mut y = vec![0.0; rows];
    for s in 0..rows {
        m[s] = 0.5 * lagged(&x, s, 1) + g();
        y[s] = 1.5 * lagged(&x, s, 1) + 4.0 * m[s] + g();
    }
    series(&[("x", &x), ("m", &m), ("y", &y)])
}

const CROSS_WORLD_EDGES: &[((u32, u32), (u32, u32))] =
    &[((0, 1), (1, 0)), ((0, 1), (2, 0)), ((1, 0), (2, 0))];

#[test]
fn path_specific_block_bootstrap_point_is_unchanged_without_the_interval() {
    let builder = Study::series(cross_world_series(240 + BURN, 31))
        .graph(temporal_dag(CROSS_WORLD_EDGES))
        .query(CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(var(0), var(2)).with_path_nodes([var(1)]),
        ))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(REPLICATES);
    assert_point_only("path-specific block bootstrap", builder, 32, true);
}

/// `t(t-1) -> m(t)`, `t(t-1) -> y(t)`, `m(t) -> y(t)`.
const MEDIATION_EDGES: &[((u32, u32), (u32, u32))] =
    &[((0, 1), (1, 0)), ((0, 1), (2, 0)), ((1, 0), (2, 0))];

/// Columns `t, m, y`: `m(t) = .8 t(t-1) + .4 e`, `y(t) = .25 t(t-1) + .55 m(t) + .4 e`.
fn mediation_series(rows: usize, seed: u64) -> TimeSeriesData {
    let mut g = gaussians(seed);
    let t: Vec<f64> = (0..rows).map(|_| g()).collect();
    let mut m = vec![0.0; rows];
    let mut y = vec![0.0; rows];
    for s in 0..rows {
        m[s] = 0.8 * lagged(&t, s, 1) + 0.4 * g();
        y[s] = 0.25 * lagged(&t, s, 1) + 0.55 * m[s] + 0.4 * g();
    }
    series(&[("t", &t), ("m", &m), ("y", &y)])
}

#[test]
fn temporal_mediation_block_bootstrap_point_is_unchanged_without_the_interval() {
    let builder = Study::series(mediation_series(400 + BURN, 41))
        .graph(temporal_dag(MEDIATION_EDGES))
        .query(CausalQuery::Mediation(
            MediationQuery::binary(var(0), var(2), [var(1)], MediationContrast::Mediated)
                .with_horizons(vec![1])
                .unwrap(),
        ))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(REPLICATES);
    assert_point_only("temporal mediation block bootstrap", builder, 42, true);
}

#[test]
fn admg_curve_bootstrap_point_is_unchanged_without_the_interval() {
    // Binary front door `T -> M -> Y`, `T <-> Y` through a shared cause `U`.
    let mut u = uniforms(51);
    let n = 1_000;
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let confounder = u() < 0.5;
        t[i] = f64::from(u8::from(u() < if confounder { 0.45 } else { 0.15 }));
        m[i] = f64::from(u8::from(u() < if t[i] > 0.5 { 0.8 } else { 0.2 }));
        let p = 0.1 + 0.5 * m[i] + if confounder { 0.3 } else { 0.0 };
        y[i] = f64::from(u8::from(u() < p));
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(2)).unwrap();
    let builder = Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: var(2),
            treatment: ContinuousDomain::new(var(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        })))
        .inference(InferenceMode::Frequentist)
        .bootstrap_replicates(REPLICATES);
    assert_point_only("ADMG curve bootstrap", builder, 52, true);
}

#[test]
fn interference_point_is_unchanged_under_the_flag() {
    // Bernoulli(1/2) assignment on a ring; the Horvitz-Thompson / Hajek contrast publishes an
    // analytic interval, so the flag has nothing to skip and the point is unchanged.
    let units = 200_u64;
    let mut u = uniforms(61);
    let assignment: Vec<bool> = (0..units).map(|_| u() < 0.5).collect();
    let mut g = gaussians(62);
    let treated = |i: u64| f64::from(u8::from(assignment[usize::try_from(i % units).unwrap()]));
    let y: Vec<f64> = (0..units)
        .map(|i| {
            1.0 + 0.5 * g() + 2.0 * treated(i) + 0.5 * (treated(i + 1) + treated(i + units - 1))
        })
        .collect();
    let edges: Vec<NetworkEdge> = (0..units)
        .flat_map(|i| {
            [
                NetworkEdge::new((i + 1) % units, i, 1.0),
                NetworkEdge::new((i + units - 1) % units, i, 1.0),
            ]
        })
        .collect();
    let table = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let network = NetworkData::try_new(table.clone(), edges).unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: var(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let builder = Study::tabular(table)
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment.clone()) })
        .inference(InferenceMode::Frequentist);
    assert_point_only("interference", builder, 63, false);
}
