//! Engineering tests of the surface `measurement_design.rs` covers. `measurement_design.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use std::sync::Arc;

use antecedent::{InterferenceSpec, RefuteSuite, Study, StudyResult, TransportTrialSpec};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ContinuousDomain, ExecutionContext, ExposureLevel,
    ExposureMapping, GridSpec, InterferenceFunctional, InterferenceQuery, ResponseFunctional,
    ResponseQuery, TransportQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_test_support::sigmoid;
use common::measurement::{gaussian, grid_n, stream_seed, unit_uniform};
use common::reported::scalar_normal_pair;

// ---------------------------------------------------------------- emission

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

// ================================================================ transport

/// Columns `a, y, trial, s, e, x`. Population `x ~ N(0,1)`; trial membership
/// `S | x ~ Bern(s(x))`, `s(x) = σ(0.5x)` (known, column `s`); inside the
/// trial `a ~ Bern(1/2)` (known, column `e`); `y = 1 + a(1 + x) + x + ε`.
/// Target rows (`S = 0`) carry no treatment or outcome. The effect is modified
/// by `x`, whose law differs between trial and target, so the transported
/// target ATE is `1 + E[x | S = 0] = 1 − 2·E[x σ(0.5x)]` (`E[s] = 1/2`), not
/// the trial ATE `1 + E[x | S = 1]`.
fn transport_data(n: usize, seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let mut cols: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; n]);
    for i in 0..n {
        let x = g();
        let s = sigmoid(0.5 * x);
        let trial = unit_uniform(stream_seed(seed, 2 * i as u64)) < s;
        let a = if trial {
            f64::from(unit_uniform(stream_seed(seed, 2 * i as u64 + 1)) < 0.5)
        } else {
            0.0
        };
        let noise = g();
        cols[0][i] = a;
        cols[1][i] = if trial { 1.0 + a * (1.0 + x) + x + noise } else { 0.0 };
        cols[2][i] = f64::from(trial);
        cols[3][i] = s;
        cols[4][i] = 0.5;
        cols[5][i] = x;
    }
    TabularData::from_f64_columns([
        ("a", cols[0].as_slice()),
        ("y", cols[1].as_slice()),
        ("trial", cols[2].as_slice()),
        ("s", cols[3].as_slice()),
        ("e", cols[4].as_slice()),
        ("x", cols[5].as_slice()),
    ])
    .unwrap()
}

/// The study and its result, so a scored replicate can be bound to its tally.
fn run_transport(data: TabularData, seed: u64) -> Option<(Study, StudyResult)> {
    // Selection diagram: S -> x, x -> y, a -> y (S-admissible standardization over x).
    let mut admg = Admg::with_variables(6);
    admg.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    admg.insert_directed(DenseNodeId::from_raw(5), DenseNodeId::from_raw(1)).unwrap();
    let response = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: v(1),
        treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
    });
    let study = Study::tabular(data)
        .graph(admg)
        .query(CausalQuery::Transport(TransportQuery::new(response, "trial", "target", [v(0)])))
        .selection_targets(Arc::from([v(5)]))
        .transport_trial(TransportTrialSpec {
            trial: v(2),
            selection_probability: v(3),
            treatment_probability: v(4),
        })
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

// ============================================================== interference

const UNITS: usize = 400;

/// Units of the finite population at this run's sample-size grid point.
fn units() -> usize {
    grid_n(UNITS)
}
const P_TREAT: f64 = 0.5;
const DIRECT_EFFECT: f64 = 2.0;

/// Finite population of [`UNITS`] units on a ring: unit `i` receives exposure
/// edges from `i − 1` and `i + 1`, so its `NeighborCount` exposure is 0, 1 or
/// 2. Fixed potential outcomes `y_i(own, k) = α_i + 2·own + 0.5·k` with
/// `α_i = 1 + 0.5 sin(i) + 0.5 ε_i` (drawn once, not per replicate). Each
/// replicate re-randomizes the Bernoulli(1/2) assignment. The contrast
/// `(own 0, 0 neighbors) → (own 1, 0 neighbors)` is 2 for every unit, so the
/// finite-population estimand is exactly 2.
fn alpha() -> Vec<f64> {
    let mut g = gaussian(0x1F7E_A1FA);
    (0..units()).map(|i| 1.0 + 0.5 * (i as f64).sin() + 0.5 * g()).collect()
}

fn ring_edges() -> Vec<NetworkEdge> {
    let n = units() as u32;
    (0..n)
        .flat_map(|i| {
            [
                NetworkEdge::new(u64::from((i + 1) % n), u64::from(i), 1.0),
                NetworkEdge::new(u64::from((i + n - 1) % n), u64::from(i), 1.0),
            ]
        })
        .collect()
}

/// The study and its result, so a scored replicate can be bound to its tally.
fn run_interference(alpha: &[f64], seed: u64) -> Option<(Study, StudyResult)> {
    let units = units();
    let assignment: Vec<bool> =
        (0..units).map(|i| unit_uniform(stream_seed(seed, i as u64)) < P_TREAT).collect();
    let y: Vec<f64> = (0..units)
        .map(|i| {
            let k = usize::from(assignment[(i + 1) % units])
                + usize::from(assignment[(i + units - 1) % units]);
            alpha[i] + DIRECT_EFFECT * f64::from(u8::from(assignment[i])) + 0.5 * k as f64
        })
        .collect();
    let units = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    let network = NetworkData::try_new(units.clone(), ring_edges()).unwrap();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([P_TREAT]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: v(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    );
    let study = Study::tabular(units)
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(RefuteSuite::None)
        .build()
        .ok()?;
    let result = study.run(&ExecutionContext::for_tests(seed)).ok()?;
    Some((study, result))
}

/// Each coordinate publishes the interval its coverage test scores.
#[test]
fn design_coordinates_publish_the_scored_interval() {
    let (_, transport) =
        run_transport(transport_data(400, 5), 5).expect("the transport study must run");
    assert!(
        transport.estimate().as_effect().unwrap().se_analytic().is_finite()
            && transport.estimate().as_effect().unwrap().se_analytic() > 0.0,
        "the transported IPW must publish its SE"
    );
    // Closeness of the transported ATE to the target-population ATE, and the size of its
    // standard error, are repeated-sampling claims measured by
    // `transport_admg_trial_ipw_frequentist_nominal_coverage` in measurement_design.rs (group 552).
    let se = transport.estimate().as_effect().unwrap().se_analytic();
    assert!(se.is_finite() && se > 0.0, "se {se}");
    assert!(scalar_normal_pair(&transport)[0].is_some());
    let (_, interference) = run_interference(&alpha(), 5).expect("the interference study must run");
    // That the conservative Young bound still covers the true direct effect is measured by
    // `interference_dag_bernoulli_neighbor_count_conservative_bound_boundary` in
    // measurement_design.rs (group 553).
    let se = interference.estimate().as_effect().unwrap().se_analytic();
    assert!(se.is_finite() && se > 0.0, "se {se}");
    assert!(scalar_normal_pair(&interference)[0].is_some());
}
