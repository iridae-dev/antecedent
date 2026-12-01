//! Engineering tests of the surface `response_curve_validation_known_truth.rs` covers. `response_curve_validation_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "retained_run/mod.rs"]
mod retained;

use retained::run_retained;

use antecedent::{
    AcceptedGraph, CellStatus,
    RefuteSuite, Study,
};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional, ResponseQuery, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::ContinuousResponseOptions;
use antecedent_graph::{Admg, Dag, DenseNodeId};
use serde_json::Value;

const ROWS: u32 = 600;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/curve_refuter_states/expected.json"
    ))
    .expect("curve_refuter_states fixture parses")
}

fn number(document: &Value, key: &str) -> f64 {
    document[key].as_f64().unwrap_or_else(|| panic!("fixture lacks number `{key}`"))
}

/// Columns `z`, `t`, `y` in that order (ids 0, 1, 2); returns the table and `mean(z)`.
fn table() -> (TabularData, f64) {
    let mut state = 20_240_611_u64;
    let mut gauss = || {
        let mut sum = 0.0;
        for _ in 0..12 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss, reason = "a 53-bit uniform is exact in f64")]
            let uniform = (state >> 11) as f64 / 9_007_199_254_740_992.0;
            sum += uniform;
        }
        sum - 6.0
    };
    let z: Vec<f64> = (0..ROWS).map(|i| (f64::from(i) / 17.0).sin()).collect();
    let t: Vec<f64> = (0..ROWS)
        .map(|i| 0.6 * z[i as usize] + 0.8 * (f64::from(i) * 1.13).cos() + 0.4 * gauss())
        .collect();
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + 0.8 * z + 0.3 * gauss()).collect();
    #[allow(clippy::cast_precision_loss, reason = "the row count is exact in f64")]
    let mean_z = z.iter().sum::<f64>() / f64::from(ROWS);
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (data, mean_z)
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (source, target) in [(0, 1), (0, 2), (1, 2)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    graph
}

fn curve(grid: &[f64]) -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(2),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(1),
            GridSpec::Values(grid.to_vec().into()),
        ),
    }))
}

fn study(
    data: &TabularData,
    grid: &[f64],
    accepted: bool,
    suite: RefuteSuite,
) -> antecedent::StudyBuilder {
    let base = Study::tabular(data.clone());
    let builder = if accepted { base.graph(AcceptedGraph::from(dag())) } else { base.graph(dag()) };
    builder
        .query(curve(grid))
        .response_options(ContinuousResponseOptions { bandwidth: Some(0.4), ..Default::default() })
        .refute(suite)
        .bootstrap_replicates(0)
}

fn report<'a>(
    result: &'a antecedent::StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

fn grid(pin: &Value) -> Vec<f64> {
    pin["grid"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

#[test]
fn response_curve_validation_detects_a_grid_beyond_the_observed_treatment_range() {
    let pin = fixture();
    let (data, _) = table();
    let mut planted = grid(&pin);
    planted.push(number(&pin, "off_support_at"));
    for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
        let clean = run_retained(
            study(&data, &grid(&pin), false, suite),
            "retained run",
            &ExecutionContext::for_tests(914),
        );
        assert!(report(&clean, "curve.support").is_some_and(|r| r.passed), "{suite:?}");
        let broken = run_retained(
            study(&data, &planted, false, suite),
            "retained run",
            &ExecutionContext::for_tests(915),
        );
        let support = report(&broken, "curve.support").expect("support report");
        assert!(!support.passed, "{suite:?}: an off-support grid point was not detected");
    }
}

/// An ADMG with no bidirected edge is identified by back-door adjustment and runs the
/// adjustment-based curve fit: the same three perturbations apply, including the random common cause.
#[test]
fn response_curve_validation_adjustable_admg_known_truth() {
    let (data, _) = table();
    let mut graph = Admg::with_variables(3);
    for (source, target) in [(0, 1), (0, 2), (1, 2)] {
        graph
            .insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target))
            .unwrap();
    }
    let result = run_retained(
        Study::tabular(data.clone())
            .graph(graph)
            .query(curve(&[-0.8, 0.0, 0.8]))
            .refute(RefuteSuite::Full)
            .bootstrap_replicates(0),
        "retained run",
        &ExecutionContext::for_tests(919),
    );
    assert_eq!(result.support_status(), Some(CellStatus::Supported));
    for name in [
        "curve.support",
        "curve.placebo_treatment",
        "curve.random_common_cause",
        "curve.data_subset",
    ] {
        let found = report(&result, name).unwrap_or_else(|| panic!("no {name} report"));
        assert!(found.passed, "{name}: {:?}", found.failure_condition);
    }
}

