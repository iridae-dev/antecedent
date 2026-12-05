//! Engineering tests of the surface `response_curve_validation_routes_known_truth.rs` covers. `response_curve_validation_routes_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "retained_run/mod.rs"]
mod retained;

use retained::run_retained;

use std::sync::{Arc, OnceLock};

use antecedent::{CellStatus, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ContinuousDomain, ExecutionContext, GridSpec, ResponseFunctional,
    ResponseIdentification, ResponseQuery, ResponseValue, VariableId,
};
use antecedent_data::TabularData;
use antecedent_graph::{Admg, DenseNodeId, TemporalAdmg};
use serde_json::Value;

fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/response/curve_refuter_route_states/expected.json"
    ))
    .expect("curve_refuter_route_states fixture parses")
}

fn number(document: &Value, path: &[&str]) -> f64 {
    let mut node = document;
    for key in path {
        node = &node[*key];
    }
    node.as_f64().unwrap_or_else(|| panic!("fixture lacks number `{path:?}`"))
}

fn numbers(document: &Value, key: &str) -> Vec<f64> {
    document[key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

/// A 64-bit linear congruential stream: `uniform` is `(state >> 11) / 2^53`, `gauss` is the sum
/// of twelve uniforms minus six.
struct Stream(u64);

impl Stream {
    fn uniform(&mut self) -> f64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss, reason = "a 53-bit uniform is exact in f64")]
        let value = (self.0 >> 11) as f64 / 9_007_199_254_740_992.0;
        value
    }

    fn gauss(&mut self) -> f64 {
        (0..12).map(|_| self.uniform()).sum::<f64>() - 6.0
    }
}

/// Law 1: `x_t = 4 u - 2`, `y_t = 1.2 + 1.8 x_{t-1} + 0.3 e`.
fn pinned_usize(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).expect("pinned count fits usize")
}

/// Law 4: `z = sin(.37 i)`, `t = .5 z + .8 sin(.61 i) + .3 e`, `y = 1 + 2 t + .3 e`.
fn static_table(pin: &Value) -> TabularData {
    let n = pinned_usize(&pin["static_table"]["rows"]);
    let mut stream = Stream(pin["static_table"]["seed"].as_u64().unwrap());
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let t: Vec<f64> =
        (0..n).map(|i| 0.5 * z[i] + 0.8 * (i as f64 * 0.61).sin() + 0.3 * stream.gauss()).collect();
    let y: Vec<f64> = t.iter().map(|t| 1.0 + 2.0 * t + 0.3 * stream.gauss()).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn report<'a>(
    result: &'a StudyResult,
    name: &str,
) -> Option<&'a antecedent_validate::RefutationReport> {
    result.refutations.iter().find(|report| report.refuter.as_ref() == name)
}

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

/// The published curve paired with its grid: a curve on fewer points than the grid fails rather
/// than letting a truncated zip pass vacuously.
fn on_grid(result: &StudyResult, grid: &[f64]) -> Vec<(f64, f64)> {
    let values = published(result);
    assert_eq!(values.len(), grid.len(), "the curve is published on every grid point");
    values.into_iter().zip(grid.iter().copied()).collect()
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
fn assert_curve_owner(
    label: &str,
    result: &StudyResult,
    (graph, structure, bayes, suite): (&str, &str, bool, RefuteSuite),
    construction: Option<&'static str>,
) {
    use antecedent::support::UnitRef;

    let inference = if bayes { "Bayesian" } else { "Frequentist" };
    let validation = match suite {
        RefuteSuite::Cheap => "cheap",
        RefuteSuite::Full => "full",
        other => panic!("{label}: unexpected validation suite {other:?}"),
    };
    let coordinate = format!("ResponseCurve:{graph}:{structure}:{inference}:{validation}");
    let cell = antecedent::support_cell_from_coordinate(&coordinate).expect("known response cell");
    let mut standing = antecedent::classify(cell);
    let owner = if let Some(key) = construction {
        let owner = UnitRef::Construction { cell, key };
        static SNAPSHOT: OnceLock<Value> = OnceLock::new();
        let snapshot = SNAPSHOT.get_or_init(|| {
            serde_json::from_str(antecedent_io_core::graphless_support::UNIT_STATUS)
                .expect("valid unit support snapshot")
        });
        let id = owner.record_id();
        let row = snapshot["constructions"]
            .as_array()
            .expect("construction rows")
            .iter()
            .find(|row| row["id"].as_str() == Some(id.as_str()))
            .unwrap_or_else(|| panic!("{label}: missing exact construction {id}"));
        if !antecedent_io_core::graphless_support::admits_snapshot_row(
            row["status"].as_str().unwrap(),
            row["candidate"].as_bool(),
        ) {
            standing = CellStatus::NotSupported;
        }
        owner
    } else {
        UnitRef::Matrix(cell)
    };
    assert_eq!(result.unit(), Some(&owner), "{label}: returned owner");
    assert_eq!(result.support_status(), Some(standing), "{label}: observed admission");
}

fn static_curve(grid: &[f64]) -> ResponseQuery {
    ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(Arc::from(grid.to_vec())),
        ),
    })
}

/// A `TemporalAdmg` template without a bidirected edge is adjustment-identified through the
/// same projection and takes the adjustment fit, including the random common cause.
#[test]
fn response_curve_validation_adjustable_temporal_admg_known_truth() {
    let pin = fixture();
    let data = static_table(&pin);
    let grid = numbers(&pin["static_table"], "grid");
    let mut admg = Admg::with_variables(3);
    // Columns are (t, y, z): z -> t, z -> y, t -> y.
    for (source, target) in [(2, 0), (2, 1), (0, 1)] {
        admg.insert_directed(DenseNodeId::from_raw(source), DenseNodeId::from_raw(target)).unwrap();
    }
    let graph = TemporalAdmg::from_static_contemporaneous(&admg).unwrap();
    let band = number(&pin, &["curve_absolute_tolerance"]);
    for suite in [RefuteSuite::Cheap, RefuteSuite::Full] {
        let label = format!("adjustable temporal admg {suite:?}");
        let result = run_retained(
            Study::tabular(data.clone())
                .graph(graph.clone())
                .query(CausalQuery::Response(static_curve(&grid)))
                .refute(suite)
                .bootstrap_replicates(0),
            &label,
            &ExecutionContext::for_tests(939),
        );
        assert_curve_owner(&label, &result, ("TemporalAdmg", "explicit", false, suite), None);
        for (value, x) in on_grid(&result, &grid) {
            assert!((value - (1.0 + 2.0 * x)).abs() <= band, "{label}: {value} at {x}");
        }
        for name in ["curve.support", "curve.placebo_treatment", "curve.random_common_cause"] {
            let found = report(&result, name).unwrap_or_else(|| panic!("{label}: no {name}"));
            assert!(found.passed, "{label}: {name}: {:?}", found.failure_condition);
        }
        assert_eq!(report(&result, "curve.data_subset").is_some(), suite == RefuteSuite::Full);
    }
}
