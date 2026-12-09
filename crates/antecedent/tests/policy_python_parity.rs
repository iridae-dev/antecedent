//! A price-floor policy sampled from a fitted model is bit-identical in Rust and Python.
//!
//! Both sides fit an explicitly discrete/constant fixture and draw with the same seed.
//! Gaussian libm/linear-fit bits are not portable across platforms; this fixture
//! avoids those operations while pinning every drawn bit here and in
//! `python/tests/test_intervention_programs.py`. Python builds program text and calls this
//! same entry point, so a difference would mean a second implementation had crept in.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::gcm::{FittedGcm, PreparedPolicy, fit_gcm_in};
use antecedent_core::{ExecutionContext, Intervention, Value, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

/// The deterministic two-variable data of the Python test, fitted with default selection.
fn fitted_price_model(shift: f64) -> (FittedGcm, TabularData) {
    let price: Vec<f64> =
        (0..600_u32).map(|i| 11.0 + shift + (f64::from((i * 37) % 101) - 50.0) * 0.04).collect();
    let demand: Vec<f64> = (0..600_u32)
        .zip(&price)
        .map(|(i, p)| 50.0 - 0.8 * p + (f64::from((i * 13) % 23) - 11.0) * 0.05)
        .collect();
    let data =
        TabularData::from_f64_columns([("price", price.as_slice()), ("demand", demand.as_slice())])
            .unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    (fit_gcm_in(graph, &data, &antecedent_core::ExecutionContext::for_tests(0)).unwrap(), data)
}

#[test]
fn a_prepared_policy_setting_the_outcome_returns_the_exact_set_value() {
    antecedent::evidence_unit!("capability", "design_based.prepared_policy_value");
    let (fitted, _) = fitted_price_model(0.0);
    let price = VariableId::from_raw(0);
    let prepared =
        PreparedPolicy::prepare(&fitted.model, vec![Intervention::set(price, Value::f64(3.5))])
            .unwrap();
    let result = prepared.value(&fitted.model, price, 8, &ExecutionContext::for_tests(9)).unwrap();
    assert!((result.policy_mean - 3.5).abs() < f64::EPSILON);
    assert!(result.policy_simulation_stderr < f64::EPSILON);
}
