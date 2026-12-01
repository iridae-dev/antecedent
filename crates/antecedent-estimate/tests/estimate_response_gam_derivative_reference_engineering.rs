//! Engineering tests of the surface `estimate_response_gam_derivative_reference.rs` covers. `estimate_response_gam_derivative_reference.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    AssumptionSet, DerivativeScale, IdentificationStatus, ResponseFunctional, ResponseQuery,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::response::ContinuousResponseEstimator;

fn run(
    estimator: &ContinuousResponseEstimator,
    data: &TabularData,
    functional: ResponseFunctional,
) -> Result<antecedent_core::CausalResponse, antecedent_estimate::EstimationError> {
    estimator.estimate_identified(
        data,
        &ResponseQuery::new(functional),
        IdentificationStatus::NonparametricallyIdentified,
        AssumptionSet::new(),
    )
}

#[test]
fn differential_missingness_across_outcomes_is_refused() {
    let n = 60usize;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 60) as f64 / 30.0 - 1.0).collect();
    let a: Vec<f64> = (0..n).map(|i| 0.5 * x[i] + ((i * 53) % 60) as f64 / 120.0 - 0.25).collect();
    let y1: Vec<f64> =
        (0..n).map(|i| 1.5 * a[i] + 0.8 * x[i] + ((i * 29) % 60) as f64 / 120.0).collect();
    let mut y2 = y1.clone();
    y2[7] = f64::NAN;
    let data = TabularData::from_f64_columns([
        ("y1", y1.as_slice()),
        ("y2", y2.as_slice()),
        ("a", a.as_slice()),
        ("x", x.as_slice()),
    ])
    .unwrap();
    let estimator = ContinuousResponseEstimator::new([VariableId::from_raw(3)]);
    let error = run(
        &estimator,
        &data,
        ResponseFunctional::Jacobian {
            outcomes: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
            treatments: Arc::from([VariableId::from_raw(2)]),
            at: Arc::from([0.1]),
            scale: DerivativeScale::Identity,
        },
    )
    .expect_err("a shared complete-case row set is required across outcomes");
    assert!(error.to_string().contains("shared complete-case row set"), "{error}");
}
