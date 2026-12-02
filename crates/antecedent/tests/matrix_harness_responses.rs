//! The matrix harness over the response curves, intervention responses and derivative functionals: every recipe of each query
//! run against its known-truth fixture, once per admissible estimator (`matrix_harness`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "matrix_harness/mod.rs"]
mod matrix_harness;

use antecedent::support::SupportQuery;

/// Every `ResponseCurve` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn response_curve() {
    matrix_harness::run(SupportQuery::ResponseCurve);
}

/// Every `InterventionResponse` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn intervention_response() {
    matrix_harness::run(SupportQuery::InterventionResponse);
}

/// Every `AverageDerivative` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn average_derivative() {
    matrix_harness::run(SupportQuery::AverageDerivative);
}

/// Every `PointDerivative` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn point_derivative() {
    matrix_harness::run(SupportQuery::PointDerivative);
}

/// Every `SemiElasticity` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn semi_elasticity() {
    matrix_harness::run(SupportQuery::SemiElasticity);
}

/// Every `Elasticity` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn elasticity() {
    matrix_harness::run(SupportQuery::Elasticity);
}

/// Every `DirectionalDerivative` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn directional_derivative() {
    matrix_harness::run(SupportQuery::DirectionalDerivative);
}

/// Every `ResponseJacobian` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn response_jacobian() {
    matrix_harness::run(SupportQuery::ResponseJacobian);
}
