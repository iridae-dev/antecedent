//! The matrix harness over the average, conditional, transported and interference effects: every recipe of each query
//! run against its known-truth fixture, once per admissible estimator (`matrix_harness`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "matrix_harness/mod.rs"]
mod matrix_harness;

use antecedent::support::SupportQuery;

/// Every `AverageEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn average_effect() {
    matrix_harness::run(SupportQuery::AverageEffect);
}

/// Every `ConditionalEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn conditional_effect() {
    matrix_harness::run(SupportQuery::ConditionalEffect);
}

/// Every `TransportQuery` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn transport_query() {
    matrix_harness::run(SupportQuery::TransportQuery);
}

/// Every `InterferenceQuery` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn interference_query() {
    matrix_harness::run(SupportQuery::InterferenceQuery);
}
