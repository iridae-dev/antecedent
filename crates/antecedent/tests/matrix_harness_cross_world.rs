//! The matrix harness over the counterfactual, cross-world, distributional, path-specific, mediation and attribution queries: every recipe of each query
//! run against its known-truth fixture, once per admissible estimator (`matrix_harness`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "matrix_harness/mod.rs"]
mod matrix_harness;

use antecedent::support::SupportQuery;

/// Every `Counterfactual` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn counterfactual() {
    matrix_harness::run(SupportQuery::Counterfactual);
}

/// Every `NestedCounterfactualEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn nested_counterfactual_effect() {
    matrix_harness::run(SupportQuery::NestedCounterfactualEffect);
}

/// Every `InterventionalDistribution` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn interventional_distribution() {
    matrix_harness::run(SupportQuery::InterventionalDistribution);
}

/// Every `PathSpecificEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn path_specific_effect() {
    matrix_harness::run(SupportQuery::PathSpecificEffect);
}

/// Every `MediationEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn mediation_effect() {
    matrix_harness::run(SupportQuery::MediationEffect);
}

/// Every `AnomalyAttribution` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn anomaly_attribution() {
    matrix_harness::run(SupportQuery::AnomalyAttribution);
}

/// Every `ChangeAttribution` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn change_attribution() {
    matrix_harness::run(SupportQuery::ChangeAttribution);
}
