//! The matrix harness over the temporal mediation, pulse, sustained and temporally conditional effects: every recipe of each query
//! run against its known-truth fixture, once per admissible estimator (`matrix_harness`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "matrix_harness/mod.rs"]
mod matrix_harness;

use antecedent::support::SupportQuery;

/// Every `TemporalMediationEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn temporal_mediation_effect() {
    matrix_harness::run(SupportQuery::TemporalMediationEffect);
}

/// Every `PulseEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn pulse_effect() {
    matrix_harness::run(SupportQuery::PulseEffect);
}

/// Every `SustainedEffect` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn sustained_effect() {
    matrix_harness::run(SupportQuery::SustainedEffect);
}

/// Every `TemporalConditionalPulse` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn temporal_conditional_pulse() {
    matrix_harness::run(SupportQuery::TemporalConditionalPulse);
}

/// Every `TemporalConditionalSustained` recipe holds its known truth and its validation contract.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn temporal_conditional_sustained() {
    matrix_harness::run(SupportQuery::TemporalConditionalSustained);
}
