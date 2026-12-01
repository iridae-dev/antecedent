//! Engineering tests of the surface `joint_bayesian_transport_calibration.rs` covers. `joint_bayesian_transport_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::cast_precision_loss, reason = "bounded independent simulation sizes")]
#[path = "../../antecedent/tests/common/calibration.rs"]
mod calibration;
#[path = "common/candidate_calibration.rs"]
mod candidate;

#[path = "common/joint_transport_design.rs"]
mod transport_design;
use transport_design::proof;

#[test]
fn candidate_uses_checked_standardization() {
    proof();
}
