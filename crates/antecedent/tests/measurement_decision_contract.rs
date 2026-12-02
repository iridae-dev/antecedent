//! Execute shared calibration decision controls once, without measuring coverage.
#![allow(dead_code, reason = "the shared harness also serves calibration consumers")]

#[path = "common/measurement_decision.rs"]
mod decision;
use decision::*;
#[path = "common/measurement_decision_tests.rs"]
mod tests;
#[path = "common/warp_speed.rs"]
mod warp_speed;
#[path = "common/warp_speed_tests.rs"]
mod warp_speed_tests;
