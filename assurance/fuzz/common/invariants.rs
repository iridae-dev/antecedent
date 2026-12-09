//! Cheap per-type invariants shared by the fuzz targets. Each holds for every `Ok` result by
//! contract, so a target can assert it on arbitrary input; a refusal (`Err`/`None`) carries no
//! invariant here and is accepted as a typed outcome. Include with
//! `#[path = "../common/invariants.rs"] mod invariants;` and call [`checked`].

use antecedent::analysis::SimultaneousBand;
use antecedent::analysis::events::PublishedCountInterval;
use antecedent::analysis::horizon_composition::HorizonCompositionInterval;
use antecedent::analysis::mechanism_composition::FirstOrderInterval;
use antecedent_core::response::IdentifiedSet;
use antecedent_design::choice_evsi::StudyRank;
use antecedent_model::discretized_scm::DiscretizedContrast;
use antecedent_prob::{BetaHyperparameters, GammaHyperparameters};
use antecedent_validate::MsmPoint;
use antecedent_validate::predictive_assessment::DistributionDrift;

/// A value whose contract fixes a property every produced instance has.
pub trait Invariants {
    /// Panics when a contractual property of the value fails.
    fn check(&self);
}

/// Assert the invariants of the value of an accepted result; a refusal passes unchecked.
pub fn checked(value: impl Invariants) {
    value.check();
}

/// Assert that a score is a probability-scale loss, `[0, 1]`, when the call accepted.
pub fn checked_unit_score<E>(result: &Result<f64, E>) {
    if let Ok(score) = result {
        assert!((0.0..=1.0).contains(score), "unit-scale score {score} outside [0, 1]");
    }
}

/// Assert that a score is a number (not NaN) when the call accepted.
pub fn checked_score_is_number<E>(result: &Result<f64, E>) {
    if let Ok(score) = result {
        assert!(!score.is_nan(), "score is NaN");
    }
}

/// An interval's endpoints are ordered; NaN endpoints are not compared.
fn assert_ordered(lower: f64, upper: f64, what: &str) {
    assert!(
        lower.is_nan() || upper.is_nan() || lower <= upper,
        "{what}: lower {lower} exceeds upper {upper}"
    );
}

/// A magnitude that must not be negative; NaN is not compared.
fn assert_non_negative(value: f64, what: &str) {
    assert!(value.is_nan() || value >= 0.0, "negative {what} {value}");
}

impl<T: Invariants, E> Invariants for Result<T, E> {
    fn check(&self) {
        if let Ok(value) = self {
            value.check();
        }
    }
}

impl<T: Invariants> Invariants for Option<T> {
    fn check(&self) {
        if let Some(value) = self {
            value.check();
        }
    }
}

impl<T: Invariants> Invariants for Vec<T> {
    fn check(&self) {
        for value in self {
            value.check();
        }
    }
}

impl Invariants for (f64, f64) {
    fn check(&self) {
        assert_ordered(self.0, self.1, "interval");
    }
}

impl Invariants for IdentifiedSet<f64> {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "identified set");
    }
}

impl Invariants for MsmPoint {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "sharp bounds");
    }
}

impl Invariants for StudyRank {
    fn check(&self) {
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for HorizonCompositionInterval {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "horizon composition interval");
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for FirstOrderInterval {
    fn check(&self) {
        assert_ordered(self.lower, self.upper, "first-order interval");
        assert_non_negative(self.standard_error, "standard error");
    }
}

impl Invariants for PublishedCountInterval {
    fn check(&self) {
        assert!(self.bounds[0] <= self.bounds[1], "count bounds {:?} are reversed", self.bounds);
    }
}

impl Invariants for BetaHyperparameters {
    fn check(&self) {
        assert!(self.alpha > 0.0 && self.beta > 0.0, "beta shapes must be positive");
    }
}

impl Invariants for GammaHyperparameters {
    fn check(&self) {
        assert!(self.shape > 0.0 && self.rate > 0.0, "gamma shape and rate must be positive");
    }
}

impl Invariants for DiscretizedContrast {
    fn check(&self) {
        assert_non_negative(self.absolute_error, "absolute error");
        assert_non_negative(self.error_bound, "error bound");
    }
}

impl Invariants for SimultaneousBand {
    fn check(&self) {
        assert_non_negative(self.critical_value, "critical value");
        for member in &self.members {
            assert_ordered(member.lower, member.upper, "band member");
        }
    }
}

impl Invariants for DistributionDrift {
    fn check(&self) {
        assert!(
            self.ks_distance.is_nan() || (0.0..=1.0 + 1e-9).contains(&self.ks_distance),
            "KS distance {} outside [0, 1]",
            self.ks_distance
        );
    }
}
