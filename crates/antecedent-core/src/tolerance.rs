//! Numeric tolerance classes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// Declared numeric comparison class for a fixture or assertion.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ToleranceClass {
    /// Bitwise / structural equality.
    Exact,
    /// Stable floating-point (default `atol=1e-10`, `rtol=1e-8`).
    StableFloat,
    /// Backend-sensitive linear algebra (`atol=1e-8`, `rtol=1e-6`).
    BackendSensitive,
    /// Compare residuals / fitted values, not raw coefficients.
    ResidualBased,
    /// Monte Carlo summary with documented SE floor.
    MonteCarlo,
    /// Posterior distribution comparison.
    PosteriorDistribution,
}

impl ToleranceClass {
    /// Absolute tolerance default for this class.
    #[must_use]
    pub const fn atol(self) -> f64 {
        match self {
            Self::Exact => 0.0,
            Self::StableFloat => 1e-10,
            Self::BackendSensitive => 1e-8,
            Self::ResidualBased | Self::MonteCarlo | Self::PosteriorDistribution => 1e-6,
        }
    }

    /// Relative tolerance default for this class.
    #[must_use]
    pub const fn rtol(self) -> f64 {
        match self {
            Self::Exact => 0.0,
            Self::StableFloat => 1e-8,
            Self::BackendSensitive => 1e-6,
            Self::ResidualBased | Self::MonteCarlo | Self::PosteriorDistribution => 1e-4,
        }
    }

    /// Whether `actual` matches `expected` under this class.
    #[must_use]
    #[allow(clippy::float_cmp, reason = "Exact class intentionally uses bitwise equality")]
    pub fn close(self, actual: f64, expected: f64) -> bool {
        if self == Self::Exact {
            return actual == expected;
        }
        let diff = (actual - expected).abs();
        diff <= self.atol() || diff <= self.rtol() * expected.abs().max(actual.abs())
    }
}

/// Relative and absolute tolerance within which a declared grid coordinate (a dose, a
/// sensitivity parameter) is the same grid point.
pub const GRID_MATCH_TOLERANCE: f64 = 1e-12;

/// Relative spread within which a set of draw weights is equal.
pub const EQUAL_WEIGHT_RELATIVE_SPREAD: f64 = 1e-12;

/// Absolute tolerance within which a survival time-grid point is the declared horizon `tau`, and
/// within which a known-censoring grid ends at it.
pub const SURVIVAL_TIME_GRID_TOLERANCE: f64 = 1e-10;

/// Whether `weights` are equal within [`EQUAL_WEIGHT_RELATIVE_SPREAD`]. No weights are equal.
#[must_use]
pub fn weights_are_equal(weights: &[f64]) -> bool {
    let (min, max) = weights
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), w| (lo.min(*w), hi.max(*w)));
    weights.is_empty() || (max - min) <= EQUAL_WEIGHT_RELATIVE_SPREAD * max
}

/// Indices of the grid points that match `target` within [`GRID_MATCH_TOLERANCE`], an exact match
/// first.
#[must_use]
#[allow(clippy::float_cmp, reason = "an exact grid match is tried before the tolerance")]
pub fn grid_point_matches(points: &[f64], target: f64) -> Vec<usize> {
    let exact: Vec<usize> = (0..points.len()).filter(|&i| points[i] == target).collect();
    if !exact.is_empty() {
        return exact;
    }
    (0..points.len())
        .filter(|&i| {
            let gap = (points[i] - target).abs();
            gap <= GRID_MATCH_TOLERANCE
                .max(GRID_MATCH_TOLERANCE * points[i].abs().max(target.abs()))
        })
        .collect()
}

/// Whether the survival time `time` is the horizon `tau` within [`SURVIVAL_TIME_GRID_TOLERANCE`].
#[must_use]
pub fn survival_time_is_tau(time: f64, tau: f64) -> bool {
    (time - tau).abs() <= SURVIVAL_TIME_GRID_TOLERANCE
}

#[cfg(test)]
mod grid_tolerance_tests {
    use super::*;

    #[test]
    fn a_grid_coordinate_matches_exactly_before_it_matches_within_tolerance() {
        assert_eq!(grid_point_matches(&[0.1, 0.2, 0.2], 0.2), vec![1, 2]);
        assert_eq!(grid_point_matches(&[0.1, 0.2 + 1e-14], 0.2), vec![1]);
        assert!(grid_point_matches(&[0.1, 0.3], 0.2).is_empty());
    }

    #[test]
    fn equal_weights_are_within_the_relative_spread() {
        assert!(weights_are_equal(&[]));
        assert!(weights_are_equal(&[0.25, 0.25, 0.25 * (1.0 + 1e-14)]));
        assert!(!weights_are_equal(&[0.25, 0.26]));
    }

    #[test]
    fn a_survival_time_is_the_horizon_within_its_absolute_tolerance() {
        assert!(survival_time_is_tau(5.0 + 1e-11, 5.0));
        assert!(!survival_time_is_tau(5.0 + 1e-9, 5.0));
    }
}
