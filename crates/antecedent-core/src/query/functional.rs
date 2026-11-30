//! Outcome functionals on supported effect and response queries.
//!
//! Identification is unchanged: the same adjustment set is applied to a
//! transform of `Y` (`Y` itself, or `1{Y > c}`). Quantile treatment effects
//! invert an estimated `F_a` on a disclosed grid.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use crate::canonical_encode::{CanonicalEncode, count};
use crate::identity::CanonicalWriter;

use super::QueryError;
use super::attribution::OrderedFloatBits;

/// Functional of the interventional outcome law.
///
/// [`Self::Mean`] is the supported default. Exceedance functionals replace `Y`
/// with an indicator of the upper tail; the adjustment set does not change.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
#[derive(Default)]
pub enum OutcomeFunctional {
    /// `E[Y(a)]` (default).
    #[default]
    Mean,
    /// `P(Y(a) > c)` at a single threshold.
    Exceedance(OrderedFloatBits),
    /// `P(Y(a) > c)` on a strictly increasing threshold grid.
    ExceedanceGrid(Arc<[OrderedFloatBits]>),
    /// Quantile `F_a^{-1}(τ)` (QTE is the arm contrast). Identification is
    /// the same as the CDF; inversion is estimation.
    Quantile(OrderedFloatBits),
}

impl CanonicalEncode for OutcomeFunctional {
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Mean => {
                writer.word(1);
            }
            Self::Exceedance(threshold) => {
                writer.word(2).real(threshold.to_f64());
            }
            Self::ExceedanceGrid(grid) => {
                writer.word(3).word(count(grid.len()));
                for threshold in grid.as_ref() {
                    writer.real(threshold.to_f64());
                }
            }
            Self::Quantile(tau) => {
                writer.word(4).real(tau.to_f64());
            }
        }
    }
}

impl OutcomeFunctional {
    /// Single-threshold exceedance.
    #[must_use]
    pub fn exceedance(threshold: f64) -> Self {
        Self::Exceedance(OrderedFloatBits::from_f64(threshold))
    }

    /// Exceedance on an explicit grid.
    #[must_use]
    pub fn exceedance_grid(thresholds: impl Into<Arc<[f64]>>) -> Self {
        let bits: Arc<[OrderedFloatBits]> = thresholds
            .into()
            .iter()
            .copied()
            .map(OrderedFloatBits::from_f64)
            .collect::<Vec<_>>()
            .into();
        Self::ExceedanceGrid(bits)
    }

    /// Quantile at level `tau` in `(0, 1)`.
    #[must_use]
    pub fn quantile(tau: f64) -> Self {
        Self::Quantile(OrderedFloatBits::from_f64(tau))
    }

    /// Quantile level when this is [`Self::Quantile`].
    #[must_use]
    pub fn quantile_level(&self) -> Option<f64> {
        match self {
            Self::Quantile(tau) => Some(tau.to_f64()),
            _ => None,
        }
    }

    /// Thresholds in evaluation order (`None` for the mean functional).
    #[must_use]
    pub fn thresholds(&self) -> Option<Vec<f64>> {
        match self {
            Self::Mean | Self::Quantile(_) => None,
            Self::Exceedance(c) => Some(vec![c.to_f64()]),
            Self::ExceedanceGrid(grid) => Some(grid.iter().map(|c| c.to_f64()).collect()),
        }
    }

    /// Whether this functional is the default mean.
    #[must_use]
    pub const fn is_mean(&self) -> bool {
        matches!(self, Self::Mean)
    }

    /// Validate finite, strictly increasing thresholds.
    ///
    /// # Errors
    ///
    /// Non-finite or non-increasing exceedance grids.
    pub fn validate(&self) -> Result<(), QueryError> {
        match self {
            Self::Mean => Ok(()),
            Self::Exceedance(c) => {
                if c.to_f64().is_finite() {
                    Ok(())
                } else {
                    Err(QueryError::InvalidOutcomeFunctional)
                }
            }
            Self::ExceedanceGrid(grid) => {
                if grid.is_empty() {
                    return Err(QueryError::InvalidOutcomeFunctional);
                }
                let mut prev = f64::NEG_INFINITY;
                for c in grid.iter() {
                    let v = c.to_f64();
                    if !v.is_finite() || v <= prev {
                        return Err(QueryError::InvalidOutcomeFunctional);
                    }
                    prev = v;
                }
                Ok(())
            }
            Self::Quantile(tau) => {
                let t = tau.to_f64();
                if t.is_finite() && t > 0.0 && t < 1.0 {
                    Ok(())
                } else {
                    Err(QueryError::InvalidOutcomeFunctional)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_exceedance_thresholds_are_invalid() {
        assert_eq!(
            OutcomeFunctional::exceedance(f64::NAN).validate(),
            Err(QueryError::InvalidOutcomeFunctional)
        );
        assert_eq!(
            OutcomeFunctional::exceedance_grid([f64::NAN, 1.0]).validate(),
            Err(QueryError::InvalidOutcomeFunctional)
        );
    }

    #[test]
    fn grid_must_increase() {
        let bad = OutcomeFunctional::exceedance_grid([0.2, 0.1]);
        assert_eq!(bad.validate(), Err(QueryError::InvalidOutcomeFunctional));
        let ok = OutcomeFunctional::exceedance_grid([0.1, 0.2, 0.9]);
        assert!(ok.validate().is_ok());
    }
}
