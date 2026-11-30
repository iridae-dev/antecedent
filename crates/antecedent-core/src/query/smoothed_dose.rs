//! Kernel-smoothed dose-response transport query.
// SPDX-License-Identifier: MIT OR Apache-2.0
//!
//! The estimand is `psi_h(a) = E_target[ integral K_h(a - t) E(Y | X, A=t, S=1) dt ]` for
//! each declared grid dose `a`, one declared bandwidth `h` and the declared kernel `K`.
//! The bandwidth and kernel are part of the estimand's identity: a different `h` is a
//! different target, never a tuning choice. This query is distinct from the conditional
//! [`super::ContinuousDoseResponseQuery`] (group-level exchangeability, no transport) and
//! from a stochastic intervention: `psi_h(a)` equals the target mean under the stochastic
//! dose `T ~ K_h(a - .)` independent of `X`, but the query type, the declared smoothing
//! target and the refusals of point, stochastic, coarsened and derivative targets are
//! what keep the routes apart.

use super::TransportQuery;
use super::fault::ResponseFault;
use super::{ContinuousDomain, GridSpec, QueryError, ResponseFunctional, ResponseQuery};
use crate::ids::VariableId;
use std::sync::Arc;

/// The smoothing kernel of the estimand. Only one is supported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmoothingKernel {
    /// `K(u) = 0.75 (1 - u^2)` on `[-1, 1]` (second moment `1/5`).
    Epanechnikov,
}

impl SmoothingKernel {
    /// Stable kernel name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Epanechnikov => "epanechnikov",
        }
    }

    /// The kernel density at `u`; zero outside `[-1, 1]`.
    #[must_use]
    pub fn density(self, u: f64) -> f64 {
        match self {
            Self::Epanechnikov => {
                if u.abs() <= 1.0 {
                    0.75 * (1.0 - u * u)
                } else {
                    0.0
                }
            }
        }
    }
}

/// A fixed-bandwidth smoothed dose-response grid transported to a target population.
#[derive(Clone, Debug, PartialEq)]
pub struct SmoothedDoseTransportQuery {
    /// Outcome column.
    pub outcome: VariableId,
    /// Randomized continuous source dose; the single source experiment.
    pub dose: VariableId,
    /// Source (trial) population key.
    pub source_population: Arc<str>,
    /// Target population key.
    pub target_population: Arc<str>,
    /// Grid doses in the caller's order (distinct, finite).
    pub grid: Arc<[f64]>,
    /// Kernel bandwidth `h > 0`; part of the estimand.
    pub bandwidth: f64,
    /// Smoothing kernel; part of the estimand.
    pub kernel: SmoothingKernel,
    /// Declared randomized dose support `(lo, hi)`, `lo < hi`.
    pub dose_support: (f64, f64),
    /// How the known conditional dose density was obtained (`known`, or a refused
    /// estimated provenance).
    pub density_provenance: Arc<str>,
}

impl SmoothedDoseTransportQuery {
    /// Validate the structural shape of the query. Support, bounds and provenance are
    /// estimator refusals, not query errors.
    ///
    /// # Errors
    ///
    /// [`QueryError::InvalidResponse`] for equal dose and outcome coordinates, an empty
    /// grid, a non-finite or repeated grid dose, a non-positive or non-finite bandwidth,
    /// an empty or non-finite dose support, blank or equal population keys, or a blank
    /// density provenance.
    #[allow(
        clippy::float_cmp,
        reason = "The grid forbids duplicate dose coordinates by exact numeric equality."
    )]
    pub fn validate(&self) -> Result<(), QueryError> {
        let (lo, hi) = self.dose_support;
        let mut sorted = self.grid.to_vec();
        sorted.sort_by(f64::total_cmp);
        if self.outcome == self.dose
            || self.grid.is_empty()
            || self.grid.iter().any(|a| !a.is_finite())
            || sorted.windows(2).any(|pair| pair[0] == pair[1])
            || !self.bandwidth.is_finite()
            || self.bandwidth <= 0.0
            || !lo.is_finite()
            || !hi.is_finite()
            || lo >= hi
            || self.source_population.trim().is_empty()
            || self.target_population.trim().is_empty()
            || self.source_population == self.target_population
            || self.density_provenance.trim().is_empty()
        {
            return Err(QueryError::InvalidResponse(ResponseFault::SmoothedDoseDeclaration));
        }
        Ok(())
    }

    /// The transport query the certificate is derived from: the mean response curve of
    /// the outcome over the declared dose support, with the dose as the one source
    /// experiment.
    #[must_use]
    pub fn transport_query(&self) -> TransportQuery {
        let (lo, hi) = self.dose_support;
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: self.outcome,
                treatment: ContinuousDomain::new(self.dose, GridSpec::Values(Arc::from([lo, hi]))),
            }),
            Arc::clone(&self.source_population),
            Arc::clone(&self.target_population),
            [self.dose],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query() -> SmoothedDoseTransportQuery {
        SmoothedDoseTransportQuery {
            outcome: VariableId::from_raw(2),
            dose: VariableId::from_raw(1),
            source_population: Arc::from("trial"),
            target_population: Arc::from("target"),
            grid: Arc::from([2.0, 1.0]),
            bandwidth: 0.5,
            kernel: SmoothingKernel::Epanechnikov,
            dose_support: (0.0, 4.0),
            density_provenance: Arc::from("known"),
        }
    }

    #[test]
    fn smoothed_dose_validation_accepts_any_grid_order_and_refuses_malformed_queries() {
        let cases = [
            ("descending grid", query(), None),
            (
                "signed zero as the only dose",
                SmoothedDoseTransportQuery { grid: Arc::from([-0.0]), ..query() },
                None,
            ),
            (
                "signed zeroes are one dose",
                SmoothedDoseTransportQuery { grid: Arc::from([-0.0, 0.0]), ..query() },
                Some(ResponseFault::SmoothedDoseDeclaration),
            ),
        ];
        for (case, query, refusal) in cases {
            let expected = refusal.map_or(Ok(()), |fault| Err(QueryError::InvalidResponse(fault)));
            assert_eq!(query.validate(), expected, "{case}");
        }
        let malformed = [
            ("empty grid", SmoothedDoseTransportQuery { grid: Arc::from([]), ..query() }),
            (
                "repeated dose",
                SmoothedDoseTransportQuery { grid: Arc::from([1.0, 1.0]), ..query() },
            ),
            ("nan dose", SmoothedDoseTransportQuery { grid: Arc::from([f64::NAN]), ..query() }),
            ("zero bandwidth", SmoothedDoseTransportQuery { bandwidth: 0.0, ..query() }),
            (
                "infinite bandwidth",
                SmoothedDoseTransportQuery { bandwidth: f64::INFINITY, ..query() },
            ),
            (
                "reversed dose support",
                SmoothedDoseTransportQuery { dose_support: (4.0, 0.0), ..query() },
            ),
            (
                "dose equal to outcome",
                SmoothedDoseTransportQuery { dose: VariableId::from_raw(2), ..query() },
            ),
            (
                "target equal to source population",
                SmoothedDoseTransportQuery { target_population: Arc::from("trial"), ..query() },
            ),
            (
                "blank density provenance",
                SmoothedDoseTransportQuery { density_provenance: Arc::from(" "), ..query() },
            ),
        ];
        for (case, malformed) in malformed {
            assert!(malformed.validate().is_err(), "{case}: {malformed:?}");
        }
        let transport = query().transport_query();
        assert!(transport.validate().is_ok());
        assert_eq!(&*transport.source_experiments, &[VariableId::from_raw(1)]);
    }
}
