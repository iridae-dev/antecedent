//! The declaration of a nowcast: everything the predictive law is computed from.
//!
//! The declaration is the request and the wire at once. Real numbers are stored as IEEE bit
//! patterns, so an artifact reproduces the declared parameters and data exactly. The state-space
//! model is declared with fixed parameters: nothing here estimates a parameter.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, RollingErrorOrigin, SourceDeclaration, SourceId,
};
use antecedent_core::SemanticDigest;

use super::compile::covariance_digest;
use super::refusal::{NowcastRefusal, parameter};
use serde::{Deserialize, Serialize};

/// Serde adapters that store reals as `u64` bit patterns.
pub(super) mod bits {
    /// One real.
    pub(in crate::nowcast_artifact) mod scalar {
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        #[allow(
            clippy::trivially_copy_pass_by_ref,
            reason = "serde serialize_with takes the field by reference"
        )]
        pub(in crate::nowcast_artifact) fn serialize<S: Serializer>(
            value: &f64,
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            value.to_bits().serialize(serializer)
        }

        pub(in crate::nowcast_artifact) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<f64, D::Error> {
            u64::deserialize(deserializer).map(f64::from_bits)
        }
    }

    /// A sequence of reals.
    pub(in crate::nowcast_artifact) mod vector {
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        pub(in crate::nowcast_artifact) fn serialize<S: Serializer>(
            values: &[f64],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            let bits: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
            bits.serialize(serializer)
        }

        pub(in crate::nowcast_artifact) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<f64>, D::Error> {
            let bits = Vec::<u64>::deserialize(deserializer)?;
            Ok(bits.into_iter().map(f64::from_bits).collect())
        }
    }

    /// A sequence of reals each of which may be absent.
    pub(in crate::nowcast_artifact) mod optional_vector {
        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        pub(in crate::nowcast_artifact) fn serialize<S: Serializer>(
            values: &[Option<f64>],
            serializer: S,
        ) -> Result<S::Ok, S::Error> {
            let bits: Vec<Option<u64>> =
                values.iter().map(|value| value.map(f64::to_bits)).collect();
            bits.serialize(serializer)
        }

        pub(in crate::nowcast_artifact) fn deserialize<'de, D: Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Vec<Option<f64>>, D::Error> {
            let bits = Vec::<Option<u64>>::deserialize(deserializer)?;
            Ok(bits.into_iter().map(|value| value.map(f64::from_bits)).collect())
        }
    }
}

/// A linear-Gaussian state equation with declared parameters:
/// `alpha_{t+1} = T alpha_t + c_t + R eps_t`, `eps_t ~ N(0, Q)`, `alpha_0 ~ N(a0, P0)`.
///
/// Every matrix is dense and row-major. The parameters are declared, not fitted: the route
/// does not estimate them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateSpaceDeclaration {
    /// Number of states `n`.
    pub n_states: usize,
    /// Number of state disturbances `r`.
    pub n_shocks: usize,
    /// `T`, `n x n`.
    #[serde(with = "bits::vector")]
    pub transition: Vec<f64>,
    /// `R`, `n x r`.
    #[serde(with = "bits::vector")]
    pub disturbance_loading: Vec<f64>,
    /// `Q`, `r x r`.
    #[serde(with = "bits::vector")]
    pub state_cov: Vec<f64>,
    /// The initial mean `a0`, `n` entries.
    #[serde(with = "bits::vector")]
    pub initial_mean: Vec<f64>,
    /// The initial covariance `P0`, `n x n`.
    #[serde(with = "bits::vector")]
    pub initial_cov: Vec<f64>,
    /// The deterministic input `c_t` of the transition from period `t` to `t + 1`, one row of
    /// `n` entries per period, concatenated. Empty for no input.
    #[serde(with = "bits::vector")]
    pub state_input: Vec<f64>,
}

/// A latent series `x_s = l_s' alpha`, named, read from the states by its loading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LatentSeries {
    /// The name observed series and targets refer to.
    pub name: String,
    /// The loading `l_s`, one entry per state.
    #[serde(with = "bits::vector")]
    pub loading: Vec<f64>,
}

impl LatentSeries {
    /// The latent series that is state coordinate `state` of `n_states`.
    #[must_use]
    pub fn selecting(name: impl Into<String>, n_states: usize, state: usize) -> Self {
        let mut loading = vec![0.0; n_states];
        if let Some(slot) = loading.get_mut(state) {
            *slot = 1.0;
        }
        Self { name: name.into(), loading }
    }
}

/// What a window aggregate computes over the periods of its window.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub enum WindowKind {
    /// The sum over the window.
    Sum,
    /// The mean over the window.
    Mean,
    /// The value at the last period of the window.
    EndOfWindow,
}

/// A series observed through window aggregates of a latent series, with its values.
///
/// Window `k` covers clock periods `offset + k * stride .. offset + k * stride + length` and is
/// the observation `name[k]`. A quarterly sum on a monthly clock is `length = 3`, `stride = 3`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservedSeries {
    /// The name of the observed series; its windows are named `name[k]`.
    pub name: String,
    /// The latent series the windows aggregate.
    pub latent: String,
    /// The aggregate.
    pub kind: WindowKind,
    /// Periods per window.
    pub length: usize,
    /// Periods between window starts.
    pub stride: usize,
    /// The period of the first window's start.
    pub offset: usize,
    /// Keep a trailing window that runs past the clock as not yet observable. When `false`,
    /// such a window refuses.
    pub allow_incomplete_trailing: bool,
    /// The variance of the observation noise of every window value.
    #[serde(with = "bits::scalar")]
    pub variance: f64,
    /// One value per window, in window order; `None` is not observed (a ragged edge or a missing
    /// value). Nothing is imputed or padded. A window that runs past the clock has no value.
    #[serde(with = "bits::optional_vector")]
    pub values: Vec<Option<f64>>,
}

/// One term of a weighted target: a latent series at one clock period.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetTerm {
    /// The latent series.
    pub latent: String,
    /// The clock period.
    pub period: usize,
    /// The weight; not zero.
    #[serde(with = "bits::scalar")]
    pub weight: f64,
}

/// A functional of the latent series whose predictive law the nowcast returns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub enum NowcastTarget {
    /// A window aggregate of one latent series over clock periods `start .. start + length`.
    /// The window must lie inside the clock.
    Window {
        /// The name of the functional.
        name: String,
        /// The latent series.
        latent: String,
        /// The aggregate.
        kind: WindowKind,
        /// The first period.
        start: usize,
        /// Periods in the window.
        length: usize,
    },
    /// A weighted combination of latent series at declared periods.
    Weighted {
        /// The name of the functional.
        name: String,
        /// The terms.
        terms: Vec<TargetTerm>,
    },
}

impl NowcastTarget {
    /// The name of the functional.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Window { name, .. } | Self::Weighted { name, .. } => name,
        }
    }
}

/// The coordinates the law is declared under. Each label becomes a digest in the law's
/// declaration, so a law is never taken for a law of another population, regime or unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NowcastScope {
    /// The population the quantity is about.
    pub population: String,
    /// The regime it is evaluated in.
    pub regime: String,
    /// The units of the functionals.
    pub units: String,
    /// The intervention the law is computed under.
    pub intervention: String,
    /// Identities of the evidence records the law is assessed with, as 64-character hex
    /// digests.
    pub evidence: Vec<String>,
}

/// The estimator of the base-forecast error covariance `W` of a reconciliation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub enum ErrorCovarianceDeclaration {
    /// `W = I`: ordinary least squares.
    Identity,
    /// A declared diagonal, one variance per structure row: the aggregates in declared order,
    /// then the bottom series in declared order.
    VarianceScaling {
        /// The variances; finite and positive.
        #[serde(with = "bits::vector")]
        variances: Vec<f64>,
    },
    /// Shrinkage toward the diagonal estimated from declared error rows.
    Shrinkage {
        /// The series of the columns of `data`.
        names: Vec<String>,
        /// Number of error rows.
        rows: usize,
        /// Row-major error rows, `rows x names.len()`.
        #[serde(with = "bits::vector")]
        data: Vec<f64>,
    },
}

impl ErrorCovarianceDeclaration {
    /// A ledger declaration binding the ordered shrinkage error rows to their training and
    /// test sources. Add it to the ledger before requesting ledger-checked reconciliation.
    ///
    /// # Errors
    /// The estimator does not use a valid error matrix or there is not one origin per row.
    pub fn rolling_error_source(
        &self,
        label: impl Into<String>,
        origins: Vec<RollingErrorOrigin>,
    ) -> Result<SourceDeclaration, NowcastRefusal> {
        let (rows, content) = self.rolling_sample()?;
        if origins.len() != rows {
            return Err(parameter(format!(
                "expected one training and test pair for each of the {rows} error rows"
            )));
        }
        Ok(SourceDeclaration::rolling_errors(label, origins, content))
    }

    /// Bind the exact shrinkage error sample to active and held-out ledger sources.
    ///
    /// # Errors
    /// Invalid or mismatched error rows, unknown or retired sources, or overlap at an origin.
    pub(super) fn admit_rolling_errors(
        &self,
        ledger: &EvidenceLedger,
        source: SourceId,
    ) -> Result<(), NowcastRefusal> {
        let (rows, content) = self.rolling_sample()?;
        ledger.require_held_out_errors(source, rows, content).map_err(|error| {
            NowcastRefusal::of(
                error.code,
                "reconcile",
                error.detail,
                error.message,
                "supply the registered error sample with known, held-out test observations at each origin",
            )
        })
    }

    fn rolling_sample(&self) -> Result<(usize, SemanticDigest), NowcastRefusal> {
        let Self::Shrinkage { names, rows, data } = self else {
            return Err(parameter("rolling error sources require shrinkage with an error sample"));
        };
        if *rows < 2
            || names.is_empty()
            || rows.checked_mul(names.len()) != Some(data.len())
            || data.iter().any(|value| !value.is_finite())
        {
            return Err(parameter(
                "rolling errors need a finite matrix with at least two rows and one series",
            ));
        }
        Ok((*rows, SemanticDigest::from_bytes(covariance_digest(self))))
    }
}

/// One term of an aggregate row of a summing structure.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructureTerm {
    /// The bottom series.
    pub bottom: String,
    /// The weight; not zero.
    #[serde(with = "bits::scalar")]
    pub weight: f64,
}

/// One aggregate row of a summing structure: `name = sum of weight * bottom`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StructureRow {
    /// The name of the aggregate; the name of a coordinate of the base law.
    pub name: String,
    /// The bottom series it sums.
    pub terms: Vec<StructureTerm>,
}

impl StructureRow {
    /// The aggregate `name` as the plain sum of the `bottom` series.
    #[must_use]
    pub fn sum_of(name: impl Into<String>, bottom: &[&str]) -> Self {
        Self {
            name: name.into(),
            terms: bottom
                .iter()
                .map(|series| StructureTerm { bottom: (*series).to_owned(), weight: 1.0 })
                .collect(),
        }
    }
}

/// A declared aggregation structure and how its base-forecast errors are estimated.
///
/// The structure is declared, never inferred from names or from data. Every coordinate of the
/// base law is a row of the structure: the aggregates and the bottom series, by name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReconciliationDeclaration {
    /// The bottom-level series, in column order.
    pub bottom: Vec<String>,
    /// The aggregate rows, in declared order.
    pub aggregates: Vec<StructureRow>,
    /// The estimator of the base-forecast error covariance.
    pub covariance: ErrorCovarianceDeclaration,
    /// The number of joint draws of the base law that are reconciled.
    pub draws: usize,
    /// The seed of the base draws.
    pub seed: u64,
}

/// A nowcast: a declared linear-Gaussian state-space model, series observed at their own
/// frequencies through window aggregates of its latent series, a ragged edge, the functionals
/// whose predictive law is wanted, and optionally a reconciliation of that law over a declared
/// aggregation structure.
///
/// The model's parameters are declared. The route does not estimate them; fitting is a
/// separate capability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NowcastDeclaration {
    /// The state equation and the initial law.
    pub model: StateSpaceDeclaration,
    /// The number of periods of the base clock. It must cover every target window.
    pub clock: usize,
    /// The latent series.
    pub latent: Vec<LatentSeries>,
    /// The observed series with their window aggregates and values.
    pub observed: Vec<ObservedSeries>,
    /// The functionals whose joint predictive law is returned.
    pub targets: Vec<NowcastTarget>,
    /// The coordinates the law is declared under.
    pub scope: NowcastScope,
    /// Also return the smoothed state means.
    pub smooth: bool,
    /// Reconcile the predictive law over a declared aggregation structure.
    pub reconciliation: Option<ReconciliationDeclaration>,
}
