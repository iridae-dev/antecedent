//! One complete response-grid row, a named functional of a randomized-dose
//! response curve with per-dose support, and its portable, independently consumable
//! artifact.
//!
//! Exactly one named functional is requested per call (`level`, `derivative` or
//! `contrast`), on a fixed, caller-declared bandwidth. Level and contrast claims,
//! derivative claims and the simultaneous band are separate: a derivative needs a
//! derivative claim, a level or contrast needs a pointwise-level claim, and the
//! simultaneous band is not supported (`dose_grid.no_simultaneous_band_method`). Every interval
//! is pointwise with calibration `not_measured`: no coverage claim is made, and the
//! smoothing bias is not included. A dose that is not supported (outside the observed
//! range, or with too little local weight) is refused, never extrapolated;
//! [`dose_support_table`] shows the per-dose labels without refusing.
//!
//! [`DoseGridFunctional::evaluate`] runs and seals the row;
//! [`DoseGridFunctional::consume`] recomputes the local-quadratic fit from the
//! exported table and refuses any resealed change of premise, table or value.
//! A `quadratic_mean` request explicitly attests an exact quadratic conditional mean;
//! polynomial reproduction accounts for its zero smoothing bias, with sampling
//! calibration still `not_measured`. Its artifact binds this additional premise and feature.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_estimate::dose_grid_functional::{
    BiasAwareDoseGrid, ClaimSet, DoseDesign, DoseFunctional, DoseGridRequest, IntervalCalibration,
};
pub use antecedent_io::dose_grid_functional_artifact::{
    DOSE_GRID_ARTIFACT_FEATURE, DOSE_GRID_ARTIFACT_VERSION, DOSE_GRID_BAND_CLOSED,
    DOSE_GRID_INFERENCE_CLAIM, DOSE_GRID_QUADRATIC_FEATURE, DoseClaimsWire, DoseContrastWire,
    DoseFunctionalWire, DoseGridArtifactError, DoseGridArtifactWire, DoseGridConsumeLimits,
    DoseGridRequestWire, DoseGridResultWire, DosePointWire, DoseSupportWire, dose_grid_calibration,
    dose_support_table,
};
pub use antecedent_io::dose_grid_functional_artifact::{
    DOSE_GRID_BAND_BIAS_AWARE, DOSE_GRID_BIAS_AWARE_FEATURE, DoseBiasAwareRequestWire,
    DoseBiasAwareResultWire,
};

use crate::error::CausalError;
use crate::support::unit::{SupportKey, UnitId, begin_publication};

/// Evaluate the row with bias-aware intervals and, for a grid, a simultaneous band.
///
/// Deprecated since 3.1.0 in favour of its compiled route, which the deprecation note
/// names. This forwards to [`antecedent_estimate::dose_grid_functional::estimate_dose_grid_bias_aware`].
///
/// # Errors
/// The ordinary refusals of the row; a curvature bound that is negative or not finite; fewer
/// than two band replicates for a grid; a singular local fit; admission or cancellation.
#[deprecated(
    since = "3.1.0",
    note = "use the compiled DoseGridBiasAware route, which calls this kernel function with the same inputs"
)]
pub fn estimate_dose_grid_bias_aware(
    request: &antecedent_estimate::dose_grid_functional::DoseGridRequest<'_>,
    curvature_bound: f64,
    band_replicates: usize,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<
    antecedent_estimate::dose_grid_functional::BiasAwareDoseGrid,
    antecedent_estimate::EstimationError,
> {
    antecedent_estimate::dose_grid_functional::estimate_dose_grid_bias_aware(
        request,
        curvature_bound,
        band_replicates,
        ctx,
    )
}

/// A sealed or consumed dose-grid functional answer.
#[derive(Clone, Debug, PartialEq)]
pub struct DoseGridFunctional {
    artifact: DoseGridArtifactWire,
}

impl DoseGridFunctional {
    /// Run the named functional on a declared request and seal it with its digests.
    ///
    /// # Errors
    /// A typed refusal whose detail is one of `dose_grid.graph_not_certified`,
    /// `dose_grid.no_simultaneous_band_method`, `dose_grid.derivative_without_claim`,
    /// `dose_grid.level_without_claim`, `dose_grid.invalid_request`,
    /// `dose_grid.bandwidth_outside_range`, `dose_grid.unsupported_dose`,
    /// `dose_grid.insufficient_local_weight` or `dose_grid.non_finite_result`; see
    /// [`DoseGridArtifactError::refusal`].
    pub fn evaluate(request: DoseGridRequestWire) -> Result<Self, DoseGridArtifactError> {
        Self::evaluate_with_context(
            request,
            &antecedent_core::ExecutionContext::production_default(0),
        )
    }

    /// Wrap an artifact sealed by this crate.
    pub(crate) const fn from_artifact(artifact: DoseGridArtifactWire) -> Self {
        Self { artifact }
    }

    /// Evaluate with bounded worker, memory and cancellation controls.
    /// # Errors
    /// As [`Self::evaluate`], including execution refusals.
    pub fn evaluate_with_context(
        request: DoseGridRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, DoseGridArtifactError> {
        if request.bias_aware.is_some() {
            return crate::Study::seal_dose_grid_bias_aware(request, ctx)
                .map(|result| result.sealed);
        }
        // A `quadratic_mean` request attests an exact quadratic conditional mean: its answer is
        // the quadratic-dose unit's estimand, not the smoother's.
        let quadratic_mean = request.quadratic_mean;
        #[allow(clippy::match_bool, reason = "the publication scanner reads a literal match")]
        let publication = match quadratic_mean {
            true => begin_publication(
                Some(ctx),
                &SupportKey::Unit(UnitId::new("estimate.quadratic_dose")),
                "DoseGridFunctional::evaluate_with_context",
            ),
            false => begin_publication(
                Some(ctx),
                &SupportKey::Unit(UnitId::new("estimate.dose_grid_functional")),
                "DoseGridFunctional::evaluate_with_context",
            ),
        }
        .map_err(|error| DoseGridArtifactError::Refused {
            code: error.code(),
            detail: antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED.to_owned(),
            message: error.to_string(),
        })?;
        publication.finish(
            DoseGridArtifactWire::seal_with_context(request, ctx).map(|artifact| Self { artifact }),
        )
    }

    /// Consume with bounded worker, memory and cancellation controls.
    /// # Errors
    /// As [`Self::consume`], including execution refusals.
    pub fn consume_with_context(
        bytes: &[u8],
        limits: DoseGridConsumeLimits,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, DoseGridArtifactError> {
        Ok(Self { artifact: DoseGridArtifactWire::consume_typed_with_context(bytes, limits, ctx)? })
    }

    /// Consume an exported artifact by recomputing the local-quadratic fit from its
    /// embedded dose/outcome table.
    ///
    /// # Errors
    /// Corruption, an unknown version, a changed digest or premise, or a stored result
    /// that does not replay bit for bit.
    pub fn consume(
        bytes: &[u8],
        limits: DoseGridConsumeLimits,
    ) -> Result<Self, DoseGridArtifactError> {
        Ok(Self { artifact: DoseGridArtifactWire::consume_typed(bytes, limits)? })
    }

    /// Export the artifact.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, DoseGridArtifactError> {
        self.artifact
            .export()
            .map_err(|error| DoseGridArtifactError::Undecodable(error.to_string()))
    }

    /// The stored request (premises and compact table).
    #[must_use]
    pub fn request(&self) -> &DoseGridRequestWire {
        &self.artifact.request
    }

    /// The result.
    #[must_use]
    pub fn result(&self) -> &DoseGridResultWire {
        &self.artifact.result
    }

    /// `(premises digest, data digest)`.
    #[must_use]
    pub fn digests(&self) -> (&str, &str) {
        (&self.artifact.premises_digest, &self.artifact.data_digest)
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &DoseGridArtifactWire {
        &self.artifact
    }
}

impl From<DoseGridArtifactError> for CausalError {
    fn from(error: DoseGridArtifactError) -> Self {
        let (code, detail) = error.refusal();
        CausalError::Compile {
            message: format!("{}{code}: {detail}: {error}", crate::error::REASON_PREFIX),
        }
    }
}
