//! Compact runtime export: a coefficient vector, its full covariance, the finite basis, the
//! declared support of every input and a refusal mask, sealed under one identity and consumable
//! by an independent verifier that rejects out-of-support and masked queries and tampered
//! identities.
//!
//! Scope. The export evaluates a point prediction `f(x) = b' phi(x)` inside the declared support
//! and outside the refusal mask, and nothing else. The only uncertainty it reports is the
//! model-based standard error `sqrt(phi' V phi)` from the stored covariance, labelled
//! `model_based_sqrt_phi_v_phi` with calibration **`not_measured`**: it is not an interval, not a
//! coverage claim, and carries no extrapolation or misspecification uncertainty.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use antecedent_io::compact_export::{
    CALIBRATION_STATUS, COMPACT_EXPORT_ARTIFACT_KIND, COMPACT_EXPORT_VERSION, CompactExport,
    ExportInput, ExportLimits, ExportQuery, ExportRefusal, ExportScope, ExportSpec, InputSupport,
    MAX_POLYNOMIAL_DEGREE, MaskCondition, MaskRegion, POINT_SCOPE, PointWithSe, QueryValue,
    SE_BASIS, TermSpec, UNCERTAINTY_SCOPE,
};

use antecedent_core::ExecutionContext;

use crate::error::CausalError;
use crate::support::unit::{SupportKey, UnitId, begin_publication};

/// Evaluate `query` against `export`, publishing the compact-export unit.
///
/// Returns the point prediction and its model-based standard error inside the declared support
/// and outside the refusal mask; a query outside either is refused. `ctx` records the support
/// decision when the caller holds one.
///
/// # Errors
///
/// A release build refuses an unsupported unit; the export's own refusal (out of support,
/// masked, malformed query) is returned as a compile error carrying its message.
pub fn evaluate_export(
    export: &CompactExport,
    query: &ExportQuery,
    ctx: Option<&ExecutionContext>,
) -> Result<PointWithSe, CausalError> {
    let publication = begin_publication(
        ctx,
        &SupportKey::Unit(UnitId::new("estimate.compact_runtime_export")),
        "antecedent.compact_export.evaluate_export",
    )?;
    publication.finish(export.evaluate(query).map_err(CausalError::from))
}

/// [`evaluate_export`], keeping the export's typed refusal: a release build's support refusal
/// comes back as an [`ExportRefusal`] with its reason code and detail, the unit as subject.
///
/// # Errors
///
/// As [`evaluate_export`], typed.
pub fn evaluate_export_with_refusal(
    export: &CompactExport,
    query: &ExportQuery,
    ctx: Option<&ExecutionContext>,
) -> Result<PointWithSe, ExportRefusal> {
    let publication = begin_publication(
        ctx,
        &SupportKey::Unit(UnitId::new("estimate.compact_runtime_export")),
        "antecedent.compact_export.evaluate_export",
    )
    .map_err(|error| ExportRefusal {
        code: error.code(),
        detail: error.detail,
        subject: "estimate.compact_runtime_export".to_owned(),
    })?;
    publication.finish(export.evaluate(query))
}

impl From<ExportRefusal> for CausalError {
    fn from(error: ExportRefusal) -> Self {
        CausalError::Compile { message: error.to_string() }
    }
}
