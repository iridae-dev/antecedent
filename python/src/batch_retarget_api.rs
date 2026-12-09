//! Python execution boundary for the batch retarget.
//!
//! The Rust [`BatchRetargetReport`] crosses as a dictionary (points, joint covariance,
//! contrasts, failed members, the max-t simultaneous interval, and the tidy rows) and the
//! Python wrapper parses it into frozen dataclasses. Each immutable completion retains
//! exactly the score tables of its own execution.

use antecedent::prelude::{ExecutionContext, VariableId};
use antecedent::{
    BatchRetargetError, BatchRetargetReport, BatchRetargetRequest, BatchScores, MemberFailure,
    RetargetClaim, RetargetContrast,
};
use pyo3::prelude::*;

use crate::ate_api::PyCompletedBatch;
use crate::transport_z_api::to_py_json;

/// `(name, query index, weights, depends_on names)` of one claim.
type ClaimSpec = (String, usize, Vec<f64>, Vec<String>);
/// `(name, [(claim name, coefficient)])` of one contrast.
type ContrastSpec = (String, Vec<(String, f64)>);

fn retarget_error(error: BatchRetargetError) -> PyErr {
    let fields = error.refusal_fields();
    crate::preflight_api::with_refusal_fields(
        crate::refusal(error.code, format!("{}: {}", error.detail, error.message)),
        Some(&fields),
    )
}

/// Standing of a member that produced no point: a support refusal is `not_supported`; any
/// other failure leaves support undecided.
fn failure_support_status(failure: &MemberFailure) -> &'static str {
    if failure.support_refused { "not_supported" } else { NOT_ASSESSED }
}

/// Support was not decided: the verdict of a member that failed for a reason other than a
/// support refusal.
const NOT_ASSESSED: &str = "not_assessed";

/// Family standing rolled up from the members' own standings: `supported` when there are
/// members and every one is supported, `partial` when some are, `not_supported` when any is
/// refused, else `not_assessed`; and whether any member's support was decided.
#[pyfunction]
fn retarget_support_standing(members: Vec<String>) -> (&'static str, bool) {
    let supported = members.iter().filter(|m| m.as_str() == "supported").count();
    let assessed = members.iter().any(|m| m != NOT_ASSESSED);
    let standing = if !members.is_empty() && supported == members.len() {
        "supported"
    } else if supported > 0 {
        "partial"
    } else if members.iter().any(|m| m == "not_supported") {
        "not_supported"
    } else {
        NOT_ASSESSED
    };
    (standing, assessed)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(retarget_support_standing, module)?)
}

fn failure_json(failure: &MemberFailure) -> serde_json::Value {
    serde_json::json!({
        "reason_code": failure.reason_code,
        "detail": failure.detail,
        "message": failure.message,
        "support_refused": failure.support_refused,
        "refusal_fields": failure.fields.as_deref().map(crate::preflight_api::refusal_fields_value),
    })
}

/// The simultaneous max-t band of a complete family (`published`), or the typed refusal that
/// makes the family incomplete (`unavailable`); a bad level or draw count and a cancelled
/// context raise.
fn band_json(
    report: &BatchRetargetReport,
    level: f64,
    seed: u64,
    draws: u32,
    ctx: &ExecutionContext,
) -> PyResult<serde_json::Value> {
    match report.simultaneous_interval(level, seed, draws, ctx) {
        Ok(band) => Ok(serde_json::json!({
            "status": "published",
            "support_status": band.support_status.as_str(),
            "level": band.level,
            "seed": band.seed,
            "draws": band.draws,
            "critical_value": band.critical_value,
            "members": band.members.iter().map(|m| serde_json::json!({
                "name": m.name,
                "value": m.value,
                "std_error": m.std_error,
                "lower": m.lower,
                "upper": m.upper,
            })).collect::<Vec<_>>(),
        })),
        Err(error)
            if matches!(
                error.detail,
                antecedent::reason::reason_details::batch_retarget::PARTIAL_FAMILY
                    | antecedent::reason::reason_details::batch_retarget::POINT_ONLY_MEMBER
                    | antecedent::reason::reason_details::batch_retarget::COVARIANCE_UNAVAILABLE
            ) =>
        {
            Ok(serde_json::json!({
                "status": "unavailable",
                "reason_code": error.code,
                "detail": error.detail,
                "message": error.message,
            }))
        }
        // A bad level or draw count and a cancelled context are refusals, never a band.
        Err(error) => Err(retarget_error(error)),
    }
}

fn report_json(report: &BatchRetargetReport, simultaneous: serde_json::Value) -> serde_json::Value {
    let claims: Vec<_> = report
        .claims
        .iter()
        .map(|claim| match &claim.outcome {
            Ok(point) => serde_json::json!({
                "name": claim.name,
                "query_index": claim.query_index,
                "estimand": claim.estimand,
                "status": if point.std_error.is_some() { "ok" } else { "point_only" },
                "support_status": point.support_status.as_str(),
                "value": point.value,
                "std_error": point.std_error,
                "uncertainty_kind": point.uncertainty_kind.as_str(),
                "n_eff": point.n_eff,
                "n_eff_by_arm": point.n_eff_by_arm,
                "propensity_range": point.propensity_range.map(|(lo, hi)| [lo, hi]),
                "nuisance_provenance": point.nuisance_provenance,
                "diagnostics": point.diagnostics,
                "reference_df": point.reference_df,
                "failure": serde_json::Value::Null,
            }),
            Err(failure) => serde_json::json!({
                "name": claim.name,
                "query_index": claim.query_index,
                "estimand": claim.estimand,
                "status": "failed",
                "support_status": failure_support_status(failure),
                "failure": failure_json(failure),
            }),
        })
        .collect();
    let contrasts: Vec<_> = report
        .contrasts
        .iter()
        .map(|contrast| match &contrast.outcome {
            Ok(point) => serde_json::json!({
                "name": contrast.name,
                "terms": contrast.terms,
                "status": if point.std_error.is_some() { "ok" } else { "point_only" },
                "support_status": point.support_status.as_str(),
                "value": point.value,
                "std_error": point.std_error,
                "uncertainty_kind": point.uncertainty_kind.as_str(),
                "failure": serde_json::Value::Null,
            }),
            Err(failure) => serde_json::json!({
                "name": contrast.name,
                "terms": contrast.terms,
                "status": "failed",
                "support_status": failure_support_status(failure),
                "failure": failure_json(failure),
            }),
        })
        .collect();
    let covariance = report.covariance.as_ref().map(|c| {
        let dim = c.matrix.dim;
        let rows: Vec<Vec<f64>> =
            (0..dim).map(|i| (0..dim).map(|j| c.matrix.get(i, j)).collect()).collect();
        serde_json::json!({ "names": c.names, "matrix": rows })
    });
    let rows: Vec<_> = report
        .tidy_rows()
        .into_iter()
        .map(|row| {
            serde_json::json!({
                "family_id": row.family_id,
                "family_complete": row.family_complete,
                "family_size": row.family_size,
                "family_failed": row.family_failed,
                "kind": row.kind.as_str(),
                "name": row.name,
                "estimand": row.estimand,
                "status": row.status,
                "value": row.value,
                "std_error": row.std_error,
                "uncertainty_kind": row.uncertainty_kind,
                "simultaneous_interval": row.simultaneous_interval,
                "support_status": row.support_status,
                "n_eff": row.n_eff,
                "refusal_code": row.refusal_code,
                "refusal_detail": row.refusal_detail,
                "refusal_message": row.refusal_message,
                "diagnostics": row.diagnostics,
                "query_index": row.query_index,
                "scores_source": row.scores_source,
                "snapshot_id": row.snapshot_id,
                "estimator_fingerprint": row.estimator_fingerprint,
                "nuisance_provenance": row.nuisance_provenance,
            })
        })
        .collect();
    let complete = report.complete_family();
    serde_json::json!({
        "family_id": report.family_id,
        "snapshot_id": report.snapshot_id,
        "scores_source": report.scores_source.as_str(),
        "estimator_fingerprint": report.estimator_fingerprint,
        "claims": claims,
        "contrasts": contrasts,
        "covariance": covariance,
        "simultaneous_interval": simultaneous,
        "complete": complete.is_ok(),
        "complete_refusal": complete.as_ref().err().map(|e| serde_json::json!({
            "reason_code": e.code,
            "detail": e.detail,
            "message": e.message,
        })),
        "failed_members": report.failed_members(),
        "point_only_members": report.point_only_members(),
        "inference_claim": "point_only",
        "scope_note": report.scope_note,
        "rows": rows,
    })
}

impl PyCompletedBatch {
    /// Scores belong to this completed execution and never fall back to another run.
    fn current_scores(&self) -> &BatchScores {
        self.inner.scores()
    }

    fn variable_id(&self, name: &str) -> PyResult<VariableId> {
        let at = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| crate::value_err(format!("unknown depends_on {name}")))?;
        Ok(VariableId::from_raw(
            u32::try_from(at).map_err(|_| crate::value_err("too many columns"))?,
        ))
    }

    /// The declared family as a retarget request (claims resolved to column ids).
    fn request_of(
        &self,
        claims: Vec<ClaimSpec>,
        contrasts: Vec<ContrastSpec>,
        expected_snapshot: Option<String>,
    ) -> PyResult<BatchRetargetRequest> {
        let claims = claims
            .into_iter()
            .map(|(name, query_index, weights, depends_on)| {
                Ok::<_, PyErr>(RetargetClaim {
                    name,
                    query_index,
                    weights,
                    depends_on: depends_on
                        .iter()
                        .map(|n| self.variable_id(n))
                        .collect::<PyResult<Vec<_>>>()?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let contrasts = contrasts
            .into_iter()
            .map(|(name, coefficients)| RetargetContrast { name, coefficients })
            .collect();
        Ok(BatchRetargetRequest { claims, contrasts, expected_snapshot })
    }
}

#[pymethods]
impl PyCompletedBatch {
    /// Original-row index every claim's weights must align with: the rows of the scores a
    /// this completion retains. `None` when no
    /// plan has scores; refuses `row_weights_bound_to_snapshot` when plans disagree.
    fn retarget_rows(&self) -> PyResult<Option<Vec<u64>>> {
        let scores = self.current_scores();
        Ok(scores
            .common_rows()
            .map_err(retarget_error)?
            .map(|rows| rows.iter().map(|id| id.get()).collect()))
    }

    /// Always `estimated`: score tables belong to this completed execution.
    #[allow(
        clippy::unnecessary_wraps,
        reason = "the PyO3 method retains the binding's fallible return convention"
    )]
    fn retarget_scores_source(&self) -> PyResult<String> {
        Ok(self.current_scores().source().as_str().to_string())
    }

    /// Identity of the row snapshot the scores a retarget now reads share.
    fn retarget_snapshot(&self) -> PyResult<Option<String>> {
        self.current_scores().snapshot_id().map_err(retarget_error)
    }

    /// Planning-time cost counts of retargeting the declared family: zero nuisance fits (the
    /// retained scores are reused) and the claim, contrast and row counts the reweighting and
    /// the family covariance read. The request is counted as declared, not validated.
    fn retarget_cost(
        &self,
        py: Python<'_>,
        claims: Vec<ClaimSpec>,
        contrasts: Vec<ContrastSpec>,
    ) -> PyResult<Py<PyAny>> {
        let request = self.request_of(claims, contrasts, None)?;
        let estimate = self.current_scores().estimate_retarget_cost(&request);
        let value =
            serde_json::to_value(&estimate).map_err(|error| crate::value_err(error.to_string()))?;
        to_py_json(py, &value)
    }

    /// Retarget a declared family of claims; the report as a dictionary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        claims,
        contrasts,
        *,
        expected_snapshot=None,
        simultaneous_level=0.95,
        simultaneous_seed=0,
        simultaneous_draws=100_000,
    ))]
    fn retarget_family(
        &self,
        py: Python<'_>,
        claims: Vec<ClaimSpec>,
        contrasts: Vec<ContrastSpec>,
        expected_snapshot: Option<String>,
        simultaneous_level: f64,
        simultaneous_seed: u64,
        simultaneous_draws: u32,
    ) -> PyResult<Py<PyAny>> {
        let request = self.request_of(claims, contrasts, expected_snapshot)?;
        let inner = std::sync::Arc::clone(&self.inner);
        let payload = crate::detach_catch(py, move || {
            let ctx = crate::py_execution_context(1, 1);
            let report = inner.retarget(&request, &ctx).map_err(retarget_error)?;
            let band = band_json(
                &report,
                simultaneous_level,
                simultaneous_seed,
                simultaneous_draws,
                &ctx,
            )?;
            Ok(report_json(&report, band))
        })?;
        to_py_json(py, &payload)
    }
}
