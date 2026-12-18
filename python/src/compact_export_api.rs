//! Bounded Python bridge for the compact runtime export.
//!
//! Python declares the coefficient vector, covariance, basis, per-input support and refusal mask
//! as JSON; the validation, canonical ordering, the identity, the container, the independent
//! verifier and every refusal (out of support, masked, tampered, wrong identity) are Rust's. A
//! refusal comes back as structured JSON for the Python layer to raise as its own exception
//! type.
//!
//! The export evaluates a point prediction and a model-based standard error only; the standard
//! error is labelled `model_based_sqrt_phi_v_phi` with calibration `not_measured` and is never an
//! interval.

use std::collections::BTreeMap;

use crate::bridge::{RefusalJson, check_declared_size};
use antecedent::analysis::compact_export::{
    CompactExport, ExportInput, ExportLimits, ExportQuery, ExportRefusal, ExportSpec, MaskRegion,
    PointWithSe, QueryValue, TermSpec, evaluate_export_with_refusal,
};
use antecedent::io::quantity_wire::ScientificQuantityWire;
use pyo3::prelude::*;

use crate::{detach_catch, value_err_code};

/// A bounded-input error carrying the registered `invalid_argument` code.
fn invalid_argument(message: String) -> PyErr {
    value_err_code(antecedent::reason::reason_code!("invalid_argument"), message)
}

/// The family kind the Python exporter wraps the artifact under (`compact_export.py`).
const FAMILY_KIND: &str = "compact_runtime_export_v1";

type BuildPayload = (Option<String>, Option<Vec<u8>>, Option<String>);
type ConsumePayload = (Option<String>, Option<String>);

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecJson {
    response: ScientificQuantityWire,
    inputs: Vec<ExportInput>,
    terms: Vec<TermSpec>,
    coefficients: Vec<f64>,
    covariance: Vec<f64>,
    mask: Vec<MaskRegion>,
}

/// One query value; a `null` number is the non-finite sentinel and is refused by the export.
#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum QueryJson {
    Number(Option<f64>),
    Level(String),
}

fn refusal_value(error: &ExportRefusal, stage: &'static str) -> serde_json::Value {
    RefusalJson::new(error.code, stage, error.detail, &error.to_string())
        .field("offending", &error.subject)
        .value()
}

fn refusal_json(error: &ExportRefusal, stage: &'static str) -> String {
    refusal_value(error, stage).to_string()
}

fn point_value(point: &PointWithSe) -> serde_json::Value {
    serde_json::json!({
        "point": point.point,
        "model_based_se": point.model_based_se,
        "se_basis": point.se_basis,
        "calibration": point.calibration,
        "export_identity": point.export_identity,
    })
}

fn check_size(text: &str) -> PyResult<()> {
    check_declared_size(text, "compact export")
}

fn body_json(export: &CompactExport) -> PyResult<String> {
    serde_json::to_string(&serde_json::json!({
        "identity": export.identity(),
        "body": export.body(),
    }))
    .map_err(|e| invalid_argument(format!("compact_export.encode: {e}")))
}

/// The export a saved container holds, refused as the container reader refuses it.
fn family_artifact(container: &[u8]) -> Result<Vec<u8>, ExportRefusal> {
    crate::bridge::family_input_io(container, FAMILY_KIND).map_err(|error| ExportRefusal {
        code: antecedent::reason::reason_code!("invalid_argument"),
        detail: antecedent::reason::reason_details::compact_export::CONTAINER_INVALID,
        subject: error.to_string(),
    })
}

fn limits_of(max_bytes: Option<usize>) -> ExportLimits {
    let mut limits = ExportLimits::default();
    if let Some(max_bytes) = max_bytes {
        limits.max_bytes = max_bytes;
    }
    limits
}

/// Build and seal an export: `(summary json, artifact bytes, refusal json)`.
#[pyfunction]
fn build_compact_export(
    py: Python<'_>,
    spec_json: &str,
    artifact_id: &str,
) -> PyResult<BuildPayload> {
    check_size(spec_json)?;
    let parsed: SpecJson =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(spec_json)?)
            .map_err(|e| invalid_argument(format!("compact_export.invalid_request: {e}")))?;
    let spec = ExportSpec {
        response: parsed.response,
        inputs: parsed.inputs,
        terms: parsed.terms,
        coefficients: parsed.coefficients,
        covariance: parsed.covariance,
        mask: parsed.mask,
    };
    let artifact_id = artifact_id.to_owned();
    detach_catch(py, move || {
        let built = CompactExport::build(spec).and_then(|export| {
            let bytes = export.to_bytes(&artifact_id)?;
            Ok((export, bytes))
        });
        match built {
            Ok((export, bytes)) => {
                let identity = serde_json::json!(export.identity());
                let container = crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?;
                Ok((Some(body_json(&export)?), Some(container), None))
            }
            Err(error) => Ok((None, None, Some(refusal_json(&error, "build")))),
        }
    })
}

/// Independently verify an artifact against the identity the caller retained:
/// `(summary json, refusal json)`.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity, max_bytes=None))]
fn consume_compact_export(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: String,
    max_bytes: Option<crate::bridge::Limit<usize>>,
) -> PyResult<ConsumePayload> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    let limits = limits_of(max_bytes);
    detach_catch(py, move || {
        match family_artifact(artifact)
            .and_then(|bytes| CompactExport::consume(&bytes, &limits, &expected_identity))
        {
            Ok(export) => Ok((Some(body_json(&export)?), None)),
            Err(error) => Ok((None, Some(refusal_json(&error, "consume")))),
        }
    })
}

/// Verify, then evaluate every query: `(results json, refusal json)`.
///
/// `queries_json` is a JSON array of `{variable_id: {"number": x} | {"level": name}}` objects.
/// The result is a JSON array with one `{"ok": {...}}` or `{"refusal": {...}}` per query, in
/// order; a verification refusal comes back in the second slot instead.
#[pyfunction]
#[pyo3(signature = (artifact, expected_identity, queries_json, max_bytes=None))]
fn evaluate_compact_export(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity: String,
    queries_json: &str,
    max_bytes: Option<crate::bridge::Limit<usize>>,
) -> PyResult<ConsumePayload> {
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    check_size(queries_json)?;
    let parsed: Vec<BTreeMap<String, QueryJson>> =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(queries_json)?)
            .map_err(|e| invalid_argument(format!("compact_export.invalid_query: {e}")))?;
    let queries: Vec<ExportQuery> = parsed
        .into_iter()
        .map(|values| ExportQuery {
            values: values
                .into_iter()
                .map(|(name, value)| {
                    let value = match value {
                        QueryJson::Number(x) => QueryValue::Number(x.unwrap_or(f64::NAN)),
                        QueryJson::Level(level) => QueryValue::Level(level),
                    };
                    (name, value)
                })
                .collect(),
        })
        .collect();
    // Built on the calling thread: the Execution's policy is thread-local.
    let ctx = crate::execution_api::context(0);
    let limits = limits_of(max_bytes);
    detach_catch(py, move || {
        match family_artifact(artifact)
            .and_then(|bytes| CompactExport::consume(&bytes, &limits, &expected_identity))
        {
            Ok(export) => {
                let results: Vec<serde_json::Value> = queries
                    .iter()
                    .map(|query| match evaluate_export_with_refusal(&export, query, Some(&ctx)) {
                        Ok(point) => serde_json::json!({ "ok": point_value(&point) }),
                        Err(error) => {
                            serde_json::json!({ "refusal": refusal_value(&error, "evaluate") })
                        }
                    })
                    .collect();
                Ok((Some(serde_json::Value::Array(results).to_string()), None))
            }
            Err(error) => Ok((None, Some(refusal_json(&error, "consume")))),
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_compact_export, m)?)?;
    m.add_function(wrap_pyfunction!(consume_compact_export, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_compact_export, m)?)
}
