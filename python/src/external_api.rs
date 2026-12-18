//! Bounded Python bridge for binding typed external responses.
//!
//! Python builds the declarations; every identity, check and refusal rule is
//! Rust's. A refusal comes back as structured JSON for the Python layer to
//! raise as its own exception type.

use crate::bridge::{check_declared_len, check_declared_size};
use antecedent::io::external_binding_wire::{
    ColumnResponseWire, ContractWire, RefusalWire, ResponseWire, bind_column, bind_response,
};
use antecedent::io::external_claim_artifact::{ExternalClaimArtifact, ExternalClaimIdentity};
use antecedent::io::external_column_claim_artifact::{
    ExternalColumnClaimArtifact, ExternalColumnIdentity,
};
use numpy::ndarray::Array1;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The family kind an external response claim is saved under.
pub(crate) const CLAIM_KIND: &str = "external_response_claim_v1";
/// The family kind an external column claim is saved under.
const COLUMN_CLAIM_KIND: &str = "external_column_claim_v1";

fn artifact_error(error: impl std::fmt::Display) -> PyErr {
    crate::serialization_err(error.to_string())
}

/// `json.dumps(value, sort_keys=True)`: the text a claim's `identity` property holds and a
/// consumer passes back to load it (`", "` and `": "` separators, keys sorted, non-ASCII escaped).
fn sorted_json_text(value: &serde_json::Value, out: &mut String) {
    use serde_json::Value;
    match value {
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                sorted_json_text(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by(|a, b| a.0.encode_utf16().cmp(b.0.encode_utf16()));
            out.push('{');
            for (index, (key, item)) in entries.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                ascii_json_string(key, out);
                out.push_str(": ");
                sorted_json_text(item, out);
            }
            out.push('}');
        }
        Value::String(text) => ascii_json_string(text, out),
        other => out.push_str(&other.to_string()),
    }
}

fn ascii_json_string(text: &str, out: &mut String) {
    use std::fmt::Write as _;
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='\u{7f}' => out.push(ch),
            other => {
                let mut units = [0_u16; 2];
                for unit in other.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

/// The saved-study container of a claim: its artifact bytes under the identity text the claim
/// reports (`BoundExternalClaim.identity`) and a consumer retains.
pub(crate) fn sealed_claim(
    kind: &str,
    metadata: &impl serde::Serialize,
    bytes: &[u8],
) -> PyResult<Vec<u8>> {
    let metadata = serde_json::to_value(metadata).map_err(artifact_error)?;
    let identity = metadata
        .get("identity")
        .ok_or_else(|| artifact_error("claim metadata names no identity"))?;
    let mut text = String::new();
    sorted_json_text(identity, &mut text);
    crate::bridge::family_output(kind, &serde_json::Value::String(text), bytes)
}

#[pyclass(name = "ExternalClaimArtifact", skip_from_py_object)]
pub(crate) struct PyExternalClaimArtifact {
    // Shared with `program_claims_api`, which binds the same artifact under a program.
    pub(crate) artifact: ExternalClaimArtifact,
}

#[pymethods]
impl PyExternalClaimArtifact {
    #[getter]
    fn source_evidence(&self) -> PyResult<crate::source_evidence_api::PySourceEvidence> {
        crate::source_evidence_api::PySourceEvidence::from_external(self)
    }
    #[staticmethod]
    fn load(data: &[u8], expected_identity_json: &str) -> PyResult<Self> {
        crate::catch_ffi(|| {
            check_declared_len(data.len(), "external claim artifact")?;
            check_declared_size(expected_identity_json, "external claim identity")?;
            let expected: ExternalClaimIdentity =
                crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
                    .map_err(artifact_error)?;
            let data = crate::bridge::family_input(data, CLAIM_KIND)?;
            let artifact = ExternalClaimArtifact::from_bytes_in(
                &data,
                &expected,
                &crate::execution_api::context(0),
            )
            .map_err(artifact_error)?;
            Ok(Self { artifact })
        })
    }

    #[getter]
    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.artifact.metadata()).map_err(artifact_error)
    }

    #[getter]
    fn provenance_label(&self) -> String {
        self.artifact.provenance_label()
    }

    /// One bounded copy into NumPy-owned storage.
    fn values_copy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_owned_array(py, Array1::from(self.artifact.values().to_vec()))
    }

    fn export<'py>(&self, py: Python<'py>, artifact_id: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.artifact.to_bytes(artifact_id).map_err(artifact_error)?;
        let container = sealed_claim(CLAIM_KIND, self.artifact.metadata(), &bytes)?;
        Ok(PyBytes::new(py, &container))
    }
}

/// A bound row-level column: identity and digest, never the rows.
#[pyclass(name = "ExternalColumnClaimArtifact", skip_from_py_object)]
pub(crate) struct PyExternalColumnClaimArtifact {
    artifact: ExternalColumnClaimArtifact,
}

#[pymethods]
impl PyExternalColumnClaimArtifact {
    #[staticmethod]
    fn load(data: &[u8], expected_identity_json: &str) -> PyResult<Self> {
        crate::catch_ffi(|| {
            check_declared_len(data.len(), "external column claim artifact")?;
            check_declared_size(expected_identity_json, "external column claim identity")?;
            let expected: ExternalColumnIdentity =
                crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
                    .map_err(artifact_error)?;
            let data = crate::bridge::family_input(data, COLUMN_CLAIM_KIND)?;
            let artifact = ExternalColumnClaimArtifact::from_bytes_in(
                &data,
                &expected,
                &crate::execution_api::context(0),
            )
            .map_err(artifact_error)?;
            Ok(Self { artifact })
        })
    }

    #[getter]
    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.artifact.metadata()).map_err(artifact_error)
    }

    #[getter]
    fn provenance_label(&self) -> String {
        self.artifact.provenance_label()
    }

    /// Whether `values` is exactly the column this claim was bound to.
    fn covers(&self, values: PyReadonlyArray1<'_, f64>) -> bool {
        let view = values.as_array();
        match view.as_slice() {
            Some(slice) => self.artifact.covers(slice),
            None => self.artifact.covers(&view.to_vec()),
        }
    }

    fn export<'py>(&self, py: Python<'py>, artifact_id: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.artifact.to_bytes(artifact_id).map_err(artifact_error)?;
        let container = sealed_claim(COLUMN_CLAIM_KIND, self.artifact.metadata(), &bytes)?;
        Ok(PyBytes::new(py, &container))
    }
}

/// Bind a row-level column; returns the claim or a structured refusal as JSON.
#[pyfunction]
fn bind_external_column(
    contract_json: &str,
    column_json: &str,
    values: PyReadonlyArray1<'_, f64>,
    causal_contract_id: &str,
) -> PyResult<(Option<PyExternalColumnClaimArtifact>, Option<String>)> {
    crate::catch_ffi(|| {
        check_declared_size(contract_json, "external binding contract")?;
        check_declared_size(column_json, "external binding column")?;
        check_declared_len(values.len()?, "external column rows")?;
        let contract: ContractWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(contract_json)?)
                .map_err(artifact_error)?;
        let column: ColumnResponseWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(column_json)?)
                .map_err(artifact_error)?;
        match bind_column(&contract, &column, values.as_array().to_vec(), causal_contract_id) {
            Ok(artifact) => Ok((Some(PyExternalColumnClaimArtifact { artifact }), None)),
            Err(refusal) => {
                let refusal: RefusalWire = refusal;
                Ok((None, Some(serde_json::to_string(&refusal).map_err(artifact_error)?)))
            }
        }
    })
}

/// Bind a response; returns the claim or a structured refusal as JSON.
#[pyfunction]
fn bind_external_response(
    contract_json: &str,
    response_json: &str,
    causal_contract_id: &str,
) -> PyResult<(Option<PyExternalClaimArtifact>, Option<String>)> {
    crate::catch_ffi(|| {
        check_declared_size(contract_json, "external binding contract")?;
        check_declared_size(response_json, "external binding response")?;
        let contract: ContractWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(contract_json)?)
                .map_err(artifact_error)?;
        let response: ResponseWire =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(response_json)?)
                .map_err(artifact_error)?;
        match bind_response(&contract, &response, causal_contract_id) {
            Ok(artifact) => Ok((Some(PyExternalClaimArtifact { artifact }), None)),
            Err(refusal) => {
                let refusal: RefusalWire = refusal;
                Ok((None, Some(serde_json::to_string(&refusal).map_err(artifact_error)?)))
            }
        }
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyExternalClaimArtifact>()?;
    m.add_class::<PyExternalColumnClaimArtifact>()?;
    m.add_function(wrap_pyfunction!(bind_external_column, m)?)?;
    m.add_function(wrap_pyfunction!(bind_external_response, m)?)
}
