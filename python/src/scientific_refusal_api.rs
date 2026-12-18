//! Python binding of the saved scientific refusal.
//!
//! The refusal record is built in Python (`Outcome` and `Refusal` are Python read models); the
//! format, its identity, the study container and every check on the way back in belong to
//! `antecedent::io::scientific_refusal_artifact`.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::io::scientific_refusal_artifact::ScientificRefusalRecord;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// A refusal of the saved form as the Python error: a body that is not a well formed refusal is
/// a serialization error, and the container reader's own refusal keeps its reason.
fn saved_err(error: antecedent::io::IoError) -> PyErr {
    match error {
        antecedent::io::IoError::Convert(message) => crate::serialization_err(message),
        other => crate::errors::py_err(other),
    }
}

/// Seal a refusal into its study container: `(container bytes, identity)`.
///
/// `body_json` is the refusal as JSON text with the keys `format`, `version`, `code`, `message`,
/// `detail`, `stage`, `remedy`, `offending`, `fields` and `operation`.
#[pyfunction]
fn scientific_refusal_export<'py>(
    py: Python<'py>,
    body_json: &str,
) -> PyResult<(Bound<'py, PyBytes>, String)> {
    let body = crate::bridge::admit_text(body_json)?;
    let mut record: ScientificRefusalRecord =
        crate::bridge::from_str_bounded(body).map_err(|error| {
            crate::serialization_err(format!("refusal contains a non-portable field: {error}"))
        })?;
    // The format marker and version are the format's, never the caller's.
    record.format = antecedent::io::scientific_refusal_artifact::SCIENTIFIC_REFUSAL_KIND.to_owned();
    record.version = 1;
    let (container, identity) = record.export().map_err(saved_err)?;
    Ok((PyBytes::new(py, &container), identity))
}

/// Open a saved refusal (the study container `scientific_refusal_export` wrote) and return its
/// record as JSON text; `expected_identity` is the identity the consumer retained.
#[pyfunction]
#[pyo3(signature = (artifact, *, expected_identity=None, cancel=None))]
fn scientific_refusal_consume(
    artifact: &[u8],
    expected_identity: Option<&str>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<String> {
    let artifact = crate::bridge::admit_bytes(artifact)?;
    let ctx = crate::transport_common::execution_context(0, None, cancel);
    let saved =
        ScientificRefusalRecord::consume(artifact, expected_identity, &ctx).map_err(saved_err)?;
    serde_json::to_string(&saved.record)
        .map_err(|error| crate::serialization_err(error.to_string()))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(scientific_refusal_export, module)?)?;
    module.add_function(wrap_pyfunction!(scientific_refusal_consume, module)?)?;
    Ok(())
}
