//! Bounded Python bridge for the aligned distribution artifact.

use crate::bridge::{check_declared_len, check_declared_size};
use antecedent::analysis::inverse_query::DistributionArtifact;
use antecedent::analysis::legacy_posterior::{self, LegacyPosteriorBinding};
use antecedent::contract::ProviderTrust;
use antecedent::io::EncodedArtifact;
use antecedent::io::distribution_artifact::{
    DistributionIdentity, DistributionMetadata, MAX_DISTRIBUTION_COORDINATES,
    MAX_DISTRIBUTION_DRAWS,
};
use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn artifact_error(error: impl std::fmt::Display) -> PyErr {
    crate::serialization_err(error.to_string())
}

/// Accept canonical and read-compat trust spellings, then store the distribution codec spelling.
/// `native_supported` and `verified_extension` are not caller claims.
fn normalize_distribution_metadata(metadata_json: &str) -> PyResult<String> {
    let mut value: serde_json::Value =
        serde_json::from_str(metadata_json).map_err(artifact_error)?;
    let Some(trust) = value.get("trust").and_then(|item| item.as_str()).map(str::to_owned) else {
        return Ok(metadata_json.to_owned());
    };
    let parsed = ProviderTrust::from_wire(&trust)
        .ok_or_else(|| crate::value_err(format!("unknown distribution trust {trust:?}")))?;
    match parsed {
        ProviderTrust::NativeSupported => {
            return Err(crate::recalc_api::invalid(
                antecedent::reason::reason_details::native_distribution::AUTHORITY_REQUIRED,
                "native trust requires retained producer-issued execution state",
            ));
        }
        ProviderTrust::ExactRequestVerified => {
            return Err(crate::recalc_api::invalid(
                "distribution.verified_extension_requires_receipt",
                "verified_extension is not a caller claim; it requires an exact-request \
                 verification receipt",
            ));
        }
        other => {
            value["trust"] = serde_json::Value::String(other.as_distribution_codec().to_owned());
        }
    }
    serde_json::to_string(&value).map_err(artifact_error)
}

#[pyclass(name = "JointDistributionArtifact", skip_from_py_object)]
pub(crate) struct PyJointDistributionArtifact {
    pub(crate) artifact: DistributionArtifact,
    pub(crate) source_claim: Option<crate::program_claims_api::PyNativeResponseClaim>,
}

impl PyJointDistributionArtifact {
    /// The validated artifact, for bridges that consume its aligned draws.
    pub(crate) fn inner(&self) -> &DistributionArtifact {
        &self.artifact
    }
}

#[pymethods]
impl PyJointDistributionArtifact {
    #[new]
    fn new(metadata_json: &str, draws: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        crate::catch_ffi(|| {
            check_declared_size(metadata_json, "distribution metadata")?;
            let metadata_json = normalize_distribution_metadata(metadata_json)?;
            let metadata: DistributionMetadata =
                serde_json::from_str(&metadata_json).map_err(artifact_error)?;
            let shape = draws.shape();
            if shape[0] == 0
                || shape[0] > MAX_DISTRIBUTION_DRAWS
                || shape[1] == 0
                || shape[1] > MAX_DISTRIBUTION_COORDINATES
                || shape[0]
                    .checked_mul(shape[1])
                    .and_then(|n| n.checked_mul(8))
                    .is_none_or(|bytes| bytes > crate::bridge::artifact_ceiling())
            {
                return Err(crate::value_err("distribution draw array exceeds its bounds"));
            }
            let values = draws.as_array().iter().copied().collect();
            let artifact = DistributionArtifact::new(metadata, values).map_err(artifact_error)?;
            Ok(Self { artifact, source_claim: None })
        })
    }

    #[staticmethod]
    fn load(data: &[u8], expected_identity_json: &str) -> PyResult<Self> {
        crate::catch_ffi(|| {
            check_declared_len(data.len(), "distribution artifact")?;
            check_declared_size(expected_identity_json, "distribution identity")?;
            let expected: DistributionIdentity =
                serde_json::from_str(expected_identity_json).map_err(artifact_error)?;
            let artifact =
                antecedent::analysis::joint_law_propagation::consume_joint_distribution_in(
                    data,
                    &expected,
                    &crate::execution_api::context(0),
                )
                .map_err(|error| match error {
                    // The caller's memory limit refusing the bytes is a resource refusal, not a
                    // malformed artifact.
                    antecedent::io::IoError::Admission(inner) => {
                        crate::CausalResourceError::new_err(inner.to_string())
                    }
                    other => artifact_error(other),
                })?;
            Ok(Self { artifact, source_claim: None })
        })
    }

    #[getter]
    fn semantic(&self) -> PyResult<String> {
        let value = serde_json::to_value(self.artifact.semantic()).map_err(artifact_error)?;
        let text = value
            .as_str()
            .ok_or_else(|| artifact_error("distribution meaning did not serialize as a string"))?;
        Ok(text.into())
    }

    #[getter]
    fn source_evidence(&self) -> PyResult<Option<crate::source_evidence_api::PySourceEvidence>> {
        self.source_claim
            .as_ref()
            .map(crate::source_evidence_api::PySourceEvidence::from_claim)
            .transpose()
    }

    #[getter]
    fn axes(&self) -> Vec<String> {
        self.artifact.axes().iter().map(|axis| (*axis).to_owned()).collect()
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        let shape = self.artifact.shape();
        (shape[0], shape[1])
    }

    #[getter]
    fn n_draws(&self) -> usize {
        self.artifact.n_draws()
    }

    #[getter]
    fn method_provenance_json(&self) -> PyResult<Option<String>> {
        self.artifact
            .method_provenance()
            .map(|value| serde_json::to_string(value).map_err(artifact_error))
            .transpose()
    }

    #[getter]
    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.artifact.metadata()).map_err(artifact_error)
    }

    /// One bounded copy into NumPy-owned, row-major f64 storage.
    fn draws_copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        crate::catch_ffi(|| {
            let [rows, columns] = self.artifact.shape();
            let array = Array2::from_shape_vec((rows, columns), self.artifact.draws().to_vec())
                .map_err(artifact_error)?;
            Ok(PyArray2::from_owned_array(py, array))
        })
    }

    fn mean(&self, coordinate: usize) -> PyResult<f64> {
        self.artifact.mean(coordinate).map_err(artifact_error)
    }

    fn covariance(&self, left: usize, right: usize) -> PyResult<f64> {
        self.artifact.covariance(left, right).map_err(artifact_error)
    }

    fn joint_product_expectation(&self, left: usize, right: usize) -> PyResult<f64> {
        self.artifact.joint_expectation(left, right, |x, y| x * y).map_err(artifact_error)
    }

    fn export<'py>(&self, py: Python<'py>, artifact_id: &str) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.artifact.to_bytes(artifact_id).map_err(artifact_error)?;
        Ok(PyBytes::new(py, &bytes))
    }
}

/// Convert a legacy posterior by the facade, which calls the io-core conversion.
///
/// The returned artifact is that conversion. Draws are not rebuilt here.
#[pyfunction]
fn convert_legacy_posterior(
    legacy: &[u8],
    expected_identity_json: &str,
    bindings_json: &str,
) -> PyResult<PyJointDistributionArtifact> {
    crate::catch_ffi(|| {
        check_declared_len(legacy.len(), "legacy posterior")?;
        check_declared_size(expected_identity_json, "distribution identity")?;
        check_declared_size(bindings_json, "legacy posterior bindings")?;
        let expected: DistributionIdentity =
            serde_json::from_str(expected_identity_json).map_err(artifact_error)?;
        let bindings: Vec<LegacyPosteriorBinding> =
            serde_json::from_str(bindings_json).map_err(artifact_error)?;
        let encoded = EncodedArtifact::read_from(legacy).map_err(crate::py_err)?;
        let artifact = legacy_posterior::convert_legacy_posterior_in(
            &encoded,
            expected,
            &bindings,
            &crate::execution_api::context(0),
        )
        .map_err(crate::py_err)?;
        Ok(PyJointDistributionArtifact { artifact, source_claim: None })
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyJointDistributionArtifact>()?;
    m.add_function(wrap_pyfunction!(convert_legacy_posterior, m)?)
}
