//! Bounded Python bridge for the aligned distribution artifact.

use crate::bridge::{check_declared_len, check_declared_size};
use antecedent::analysis::inverse_query::DistributionArtifact;
use antecedent::analysis::legacy_posterior::{self, LegacyPosteriorBinding};
use antecedent::contract::ProviderTrust;
use antecedent::io::EncodedArtifact;
use antecedent::io::distribution_artifact::{DistributionIdentity, DistributionMetadata};
use numpy::ndarray::Array2;
use numpy::{PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// The `kind` a joint distribution artifact is saved under.
const FAMILY_KIND: &str = "joint_distribution_v1";

fn artifact_error(error: impl std::fmt::Display) -> PyErr {
    crate::serialization_err(error.to_string())
}

/// Accept canonical and read-compat trust spellings, then store the distribution codec spelling.
/// `native_supported` and `verified_extension` are not caller claims.
fn normalize_distribution_metadata(metadata_json: &str) -> PyResult<String> {
    let mut value: serde_json::Value =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(metadata_json)?)
            .map_err(artifact_error)?;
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
                crate::bridge::from_str_bounded(crate::bridge::admit_text(&metadata_json)?)
                    .map_err(artifact_error)?;
            let shape = draws.shape();
            // The draw table is already resident; only an empty table or an overflowing byte
            // count is refused here, and no fixed draw or coordinate count applies.
            if shape[0] == 0
                || shape[1] == 0
                || shape[0].checked_mul(shape[1]).and_then(|n| n.checked_mul(8)).is_none()
            {
                return Err(crate::value_err("distribution draw array exceeds its bounds"));
            }
            let values = crate::float_buffers::logical(&draws).into_owned();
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
                crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
                    .map_err(artifact_error)?;
            let data = crate::bridge::family_input(data, FAMILY_KIND)?;
            let artifact =
                antecedent::analysis::joint_law_propagation::consume_joint_distribution_in(
                    &data,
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
        // The container's family identity is the distribution identity a consumer retains.
        let metadata = serde_json::to_value(self.artifact.metadata()).map_err(artifact_error)?;
        let identity = metadata.get("identity").cloned().unwrap_or(serde_json::Value::Null);
        let container = crate::bridge::family_output(FAMILY_KIND, &identity, &bytes)?;
        Ok(PyBytes::new(py, &container))
    }
}

/// The `kind` of the Python `ExportedArtifact` of a causal posterior (`_posterior_artifact.py`).
const LEGACY_POSTERIOR_KIND: &str = "causal_posterior";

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
            crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
                .map_err(artifact_error)?;
        let bindings: Vec<LegacyPosteriorBinding> =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(bindings_json)?)
                .map_err(artifact_error)?;
        let legacy = crate::bridge::family_input(legacy, LEGACY_POSTERIOR_KIND)?;
        let encoded = EncodedArtifact::read_from(legacy.as_slice()).map_err(crate::py_err)?;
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

use antecedent::analysis::joint_law_propagation::PreparedDistributionSummary as Summary;

enum Reading {
    Moments(Summary<[f64; 4]>),
    Aligned(Summary<[f64; 5]>),
    Exceedance(Summary<f64>),
    Interval(Summary<(f64, f64)>),
}

#[derive(IntoPyObject)]
enum Answer {
    Moments((f64, f64, f64, f64)),
    Aligned((f64, f64, f64, f64, f64)),
    Exceedance(f64),
    Interval((f64, f64)),
}

#[pyclass(frozen, module = "antecedent._native")]
struct PreparedDistributionSummary {
    reading: Reading,
}

fn summary_error(error: antecedent::io::IoError) -> PyErr {
    match error {
        antecedent::io::IoError::Admission(inner) => {
            crate::CausalResourceError::new_err(inner.to_string())
        }
        other => crate::bridge::serialization(other),
    }
}

#[pymethods]
impl PreparedDistributionSummary {
    #[staticmethod]
    #[pyo3(signature=(artifact,exceedance=None))]
    fn moments(
        py: Python<'_>,
        artifact: &PyJointDistributionArtifact,
        exceedance: Option<(usize, f64)>,
    ) -> PyResult<Self> {
        Self::bind(py, artifact, |law| match exceedance {
            Some(pair) => Summary::aligned_draw_moments(law, pair).map(Reading::Aligned),
            None => Summary::joint_moments(law).map(Reading::Moments),
        })
    }

    #[staticmethod]
    fn probability_above(
        py: Python<'_>,
        artifact: &PyJointDistributionArtifact,
        column: usize,
        threshold: f64,
    ) -> PyResult<Self> {
        Self::bind(py, artifact, |law| {
            Summary::interventional_probability_above(law, column, threshold)
                .map(Reading::Exceedance)
        })
    }

    #[staticmethod]
    fn posterior_interval(
        py: Python<'_>,
        artifact: &PyJointDistributionArtifact,
        column: usize,
        mass: f64,
    ) -> PyResult<Self> {
        Self::bind(py, artifact, |law| {
            Summary::posterior_interval(law, column, mass).map(Reading::Interval)
        })
    }

    #[staticmethod]
    #[pyo3(signature=(data,expected_identity_json,retained_identity=None))]
    fn loaded_moments(
        py: Python<'_>,
        data: &[u8],
        expected_identity_json: &str,
        retained_identity: Option<&str>,
    ) -> PyResult<Self> {
        check_declared_len(data.len(), "distribution artifact")?;
        check_declared_size(expected_identity_json, "distribution identity")?;
        let expected: DistributionIdentity =
            crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
                .map_err(artifact_error)?;
        let retained = crate::retained_artifact_api::retained(retained_identity)?;
        // The retained identity is of the container the caller holds: bind it there, then read
        // the family artifact the container wraps.
        if let Some(retained) = &retained {
            antecedent::io::bind_retained_artifact(data, retained).map_err(artifact_error)?;
        }
        let data = crate::bridge::family_input(data, FAMILY_KIND)?;
        let ctx = crate::execution_api::context(0);
        crate::detach_catch(py, || {
            let program = Summary::loaded_joint_moments(&data, &expected, None, &ctx)
                .map_err(summary_error)?;
            Ok(Self { reading: Reading::Moments(program) })
        })
    }

    fn run(&self, py: Python<'_>) -> PyResult<Answer> {
        let ctx = crate::execution_api::context(0);
        crate::detach_catch(py, || {
            match &self.reading {
                Reading::Moments(plan) => {
                    plan.run(&ctx).map(|[a, b, c, d]| Answer::Moments((a, b, c, d)))
                }
                Reading::Aligned(plan) => {
                    plan.run(&ctx).map(|[a, b, c, d, e]| Answer::Aligned((a, b, c, d, e)))
                }
                Reading::Exceedance(plan) => plan.run(&ctx).map(Answer::Exceedance),
                Reading::Interval(plan) => plan.run(&ctx).map(Answer::Interval),
            }
            .map_err(summary_error)
        })
    }
}

impl PreparedDistributionSummary {
    fn bind(
        py: Python<'_>,
        artifact: &PyJointDistributionArtifact,
        bind: impl FnOnce(DistributionArtifact) -> Result<Reading, antecedent::io::IoError> + Send,
    ) -> PyResult<Self> {
        let ctx = crate::execution_api::context(0);
        let source = artifact.inner();
        crate::detach_catch(py, || {
            let size = u64::try_from(std::mem::size_of_val(source.draws())).unwrap_or(u64::MAX);
            let _lease = ctx
                .acquire_admission(0, size)
                .map_err(|error| crate::CausalResourceError::new_err(error.to_string()))?;
            let reading = bind(source.clone()).map_err(summary_error)?;
            Ok(Self { reading })
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyJointDistributionArtifact>()?;
    m.add_class::<PreparedDistributionSummary>()?;
    m.add_function(wrap_pyfunction!(convert_legacy_posterior, m)?)
}
