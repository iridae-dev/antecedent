//! Factory-only measured scalar carrier and bounded fresh native consumer.
use antecedent::analysis::cohort_decision::MeasuredInference;
use antecedent::io::measured_inference::MeasuredExpectation;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::{Arc, OnceLock};

enum NativeAuthority {
    Io(MeasuredInference),
    Checked(antecedent::analysis::recalc_temporal_measured::CheckedMeasuredTemporal),
}
impl NativeAuthority {
    fn report(&self) -> &antecedent::io::measured_inference::MeasuredInferenceReport {
        match self {
            Self::Io(value) => value.report(),
            Self::Checked(value) => value.report(),
        }
    }
    fn export(&self) -> &[u8] {
        match self {
            Self::Io(value) => value.export(),
            Self::Checked(value) => value.export(),
        }
    }
    fn source_artifact(&self) -> &[u8] {
        match self {
            Self::Io(value) => value.source_artifact(),
            Self::Checked(value) => value.source_artifact(),
        }
    }
}

/// Only successful original native production/independent replay can construct this class.
#[pyclass(module = "antecedent._native", frozen)]
pub(crate) struct NativeMeasuredInference {
    authority: NativeAuthority,
    payload: String,
    source_report: OnceLock<Arc<str>>,
}
impl NativeMeasuredInference {
    pub(crate) fn from_io(authority: MeasuredInference) -> PyResult<Self> {
        let payload = serde_json::to_string(authority.report()).map_err(crate::py_msg)?;
        Ok(Self {
            authority: NativeAuthority::Io(authority),
            payload,
            source_report: OnceLock::new(),
        })
    }
    pub(crate) fn from_checked(
        authority: antecedent::analysis::recalc_temporal_measured::CheckedMeasuredTemporal,
    ) -> PyResult<Self> {
        let payload = serde_json::to_string(authority.report()).map_err(crate::py_msg)?;
        Ok(Self {
            authority: NativeAuthority::Checked(authority),
            payload,
            source_report: OnceLock::new(),
        })
    }
}
#[pymethods]
impl NativeMeasuredInference {
    fn payload(&self) -> &str {
        &self.payload
    }
    /// What the measurement records say about the products of the unit that publishes this
    /// route, as JSON.
    fn measurement_json(&self) -> String {
        crate::measurement_api::measurement_json(&match &self.authority {
            NativeAuthority::Io(value) => value.measurement(),
            NativeAuthority::Checked(value) => value.measurement(),
        })
    }
    fn export<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.authority.export())
    }
    fn source_artifact<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.authority.source_artifact())
    }
    fn source_report(&self, py: Python<'_>) -> PyResult<String> {
        if let Some(report) = self.source_report.get() {
            return Ok(report.to_string());
        }
        // Reading the unchanged original report is inspection only; it never fits,
        // supports posterior quantities or constructs another native authority.
        let report = crate::detach_catch(py, || {
            if let NativeAuthority::Checked(value) = &self.authority {
                return serde_json::to_string(
                    &value.source_report().map_err(crate::transport_common::error)?,
                )
                .map_err(crate::py_msg);
            }
            let bytes = self.authority.source_artifact();
            match self.authority.report().route.as_str() {
                "joint_bayesian" => {
                    let wire = antecedent::io::joint_bayesian_transport_artifact::JointBayesianArtifactWire::decode(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "learned_joint" => {
                    let wire = antecedent::io::learned_joint_transport_artifact::LearnedJointArtifactWire::decode(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "nested_fisher" => {
                    let wire: antecedent::io::nested_markov_artifact::NestedFisherArtifact =
                        antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "nested_bayesian" => {
                    let wire: antecedent::io::nested_markov_bayesian_artifact::Artifact =
                        antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "sampled_recovery" => {
                    let wire: antecedent::io::sampled_recovery_artifact::SampledRecoveryArtifactWire = antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "temporal_interval" => {
                    let wire: antecedent::io::temporal_interval_artifact::TemporalIntervalArtifactWire = antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "sampled_counterfactual_transport" => {
                    let wire = antecedent::io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportArtifactWire::decode(bytes).map_err(|e| { let (code, message) = e.refusal(); crate::transport_counterfactual_api::io_refusal(code, message) })?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "cohort_interval" => {
                    let wire: antecedent::analysis::cohort_decision::CohortIntervalArtifactWire =
                        antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "count_fitted_interval" => {
                    let wire: antecedent::analysis::count_fitted_observation::CountFittedIntervalArtifactWire = antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "adaptive_interval" => {
                    let wire = antecedent::io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact::decode_unchecked(bytes).map_err(|e| crate::value_err(format!("{e:?}")))?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "choice_interval" => {
                    let wire = antecedent::io::choice_inference_result_artifact::ChoiceInferenceResultArtifact::decode_unchecked(bytes).map_err(|e| crate::value_err(format!("{e:?}")))?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "categorical_prior_predictive_interval" => {
                    let source = antecedent::schema::categorical_candidate_contract::CategoricalCandidateSource::decode(bytes).map_err(crate::value_err)?;
                    serde_json::to_string(&serde_json::json!({
                        "snapshot": source.snapshot(),
                        "outcome": source.outcomes(),
                        "levels": source.levels(),
                        "subject_ids": source.subject_ids(),
                        "sampling_design": "independent_subject_trajectories",
                    }))
                    .map_err(crate::py_msg)
                }
                "mnar_fixed_shift_interval" => {
                    let ctx = crate::execution_api::context(0);
                    // The source this measured inference already admitted; projecting it admits
                    // nothing new.
                    #[allow(
                        deprecated,
                        reason = "descriptive projection of a source the handle already admitted"
                    )]
                    let decoded = antecedent::io::mnar_candidate_source::decode_source(bytes, &ctx);
                    let decoded = decoded.map_err(crate::transport_common::error)?;
                    let source = decoded.source();
                    let rows: Vec<_> = source
                        .rows()
                        .iter()
                        .map(|row| {
                            serde_json::json!({
                                "subject_id": row.subject_id,
                                "treated": row.treated,
                                "outcome": row.outcome,
                            })
                        })
                        .collect();
                    serde_json::to_string(&serde_json::json!({
                        "population": source.population(),
                        "treatment": source.treatment(),
                        "outcome": source.outcome(),
                        "sampling_premise": "independent_randomized_arms",
                        "missingness": "declared_treated_shift",
                        "treated_shift": source.treated_shift(),
                        "rows": rows,
                    }))
                    .map_err(crate::py_msg)
                }
                "split_effect" => {
                    let wire: antecedent::io::measured_inference::split_effect::SplitEffectSource =
                        antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                "split_parent_set_effect" => {
                    let wire: antecedent::io::measured_inference::split_parent_set_effect::ParentSetEffectSource =
                        antecedent::io::from_cbor(bytes).map_err(crate::transport_common::error)?;
                    serde_json::to_string(&wire).map_err(crate::py_msg)
                }
                _ => Err(crate::value_err("measured_inference.source_report_not_supported")),
            }
        })?;
        let _ = self.source_report.set(Arc::from(report.as_str()));
        Ok(report)
    }
}

/// Fixed native overhead (16 MiB) added to every planned peak.
const PLANNED_FIXED_OVERHEAD_BYTES: u64 = 16 * 1024 * 1024;

/// Conservative peak bound includes decode, actual fit/draw replay, original wire,
/// canonical envelope and explicit original source-report inspection.
pub(crate) fn before_work(
    bytes: usize,
    numerical_bytes: usize,
    memory: Option<u64>,
    cancel: Option<&crate::PyCancellationToken>,
) -> PyResult<()> {
    if cancel.is_some_and(|token| token.inner.is_cancelled()) {
        return Err(crate::with_reason_code(
            crate::CausalCancelledError::new_err("measured_inference.cancelled before native work"),
            antecedent::reason::reason_code!("cancelled_no_claim"),
        ));
    }
    let planned = u64::try_from(bytes)
        .unwrap_or(u64::MAX)
        .saturating_mul(24)
        .saturating_add(u64::try_from(numerical_bytes).unwrap_or(u64::MAX).saturating_mul(16))
        .saturating_add(PLANNED_FIXED_OVERHEAD_BYTES);
    if memory.is_some_and(|limit| planned > limit) {
        return Err(crate::CausalResourceError::new_err(
            "measured_inference.memory_budget_exceeded: planned native peak exceeds caller limit",
        ));
    }
    Ok(())
}
pub(crate) fn check_cancelled(ctx: &antecedent::prelude::ExecutionContext) -> PyResult<()> {
    if ctx.cancellation.is_cancelled() {
        return Err(crate::with_reason_code(
            crate::CausalCancelledError::new_err(
                "measured_inference.cancelled before returning a claim",
            ),
            antecedent::reason::reason_code!("cancelled_no_claim"),
        ));
    }
    Ok(())
}

pub(crate) fn context(
    seed: u64,
    memory: Option<u64>,
    cancel: Option<crate::PyCancellationToken>,
) -> antecedent::prelude::ExecutionContext {
    let mut ctx = crate::py_execution_context_cancel(seed, 1, cancel);
    ctx.set_shared_memory_limit(memory);
    ctx
}

#[pyfunction]
#[pyo3(signature=(artifact,expected_identity_json,*,max_bytes=None,memory_limit_bytes=None,cancel=None))]
fn consume_measured_inference(
    py: Python<'_>,
    artifact: &[u8],
    expected_identity_json: &str,
    max_bytes: Option<crate::bridge::Limit<usize>>,
    memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
    cancel: Option<crate::PyCancellationToken>,
) -> PyResult<NativeMeasuredInference> {
    let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
    let max_bytes = max_bytes.map(crate::bridge::Limit::get);
    crate::bridge::check_declared_size(expected_identity_json, "measured inference identity")?;
    // An optional caller bound on the artifact; without one the memory limit admits it.
    if max_bytes.is_some_and(|max| artifact.len() > max) {
        return Err(crate::CausalResourceError::new_err(
            "measured_inference.consumer_bounds_exceeded",
        ));
    }
    before_work(artifact.len(), 0, memory_limit_bytes, cancel.as_ref())?;
    let expected: MeasuredExpectation =
        crate::bridge::from_str_bounded(crate::bridge::admit_text(expected_identity_json)?)
            .map_err(|e| {
                crate::value_err(format!("measured_inference.invalid_expectation: {e}"))
            })?;
    let digest = |text: &str| {
        text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    };
    if !digest(&expected.candidate_digest)
        || !digest(&expected.premises_digest)
        || !digest(&expected.data_digest)
        || !digest(&expected.seal)
        || expected.route.len() > 128
        || expected.scalars.is_empty()
        || expected.scalars.len() > 32
        || expected.scalars.iter().any(|s| s.len() > 128)
    {
        return Err(crate::value_err("measured_inference.invalid_expectation"));
    }
    let ctx = context(0, memory_limit_bytes, cancel);
    crate::detach_catch(py, || {
        if expected.route == "checked_temporal" {
            let value =
                antecedent::analysis::recalc_temporal_measured::CheckedMeasuredTemporal::consume(
                    artifact, &expected, &ctx,
                )
                .map_err(|error| {
                    use antecedent::analysis::recalc_temporal::TemporalRunError;
                    match error {
                        TemporalRunError::Io(error) => crate::transport_common::error(error),
                        other if ctx.cancellation.is_cancelled() => {
                            crate::CausalCancelledError::new_err(other.to_string())
                        }
                        other => crate::value_err(other.to_string()),
                    }
                })?;
            check_cancelled(&ctx)?;
            return NativeMeasuredInference::from_checked(value);
        }
        let verified = MeasuredInference::consume(artifact, &expected, &ctx)
            .map_err(crate::transport_common::error)?;
        check_cancelled(&ctx)?;
        NativeMeasuredInference::from_io(verified)
    })
}
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeMeasuredInference>()?;
    module.add_function(wrap_pyfunction!(consume_measured_inference, module)?)
}
