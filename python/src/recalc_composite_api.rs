//! One actual held native response and any number of executing original attested mean callbacks.
use crate::NumericColumn;
use crate::recalc_api::{bounded_context, context, invalid, plan_refusal_json, refusal_json};
use crate::recalc_bounds::{check_values, sequence_item, sequence_len};
use antecedent::analysis::recalc_composite::{CompositeError, CompositeRequest, CompositeSession};
use antecedent::analysis::recalc_external::ExternalMeanProvider;
use antecedent::design::composition_boundary::{SupportPolicy, UnsupportedActionPolicy};
use antecedent::design::decision_artifact::contract_from_json_within;
use antecedent::execution::recalc::Branch;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use std::collections::BTreeMap;

/// The `kind` of the Python `ExportedArtifact` that `ConditionalStudyRanking.export` creates.
const FAMILY_KIND: &str = "conditional_study_ranking_v1";
/// The `kind` of the analysis result `export_native` saves (`antecedent.artifacts.accept`).
const ANALYSIS_RESULT_KIND: &str = "analysis_result";

/// The ranking a saved container holds: its one family node, read through the additive JSON
/// envelope (`format`, `version`, `payload`) when the node is one. Supplied bytes beyond the
/// ranking's byte bound under `ctx` are handed on unopened, so the ranking's own reader refuses
/// them as a resource limit before any container is decoded; a node that is not the envelope is
/// handed on unchanged, so the ranking's own reader gives its typed refusal.
fn conditional_family<'a>(
    artifact: &'a [u8],
    ctx: &antecedent::prelude::ExecutionContext,
) -> Result<std::borrow::Cow<'a, [u8]>, antecedent::io::IoError> {
    use antecedent::analysis::conditional_study_ranking::ConditionalRankingLimits;
    use std::borrow::Cow;
    let max_bytes = ConditionalRankingLimits::in_context(ctx).max_bytes;
    if artifact.len() > max_bytes {
        return Ok(Cow::Borrowed(artifact));
    }
    let raw = crate::bridge::family_input_io(artifact, FAMILY_KIND)?;
    if raw.len() > max_bytes {
        return Ok(Cow::Owned(raw));
    }
    let Ok(serde_json::Value::Object(body)) = serde_json::from_slice::<serde_json::Value>(&raw)
    else {
        return Ok(Cow::Owned(raw));
    };
    if body.get("format").and_then(serde_json::Value::as_str) != Some(FAMILY_KIND)
        || body.get("version").and_then(serde_json::Value::as_u64) != Some(1)
    {
        return Ok(Cow::Owned(raw));
    }
    Ok(Cow::Owned(match body.get("payload").and_then(serde_json::Value::as_str) {
        Some(payload) => payload.as_bytes().to_vec(),
        None => raw,
    }))
}
fn field<'py>(dict: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(name)?.ok_or_else(|| {
        invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            format!("missing{name}"),
        )
    })
}

fn bounded_text(dict: &Bound<'_, PyDict>, name: &str) -> PyResult<String> {
    let value = field(dict, name)?;
    let value = value.cast::<PyString>()?;
    crate::bridge::check_declared_len(value.len()?, "composite recalculation text")?;
    Ok(value.to_str()?.to_owned())
}
/// The names a payload lists. Neither their number nor their length is capped here: the bytes
/// the names occupy are admitted against the memory limit of the execution context, with checked
/// arithmetic and before any is copied, so a budget refusal is a `CausalResourceError`.
fn bounded_names(
    value: &Bound<'_, PyAny>,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<Vec<String>> {
    let len =
        sequence_len(value, antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST)?;
    let mut bytes =
        u64::try_from(len).unwrap_or(u64::MAX).saturating_mul(std::mem::size_of::<String>() as u64);
    let mut items = Vec::with_capacity(len);
    for index in 0..len {
        let item = sequence_item(value, index)?;
        let text = item.cast::<PyString>()?.to_str()?.len();
        bytes = bytes.saturating_add(u64::try_from(text).unwrap_or(u64::MAX));
        items.push(item);
    }
    check_values(Some(0), bytes, ctx)?;
    items
        .iter()
        .map(|item| -> PyResult<String> { Ok(item.cast::<PyString>()?.to_str()?.to_owned()) })
        .collect()
}
fn native_request(
    payload: &Bound<'_, PyDict>,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<antecedent::analysis::recalc_static::StaticResponseRequest> {
    let names = bounded_names(&field(payload, "names")?, ctx)?;
    let columns: Vec<NumericColumn<'_>> = field(payload, "columns")?.extract()?;
    let graph = field(payload, "graph")?.extract::<PyRef<'_, crate::graphs::Admg>>()?;
    crate::recalc_static_api::response_request(
        names,
        &columns,
        &graph,
        &bounded_text(payload, "specification")?,
        ctx,
    )
}
fn request(
    payload: &Bound<'_, PyDict>,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<CompositeRequest> {
    let callbacks = field(payload, "externals")?;
    // Any number of callback branches, at least one: the number is bounded by the memory limit
    // that the sessions and the plan charge, not by a count here.
    let count = sequence_len(
        &callbacks,
        antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
    )?;
    if count == 0 {
        return Err(invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            "at least one callback request is required",
        ));
    }
    let mut externals = Vec::with_capacity(count);
    for i in 0..count {
        let item = sequence_item(&callbacks, i)?;
        let item = item.cast::<PyDict>()?;
        let names = bounded_names(&field(item, "names")?, ctx)?;
        let columns: Vec<NumericColumn<'_>> = field(item, "columns")?.extract()?;
        externals.push(crate::recalc_external_api::request(
            names,
            &columns,
            &bounded_text(item, "specification")?,
            ctx,
        )?);
    }
    let binding = bounded_text(payload, "program")?;
    let contract = bounded_text(payload, "contract")?;
    crate::bridge::check_declared_len(contract.len(), "composite contract")?;
    let decision_contract = contract_from_json_within(
        &contract,
        &crate::transport_common::execution_context(0, None, None),
    )
    .map_err(crate::py_msg)?;
    let policy = match bounded_text(payload, "policy")?.as_str() {
        "compare_supported" => UnsupportedActionPolicy::CompareSupported,
        "require_all" => UnsupportedActionPolicy::RequireAllActions,
        _ => {
            return Err(invalid(
                antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                "unknown support policy",
            ));
        }
    };
    Ok(CompositeRequest {
        native: native_request(payload, ctx)?,
        native_program: crate::program_claims_api::parse_binding(&binding)?,
        externals,
        decision_contract,
        input_order: bounded_names(&field(payload, "input_order")?, ctx)?,
        support_policy: SupportPolicy {
            unsupported: policy,
            weakest_support: antecedent::query::SupportStatus::Supported,
        },
    })
}
fn error(error: &CompositeError) -> PyResult<String> {
    match error {
        CompositeError::Native(cause) => Ok(crate::recalc_static_api::static_error(cause)),
        CompositeError::External { branch, cause } => {
            crate::recalc_external_api::error(cause, *branch)
        }
        CompositeError::Binding(cause) => serde_json::to_string(
            &antecedent::io::external_binding_wire::RefusalWire::from((**cause).clone()),
        )
        .map_err(|cause| crate::serialization_err(cause.to_string())),
        CompositeError::Refused(plan) => Ok(plan_refusal_json(plan)),
        _ => {
            let detail = match error {
                CompositeError::Request(detail) => *detail,
                _ => antecedent::reason::reason_details::composite_recalc::RECEIPT_INVALID,
            };
            Ok(refusal_json(
                error
                    .request_reason_code()
                    .unwrap_or(antecedent::reason::reason_code!("invalid_argument")),
                "decision",
                detail,
                None,
                None,
                &format!("{error:?}"),
                None,
            ))
        }
    }
}
type ConditionalPayload = (Option<String>, Option<Vec<u8>>, Option<String>, bool);

/// The ranking's own malformed-artifact refusal for bytes that are not its saved container.
fn conditional_container_refusal(error: &antecedent::io::IoError) -> ConditionalPayload {
    let detail = antecedent::reason::reason_details::conditional_study_ranking::ARTIFACT_INVALID;
    let refusal = serde_json::json!({
        "code": antecedent::reason::reason_code!("invalid_argument"),
        "detail": detail,
        "stage": "conditional_study_ranking",
        "message": format!("{detail}: {error}"),
    });
    (None, None, Some(refusal.to_string()), false)
}

fn conditional_payload(
    result: Result<
        antecedent::analysis::conditional_study_ranking::ConditionalStudyRanking,
        antecedent::analysis::conditional_study_ranking::ConditionalRankingError,
    >,
    source_verified: bool,
) -> PyResult<ConditionalPayload> {
    match result {
        Ok(result) => {
            let bytes = result.to_bytes_in(&crate::execution_api::context(0)).map_err(|e| crate::py_msg(format!("{e:?}")))?;
            let report = String::from_utf8(bytes).map_err(crate::py_msg)?;
            let identity = serde_json::from_str::<serde_json::Value>(&report)
                .map_err(crate::py_msg)?
                .get("identity")
                .cloned()
                .ok_or_else(|| crate::py_msg("a conditional study ranking states no identity"))?;
            let envelope = format!(
                "{{\"format\":\"{FAMILY_KIND}\",\"version\":1,\"payload\":{}}}",
                serde_json::to_string(&report).map_err(crate::py_msg)?
            );
            let container =
                crate::bridge::family_output(FAMILY_KIND, &identity, envelope.as_bytes())?;
            Ok((Some(report), Some(container), None, source_verified))
        }
        Err(cause) => Ok((None, None, Some(serde_json::json!({"code":cause.code,"detail":cause.detail,"stage":"conditional_study_ranking","message":format!("{cause:?}")}).to_string()), false)),
    }
}
#[pyclass(frozen, module = "antecedent._native")]
struct PreparedConditionalPolicy {
    policy: antecedent::analysis::conditional_study_ranking::ConditionalStudyPolicy,
}

#[pymethods]
impl PreparedConditionalPolicy {
    fn run(&self, session: &PyCompositeSession) -> PyResult<ConditionalPayload> {
        crate::catch_ffi(|| {
            conditional_payload(
                self.policy.run(&session.inner, &crate::execution_api::context(0)),
                true,
            )
        })
    }
}

#[pyclass(name = "CompositeSessionHandle", skip_from_py_object)]
struct PyCompositeSession {
    inner: CompositeSession,
}
#[pymethods]
impl PyCompositeSession {
    #[new]
    fn new(
        native: PyRef<'_, crate::recalc_static_api::PyStaticSession>,
        payload: &Bound<'_, PyDict>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let ctx = context(1, None);
            let native_request = native_request(payload, &ctx)?;
            CompositeSession::from_native(native.clone_native(), &native_request, &ctx)
                .map(|inner| Self { inner })
                .map_err(|cause| {
                    invalid(
                        antecedent::reason::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
                        format!("{cause:?}"),
                    )
                })
        })
    }
    #[pyo3(signature=(payload,*,memory_limit_bytes=None,cancel=None))]
    fn plan(
        &self,
        payload: &Bound<'_, PyDict>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<(Option<String>, Option<String>)> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        crate::catch_ffi(|| {
            let ctx = bounded_context(1, None, memory_limit_bytes, cancel);
            let request = request(payload, &ctx)?;
            match self.inner.plan(&request) {
                Ok(plan) => Ok((
                    Some(
                        serde_json::to_string(
                            &antecedent::io::recalc_receipt_artifact::plan_to_wire(&plan),
                        )
                        .map_err(crate::py_msg)?,
                    ),
                    None,
                )),
                Err(cause) => Ok((None, Some(error(&cause)?))),
            }
        })
    }
    #[pyo3(signature=(payload,providers,*,seed=1,threads=None,memory_limit_bytes=None,cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        py: Python<'_>,
        payload: &Bound<'_, PyDict>,
        providers: &Bound<'_, PyDict>,
        seed: u64,
        threads: Option<u32>,
        memory_limit_bytes: Option<crate::bridge::Limit<u64>>,
        cancel: Option<crate::PyCancellationToken>,
    ) -> PyResult<crate::recalc_api::RunPayload> {
        let memory_limit_bytes = memory_limit_bytes.map(crate::bridge::Limit::get);
        crate::catch_ffi(|| {
            let ctx = bounded_context(seed, threads, memory_limit_bytes, cancel);
            let request = match request(payload, &ctx) {
                Ok(request) => request,
                // A token fired before any component ran is the combined run's own cancelled
                // refusal, with no work done.
                Err(cause) if crate::recalc_api::is_cancelled(py, &cause) => {
                    let cancelled = CompositeError::Request(
                        antecedent::reason::reason_details::recalc::CANCELLED,
                    );
                    return Ok((None, None, Some(error(&cancelled)?)));
                }
                Err(cause) => return Err(cause),
            };
            let mut actual = Vec::new();
            for (branch, provider) in providers.iter() {
                let branch = Branch::at(branch.extract::<u32>()?);
                let provider = provider
                    .extract::<PyRef<'_, crate::recalc_external_api::PyCallbackProvider>>()?;
                actual.push((branch, provider.clone_actual_provider(py)?));
            }
            let outcome = py.detach(|| {
                let mut providers = actual
                    .iter_mut()
                    .map(|(branch, provider)| (*branch, provider as &mut dyn ExternalMeanProvider))
                    .collect::<BTreeMap<_, _>>();
                self.inner.execute(&request, &mut providers, &ctx)
            });
            match outcome {
                Err(cause) => Ok((None, None, Some(error(&cause)?))),
                Ok(out) => crate::recalc_family_api::payload(
                    &out.previous,
                    &out.requested,
                    &out.capabilities,
                    &out.plan,
                    &out.receipt,
                    serde_json::json!({"decision":crate::composition_api::supported_json(&out.decision)}),
                ),
            }
        })
    }
    #[allow(clippy::unused_self, reason = "this is a Python instance method")]
    fn prepare_conditional_studies(
        &self,
        policy_json: &str,
    ) -> PyResult<PreparedConditionalPolicy> {
        use antecedent::analysis::conditional_study_ranking::ConditionalStudyPolicy;
        if policy_json.len()
            > antecedent::io::artifact_admission::artifact_byte_ceiling(
                &crate::execution_api::context(0),
            )
        {
            return Err(invalid(
                antecedent::reason::reason_details::conditional_study_ranking::INVALID_POLICY,
                "policy exceeds byte bound",
            ));
        }
        let policy: ConditionalStudyPolicy = crate::bridge::from_str_bounded(
            crate::bridge::admit_text(policy_json)?,
        )
        .map_err(|_| {
            invalid(
                antecedent::reason::reason_details::conditional_study_ranking::INVALID_POLICY,
                "invalid policy schema",
            )
        })?;
        Ok(PreparedConditionalPolicy { policy })
    }
    fn rank_conditional_studies(&self, policy_json: &str) -> PyResult<ConditionalPayload> {
        self.prepare_conditional_studies(policy_json)?.run(self)
    }
    #[pyo3(signature=(artifact,expected_identity=None))]
    fn consume_conditional_studies(
        &self,
        artifact: &Bound<'_, pyo3::types::PyBytes>,
        expected_identity: Option<&str>,
    ) -> PyResult<ConditionalPayload> {
        crate::catch_ffi(|| {
            use antecedent::analysis::conditional_study_ranking::ConditionalStudyRanking;
            let ctx = crate::execution_api::context(0);
            let artifact = match conditional_family(artifact.as_bytes(), &ctx) {
                Ok(artifact) => artifact,
                Err(error) => return Ok(conditional_container_refusal(&error)),
            };
            conditional_payload(
                ConditionalStudyRanking::consume_in(
                    &artifact,
                    &self.inner,
                    expected_identity,
                    &ctx,
                ),
                true,
            )
        })
    }
    fn native_response(&self) -> PyResult<Option<crate::response_api::ResponseAnalysisResult>> {
        crate::catch_ffi(|| {
            let native = self.inner.native();
            let (Some(result), Some(prepared), Some(ctx)) =
                (native.result(), native.prepared(), native.producing_context())
            else {
                return Ok(None);
            };
            let names = prepared
                .schema()
                .variables()
                .iter()
                .map(|v| v.name.to_string())
                .collect::<Vec<_>>();
            crate::prepared_api::response_from_retained(&names, result, prepared, ctx).map(Some)
        })
    }
    fn export_native(&self) -> PyResult<Vec<u8>> {
        crate::catch_ffi(|| {
            let bytes = self.inner.native().export_result(&context(1, None)).map_err(|cause| {
                invalid(
                    antecedent::reason::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
                    format!("{cause:?}"),
                )
            })?;
            // The exported analysis result retains no program, claim or snapshot of its own.
            let identity = serde_json::json!({
                "claim_id": null,
                "data_snapshot_id": null,
                "program_id": null,
            });
            crate::bridge::family_output(ANALYSIS_RESULT_KIND, &identity, &bytes)
        })
    }
    fn export_callback(&self, branch: u32) -> PyResult<Vec<u8>> {
        crate::catch_ffi(|| {
            let branch = Branch::at(branch);
            self.inner
                .callback(branch)
                .ok_or_else(|| {
                    invalid(
                        antecedent::reason::reason_details::external_recalc::OUTPUT_UNAVAILABLE,
                        "no issued callback",
                    )
                })?
                .export_output()
                .map_err(|cause| {
                    invalid(
                        antecedent::reason::reason_details::external_recalc::ARTIFACT_INVALID,
                        cause.to_string(),
                    )
                })
        })
    }
}
/// Validate a sealed historical ranking without accepting current source state.
#[pyfunction]
#[pyo3(signature=(artifact,expected_identity=None))]
fn conditional_study_ranking_inspect(
    artifact: &[u8],
    expected_identity: Option<&str>,
) -> PyResult<ConditionalPayload> {
    crate::catch_ffi(|| {
        let ctx = crate::execution_api::context(0);
        let artifact = match conditional_family(artifact, &ctx) {
            Ok(artifact) => artifact,
            Err(error) => return Ok(conditional_container_refusal(&error)),
        };
        conditional_payload(
        antecedent::analysis::conditional_study_ranking::ConditionalStudyRanking::inspect_retained_in(
            &artifact,
            expected_identity,
            &ctx,
        ),
        false,
    )
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedConditionalPolicy>()?;
    module.add_class::<PyCompositeSession>()?;
    module.add_function(wrap_pyfunction!(conditional_study_ranking_inspect, module)?)
}
