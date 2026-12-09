//! One actual held native response and two executing original attested mean callbacks.
use crate::NumericColumn;
use crate::recalc_api::{bounded_context, context, invalid, plan_refusal_json, refusal_json};
use crate::recalc_bounds::{sequence_item, sequence_len};
use antecedent::analysis::recalc_composite::{CompositeError, CompositeRequest, CompositeSession};
use antecedent::analysis::recalc_external::ExternalMeanProvider;
use antecedent::design::composition_boundary::{SupportPolicy, UnsupportedActionPolicy};
use antecedent::design::decision_artifact::contract_from_json_within;
use antecedent::execution::recalc::Branch;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use std::collections::BTreeMap;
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
fn bounded_names(value: &Bound<'_, PyAny>, limit: usize) -> PyResult<Vec<String>> {
    let len =
        sequence_len(value, antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST)?;
    if len > limit {
        return Err(invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            "too many columns",
        ));
    }
    let mut names = Vec::with_capacity(len);
    for index in 0..len {
        let name = sequence_item(value, index)?;
        let name = name.cast::<PyString>()?;
        if name.len()? > 256 || name.to_str()?.len() > 256 {
            return Err(invalid(
                antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                "column name exceeds bound",
            ));
        }
        names.push(name.to_str()?.to_owned());
    }
    Ok(names)
}
fn native_request(
    payload: &Bound<'_, PyDict>,
    ctx: &antecedent::prelude::ExecutionContext,
) -> PyResult<antecedent::analysis::recalc_static::StaticResponseRequest> {
    let names = field(payload, "names")?;
    if sequence_len(&names, antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST)?
        > 12
    {
        return Err(invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            "too many native columns",
        ));
    }
    let columns = field(payload, "columns")?;
    if sequence_len(
        &columns,
        antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
    )? > 12
    {
        return Err(invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            "too many native columns",
        ));
    }
    let names = bounded_names(&names, 12)?;
    let columns: Vec<NumericColumn<'_>> = columns.extract()?;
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
    if sequence_len(
        &callbacks,
        antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
    )? != 2
    {
        return Err(invalid(
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            "exactly two callbacks required",
        ));
    }
    let mut externals = Vec::new();
    for i in 0..2 {
        let item = sequence_item(&callbacks, i)?;
        let item = item.cast::<PyDict>()?;
        let names = field(item, "names")?;
        let columns = field(item, "columns")?;
        if sequence_len(
            &names,
            antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
        )? > 64
            || sequence_len(
                &columns,
                antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
            )? > 64
        {
            return Err(invalid(
                antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                "too many callback columns",
            ));
        }
        let names = bounded_names(&names, 64)?;
        let columns: Vec<NumericColumn<'_>> = columns.extract()?;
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
        input_order: bounded_names(&field(payload, "input_order")?, 3)?,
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
            let report = String::from_utf8(bytes.clone()).map_err(crate::py_msg)?;
            Ok((Some(report), Some(bytes), None, source_verified))
        }
        Err(cause) => Ok((None, None, Some(serde_json::json!({"code":cause.code,"detail":cause.detail,"stage":"conditional_study_ranking","message":format!("{cause:?}")}).to_string()), false)),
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
            let request = request(payload, &ctx)?;
            if providers.len() > 2 {
                return Err(invalid(
                    antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                    "too many providers",
                ));
            }
            let mut actual = Vec::new();
            for (branch, provider) in providers.iter() {
                let branch: u8 = branch.extract()?;
                let branch = Branch::new(branch).ok_or_else(|| {
                    invalid(
                        antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                        "branch exceeds bound",
                    )
                })?;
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
    fn rank_conditional_studies(&self, policy_json: &str) -> PyResult<ConditionalPayload> {
        crate::catch_ffi(|| {
            use antecedent::analysis::conditional_study_ranking::{
                ConditionalStudyPolicy, ConditionalStudyRanking,
            };
            if policy_json.len() > 256 * 1024 {
                return Err(invalid(
                    antecedent::reason::reason_details::conditional_study_ranking::INVALID_POLICY,
                    "policy exceeds byte bound",
                ));
            }
            let policy: ConditionalStudyPolicy =
                serde_json::from_str(policy_json).map_err(|_| {
                    invalid(
                        antecedent::reason::reason_details::conditional_study_ranking::INVALID_POLICY,
                        "invalid policy schema",
                    )
                })?;
            conditional_payload(
                ConditionalStudyRanking::execute_in(
                    &self.inner,
                    policy,
                    &crate::execution_api::context(0),
                ),
                true,
            )
        })
    }
    #[pyo3(signature=(artifact,expected_identity=None))]
    fn consume_conditional_studies(
        &self,
        artifact: &Bound<'_, pyo3::types::PyBytes>,
        expected_identity: Option<&str>,
    ) -> PyResult<ConditionalPayload> {
        crate::catch_ffi(|| {
            use antecedent::analysis::conditional_study_ranking::ConditionalStudyRanking;
            conditional_payload(
                ConditionalStudyRanking::consume_in(
                    artifact.as_bytes(),
                    &self.inner,
                    expected_identity,
                    &crate::execution_api::context(0),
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
            self.inner.native().export_result(&context(1, None)).map_err(|cause| {
                invalid(
                    antecedent::reason::reason_details::composite_recalc::NATIVE_STATE_MISMATCH,
                    format!("{cause:?}"),
                )
            })
        })
    }
    fn export_callback(&self, branch: u8) -> PyResult<Vec<u8>> {
        crate::catch_ffi(|| {
            let branch = Branch::new(branch).ok_or_else(|| {
                invalid(
                    antecedent::reason::reason_details::composite_recalc::INVALID_REQUEST,
                    "branch exceeds bound",
                )
            })?;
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
        conditional_payload(
        antecedent::analysis::conditional_study_ranking::ConditionalStudyRanking::inspect_retained_in(
            artifact,
            expected_identity,
            &crate::execution_api::context(0),
        ),
        false,
    )
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCompositeSession>()?;
    module.add_function(wrap_pyfunction!(conditional_study_ranking_inspect, module)?)
}
